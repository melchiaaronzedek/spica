"""Claim 1 hardening, static part: information-flow (taint) analysis of the PTX of GPU k-selection kernels.

Question checked, for every kernel: can a key value (or an index payload, or a comparison outcome) influence
  (S1) any memory address (global / shared / param loads and stores),
  (S2) any warp-shuffle source lane, clamp or member mask, any vote / barrier operand,
  (S3) any loop trip count (the predicate of every loop exit and back edge),
  (S4) whether a CTA barrier (bar.sync) or a warp collective (shfl / vote / bar.warp.sync) is reached?
and (S5) which instructions consume key values at all (expected: moves, selects, shuffles, loads/stores, comparisons).

Method: PTX virtual registers, flow-insensitive data flow (a register's label set = union over all its definitions,
sound for any execution order), plus implicit flow through control dependence (post-dominator based, Ferrante et
al.), iterated to a fixpoint. Labels: K = key value (key loads, initK), I = index payload (index loads, initV),
O = comparison outcome (the predicate of a setp whose operands carry K/I; setp drops K/I and adds O), and the
structural labels tid, lane, cta, N (tensor sizes), k (the k argument), stride, ptr<j>, sym:<shared array>.
Memory: one cell per shared array (selected by the sym: label of the address; all cells if none) and per global
tensor (selected by ptr<j>); a load returns the union of everything stored to its cells (or the tensor's role).
Unknown opcodes propagate all source labels to all destinations (conservative).
A sink is violated iff its label set meets {K, I, O} (S1-S3) or the controlling predicates meet {K, I} or a
non-uniform O (S4). O-dependence of an address, lane or loop bound would mean "function of the comparison outcomes"
(still Claim 1) but not "function of thread index, N and K only"; it is reported separately.

  python ptx_taint.py --ptx FILE [FILE ...] --entry-regex RE --roles faiss|raft --out JSON
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict

DATA = {"K", "I", "O", "KA"}
TENSOR_LAYOUT = "faiss"
KEYFORM = set()
KEYFORM_SEEN = {}
TWIDDLE = False
VAL = {"K", "I", "KA"}  # value labels: never allowed at a sink
# instructions that move a key / index without computing on it
MOVE_LIKE = re.compile(r"^(mov|selp|shfl|ld|st|cvta)\b")

RE_ENTRY = re.compile(r"^(?:\.visible\s+|\.weak\s+)?\.entry\s+([A-Za-z0-9_$]+)\s*\(")
RE_LABEL = re.compile(r"^(\$?[A-Za-z0-9_$]+):")
RE_REG = re.compile(r"%[A-Za-z_][A-Za-z0-9_.]*")


def demangle(names):
    try:
        p = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, timeout=60)
        out = p.stdout.splitlines()
        if len(out) == len(names):
            return out
    except Exception:
        pass
    return names


def extract_kernels(path, entry_re):
    """yield (name, param_decl_lines, body_lines) for every .entry matching entry_re"""
    lines = open(path, errors="replace").read().splitlines()
    i = 0
    n = len(lines)
    while i < n:
        m = RE_ENTRY.match(lines[i].strip())
        if not m:
            i += 1
            continue
        name = m.group(1)
        params = []
        j = i + 1
        while j < n and not lines[j].strip().startswith(")"):
            params.append(lines[j].strip())
            j += 1
        # body: from the first '{' after ')' to its matching '}'
        while j < n and lines[j].strip() != "{":
            j += 1
        depth = 0
        body = []
        k = j
        while k < n:
            s = lines[k].strip()
            depth += s.count("{") - s.count("}") if s in ("{", "}") else 0
            body.append(lines[k])
            if s == "}" and depth == 0:
                break
            k += 1
        if re.search(entry_re, name):
            yield name, params, body
        i = k + 1


def split_operands(s):
    out, cur, depth = [], "", 0
    for ch in s:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


class Ins:
    __slots__ = ("idx", "guard", "neg", "op", "ops", "text", "block")

    def __init__(self, idx, guard, neg, op, ops, text):
        self.idx, self.guard, self.neg, self.op, self.ops, self.text = idx, guard, neg, op, ops, text
        self.block = None


def parse_body(body):
    """-> list of Ins and label positions. Statements are split at ';'."""
    stmts = []
    for ln in body:
        s = ln.split("//")[0].strip()
        if not s or s in ("{", "}"):
            continue
        while True:
            m = RE_LABEL.match(s)
            if m and not s.startswith("%"):
                stmts.append(("label", m.group(1)))
                s = s[m.end():].strip()
                continue
            break
        if not s:
            continue
        for part in s.split(";"):
            p = part.strip()
            if not p or p in ("{", "}"):
                continue
            p = p.strip("{} \t") if p.startswith("{") and not p.startswith("{%") else p
            if not p:
                continue
            stmts.append(("ins", p))
    ins, labels = [], {}
    for kind, s in stmts:
        if kind == "label":
            labels[s] = len(ins)
            continue
        if s.startswith("."):          # .reg / .shared / .local / .pragma declarations
            if s.startswith(".pragma"):
                continue
            ins.append(Ins(len(ins), None, False, "decl", [s], s))
            continue
        guard, neg = None, False
        m = re.match(r"^@(!?)(%[A-Za-z0-9_]+)\s+(.*)$", s)
        if m:
            neg, guard, s = m.group(1) == "!", m.group(2), m.group(3)
        parts = s.split(None, 1)
        op = parts[0]
        ops = split_operands(parts[1]) if len(parts) > 1 else []
        ins.append(Ins(len(ins), guard, neg, op, ops, s))
    return ins, labels


def regs_in(tok):
    return RE_REG.findall(tok)


SPECIAL = {"%tid.x": "tid", "%tid.y": "tid", "%tid.z": "tid", "%laneid": "lane", "%warpid": "tid",
           "%ctaid.x": "cta", "%ctaid.y": "cta", "%ctaid.z": "cta", "%ntid.x": "const", "%ntid.y": "const",
           "%nctaid.x": "const", "%nctaid.y": "const", "%lanemask_lt": "lane", "%lanemask_le": "lane",
           "%lanemask_gt": "lane", "%lanemask_ge": "lane", "%lanemask_eq": "lane", "%dynamic_smem_size": "const"}


def build_cfg(ins, labels):
    leaders = {0}
    for lab, pos in labels.items():
        if pos < len(ins):
            leaders.add(pos)
    for x in ins:
        if x.op.startswith("bra") or x.op.startswith("ret") or x.op.startswith("exit") or x.op.startswith("trap"):
            if x.idx + 1 < len(ins):
                leaders.add(x.idx + 1)
    leaders = sorted(leaders)
    blocks = []
    for bi, start in enumerate(leaders):
        end = leaders[bi + 1] if bi + 1 < len(leaders) else len(ins)
        blocks.append((start, end))
    start2b = {s: b for b, (s, e) in enumerate(blocks)}
    for b, (s, e) in enumerate(blocks):
        for i in range(s, e):
            ins[i].block = b
    succ = defaultdict(set)
    EXIT = len(blocks)
    for b, (s, e) in enumerate(blocks):
        last = ins[e - 1] if e > s else None
        fall = True
        if last is not None and last.op.startswith("bra"):
            tgt = last.ops[0]
            if tgt not in labels:
                raise ValueError("unknown label " + tgt)
            tb = start2b.get(labels[tgt], EXIT)
            succ[b].add(tb)
            if last.guard is None:
                fall = False
        if last is not None and (last.op.startswith("ret") or last.op.startswith("exit") or last.op.startswith("trap")) \
                and last.guard is None:
            succ[b].add(EXIT)
            fall = False
        if fall:
            succ[b].add(b + 1 if b + 1 < len(blocks) else EXIT)
    return blocks, succ, EXIT


def dominators(nodes, entry, preds):
    dom = {n: set(nodes) for n in nodes}
    dom[entry] = {entry}
    changed = True
    order = [n for n in nodes if n != entry]
    while changed:
        changed = False
        for n in order:
            ps = [dom[p] for p in preds[n] if p in dom]
            new = set.intersection(*ps) if ps else set()
            new = new | {n}
            if new != dom[n]:
                dom[n] = new
                changed = True
    return dom


def idom_from(dom):
    idom = {}
    for n, ds in dom.items():
        strict = ds - {n}
        cand = None
        for d in strict:
            if all((d == o) or (o in dom[d]) for o in strict):  # d is dominated by all other strict dominators
                cand = d
        idom[n] = cand
    return idom


def analyse_kernel(name, params, body, roles):
    ins, labels = parse_body(body)
    blocks, succ, EXIT = build_cfg(ins, labels)
    nb = len(blocks)
    nodes = list(range(nb)) + [EXIT]
    preds = defaultdict(set)
    for b, ss in succ.items():
        for s in ss:
            preds[s].add(b)
    # reachability from entry (drop unreachable blocks)
    reach, stack = {0}, [0]
    while stack:
        b = stack.pop()
        for s in succ[b]:
            if s not in reach:
                reach.add(s)
                stack.append(s)
    reach.add(EXIT)
    rnodes = [n for n in nodes if n in reach]
    dom = dominators(rnodes, 0, {n: {p for p in preds[n] if p in reach} for n in rnodes})
    # post-dominators: dominators on the reverse graph from EXIT
    rsucc = {n: {s for s in succ[n] if s in reach} for n in rnodes}
    pdom = dominators(rnodes, EXIT, {n: rsucc.get(n, set()) for n in rnodes})
    ipdom = idom_from(pdom)
    # control dependence: for each edge B->S with S not post-dominating B
    cdep = defaultdict(set)  # block -> set of branch blocks it is directly control dependent on
    for b in rnodes:
        if b == EXIT or len(rsucc[b]) < 2:
            continue
        for s in rsucc[b]:
            if b in pdom[s] and s != b:
                pass
            if s in pdom[b]:
                continue
            runner = s
            stop = ipdom[b]
            guard = 0
            while runner is not None and runner != stop and guard < nb + 5:
                cdep[runner].add(b)
                runner = ipdom[runner]
                guard += 1
    # loops: back edges B->H with H dominating B
    back_edges = [(b, h) for b in rnodes if b != EXIT for h in rsucc[b] if h in dom[b]]
    loops = {}
    for b, h in back_edges:
        body_set = {h, b}
        st = [b]
        while st:
            x = st.pop()
            for p in preds[x]:
                if p in reach and p not in body_set:
                    body_set.add(p)
                    st.append(p)
        loops.setdefault(h, set()).update(body_set)
    loop_ctrl = set()  # blocks whose terminating branch decides a loop's exit or back edge
    for h, bs in loops.items():
        for b in bs:
            if len(rsucc[b]) >= 2 and any(s not in bs for s in rsucc[b]):
                loop_ctrl.add(b)
            if any(s == h for s in rsucc[b]) and len(rsucc[b]) >= 2:
                loop_ctrl.add(b)

    # ---- parameters -> labels
    pnames = []
    for p in params:
        m = re.search(r"([A-Za-z0-9_$]+_param_(\d+))", p)
        if m:
            pnames.append((m.group(1), int(m.group(2)), p))
    role_of = roles["param_roles"]  # index -> "tensor:<j>" | "K" | "I" | "k"

    def param_label(sym, off):
        m = re.search(r"_param_(\d+)$", sym)
        if not m:
            return {"const"}
        j = int(m.group(1))
        r = role_of.get(j, "unknown")
        if r.startswith("tensor"):
            # FAISS Tensor<T,2,true,long>: data_ +0, stride_[2] +8/+16, size_[2] +24/+32
            if off == 0:
                return {f"ptr{j}"}
            if TENSOR_LAYOUT == "shim":   # c1h_driver.cu stand-in: p +0, rows +8, cols +16, ld +24
                return {"N"} if off in (8, 16) else ({"stride"} if off == 24 else {"unknown_param"})
            if off in (8, 16):
                return {"stride"}
            if off in (24, 32):
                return {"N"}
            return {"unknown_param"}
        if r in ("K", "I"):
            return {r}
        if r == "k":
            return {"k"}
        if r == "ptrs":
            return {f"ptr{j}"}
        if r == "N":
            return {"N"}
        return {"unknown_param"}

    shared_syms = set()
    for x in ins:
        if x.op == "decl" and ".shared" in x.ops[0]:
            m = re.search(r"([A-Za-z0-9_$]+)\s*\[", x.ops[0])
            if m:
                shared_syms.add(m.group(1))
    short_sym = {s: (re.search(r"(smem[A-Za-z]*|[A-Za-z_]+)$", s).group(1) if re.search(r"(smem[A-Za-z]*)$", s)
                     else s[-24:]) for s in shared_syms}


    # ---------------- flow-sensitive engine: reaching definitions + gated implicit flow ----------------
    def dests_srcs(x):
        op, ops = x.op, x.ops
        base = op.split(".")[0]
        if base in ("st", "red") or op.startswith("bar") or op.startswith("barrier") or base in (
                "bra", "ret", "exit", "membar", "fence", "trap", "decl"):
            return [], ops
        if not ops:
            return [], []
        return regs_in(ops[0]), ops[1:]

    live = [x for x in ins if x.block in reach and x.op != "decl"]
    defs = []                      # def id -> (ins idx, reg, predicated)
    defs_at = defaultdict(list)    # ins idx -> def ids
    defmask = defaultdict(int)
    for x in live:
        dl, _ = dests_srcs(x)
        for r in dl:
            d = len(defs)
            defs.append((x.idx, r, x.guard is not None))
            defs_at[x.idx].append(d)
            defmask[r] |= 1 << d
    GEN, KILL = {}, {}
    for b in rnodes:
        if b == EXIT:
            continue
        g = k = 0
        for i in range(*blocks[b]):
            for d in defs_at.get(i, ()):
                _, r, pr = defs[d]
                if not pr:
                    g &= ~defmask[r]
                    k |= defmask[r]
                g |= 1 << d
        GEN[b], KILL[b] = g, k
    IN = {b: 0 for b in GEN}
    OUT = {b: GEN[b] for b in GEN}
    ch = True
    while ch:
        ch = False
        for b in GEN:
            i_ = 0
            for p in preds[b]:
                if p in OUT:
                    i_ |= OUT[p]
            o_ = GEN[b] | (i_ & ~KILL[b])
            if i_ != IN[b] or o_ != OUT[b]:
                IN[b], OUT[b] = i_, o_
                ch = True
    # reaching defs per (ins idx, reg) use
    use_rd = {}
    for b in GEN:
        cur = {}  # reg -> mask of reaching defs at this point (only regs touched in block)
        for i in range(*blocks[b]):
            x = ins[i]
            if x.op == "decl":
                continue
            toks = [t for t in x.ops] + ([x.guard] if x.guard else [])
            dl, _ = dests_srcs(x)
            for j, t in enumerate(toks):
                if j == 0 and dl and x.op.split(".")[0] not in ("st", "red"):
                    # destination operand: registers inside a destination token are not uses
                    continue
                for r in regs_in(t):
                    if r in SPECIAL:
                        continue
                    m = cur.get(r)
                    if m is None:
                        m = IN[b] & defmask.get(r, 0)
                    use_rd[(i, r)] = m
            for d in defs_at.get(i, ()):
                _, r, pr = defs[d]
                m = cur.get(r)
                if m is None:
                    m = IN[b] & defmask.get(r, 0)
                cur[r] = (m | (1 << d)) if pr else (1 << d)

    # cub's float <-> ordered-bits twiddle (RAFT): k' = k ^ (k <s 0 ? 0xFFFFFFFF : 0x80000000) on load and
    # k = k' ^ (k' <s 0 ? 0x80000000 : 0xFFFFFFFF) on store. Recognised only in exactly this shape (the mask has a
    # single reaching definition, a selp of the two constants on a predicate that is setp.lt.s32 of the SAME key
    # definition against 0). Treated as a key -> key move; that the map is an order-preserving bijection of the IEEE
    # total order is checked exhaustively over all 2^32 patterns by twiddle_check.py.
    twiddle, twiddle_sign = set(), set()
    if TWIDDLE:
        def single_def(i, r):
            m = use_rd.get((i, r), 0)
            return (m.bit_length() - 1) if m and (m & (m - 1)) == 0 else None
        for x in live:
            if x.op != "xor.b32" or len(x.ops) != 3:
                continue
            for mreg, kreg in ((x.ops[1], x.ops[2]), (x.ops[2], x.ops[1])):
                dm = single_def(x.idx, mreg)
                if dm is None:
                    continue
                sx = ins[defs[dm][0]]
                if not sx.op.startswith("selp.b32") or sorted(sx.ops[1:3]) != ["-1", "-2147483648"]:
                    continue
                dp = single_def(sx.idx, sx.ops[3])
                if dp is None:
                    continue
                px = ins[defs[dp][0]]
                if px.op != "setp.lt.s32" or px.ops[1] != kreg or px.ops[2] != "0":
                    continue
                if use_rd.get((px.idx, kreg)) != use_rd.get((x.idx, kreg)):
                    continue
                twiddle.add(x.idx)
                twiddle_sign.add(px.idx)
                break

    def bits(m):
        while m:
            low = m & -m
            yield low.bit_length() - 1
            m ^= low

    DL = defaultdict(frozenset)       # def id -> labels
    cell = defaultdict(frozenset)     # memory cell -> labels stored
    ctrl = defaultdict(frozenset)     # block -> labels of the predicates of all (transitively) controlling branches
    pred_uniform = {}                 # predicate register -> produced by vote (warp-uniform)

    def reg_labels(i, r):
        m = use_rd.get((i, r), 0)
        s = set()
        n = 0
        for d in bits(m):
            s |= DL[d]
            n += 1
        if n > 1:
            # several definitions reach: which one does is decided by the branches controlling their blocks
            for d in bits(m):
                s |= ctrl[ins[defs[d][0]].block]
                if defs[d][2]:
                    s |= reg_labels(defs[d][0], ins[defs[d][0]].guard)
        return s

    def tok_labels(i, tok, as_address=False):
        s = set()
        t = tok.strip()
        if t.startswith("[") and t.endswith("]"):
            t = t[1:-1]
        for sp, lab in SPECIAL.items():
            if sp in t:
                s.add(lab)
                if lab in ("tid", "lane"):
                    s.add("NUs")  # differs between the lanes of a warp through thread-index arithmetic
        for r in regs_in(t):
            if r in SPECIAL:
                continue
            s |= reg_labels(i, r)
        for sym in shared_syms:
            if sym in t:
                s.add("sym:" + short_sym[sym])
        m = re.search(r"([A-Za-z0-9_$]+_param_\d+)(\+(\d+))?", t)
        if m and not as_address:
            s |= param_label(m.group(1), int(m.group(3) or 0))
        elif m:
            s.add("param")
        return s

    mem_ops = ("ld", "st", "atom", "red")

    def addr_tok(x):
        for o in x.ops:
            if o.startswith("["):
                return o
        return None

    def space(x):
        for sp in ("shared", "global", "local", "param", "const"):
            if "." + sp in x.op:
                return sp
        return "generic"

    def cells_for(x, alabels):
        sp = space(x)
        if sp == "shared":
            syms = [l for l in alabels if l.startswith("sym:")]
            return [("shared", s) for s in syms] if syms else ([("shared", "sym:" + short_sym[s]) for s in shared_syms]
                                                                or [("shared", "?")])
        if sp in ("global", "generic"):
            ps = [l for l in alabels if l.startswith("ptr")]
            return [("global", p) for p in ps] if ps else [("global", "?")]
        return [(sp, "?")]

    glob_role = roles["global_roles"]

    def load_labels(c):
        kind, key = c
        s = set(cell[c])
        if kind == "global":
            r = glob_role.get(key)
            if r in ("K", "I"):
                s.add(r)
            elif r not in ("out", "struct"):
                s |= {"K", "I"}
        if kind not in ("global", "shared"):
            s |= {"K", "I"}
        return s

    changed = True
    it = 0
    while changed and it < 100:
        changed = False
        it += 1
        for b in rnodes:
            if b == EXIT:
                continue
            s = set()
            for br in cdep.get(b, ()):
                last = ins[blocks[br][1] - 1]
                if last.guard:
                    s |= reg_labels(last.idx, last.guard)
                s |= ctrl[br]
            fs = frozenset(s)
            if fs != ctrl[b]:
                ctrl[b] = fs
                changed = True
        for x in live:
            base = x.op.split(".")[0]
            dl, srcs = dests_srcs(x)
            g = reg_labels(x.idx, x.guard) if x.guard else set()
            if base in mem_ops:
                a = addr_tok(x)
                al = tok_labels(x.idx, a, as_address=True) if a else set()
                if base in ("ld", "atom"):
                    if space(x) == "param":
                        val = tok_labels(x.idx, a) - {"param"}
                    else:
                        val = set(al)
                        for c in cells_for(x, al):
                            val |= load_labels(c)
                    if base == "atom":
                        for o in x.ops[2:]:
                            val |= tok_labels(x.idx, o)
                    val |= g
                    for d in defs_at.get(x.idx, ()):
                        nv = DL[d] | frozenset(val)
                        if nv != DL[d]:
                            DL[d] = nv
                            changed = True
                if base in ("st", "atom", "red"):
                    data = set()
                    for o in x.ops[1:] if base != "st" else x.ops:
                        if not o.startswith("["):
                            data |= tok_labels(x.idx, o)
                    data |= al | g | set(ctrl[x.block])
                    for c in cells_for(x, al):
                        nv = cell[c] | frozenset(data)
                        if nv != cell[c]:
                            cell[c] = nv
                            changed = True
                continue
            if not dl:
                continue
            src = set()
            for o in srcs:
                src |= tok_labels(x.idx, o)
            if base in ("setp", "set"):
                # a comparison of key / index values yields only its outcome; a comparison of anything computed
                # from them by arithmetic (KA) is not a comparison outcome and keeps KA
                out = (src - {"K", "I"}) | ({"O"} if src & {"K", "I"} else set())
                if src & {"K", "I"} and src & {"NUs", "NUo"}:
                    out |= {"NUo"}   # per-lane keys -> per-lane outcome (may diverge within a warp)
            elif base in ("min", "max") and src & {"K", "I"}:
                # compare-and-select: the result is one of the operands, chosen by a comparison outcome
                out = src | {"O"}
            elif x.idx in twiddle:
                out = src            # order-preserving bijection of the key (see above)
            elif KEYFORM and x.op in KEYFORM and src & {"K"} and not (src & {"I", "O", "KA"}):
                # key formation. In l2SelectMinK the selector's key is v = fl(n_j + p_j),
                # computed once from two loaded values before any comparison; treat v as the key (K).
                out = src
                KEYFORM_SEEN[x.op] = KEYFORM_SEEN.get(x.op, 0) + 1
            elif src & {"K", "I"} and not MOVE_LIKE.match(x.op):
                out = src | {"KA"}
            else:
                out = src
            if base == "vote":
                out = out - {"NUs", "NUo"}   # a vote / ballot result is the same in every participating lane
            if x.op.startswith("shfl.sync.idx") and len(x.ops) >= 4 and \
                    not ({"NUs", "NUo"} & (tok_labels(x.idx, x.ops[2]) | tok_labels(x.idx, x.ops[3]))):
                out = out - {"NUs", "NUo"}   # broadcast from one lane chosen uniformly
            out |= g
            for d in defs_at.get(x.idx, ()):
                nv = DL[d] | frozenset(out)
                if nv != DL[d]:
                    DL[d] = nv
                    changed = True

    # ---- sinks
    viol = defaultdict(list)
    odep = defaultdict(list)
    struct_deps = defaultdict(lambda: defaultdict(int))
    key_use = defaultdict(int)
    key_vs_nonkey = []
    idx_use = defaultdict(int)
    out_use = defaultdict(int)
    counts = defaultdict(int)
    for x in ins:
        if x.block not in reach or x.op == "decl":
            continue
        base = x.op.split(".")[0]
        opk = x.op
        # S5 inventory
        dl, srcs = dests_srcs(x)
        operand_labels = set()
        for o in (x.ops if base in ("st", "red") else srcs):
            operand_labels |= tok_labels(x.idx, o) if not o.startswith("[") else set()
        if base in ("setp", "set") and "K" in operand_labels:
            # a comparison of a key with something that is not a key (constant / index arithmetic)
            nk = [o for o in srcs if "K" not in tok_labels(x.idx, o)]
            if nk:
                key_vs_nonkey.append({"ins": x.text, "twiddle_sign_test": x.idx in twiddle_sign})
        if x.idx in twiddle:
            key_use["xor.b32 (cub twiddle, recognised)"] += 1
        elif "K" in operand_labels:
            key_use[opk] += 1
        if "I" in operand_labels:
            idx_use[opk] += 1
        if "O" in operand_labels:
            out_use[opk] += 1
        if base in ("ld", "st", "atom", "red"):
            a = addr_tok(x)
            al = (tok_labels(x.idx, a, as_address=True) - {'param'}) if a else set()
            sp = space(x)
            counts[f"{base}.{sp}"] += 1
            kind = f"S1 address {base}.{sp}"
            if al & VAL:
                viol[kind].append(x.text)
            elif "O" in al:
                odep[kind].append(x.text)
            struct_deps[kind][",".join(sorted(l for l in al if l not in DATA and l not in ("NUs", "NUo") and not l.startswith("sym:")))] += 1
        if base == "shfl":
            counts["shfl"] += 1
            for nm, o in zip(("lane", "clamp", "mask"), x.ops[2:5]):
                l = tok_labels(x.idx, o)
                kind = f"S2 shfl {nm}"
                if l & VAL:
                    viol[kind].append(x.text)
                elif "O" in l:
                    odep[kind].append(x.text)
                imm = not regs_in(o)
                struct_deps[kind]["imm" if imm else ",".join(sorted(l - {"NUs"})) or "const-reg"] += 1
        if base in ("vote", "bar", "barrier", "match", "redux") or x.op.startswith("bar"):
            counts[x.op] += 1
            ol = set()
            for o in (x.ops[1:] if base in ("vote", "match", "redux") else x.ops):
                ol |= tok_labels(x.idx, o)
            if base in ("vote", "match", "redux"):
                ol = tok_labels(x.idx, x.ops[-1]) if x.ops else set()  # member mask only; the voted value may be data
            kind = f"S2 {x.op} operands"
            if ol & DATA:
                viol[kind].append(x.text)
        # S4: control dependence of collectives
        coll = base in ("shfl", "vote", "match", "redux") or x.op.startswith("bar")
        if coll:
            # every controlling branch (transitively) of this block
            seen, st, ctl = set(), list(cdep.get(x.block, ())), []
            while st:
                br = st.pop()
                if br in seen:
                    continue
                seen.add(br)
                ctl.append(br)
                st.extend(cdep.get(br, ()))
            cta = x.op.startswith("bar.sync") or x.op.startswith("barrier") or x.op == "bar"
            for br in ctl:
                last = ins[blocks[br][1] - 1]
                pl = reg_labels(last.idx, last.guard) if last.guard else set()
                uni = "NUo" not in pl
                kind = "S4 " + ("bar.sync" if cta else "warp collective") + " control"
                if pl & VAL:
                    viol[kind].append(f"{x.text}  <- {last.text}")
                elif ("O" in pl or "NUo" in pl) and (cta or not uni):
                    viol[kind].append(f"{x.text}  <- {last.text} (non-uniform outcome branch)")
                elif "O" in pl:
                    struct_deps[kind]["O via vote/ballot (warp-uniform)" + (
                        "; + thread-index terms (uniformity argued, synccheck)" if "NUs" in pl else "")] += 1
                else:
                    struct_deps[kind][",".join(sorted(pl - {"NUs"})) + (
                        " [lane-varying form: uniformity argued, synccheck]" if "NUs" in pl else "") or "const"] += 1
            if x.guard:
                pl = reg_labels(x.idx, x.guard)
                if pl & DATA:
                    viol["S4 predicated collective"].append(x.text)
    # S3 loop exits / back edges
    loop_report = []
    for b in sorted(loop_ctrl):
        last = ins[blocks[b][1] - 1]
        pl = reg_labels(last.idx, last.guard) if last.guard else set()
        pass  # trip count = the predicate values; whether the loop is reached at all is S4
        kind = "S3 loop exit/back-edge predicate"
        if pl & VAL:
            viol[kind].append(last.text)
        elif "O" in pl:
            odep[kind].append(last.text)
        struct_deps[kind][",".join(sorted(pl - {"NUs"})) or "const"] += 1
        loop_report.append({"branch": last.text, "labels": sorted(pl)})
    # all conditional branches: classification
    br_class = defaultdict(int)
    for b in rnodes:
        if b == EXIT:
            continue
        last = ins[blocks[b][1] - 1]
        if last.op.startswith("bra") and last.guard:
            pl = reg_labels(last.idx, last.guard)
            if pl & VAL:
                br_class["value (violation)"] += 1
                viol["branch on raw value"].append(last.text)
            elif "O" in pl:
                br_class["outcome, warp-uniform" if "NUo" not in pl else "outcome, divergent"] += 1
            else:
                br_class["structural (" + ",".join(sorted(pl - {"NUs"})) + (", lane-varying" if "NUs" in pl else ", warp-uniform") + ")"] += 1
    allowed_key_ops = re.compile(r"^(mov|selp|shfl|ld|st|setp|cvta|min|max|xor\.b32 \(cub twiddle)\b")
    nonmove_key_ops = {op: c for op, c in key_use.items() if not allowed_key_ops.match(op)}
    return {
        "kernel": name,
        "instructions": sum(1 for x in ins if x.op != "decl"),
        "blocks": nb, "loops": len(loops), "fixpoint_iterations": it,
        "counts": dict(counts),
        "violations": {k: v[:5] for k, v in viol.items()},
        "n_violations": sum(len(v) for v in viol.values()),
        "outcome_dependent": {k: {"count": len(v), "examples": v[:3]} for k, v in odep.items()},
        "n_outcome_dependent": sum(len(v) for v in odep.values()),
        "structural_dependence": {k: dict(v) for k, v in struct_deps.items()},
        "branches": dict(br_class),
        "loop_control": loop_report,
        "key_consumers": dict(key_use), "key_consumers_not_move_select_shuffle_ldst_compare": nonmove_key_ops,
        "index_consumers": dict(idx_use), "outcome_consumers": dict(out_use),
        "twiddles_recognised": len(twiddle),
        "key_vs_nonkey_comparisons": len(key_vs_nonkey),
        "key_vs_nonkey_not_twiddle_sign_tests": [k_["ins"] for k_ in key_vs_nonkey if not k_["twiddle_sign_test"]][:10],
        "shared_cells": {f"{k[0]}:{k[1]}": sorted(v) for k, v in cell.items()},
    }


FAISS_ROLES = {
    "blockSelect": {"param_roles": {0: "tensor:in", 1: "tensor:outK", 2: "tensor:outV", 3: "K", 4: "I", 5: "k"},
                    "global_roles": {"ptr0": "K", "ptr1": "out", "ptr2": "out"}},
    "blockSelectPair": {"param_roles": {0: "tensor:inK", 1: "tensor:inV", 2: "tensor:outK", 3: "tensor:outV",
                                        4: "K", 5: "I", 6: "k"},
                        "global_roles": {"ptr0": "K", "ptr1": "I", "ptr2": "out", "ptr3": "out"}},
}


def faiss_roles(name):
    return FAISS_ROLES["blockSelectPair" if "blockSelectPair" in name else "blockSelect"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptx", nargs="+", required=True)
    ap.add_argument("--entry-regex", required=True)
    ap.add_argument("--roles", default="faiss")
    ap.add_argument("--roles-json", default=None, help="json file: {kernel-regex: roles} for --roles custom")
    ap.add_argument("--label", default="")
    ap.add_argument("--twiddle", action="store_true", help="recognise cub's float twiddle as a key move")
    ap.add_argument("--key-forming-op", action="append", default=[], help="ops that form the key")
    ap.add_argument("--tensor-layout", default="faiss", help="faiss (Tensor.cuh) | shim (c1h_driver.cu)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global TENSOR_LAYOUT, TWIDDLE
    TENSOR_LAYOUT = a.tensor_layout
    global KEYFORM
    KEYFORM = set(a.key_forming_op)
    TWIDDLE = a.twiddle
    t0 = time.time()
    res = []
    custom = json.load(open(a.roles_json)) if a.roles_json else None
    for f in a.ptx:
        for name, params, body in extract_kernels(f, a.entry_regex):
            if a.roles == "faiss":
                roles = faiss_roles(name)
            else:
                roles = None
                for rx, r in custom.items():
                    if re.search(rx, name):
                        roles = {"param_roles": {int(k): v for k, v in r["param_roles"].items()},
                                 "global_roles": r["global_roles"]}
                        break
            r = analyse_kernel(name, params, body, roles)
            r["ptx_file"] = os.path.basename(f)
            r["ptx_sha256"] = hashlib.sha256(open(f, "rb").read()).hexdigest()
            res.append(r)
    dem = demangle([r["kernel"] for r in res])
    for r, d in zip(res, dem):
        r["demangled"] = d
    out = {
        "provenance": {"script": os.path.abspath(__file__), "args": sys.argv[1:], "date": time.strftime("%F %T"),
                       "label": a.label, "seconds": round(time.time() - t0, 1)},
        "n_kernels": len(res),
        "n_kernels_with_violations": sum(1 for r in res if r["n_violations"]),
        "n_kernels_with_outcome_dependent_sinks": sum(1 for r in res if r["n_outcome_dependent"]),
        "key_forming_ops_treated_as_key": sorted(KEYFORM),
        "key_forming_ops_seen": sorted(KEYFORM_SEEN),
        "kernels": res,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for r in res:
        print(f"{r['demangled'][:90]:90s} ins={r['instructions']:6d} viol={r['n_violations']} odep={r['n_outcome_dependent']}"
              f" br={r['branches']}")


if __name__ == "__main__":
    main()
