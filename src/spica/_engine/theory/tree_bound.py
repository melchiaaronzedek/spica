"""Tree-independent accumulation lemma (round 4): one statement reconciling the theory audit
(H <= 4(d'-1)) and the cuBLAS SASS study (
e^{(d-1)c} - 1, c = 2^-F + 2^-23). The audit's version is the F = 23 instance of the SASS one; the decision is to
state the parametrised form (cleaner proof: no node-count step) and to certify with F = 23, which the shipped margin
gamma_d(2^-22) provably covers.

Lemma (any summation tree). Let acc be the root of ANY summation tree over the products p_i = q~_i x~_i, d' of
them nonzero. A node operand is "nonzero" when its subtree holds a nonzero product. Assume every node v with
m_v >= 2 nonzero operands y^_k returns y^ with |y^ - sum_k y^_k| <= (m_v - 1) c sum_k |y^_k|, c = 2^-F + 2^-23,
and every node with <= 1 nonzero operand returns it exactly. Then
    |acc - sum_i p_i| <= (e^{(d'-1) c} - 1) sum_i |p_i|.
Hypotheses hold for (i) a multi-term adder that aligns its operands to the largest exponent keeping F >= 23
fraction bits by truncation and normalises to fp32 by truncation (alignment loses < 2^-F max|y| per non-largest
operand, normalisation < 2^-23 sum|y|; the largest operand and a lone operand are exact; zeros lose nothing) --
Hopper F = 25, Ampere 24, Volta 23 (Fasi et al.; Khattak-Mikaitis; MMA-Sim); (ii) an IEEE fp32 RN addition of m
operands (split-K / segment-K partial sums, FADD): error <= 2^-24 sum|y| <= (m-1) c sum|y|.
Proof. Induction over the tree with W(v) = (m_v - 1)c [m_v >= 2] + max over nonzero children W(child):
|y^_v - y_v| <= (m_v-1)c sum|y^_k| + sum |y^_k - y_k| <= (1 + (m_v-1)c) e^{W_max} S_v - S_v <= (e^{W(v)} - 1) S_v,
S_v = sum |p| below v (using |y^_k| <= e^{W_k} S_k). On any root-to-leaf path the other nonzero operands of the
path's nodes are disjoint subtrees with >= 1 nonzero product each, plus the path's own leaf: sum (m_v - 1) <= d'-1.
With F = 23, c = 2^-22 = 4 u_s and the bound is e^{4(d'-1) u_s} - 1 <= gamma_d(2^-22) = 4 d u_s / (1 - 4 d u_s)
(1/(1-x) >= e^x), the code's acc_term. So the certificate is valid for any tree cuBLAS or Triton uses: any kernel,
block size, k order, zero padding, split-K / segment-K with fp32 reductions. (The audit's form: node bound
2 m u_s sum|y| and weighted height H = sum 2 m_v <= 4(d'-1) along any path -- the same numbers for F = 23.)

Checks (exact rationals, fractions.Fraction):
  A. structural: random trees, k-loop chains (b = 4..32, padded), split-K trees (S slices + sequential / pairwise
     / single-node reduction), sequential chains: max over paths of sum (m_v - 1) / (d'-1) (must be <= 1) and the
     audit's H / (4(d'-1)); how often the old padded count H_full (zeros counted) exceeds 4d.
  B. arithmetic: the same tree families evaluated with a bit-exact truncating multi-term adder with F in
     {23, 24, 25} fraction bits (truncation toward zero, and toward -inf = two's complement) and RN fp32 reduction
     nodes, on fp16 x fp16 products (normal and subnormal fp16, zeros, near-cancellation): per-node ratio
     |err| / ((m-1) c sum|y|), lone-operand exactness, root ratio |acc - sum p| / ((e^{(d'-1)c} - 1) sum|p|), and
     the smallest nonzero |node value| (no fp32 underflow: products are multiples of 2^-48).
  C. margins: the code's bound (twinflat/bounds.py combine, gamma_d(2^-22)) and the paper's budget
     (code/theory/bounds.py, H = 4d) vs the any-tree alpha with F = 23 and F = 25, unit vectors, per d.

Usage: python tree_bound.py [--out theory_tree_bound.json] [--quick]
CPU only, no data.
"""
import argparse
import datetime
import importlib.util
import json
import math
import os
import random
import sys
import time
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
US = 2.0 ** -24
FUS = F(1, 2 ** 24)
DS = (96, 100, 128, 200, 512, 768, 960, 4096)



def _code_hash_fields():
    """code-version fields (bench/prov.py hash_fields: twinflat_code_sha256, code_hash, frozen_release_hash)"""
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "prov.py")
    try:
        spec = importlib.util.spec_from_file_location("_prov_hash", p)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        return m.hash_fields()
    except Exception as e:  # noqa: BLE001
        return {"twinflat_code_sha256": None, "code_hash_error": repr(e)}

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ── trees: ("leaf", i) or ("node", kind, [children]); kind in {"bfma", "rn"} ──
def k_loop(idx, b):
    """accumulator fed back as the addend of every block FMA of b products (Triton tl.dot / cuBLAS k-loop)"""
    acc = None
    for k in range(0, len(idx), b):
        leaves = [("leaf", i) for i in idx[k:k + b]]
        acc = ("node", "bfma", leaves if acc is None else [acc] + leaves)
    return acc


def split_k(idx, b, S, red):
    """S k-slices, each its own k-loop, then a reduction of the S fp32 partial sums"""
    n = len(idx)
    cuts = sorted(random.sample(range(1, n), S - 1)) if S > 1 else []
    parts = [k_loop(idx[a:c], b) for a, c in zip([0] + cuts, cuts + [n])]
    if red == "seq":                       # sequential fp32 RN adds (m = 2 nodes)
        t = parts[0]
        for p in parts[1:]:
            t = ("node", "rn", [t, p])
        return t
    if red == "pair":                      # pairwise RN tree
        while len(parts) > 1:
            parts = [("node", "rn", parts[i:i + 2]) if i + 1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        return parts[0]
    return ("node", "rn", parts)           # one rounding of the exact sum of S partials


def rand_tree(idx):
    nodes = [("leaf", i) for i in idx]
    while len(nodes) > 1:
        m = random.randint(2, min(len(nodes), 18))
        random.shuffle(nodes)
        kids, nodes = nodes[:m], nodes[m:]
        nodes.append(("node", random.choice(["bfma", "rn"]), kids))
    return nodes[0]


def seq_chain(idx):
    t = ("leaf", idx[0])
    for i in idx[1:]:
        t = ("node", "rn", [t, ("leaf", i)])
    return t


def heights(t, nz):
    """(W, H_nz, H_full, has_nonzero_leaf): W = max over paths of sum (m_v - 1) (the lemma), H_nz = the audit's
    weighted height sum 2 m_v, both counting structurally nonzero operands only (nodes with <= 1 weigh 0); H_full is
    the padded count of Assumption 1 (every operand, zeros included)"""
    if t[0] == "leaf":
        return 0, 0, 0, bool(nz[t[1]])
    hs = [heights(c, nz) for c in t[2]]
    live = [h for h in hs if h[3]]
    m = len(live)
    w = (m - 1 if m >= 2 else 0) + (max(h[0] for h in live) if live else 0)
    h_nz = (2 * m if m >= 2 else 0) + (max(h[1] for h in live) if live else 0)
    h_full = 2 * len(hs) + max(h[2] for h in hs)
    return w, h_nz, h_full, m > 0


def make_tree(fam, idx):
    if fam[0] == "kloop":
        return k_loop(idx, fam[1])
    if fam[0] == "splitk":
        return split_k(idx, fam[1], fam[2], fam[3])
    if fam[0] == "random":
        return rand_tree(idx)
    return seq_chain(idx)


def families(n):
    fams = [("kloop", b) for b in (4, 8, 16, 32)] + [("random",), ("chain",)]
    for S in (2, 3, 4, 8):
        if S < n:
            fams += [("splitk", 16, S, r) for r in ("seq", "pair", "one")]
    return fams


# ── arithmetic models ──
def _expo(v):
    a = abs(v)
    e = math.frexp(float(a))[1] - 1
    while a >= F(2) ** (e + 1):
        e += 1
    while a < F(2) ** e:
        e -= 1
    return e


def _trunc(v, ulp, floor_mode):
    n = v / ulp
    if floor_mode:
        return F(math.floor(n)) * ulp
    return F(math.floor(abs(n))) * ulp * (1 if v >= 0 else -1)


def rn32(v):
    if v == 0:
        return F(0)
    a = abs(v)
    ulp = F(2) ** -149 if a < F(2) ** -126 else F(2) ** (_expo(a) - 23)
    n = a / ulp
    f = math.floor(n)
    r = n - f
    f = f + 1 if (r > F(1, 2) or (r == F(1, 2) and f % 2)) else f
    return f * ulp if v > 0 else -f * ulp


def node_bfma(ys, extra, floor_mode):
    """block FMA: align every operand to the largest exponent e keeping 24 + extra bits below 2^(e+1) (truncation
    toward zero, or toward -inf = two's complement), exact sum, normalise to 24 bits (same truncation)"""
    nzv = [y for y in ys if y != 0]
    if not nzv:
        return F(0)
    e = _expo(max(abs(y) for y in nzv))
    ulp = F(2) ** (e - 23 - extra)
    s = sum(_trunc(y, ulp, floor_mode) for y in ys)
    if s == 0:
        return F(0)
    return _trunc(s, F(2) ** (_expo(s) - 23), floor_mode)


def evaluate(t, p, cfg, st):
    """cfg = (F - 23, floor_mode)"""
    """value of tree t on products p; records per-node bound ratios in st"""
    if t[0] == "leaf":
        return p[t[1]], abs(p[t[1]])
    vals = [evaluate(c, p, cfg, st) for c in t[2]]
    ys = [v[0] for v in vals]
    s1 = sum(v[1] for v in vals)                      # sum |p| over the subtree
    out = node_bfma(ys, *cfg) if t[1] == "bfma" else rn32(sum(ys))
    exact = sum(ys)
    m = sum(1 for y in ys if y != 0)
    if m <= 1:
        st["single_nonexact"] += out != exact
    else:
        c = F(1, 2 ** (23 + cfg[0])) + F(1, 2 ** 23)
        den = (m - 1) * c * sum(abs(y) for y in ys)
        st["node_ratio"] = max(st["node_ratio"], float(abs(out - exact) / den))
        st["node_ratio_audit"] = max(st.get("node_ratio_audit", 0.0),
                                     float(abs(out - exact) / (2 * m * FUS * sum(abs(y) for y in ys))))
    if out != 0:
        st["min_abs_node"] = min(st["min_abs_node"], abs(out))
    st["nodes"] += 1
    return out, s1


def fp16_random():
    r = random.random()
    if r < 0.15:                                       # fp16 subnormal
        v = F(random.randint(1, 1023), 2 ** 24)
    else:
        v = F(random.randint(1024, 2047), 1024) * F(2) ** random.randint(-14, 6)
    return v * random.choice((-1, 1))


def products(d, DP, zero_frac, cancel):
    p = []
    for i in range(DP):
        if i >= d or random.random() < zero_frac:
            p.append(F(0))
        else:
            p.append(fp16_random() * fp16_random())
    if cancel:                                         # near-cancellation of the whole sum
        nzi = [i for i in range(d) if p[i] != 0]
        if len(nzi) >= 2:
            j = nzi[-1]
            p[j] = 0
            tot = sum(p)
            # nearest fp16 x fp16 product to -tot is not needed: any exact product of two fp16 values close to it
            # works; use -tot rounded to an 11-bit significand times an fp16 power of two (still a product)
            if tot != 0:
                e = _expo(tot)
                ulp = F(2) ** (e - 10)
                c = -F(round(tot / ulp)) * ulp
                if F(2) ** -38 <= abs(c) <= F(2) ** 30:
                    p[j] = c
    return p


def check_structure(trials, seed=0):
    random.seed(seed)
    worst = dict(ratio=0.0, fam=None, d=None)
    worst_h = 0.0
    full_viol = {}
    fam_worst = {}
    for t in range(trials):
        d = random.choice(list(range(2, 70)) + list(DS))
        pad = random.choice((1, 32, 64))
        DP = pad * (-(-d // pad))
        zf = random.choice((0.0, 0.0, 0.1, 0.5))
        nz = [i < d and (random.random() >= zf) for i in range(DP)]
        dn = sum(nz)
        if dn < 2:
            continue
        for fam in families(DP):
            tree = make_tree(fam, list(range(DP)))
            w, h_nz, h_full, _ = heights(tree, nz)
            worst_h = max(worst_h, h_nz / (4 * (dn - 1)))
            r = w / (dn - 1)
            key = fam[0] if fam[0] != "splitk" else f"splitk_{fam[3]}"
            fam_worst[key] = max(fam_worst.get(key, 0.0), r)
            if r > worst["ratio"]:
                worst = dict(ratio=r, fam=list(map(str, fam)), d=d, d_nonzero=dn, DP=DP)
            if h_full > 4 * d:
                full_viol[key] = full_viol.get(key, 0) + 1
    return dict(trials=trials, max_W_over_dm1=worst, max_W_by_family=fam_worst, max_auditH_over_4dm1=worst_h,
                padded_count_H_full_gt_4d=full_viol,
                note="W = max path sum (m_v - 1) <= d'-1 and the audit's H <= 4(d'-1) for every tree (ratio <= 1; = 1 "
                     "for the sequential chain); the padded count H_full of Assumption 1 exceeds 4d for some (d, "
                     "padding, family), which the lemma makes moot")


def check_arith(per_d, seed=1):
    random.seed(seed)
    rows = []
    for d in DS:
        n_tr = per_d if d <= 512 else max(1, per_d // 4) if d <= 960 else max(1, per_d // 12)
        st_all = dict(node_ratio=0.0, node_ratio_audit=0.0, root_ratio=0.0, root_ratio_dm1=0.0,
                      root_ratio_F23_alpha=0.0, single_nonexact=0, nodes=0, min_abs_node=F(2) ** 200, trees=0,
                      max_rel_err_sum_abs=0.0, by_F={})
        for t in range(n_tr):
            DP = 32 * (-(-d // 32))
            p = products(d, DP, random.choice((0.0, 0.2)), random.random() < 0.4)
            dn = sum(1 for v in p if v != 0)
            if dn < 2:
                continue
            nz = [v != 0 for v in p]
            S1 = sum(abs(v) for v in p)
            for fam in random.sample(families(DP), 4) + [("kloop", 16)]:
                tree = make_tree(fam, list(range(DP)))
                w = heights(tree, nz)[0]
                for cfg in ((0, False), (0, True), (random.choice((1, 2)), random.random() < 0.5)):
                    st = dict(node_ratio=0.0, single_nonexact=0, nodes=0, min_abs_node=F(2) ** 200)
                    acc, _ = evaluate(tree, p, cfg, st)
                    err = abs(acc - sum(p))
                    c = 2.0 ** -(23 + cfg[0]) + 2.0 ** -23
                    key = f"F{23 + cfg[0]}_{'floor' if cfg[1] else 'rz'}"
                    bf = st_all["by_F"].setdefault(key, dict(node_ratio=0.0, root_ratio_dm1=0.0, trees=0))
                    bf["node_ratio"] = max(bf["node_ratio"], st["node_ratio"]); bf["trees"] += 1
                    st_all["node_ratio"] = max(st_all["node_ratio"], st["node_ratio"])
                    st_all["node_ratio_audit"] = max(st_all["node_ratio_audit"], st.get("node_ratio_audit", 0.0))
                    st_all["single_nonexact"] += st["single_nonexact"]
                    st_all["nodes"] += st["nodes"]
                    st_all["min_abs_node"] = min(st_all["min_abs_node"], st["min_abs_node"])
                    st_all["trees"] += 1
                    a_w = math.expm1(w * c)
                    a_d = math.expm1((dn - 1) * c)
                    a_23 = math.expm1(4 * (dn - 1) * US)
                    st_all["root_ratio"] = max(st_all["root_ratio"], float(err / S1) / a_w if a_w else 0.0)
                    st_all["root_ratio_dm1"] = max(st_all["root_ratio_dm1"], float(err / S1) / a_d)
                    st_all["root_ratio_F23_alpha"] = max(st_all["root_ratio_F23_alpha"], float(err / S1) / a_23)
                    bf["root_ratio_dm1"] = max(bf["root_ratio_dm1"], float(err / S1) / a_d)
                    st_all["max_rel_err_sum_abs"] = max(st_all["max_rel_err_sum_abs"], float(err / S1))
        m = st_all.pop("min_abs_node")
        st_all["min_abs_nonzero_node_log2"] = math.log2(float(m)) if m < F(2) ** 200 else None
        st_all["no_fp32_underflow"] = m >= F(2) ** -126
        rows.append(dict(d=d, **st_all))
        print(f"  arith d={d:5d}: trees {st_all['trees']:4d} nodes {st_all['nodes']:7d} node_ratio "
              f"{st_all['node_ratio']:.3f} root/alpha(W) {st_all['root_ratio']:.3f} root/alpha((d'-1)c) "
              f"{st_all['root_ratio_dm1']:.3f} single-nonexact {st_all['single_nonexact']} "
              f"min|node| 2^{st_all['min_abs_nonzero_node_log2']:.1f}", flush=True)
    return rows


def margins():
    tb = _load("twinflat_bounds_now", os.path.join(HERE, "..", "twinflat", "bounds.py"))
    old_path = os.path.join(HERE, "..", "..", "backups", "twinflat_before_theoryfix", "bounds.py")
    ob = _load("twinflat_bounds_before", old_path) if os.path.exists(old_path) else None
    th = _load("theory_bounds_now", os.path.join(HERE, "bounds.py"))
    rows = []
    for d in DS:
        dq = tb.apriori_dnorm("fp16", d, 1.0)
        g_cur = tb.acc_term("fp16", d)                         # gamma_d(2^-22) = 4du/(1-4du)
        g_tree = math.expm1(4 * (d - 1) * US)                  # any tree, F = 23 (c = 2^-22), d' <= d
        g_f25 = math.expm1((d - 1) * (2.0 ** -25 + 2.0 ** -23))  # any tree, Hopper F = 25 (not used by the code)
        r = dict(d=d, alpha_code=g_cur, alpha_tree=g_tree, alpha_tree_F25=g_f25,
                 alpha_paper_H4d=math.expm1(4 * d * US))
        for name, out in (("E_topk", None), ("E_thr", "fp32")):
            cur = tb.combine(dq, 1.0, dq, 1.0, d, "fp16", out, cut="directed")
            tree = tb.combine(dq, 1.0, dq, 1.0, d, "fp16", out, cut="directed", g=g_tree)
            r[f"code_{name}"] = cur
            r[f"code_{name}_tree"] = tree
            r[f"code_{name}_rel_change"] = tree / cur - 1
            r[f"code_{name}_tree_F25"] = tb.combine(dq, 1.0, dq, 1.0, d, "fp16", out, cut="directed", g=g_f25)
            if ob is not None:
                r[f"code_{name}_before_theoryfix"] = ob.combine(dq, 1.0, dq, 1.0, d, "fp16", out, cut="directed")
        b4 = th.budget(d)
        bt = th.budget(d, H=4 * (d - 1))
        r.update(paper_E_topk=b4["E_topk"], paper_E_thr=b4["E_thr"], paper_E_topk_tree=bt["E_topk"],
                 paper_E_thr_tree=bt["E_thr"], paper_E_topk_rel_change=bt["E_topk"] / b4["E_topk"] - 1,
                 paper_E_thr_rel_change=bt["E_thr"] / b4["E_thr"] - 1)
        rows.append(r)
    # the code's factor dominates the tree-independent alpha for every d with 4 d u_s < 1
    dom = all(tb.gamma(d, 2.0 ** -22) >= math.expm1(4 * (d - 1) * US) for d in range(1, 4_000_000, 997))
    return rows, dom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "theory_tree_bound.json"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--struct-trials", type=int, default=4000)
    ap.add_argument("--arith-per-d", type=int, default=24)
    a = ap.parse_args()
    if a.quick:
        a.struct_trials, a.arith_per_d = 300, 4
    t0 = time.time()
    print("A. structural check", flush=True)
    A = check_structure(a.struct_trials)
    print("  max W/(d'-1):", A["max_W_over_dm1"], " audit H/(4(d'-1)):", A["max_auditH_over_4dm1"],
          "\n  by family:", A["max_W_by_family"],
          "\n  padded H_full > 4d:", A["padded_count_H_full_gt_4d"], flush=True)
    print("B. arithmetic check (bit-exact block-FMA truncation + RN reductions)", flush=True)
    B = check_arith(a.arith_per_d)
    print("C. margins (unit vectors, a-priori fp16 norms)", flush=True)
    C, dom = margins()
    print(f"{'d':>5} {'code E_topk':>12} {'tree':>12} {'rel':>10} {'code E_thr':>12} {'tree':>12} {'rel':>10} "
          f"{'paper E_topk':>12} {'tree':>12} {'paper E_thr':>12} {'tree':>12}")
    for r in C:
        print(f"{r['d']:5d} {r['code_E_topk']:12.6e} {r['code_E_topk_tree']:12.6e} {r['code_E_topk_rel_change']:10.2e} "
              f"{r['code_E_thr']:12.6e} {r['code_E_thr_tree']:12.6e} {r['code_E_thr_rel_change']:10.2e} "
              f"{r['paper_E_topk']:12.6e} {r['paper_E_topk_tree']:12.6e} {r['paper_E_thr']:12.6e} "
              f"{r['paper_E_thr_tree']:12.6e}")
    print("gamma_d(2^-22) >= exp(4(d-1)u_s) - 1 for all checked d:", dom)
    ok = (A["max_W_over_dm1"]["ratio"] <= 1.0 and A["max_auditH_over_4dm1"] <= 1.0
          and all(r["node_ratio"] <= 1.0 and r["root_ratio"] <= 1.0
                                                     and r["single_nonexact"] == 0 and r["no_fp32_underflow"]
                                                     for r in B) and dom)
    conclusion = (
        "The code's accumulation factor gamma_d(2^-22) (twinflat/bounds.py acc_term, d = the real dimension) is >= "
        "exp(4(d'-1)u_s) - 1 for every d, so under the node hypothesis the bound holds for ANY summation tree: any "
        "cuBLAS kernel, block size, k-tiling, zero padding, and fp32 split-K (partial sums reduced in fp32 with "
        "RN, or by another block FMA, are just more tree nodes). No code change is needed for validity. Required "
        "and already in place: split-K reductions in fp16/bf16 disabled "
        "(torch.backends.cuda.matmul.allow_fp16/bf16_reduced_precision_reduction = False) and no TF32. "
        "Optional (not done, kept on the lead's instruction): acc_height_ok and the d <= 16 / d = 33 FAISS routing "
        "become unnecessary.")
    decision = (
        "ONE lemma: the parametrised any-tree form |acc - sum p| <= (e^{(d'-1)c} - 1) sum|p|, c = 2^-F + 2^-23, "
        "node hypothesis |err| <= (m-1) c sum|y| over the m >= 2 nonzero operands, lone operand exact. It contains "
        "the audit's H <= 4(d'-1) (F = 23: identical alpha) and the SASS study's statement; its proof needs only "
        "sum (m_v - 1) <= d'-1 along a path. Certify with F = 23 (model-agnostic, covers Volta/Ampere/Hopper): "
        "alpha = e^{4(d'-1)u_s} - 1 <= gamma_d(2^-22) = the shipped acc_term, so code and paper agree with no "
        "code change. F = 25 (Hopper) is reported as a tighter, hardware-specific value only.")
    res = dict(provenance=dict(script=os.path.basename(__file__), args=sys.argv[1:],
                               date=datetime.datetime.now().isoformat(timespec="seconds"),
                               note="CPU only, exact rationals, no data", seconds=round(time.time() - t0, 1),
                               **_code_hash_fields()),
               lemma="any summation tree; node with m >= 2 nonzero operands errs <= (m-1)(2^-F + 2^-23) sum|y|, lone "
                     "operand exact => |acc - sum p| <= (exp((d'-1)(2^-F + 2^-23)) - 1) sum|p|; F = 23 gives "
                     "exp(4(d'-1)u_s) - 1 <= gamma_d(2^-22) (code)",
               structural=A, arithmetic=B, margins=C, code_factor_dominates_tree_alpha=dom, all_checks_pass=ok,
               conclusion=conclusion, decision=decision)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print("all checks pass:", ok)
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    import threading
    sys.setrecursionlimit(200000)               # sequential chains of up to 4096 nodes are evaluated recursively
    threading.stack_size(512 << 20)
    th_ = threading.Thread(target=main)
    th_.start()
    th_.join()
