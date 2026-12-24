"""Negative controls for ptx_taint.py: inject one data dependence of each forbidden kind into a copy of each kernel's
PTX text (in memory only; never written back) and check that the analysis reports it.
  M1 shuffle source lane := bits of a loaded key                       -> expect S2 violation
  M2 shared-memory store address += (bits of a key) & 4                -> expect S1 violation
  M3 main-loop exit predicate |= (int(key) < 0)   (value arithmetic)    -> expect S3 violation
  M4 main-loop exit predicate |= (first key comparison outcome)        -> expect S3 outcome dependence
  M5 bar.sync inserted on the path guarded by the first key comparison -> expect S4 violation
  M6 shared-memory store address += outcome-derived counter            -> expect S1 outcome dependence
  M0 unmodified kernel: the baseline; a mutant counts as detected only if it adds findings of the expected kind
  python ptx_mutants.py --ptx FILES --entry-regex RE --out JSON
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ptx_taint_keyform as pt  # noqa: E402  (patched copy)
pt.KEYFORM = {"add.f32"}

STORE_RX = {}
KEYLOAD = r"ld\.global(?:\.cs)?\.(?:f32|u32)\s+(%(?:f|r)\d+)"


def find(body, rx, start=0):
    for i in range(start, len(body)):
        if re.search(rx, body[i]):
            return i
    return None


def add_decls(body):
    j = find(body, r"^\s*\.reg\s")
    return body[:j + 1] + [".reg .b32 %mut<8>;", ".reg .b64 %mutd<4>;", ".reg .pred %mutp<4>;"] + body[j + 1:]


def mutate(body, kind):
    b = add_decls(list(body))
    iload = find(b, KEYLOAD)
    if iload is None:
        return None, "no key load"
    fk = re.search(KEYLOAD, b[iload]).group(1)
    icmp = find(b, r"setp\.\w+\.(f32|u32)\s+%p\d+,\s*" + re.escape(fk) + r"\b", iload)
    if icmp is None:
        icmp = find(b, r"setp\.\w+\.(f32|u32)\s+%p\d+", iload)
    po = re.search(r"setp\.\w+\.(?:f32|u32)\s+(%p\d+)", b[icmp]).group(1)
    if kind == "M0":
        return b, ""
    if kind == "M1":
        i = find(b, r"shfl\.sync\.\w+\.b32\s+[^,]+,\s*[^,]+,\s*%r\d+", iload)
        if i is None:
            return None, "no register-lane shuffle after the key load"
        b.insert(i, f"mov.b32 %mut0, {fk};")
        m = re.match(r"(\s*shfl\.sync\.\w+\.b32\s+[^,]+,\s*[^,]+,\s*)(%r\d+)(.*)", b[i + 1])
        b[i + 1] = m.group(1) + "%mut0" + m.group(3)
        return b, b[i + 1].strip()
    if kind in ("M2", "M6"):
        i = find(b, STORE_RX.get(kind) or r"st\.(shared\.)?(f32|u32)\s+\[%rd?\d+", icmp)
        if i is None:
            return None, "no shared store after the comparison"
        m = re.match(r"(\s*st\.(?:shared\.|global\.)?(?:f32|u32)\s+\[)(%rd?\d+)(.*)", b[i])
        if kind == "M2":
            ins = [f"mov.b32 %mut1, {fk};", "and.b32 %mut1, %mut1, 4;", f"add.s32 %mut2, {m.group(2)}, %mut1;"]
            if m.group(2).startswith("%rd"):
                ins = [f"mov.b32 %mut1, {fk};", "and.b32 %mut1, %mut1, 4;", "cvt.u64.u32 %mutd0, %mut1;",
                       f"add.s64 %mutd1, {m.group(2)}, %mutd0;"]
        else:
            # counter incremented on the path where the first key comparison succeeds (implicit flow)
            ins = [f"selp.u32 %mut1, 4, 0, {po};", f"add.s32 %mut2, {m.group(2)}, %mut1;"]
            if m.group(2).startswith("%rd"):
                ins = [f"selp.u32 %mut1, 4, 0, {po};", "cvt.u64.u32 %mutd0, %mut1;",
                       f"add.s64 %mutd1, {m.group(2)}, %mutd0;"]
        b[i] = m.group(1) + ("%mutd1" if m.group(2).startswith("%rd") else "%mut2") + m.group(3)
        for k, ln in enumerate(ins):
            b.insert(i + k, ln)
        return b, b[i + len(ins)].strip()
    if kind in ("M3", "M4"):
        # the latch of the loop containing the key load: first conditional backward branch after it
        labels = {}
        for k, ln in enumerate(b):
            m = re.match(r"^\s*(\$L__\w+):", ln)
            if m:
                labels[m.group(1)] = k
        for k in range(iload, len(b)):
            m = re.match(r"^\s*@(%p\d+)\s+bra(\.uni)?\s+(\$L__\w+)", b[k])
            if m and labels.get(m.group(3), 10 ** 9) <= iload:
                p = m.group(1)
                if kind == "M3":
                    ins = [f"cvt.rzi.s32.f32 %mut3, {fk};", "setp.lt.s32 %mutp0, %mut3, 0;",
                           f"or.pred {p}, {p}, %mutp0;"]
                else:
                    ins = [f"or.pred {p}, {p}, {po};"]
                for j, ln in enumerate(ins):
                    b.insert(k + j, ln)
                return b, b[k + len(ins)].strip()
        return None, "no latch found"
    if kind == "M5":
        # a CTA barrier on a path that only lanes whose first key comparison fails take
        i = icmp + 1
        b[i:i] = [f"@{po} bra $L__MUT5;", "bar.sync 0;", "$L__MUT5:"]
        return b, f"bar.sync 0 guarded by {po} from: {b[icmp].strip()}"
    raise ValueError(kind)


EXPECT = {"M0": ("none", None), "M1": ("viol", "S2 shfl lane"), "M2": ("viol", "S1 address st"),
          "M3": ("viol", "S3 loop exit/back-edge predicate"), "M4": ("odep", "S3 loop exit/back-edge predicate"),
          "M5": ("viol", "S4 bar.sync control"), "M6": ("odep", "S1 address st")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptx", nargs="+", required=True)
    ap.add_argument("--entry-regex", required=True)
    ap.add_argument("--roles", default="faiss")
    ap.add_argument("--roles-json", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--m6-store-regex", default=None,
                    help="store to mutate for M6 (default: first shared/generic key store after the comparison)")
    a = ap.parse_args()
    if a.m6_store_regex:
        STORE_RX["M6"] = a.m6_store_regex
    custom = json.load(open(a.roles_json)) if a.roles_json else None
    rows = []
    t0 = time.time()
    for f in a.ptx:
        for name, params, body in pt.extract_kernels(f, a.entry_regex):
            if a.roles == "faiss":
                roles = pt.faiss_roles(name)
            else:
                roles = next({"param_roles": {int(k): v for k, v in r["param_roles"].items()},
                              "global_roles": r["global_roles"]} for rx, r in custom.items() if re.search(rx, name))
            for kind, (what, key) in EXPECT.items():
                mb, where = mutate(body, kind)
                if mb is None:
                    rows.append({"kernel": name, "mutant": kind, "applicable": False, "why": where})
                    continue
                r = pt.analyse_kernel(name, params, mb, roles)
                if kind == "M0":
                    base = r
                    ok = True   # baseline (unmodified) findings, recorded below
                elif what == "viol":
                    ok = r["n_violations"] > base["n_violations"] and any(k_.startswith(key) for k_ in r["violations"])
                else:
                    ok = (r["n_violations"] + r["n_outcome_dependent"] >
                          base["n_violations"] + base["n_outcome_dependent"]) and \
                        any(k_.startswith(key) for k_ in list(r["violations"]) + list(r["outcome_dependent"]))
                rows.append({"kernel": name, "mutant": kind, "applicable": True, "site": where[:160],
                             "expected": f"{what}:{key}", "detected": ok,
                             "violations": sorted(r["violations"]), "outcome_dependent": sorted(r["outcome_dependent"])})
                print(f"{name[:60]:60s} {kind} {'OK ' if ok else 'MISS'} viol={sorted(r['violations'])} "
                      f"odep={sorted(r['outcome_dependent'])}", flush=True)
    dem = pt.demangle(sorted({r["kernel"] for r in rows}))
    dmap = dict(zip(sorted({r["kernel"] for r in rows}), dem))
    for r in rows:
        r["demangled"] = dmap[r["kernel"]]
    app = [r for r in rows if r["applicable"]]
    out = {"provenance": {"script": os.path.abspath(__file__), "args": sys.argv[1:], "date": time.strftime("%F %T"),
                          "seconds": round(time.time() - t0, 1)},
           "mutants_applicable": len(app), "mutants_detected_as_expected": sum(r["detected"] for r in app),
           "by_kind": {k: {"applicable": sum(1 for r in app if r["mutant"] == k),
                           "detected": sum(1 for r in app if r["mutant"] == k and r["detected"])} for k in EXPECT},
           "not_applicable": [r for r in rows if not r["applicable"]], "rows": rows}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["by_kind"]))


if __name__ == "__main__":
    main()
