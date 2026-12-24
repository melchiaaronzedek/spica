"""H3 from the taint results (CPU, reads JSON only). For every analysed kernel, the block index ('cta' label) may reach
only global-memory addresses (which row of the input/output the block reads/writes). It must not reach any shared
address, shuffle operand, loop-exit predicate, branch or barrier control. A kernel passes when that holds.
Also re-checks: 0 violations, 0 outcome-dependent sinks, no comparison (setp) consumes an index payload."""
import json, sys
files = sys.argv[1:]
tot = bad = 0
for f in files:
    d = json.load(open(f))
    for k in d["kernels"]:
        tot += 1
        probs = []
        for sink, labs in k["structural_dependence"].items():
            for lab in labs:
                if "cta" in lab.split(",") and not ("global" in sink and "address" in sink):
                    probs.append((sink, lab))
        for b in k.get("loop_control", []):
            if "cta" in b["labels"]:
                probs.append(("loop", b["branch"]))
        for br in k.get("branches", {}):
            if "cta" in br:
                probs.append(("branch", br))
        if k["n_violations"] or k["n_outcome_dependent"]:
            probs.append(("taint", k["n_violations"], k["n_outcome_dependent"]))
        if any("setp" in a for a in k["index_consumers"]):
            probs.append(("index compared", k["index_consumers"]))
        if probs:
            bad += 1
            print("FAIL", f, k["kernel"][:80], probs[:5])
    print(f, "kernels:", len(d["kernels"]))
print("total kernels", tot, "failing", bad)
