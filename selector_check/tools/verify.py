"""Validate static analysis and its positive and negative controls."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def report(stem):
    return json.loads((ROOT / "out" / (stem + ".json")).read_text())


def multi(name):
    # The FAISS K=1 specialization compares identifiers inside a warp.
    return "ELi1ELi1E" not in name


for group, count in {"faiss": 28, "l2": 14, "merge_ip": 7, "merge_l2": 7}.items():
    kernels = [k for k in report("taint_" + group)["kernels"] if multi(k["kernel"])]
    names = {k["kernel"] for k in kernels}
    require(len(names) == len(kernels) == count, f"Unexpected kernel count in {group}")
    require(all(k["n_violations"] == k["n_outcome_dependent"] == 0 for k in kernels),
            f"Data flow check failed in {group}")
    rows = [r for r in report("mut_" + group)["rows"]
            if multi(r["kernel"]) and r["mutant"] != "M0"]
    expected = {(name, f"M{i}") for name in names for i in range(1, 7)}
    require(len(rows) == len(expected) and {(r["kernel"], r["mutant"]) for r in rows} == expected,
            f"Incomplete mutation coverage in {group}")
    require(all(r["applicable"] and r["detected"] for r in rows), f"Undetected mutation in {group}")

h3 = (ROOT / "out/h3_check.txt").read_text().splitlines()
failures = [line for line in h3 if line.startswith("FAIL ")]
require(h3[-1] == "total kernels 60 failing 4" and len(failures) == 4 and
        all("taint_faiss.json" in line and not multi(line) for line in failures),
        "Expected only the four K=1 specializations in the identifier check")
loads = json.loads((ROOT / "out/l2_keyform_operands.txt").read_text())
require(loads["kernels"] == 14 and loads["all_ok"], "Check the L2 operands")
network = json.loads((ROOT / "tools/out/r1_warp_networks_01.json").read_text())
control = json.loads((ROOT / "tools/out/r1_warp_control.json").read_text())
require(network["all_pass"] and all(network[x] for x in ("W1", "W2", "W3")), "Warp network failure")
require(len(control) == 3 and min(control.values()) > 0, "Warp control did not fail as expected")
print("Passed 56 kernels for K >= 2, 336 planted faults and the warp checks.")
