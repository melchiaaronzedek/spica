"""Recompute experiment summaries with the Python standard library."""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data"
ORDERS = ("Canonical", "Compatibility", "Matched FAISS", "Sharded FAISS")
WIDTHS = (1, 2, 4, 8, 16)
KS = (10, 100, 1000)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(name):
    return json.loads((DATA / (name + ".json")).read_text())


def mid(values, count=7):
    check(len(values) == count and all(math.isfinite(x) and x > 0 for x in values),
          f"Expected {count} finite positive timings")
    return median(values)


def scaling(records):
    cells = {}
    for row in records:
        s, w, order, k = (row[key] for key in ("study", "gpus", "order", "k"))
        n = 125_000_000 if s == "strong" else 125_000_000 * w // 3
        key = s, order, k, w
        check(row["vectors"] == n and key not in cells, f"Invalid cell {key}")
        reps = [mid(v) for v in row["seconds"]]
        cells[key] = dict(study=s, order=order, k=k, gpus=w, seconds=mid(reps, 3),
                          minimum=min(reps), maximum=max(reps))
    grid = set(product(("strong", "weak"), ORDERS, KS, WIDTHS))
    check(set(cells) == grid, "Incomplete scaling grid")
    for (s, order, k, w), row in cells.items():
        one = cells[s, order, k, 1]["seconds"]
        t = row["seconds"]
        row["efficiency"] = one / (w * t) if s == "strong" else ""
        row["weak_time_ratio"] = t / one if s == "weak" else ""
        for baseline in ("Matched", "Sharded"):
            row["vs_" + baseline.lower()] = cells[s, baseline + " FAISS", k, w]["seconds"] / t
    return cells


def phases(records, cells):
    groups = defaultdict(list)
    for raw in records:
        row = raw.copy()
        key = tuple(row.pop(name) for name in ("study", "order", "k", "gpus"))
        if key[1] == "Canonical":
            # Pair the timers from one call on the same rank before taking medians.
            row["residual"] = row["total"] - sum(row[x] for x in ("local", "exchange", "merge", "collect"))
            check(row["residual"] >= 0, "Inconsistent canonical timers")
        else:
            check(abs(row["total"] - row["one_scan"] - row["finish"]) < .001,
                  "Inconsistent compatibility timers")
        groups[key].append(row)
    check(set(groups) == set(product(("strong", "weak"), ORDERS[:2], (100, 1000), WIDTHS[1:])),
          "Incomplete phase grid")
    result = []
    for key, rows in sorted(groups.items()):
        check(len(rows) == 21 and {(r["repeat"], r["call"]) for r in rows}
              == set(product(range(1, 4), range(1, 8))), "Incomplete phase records")
        out = dict(zip(("study", "order", "k", "gpus"), key))
        for field in rows[0]:
            if field in ("repeat", "call"):
                continue
            out[field] = median(mid([r[field] for r in rows if r["repeat"] == i]) for i in range(1, 4))
        check(out["total"] == cells[key]["seconds"], f"Phase mismatch {key}")
        result.append(out)
    return result


def joins(records):
    rows = []
    expected = set(product((1024,), ("ip", "l2"), (10000, 100000), (1, 10, 100)))
    expected.add((3072, "ip", 100000, 10))
    for raw in records:
        row = raw.copy()
        key = tuple(row[x] for x in ("d", "metric", "queries", "k"))
        check(key in expected, f"Unexpected join {key}")
        expected.remove(key)
        method = row.pop("sirius_ms")
        check(set(method) == {"float16", "int8", "cost"}, "Incomplete Sirius filters")
        row["spica_ms"] = mid(row["spica_ms"], 5)
        row["sirius_ms"] = min(mid(v, 3) for v in method.values())
        row["speedup"] = row["sirius_ms"] / row["spica_ms"]
        check(row["small_gap"] == 0 and
              0 <= row["sets_different"] <= row["lists_different"] <= row["queries"],
              f"Check the membership denominator for {key}")
        row["order_only"] = row["lists_different"] - row["sets_different"]
        rows.append(row)
    check(not expected, "Missing join")
    return rows


def layouts():
    rows = []
    for r in load("layouts"):
        reps = r.pop("repeats")
        for order in ("sharded", "matched", "canonical", "compatibility"):
            r[order] = mid([mid(x[order]) for x in reps], 3)
        for ref, mode in product(("matched", "sharded"), ("canonical", "compatibility")):
            r[mode + "_vs_" + ref] = r[ref] / r[mode]
        r["median_changed_rows"] = median(x["changed_rows"] for x in reps)
        if "fraction_sent" in reps[0]:
            r["fraction_sent"] = median(x["fraction_sent"] for x in reps)
        rows.append(r)
    check(len(rows) == 18, "Incomplete layout series")
    return rows


def additional():
    b = load("breadth")
    check(len(b) == 8, "Incomplete collection series")
    print("Eight collections, median speed-up vs FAISS",
          *(f"{median(v[k] for v in b.values()):.1f}x" for k in ("canon_vs_faiss", "compat_vs_faiss")))
    times = []
    for row in load("paired"):
        z = [mid(x["zarc"]) for x in row["pairs"]]
        s = [mid(x["spica"]) for x in row["pairs"]]
        times.append(dict(dataset=row["dataset"], k=row["k"], speedup=mid(z, 3) / mid(s, 3),
                          wins=sum(a < b for a, b in zip(s, z))))
    check(len(times) == 6, "Incomplete paired comparison")
    precision = []
    errors = []
    for r in load("precision"):
        obs = {k: mid(v, 3) for k, v in r["observed_ms"].items()}
        pred = r["prediction_ms"]
        check(obs.keys() == pred.keys() and r["choice"] in obs, "Precision grid mismatch")
        errors.extend(abs(pred[k] / t - 1) for k, t in obs.items())
        precision.append(dict(dataset=r["dataset"], queries=r["queries"], vectors=r["vectors"],
                              dimensions=r["dimensions"], k=r["k"], choice=r["choice"],
                              fastest=min(obs, key=obs.get), gain=obs["fp16"] / obs[r["choice"]]))
    wins = sum(r["choice"] == r["fastest"] for r in precision)
    print(f"Precision model {wins}/{len(precision)} fastest, median absolute relative error {median(errors):.1%}")
    check((wins, len(precision), len(errors)) == (49, 51, 196), "Precision results changed")
    groups = defaultdict(list)
    for row in load("recovery"):
        check(row["identical"], "Recovery mismatch")
        groups[row["workers"], row["lost"], row["k"], row["strategy"]].append(row)
    check(len(groups) == 24, "Incomplete recovery grid")
    recovery = []
    for key, records in sorted(groups.items()):
        row = dict(zip(("workers", "lost", "k", "strategy"), key))
        for name in ("detect_s", "recover_s", "later_s"):
            row[name] = mid([r[name] for r in records], 3)
        recovery.append(row)
    print("Recovery 72/72 recorded trials with identical output")
    thresholds = []
    for r in load("thresholds"):
        check(r["identical"] and len(r["sirius_ms"]) == 3, "Threshold pair discrepancy")
        spica = mid(r["spica_ms"], 5)
        sirius = min(mid(t, 3) for t in r["sirius_ms"].values())
        thresholds.append(dict(threshold=r["threshold"], pairs=r["pairs"], spica_ms=spica,
                               sirius_ms=sirius, speedup=sirius / spica))
    check({r["threshold"] for r in thresholds} == {.6, .7, .8, .9}, "Missing threshold")
    ratios = [r["speedup"] for r in thresholds]
    print(f"Threshold joins, four equal pair sets, {min(ratios):.2f}x to {max(ratios):.2f}x")
    ablation = load("ablation")
    off, on = [mid([mid(r[key]) for r in ablation], 3) for key in ("off", "on")]
    print(f"BIGANN 1B, 8 GPUs, K = 1000, one scan reduces {off:.1f} s to {on:.2f} s")
    return {"paired": times, "precision": precision, "recovery": recovery, "thresholds": thresholds,
            "ablation": [dict(off_s=off, on_s=on, speedup=off / on)]}


def run(out=None):
    cells = scaling(load("scaling"))
    profile = phases(load("phases"), cells)
    tables = {"scaling": list(cells.values()), "phases": profile, "joins": joins(load("joins")),
              "layouts": layouts()}
    print("125M vectors on 16 GPUs | K | order | ms | efficiency | vs matched | vs sharded")
    for k, mode in product((100, 1000), ORDERS[:2]):
        x = cells["strong", mode, k, 16]
        print(f"{k:4} {mode:14} {1000*x['seconds']:7.2f} {x['efficiency']:7.2%}"
              f" {x['vs_matched']:6.2f}x {x['vs_sharded']:6.2f}x")
    print("K = 1000 | GPUs | canonical residual (ms) | compatibility finish (ms)")
    for w in WIDTHS[1:]:
        rows = {x["order"]: x for x in profile if x["study"] == "strong" and x["k"] == 1000 and x["gpus"] == w}
        print(f"{w:2} {rows['Canonical']['residual']*1000:8.2f} {rows['Compatibility']['finish']*1000:8.2f}")
    counts = [sum(x[k] for x in tables["joins"]) for k in ("queries", "sets_different", "order_only")]
    check(counts == [760000, 9, 354], "Join counts changed")
    print(f"Join comparisons {counts[0]}, different sets {counts[1]}, same set in a different order {counts[2]}")
    speeds = [r["speedup"] for r in tables["joins"]]
    print(f"Speed-up vs Sirius {min(speeds):.2f}x to {max(speeds):.2f}x")
    deep, = [r for r in tables["layouts"] if (r["dataset"], r["layout"], r["k"]) == ("deep1B", "1x8", 100)]
    print(f"Deep1B, 8 GPUs, K = 100, sharded rows changed {deep['median_changed_rows']}, "
          f"compatibility speed-up vs sharded {deep['compatibility_vs_sharded']:.1f}x")
    tables.update(additional())
    if out:
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            columns = dict.fromkeys(k for r in rows for k in r)
            with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(columns))
                writer.writeheader()
                writer.writerows(rows)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write nine CSV tables to this folder.")
    run(parser.parse_args().out)
