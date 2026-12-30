"""Offline regression tests for the numerical summaries and reference examples."""
import itertools
import math
import unittest
from fractions import Fraction
from statistics import median

import reference
import replay


class Evidence(unittest.TestCase):
    def test_scaling(self):
        rows = replay.load("scaling")
        cells = replay.scaling(rows)
        self.assertEqual(len(cells), 120)
        for mode, expected in (("Canonical", (21.71, 9.60, 16.49)),
                               ("Compatibility", (22.23, 4.35, 7.47))):
            c = cells["strong", mode, 1000, 16]
            self.assertEqual(tuple(round(x, 2) for x in
                             (c["efficiency"]*100, c["vs_matched"], c["vs_sharded"])), expected)
        with self.assertRaises(ValueError):
            replay.scaling(rows[:-1])
        with self.assertRaises(ValueError):
            replay.scaling(rows + rows[:1])
        rows[0]["seconds"][0][0] = math.nan
        with self.assertRaises(ValueError):
            replay.scaling(rows)

    def test_phases(self):
        cells = replay.scaling(replay.load("scaling"))
        data = replay.load("phases")
        raw = {(x["study"], x["order"], x["k"], x["gpus"]): x["seconds"]
               for x in replay.load("scaling")}
        for x in data:
            times = raw[x["study"], x["order"], x["k"], x["gpus"]]
            self.assertEqual(times[x["repeat"] - 1][x["call"] - 1], x["total"])
        rows = replay.phases(data, cells)
        strong = [r for r in rows if r["study"] == "strong" and r["k"] == 1000]
        self.assertEqual([round(r["residual"]*1000, 2) for r in strong if r["order"] == "Canonical"],
                         [106.77, 105.95, 107.04, 105.79])
        with self.assertRaises(ValueError):
            replay.phases(data[1:], cells)

    def test_joins(self):
        rows = replay.joins(replay.load("joins"))
        self.assertEqual(sum(x["queries"] for x in rows), 760000)
        self.assertEqual(sum(x["order_only"] for x in rows), 354)
        self.assertEqual({(x["metric"], x["queries"], x["k"]): x["sets_different"]
                          for x in rows if x["sets_different"]},
                         {("ip", 100000, 10): 1, ("ip", 100000, 100): 1,
                          ("l2", 10000, 100): 1, ("l2", 100000, 100): 6})
        speeds = [x["speedup"] for x in rows]
        self.assertEqual([round(f(speeds), 2) for f in (min, max)], [1.54, 2.95])

    def test_reference_comparisons(self):
        rows = replay.layouts()
        deep, = [r for r in rows if (r["dataset"], r["layout"], r["k"]) == ("deep1B", "1x8", 100)]
        self.assertEqual(deep["median_changed_rows"], 218)
        self.assertEqual(round(deep["compatibility_vs_sharded"], 1), 17.0)
        sent = [r["fraction_sent"] for r in rows if "fraction_sent" in r]
        self.assertEqual([round(f(sent)*100, 1) for f in (min, max)], [1.4, 4.6])
        extra = replay.additional()
        self.assertEqual([round(r["speedup"], 2) for r in extra["paired"]],
                         [1.05, 1.42, 4.98, 1.33, 1.70, 6.26])
        self.assertEqual(extra["paired"][0]["wins"], 2)
        speeds = [x["speedup"] for x in extra["thresholds"]]
        self.assertEqual([round(f(speeds), 2) for f in (min, max)], [1.81, 3.40])
        self.assertEqual(round(extra["ablation"][0]["speedup"], 1), 6.9)
        self.assertEqual(round(median(r["gain"] for r in extra["precision"]), 2), 1.09)


class Semantics(unittest.TestCase):
    def test_rounding(self):
        f = reference.binary32
        self.assertEqual(f(1 + Fraction(1, 2**24)), 1)
        self.assertEqual(f(1 + Fraction(1, 2**24) + Fraction(1, 2**100)), 1 + 2**-23)
        self.assertEqual(f(Fraction(1, 2**150)), 0)
        self.assertEqual(f(Fraction(-3, 2**150)), -2**-148)
        with self.assertRaises(OverflowError):
            f(2**128 - 2**103)

    def test_rounding_can_change_membership(self):
        for q, x, metric in [([1, 2**-13], [[1, 0], [1, 2**-13]], "ip"),
                             ([0, 0], [[1, 2**-13], [1, 0]], "l2")]:
            self.assertEqual(reference.reference(q, x, 1, metric, rounded=False)[0][1], 1)
            self.assertEqual(reference.reference(q, x, 1, metric)[0][1], 0)

    def test_single_neighbour(self):
        # Independent closed form for the winner under two small warps.
        for keys in itertools.product(range(3), repeat=8):
            slots = list(zip(keys, [4, 3, 1, 6, 5, 2, 7, 0]))
            for metric, op in (("ip", max), ("l2", min)):
                best = op(keys)
                first = {}
                for i, pair in enumerate(slots):
                    if pair[0] == best:
                        first.setdefault(i % 4, pair)
                target = op(p for lane, p in first.items() if lane//2 == min(first)//2)
                filtered = [x if x[0] == best else None for x in slots]
                for case in (slots, filtered):
                    self.assertEqual(reference.select_one(case, metric, 4, 2), target)

    def test_gaps_and_tails(self):
        for tail in (1, 31, 32, 33, 127):
            slots = [None] * (128 * 3 + tail)
            for i in (0, 1, 32, 384):
                slots[i] = (5, i)
            for metric, winner in (("ip", 1), ("l2", 0)):
                for seq in (slots, slots[:128] + slots[384:]):
                    self.assertEqual(reference.select_one(seq, metric), (5, winner))


if __name__ == "__main__":
    unittest.main()
