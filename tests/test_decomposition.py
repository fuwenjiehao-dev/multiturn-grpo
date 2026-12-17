"""Check the closed form against every count-matched edit on small groups."""
from itertools import combinations, product
from statistics import fmean, stdev
import unittest

from reward_audit.audit import Group, read_groups, summarize
from reward_audit.__main__ import DATA


def advantages(scores):
    center = fmean(scores)
    scale = stdev(scores) + 0.0001
    return [(s - center) / scale for s in scores]


def distance_sq(a, b):
    return sum((x - y)**2 for x, y in zip(a, b, strict=True))


class DecompositionTests(unittest.TestCase):
    def test_exhaustive_uniform_random_downgrades_through_size_eight(self):
        # For each old vector, average all possible edits with a fixed pass
        # count. Every one of these edits also plays the role of the observed one.
        for n in range(2, 9):
            for old in product((0, 1), repeat=n):
                u = advantages(old)
                passed = [i for i, bit in enumerate(old) if bit]
                for count in range(len(passed) + 1):
                    edits = [tuple(int(i in retained) for i in range(n))
                             for retained in combinations(passed, count)]
                    vectors = [advantages(edit) for edit in edits]
                    w = [fmean(col) for col in zip(*vectors, strict=True)]
                    for edit, v in zip(edits, vectors, strict=True):
                        row = Group.paired("a", "g", "i", "".join(map(str, old)),
                                           "".join(map(str, edit))).compare()
                        parts = row["decomposition"]
                        self.assertTrue(parts["applicable"])
                        self.assertAlmostEqual(parts["reweight_sq"], distance_sq(w, u), places=11)
                        self.assertAlmostEqual(parts["within_sq"], distance_sq(v, w), places=11)
                        self.assertAlmostEqual(parts["reweight_sq"] + parts["within_sq"],
                                               row["sum_sq_delta"], places=11)
                        if row["sum_sq_delta"] == 0:
                            self.assertIsNone(parts["within_fraction"])
                        else:
                            self.assertAlmostEqual(parts["within_fraction"],
                                                   distance_sq(v, w) / distance_sq(v, u), places=11)

    def test_upgrade_invalidates_whole_arm_but_preserves_magnitudes(self):
        rows = [Group.paired("a", "1", "i", "110", "010").compare(),
                Group.paired("a", "2", "i", "100", "110").compare()]
        result = summarize(rows)["a"]
        self.assertTrue(rows[0]["decomposition"]["applicable"])
        for record in (rows[1], result):
            self.assertGreater(record["sum_sq_delta"], 0.0)
            self.assertEqual(record["decomposition"], {
                "applicable": False, "reweight_sq": None, "within_sq": None,
                "within_fraction": None,
            })

    def test_a_million_shifts_can_have_small_average_size(self):
        row = Group("a", "1", "i", (500_000, 0, 1, 499_999)).compare()
        arm = summarize([row])["a"]
        self.assertEqual(arm["changed_advantages"], 1_000_000)
        self.assertLess(arm["mean_abs_delta"], 0.00001)
        parts = arm["decomposition"]
        self.assertAlmostEqual(parts["reweight_sq"] + parts["within_sq"],
                               arm["sum_sq_delta"], places=11)

    def test_pilot_shares_use_sums_of_squares_across_groups(self):
        result = summarize(g.compare() for g in read_groups(DATA / "groups.csv"))
        for arm, edited, moved, magnitude, share in (
            ("official", 7, 5, 54.4865642178, 19.52),
            ("fix_credited", 6, 5, 34.7157333696, 22.19),
        ):
            a = result[arm]
            self.assertEqual((a["edited_items"], a["moved_items"]), (edited, moved))
            self.assertAlmostEqual(a["sum_abs_delta"], magnitude, places=8)
            parts = a["decomposition"]
            self.assertAlmostEqual(parts["reweight_sq"] + parts["within_sq"],
                                   a["sum_sq_delta"], places=11)
            self.assertAlmostEqual(100 * parts["within_fraction"], share, places=2)
