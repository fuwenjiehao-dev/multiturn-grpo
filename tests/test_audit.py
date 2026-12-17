"""Use an independent per-completion implementation as an oracle."""
import csv
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
import unittest

from reward_audit.audit import Group, read_groups
from reward_audit.__main__ import audit_file, DATA


def reference(bits):
    values = [int(x) for x in bits]
    mean = sum(values) / len(values)
    denominator = stdev(values) + 0.0001
    return [(value - mean) / denominator for value in values]


class PairedTests(unittest.TestCase):
    def test_exhaustive_all_pairs_up_to_size_five(self):
        for size in range(2, 6):
            for pair in product("01", repeat=size * 2):
                x, y = "".join(pair[:size]), "".join(pair[size:])
                row = Group.paired("a", "g", "i", x, y).compare()
                diff = [abs(u - v) for u, v in zip(reference(x), reference(y))]
                self.assertAlmostEqual(row["sum_abs_delta"], sum(diff), places=11)
                self.assertAlmostEqual(row["sum_sq_delta"], sum(d*d for d in diff), places=11)
                self.assertEqual(row["decomposition"]["applicable"],
                                 all(a >= b for a, b in zip(x, y)))
                self.assertEqual(row["changed_advantages"], sum(v > 1e-9 for v in diff))
                self.assertEqual(row["unchanged_score_moved"], sum(
                    a == b and d > 1e-9 for a, b, d in zip(x, y, diff)))

    def test_equal_marginals_can_hide_changed_trajectories(self):
        row = Group.paired("a", "g", "i", "1100", "1010").compare()
        self.assertEqual(row["changed_advantages"], 2)
        self.assertEqual(row["unchanged_score_moved"], 0)
        self.assertEqual(row["upgrades"], 1)

    def test_change_without_contrast(self):
        row = Group.paired("a", "g", "i", "111", "000").compare()
        self.assertEqual(row["kind"], "constant_swap")
        self.assertEqual(row["sum_abs_delta"], 0)

    def test_invalid_data(self):
        for x, y in (("0", "0"), ("01", "0"), ("1?", "10"), ("", "")):
            with self.assertRaises(ValueError):
                Group.paired("a", "g", "i", x, y)
        for counts in ((1, -1, 5, 4), (1, 2), (0, 1, 0, 0), (0, True, 5, 3)):
            with self.assertRaises(ValueError):
                Group("a", "g", "i", counts)

    def test_validation_rejects_partial_files(self):
        header = "arm,group,item,n00,n01,n10,n11\n"
        with TemporaryDirectory() as temp:
            path = Path(temp) / "groups.csv"
            for text in ("", header, header + "a,b,c,0,1,2",
                         header + "\n\n", header + "a,b,c,0,1,2,3\n\na,d,c,0,1,2,3",
                         header + "a,,c,0,1,2,3", header + "a,b,c,0,-1,2,3",
                         header + "a,b,c,0,1,2,3\na,b,d,1,2,3,4"):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises((csv.Error, ValueError)):
                    list(read_groups(path))

    def test_trailing_blank_lines_and_expected_count_total(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "groups.csv"
            path.write_bytes(('arm,group,item,n00,n01,n10,n11\r\n'
                              'a,b,"i, j",0,1,2,3\r\n\r\n\r\n').encode("utf-8-sig"))
            self.assertEqual(list(read_groups(path, expected_size=6)),
                             [Group("a", "b", "i, j", (0, 1, 2, 3))])
            with self.assertRaisesRegex(ValueError, "line 2: expected group size 8, got 6"):
                list(read_groups(path, expected_size=8))

    def test_pilot_against_archived_values(self):
        report = audit_file(DATA / "groups.csv", True)
        for arm, expected in (("official", (66, 14, 9, 72, 46, 40)),
                              ("fix_credited", (58, 11, 7, 56, 30, 32))):
            info = report["audit"][arm]
            self.assertEqual(tuple(info[k] for k in (
                "downgrades", "edited_groups", "moved_groups", "changed_advantages",
                "unchanged_score_moved", "edited_score_unmoved")), expected)
            self.assertEqual((info["groups"], info["items"], info["trajectories"]),
                             (480, 233, 3840))
            self.assertEqual(info["upgrades"], 0)
            self.assertEqual(info["split_groups"], 2)
            self.assertEqual(info["split_items"], ["q084"])
        self.assertEqual({g["size"] for g in report["groups"]}, {8})
        self.assertEqual({g["group"][:2] for g in report["groups"] if g["splits_old_passes"]},
                         {"24", "30"})

    def test_excluding_the_one_split_item(self):
        from reward_audit.audit import summarize

        rows = (g.compare() for g in read_groups(DATA / "groups.csv") if g.item != "q084")
        result = summarize(rows)
        self.assertEqual(sum(a["moved_groups"] for a in result.values()), 12)
        for arm in result.values():
            self.assertEqual(arm["moved_groups"], arm["transitions"]["contrast_removed"]["groups"])
            self.assertFalse(arm["split_items"])
            self.assertEqual(arm["decomposition"]["within_fraction"], 0.0)

    def test_group_and_scenario_exports_agree_on_visits(self):
        # Recreate P1 and the G numerator from groups alone. D and V require
        # additional events that cannot be inferred from the four cells.
        with (DATA / "pilot_scenarios.csv").open(encoding="ascii", newline="") as f:
            scenarios = list(csv.DictReader(f))
        for arm, side in (("official", "left"), ("fix_credited", "right")):
            visits = Counter()
            totals = Counter()
            used = set()
            for g in read_groups(DATA / "groups.csv"):
                if g.arm != arm:
                    continue
                pair = (g.group.split("-")[0], g.item)
                self.assertNotIn(pair, used)
                used.add(pair)
                visits[g.item] += 1
                visit = visits[g.item]
                totals[visit, "passes"] += g.counts[2] + g.counts[3]
                totals[visit, "revoked"] += g.counts[2]
            self.assertEqual(Counter(visits.values()), {2: 219, 3: 14})
            self.assertEqual(totals[2, "revoked"], sum(
                int(s[side]) for s in scenarios if s["metric"] == "G_train"))
            if arm == "official":
                for visit, column in ((1, "right"), (2, "left")):
                    self.assertEqual(totals[visit, "passes"], sum(
                        int(s[column]) for s in scenarios if s["metric"] == "P1"))
