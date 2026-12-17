"""Verify the pilot histogram, token boundaries and a same-length rewrite."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mtgrpo import breaks
from mtgrpo.prefix import split_chains


class PrefixBreakTests(unittest.TestCase):
    def test_trajectories_and_boundaries_use_different_denominators(self):
        report = breaks.summary()
        for arm, split, boundaries, count, equal in (
                ("official", 2760, 35539, 3535, 37),
                ("fix_credited", 2765, 34969, 3456, 27)):
            r = report["by_arm"][arm]
            self.assertEqual((r["multichain"], r["boundaries"], r["breaks"], r["equal_length_breaks"]),
                             (split, boundaries, count, equal))
        total = report["total"]
        self.assertEqual((total["segments"], total["chains"]), (78188, 14671))
        self.assertAlmostEqual(total["trajectory_rate"], 5525 / 7680)
        self.assertAlmostEqual(total["boundary_rate"], 6991 / 70508)
        self.assertEqual(total["first_answer_token_breaks"], 6796)

    def test_real_lengths_and_synthetic_token_comparison(self):
        case = breaks.summary()["case"]
        self.assertEqual((case["prompt_tokens"], case["completion_tokens"], case["next_prompt_tokens"]),
                         (5005, 44, 5049))
        self.assertEqual(case["first_difference_one_based"], 5006)
        self.assertEqual((case["synthetic_intact_chains"], case["synthetic_rewritten_chains"]), (1, 2))

    def test_late_difference_after_empty_decision(self):
        # Matching prompt, matching first answer token, only the last ID changes.
        calls = [dict(prompt_ids=[1], completion_ids=[2, 3]),
                 dict(prompt_ids=[1, 2, 3], completion_ids=[]),
                 dict(prompt_ids=[1, 2, 4], completion_ids=[5]),
                 dict(prompt_ids=[1, 2, 4, 5, 6], completion_ids=[7])]
        chains = split_chains([dict(segments=calls)])
        self.assertEqual([chain.indices for chain in chains], [[0], [2, 3]])
        self.assertEqual(chains[0].sequence(), [1, 2, 3])

    def test_reject_inconsistent_histograms_and_case(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("steps.csv", "prefix_case.json"):
                (root / name).write_bytes((breaks.DATA / name).read_bytes())
            path = root / "prefix_breaks.csv"
            with (breaks.DATA / path.name).open(encoding="ascii", newline="") as f:
                rows = list(csv.reader(f))
            # Move a trajectory from one to two chains without changing the group size.
            wrong = rows[1].copy()
            wrong[5] = str(int(wrong[5]) - 1)
            wrong[6] = str(int(wrong[6]) + 1)
            for corrupted, error in (([rows[0], wrong, *rows[2:]], "inconsistent"),
                                     (rows[:-1], "Incomplete"), (rows + rows[1:2], "Duplicate")):
                with path.open("w", encoding="ascii", newline="") as f:
                    csv.writer(f).writerows(corrupted)
                with self.assertRaisesRegex(ValueError, error):
                    breaks.summary(root)
            path.write_bytes((breaks.DATA / path.name).read_bytes())
            example = root / "prefix_case.json"
            counts = json.loads(example.read_bytes())
            counts["common_prefix_tokens"] -= 1
            example.write_text(json.dumps(counts), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "equal-length"):
                breaks.summary(root)
