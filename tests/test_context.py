"""Checks for the separate, same-label validation comparison."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from reward_audit import context


class ContextTests(unittest.TestCase):
    def test_resample_counts_against_exhaustive_paired_sampling(self):
        for gaps in ((0, 0), (-1, 0, 2), (1, -2, 1, 0, 0)):
            expected = Counter(map(sum, product(gaps, repeat=len(gaps))))
            self.assertEqual(context._distribution(gaps), expected)

    def test_full_bootstrap_distribution_and_reported_bounds(self):
        rows = context.read_counts()
        distribution = context._distribution(a - b for _, a, b in rows)
        self.assertEqual(sum(distribution.values()), 40**40)
        self.assertEqual(context.summary(), {
            "scenarios": 40, "starts": 320, "official": 124, "fix_credited": 115,
            "delta_pp": 2.8125, "ci95_pp": [0.625, 5.3125],
        })

    def test_reject_incomplete_duplicate_or_unequal_size_scenarios(self):
        lines = context.DATA.read_text(encoding="ascii").splitlines()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.csv"
            for replacement in ([], [lines[1]], ["40,7,3,1"], ["40,8,9,1"]):
                path.write_text("\n".join(lines[:-1] + replacement), encoding="ascii")
                with self.assertRaises(ValueError):
                    context.summary(path)

    def test_display_rounds_the_lower_bound_half_up(self):
        with redirect_stdout(StringIO()) as out:
            context.main([])
        self.assertIn("+2.81 [0.63, 5.31] pp", out.getvalue())
