"""Checks for the synthetic causal example and recorded step aggregates."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reward_audit import prefix


class PrefixTests(unittest.TestCase):
    def test_exact_match_only(self):
        parts = list(prefix.chains(prefix.EXAMPLE))
        self.assertEqual(parts, [list(prefix.EXAMPLE[:2]), list(prefix.EXAMPLE[2:])])
        # Adding a token before the original prompt changes every position.
        turns = (prefix.Turn("Q", "AB"), prefix.Turn("XQAB", "B"))
        self.assertEqual(len(list(prefix.chains(turns))), 2)

    def test_predict_before_reading_each_target(self):
        theta = 0.6
        # Single-token context Q has feature 4/12. The answer is B.
        loss, grad, _ = prefix.score([prefix.Turn("Q", "B")], theta)
        h = math.tanh(theta / 3)
        self.assertAlmostEqual(loss, math.log1p(math.exp(-h)))
        self.assertAlmostEqual(grad, -(1 - h**2) / (3 * (1 + math.exp(h))))

    def test_answer_mask_and_shared_gradients(self):
        for theta in (-0.5, 0, 0.6):
            with self.subTest(theta=theta):
                separate = prefix.score(prefix.EXAMPLE, theta, share=False)
                shared = prefix.score(prefix.EXAMPLE, theta)
                self.assertEqual(separate[:2], shared[:2])
                self.assertEqual((separate[2], shared[2]), (24, 14))
                # Each generated token appears once. Prompt and tool tokens
                # affect predictions, but only the six answers enter the loss.
                losses = [
                    prefix.score([prefix.Turn(t.context + t.answer[:i], a)], theta)[0]
                    for t in prefix.EXAMPLE for i, a in enumerate(t.answer)
                ]
                self.assertEqual(len(losses), 6)
                self.assertAlmostEqual(shared[0], sum(losses) / 6)
                hi = prefix.score(prefix.EXAMPLE, theta + 1e-5, share=False)[0]
                lo = prefix.score(prefix.EXAMPLE, theta - 1e-5, share=False)[0]
                self.assertAlmostEqual(shared[1], (hi - lo) / 2e-5, places=8)

    def test_invalid_input(self):
        for prompt, answer in (("", "A"), ("Q", ""), ("Q", "U")):
            with self.assertRaises(ValueError):
                prefix.Turn(prompt, answer)
        with self.assertRaises(ValueError):
            prefix.score([])


class TelemetryTests(unittest.TestCase):
    def test_pilot_totals(self):
        result = prefix.summary()
        for arm, counts, positions, clipped, shares in (
            ("official", (39379, 7375, 2716001), (277941037, 53859066),
             [21, 37], [92.69, 98.69]),
            ("fix_credited", (38809, 7296, 2707967), (272826498, 52999574),
             [3, 5], [96.57, 97.80]),
        ):
            row = result[arm]
            self.assertEqual(row["steps"], 60)
            self.assertEqual((row["segments"], row["chains"], row["generated_tokens"]), counts)
            self.assertEqual((row["segment_positions"], row["chain_positions"]), positions)
            self.assertEqual(row["clipped_steps"], clipped)
            self.assertEqual(row["peak_kl_share_pct_at_clips"], shares)

    def test_missing_or_duplicate_update_fails(self):
        lines = prefix.STEPS.read_text(encoding="ascii").splitlines()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.csv"
            for broken in (lines[:-1], [*lines, lines[-1]]):
                path.write_text("\n".join(broken), encoding="ascii")
                with patch.object(prefix, "STEPS", path), self.assertRaises(ValueError):
                    prefix.summary()


if __name__ == "__main__":
    unittest.main()
