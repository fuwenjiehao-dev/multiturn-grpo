"""Policy version guards and small transformer counterexamples."""
import unittest

from mtgrpo import engine
from mtgrpo.boundaries import measure


def episodes():
    def segment(prompt):
        return dict(prompt_ids=prompt, completion_ids=[3], behavior_logprobs=[-0.5])
    return [dict(id="task", policy_version=5, generated_tokens=2, r_official=reward,
                 segments=[segment([2]), segment([2, 3, 4])]) for reward in (0, 1)]


class SegmentVersionTests(unittest.TestCase):
    def test_implicit_and_matching_versions_agree(self):
        rows = episodes()
        original = engine.prepare(rows, 2, "official", 5)
        for row in rows:
            for segment in row["segments"]:
                segment["policy_version"] = 5
        tagged = engine.prepare(rows, 2, "official", 5)
        self.assertEqual([(a, w) for _, a, w in original.work], [(a, w) for _, a, w in tagged.work])

    def test_reject_a_single_conflicting_turn(self):
        rows = episodes()
        rows[1]["segments"][0]["policy_version"] = 5
        for version in (3, 6, None, 5.0, True, "5"):
            rows[1]["segments"][1]["policy_version"] = version
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "Policy version"):
                engine.prepare(rows, 2, "official", 5)

    def test_empty_completion_still_needs_a_valid_explicit_tag(self):
        rows = episodes()
        extra = dict(prompt_ids=[2], completion_ids=[], behavior_logprobs=[], policy_version=3)
        rows[0]["segments"].insert(1, extra)
        with self.assertRaisesRegex(ValueError, "Policy version"):
            engine.prepare(rows, 2, "official", 5)
        extra["policy_version"] = 5
        batch = engine.prepare(rows, 2, "official", 5)
        self.assertEqual(batch.chains[0].indices, [0, 2])
        self.assertEqual(len(batch.work), 4)


class PrefixBoundaryTests(unittest.TestCase):
    def test_four_layers_with_and_without_gradient_checkpointing(self):
        for checkpointing in (False, True):
            with self.subTest(checkpointing=checkpointing):
                row = measure(checkpointing=checkpointing)
                self.assertEqual(row["trainable_tensors"], 56)
                self.assertLess(row["max_logprob_error"], 1e-5)
                self.assertLess(row["loss_relative_error"], 1e-5)
                self.assertLess(row["gradient_relative_error"], 1e-4)

    def test_dynamic_rope_breaks_prefix_equivalence(self):
        # Use the verifier's error budgets, leaving the exact values backend-dependent.
        row = measure(dynamic=True)
        self.assertGreater(row["max_logprob_error"], 1e-5)
        self.assertGreater(row["gradient_relative_error"], 1e-4)
