"""Regression counts, independent numerical checks and damaged-input tests."""
from contextlib import redirect_stdout
import csv
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mtgrpo import diagnostics as diag


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = diag.summary()
        cls.clips = {(r["arm"], r["step"]): r for r in cls.report["clipped_steps"]}

    def test_zero_advantages_and_clipping_are_distinct(self):
        self.assertEqual(self.report["steps"], 120)
        self.assertEqual(self.report["zero_advantage_steps"], 30)
        self.assertEqual(self.report["zero_advantage_nonzero_grad"], 28)
        for arm, expected in (("official", 13), ("fix_credited", 17)):
            row = self.report["by_arm"][arm]
            self.assertEqual(row["zero_advantage_steps"], expected)
            self.assertEqual(set(row["zero_advantage_step_numbers"])
                             - set(row["zero_advantage_nonzero_grad_step_numbers"]), {1})
        self.assertEqual(set(self.clips), {("official", 21), ("official", 37),
                                           ("fix_credited", 3), ("fix_credited", 5)})
        r = self.clips["fix_credited", 5]
        self.assertEqual((r["mixed_groups"], r["policy_loss"]), (0, 0))
        self.assertAlmostEqual(r["grad_norm_before_clip"], 7.64200926)
        self.assertAlmostEqual(r["weighted_kl_loss"], .00129551537)

    def test_split_trajectory_uses_all_generated_tokens(self):
        r = self.clips["fix_credited", 5]
        c = r["peak_chain"]
        # This trajectory occupies multiple chains, with 58 tokens outside its peak.
        self.assertEqual((c["positions"], c["completion_tokens"]), (8235, 557))
        peak = (557 / (557 + 58)) * c["mean_kl"] / 64
        self.assertAlmostEqual(peak / r["kl"], r["peak_kl_share"])
        self.assertAlmostEqual(r["kl"] - peak, r["kl_without_peak"])
        self.assertGreater(c["mean_kl"] / 64, r["kl"])

    def test_early_spike_after_one_nonzero_gradient(self):
        case = self.report["corrected_case"]
        self.assertEqual(case["prior_nonzero_gradients"], 1)
        first, second = case["gradient_norms_before_step_3"]
        self.assertEqual(first, 0)
        self.assertAlmostEqual(second, .027752109)
        third = self.clips["fix_credited", 3]
        self.assertEqual(third["mixed_groups"], 1)
        self.assertEqual(third["peak_chain"]["advantage"], 0)
        self.assertAlmostEqual(third["grad_norm_before_clip"], 83.19036102)

    def test_conditional_single_token_gradient_scale(self):
        r = self.clips["fix_credited", 5]
        self.assertEqual((r["passes"], r["peak_trajectory_tokens"]), (0, 615))
        case = self.report["corrected_case"]["step_5"]
        d = r["peak_chain"]["max_abs_delta"]
        # Finite difference in log p_current at fixed log p_ref.
        h = 1e-5
        def loss(x):
            return .04 * (math.exp(d - x) - (d - x) - 1) / (64 * 615)
        coefficient = abs((loss(h) - loss(-h)) / (2 * h))
        self.assertAlmostEqual(coefficient, case["if_positive_abs_coefficient"], places=11)
        self.assertAlmostEqual(case["required_score_norm_if_sole_source"] * coefficient,
                               r["grad_norm_before_clip"], places=7)
        self.assertAlmostEqual(case["if_positive_chain_share"], .998753517)

    def test_distributed_alternative_and_conditional_bound(self):
        r = self.clips["fix_credited", 5]
        peak = r["peak_chain"]
        case = self.report["corrected_case"]["step_5"]
        alt = case["distributed_example"]
        self.assertEqual((alt["copies"], alt["zeros"]), (100, 456))
        gaps = [alt["first"]] + [alt["repeated"]] * alt["copies"] + [0.] * alt["zeros"]
        self.assertEqual(len(gaps), peak["completion_tokens"])
        self.assertEqual(max(map(abs, gaps)), peak["max_abs_delta"])
        values = [math.exp(d) - d - 1 for d in gaps]
        self.assertAlmostEqual(math.fsum(values) / len(values), peak["mean_kl"], places=11)
        self.assertAlmostEqual(max(values) / math.fsum(values), alt["largest_chain_share"])
        self.assertLess(alt["largest_chain_share"], .01)
        self.assertGreater(alt["repeated"], r["other_chain_max_abs_delta"])
        self.assertAlmostEqual(case["if_negative_max_mean_with_others_bounded"], 1.236571346)
        self.assertLess(case["if_negative_max_mean_with_others_bounded"], peak["mean_kl"])

    def test_both_signs_reproduce_each_peak_summary(self):
        for r in self.clips.values():
            c = r["peak_chain"]
            n, d = c["completion_tokens"], c["max_abs_delta"]
            for sign, name in ((1, "positive"), (-1, "negative")):
                tail = r[f"remaining_delta_if_{name}"]
                self.assertIsNotNone(tail)
                deltas = [sign * d] + [tail] * (n - 1)
                self.assertEqual(max(map(abs, deltas)), d)
                mean = math.fsum(math.exp(x) - 1 - x for x in deltas) / n
                self.assertAlmostEqual(mean, c["mean_kl"], places=11)
        self.assertIsNone(diag._witness(3, 5, .001))

    def test_projected_carry_can_change_sign(self):
        # Two coordinates. Previous moment (2, -1), current (1, 1), P = diag(1, 3).
        # The scaled current moment is (1, 3) and scaled carry is decay * (2, -3).
        decay = .9**10
        raw, scaled = diag._projections(
            dict(m_norm=math.sqrt(5)),
            dict(m_norm=math.sqrt(2), cos_m=1 / math.sqrt(10),
                 old_norm_ratio=decay * math.sqrt(13 / 10),
                 recent_norm_ratio=math.hypot(1 - 2 * decay, 3 + 3 * decay) / math.sqrt(10)))
        self.assertAlmostEqual(raw, decay * (2 - 1) / 2)
        self.assertAlmostEqual(scaled, decay * (2 - 9) / 10)

    def test_moment_and_update_cosines_compare_different_vectors(self):
        result = self.report["adam"]
        self.assertEqual((result["endpoints"], len(result["pairs"])), (24, 20))
        self.assertLess(result["max_norm_relative_error"], 8e-8)
        pair = max(result["pairs"], key=lambda r: r["old_projection_update"])
        self.assertEqual((pair["arm"], pair["previous_step"], pair["step"], pair["block"]),
                         ("fix_credited", 10, 20, "B"))
        self.assertAlmostEqual(pair["cos_m"], .953637092)
        self.assertAlmostEqual(pair["cos_update"], .652504028)
        self.assertAlmostEqual(pair["old_projection_update"], .437158941)

    def test_reject_corrupt_inputs(self):
        files = ["groups.csv", "steps.csv", "diagnostics_chains.csv", "diagnostics_adam.csv"]
        with TemporaryDirectory() as directory:
            data = Path(directory)
            for name in files:
                (data / name).write_bytes((diag.DATA / name).read_bytes())
            cases = [
                ("groups.csv", 1, "group", "01-2", "group index"),
                ("steps.csv", 1, "clip_factor", "0.1", "step telemetry"),
                ("diagnostics_chains.csv", 1, "weighted_kl", "0", "Chain weight"),
                ("diagnostics_chains.csv", 1, "chain", "2", "Chain coverage"),
                ("diagnostics_adam.csv", 3, "cos_m", "nan", "nonfinite"),
                ("diagnostics_adam.csv", 3, "logged_update_norm", "1", "norm mismatch"),
                ("diagnostics_adam.csv", 3, "old_norm_ratio", "10", "geometry"),
            ]
            for name, index, field, value, error in cases:
                with self.subTest(file=name, field=field):
                    path = data / name
                    with path.open(encoding="ascii", newline="") as f:
                        rows = list(csv.reader(f))
                    rows[index][rows[0].index(field)] = value
                    with path.open("w", encoding="ascii", newline="") as f:
                        csv.writer(f).writerows(rows)
                    with self.assertRaisesRegex(ValueError, error):
                        diag.summary(data)
                    path.write_bytes((diag.DATA / name).read_bytes())

    def test_json_round_trip(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            diag.main(["--json"])
        self.assertEqual(json.loads(stream.getvalue()), self.report)
