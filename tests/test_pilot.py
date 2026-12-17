"""Regression and negative tests for the standalone scenario-level replay."""

import gzip
import tempfile
import unittest
from pathlib import Path

from reward_audit import pilot


class PilotTests(unittest.TestCase):
    def test_supplementary_exclusions(self):
        result = pilot.sensitivity()
        for key, counts, bounds in [
            ("D_sensitivity", (274, 267, 896), (-0.462962962963, 2.120535714286)),
            ("V_sensitivity", (184, 178, 600), (-0.844594594595, 3.125)),
        ]:
            row = result[key]
            self.assertEqual((row["left"], row["right"], row["starts"]), counts)
            for value, expected in zip(row["ci95_pp"], bounds, strict=True):
                self.assertAlmostEqual(value, expected, places=10)

    def test_frozen_paired_counts_and_intervals(self):
        # Reference numerators, starts per side, scenarios and 95% endpoints in pp.
        expected = {
            "P1": (476, 424, 1864, 60, 1.180257510730, 4.487283549784),
            "D": (298, 291, 928, 58, -0.431034482759, 2.047413793103),
            "V": (200, 194, 616, 39, -0.822368421053, 3.045860389610),
            "G_train": (37, 32, 928, 58, 0.0, 1.400862068966),
            "G_validation": (34, 30, 616, 39, -0.801282051282, 2.365839397089),
        }
        result = pilot.summary()
        self.assertEqual(set(result), set(expected))
        for metric, (left, right, starts, scenarios, lo, hi) in expected.items():
            with self.subTest(metric=metric):
                row = result[metric]
                self.assertEqual((row["left"], row["right"]), (left, right))
                self.assertEqual((row["starts"], row["scenarios"]), (starts, scenarios))
                self.assertAlmostEqual(row["delta_pp"], 100 * (left - right) / starts)
                self.assertAlmostEqual(row["ci95_pp"][0], lo, places=10)
                self.assertAlmostEqual(row["ci95_pp"][1], hi, places=10)

    def test_resample_paired_scenarios_but_weight_starts_equally(self):
        # One tiny scenario favors the left and a larger one favors the right.
        rows = [(8, 8, 0), (24, 0, 24)]
        result = pilot._paired_difference(rows, [(2, 0), (1, 1), (0, 2)])
        self.assertEqual(result["delta_pp"], -50.0)
        self.assertAlmostEqual(result["ci95_pp"][0], -97.5)
        self.assertAlmostEqual(result["ci95_pp"][1], 92.5)

    def test_invalid_counts_or_duplicate_scenarios_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenarios.csv"
            header = "metric,scenario,starts,left,right\n"
            path.write_text(header + "P1,1,8,9,2\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "Invalid counts"):
                pilot._read_scenarios(path)
            path.write_text(header + "P1,1,8,3,2\n" * 2, encoding="ascii")
            with self.assertRaisesRegex(ValueError, "order"):
                pilot._read_scenarios(path)

    def test_g_cannot_exceed_attempts(self):
        data = (pilot.DATA / "pilot_scenarios.csv").read_text(encoding="ascii").splitlines()
        for i, line in enumerate(data):
            if line.startswith("G_train,"):
                metric, scene, starts, _, right = line.split(",")
                data[i] = ",".join([metric, scene, starts, starts, right])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenarios.csv"
            path.write_text("\n".join(data), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "subset"):
                pilot._read_scenarios(path)

    def test_incorrect_weight_sum_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draws.csv.gz"
            with gzip.open(path, "wt", encoding="ascii") as f:
                f.write("scenarios,draw,multiplicities\n39,1," + " ".join(["0"] * 39))
            with self.assertRaisesRegex(ValueError, "weights"):
                pilot._read_draws(path)


if __name__ == "__main__":
    unittest.main()
