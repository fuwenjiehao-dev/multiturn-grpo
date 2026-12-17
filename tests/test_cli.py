"""Offline CLI contract, independently recorded aggregate counts and checksum failures."""
import contextlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reward_audit import __main__ as cli


class RecipeTests(unittest.TestCase):
    def test_json_replay(self):
        out = StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["reproduce", "--json"]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result["pooled_inventory"],
                         {"neither": 7480, "both": 52, "score_only": 72,
                          "advantage_only": 76, "split_items": ["q084"]})
        self.assertEqual(result["pooled_items"],
                         {"edited_items": 7, "moved_items": 6, "split_items": 1})
        for arm, counts in (("official", [466, 5, 7, 1, 1]),
                            ("fix_credited", [469, 4, 5, 1, 1])):
            table = result["audit"][arm]["transitions"]
            self.assertEqual([table[key]["groups"] for key in (
                "unchanged", "constant_swap", "contrast_removed",
                "contrast_created", "contrast_reweighted")], counts)

    def test_user_csv_without_bundled_data(self):
        out = StringIO()
        example = cli.ROOT / "examples" / "paired.csv"
        with patch.object(cli, "DATA", None), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["audit", str(example), "--details", "--json"]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(len(result["groups"]), 5)
        self.assertEqual(result["audit"]["alternate"]["changed_advantages"], 2)
        self.assertFalse(result["audit"]["alternate"]["decomposition"]["applicable"])
        self.assertTrue(result["audit"]["trial"]["decomposition"]["applicable"])

    def test_size_guards_equal_length_strings_with_missing_leading_zeros(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.csv"
            header = "arm,group,item,before,after\n"
            path.write_text(header + "a,b,c,110,101\n", encoding="ascii")
            args = ["audit", str(path), "--size", "4", "--json"]
            err = StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as exc:
                cli.main(args)
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("line 2: expected group size 4, got 3", err.getvalue())
            self.assertIn("leading zeros", err.getvalue())
            path.write_text(header + "a,b,c,0110,0101\n\n", encoding="ascii")
            out = StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(args), 0)
            self.assertEqual(json.loads(out.getvalue())["audit"]["a"]["trajectories"], 4)

    def test_text_shows_magnitude_and_flags_upgrades(self):
        out = StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["audit", str(cli.ROOT / "examples" / "paired.csv"), "--details"])
        for label in ("Absolute change", "Squared change", "Within old passes",
                      "inapplicable", "sum |delta A|"):
            self.assertIn(label, out.getvalue())

    def test_modified_input_or_incomplete_manifest_fails(self):
        with TemporaryDirectory() as t, patch.object(cli, "DATA", Path(t)):
            manifest = Path(t) / "SHA256SUMS"
            manifest.write_text("", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                cli.verify_inputs()
            manifest.write_text("0" * 64 + "  groups.csv\n", encoding="ascii")
            (Path(t) / "groups.csv").write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "checksum"):
                cli.verify_inputs()
