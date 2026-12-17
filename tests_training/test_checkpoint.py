import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

from mtgrpo.checkpoint import load_checkpoint, require_version, save_checkpoint


def make_policy():
    torch.random.default_generator.manual_seed(42)
    base = nn.Linear(3, 3).requires_grad_(False)
    adapter = nn.Linear(3, 1)
    return nn.Sequential(base, adapter), torch.optim.AdamW(adapter.parameters(), lr=0.01)


def update(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    batch = torch.randn(4, 3)
    model(batch).square().mean().backward()
    optimizer.step()
    return batch


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = {"seed": 42, "beta": 0.04}
        self.model, self.opt = make_policy()

    def test_replay_next_update_exactly(self):
        for _ in range(10):
            update(self.model, self.opt)
        save_checkpoint(self.root, 10, self.model, self.opt, self.config)
        state = torch.load(self.root / "step-10.pt", map_location="cpu", weights_only=True)
        self.assertEqual(set(state["trainable"]), {"1.weight", "1.bias"})
        expected = update(self.model, self.opt)

        model, opt = make_policy()
        self.assertEqual(load_checkpoint(self.root, model, opt, self.config), 10)
        self.assertTrue(torch.equal(expected, update(model, opt)))
        for p, q in zip(self.model.parameters(), model.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
            if p.requires_grad:
                self.assertTrue(torch.equal(p.grad, q.grad))
        torch.testing.assert_close(self.opt.state_dict()["state"], opt.state_dict()["state"],
                                   rtol=0, atol=0)
        self.assertEqual(self.opt.state_dict()["param_groups"], opt.state_dict()["param_groups"])

    def test_interrupted_commit_and_retry(self):
        args = (self.model, self.opt, self.config)
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.root, *args)
        update(self.model, self.opt)
        save_checkpoint(self.root, 1, *args)
        update(self.model, self.opt)
        with patch.object(Path, "replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                save_checkpoint(self.root, 2, *args)
        self.assertEqual(load_checkpoint(self.root, *args), 1)
        update(self.model, self.opt)
        save_checkpoint(self.root, 2, *args)
        self.assertEqual(load_checkpoint(self.root, *args), 2)
        for step in (1, 2):
            with self.assertRaises(ValueError):
                save_checkpoint(self.root, step, *args)

    def test_corruption_rejected_before_loading(self):
        save_checkpoint(self.root, 1, self.model, self.opt, self.config)
        (self.root / "step-1.pt").write_bytes(b"incomplete")
        with patch.object(torch, "load") as reader, self.assertRaisesRegex(ValueError, "digest"):
            load_checkpoint(self.root, self.model, self.opt, self.config)
        reader.assert_not_called()

    def test_wrong_config_optimizer_order_or_base(self):
        save_checkpoint(self.root, 1, self.model, self.opt, self.config)
        reverse = torch.optim.AdamW(reversed(list(self.model[1].parameters())))
        with self.assertRaises(ValueError):
            load_checkpoint(self.root, self.model, reverse, self.config)
        with self.assertRaises(ValueError):
            load_checkpoint(self.root, self.model, self.opt, {**self.config, "beta": 0})
        self.model[0].bias.add_(1)
        with self.assertRaises(ValueError):
            load_checkpoint(self.root, self.model, self.opt, self.config)

    def test_marker_must_agree_with_payload_version(self):
        save_checkpoint(self.root, 1, self.model, self.opt, self.config)
        marker = self.root / "latest.json"
        record = json.loads(marker.read_bytes())
        record["step"] = 2
        marker.write_text(json.dumps(record), encoding="utf-8")
        (self.root / "step-1.pt").rename(self.root / "step-2.pt")
        with self.assertRaisesRegex(ValueError, "version"):
            load_checkpoint(self.root, self.model, self.opt, self.config)

    def test_rollout_or_acknowledgement_version(self):
        require_version(0, 0)
        require_version(1, 1)
        for observed in (0, 2, True, 1.0, None):
            with self.assertRaises(ValueError):
                require_version(1, observed)
