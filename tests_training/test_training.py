"""CPU integration tests. The only weights are random, in memory, or in a temp directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mtgrpo.runtime import offline_cpu, tiny_trainer
offline_cpu()
import torch

from mtgrpo import engine, prefix
from mtgrpo.train import train
from mtgrpo.verify import compare, fixture


class TrainingTests(unittest.TestCase):
    def test_all_trainable_gradients_kl_ratios_and_logps(self):
        with tiny_trainer() as tr:
            result = compare(tr)
        self.assertEqual((result["segments"], result["chains"], result["targets"]), (8, 5, 15))
        self.assertEqual(result["trainable_tensors"], 14)
        self.assertEqual(result["tokens_above_cap"], 3)
        self.assertEqual(result["device"], "cpu")
        self.assertGreater(result["segment_kl"], 1e-5)
        self.assertLess(result["loss_relative_error"], 1e-5)
        self.assertLess(result["gradient_relative_error"], 1e-4)
        self.assertLess(result["worst_tensor_relative_error"], 1e-4)
        self.assertTrue(all(x["reference_norm"] > 0 for x in result["tensor_errors"].values()))

    def test_zero_advantages_still_have_kl_gradient(self):
        with tiny_trainer() as tr:
            rows = fixture(tr)
            for episode in rows:
                episode["r_official"] = 0
            batch = engine.prepare(rows, 2, "official", 0)
            self.assertTrue(all(a == 0 for _, a, _ in batch.work))
            result = engine.backward(tr, batch, shared=True)
            self.assertGreater(result["kl"], 1e-5)
            self.assertAlmostEqual(result["loss"], tr.beta * result["kl"], places=8)
            self.assertGreater(sum(p.norm().item() for p in engine.gradients(tr.model).values()), 1e-5)
            # Controlled ablation on these same inputs. No optimizer step.
            tr.beta = 0.
            ablated = engine.backward(tr, batch, shared=True)
            self.assertEqual(ablated["loss"], 0.)
            self.assertTrue(all(g.count_nonzero() == 0 for g in engine.gradients(tr.model).values()))

    def test_reference_detects_a_shifted_target(self):
        with tiny_trainer() as tr:
            rows = fixture(tr)
            chains = prefix.split_chains(rows)
            positions = prefix.positions

            def wrong(chain):
                indices = positions(chain)
                if chain.slot == 0:
                    indices[0] += 1  # read the answer instead of predicting its first token
                return indices

            with patch.object(prefix, "positions", side_effect=wrong):
                check = prefix.check_policy(tr, tr.model, chains, rows)
            self.assertGreater(check["max_abs"], 1e-5)

    def test_analytic_gradient_for_capped_sampling_correction(self):
        with tiny_trainer() as tr:
            model = tr.model
            ids = torch.tensor([[2, 3, 4]])
            mask = torch.ones_like(ids)
            logp, _ = tr._get_per_token_logps_and_entropies(model, ids, mask, 2)
            old = logp.detach()
            data = dict(prompt_ids=ids[:, :1], prompt_mask=mask[:, :1],
                        completion_ids=ids[:, 1:], completion_mask=mask[:, 1:],
                        advantages=torch.ones(1), ref_per_token_logps=old,
                        sampling_per_token_logps=old - torch.log(torch.tensor([[4., .5]])))
            actual = tr.decision_loss(model, data)
            # At the reference point KL has zero first derivative.
            expected = -(torch.tensor([[3., .5]]) * (logp - old).exp()).mean()
            torch.testing.assert_close(actual, expected)
            params = [p for p in model.parameters() if p.requires_grad]
            a, b = torch.autograd.grad(actual, params), torch.autograd.grad(expected, params)
            self.assertGreater(sum(g.norm().item() for g in b), 0)
            for g, ref in zip(a, b, strict=True):
                torch.testing.assert_close(g, ref, rtol=1e-5, atol=1e-6)

    def test_replayed_update_is_identical_after_checkpoint(self):
        with tiny_trainer() as tr:
            baseline = train(tr, 3)
        with TemporaryDirectory() as tmp:
            with tiny_trainer() as tr:
                first = train(tr, 1, checkpoint_dir=Path(tmp))
            with tiny_trainer() as tr:
                following = train(tr, 3, checkpoint_dir=Path(tmp), resume=True)
            self.assertEqual(first + following, baseline)
        self.assertEqual(len({r["adapter_sha256"] for r in baseline}), 3)
        self.assertEqual([r["sampled_version"] for r in baseline], [0, 1, 2])

    def test_corrected_arm_uses_fresh_multiturn_samples(self):
        with tiny_trainer() as tr:
            rows = train(tr, 2, reward="fix_credited")
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertEqual((r["segments"], r["chains"]), (32, 16))
            self.assertEqual(r["reward"], "fix_credited")
        self.assertTrue(any(r["grad_norm_before_clip"] > 0 for r in rows))

    def test_prefix_breaks_and_turn_order(self):
        with tiny_trainer() as tr:
            episodes = fixture(tr)
        chains = prefix.split_chains(episodes)
        self.assertEqual([c.indices for c in chains], [[0, 1, 2], [0, 1], [2], [0], [0]])
        self.assertEqual(prefix.positions(chains[0]), [0, 1, 3, 5, 6, 7])
        self.assertEqual(prefix.positions(chains[1]), [1, 3, 4])
        batch = engine.prepare(episodes, 2, "official", 0)
        self.assertAlmostEqual(sum(w for _, _, w in batch.work), 1.)
        self.assertAlmostEqual(sum(w for _, _, w in batch.work[:3]), .25)
        self.assertAlmostEqual(batch.work[0][2], .25 * 2 / 6)

    def test_reject_malformed_batch(self):
        with tiny_trainer() as tr:
            episodes = fixture(tr)
        def check():
            with self.assertRaises(ValueError):
                engine.prepare(episodes, 2, "official", 0)
        episodes[1]["policy_version"] = 3
        check()
        episodes[1]["policy_version"] = 0
        episodes[1]["id"] = "b"
        check()
        episodes[1]["id"] = "a"
        episodes[1]["generated_tokens"] += 1
        check()
        episodes[1]["generated_tokens"] -= 1
        episodes[1]["segments"][0]["behavior_logprobs"][0] = float("nan")
        check()
