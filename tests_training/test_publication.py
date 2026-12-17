"""Exercise both sides of the frozen weight protocol on a CPU, with no NCCL or HTTP."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mtgrpo.runtime import offline_cpu, tiny_trainer
offline_cpu()
import torch

from mtgrpo.publication import (Conflict, RerunControl, WeightSync, lora_layers,
                                restore_sampler, worker_class)
from mtgrpo.train import fingerprint, train


class Mailbox:
    """Only replace the collective and the vLLM model loader."""
    def __init__(self):
        self.device = "cpu"
        self.model_runner = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1)))
        self.mail, self.loaded = {}, {}
        self.fail = None

    def update_named_param(self, name, dtype, shape):
        value = self.mail.pop(name)
        if name == self.fail or str(value.dtype) != dtype or list(value.shape) != shape:
            raise RuntimeError("Failed tensor transfer")
        self.loaded[name] = value.clone()


class LocalEngine:
    def __init__(self):
        self.worker = worker_class(Mailbox)()
        self.events = []
        self.bad_ack = False

    async def wait_for_requests_to_drain(self):
        self.events.append("drain")

    async def reset_prefix_cache(self):
        self.events.append("reset")

    async def collective_rpc(self, name, args=()):
        if name in ("init_communicator", "close_communicator"):
            return
        self.events.append(name)
        reply = getattr(self.worker, name)(*args)
        return [0 if self.bad_ack and name.startswith("bfcl_commit") else reply]


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.loop = self.enterContext(asyncio.Runner())
        self.barrier = self.enterContext(patch.object(torch.cuda, "synchronize"))
        self.trainer = self.enterContext(tiny_trainer())
        self.model = self.trainer.model
        self.adapter, self.layers = lora_layers(self.model)
        self.assertEqual(len(self.layers), 7)
        self.connect(0)

    def connect(self, step):
        self.engine = LocalEngine()
        self.control = RerunControl(self.engine, dict(restore_step=step))
        self.sampler = SimpleNamespace(version=0, instance=self.control.instance, control=self.command)
        self.sync = WeightSync(self.sampler, "cpu")
        self.sync.client = SimpleNamespace(update_named_param=self.transfer)
        self.command("/init_communicator/", dict(world_size=2, port=12001, client_device_uuid="cpu"))

    def command(self, path, body=None):
        if path == "/bfcl/status":
            return self.control.status()
        return self.loop.run(self.control.command(path, body, self.sampler.instance))

    def transfer(self, name, tensor):
        self.engine.worker.mail[name] = tensor
        self.command("/update_named_param/", dict(name=name, dtype=str(tensor.dtype), shape=list(tensor.shape)))

    def test_live_update_and_merged_weights(self):
        before = fingerprint(self.model)
        base = {n: layer.get_base_layer().weight.detach().clone() for n, layer in self.layers.items()}
        train(self.trainer, steps=1)
        trained = fingerprint(self.model)
        self.assertNotEqual(before, trained)
        with self.control.reader(self.sampler.instance, "0"), self.assertRaises(Conflict):
            self.sync.publish(self.model, 1)
        self.assertEqual(self.sync.publish(self.model, 1), 1)
        self.assertEqual(self.engine.events, ["drain", "bfcl_begin_policy"] +
                         ["update_named_param"] * 7 + ["bfcl_commit_policy", "reset"])
        self.assertEqual(fingerprint(self.model), trained)
        self.assertEqual(set(self.engine.worker.loaded), set(base))
        self.assertTrue(any(not torch.equal(base[k], v) for k, v in self.engine.worker.loaded.items()))
        for name, layer in self.layers.items():
            a = layer.lora_A[self.adapter].weight
            b = layer.lora_B[self.adapter].weight
            expected = base[name] + (b @ a) * layer.scaling[self.adapter]
            torch.testing.assert_close(self.engine.worker.loaded[name], expected, rtol=0, atol=0)
            self.assertTrue(torch.equal(layer.get_base_layer().weight, base[name]))
        with self.assertRaises(Conflict), self.control.reader(self.sampler.instance, "0"):
            pass
        with self.control.reader(self.sampler.instance, "1"):
            self.assertEqual(self.engine.worker.bfcl_policy_version, 1)
        self.barrier.assert_called_once_with("cpu")

    def test_version_bootstrap_then_normal_steps_only(self):
        self.connect(10)  # Protocol version fixture. No claim of ten training steps.
        with self.assertRaises(Conflict), self.control.reader(self.sampler.instance, "0"):
            pass
        with self.assertRaises(Conflict):
            self.sync.publish(self.model, 1)
        with self.assertRaises(ValueError):
            restore_sampler(self.sync, self.model, 20)
        receipt = restore_sampler(self.sync, self.model, 10)
        self.assertEqual((receipt["projection_count"], self.sampler.version), (7, 10))
        with self.assertRaises(ValueError):
            restore_sampler(self.sync, self.model, 10)
        with self.assertRaises(ValueError):
            self.sync.publish(self.model, 12)
        self.assertEqual(self.sync.publish(self.model, 11), 11)

    def test_last_transfer_failure_keeps_partial_weights_unreadable(self):
        self.engine.worker.fail = list(self.layers)[-1]
        with self.assertRaisesRegex(RuntimeError, "Failed tensor"):
            self.sync.publish(self.model, 1)
        self.assertEqual(len(self.engine.worker.loaded), 6)
        self.assertEqual((self.control.phase, self.sampler.version), ("failed", 0))
        for v in ("0", "1"):
            with self.assertRaises(Conflict), self.control.reader(self.sampler.instance, v):
                pass
        self.barrier.assert_not_called()

    def test_bad_ack_keeps_committed_version_offline(self):
        self.engine.bad_ack = True
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            self.sync.publish(self.model, 1)
        self.assertEqual(self.engine.worker.bfcl_policy_version, 1)
        self.assertEqual((self.sampler.version, self.control.phase), (0, "failed"))
        self.assertNotIn("reset", self.engine.events)
        with self.assertRaises(Conflict), self.control.reader(self.sampler.instance, "1"):
            pass
