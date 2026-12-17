"""Pilot policy publication, with injectable client, engine and worker transport.

Reader and writer calls on a controller must share a single event loop.
The original worker assumes a GPU barrier. CPU tests substitute a mock.
"""
import asyncio
from contextlib import contextmanager
from uuid import uuid4


def lora_layers(policy):
    """Return Qwen's native projection names, without modifying training weights."""
    from peft.tuners.lora.layer import Linear

    active = policy.active_adapters
    if len(active) != 1:
        raise ValueError("Expected exactly one active LoRA adapter")
    adapter = active[0]
    cfg = policy.peft_config[adapter]
    if cfg.bias != "none" or cfg.modules_to_save or getattr(cfg, "use_dora", False):
        raise ValueError("Only the reviewed bias-free Qwen linear LoRA configuration can be synchronized")
    layers = {}
    for name, layer in policy.get_base_model().named_modules():
        if isinstance(layer, Linear) and adapter in layer.lora_A:
            if layer.merged or layer.fan_in_fan_out or getattr(layer.lora_B[adapter], "bias", None) is not None:
                raise ValueError(f"Unsupported adapter layout for {name}")
            layers[name + ".weight"] = layer
    if not layers:
        raise ValueError("No trainable LoRA projections to synchronize")
    return adapter, layers


class WeightSync:
    def __init__(self, sampler, device, group_port=51216):
        self.sampler, self.device, self.port = sampler, device, group_port
        self.client = None

    def publish(self, policy, version):
        import torch

        prior = self.sampler.version
        if self.client is None or version != prior + 1:
            raise ValueError("Expected one publication per optimizer update")
        adapter, layers = lora_layers(policy)
        manifest = list(layers)
        claim = {"instance": self.sampler.instance, "prior": prior, "version": version, "names": manifest}
        self.sampler.control("/bfcl/begin", claim)
        with torch.no_grad():
            for name, layer in layers.items():
                base = layer.get_base_layer().weight
                merged = (base + layer.get_delta_weight(adapter)).to(base.dtype).contiguous()
                self.client.update_named_param(name, merged)
                del merged
        ack = self.sampler.control("/bfcl/commit", {"instance": self.sampler.instance, "version": version})
        if ack["instance"] != self.sampler.instance or ack["worker_versions"] != [version]:
            raise RuntimeError("Workers did not confirm publication")
        status = self.sampler.control("/bfcl/status")
        if status["phase"] != "ready" or status["instance"] != self.sampler.instance or status["policy_version"] != version:
            raise RuntimeError("Published policy is unavailable for sampling")
        self.sampler.version = version
        return version


RESTORE_STEPS = (10, 20, 30, 40, 50)


def check_step(step):
    if type(step) is not int or step not in RESTORE_STEPS:
        raise ValueError("Expected a committed, non-final 2-P-f checkpoint step")


def restore_sampler(weight_sync, policy, step):
    """Run inside WeightSync after restoring the verified adapter, before any rollout.

    Abandon the communicator and server on any exception, as for an interrupted
    normal publication. No retries or speculative local version changes.
    """
    import torch

    check_step(step)
    sampler = weight_sync.sampler
    if weight_sync.client is None or sampler.version != 0:
        raise ValueError("Restore requires a fresh, connected server")
    instance = sampler.instance
    status = sampler.control("/bfcl/status")
    if (status["instance"] != instance or status["phase"] != "ready"
            or status["policy_version"] != 0 or status.get("restore_step") != step):
        raise ValueError("Wrong sampler or checkpoint for 2-P-f restore")

    adapter, layers = lora_layers(policy)
    claim = dict(instance=instance, version=step, restore=True)
    reply = sampler.control("/bfcl/begin", dict(claim, prior=0, names=list(layers)))
    if reply.get("ready_for_weights") is not True or reply.get("restore_step") != step:
        raise RuntimeError("Sampler did not accept checkpoint transfer")
    # Same merge, order and transport as WeightSync.publish. All projection
    # tensors must reach the worker even when an individual delta is zero.
    with torch.no_grad():
        for name, layer in layers.items():
            base = layer.get_base_layer().weight
            merged = (base + layer.get_delta_weight(adapter)).to(base.dtype).contiguous()
            weight_sync.client.update_named_param(name, merged)
            del merged
    ack = sampler.control("/bfcl/commit", claim)
    if (ack["instance"] != instance or ack["worker_versions"] != [step]
            or ack["projection_count"] != len(layers)):
        raise RuntimeError("Incomplete checkpoint acknowledgement")
    status = sampler.control("/bfcl/status")
    if (status["instance"] != instance or status["phase"] != "ready"
            or status["policy_version"] != step or status["restore_step"] != step):
        raise RuntimeError("Restored version unavailable for sampling")
    sampler.version = step
    return dict(ack, policy_version=step)


class Conflict(ValueError):
    pass


class PolicyControl:
    """Serialize updates on the API event loop. Generation requests run concurrently."""

    def __init__(self, engine, metadata):
        self.engine = engine
        self.metadata = metadata
        self.instance = uuid4().hex
        self.version = 0
        self.phase = "ready"
        self.active = 0
        self.names = ()
        self.index = 0
        self.pending = None
        self.connected = False
        self.lock = asyncio.Lock()

    def status(self):
        return dict(self.metadata, instance=self.instance, policy_version=self.version, phase=self.phase)

    def check_instance(self, instance):
        if instance != self.instance:
            raise Conflict("Unexpected vLLM instance")

    @contextmanager
    def reader(self, instance, version):
        self.check_instance(instance)
        if self.phase != "ready" or version != str(self.version):
            raise Conflict("Requested policy version is unavailable")
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1

    async def finish_pending(self):
        if self.pending is not None:
            try:
                await self.pending
            except BaseException:
                self.phase = "failed"
                raise
            finally:
                self.pending = None

    async def command(self, path, data, instance):
        self.check_instance(instance)
        if path == "/bfcl/abort":
            self.phase = "failed"
            return {"restart_required": True}
        async with self.lock:
            if path == "/init_communicator/":
                if self.connected or self.phase != "ready" or self.active:
                    raise Conflict("Communicator already in use")
                if data["world_size"] != 2 or not 0 < data["port"] < 65536:
                    raise Conflict("One server GPU and one training GPU are required")
                # The HTTP reply must precede NCCL setup on the trainer.
                args = ("127.0.0.1", data["port"], 2, data["client_device_uuid"])
                self.pending = asyncio.create_task(self.engine.collective_rpc("init_communicator", args=args))
                self.connected = True
                return {"queued": True}
            if path == "/close_communicator/":
                if self.connected:
                    # A failed publication cannot become sampleable on cleanup.
                    await self.finish_pending()
                    await self.engine.collective_rpc("close_communicator")
                    self.connected = False
                return {"closed": True}
            if not self.connected or self.phase == "failed":
                raise Conflict("No usable training communicator")
            if path == "/bfcl/begin":
                names = data["names"]
                if (self.phase != "ready" or self.active or data["prior"] != self.version
                        or data["version"] != self.version + 1 or not isinstance(names, list)
                        or not names or len(names) != len(set(names))):
                    raise Conflict("Publication conflicts with active sampling or the previous version")
                self.phase = "updating"
                await self.finish_pending()
                # The base OpenAI endpoint may have observed an aborted request.
                # Wait for the engine itself to drain before changing weights.
                try:
                    await self.engine.wait_for_requests_to_drain()
                    await self.engine.collective_rpc("bfcl_begin_policy", args=(self.version + 1, names))
                except BaseException:
                    self.phase = "failed"
                    raise
                self.names, self.index = tuple(names), 0
                return {"ready_for_weights": True}
            if self.phase != "updating":
                raise Conflict("No publication in progress")
            await self.finish_pending()
            if self.phase != "updating":
                raise Conflict("Publication was aborted")
            if path == "/update_named_param/":
                if self.index >= len(self.names) or self.names[self.index] != data["name"]:
                    raise Conflict("Repeated, omitted or reordered projection in publication")
                args = (data["name"], data["dtype"], data["shape"])
                self.pending = asyncio.create_task(self.engine.collective_rpc("update_named_param", args=args))
                self.index += 1
                return {"queued": True}
            if path == "/bfcl/commit":
                v = data["version"]
                if v != self.version + 1 or self.index != len(self.names):
                    raise Conflict("Incomplete publication")
                try:
                    confirmed = await self.engine.collective_rpc("bfcl_commit_policy", args=(v,))
                    if confirmed != [v]:
                        raise RuntimeError(f"Worker version mismatch: {confirmed}")
                    await self.engine.reset_prefix_cache()
                    if self.phase != "updating":
                        raise Conflict("Publication was aborted")
                except BaseException:
                    self.phase = "failed"
                    raise
                self.version, self.phase = v, "ready"
                self.names = ()
                return {"instance": self.instance, "worker_versions": confirmed}
            raise Conflict("Unknown control operation")


class RerunControl(PolicyControl):
    def __init__(self, engine, metadata):
        super().__init__(engine, metadata)
        self.restore_step = metadata["restore_step"]
        if self.restore_step != 0 or type(self.restore_step) is not int:
            check_step(self.restore_step)

    def reader(self, instance, version):
        if self.version < self.restore_step:
            raise Conflict("Checkpoint not restored")
        return super().reader(instance, version)

    async def command(self, path, data, instance):
        # Normal init, tensor transfer, abort, cleanup and later optimizer
        # updates keep the original queue, lock and strict +1 version checks.
        if path not in ("/bfcl/begin", "/bfcl/commit"):
            return await super().command(path, data, instance)
        if not data.get("restore"):
            if self.version < self.restore_step:
                raise Conflict("Sampler requires a checkpoint before normal updates")
            return await super().command(path, data, instance)

        self.check_instance(instance)
        async with self.lock:
            step = self.restore_step
            if (not step or self.version != 0 or self.active or not self.connected
                    or data["restore"] is not True or type(data.get("version")) is not int
                    or data["version"] != step):
                raise Conflict("Unexpected restore step or server state")
            if path == "/bfcl/begin":
                names = data.get("names")
                if (self.phase != "ready" or data.get("prior") != 0 or not isinstance(names, list)
                        or not names or not all(isinstance(n, str) for n in names) or len(set(names)) != len(names)):
                    raise Conflict("Invalid restore request")
                self.phase = "updating"
                await self.finish_pending()
                try:
                    await self.engine.wait_for_requests_to_drain()
                    received = await self.engine.collective_rpc("bfcl_begin_restore", args=(step, names))
                    if received != [len(names)] or self.phase != "updating":
                        raise RuntimeError("Worker rejected the restore manifest or publication aborted")
                except BaseException:
                    self.phase = "failed"
                    raise
                self.names, self.index = tuple(names), 0
                return dict(ready_for_weights=True, restore_step=step)

            if self.phase != "updating" or not self.names or self.index != len(self.names):
                raise Conflict("Incomplete restore")
            await self.finish_pending()  # last RPC was queued before the NCCL sender ran
            if self.phase != "updating":
                raise Conflict("Restore aborted")
            try:
                confirmed = await self.engine.collective_rpc("bfcl_commit_restore", args=(step,))
                if confirmed != [step]:
                    raise RuntimeError(f"Checkpoint worker version mismatch: {confirmed}")
                await self.engine.reset_prefix_cache()
                if self.phase != "updating":
                    raise Conflict("Restore aborted")
            except BaseException:
                self.phase = "failed"
                raise
            self.version, self.phase = step, "ready"
            self.names = ()
            return dict(instance=self.instance, worker_versions=confirmed, projection_count=self.index)


def worker_class(WeightSyncWorkerExtension):
    """Bind the two original worker classes to a supplied TRL transport base."""

    class VersionedWorker(WeightSyncWorkerExtension):
        bfcl_policy_version = 0
        bfcl_pending_names = None

        def bfcl_begin_policy(self, version, names):
            if version != self.bfcl_policy_version + 1 or self.bfcl_pending_names is not None:
                raise ValueError("Worker policy version mismatch")
            layers = self.model_runner.model.config.num_hidden_layers
            expected = {f"model.layers.{i}.{sub}.{proj}_proj.weight" for i in range(layers)
                        for sub, projs in (("self_attn", ("q", "k", "v", "o")), ("mlp", ("gate", "up", "down")))
                        for proj in projs}
            if len(names) != len(expected) or set(names) != expected:
                raise ValueError("Expected all and only the Qwen3 LoRA projection weights")
            self.bfcl_pending_names = list(reversed(names))

        def update_named_param(self, name, dtype, shape):
            if not self.bfcl_pending_names or self.bfcl_pending_names[-1] != name:
                raise ValueError("Unexpected worker weight transfer")
            WeightSyncWorkerExtension.update_named_param(self, name, dtype, shape)
            self.bfcl_pending_names.pop()

        def bfcl_commit_policy(self, version):
            import torch

            if self.bfcl_pending_names != [] or version != self.bfcl_policy_version + 1:
                raise ValueError("Worker did not load the complete adapter")
            torch.cuda.synchronize(self.device)
            self.bfcl_pending_names = None
            self.bfcl_policy_version = version
            return self.bfcl_policy_version

    class RerunWorker(VersionedWorker):
        bfcl_restore_target = None

        def bfcl_begin_restore(self, step, names):
            check_step(step)
            if (self.bfcl_policy_version != 0 or self.bfcl_pending_names is not None
                    or self.bfcl_restore_target is not None):
                raise ValueError("Checkpoint restore requires a fresh worker")
            layers = self.model_runner.model.config.num_hidden_layers
            expected = {f"model.layers.{i}.{sub}.{proj}_proj.weight" for i in range(layers)
                        for sub, projs in (("self_attn", ("q", "k", "v", "o")), ("mlp", ("gate", "up", "down")))
                        for proj in projs}
            if not names or len(names) != len(expected) or set(names) != expected:
                raise ValueError("Missing, repeated or foreign checkpoint projection")
            # Inherited update_named_param pops a name only after TRL's broadcast,
            # barrier and model.load_weights have all returned successfully.
            self.bfcl_pending_names = list(reversed(names))
            self.bfcl_restore_target = step
            return len(names)

        def bfcl_commit_restore(self, step):
            import torch

            check_step(step)
            if (self.bfcl_restore_target != step or self.bfcl_policy_version != 0
                    or self.bfcl_pending_names != []):
                raise ValueError("Worker did not load the requested complete checkpoint")
            torch.cuda.synchronize(self.device)
            self.bfcl_pending_names = None
            self.bfcl_restore_target = None
            self.bfcl_policy_version = step
            return step

        def bfcl_commit_policy(self, version):
            if self.bfcl_restore_target is not None:
                raise ValueError("Cannot commit a checkpoint as an optimizer update")
            return VersionedWorker.bfcl_commit_policy(self, version)

    return RerunWorker
