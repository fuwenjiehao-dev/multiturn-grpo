"""Single-writer checkpoints between optimizer steps in the CPU example."""

from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path


def require_version(expected: int, observed: int) -> None:
    """Check a rollout's policy tag or the sampler's acknowledgement."""
    if type(expected) is not int or type(observed) is not int or expected < 0 or observed != expected:
        raise ValueError(f"Policy version mismatch: expected {expected!r}, observed {observed!r}")


def _encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _identity(model, optimizer, config):
    import torch

    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    names = {id(p): name for name, p in trainable.items()}
    # PyTorch restores optimizer slots by position, even for same-shaped parameters.
    order = [[names.get(id(p)) for p in group["params"]] for group in optimizer.param_groups]
    flat = [name for group in order for name in group]
    if not trainable or len(flat) != len(names) or set(flat) != set(trainable):
        raise ValueError("Optimizer must cover each trainable parameter exactly once")

    digest = sha256(_encode([config, str(type(model)), str(type(optimizer)), order]))
    for name, tensor in chain(model.named_parameters(), model.named_buffers()):
        if tensor.device.type != "cpu":
            raise ValueError("Expected a CPU model")
        digest.update(_encode([name, list(tensor.shape), str(tensor.dtype), name in trainable]))
        if name not in trainable:
            # Hash the frozen base in bounded chunks without requiring NumPy.
            raw = tensor.detach().reshape(-1).contiguous().view(torch.uint8)
            for chunk in raw.split(65536):
                digest.update(bytes(chunk.tolist()))
    return trainable, digest.hexdigest()


def _marker(root, identity):
    marker = json.loads((root / "latest.json").read_bytes())
    step = marker["step"]
    if type(step) is not int or step < 1 or marker["identity"] != identity:
        raise ValueError("Invalid step or different config, model or optimizer layout")
    return step, marker["sha256"]


def _digest(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(root: Path, step: int, model, optimizer, config: dict) -> None:
    """Commit a new positive, increasing policy version after an optimizer update."""
    import torch

    if type(step) is not int or step < 1:
        raise ValueError("Expected a positive step")
    root = Path(root)
    trainable, identity = _identity(model, optimizer, config)
    marker = root / "latest.json"
    if marker.exists() and step <= _marker(root, identity)[0]:
        raise ValueError("Step must advance past the committed version")
    if not all(torch.isfinite(p).all() for p in trainable.values()):
        raise ValueError("Nonfinite trainable parameter")
    state = {
        "step": step,
        "identity": identity,
        "trainable": {name: p.detach().clone() for name, p in trainable.items()},
        "optimizer": optimizer.state_dict(),
        "rng": torch.get_rng_state(),
    }
    root.mkdir(parents=True, exist_ok=True)
    # This file is invisible to readers until the final marker replacement.
    with (root / f"step-{step}.pt").open("w+b") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
        stream.seek(0)
        digest = _digest(stream)
    pending = root / ".latest.tmp"
    with pending.open("wb") as stream:
        stream.write(_encode({"step": step, "identity": identity, "sha256": digest}))
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(marker)


def load_checkpoint(root: Path, model, optimizer, config: dict) -> int:
    """Restore the latest committed CPU state and return the completed step."""
    import torch

    root = Path(root)
    trainable, identity = _identity(model, optimizer, config)
    step, digest = _marker(root, identity)
    with (root / f"step-{step}.pt").open("rb") as stream:
        if _digest(stream) != digest:
            raise ValueError("Checkpoint digest mismatch")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    require_version(step, state["step"])
    saved = state["trainable"]
    if state["identity"] != identity or saved.keys() != trainable.keys():
        raise ValueError("Incompatible checkpoint")
    for name, p in trainable.items():
        value = saved[name]
        if value.shape != p.shape or value.dtype != p.dtype or not torch.isfinite(value).all():
            raise ValueError(f"Invalid parameter: {name}")

    optimizer.load_state_dict(state["optimizer"])
    with torch.no_grad():
        for name, p in trainable.items():
            p.copy_(saved[name])
    torch.set_rng_state(state["rng"])
    return step
