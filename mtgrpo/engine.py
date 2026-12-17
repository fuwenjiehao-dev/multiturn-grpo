"""A single-rank reduction over one fixed-policy batch of multi-turn trajectories."""
from __future__ import annotations

from dataclasses import dataclass
import math

from . import core, prefix
from .checkpoint import require_version


@dataclass
class Batch:
    episodes: list
    chains: list
    work: list
    groups: int
    mixed_groups: int


def prepare(episodes, k, reward, version) -> Batch:
    """Validate a complete batch, then weight tokens uniformly within each trajectory."""
    if k < 2 or not episodes or len(episodes) % k:
        raise ValueError("Expected one or more complete groups")
    seen = set()
    for e in episodes:
        require_version(version, e["policy_version"])
        for s in e["segments"]:
            # In-process samples can inherit the trajectory tag. If the sampler
            # supplied a tag for a turn, check it even on an empty completion.
            if "policy_version" in s:
                require_version(e["policy_version"], s["policy_version"])
            if id(s) in seen:
                raise ValueError("Segment objects must belong to a single trajectory")
            seen.add(id(s))
            logs = s["behavior_logprobs"]
            if (len(logs) != len(s["completion_ids"]) or
                    any(not math.isfinite(x) or x > 0 for x in logs)):
                raise ValueError("Invalid behavior log probabilities")
    groups = [core.plans(episodes[i:i + k], reward) for i in range(0, len(episodes), k)]
    work = [(s, a, w / len(groups)) for rows, _, _ in groups for s, a, w in rows]
    if not work:
        raise ValueError("No tokens to score")
    chains = prefix.split_chains(episodes)
    if sum(len(c.segments) for c in chains) != len(work):
        raise ValueError("Incomplete chain coverage")
    return Batch(episodes, chains, work, len(groups), sum(std > 0 for _, _, std in groups))


def _separate(trainer, segment, advantage, weight):
    """Unshared reference. Ask TRL to score the full prompt afresh at every call."""
    import torch

    model = trainer.model
    prompt = torch.tensor([segment["prompt_ids"]])
    answer = torch.tensor([segment["completion_ids"]])
    ids = torch.cat([prompt, answer], dim=1)
    with torch.no_grad(), model.disable_adapter():
        reference, _ = trainer._get_per_token_logps_and_entropies(
            model, ids, torch.ones_like(ids), answer.size(1))
    behavior = torch.tensor([segment["behavior_logprobs"]], dtype=torch.float32)
    inputs = dict(prompt_ids=prompt, prompt_mask=torch.ones_like(prompt),
                  completion_ids=answer, completion_mask=torch.ones_like(answer),
                  ref_per_token_logps=reference, advantages=torch.tensor([advantage]),
                  sampling_per_token_logps=behavior)
    loss = trainer.decision_loss(model, inputs) * weight
    d = reference - trainer.decision_logps
    kl = (d.exp() - d - 1).mean().double() * weight
    ratio = (trainer.decision_logps - behavior)[0]
    trainer._metrics["train"].clear()
    return loss, kl, [ratio]


def backward(trainer, batch, *, shared):
    """Backpropagate one chain or segment at a time. Leave gradients unclipped."""
    import torch

    model = trainer.model
    model.train()
    model.zero_grad(set_to_none=True)
    if shared:
        weights = {id(s): (adv, w) for s, adv, w in batch.work}
        parts = (prefix.chain_loss(trainer, model, model, c, weights) for c in batch.chains)
    else:
        parts = (_separate(trainer, s, adv, weight) for s, adv, weight in batch.work)
    loss_total = kl_total = 0.0
    ratios = []
    for loss, kl, values in parts:
        if not torch.isfinite(loss) or not torch.isfinite(kl):
            raise FloatingPointError("Non-finite loss or KL")
        trainer.accelerator.backward(loss)
        loss_total += loss.detach().item()
        kl_total += kl.item()
        ratios.extend(values)
    token_count = sum(e["generated_tokens"] for e in batch.episodes)
    counts = core.is_counts(ratios, 3, trainer.accelerator.device)
    return dict(loss=loss_total, kl=kl_total, log_ratios=ratios,
                correction=core.is_summary(counts.tolist(), 3, token_count))


def gradients(model):
    """Capture every trainable tensor, including a failure for disconnected paths."""
    import torch

    out = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise FloatingPointError(f"Disconnected or nonfinite gradient in {name}")
        out[name] = p.grad.detach().clone()
    if not out:
        raise RuntimeError("No trainable parameters")
    return out
