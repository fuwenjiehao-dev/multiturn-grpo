"""Share exact token prefixes inside one trajectory.

Extracted from grpo_prefix.py in the training snapshot. See docs/provenance.md.
"""

from dataclasses import dataclass
import math


@dataclass
class Chain:
    slot: int
    indices: list
    segments: list

    def sequence(self):
        last = self.segments[-1]
        return last["prompt_ids"] + last["completion_ids"]

    @property
    def length(self):
        last = self.segments[-1]
        return len(last["prompt_ids"]) + len(last["completion_ids"])


def split_chains(episodes):
    chains = []
    for slot, episode in enumerate(episodes):
        previous = None
        for index, segment in enumerate(episode["segments"]):
            prompt, completion = segment["prompt_ids"], segment["completion_ids"]
            if not completion:
                continue
            if not prompt:
                raise ValueError("A sampled token needs a preceding prompt token")
            if previous is None or prompt[:len(previous)] != previous:
                chains.append(Chain(slot, [], []))
            chains[-1].indices.append(index)
            chains[-1].segments.append(segment)
            previous = prompt + completion
    return chains


def counts(chains):
    full = sum(len(s["prompt_ids"]) + len(s["completion_ids"]) for c in chains for s in c.segments)
    shared = sum(c.length for c in chains)
    return dict(chains=len(chains), segments=sum(len(c.segments) for c in chains),
                chain_forward_tokens=shared, segment_forward_tokens=full,
                chain_to_segment_forward_token_ratio=shared/full if full else None)


def positions(chain):
    """Predict each generated token with the logits one position before it."""
    return [p for s in chain.segments for p in range(len(s["prompt_ids"])-1,
            len(s["prompt_ids"])+len(s["completion_ids"])-1)]


def forward(model, trainer, chain, entropy=False):
    import torch
    from trl.trainer.utils import entropy_from_logits, selective_log_softmax

    device = trainer.accelerator.device
    ids = torch.tensor([chain.sequence()], dtype=torch.long, device=device)
    keep = torch.tensor(positions(chain), dtype=torch.long, device=device)
    # Qwen3 applies this index to its final hidden states BEFORE the vocabulary head.
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   logits_to_keep=keep, use_cache=False).logits / trainer.temperature
    labels = ids.index_select(1, keep + 1)
    logps = selective_log_softmax(logits, labels)
    with torch.no_grad():
        entropies = entropy_from_logits(logits) if entropy else None
    return logps, entropies


def chain_loss(trainer, model, policy, chain, weights):
    """Use the original TRL loss per decision and backpropagate their sum once."""
    import torch

    with torch.no_grad(), policy.disable_adapter():
        ref, _ = forward(policy, trainer, chain)
    logps, entropies = forward(model, trainer, chain, entropy=True)
    offset = 0
    losses, kls, ratios = [], [], []
    dev = trainer.accelerator.device
    for s in chain.segments:
        advantage, weight = weights[id(s)]
        prompt = torch.tensor([s["prompt_ids"]], device=dev)
        completion = torch.tensor([s["completion_ids"]], device=dev)
        end = offset + completion.size(1)
        section = slice(offset, end)
        behavior = torch.tensor([s["behavior_logprobs"]], device=dev, dtype=torch.float32)
        reference = ref[:, section]
        inputs = dict(prompt_ids=prompt, prompt_mask=torch.ones_like(prompt), completion_ids=completion,
                      completion_mask=torch.ones_like(completion), ref_per_token_logps=reference,
                      advantages=torch.tensor([advantage], device=dev), sampling_per_token_logps=behavior)
        losses.append(trainer.decision_loss(model, inputs, precomputed=(
            logps[:, section], entropies[:, section])) * weight)
        with torch.no_grad():
            delta = reference - trainer.decision_logps
            kls.append((delta.exp() - delta - 1).mean().double() * weight)
            ratios.append((trainer.decision_logps.float() - behavior)[0])
        trainer._metrics["train"].clear()
        offset = end
    return torch.stack(losses).sum(), torch.stack(kls).sum(), ratios


def selfcheck_slots(chains, total, limit=4):
    selected = list(range(min(limit, total)))
    frequency = {}
    for chain in chains:
        frequency[chain.slot] = frequency.get(chain.slot, 0) + 1
    broken = [slot for slot in sorted(frequency) if frequency[slot] > 1]
    if broken and all(slot not in broken for slot in selected):
        selected[-1] = broken[0]
    return selected


def check_policy(trainer, model, chains, episodes):
    """Forward-only comparison to the actual original segment path, before any update."""
    import torch

    chosen = selfcheck_slots(chains, len(episodes))
    rows = []
    with torch.no_grad():
        for chain in chains:
            if chain.slot not in chosen:
                continue
            shared, _ = forward(model, trainer, chain)
            offset = 0
            for index, s in zip(chain.indices, chain.segments, strict=True):
                p, c = s["prompt_ids"], s["completion_ids"]
                ids = torch.tensor([p + c], device=trainer.accelerator.device)
                independent, _ = trainer._get_per_token_logps_and_entropies(
                    model, ids, torch.ones_like(ids), len(c))
                diff = (independent.float() - shared[:, offset:offset+len(c)].float()).abs()
                values = [diff.double().sum().item(), diff.max().item()]
                finite = all(math.isfinite(x) for x in values)
                rows.append(dict(slot=chain.slot, id=episodes[chain.slot]["id"], segment=index,
                                 prompt_tokens=len(p), completion_tokens=len(c), finite=finite,
                                 mean_abs=values[0]/len(c) if finite else None,
                                 max_abs=values[1] if finite else None))
                offset += len(c)
    valid = bool(rows) and all(r["finite"] for r in rows)
    tokens = sum(r["completion_tokens"] for r in rows)
    maximum = max(r["max_abs"] for r in rows) if valid else None
    mean = sum(r["completion_tokens"]*r["mean_abs"] for r in rows)/tokens if valid else None
    selected = [dict(slot=i, id=episodes[i]["id"], seed=episodes[i].get("seed"),
                     sample_index=episodes[i].get("sample_index"),
                     chains=sum(c.slot == i for c in chains)) for i in chosen]
    return dict(slots=chosen, trajectories=selected, policy_version=0, comparisons=rows, compared_tokens=tokens,
                mean_abs=mean, max_abs=maximum, mean_abs_limit=.01, max_abs_limit=.2,
                passed=valid and all(r["mean_abs"] <= .01 and r["max_abs"] <= .2 for r in rows))
