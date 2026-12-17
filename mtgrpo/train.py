"""Two-turn CPU training exercise using the pilot's scoring and reduction paths."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from . import engine, prefix
from .checkpoint import load_checkpoint, require_version, save_checkpoint
from .runtime import tiny_trainer

GROUP_SIZE = 8


def fingerprint(model):
    """Hash the adapter bytes in model order, independent of checkpoint serialization."""
    import torch

    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def sample_batch(trainer, version):
    """Sample a decision, reveal a hidden label, then sample the final answer.

    Two synthetic items. Token 3 on the first turn is a premature write.
    The tool reveals the target regardless of that action. On turn two the
    final token must match the label. No network, tool execution or text data.
    """
    import torch

    model = trainer.model
    model.eval()
    episodes = []
    with torch.no_grad():
        for item, goal in (("left", 3), ("right", 4)):
            prompts = torch.full((GROUP_SIZE, 1), 2, dtype=torch.long)
            calls = [[] for _ in range(GROUP_SIZE)]
            for turn in range(2):
                logits = model(input_ids=prompts, use_cache=False).logits[:, -1].float()
                logp = (logits / trainer.temperature).log_softmax(-1)
                tokens = torch.multinomial(logp.exp(), 1)
                for i, s in enumerate(calls):
                    token = tokens[i, 0].item()
                    s.append(dict(prompt_ids=prompts[i].tolist(), completion_ids=[token],
                                  behavior_logprobs=[logp[i, token].item()]))
                if turn == 0:
                    # Token 2 marks a tool response. It and the label condition
                    # the next forward, but neither is a supervised target.
                    reply = torch.tensor([[2, goal]] * GROUP_SIZE)
                    prompts = torch.cat([prompts, tokens, reply], dim=1)
            for s in calls:
                passed = s[1]["completion_ids"][0] == goal
                early = s[0]["completion_ids"][0] == 3
                episodes.append(dict(id=item, policy_version=version, segments=s, generated_tokens=2,
                                     r_official=int(passed), r_fix_credited=int(passed and not early)))
    return episodes


def update(trainer, optimizer, batch):
    """Take one optimizer step. The adapter is disabled for the reference pass."""
    import torch

    model = trainer.model
    params = [p for p in model.parameters() if p.requires_grad]
    metrics = engine.backward(trainer, batch, shared=True)
    engine.gradients(model)
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in params):
        raise FloatingPointError("Non-finite trainable parameter")
    return dict(loss=metrics["loss"], kl=metrics["kl"], grad_norm_before_clip=grad.item(),
                mixed_groups=batch.mixed_groups, tokens_above_cap=metrics["correction"]["tokens_above_cap"],
                **prefix.counts(batch.chains))


def train(trainer, steps=2, reward="official", checkpoint_dir=None, resume=False):
    """Return one row per NEW update. 'steps' counts from the initial policy."""
    import torch

    config = dict(schema=1, task="two-turn-reveal", reward=reward, group_size=GROUP_SIZE,
                  beta=trainer.beta, temperature=trainer.temperature, lr=1e-5)
    if steps < 1 or (resume and checkpoint_dir is None):
        raise ValueError("Provide positive total steps and a checkpoint directory for resume")
    if checkpoint_dir is not None and not resume and (Path(checkpoint_dir)/"latest.json").exists():
        raise ValueError("Use --resume or a new checkpoint directory")
    model = trainer.model
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config["lr"], weight_decay=0)
    if resume:
        version = load_checkpoint(checkpoint_dir, model, optimizer, config)
        if version >= steps:
            raise ValueError("Requested total steps must exceed the committed version")
    else:
        version = 0
        torch.manual_seed(2026)
    history = []
    for step in range(version + 1, steps + 1):
        require_version(step - 1, version)
        episodes = sample_batch(trainer, version)
        batch = engine.prepare(episodes, GROUP_SIZE, reward, step - 1)
        if step == 1:
            guard = prefix.check_policy(trainer, model, batch.chains, episodes)
            if not guard["passed"] or guard["max_abs"] > 1e-5:
                raise RuntimeError("Prefix preflight failed")
        info = update(trainer, optimizer, batch)
        if checkpoint_dir is not None:
            save_checkpoint(checkpoint_dir, step, model, optimizer, config)
        history.append(dict(step=step, sampled_version=version, reward=reward,
                            passes=sum(e["r_" + reward] for e in episodes),
                            adapter_sha256=fingerprint(model), **info))
        # One in-process model acts as both sampler and learner.
        version = step
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=2, help="Target total committed updates")
    p.add_argument("--reward", choices=["official", "fix_credited"], default="official")
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    with tiny_trainer() as trainer:
        for row in train(trainer, **vars(args)):
            print(json.dumps(row, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
