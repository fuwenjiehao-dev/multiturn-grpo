"""Compare independent TRL forwards to shared chains on a fixed, nonzero-KL batch."""
import argparse
import json
import math

from . import engine, prefix
from .runtime import tiny_trainer


def fixture(trainer):
    """Pilot CPU regression fixture. Perturb B so the adapter differs from its base."""
    import torch

    rng = torch.Generator().manual_seed(564)
    with torch.no_grad():
        for name, param in trainer.model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, .065, generator=rng)

    def episode(item, score, parts):
        return dict(id=item, r_official=score, policy_version=0,
                    generated_tokens=sum(len(ans) for _, ans in parts),
                    segments=[dict(prompt_ids=p, completion_ids=a) for p, a in parts])

    episodes = [
        episode("a", 1, [([2], [3, 4]), ([2, 3, 4, 1], [2]), ([2, 3, 4, 1, 2, 3], [4, 2, 1])]),
        episode("a", 0, [([2, 1], [4]), ([2, 1, 4, 2], [3, 1]), ([1, 4], [4, 3])]),
        episode("b", 1, [([4, 3], [2, 4, 1])]),
        episode("b", 1, [([3, 4], [4])]),
    ]
    # Construct scores on both sides of the cap, independent of sampling noise.
    offsets = [math.log(x) for x in (3.8, .64, 1.12, .33, 1.82, .89)]
    start = 0
    with torch.no_grad():
        for e in episodes:
            for s in e["segments"]:
                ids = torch.tensor([s["prompt_ids"] + s["completion_ids"]])
                n = len(s["completion_ids"])
                cur, _ = trainer._get_per_token_logps_and_entropies(
                    trainer.model, ids, torch.ones_like(ids), n)
                s["behavior_logprobs"] = [
                    v - offsets[(start+j) % len(offsets)] for j, v in enumerate(cur[0].tolist())]
                start += n
    return episodes


def compare(trainer):
    import torch

    batch = engine.prepare(fixture(trainer), 2, "official", 0)
    model = trainer.model
    probe = prefix.check_policy(trainer, model, batch.chains, batch.episodes)
    baseline = engine.backward(trainer, batch, shared=False)
    grads = engine.gradients(model)
    shared = engine.backward(trainer, batch, shared=True)
    other = engine.gradients(model)
    if grads.keys() != other.keys() or not all("lora_" in k for k in grads):
        raise AssertionError("Unexpected trainable parameters")

    errors = {}
    for name, ref in grads.items():
        g = other[name]
        norm = ref.double().norm().item()
        diff = (g.double()-ref.double()).norm().item()
        if not norm:
            torch.testing.assert_close(g, ref, atol=1e-8, rtol=0)
        elif diff / norm >= 1e-4:
            raise AssertionError(f"Gradient mismatch at {name}")
        errors[name] = dict(reference_norm=norm, absolute_error=diff,
                            relative_error=diff / norm if norm else None)
    norm = math.sqrt(sum(e["reference_norm"]**2 for e in errors.values()))
    if norm <= .01 or baseline["kl"] <= 1e-5 or not baseline["loss"]:
        raise AssertionError("Degenerate comparison")
    grad_error = math.sqrt(sum(e["absolute_error"]**2 for e in errors.values())) / norm
    loss_error = abs(shared["loss"] - baseline["loss"]) / abs(baseline["loss"])
    for a, b in zip(baseline["log_ratios"], shared["log_ratios"], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
    if not (probe["passed"] and probe["max_abs"] < 1e-5 and grad_error < 1e-4
            and loss_error < 1e-5 and abs(shared["kl"] - baseline["kl"]) <= 1e-6
            and baseline["correction"] == shared["correction"]
            and shared["correction"]["tokens_above_cap"] > 0):
        raise AssertionError("The two scoring paths differ beyond the fixed tolerances")
    out = dict(device=str(trainer.accelerator.device), dtype=str(next(model.parameters()).dtype),
               **prefix.counts(batch.chains), targets=probe["compared_tokens"],
               max_logprob_error=probe["max_abs"], segment_loss=baseline["loss"],
               chain_loss=shared["loss"], loss_relative_error=loss_error,
               segment_kl=baseline["kl"], chain_kl=shared["kl"],
               trainable_tensors=len(grads), gradient_relative_error=grad_error,
               worst_tensor_relative_error=max(e["relative_error"] or 0 for e in errors.values()),
               tokens_above_cap=shared["correction"]["tokens_above_cap"],
               tensor_errors=errors)
    # Same weights, same actions, constant rewards. This is a gradient
    # diagnostic on a synthetic fixture, never a change to the historical run.
    constant = [dict(e, r_official=0) for e in batch.episodes]
    control = engine.prepare(constant, 2, "official", 0)
    beta = trainer.beta
    try:
        for key, value in (("with_kl", beta), ("without_kl", 0.)):
            trainer.beta = value
            res = engine.backward(trainer, control, shared=True)
            norm = sum(x.double().square().sum().item() for x in engine.gradients(model).values())**.5
            out[key] = dict(beta=value, gradient_norm=norm, loss=res["loss"])
    finally:
        trainer.beta = beta
        model.zero_grad(set_to_none=True)
    if not (out["with_kl"]["gradient_norm"] > 0 and out["without_kl"]["gradient_norm"] == 0):
        raise AssertionError("Unexpected zero-advantage control")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include every tensor's comparison")
    args = parser.parse_args()
    with tiny_trainer() as trainer:
        result = compare(trainer)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print("Independent TRL segments vs shared token chains | PASS")
        for k, v in result.items():
            if k != "tensor_errors":
                print(f"  {k:32} {v}")


if __name__ == "__main__":
    main()
