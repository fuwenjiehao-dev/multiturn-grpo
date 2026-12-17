"""Test when exact token prefixes are sufficient for shared scoring."""
import argparse
import json
import math

from . import engine, prefix
from .runtime import offline_cpu, tiny_trainer
from .verify import fixture


def measure(*, dynamic=False, checkpointing=False, bf16=False):
    """Compare two real backward paths on a fresh four-layer CPU model."""
    offline_cpu()
    import torch
    from transformers import Qwen3Config

    # The fixture has sequence lengths 3, 5, 9, 3, 6, 4, 5, 3. All short calls
    # reset dynamic RoPE below 7 and every long call requests the same length.
    # A call right at the threshold could otherwise inherit cached frequencies.
    cfg = Qwen3Config(
        vocab_size=5, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, eos_token_id=1, max_position_embeddings=7 if dynamic else 64,
        rope_scaling={"rope_type": "dynamic", "factor": 2.0} if dynamic else None)
    with tiny_trainer(qwen_config=cfg) as trainer:
        model = trainer.model
        batch = engine.prepare(fixture(trainer), 2, "official", 0)
        if dynamic:
            lengths = {len(s["prompt_ids"]) + len(s["completion_ids"]) for s, _, _ in batch.work}
            if lengths != {3, 4, 5, 6, 9}:
                raise ValueError("Review the dynamic RoPE threshold for this fixture")
        if bf16:
            model.to(torch.bfloat16)
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            if not model.is_gradient_checkpointing:
                raise RuntimeError("Gradient checkpointing was not enabled")

        probe = prefix.check_policy(trainer, model, batch.chains, batch.episodes)
        separate = engine.backward(trainer, batch, shared=False)
        reference = engine.gradients(model)
        shared = engine.backward(trainer, batch, shared=True)
        other = engine.gradients(model)
        if reference.keys() != other.keys() or len(reference) != 56:
            raise AssertionError("Expected both sides of seven LoRA projections per layer")
        ref = torch.cat([x.double().flatten() for x in reference.values()])
        alt = torch.cat([other[name].double().flatten() for name in reference])
        if ref.norm() == 0 or not separate["loss"] or probe["max_abs"] is None:
            raise AssertionError("Degenerate comparison")
        loss_error = abs(shared["loss"] - separate["loss"]) / abs(separate["loss"])
        grad_error = ((alt - ref).norm() / ref.norm()).item()
        if not all(math.isfinite(x) for x in (loss_error, grad_error, probe["max_abs"])):
            raise FloatingPointError("Nonfinite comparison")
        return dict(max_logprob_error=probe["max_abs"], loss_relative_error=loss_error,
                    gradient_relative_error=grad_error, trainable_tensors=len(reference),
                    forward_check_passed=probe["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", action="store_true", help="Also cast the full model and LoRA to BF16")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results = {"static_fp32": measure(), "checkpointed_fp32": measure(checkpointing=True),
               "dynamic_fp32": measure(dynamic=True)}
    if args.bf16:
        results["full_bf16"] = measure(bf16=True)
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        print("Four-layer CPU fixture. Dynamic RoPE is an intentional counterexample.")
        print(f"{'configuration':<22} {'max |dlogp|':>12} {'rel loss':>12} {'rel grad':>12} {'forward guard':>16}")
        for name, row in results.items():
            print(f"{name:<22} {row['max_logprob_error']:12.3e} {row['loss_relative_error']:12.3e} "
                  f"{row['gradient_relative_error']:12.3e} {str(row['forward_check_passed']):>16}")


if __name__ == "__main__":
    main()
