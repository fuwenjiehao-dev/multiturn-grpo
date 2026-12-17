# Where prefix sharing breaks

Matching token IDs answers a data question. Does the longer sequence still
contain the exact context and targets of the earlier call? A second question
concerns the model. Does it compute the same function on those positions at
both sequence lengths?

The [CPU experiment](../mtgrpo/boundaries.py) tests both paths with a randomly
initialized four-layer Qwen3, hidden width 64 and 56 trainable LoRA tensors.
It reuses the [eight decisions](../mtgrpo/verify.py) in the one-layer check.
Within a row, both paths get the same weights, sampled IDs, probability
offsets and rewards. The comparison takes place before gradient clipping.

```sh
python -m mtgrpo.boundaries
python -m unittest discover -s tests_training -p test_boundaries.py -v
# Optional, on CPUs with BF16 kernel support
python -m mtgrpo.boundaries --bf16 --json
```

| CPU configuration | Max absolute log-probability gap | Relative loss error | Relative gradient error | Pilot forward check |
|---|---:|---:|---:|---|
| Fixed RoPE, FP32 | 1.19e−7 | 9.44e−7 | 7.50e−7 | Passed |
| Fixed RoPE, FP32 with gradient checkpointing | 1.19e−7 | 9.44e−7 | 7.50e−7 | Passed |
| Dynamic NTK RoPE, FP32 | 6.86e−4 | 1.97e−3 | 2.28e−3 | Passed |
| Fixed RoPE, full BF16 | 0 | 2.32e−7 | 9.76e−3 | Passed |

[Values](../evidence/boundaries.json) are from one CPU build. The gradient column gives the norm of the
difference across all trainable tensors divided by the norm of the separate
gradients. Gradient checkpointing recomputes activations during backpropagation.
[Saving training state](recovery.md) is a separate operation.

## A counterexample with identical prefix tokens

The first chain scores sequences of lengths 3, 5 and 9. With fixed rotary
position embeddings (RoPE), extending the sequence preserves the rotations
at earlier positions. The dynamic experiment deliberately sets the scaling
threshold to 7 with factor 2. The 9-token sequence uses different rotary
frequencies even for positions shared with the two shorter sequences.
Causal masking alone cannot prevent this change.

Each experiment starts with a fresh model. Under the pinned Transformers
version, dynamic frequencies can persist between calls. Every short sequence
in this fixture has length below 7, so it resets the cache after a long
call. Every long sequence has length 9. This isolates the effect of sequence
length without leaving an ambiguous call at the reset threshold.

The [pilot check](../mtgrpo/prefix.py) allows a mean absolute log-probability
gap of 0.01 and a maximum gap of 0.2 per tested segment. All four rows pass
that forward check. The dynamic row exceeds the CPU verifier's tighter error
budgets of 1e−5 for log probabilities and 1e−4 for the gradient. The
[negative test](../tests_training/test_boundaries.py) requires that contrast.
Before enabling sharing for another model, check the position scheme at the
sequence lengths the model will actually process.

## Precision and version boundaries

In the last row the entire small model, including its adapters, runs in BF16.
Identical reported forward scores coexist with a measurable gradient difference.
Floating-point rounding can depend on how the backward pass groups operations.
This test does not separate those rounding sources. The historical 4B pilot
used mixed precision and stored FP32 adapter tensors. Its forward spot checks
cannot measure its gradient error.

The [local reducer](../mtgrpo/engine.py) also verifies that each trajectory
matches the expected policy version. In-process samples may inherit that tag.
An explicit segment tag must match it, including on empty completions.
The [service callback](../mtgrpo/sampling.py) checks versions at collection
time. The reducer adds a second check before the batch reaches the loss.
