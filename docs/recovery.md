# Resuming a CPU run

Policy version 0 is the initial model. For update `s`, check that **every**
rollout came from version `s - 1`. After the optimizer step, a separate sampler
would need to acknowledge version `s` before the trainer commits it. On a
restart, restore that same version in the sampler before collecting more data.
The [local module](../mtgrpo/checkpoint.py) checks the version supplied by the
caller. It neither transfers weights nor starts a sampler.

## Publishing to a separate sampler

In the pilot the sampler could not infer a safe read version from the trainer's checkpoint alone. A new weight transfer could overwrite some layers before the remaining layers arrived.

1. The [sampling callback](../mtgrpo/sampling.py) checks the serving instance and version, aligns each log probability with its sampled ID and preserves the original completion IDs. Mixing responses from two versions within one trajectory fails.
2. The [controller](../mtgrpo/publication.py) refuses updates during active reads. Once it starts an update it blocks readers and drains outstanding requests. The trainer sends each projection as the base weight plus its LoRA delta.
3. The worker checks the complete set of names, loads each projection in order and acknowledges the version. The controller resets the prefix cache before making that version readable. On a failed transfer the service may already contain mixed weights. A fresh service is required.
4. For recovery, a fresh service can be configured to accept one full transfer at a designated non-final checkpoint step. It blocks sampling until then. Subsequent publications must advance exactly one version at a time.

Run `python -m unittest discover -s tests_training -p test_publication.py -v` with the CPU dependencies. The positive test trains the tiny model once and checks every transmitted tensor against the independently computed base plus scaled matrix product. The failure cases include a missing last transfer and an incorrect acknowledgement. The checkpoint test uses 10 as a protocol tag. The original GPU runs never had to recover.

## API

| Function in `mtgrpo.checkpoint` | Contract |
| --- | --- |
| `require_version(expected, observed)` | Both tags must be equal nonnegative integers. Raises `ValueError` on a stale, future or malformed tag. |
| `save_checkpoint(root, step, model, optimizer, config)` | Call between updates. Steps must be positive and increase. Saving every tenth update is fine. |
| `load_checkpoint(root, model, optimizer, config)` | Restores the model's trainable parameters, optimizer state and default PyTorch CPU RNG. Returns the last completed step. An absent commit raises `FileNotFoundError`. |

Use a dedicated directory with one writer. Rebuild the same CPU model, freeze
the base, and give the optimizer each trainable parameter exactly once. Preserve
the optimizer class, group boundaries and parameter order. PyTorch matches
optimizer state by position. The loader checks those positions by name, plus
the model class, tensor names, shapes, dtypes, frozen values and buffers.
Use the same JSON-compatible `config` dictionary at save and load time. Include
settings that affect computation, such as LoRA scaling and the reward rule.

The model portion saves only parameters with `requires_grad=True`. In the tiny
trainer these are the LoRA weights. Frozen tensors are hashed locally and
must stay constant. Clear gradients before the next backward pass. The caller
owns data order, any scheduler and any other random generators.

## If the process stops

The writer flushes `step-<s>.pt` and then atomically replaces `latest.json`.
A crash before replacement leaves the previous commit readable. A retry may
overwrite an uncommitted file. The reader follows only the marker, verifies
SHA-256 before `torch.load(..., map_location="cpu", weights_only=True)` and
checks the saved step against the marker. A damaged commit raises an error.
Use trusted local files because anyone able to replace both files can also
change the checksum.

This is a new, smaller implementation of the original version checks and
commit protocol. The two-GPU run also verified a hash chain of step records,
tracked rollout and diagnostic files, restored additional RNGs and coordinated
with an inference worker. Its checkpoint format is incompatible with this one.

Run the [CPU tests](../tests_training/test_checkpoint.py) from the project root.
They compare an uninterrupted eleventh AdamW update with one replayed from
step 10, including the random batch, gradients, parameters and optimizer state.
They also simulate interruption during marker replacement.

```sh
python -m unittest discover -s tests_training -p test_checkpoint.py -v
```
