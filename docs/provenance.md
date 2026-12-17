# Where the code and evidence come from

## What ran on the 4B pilot

The two runs used Qwen3-4B-Instruct-2507 with a LoRA adapter, one GPU for vLLM generation and one for training. Scoring and optimization alternated. The pilot logged both scores on every trajectory. Only the assigned score entered an arm's loss.

The following functions were copied from the training snapshot without changing their bodies. A local check compared the complete source files with the frozen copies, selected the named definitions, and checked the resulting module bytes. The whole-file source hashes are shown for provenance. They identify private originals and cannot authenticate them to an outside reader.

| Module in this checkout | Pilot definitions |
|---|---|
| [mtgrpo/core.py](../mtgrpo/core.py) | `plans`, `correction_ratio`, `IS_RATIO_EDGES`, `is_counts`, `is_summary`, `bfcl_trainer_class` |
| [mtgrpo/prefix.py](../mtgrpo/prefix.py) | `Chain`, `split_chains`, `counts`, `positions`, `forward`, `chain_loss`, `selfcheck_slots`, `check_policy` |

```text
7df50204a670e6e7e4c51024e1a2cf7ad4a898132aefca9e027a2106bc53b211  grpo.py
9733aed1c6f8c3d66ee2adff08ce1db637e15039252b08c35c3b541b1e0d3a7b  grpo_prefix.py
```

The historical worker checked every trajectory's policy version, assigned segment weights, ran `chain_loss` once per chain, accumulated gradients, clipped the global norm and updated the adapter. The sampling process acknowledged refreshed weights before the next batch. Hardware deployment, private BFCL conversations, the full scorer, full-size checkpoints and operational logs are outside this checkout.

## Additional excerpts from the deployment archive

The same two source hashes were checked inside the actual training archive. Its SHA-256 was `5f8a6fd59d8716e97a575e7df4e77c66c03e6d52cef7eef1fc912de4a41808d0`. Two further modules expose the original interfaces for testing without launching the service.

| Excerpt | Origin and changes |
|---|---|
| [Sampling](../mtgrpo/sampling.py) | `bfcl_env.py` supplied the sampled completion type, parallel batch dispatcher and inner callback from `BFCLTrainingEnv.rollout`. A new factory exposes that callback. `vllm_policy.py` supplied response validation and `ServerSampler.complete`. The local class accepts a client and omits one redundant import. |
| [Publication](../mtgrpo/publication.py) | From `vllm_policy.py`, the projection selector and `WeightSync` constructor and publish method. From `vllm_server.py` and `vllm_worker.py`, the controller and worker. Three corresponding `rerun_vllm_*.py` sources supplied checkpoint transfer and the derived classes. A factory injects the worker's transport base. HTTP setup, routing and communicator startup in the client are omitted. |

These excerpts run in their own tests. The tiny training command does not launch those components. The tests substitute a client response, a CPU mailbox, an engine and a synchronization barrier. They do not test live vLLM generation, BFCL simulator execution, NCCL, GPU memory or CUDA scheduling.

## What the local runner changes

The [prefix recount](engineering.md#counting-prefix-breaks) uses two derived
files. One records the distribution of chains per trajectory by update.
The other gives only the four lengths needed to illustrate an equal-length
break. The new [CPU boundary checks](boundaries.md) stress the extracted
loss with deliberately different model configurations.

| Component | Local path | Difference from the two-GPU job |
|---|---|---|
| Model and sampler | [runtime](../mtgrpo/runtime.py), [train](../mtgrpo/train.py) | Random one-layer Qwen3, FP32, in-process multinomial draws, two abstract items, two calls apiece. The tokens are action IDs. No natural-language evaluation. |
| Reduction | [engine](../mtgrpo/engine.py) | Same segment and trajectory weights. A single process runs either a fresh TRL forward per call or the extracted chain loss. Extra input checks replace cluster coordination. |
| Verification | [verify](../mtgrpo/verify.py) | Reconstructed CPU fixture with eight segments and deliberate probability offsets. The extra zero-advantage control compares gradients on identical synthetic inputs before any optimizer step. |
| Persistence | [checkpoint](../mtgrpo/checkpoint.py) | A small single-writer protocol stores trainable tensors, optimizer state and CPU RNG after every requested step. The actual job checkpointed every tenth step and never resumed on the GPUs. |
| Analysis | [diagnostics](../mtgrpo/diagnostics.py), [reward audit](methods.md) | Recompute selected measurements from historical aggregates, separately from the CPU model. The illustrative scoring and scalar masking examples use invented inputs. |

The recorded [CPU outputs](../evidence/cpu.json) include the values from both loss paths, per-parameter error norms, two short update traces and the result of a separate-process restart check. Expect floating-point differences across backends. The test compares the two paths on the reader's machine using tolerances. Adapter hashes are useful for replay within one fixed build.

### Loss contract

Let a batch contain G prompts with K trajectories each. If an episode generates N tokens in total, a segment with n generated tokens contributes its mean TRL loss with weight n/(N·K·G). This keeps equal weight per trajectory. Empty segments contribute no targets. A trajectory with no output keeps its place in the reward group but contributes no loss.

The pilot performs a single update for each version. The current policy at scoring time also serves as the old policy. Its **detached** log probability determines the token correction

```text
w = exp(min(log p_old − log p_sample, log 3))
```

The local runner enables the corresponding TRL branch only after trainer construction. It supplies log probabilities itself. No inference service is started. In the training demo these come from the current tiny policy. In the gradient fixture they are fixed synthetic values that exercise both sides of the cap. The reference pass temporarily disables LoRA. The KL term is added to the corrected policy term, with beta 0.04. The implementation relies on internal TRL methods pinned to 0.29.1.

### Interpreting the two-turn exercise

The first decision can attempt an early write (token 3). A tool then reveals the target label, either 3 or 4. A final token equal to the label passes the outcome rule. The second rule additionally disallows the early write. In this abstract environment all five IDs are valid one-token actions, including IDs that usually denote special tokens. The names `official` and `fix_credited` select the same *fields* as in the historical code. Neither example rule evaluates BFCL tasks. These tiny runs test data flow and optimization only.

### Reading the tests

- [Training tests](../tests_training/test_training.py) compare the shared loss to independent TRL segment forwards, a capped two-token example to an analytical gradient, and a perturbed target index to the reference. The perturbation must be detected.
- [Recovery tests](../tests_training/test_checkpoint.py) reject stale versions, damaged state, model mismatches and optimizer reordering. The integration test compares a fresh model resumed at step 1 with uninterrupted training through step 3.
- [Count tests](../tests/test_audit.py) compare a four-cell calculation with per-trajectory normalization. [Decomposition tests](../tests/test_decomposition.py) enumerate choices of which passes to revoke.
- [Diagnostic tests](../tests/test_diagnostics.py) reconcile counts across independent tables and construct different token patterns with the same logged statistics. Snapshot assertions guard against accidental data drift. None of these tests establishes semantic correctness of private labels.
