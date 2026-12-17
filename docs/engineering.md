# Engineering notes for the two training runs

The [training core](../mtgrpo/core.py) and [prefix implementation](../mtgrpo/prefix.py)
contain the functions used in the pilot. The [CPU verification](../mtgrpo/verify.py)
compares two FP32 paths on a random Qwen3 with LoRA. The [step table](../data/steps.csv)
records the separate 4B runs. See [provenance](provenance.md) for the exact
boundary between the original functions and the local runner.

## One update on two GPUs

![The driver requests samples from vLLM and sends trajectories to TRL. The sampler confirms all updated projections before the next batch.](prefix-cycle.png)

Both arms started from Qwen3-4B-Instruct-2507 on the same machine with two A100
SXM 80 GB GPUs. The official arm ran first. The corrected arm started from the
base model after the official run finished. Each arm used 60 updates with seed 0.

1. **Sample.** GPU 0 ran vLLM 0.11.0. The driver interleaved tool execution with
   generation for eight items and eight trajectories per item. Each request used
   the previous committed policy version. The driver recorded prompt IDs, generated
   IDs and the sampler's processed log probabilities.
2. **Score.** The driver recorded both binary rewards. The training arm selected
   one reward and standardized it within each group of eight. All generated
   segments in a trajectory inherited its advantage.
3. **Update.** GPU 1 used TRL 0.29.1 with BF16, LoRA rank 16, alpha 32 and
   dropout disabled. The trainer computed reference probabilities with the
   adapter disabled. It capped the per-token importance ratio at 3 to account
   for differences between training and sampling probabilities. The KL
   coefficient was 0.04. The trainer clipped the global gradient norm at 1
   and performed one AdamW update at a learning rate of 0.00001.
4. **Publish.** The sampler acknowledged the merged weight version before the
   trainer committed the step. The next batch required this version. Each
   commit linked to its predecessor by hash.

Generation and training ran in successive phases. One GPU could wait while
the other worked. Only the step 60 models entered validation.

## Which work can be shared?

A segment consists of the rendered prompt and the answer for one model call.
The next prompt often contains the entire preceding segment. Recomputing each
segment independently then processes some tokens many times. The trainer joined
consecutive segments *within one trajectory* only when the new prompt started
with exactly the previous prompt and answer token IDs. A mismatch started
another chain.

For each chain the trainer processed its longest sequence once per model pass.
It gathered the logits at position `i - 1` for each generated target at position
`i`. User and tool tokens could influence later predictions but received no
target loss. For a segment of length `n` generated tokens in a trajectory with
`N` generated tokens, the weight of the segment's mean loss was
`(n / N) / 64`. Empty completions contributed no targets.

## Counting prefix breaks

Run `python -m mtgrpo.breaks` from the project root. A **boundary** compares
two adjacent nonempty model calls in one trajectory. A **break** means the
new prompt fails to reproduce the entire previous prompt and sampled answer
as its opening token sequence. Calls can cross a tool turn or a user turn.

![An anonymized 5,049-token example with a 5,005-token common prefix.](prefix-case.png)

The original assistant output opened with a sentence followed by a tool
request. The next prompt kept the tool request, omitted the sentence and
added the tool result. By coincidence the two tails were both 44 tokens
long. Only the first 5,005 tokens matched. Sharing the later forward alone
would have lost the targets from that opening sentence. The split preserves
the first call for training and starts the next call on its own prompt.

The [case file](../data/prefix_case.json) contains four measured lengths.
The [replay](../mtgrpo/breaks.py) uses invented token IDs of those lengths to
exercise both outcomes in the original chain builder. The rewritten case
produces two chains. An exact copy produces one.

| Unit | Official | Corrected | Combined |
|---|---:|---:|---:|
| Trajectories | 3,840 | 3,840 | 7,680 |
| Trajectories with two or more chains | 2,760 | 2,765 | 5,525 |
| Adjacent nonempty call pairs | 35,539 | 34,969 | 70,508 |
| Prefix breaks | 3,535 | 3,456 | 6,991 |
| Breaks at the first token of the previous answer | 3,437 | 3,359 | 6,796 |
| Breaks despite equal lengths | 37 | 27 | 64 |

The last two rows can overlap. A single break suffices to count the whole
trajectory in the second row. This explains why 71.94% of trajectories
had a break while only 9.92% of adjacent calls broke. The 64 equal-length
cases specifically compare the previous **prompt plus answer** against
the next **prompt**.

For each update, the [histogram](../data/prefix_breaks.csv) records how
many trajectories formed 1 through 10 chains. Sum the bins to recover the
trajectory count. Weight each bin by its chain count to obtain the number
of chains. Every trajectory here had at least one nonempty answer, so
14,671 chains minus 7,680 first chains gives 6,991 breaks. Likewise,
78,188 segments minus 7,680 first calls gives 70,508 comparisons.

The private export verified file hashes and joined each sample to its chain
log by run, step, item and sample index. The rollout files arrive in
completion order. Using line numbers as training slots would pair unrelated
samples. The export compared the original IDs at every boundary, checked
policy versions at both levels and matched segment indices, lengths and token
counts against the recorded chains. Readers can verify the arithmetic from
the histograms. Rechecking the actual IDs requires the private traces.

This analysis measures when the exact-prefix rule applies. It does not
estimate the effect of a different training strategy on rewards or speed.

## Compare gradients on the transformer

Run `python -m mtgrpo.verify --json` in the training environment. Eight
decisions span four trajectories, including one that breaks its prefix.
The verifier starts LoRA away from its zero-output initialization. A disabled
adapter supplies the reference distribution. The separate path calls TRL
on each segment. The shared path gathers selected logits from the longest
sequence in each chain and passes them through the same loss.

The comparison covers all 15 generated targets. Three importance ratios
exceed the cap of 3. It checks all 14 trainable adapter tensors before
clipping. A negative test shifts a target by one index and must detect the
error. See [local measurements](../evidence/cpu.json) and
[test cases](../tests_training/test_training.py). The CPU model has one layer
and a vocabulary of five IDs.

The [four-layer experiment](boundaries.md) also checks gradient checkpointing
and a counterexample with sequence-length-dependent positions. Its
[measurements](../evidence/boundaries.json) are separate from the historical
4B forward spot check.

## Optional scalar check on six targets

From the repository root, run this command with Python 3.10 or later.

```sh
python -m reward_audit.prefix
```

Each character is a token. The tool response changes from T to U before the
third call, breaking the exact prefix.

| Call | Prompt | Answer | Chain | Answer target indices, zero-based |
|---|---|---|---|---|
| 1 | Q | AB | 1 | 1, 2 |
| 2 | QABT | A | 1 | 4 |
| 3 | QABUA | BB | 2 | 5, 6 |
| 4 | QABUABBT | A | 2 | 8 |

The separate passes process 3 + 5 + 7 + 9 = 24 positions. The shared passes
process 5 + 9 = 14. The earlier answers inside the third prompt serve only
as context there. Scoring them twice would change the loss.

The toy model predicts A or B from a scalar recurrent state. At parameter
0.6 both paths give mean negative log likelihood **0.867634700** and derivative
**0.278624665**. A [test](../tests/test_prefix.py) also checks the derivative
against a central difference of the separate objective.

For a deterministic causal model, the logits at any selected position depend
only on the tokens up to that position, provided that positions, masks and
model parameters agree and no operation depends on future sequence length.
Both computations therefore select the same functions of the parameters.
Identical loss weights give equal losses and, where differentiable, equal
gradients in exact arithmetic. This argument requires the same stochastic
state or disabled randomness. Different numerical kernels can still introduce
rounding differences. The toy uses a token likelihood objective. It exercises
the indexing argument independently of the full GRPO optimizer.

## Replay the measured counts

The same command also reads 120 committed updates. The private export checked
the commit sequence, matched the metric index, verified chain and diagnostic
file hashes and checked sums against the logged per-step values. One row
contains only an arm label, an update number and numerical measurements.

| Sum across 60 updates | Official | Corrected |
|---|---:|---:|
| Nonempty segments | 39,379 | 38,809 |
| Exact-prefix chains | 7,375 | 7,296 |
| Generated tokens | 2,716,001 | 2,707,967 |
| Input positions if scored separately | 277,941,037 | 272,826,498 |
| Input positions with shared prefixes | 53,859,066 | 52,999,574 |
| Reduction in input positions | 80.62% | 80.57% |
| Total recorded step time in seconds | 27,533.23 | 27,085.80 |

The two position columns count prompt plus answer tokens for one logical
forward pass. The separate count is a calculation on the same recorded
segments. The reduction is one minus the ratio of the two totals. Repeated
reference passes, backward recomputation and attention costs are outside
this measure. There was no timed unshared control. Elapsed seconds cover
sampling, training, diagnostics and publication through file staging.

Before the first update in each arm, a separate GPU check compared log
probabilities for four sampled trajectories per arm on the two scoring paths.
The largest absolute difference was below 0.000004 across 1,626 official and
1,459 corrected answer tokens. This spot check covered forward values only.

## What the telemetry caught

The CSV reports gradient norm before clipping, the clip factor, the step KL
estimate and its largest weighted chain contribution. The estimate uses
`exp(d) - d - 1`, where `d` is the reference log probability minus the current
log probability. The logged KL columns exclude the coefficient of 0.04.

| Arm | Step | Gradient norm | Largest chain's share of step KL |
|---|---:|---:|---:|
| Official | 21 | 1.84 | 92.69% |
| Official | 37 | 129.19 | 98.69% |
| Corrected | 3 | 83.19 | 96.57% |
| Corrected | 5 | 7.64 | 97.80% |

These were the four updates with a clip factor below one. A chain can carry
a large KL term even when all rewards in its group agree. The chain fraction
measures concentration of a scalar estimate. It cannot identify a specific
token, the fraction of the gradient from that chain, or the effect of clipping
on validation performance.

**Repeated seeds.** The private trace review found distinct seeds across
trajectories within each arm, but later requests in a trajectory reused its
seed. Random draws at corresponding positions could be coupled across calls.
The effect on training or validation remains unknown. The aggregate CSV
cannot replay the sampler.

**Recovery.** Every tenth update saved adapter, optimizer and random state.
On synthetic CPU inputs, the team compared 11 uninterrupted updates with
and without checkpoint writes, then checked update 11 again after restoring
step 10. Gradients, parameters and optimizer state agreed. A simulated sampler
tested version restoration. Both actual training runs finished without
resuming. A port availability check briefly delayed the second launch before
that arm started. GPU recovery after a mid-run crash remains unverified.

The review package omits dialogues, exact token streams, model and optimizer
states, deployment files and operational logs. With the CSV, a reader can
check the arithmetic of the recorded summaries. Testing a different sampler
or estimating the effect of a training intervention would require new data.
