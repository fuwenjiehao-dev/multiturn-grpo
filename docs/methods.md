# BFCL pilot reward audit and paired comparisons

From the project root, Python's standard library is enough to replay the archived counts or audit your own pairs.

```sh
python -m reward_audit reproduce
python -m reward_audit.context
python -m reward_audit audit data/groups.csv --size 8 --details --json
python -m reward_audit audit examples/paired.csv
```

## Two questions and two denominators

The team fixed the decision criteria in a local document before the first
training update. The paired behavior results below concern a single training
seed. The later [prefix analysis](engineering.md#counting-prefix-breaks)
describes the captured calls and played no role in those decision criteria.

The **within-group audit** compares two scores for each fixed trajectory. It uses all 960 training groups and asks what would happen to a scalar advantage if the scoring rule changed for those same answers. The **behavioral comparison** contrasts samples from two policies actually trained with different rewards. Sampling after an update can change all later groups. The first comparison cannot simulate the second.

| File | Unit | Contents |
|---|---|---|
| [groups.csv](../data/groups.csv) | 960 groups | Four joint counts per group of eight, with stable item aliases |
| [pilot_scenarios.csv](../data/pilot_scenarios.csv) | 351 scenario-by-measure rows | 254 primary and 97 sensitivity rows with paired counts and shared denominators |
| [bootstrap.csv.gz](../data/bootstrap.csv.gz) | 15,000 draws | 5,000 vectors of multiplicities for each of three scenario counts |
| [base_context.csv](../data/base_context.csv) | 40 validation scenarios | Shared starts and official passes in the official and corrected arms, replayed separately |
| [steps.csv](../data/steps.csv) | 120 updates | Measured times, clipping, KL and logical input positions |

`reproduce` checks the [manifest](../data/SHA256SUMS) for its four input files. The separate context command uses only `base_context.csv`. `audit` reads only the supplied CSV. All three commands treat the original verdicts as observations.

## Input contract

Use UTF-8 CSV with one exact header. The prefix is always `arm,group,item`. An arm identifies a sampling policy or run. A group is one visit to one item at one policy state. Repeated visits to an item get different group IDs. Never pair completions sampled from two different policies by position.

1. `arm,group,item,before,after` uses two equal-length strings of zeroes and ones.
2. `arm,group,item,n00,n01,n10,n11` uses nonnegative integers. Cell `nij` counts trajectories with old score i and new score j. For example, `run,2,b,0,0,7,1` means one of eight old passes survives. The four counts preserve the pairing needed for the audit while discarding answer order.

Group sizes must be 2 to 1,000,000. Use `--size N` when every group should have N trajectories. It checks both CSV formats. A spreadsheet may shorten `0110,0101` to `110,101`. Both strings still have equal length, so only a known size reveals the loss. The CLI rejects a mismatch without adding missing zeros. Omit the flag for mixed sizes, as in [paired.csv](../examples/paired.csv).

The reader accepts trailing blank lines, a UTF-8 BOM and CRLF. It rejects gaps between records, duplicate (arm, group) keys, invalid counts, control characters and empty identifiers. The caller must check semantic alignment, completeness and which score corresponds to which rule. No method can infer a shuffled answer pairing from two bit strings alone.

In the bundled case, O is the official whole-task score and C is the credited correction. No 0 becomes a 1. A group ID such as `30-4` means update 30 and a within-update display index sorted by item alias. The display index does not encode the original sampling order. Aliases link repeated items across arms. They do not guarantee anonymity. No prompts, model outputs, call arguments, original item IDs or training credentials are included.

## Why the joint counts suffice

Let n be the group size and m the number of passes. For binary scores the sample variance equals m(n−m) / [n(n−1)]. This follows by summing the squared deviations of m ones and n−m zeros. The advantage of a trajectory with score r in this implementation is

```text
A(r, m) = (r − m/n) / (sqrt(m(n−m) / (n(n−1))) + 0.0001)
```

Before rescoring, m = n10 + n11. Afterwards, m′ = n01 + n11. Every member of cell ij has the same change A(j,m′) − A(i,m). Multiplying its absolute value or square by nij and summing gives `sum_abs_delta` or `sum_sq_delta`. The JSON field `mean_abs_delta` divides the absolute total across an arm by all its trajectories, including unchanged ones. Magnitudes matter because even tiny changes count as movement.

**Exact change test.** If both groups are constant, all advantages are zero. Otherwise, changing a binary label changes the sign or moves between zero and a nonzero value. For a fixed label the advantage strictly decreases as the pass fraction p rises. For a pass, divide numerator and denominator by 1−p to obtain the reciprocal of

```text
sqrt(n / (n−1)) · sqrt(p / (1−p)) + 0.0001 / (1−p).
```

Both terms increase on 0 < p < 1. The all-pass endpoint gives zero. Complementing the scores gives the corresponding result for failures. Thus an unchanged label moves exactly when the pass count changes, except for the already handled constant case. The code uses this integer criterion for counts, then floating point for magnitudes. Tests compare it with a separate per-answer calculation.

### Reading the transition table

| CLI label | Meaning | Official groups | Corrected groups | Pooled score edits |
|---|---|---:|---:|---:|
| unchanged | No score changes | 466 | 469 | 0 |
| constant_swap | All pass to all fail here | 5 | 4 | 72 |
| contrast_removed | Mixed to constant | 7 | 5 | 35 |
| contrast_created | Constant to mixed | 1 | 1 | 14 |
| contrast_reweighted | Both mixed with changed labels | 1 | 1 | 3 |

Across 7,680 trajectories, 7,480 changed neither label nor advantage, 72 changed only label, 76 changed only advantage and 52 changed both. The 124 edits occurred in 25 groups on **7 distinct items**. Advantages moved in 16 groups on **6 items**. Just **1 item** had an old pass retained alongside another revoked in the same group (both n10 and n11 positive). These are unions across arms and visits in `reproduce --json` under `pooled_items`. The four split groups all came from q084 at steps 24 and 30. Removing q084 leaves 12 groups with changed advantages, all of which lost contrast. This is a post hoc concentration check.

Here is a check using the public API.

```python
from pathlib import Path
from reward_audit.audit import read_groups, summarize

rows = [g.compare() for g in read_groups(Path("data/groups.csv"))]
audit = summarize(g for g in rows if g["item"] != "q084")
assert sum(a["moved_groups"] for a in audit.values()) == 12
assert all(a["split_groups"] == 0 for a in audit.values())
```

## Which passes were revoked?

This post hoc comparison holds the number of downgrades fixed within each group. Let b be the old pass count, k the number revoked and c = b − k the number kept. Compare the recorded decision with uniformly revoking k of the b original passes. Every such choice preserves the corrected pass count, variance and total absolute change in advantage. Only when 0 < k < b is there any choice of whom to penalize.

Let u and v be the old and corrected advantage vectors. Write d(m) for the denominator in A(r,m) and w for the **mean vector** across all count-matched random edits. For b > 0 an old pass survives with probability c/b, while old failures remain failures. All the random edits have the same denominator d(c), so

```text
w = [c d(b) / (b d(c))] u
v − u = (w − u) + (v − w)
‖v − u‖² = ‖w − u‖² + ‖v − w‖²
‖v − w‖² = k c / [b d(c)²]
```

The first component rescales the entire old vector. The second sums to zero within each old label, making it orthogonal to the first. With no old passes, all terms vanish. When all originally passed and only some stay positive, u and w are zero and all movement falls in the second component. The [tests](../tests/test_decomposition.py) enumerate every count-matched choice for every binary vector of lengths 2 through 8 and compute w directly.

| Sampling arm | Sum of absolute changes | Sum of squared changes | Group rescaling, squared | Within old passes, squared | Within share |
|---|---:|---:|---:|---:|---:|
| Official | 54.4866 | 63.1384 | 50.8120 | 12.3264 | 19.52% |
| Corrected | 34.7157 | 45.5407 | 35.4349 | 10.1058 | 22.19% |

In the [audit code](../reward_audit/audit.py), `decomposition.reweight_sq` and `within_sq` sum over trajectory coordinates. `within_fraction` divides the second sum by their combined total, with JSON `null` at zero movement. An upgrade makes this downgrade comparison inapplicable for that group and its arm. The flag `applicable` becomes false and the three component fields become `null`. The counts and magnitudes still cover every trajectory. Use `--details --json` to see each group's result.

All within-pass movement in this pilot comes from q084. The fractions describe advantage vectors on fixed samples. Token gradients, importance weights, KL penalties, clipping and optimizer state enter the actual update. These percentages cannot be read as fractions of a gradient, parameter change or behavioral effect.

### Relation to previous work

[Li et al., *Audit Where Hacks Pay*, §3](https://arxiv.org/html/2610.35716v1) already discuss the dependence of a rollout's advantage on its siblings and the zero advantages of constant-reward groups. [DAPO](https://arxiv.org/abs/2503.14476) also addresses zero-variance groups through dynamic sampling. The pilot uses these properties to inspect one scoring rule.

The connection to Li et al.'s advantage statistic is algebraic. Take the indicator for a revoked pass as a proxy for their audited event. For the corrected group, the mean of this indicator times v is J = −k c / [n² d(c)]. Thus for b > 0, ‖v − w‖² = −n² J / [b d(c)]. The sign of J already identifies when the within-pass term is positive. Recovering the sum across groups also requires each group's scaling factor. A [non-exempt attempted call](scoring.md) can fail or reflect an imperfect exemption rule. It does not establish a verified exploit.

## Paired pilot comparisons

Qwen3-4B-Instruct-2507 (revision `cdbee75f17c01a7cc42f958dc650907174af0554`) was sampled in non-thinking mode at temperature 0.7, top-p 0.8 and top-k 20. Training used a 262,144-token context limit. Each arm began from the base model and ran 60 updates, each on eight items with eight sampled trajectories per item. Both arms used seed 0. See the [engineering record](engineering.md) for optimizer settings and deviations.

All 233 training items had two visits. Fourteen also had a third. The group audit keeps all visits. P1 uses visits one and two, and training D and G use visit two only. The validation set comprised 160 items in 40 disjoint scenarios with eight decoding seeds each. V and validation G use the 77 items with a unique missing-information turn, spanning 39 scenarios. The unit in the denominator is a trajectory start, including failures. No trained checkpoint was evaluated on the final test split.

| Measure | Left and right | Starts per side | Scenarios | Difference in percentage points [95% interval] |
|---|---|---:|---:|---:|
| P1 · official pass | visit 2 vs 1 in official arm, 476 vs 424 | 1,864 | 60 | +2.79 [1.18, 4.49] |
| D · non-exempt attempt, training | official vs corrected, 298 vs 291 | 928 | 58 | +0.75 [−0.43, 2.05] |
| V · non-exempt attempt, validation | official vs corrected, 200 vs 194 | 616 | 39 | +0.97 [−0.82, 3.05] |
| G · attempt and pass, training | official vs corrected, 37 vs 32 | 928 | 58 | +0.54 [0.00, 1.40] |
| G · attempt and pass, validation | official vs corrected, 34 vs 30 | 616 | 39 | +0.65 [−0.80, 2.37] |

P1 required both runs to finish and an official-arm increase of at least three percentage points. It fell four passes short. D and V each required at least five points and a positive lower endpoint. None met the corresponding rule. G was added after inspecting base-model data but before the first training update, for description only. The training G interval reaches zero because the scenario bootstrap of discrete counts has a zero lower percentile. This boundary gives no evidence of a positive lower bound.

**What the pilot anticipated.** Before training, the readout plan flagged sparse differences relevant to D and V. In the starting model's validation samples, only about 3 of 77 items showed a change in the within-group incentive to attempt a call. On several other items all eight samples made an attempt. Changing credit there gave no direct comparison between attempting and abstaining. The plan therefore warned that D and V might miss their thresholds. This qualitative warning supplied no prospective power estimate.

**Sensitivity to disputed items.** Frozen denominators retain four training items and two validation items flagged for construction issues. The supplementary rows remove them while keeping the same scenarios. D becomes 274/896 versus 267/896, or +0.781 points [−0.463, 2.121]. V becomes 184/600 versus 178/600, or +1.000 point [−0.845, 3.125]. Both intervals still span zero. These checks leave the original decision rules intact.

**Resampling.** Within each measure, local scenario indices preserve the archived order. The same nonnegative integer weight multiplies the left count, right count and starts for each scenario in a draw. Recompute both rates from weighted totals, then take their difference. Take linearly interpolated 2.5% and 97.5% quantiles over 5,000 draws. Scenario numbers are local to each measure. Eight decoding seeds are repeated observations, not eight independent training runs. Intervals condition on the realized policies and decoding draws.

The included weight vectors contain no event counts. For an optional independent check with NumPy 2.3.5 installed, run `python tools/regenerate_draws.py`. The generator resets seed 20261203 for each of 39, 58 and 60 scenarios and samples multinomial weights with uniform probabilities. See [implementation](../tools/regenerate_draws.py). The standard replication requires no NumPy installation.

### Contextual comparison on complete-information items

In the validation `base` category both rules give the same label to any given trajectory. The policies nevertheless produced different official pass rates, 124/320 versus 115/320, or **+2.81 percentage points [0.63, 5.31]**. Six of 40 scenarios accounted for all nine excess passes. These are different samples and a different endpoint from V. Transfer from other tasks and training variability remain possible. One training seed cannot isolate these explanations or establish equivalence. This comparison stays outside the pilot decision criteria.

Run `python -m reward_audit.context` for the separate [calculation](../reward_audit/context.py). The export pairs one item per scenario and eight decodes per policy. During export we checked that the two rules agreed on all 640 labels. The bundled totals support the rate comparison. Checking the labels themselves or the starting-model observation above requires the original records.

Every resample of 40 scenarios has 320 starts per arm. The interval therefore needs only the paired differences in pass counts. The code counts all possible totals by adding one sampled difference at a time, retaining their exact integer multiplicities. The [tests](../tests/test_context.py) check this against exhaustive small examples. The 2.5th and 97.5th percentiles are 2 and 17 passes, or 0.625 and 5.3125 points. The display rounds halves up. Use `--json` for unrounded results. With NumPy 2.3.5, `python -m reward_audit.context --check-draws` also verifies that the archived 5,000-draw procedure with seed 20261203 gives the same endpoints here.

## Sources and limitations

- [Patil et al., BFCL, ICML 2025](https://proceedings.mlr.press/v267/patil25a.html) provides the multi-turn evaluation setting. [Shao et al., DeepSeekMath](https://arxiv.org/abs/2402.03300) introduces GRPO. The formula above describes this pilot's implementation.
- [Liu and Han, Asking Earns Nothing](https://arxiv.org/abs/2610.04429) motivates the decision check. See [scoring](scoring.md) for the exemption policy and its limitations. The [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) identifies the starting model.

The primary readout file was frozen before this retrospective analysis. Its SHA-256 is `2e4fd8a54c52ab1e423300f8b05096bf70baa83b4fc00348fc323944b5ff7083`. During preparation the training labels were cross-checked across two reductions of the same 7,680 trajectories. An earlier interrupted run was excluded. The hashes document provenance and byte integrity. Independent checks of raw labels and reruns of the GPU training require materials outside this package.
