# Why did a step with zero advantages trigger gradient clipping?

All 64 trajectories failed at step 5 of the corrected run (`fix_credited`).
The reward term contributed zero gradient, yet the total gradient norm
reached **7.6420** before clipping at 1. The KL penalty remained active.
One chain contributed **97.80% of the step's estimated KL**. Could a single
token explain the spike?

From the source checkout, use Python 3.10+ with the standard library.

```sh
python -m mtgrpo.diagnostics
python -m mtgrpo.diagnostics --json
python -m unittest discover -s tests -p test_diagnostics.py
```

## 1. Check the term that survived normalization

![The four clipped updates in the original 120-step record, with the threshold at one.](gradients.svg)

Each update drew eight groups of eight trajectories. In
[groups.csv](../data/groups.csv), the first digit of a cell name gives the
official binary reward and the second gives the corrected reward. Count passes
as `n10 + n11` in the official arm and `n01 + n11` in the corrected arm.
A group has zero advantage throughout if its pass count is 0 or 8. Each group
can be constant even when the whole batch contains both passes and failures.

Join the step prefix in `group` to `step` in [steps.csv](../data/steps.csv)
within each arm. The first step in each arm had a zero gradient.

| Arm | Steps | All advantages zero | Of those, gradient norm > 0 | Of those, clipped |
| --- | ---: | ---: | ---: | ---: |
| Official | 60 | 13 | 12 | 0 |
| Corrected | 60 | 17 | 16 | 1 |
| Total | 120 | 30 | 28 | 1 |

In this run the importance correction multiplied the policy term. An
advantage of zero turns off that term and its gradient. The loss also included
$\beta k_3(d)$, with $\beta=0.04$ and $d=\log p_{\rm ref}-\log p_\theta$
for a sampled token. With the reference held fixed,

$$
k_3(d)=e^d-1-d,\qquad
\frac{\partial k_3}{\partial\log p_\theta}=1-e^d.
$$

That derivative can grow rapidly for positive $d$. At corrected step 5 the
logged policy terms sum to zero, and $0.04 \times 0.03238788 \simeq 0.00129552$
remains in the loss. The optimizer clipped the **gradient** by a factor
of $1/(7.642009+10^{-6})\simeq0.13086$.

The [CPU control](../mtgrpo/verify.py) holds the same tiny model, sampled
tokens and all-zero advantages fixed. Its gradient norm is about 0.002025
with beta 0.04 and zero with beta zero. The control tests the loss mechanism
on a fixed batch. It does not reconstruct the original model at step 5.

## 2. Trace the scalar KL to a chain

[diagnostics_chains.csv](../data/diagnostics_chains.csv) covers all 459 chains
in the four clipped steps. A chain shares a sequence of exact token prefixes.
`positions` counts input positions including the prompt. The KL calculation
uses only `completion_tokens`. Group chains by `(arm, step, slot)` to recover
each trajectory's total generated-token count $N$. A chain with $n$ generated
tokens and mean estimate $\mu$ contributes $(n/N)\mu/64$ to the step estimate.
The code checks each contribution against `weighted_kl` and sums them back to
the step total. All values here precede multiplication by $\beta$.

| Arm and step | Mixed groups | Pre-clip norm | Step KL | Largest chain share | KL from remaining chains |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official 21 | 2 | 1.8376 | 0.013628 | 92.69% | 0.000996 |
| Official 37 | 1 | 129.1938 | 0.631888 | 98.69% | 0.008309 |
| Corrected 3 | 1 | 83.1904 | 0.882570 | 96.57% | 0.030250 |
| Corrected 5 | 0 | 7.6420 | 0.032388 | 97.80% | 0.000712 |

For example, the largest contributor at corrected step 5 had 8,235 input
positions and 557 generated tokens. Another 58 tokens fell outside that
chain in the same trajectory. Thus $(557/615)\times 2.2383504/64=0.03167584$
after rounding. The final column sums the other chains at their original
weights. It answers how much scalar KL remains when we omit one contribution.
Recovering the gradient norm without that chain would require gradient vectors.

### How early did the first spike appear?

In the corrected run the first two gradient norms were 0 and 0.027752.
At step 3 the norm reached 83.1904 after **just one nonzero update**.
One group had mixed rewards. The chain accounting for 96.57% of the KL
had zero advantage and a maximum absolute log-probability gap of 9.96
nats. Its 67,335 input positions included just 346 generated tokens.

Two comparisons in [the loss code](../mtgrpo/prefix.py) matter here.

| Quantity | Distributions compared on the same sampled token |
|---|---|
| KL gap $d$ | Trainer with LoRA disabled versus trainer with LoRA enabled |
| Importance log ratio | Trainer before its update versus the sampling service |

Rounding when merging weights for the sampler can influence which tokens
get drawn and the importance ratio. Holding the trainer, prefix and sampled
token fixed, the sampler probability never enters $d$. To distinguish a
large response to the first nonzero Adam update from low-precision effects, one
would need to replay both trainer passes on the same inputs at higher
precision. The logs leave the origin of that gap open.

## 3. Can one token explain the peak?

The observer saved $D=\max_i |d_i|$ for each chain. It discarded the sign
and token position. If one token had $d=+D$ and the others had $d=0$, the
predicted chain mean would be $k_3(D)/n$. The opposite sign gives a very
different prediction.

| Peak chain | $n$ | $D$ | Logged mean | $k_3(D)/n$ | $k_3(-D)/n$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official 21 | 443 | 5.89975 | 0.80840 | 0.80823 | 0.01107 |
| Official 37 | 566 | 10.12318 | 43.99868 | 43.99797 | 0.01612 |
| Corrected 3 | 346 | 9.96060 | 61.16993 | 61.16929 | 0.02590 |
| Corrected 5 | 557 | 7.13357 | 2.23835 | 2.23556 | 0.01101 |

The positive extreme comes close in all four cases. At corrected step 5
a token with $d=+D$ would account for **99.875% of its chain's KL**.
There is also a useful check on the negative alternative. The largest
absolute gap across the other 106 chains was $R=1.24493$. Suppose one
token had $d=-D$ and every other gap stayed within $[-R,R]$. The highest
possible mean would then be

$$
\frac{k_3(-D)+556\,k_3(R)}{557}=1.23657 < 2.23835,
$$

since $k_3(R)$ is the maximum on that interval. Thus a negative extreme
would require at least one additional gap beyond the range seen in the
other chains.

The following synthetic sequences all match the two recorded statistics
at step 5. Values are rounded for display.

| One extreme | Other gaps | Mean $k_3$ | Largest token share of chain KL |
|---:|---|---:|---:|
| +7.133568 | 556 × +0.073847 | 2.23835 | 99.875% |
| −7.133568 | 556 × +1.568605 | 2.23835 | 0.492% |
| −7.133568 | 100 × +2.784437 and 456 zeros | 2.23835 | 0.995% |

For $m$ repeated positive gaps, [diagnostics.py](../mtgrpo/diagnostics.py)
solves $k_3(x)=(n\mu-k_3(\pm D))/m$ on $[0,D]$ by bisection. These examples
show what the summaries permit. The logs give no probabilities for the
alternatives. A useful next diagnostic would save the largest signed
positive gap, its token index and its share of the chain's KL.

### What would it take to explain the gradient?

If the positive extreme alone produced the entire step gradient, the
coefficient multiplying its log-probability gradient would have magnitude
$0.04(e^D-1)/(64\times615)=0.001273$. To reach 7.642, the norm of
$\nabla_\theta\log p_\theta$ for that token would need to be about **6,005**.
This is a conditional calculation. The logs lack per-token gradient vectors,
so we cannot test that magnitude or recover how contributions aligned or
cancelled. See `corrected_case` in the JSON output for the inputs and checks.

## 4. Compare moments with Adam updates

The pilot saved six optimizer states per arm, ten steps apart. An offline
analysis reconstructed the Adam update from each saved state separately
for the LoRA A and B blocks. It used $\beta_1=0.9$, $\beta_2=0.999$,
$\epsilon=10^{-8}$, learning rate $10^{-5}$ and zero weight decay. With
coordinatewise scaling $P_t$,

$$
P_t=\operatorname{diag}\left(\frac{1}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}\right),
\qquad
\Delta_t=-\frac{10^{-5}}{1-\beta_1^t}P_t m_t.
$$

For a coordinate with zero gradient at step 1 and a first nonzero gradient
at step 2, the magnitude of the bias-corrected Adam step approaches
$10^{-5}\sqrt{1+\beta_2}/(1+\beta_1)\approx0.744\times10^{-5}$ when
$\epsilon$ is negligible. Even a small gradient can produce a sizeable
fraction of the learning rate. This calculation alone cannot predict how
much a given token's log probability changes.

[diagnostics_adam.csv](../data/diagnostics_adam.csv) includes reconstructed
and logged update norms, endpoint cosines and norm ratios. The largest
relative norm discrepancy across the 24 block endpoints is $7.18\times10^{-8}$.
The cosines compare the two endpoint moments and the two reconstructed
**single-step** updates, each using its own denominator.

| Corrected arm, steps 10 to 20 | Moment cosine | Update cosine | Old projection, raw | Old projection, scaled |
| --- | ---: | ---: | ---: | ---: |
| LoRA A | 0.876 | 0.610 | 0.733 | 0.372 |
| LoRA B | 0.954 | 0.653 | 0.906 | 0.437 |

For the last two columns let $a=0.9^{10}m_{t-10}$. The signed projection
ratio is $\langle Pa,Pm_t\rangle/\|Pm_t\|^2$. Use the identity for the raw
ratio, or the **current** $P_t$ for both vectors for the scaled ratio.
The CLI recomputes the raw ratio from the moment cosine and norms.
It recovers the scaled ratio as $(1+r_{\rm old}^2-r_{\rm recent}^2)/2$
where $r_{\rm old}=\|P_t a\|/\|P_t m_t\|$ and
$r_{\rm recent}=\|P_t(m_t-a)\|/\|P_t m_t\|$.

The largest scaled ratio across 20 comparisons was 0.437. These signed
ratios can fall outside $[0,1]$. They carry the entire earlier history and
cannot measure the fraction of learning caused by a spike. The second
moment also depends on weighting. For corrected step 20, block B, decayed
old second moments account for 98.54% of the sum over coordinates.
Weighting each coordinate's old fraction by squared current update instead
gives 66.09%.

The CSVs support these arithmetic checks. Recomputing the cosines and norm
ratios from parameter vectors requires the private states. Ten-step sampling
leaves the intervening directions unknown. These observations cannot tell us
how training would have proceeded without the peaks.
