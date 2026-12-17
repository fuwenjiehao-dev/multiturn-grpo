"""Reconcile pilot rewards, gradient clipping, chain KL and saved Adam endpoints."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data"
ARMS = ("official", "fix_credited")
KEYS = tuple((a, t) for a in ARMS for t in range(1, 61))
BETA, BETA1 = 0.04, 0.9
GROUPS = "arm group item n00 n01 n10 n11"
STEPS = ("arm step segments chains generated_tokens segment_positions chain_positions "
         "elapsed_seconds grad_norm_before_clip clip_factor kl peak_chain_kl")
CHAINS = ("arm step chain slot positions completion_tokens mean_kl weighted_kl "
          "max_abs_delta advantage policy_loss")
ADAM = ("arm step block m_norm update_norm logged_update_norm cos_m cos_update "
        "old_norm_ratio recent_norm_ratio old_v_sum_ratio old_v_update_weighted")
COMPARISONS = set(ADAM.split()[6:])
INTEGERS = set(("step n00 n01 n10 n11 segments chains generated_tokens segment_positions "
                "chain_positions chain slot positions completion_tokens").split())


def _check(ok, detail):
    if not ok:
        raise ValueError(detail)


def _rows(path, schema):
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        _check(reader.fieldnames == schema.split(), f"Unexpected header in {path.name}")
        for row in reader:
            try:
                _check(None not in row and None not in row.values(), "wrong field count")
                _check(row["arm"] in ARMS, "unknown arm")
                for k, value in row.items():
                    if k in ("arm", "group", "item", "block"):
                        continue
                    if k in COMPARISONS and row["step"] == 10:
                        _check(value == "", "first endpoint has no predecessor")
                        continue
                    row[k] = int(value) if k in INTEGERS else float(value)
                    _check(math.isfinite(row[k]), f"nonfinite {k}")
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{path.name} line {reader.line_num}: {exc}") from exc
            yield row


def _passes(data):
    """Combine the two score cells selected by the arm that generated each batch."""
    counts = defaultdict(dict)
    for r in _rows(data / "groups.csv", GROUPS):
        step, index = map(int, r["group"].split("-"))
        key = r["arm"], step
        cells = tuple(r[k] for k in ("n00", "n01", "n10", "n11"))
        _check(min(cells) >= 0 and sum(cells) == 8 and r["n01"] == 0, f"Bad group at {key}")
        _check(1 <= index <= 8 and index not in counts[key], f"Invalid group index at {key}")
        counts[key][index] = r["n11"] + (r["n10"] if r["arm"] == "official" else r["n01"])
    _check(set(counts) == set(KEYS) and all(len(c) == 8 for c in counts.values()),
           "Expected eight groups per step in both 60-step arms")
    return {key: tuple(c.values()) for key, c in counts.items()}


def _steps(data):
    steps = {}
    for r in _rows(data / "steps.csv", STEPS):
        key = r["arm"], r["step"]
        grad = r["grad_norm_before_clip"]
        _check(key not in steps and 0 <= r["peak_chain_kl"] <= r["kl"]
               and 0 < r["chains"] <= r["segments"] <= r["generated_tokens"]
               and r["generated_tokens"] <= r["chain_positions"] <= r["segment_positions"]
               and r["elapsed_seconds"] > 0
               and grad >= 0 and math.isclose(r["clip_factor"], min(1, 1 / (grad + 1e-6))),
               f"Invalid step telemetry at {key}")
        steps[key] = r
    _check(set(steps) == set(KEYS), "Incomplete step coverage")
    return steps


def k3(delta):
    """Per-token estimator for delta = log p_ref - log p_current."""
    return math.expm1(delta) - delta


def _witness(extreme, n, mean, *, copies=None):
    """Fill 'copies' positions with x, the rest with zero, after a signed extreme."""
    if copies is None:
        copies = n - 1
    _check(0 < copies < n, "Invalid reconstruction length")
    lo, hi = 0.0, abs(extreme)
    target = (mean * n - k3(extreme)) / copies
    if not 0 <= target <= k3(hi):
        return None
    # k3 increases continuously from zero on the nonnegative half-line.
    for _ in range(60):
        mid = (lo + hi) / 2
        if k3(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _clip(step, passes, chains):
    """Reweight every chain and check that the recorded peak is the largest contributor."""
    key = step["arm"], step["step"]
    _check(sorted(c["chain"] for c in chains) == list(range(1, step["chains"] + 1)),
           f"Chain coverage at {key}")
    totals, advantages = Counter(), {}
    for c in chains:
        slot, n = c["slot"], c["completion_tokens"]
        d = c["max_abs_delta"]
        _check(0 < n < c["positions"] and d >= 0 and k3(-d) / n <= c["mean_kl"] <= k3(d),
               f"Invalid chain at {key}")
        totals[slot] += n
        a = advantages.setdefault(slot, c["advantage"])
        _check(c["advantage"] == a and (a != 0 or c["policy_loss"] == 0)
               and a * c["policy_loss"] <= 0, f"Advantage at {key}")
    _check(set(totals) == set(range(64)) and sum(totals.values()) == step["generated_tokens"]
           and sum(c["positions"] for c in chains) == step["chain_positions"],
           f"Token ledger at {key}")
    # Public groups are sorted by item alias. Compare the unordered advantage values.
    expected = []
    for m in passes:
        scale = math.sqrt(m * (8 - m) / 56) + 1e-4
        expected.extend([(1 - m / 8) / scale] * m + [-m / 8 / scale] * (8 - m))
    _check(all(math.isclose(x, y, rel_tol=1e-6)
               for x, y in zip(sorted(expected), sorted(advantages.values()), strict=True)),
           f"Group and chain advantages disagree at {key}")
    for c in chains:
        weight = c["completion_tokens"] / totals[c["slot"]] / 64
        _check(math.isclose(weight * c["mean_kl"], c["weighted_kl"], rel_tol=1e-12),
               f"Chain weight at {key}")
    peak = max(chains, key=lambda c: c["weighted_kl"])
    rest = math.fsum(c["weighted_kl"] for c in chains if c is not peak)
    contribution = peak["weighted_kl"]
    _check(contribution == step["peak_chain_kl"] > 0
           and math.isclose(contribution + rest, step["kl"], rel_tol=1e-12), f"Step KL at {key}")
    n, mu, d = peak["completion_tokens"], peak["mean_kl"], peak["max_abs_delta"]
    _check(n > 1 and d > 0, f"Missing peak statistics at {key}")
    return dict(
        arm=key[0], step=key[1], passes=sum(passes), mixed_groups=sum(0 < m < 8 for m in passes),
        grad_norm_before_clip=step["grad_norm_before_clip"], clip_factor=step["clip_factor"],
        policy_loss=math.fsum(c["policy_loss"] for c in chains), kl=step["kl"],
        weighted_kl_loss=BETA * step["kl"], kl_without_peak=rest,
        peak_kl_share=contribution / step["kl"], peak_chain=peak,
        peak_trajectory_tokens=totals[peak["slot"]],
        other_chain_max_abs_delta=max(c["max_abs_delta"] for c in chains if c is not peak),
        k3_positive_over_n=k3(d) / n, k3_negative_over_n=k3(-d) / n,
        remaining_delta_if_positive=_witness(d, n, mu),
        remaining_delta_if_negative=_witness(-d, n, mu),
    )


def _corrected_case(steps, clips):
    """Inspect the early gradient spike and bound the interpretation of step five."""
    prior = [steps["fix_credited", t]["grad_norm_before_clip"] for t in (1, 2)]
    row = clips["fix_credited", 5]
    peak = row["peak_chain"]
    n, mu, d = peak["completion_tokens"], peak["mean_kl"], peak["max_abs_delta"]
    # Assume the *positive* extreme alone generated the entire gradient.
    coefficient = BETA * math.expm1(d) / (64 * row["peak_trajectory_tokens"])
    # Counterexample with a negative extreme and only 100 more nonzero gaps.
    copies = 100
    x = _witness(-d, n, mu, copies=copies)
    _check(x is not None, "Step 5 distributed reconstruction is infeasible")
    return dict(
        gradient_norms_before_step_3=prior,
        prior_nonzero_gradients=sum(g > 0 for g in prior),
        step_5=dict(
            if_positive_chain_share=k3(d) / (n * mu),
            if_positive_abs_coefficient=coefficient,
            required_score_norm_if_sole_source=row["grad_norm_before_clip"] / coefficient,
            if_negative_max_mean_with_others_bounded=(
                k3(-d) + (n - 1) * k3(row["other_chain_max_abs_delta"])) / n,
            distributed_example=dict(first=-d, repeated=x, copies=copies, zeros=n-1-copies,
                                     largest_chain_share=max(k3(-d), k3(x)) / (n * mu)),
        ),
    )


def _projections(prev, row):
    """Decay the previous moment and project with identity and current Adam scaling."""
    old, recent = row["old_norm_ratio"], row["recent_norm_ratio"]
    _check(abs(old - recent) <= 1 <= old + recent, "Invalid Adam geometry")
    raw = BETA1**10 * prev["m_norm"] * row["cos_m"] / row["m_norm"]
    # For u = old + recent, 2 <old,u> = ||u||^2 + ||old||^2 - ||recent||^2.
    return raw, (1 + old**2 - recent**2) / 2


def _adam(data):
    endpoints = {}
    errors = []
    for row in _rows(data / "diagnostics_adam.csv", ADAM):
        key = row["arm"], row["step"], row["block"]
        _check(key not in endpoints and min(row[k] for k in
               ("m_norm", "update_norm", "logged_update_norm")) > 0, f"Adam norms at {key}")
        endpoints[key] = row
        errors.append(abs(row["update_norm"] / row["logged_update_norm"] - 1))
    keys = [(a, t, b) for a in ARMS for t in range(10, 61, 10) for b in "AB"]
    _check(set(keys) == set(endpoints) and max(errors) < 1e-6, "Adam coverage or norm mismatch")
    pairs = []
    for arm, t, block in keys:
        if t == 10:
            continue
        row = endpoints[arm, t, block]
        prev = endpoints[arm, t - 10, block]
        _check(abs(row["cos_m"]) <= 1 and abs(row["cos_update"]) <= 1
               and 0 <= row["old_v_sum_ratio"] <= 1 and 0 <= row["old_v_update_weighted"] <= 1,
               "Invalid Adam statistics")
        raw, scaled = _projections(prev, row)
        pairs.append(dict(row, previous_step=t - 10,
                          old_projection_raw=raw, old_projection_update=scaled))
    return dict(endpoints=len(keys), max_norm_relative_error=max(errors), pairs=pairs,
                max_old_projection_update=max(p["old_projection_update"] for p in pairs))


def summary(data_dir=None):
    """Recompute the evidence from the four CSV files in a source checkout."""
    data = DATA if data_dir is None else Path(data_dir)
    passes, steps = _passes(data), _steps(data)
    chains = defaultdict(list)
    for row in _rows(data / "diagnostics_chains.csv", CHAINS):
        chains[row["arm"], row["step"]].append(row)
    clipped = [key for key in KEYS if steps[key]["clip_factor"] < 1]
    _check(set(chains) == set(clipped), "Chain data must cover exactly the clipped steps")
    clips = {k: _clip(steps[k], passes[k], chains[k]) for k in clipped}
    _check(("fix_credited", 5) in clips, "Missing corrected step 5 case")
    by_arm = {}
    for arm in ARMS:
        zero = [k for k in KEYS if k[0] == arm and all(m in (0, 8) for m in passes[k])]
        positive = [k for k in zero if steps[k]["grad_norm_before_clip"] > 0]
        by_arm[arm] = dict(zero_advantage_steps=len(zero), zero_advantage_nonzero_grad=len(positive),
                           zero_advantage_step_numbers=[k[1] for k in zero],
                           zero_advantage_nonzero_grad_step_numbers=[k[1] for k in positive])
    return dict(steps=len(steps), by_arm=by_arm,
                zero_advantage_steps=sum(r["zero_advantage_steps"] for r in by_arm.values()),
                zero_advantage_nonzero_grad=sum(r["zero_advantage_nonzero_grad"] for r in by_arm.values()),
                clipped_steps=list(clips.values()), corrected_case=_corrected_case(steps, clips),
                adam=_adam(data))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include every endpoint comparison")
    args = parser.parse_args(argv)
    try:
        result = summary()
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
        return
    print(f"{result['zero_advantage_steps']}/{result['steps']} steps had all-zero advantages. "
          f"Of those, {result['zero_advantage_nonzero_grad']} had a nonzero gradient.")
    print("\nClipped steps (KL before multiplying by beta = 0.04)")
    print("arm           step mixed  grad norm  peak share   mean k3  k3(+D)/n  k3(-D)/n   rest KL")
    for r in result["clipped_steps"]:
        print(f"{r['arm']:<13} {r['step']:>4} {r['mixed_groups']:>5} {r['grad_norm_before_clip']:10.4f}"
              f" {r['peak_kl_share']:11.2%} {r['peak_chain']['mean_kl']:9.5f}"
              f" {r['k3_positive_over_n']:9.5f} {r['k3_negative_over_n']:9.5f} {r['kl_without_peak']:9.6f}")
    ambiguous = sum(r["remaining_delta_if_positive"] is not None
                    and r["remaining_delta_if_negative"] is not None for r in result["clipped_steps"])
    print(f"D = max |log p_ref - log p_current|. Both signs fit {ambiguous} peak-chain summaries.")
    case = result["corrected_case"]
    fifth = case["step_5"]
    example = fifth["distributed_example"]
    print(f"Before corrected step 3, {case['prior_nonzero_gradients']} of 2 updates had nonzero gradients.")
    print(f"Corrected step 5, assuming a +D token alone produced the gradient, "
          f"its log-probability gradient norm would need to be "
          f"{fifth['required_score_norm_if_sole_source']:.0f}.")
    print(f"The same peak summaries fit one -D, {example['copies']} gaps of "
          f"{example['repeated']:.6f} and {example['zeros']} zeros. "
          f"The largest token contributes {example['largest_chain_share']:.3%} of chain KL in that example.")
    adam = result["adam"]
    print(f"\nAdam  {adam['endpoints']} block endpoints, "
          f"max relative norm error {adam['max_norm_relative_error']:.3g}")
    for r in adam["pairs"]:
        if r["arm"] == "fix_credited" and r["step"] == 20:
            print(f"fix_credited 10 -> 20  LoRA {r['block']}  moment cosine {r['cos_m']:.3f}  "
                  f"update cosine {r['cos_update']:.3f}  signed carry projection "
                  f"{r['old_projection_raw']:.3f} -> {r['old_projection_update']:.3f} after scaling")


if __name__ == "__main__":
    main()
