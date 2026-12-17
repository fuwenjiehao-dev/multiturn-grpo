"""Recount exact-prefix breaks in the pilot and exercise a same-length counterexample."""
import argparse
from collections import Counter
import csv
import json

from .diagnostics import ARMS, DATA, _steps
from .prefix import split_chains


HEADER = ["arm", "step", "segments", "equal_length_breaks", "first_answer_token_breaks"]
HEADER.extend(f"trajectories_{i}_chains" for i in range(1, 11))


def _case(data):
    lengths = json.loads((data / "prefix_case.json").read_text(encoding="ascii"))
    keys = ("prompt_tokens", "completion_tokens", "next_prompt_tokens", "common_prefix_tokens")
    if set(lengths) != set(keys) or any(type(x) is not int or x <= 0 for x in lengths.values()):
        raise ValueError("Expected four positive token counts")
    prompt, answer, following, shared = (lengths[k] for k in keys)
    if not (shared == prompt < following == prompt + answer <= 262144):
        raise ValueError("Inconsistent equal-length example")

    # Preserve the observed lengths and first difference only. All IDs below
    # are synthetic. The continuation after the new prompt is arbitrary.
    first = dict(prompt_ids=[1] * prompt, completion_ids=[2] * answer)

    def count(next_prompt):
        second = dict(prompt_ids=next_prompt, completion_ids=[4])
        return len(split_chains([dict(segments=[first, second])]))

    intact = count(first["prompt_ids"] + first["completion_ids"])
    rewritten = count([1] * shared + [3] * (following - shared))
    if (intact, rewritten) != (1, 2):
        raise AssertionError("Sharing must depend on token equality, even at the same length")
    return dict(**lengths, first_difference_one_based=shared + 1,
                synthetic_intact_chains=intact, synthetic_rewritten_chains=rewritten)


def _counts(data):
    steps = _steps(data)
    with (data / "prefix_breaks.csv").open(encoding="ascii", newline="") as f:
        rows = csv.reader(f, strict=True)
        if next(rows, None) != HEADER:
            raise ValueError("Unexpected prefix histogram header")
        for row in rows:
            if len(row) != len(HEADER):
                raise ValueError(f"Malformed histogram at line {rows.line_num}")
            arm = row[0]
            step, segments, equal, first, *hist = map(int, row[1:])
            key = arm, step
            if key not in steps:
                raise ValueError(f"Duplicate or unknown step {key}")
            ref = steps.pop(key)
            # Every nonempty trajectory starts one chain. Each additional
            # chain marks one failed comparison between adjacent decisions.
            trajectories = sum(hist)
            chains = sum(k * count for k, count in enumerate(hist, 1))
            breaks = chains - trajectories
            if not (min(hist) >= 0 and trajectories == 64 and chains == ref["chains"]
                    and segments == ref["segments"] and 0 <= equal <= breaks and 0 <= first <= breaks):
                raise ValueError(f"Invalid histogram or inconsistent step totals at {key}")
            yield arm, Counter(trajectories=trajectories, multichain=trajectories - hist[0],
                               segments=segments, chains=chains, breaks=breaks,
                               boundaries=segments - trajectories, equal_length_breaks=equal,
                               first_answer_token_breaks=first)
    if steps:
        raise ValueError("Incomplete prefix histograms")


def _rates(counts):
    # Rates use pooled counts, so a long rollout contributes once to the
    # trajectory rate and once per adjacent pair to the boundary rate.
    return dict(counts, trajectory_rate=counts["multichain"] / counts["trajectories"],
                boundary_rate=counts["breaks"] / counts["boundaries"])


def summary(data=DATA):
    """Recover counts from per-step histograms. No private traces are required."""
    arms = {arm: Counter() for arm in ARMS}
    total = Counter()
    for arm, counts in _counts(data):
        arms[arm].update(counts)
        total.update(counts)
    return dict(total=_rates(total), by_arm={k: _rates(v) for k, v in arms.items()}, case=_case(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print counts and rates as JSON")
    args = parser.parse_args()
    report = summary()
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print("Exact-prefix breaks on 120 updates")
    print("                 Trajectories with a break    Broken boundaries    Equal-length breaks")
    for arm, r in [*report["by_arm"].items(), ("total", report["total"])]:
        print(f"{arm:15}  {r['multichain']:4,}/{r['trajectories']:,} ({r['trajectory_rate']:.2%})"
              f"          {r['breaks']:5,}/{r['boundaries']:,} ({r['boundary_rate']:.2%})"
              f"     {r['equal_length_breaks']:3}")
    case = report["case"]
    print(f"Both sequences have {case['next_prompt_tokens']:,} tokens. They first differ at "
          f"token {case['first_difference_one_based']:,} (counting from one).")
    print("Synthetic IDs with those lengths yield one chain for an exact match and two after a rewrite.")
    print("These counts describe prefix agreement. They do not measure gradient error or speedup.")


if __name__ == "__main__":
    main()
