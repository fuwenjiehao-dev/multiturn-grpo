"""Replay the contextual official pass-rate difference on complete-information items."""
import argparse
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from math import isclose
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data" / "base_context.csv"


def read_counts(path=DATA):
    rows = []
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != ["scenario", "starts", "official", "fix_credited"]:
            raise ValueError("Unexpected base comparison header")
        for i, fields in enumerate(reader, 1):
            index, n, a, b = map(int, fields)
            if index != i or n != 8 or not (0 <= a <= n and 0 <= b <= n):
                raise ValueError(f"Invalid base comparison row {reader.line_num}")
            rows.append((n, a, b))
    if len(rows) != 40:
        raise ValueError("Expected 40 paired base scenarios")
    return rows


def _distribution(differences):
    """Number of ordered resamples giving each total difference in passes."""
    single = Counter(differences)
    totals = Counter({0: 1})
    for _ in range(sum(single.values())):
        updated = Counter()
        for subtotal, ways in totals.items():
            for gap, frequency in single.items():
                updated[subtotal + gap] += ways * frequency
        totals = updated
    return totals


def summary(path=DATA, *, check_draws=False):
    rows = read_counts(path)
    starts, left, right = map(sum, zip(*rows))
    # Every draw has the same denominator because every scenario has eight starts.
    totals = _distribution(a - b for _, a, b in rows)
    mass = sum(totals.values())
    bounds = []
    # Inverse CDF at 1/40 and 39/40, with integer comparisons even for 40**40 samples.
    for numerator in (1, 39):
        cumulative = 0
        for gap, count in sorted(totals.items()):
            cumulative += count
            if 40 * cumulative >= numerator * mass:
                bounds.append(100 * gap / starts)
                break
    if check_draws:
        import numpy as np
        from .pilot import REPLICATES, _paired_difference

        n = len(rows)
        rng = np.random.default_rng(20261203)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=REPLICATES)
        replay = _paired_difference(rows, weights.tolist())
        if not all(isclose(x, y, abs_tol=1e-12)
                   for x, y in zip(bounds, replay["ci95_pp"], strict=True)):
            raise ValueError("The archived draw recipe and exact bootstrap endpoints differ")
    return dict(scenarios=len(rows), starts=starts, official=left, fix_credited=right,
                delta_pp=100 * (left - right) / starts, ci95_pp=bounds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-draws", action="store_true",
                        help="also check the original 5,000-draw recipe with NumPy")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = summary(check_draws=args.check_draws)
    if args.json:
        print(json.dumps(result, sort_keys=True))
        return
    n = result["starts"]
    lo, hi = (Decimal(x).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
              for x in result["ci95_pp"])
    print("Validation base category, context only (one training seed)")
    print(f"Official pass rate  {result['official']}/{n} vs {result['fix_credited']}/{n}")
    print(f"Official arm minus corrected arm  {result['delta_pp']:+.2f} [{lo}, {hi}] pp")
    print("95% percentile interval from the full paired scenario bootstrap distribution")
    if args.check_draws:
        print("The original 5,000-draw recipe gives the same endpoints.")


if __name__ == "__main__":
    main()
