"""Replay the five paired contrasts from scenario totals, including their intervals.

P1 compares visit two with visit one in the official arm. D and V compare
non-exempt attempts in the official and corrected arms. The two G contrasts
use that same pairing and additionally require an official pass. All rates
use starts as the denominator. Each bootstrap draw keeps both sides paired.
"""

import csv
import gzip
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
REPLICATES = 5_000
# Expected scenarios and starts per side of the frozen primary comparisons.
DESIGN = {
    "P1": (60, 1864),
    "D": (58, 928),
    "V": (39, 616),
    "G_train": (58, 928),
    "G_validation": (39, 616),
}
EXCLUSIONS = {"D_sensitivity": (58, 896), "V_sensitivity": (39, 600)}


def _read_scenarios(path):
    design = DESIGN | EXCLUSIONS
    groups = {key: [] for key in design}
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, strict=True)
        if next(rows, None) != ["metric", "scenario", "starts", "left", "right"]:
            raise ValueError("Unexpected pilot scenario schema")
        for metric, scene, starts, left, right in rows:
            n, a, b = int(starts), int(left), int(right)
            if metric not in groups or int(scene) != len(groups[metric]) + 1:
                raise ValueError(f"Invalid metric or scenario order at row {rows.line_num}")
            if n <= 0 or n % 8 or not (0 <= a <= n and 0 <= b <= n):
                raise ValueError(f"Invalid counts at row {rows.line_num}")
            groups[metric].append((n, a, b))
    for key, rows in groups.items():
        if (len(rows), sum(n for n, _, _ in rows)) != design[key]:
            raise ValueError(f"Unexpected pilot coverage for {key}")
    for attempts, passes in [("D", "G_train"), ("V", "G_validation")]:
        for (n, a, b), (m, x, y) in zip(groups[attempts], groups[passes], strict=True):
            if n != m or x > a or y > b:
                raise ValueError(f"{passes} must count a subset of {attempts} on the same starts")
    for metric in ("D", "V"):
        for (n, a, b), (m, x, y) in zip(groups[metric], groups[metric + "_sensitivity"], strict=True):
            if not (0 <= a - x <= n - m and 0 <= b - y <= n - m):
                raise ValueError("Inconsistent counts after exclusions")
    return groups


def _read_draws(path):
    # Stored multiplicities avoid dependence on a particular RNG library.
    draws = {n: [] for n, _ in DESIGN.values()}
    with gzip.open(path, "rt", encoding="ascii", newline="") as f:
        rows = csv.reader(f, strict=True)
        if next(rows, None) != ["scenarios", "draw", "multiplicities"]:
            raise ValueError("Unexpected bootstrap schema")
        for size, index, counts in rows:
            n = int(size)
            weights = tuple(map(int, counts.split()))
            if n not in draws or int(index) != len(draws[n]) + 1:
                raise ValueError(f"Invalid bootstrap size or draw order at row {rows.line_num}")
            if len(weights) != n or min(weights) < 0 or sum(weights) != n:
                raise ValueError(f"Invalid bootstrap weights at row {rows.line_num}")
            draws[n].append(weights)
    if any(len(group) != REPLICATES for group in draws.values()):
        raise ValueError("Incomplete bootstrap table")
    return draws


def _percentile(values, q):
    """Linear interpolation on an ascending list, matching NumPy's rounding."""
    index = q * (len(values) - 1)
    i = int(index)
    t = index - i
    if t == 0:
        return values[i]
    low, high = values[i], values[i + 1]
    if t < 0.5:
        return low + (high - low) * t
    return high - (high - low) * (1 - t)


def _paired_difference(rows, draws):
    """Recompute both rates after resampling scenarios of unequal sizes."""
    starts, left, right = map(sum, zip(*rows))
    rates = []
    for weights in draws:
        denominator = a = b = 0
        for w, (n, x, y) in zip(weights, rows, strict=True):
            denominator += w * n
            a += w * x
            b += w * y
        rates.append(a / denominator - b / denominator)
    rates.sort()
    return {
        "left": left,
        "right": right,
        "starts": starts,
        "scenarios": len(rows),
        "delta_pp": 100 * ((left - right) / starts),
        "ci95_pp": [100 * _percentile(rates, q) for q in (0.025, 0.975)],
    }


def _results(design):
    groups = _read_scenarios(DATA / "pilot_scenarios.csv")
    draws = _read_draws(DATA / "bootstrap.csv.gz")
    return {key: _paired_difference(groups[key], draws[len(groups[key])]) for key in design}


def summary():
    """Return left minus right in percentage points for each primary contrast."""
    return _results(DESIGN)


def sensitivity():
    """Recompute attempt contrasts after omitting disputed items."""
    return _results(EXCLUSIONS)
