"""Compare two binary reward functions evaluated on the same completions.

The four cell counts are sufficient. Nothing here estimates a policy gradient.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum, sqrt
from pathlib import Path
from typing import Iterable, Iterator

COUNTS = ("arm", "group", "item", "n00", "n01", "n10", "n11")
PAIRS = ("arm", "group", "item", "before", "after")
CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))
EPSILON = 1e-4


def _scale(passes: int, size: int) -> float:
    return sqrt(passes * (size - passes) / (size * (size - 1))) + EPSILON


def standardized(passes: int, size: int) -> tuple[float, float]:
    """Advantages for a fail and a pass. Only entries present in the group count."""
    mean = passes / size
    scale = _scale(passes, size)
    return -mean / scale, (1 - mean) / scale


def _decomposition(reweight_sq: float | None, within_sq: float | None) -> dict:
    """Report the fraction of squared movement only when the total is positive."""
    applicable = reweight_sq is not None and within_sq is not None
    total = reweight_sq + within_sq if applicable else None
    return dict(applicable=applicable, reweight_sq=reweight_sq, within_sq=within_sq,
                within_fraction=within_sq / total if total else None)


def _downgrade_components(size: int, old: int, kept: int) -> dict:
    """Compare the observed edit with uniformly keeping this many old passes."""
    if old == kept:  # Includes the all-fail case.
        return _decomposition(0.0, 0.0)
    before, after = _scale(old, size), _scale(kept, size)
    # The mean random advantage vector equals ratio times the old vector.
    # The residual sums to zero within each old label, hence is orthogonal.
    ratio = kept * before / (old * after)
    old_sq = old * (size - old) / (size * before**2)
    reweight_sq = (1 - ratio)**2 * old_sq
    within_sq = (old - kept) * kept / (old * after**2)
    return _decomposition(reweight_sq, within_sq)


@dataclass(frozen=True)
class Group:
    arm: str
    group: str
    item: str
    counts: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        if not all(s and s.isprintable() and s == s.strip()
                   for s in (self.arm, self.group, self.item)):
            raise ValueError("IDs must be printable, nonempty and have no outer whitespace")
        if len(self.counts) != 4 or any(type(n) is not int or n < 0 for n in self.counts):
            raise ValueError("expected four nonnegative integer counts")
        if not 2 <= sum(self.counts) <= 1_000_000:
            raise ValueError("group size must be between 2 and 1000000")

    @classmethod
    def paired(cls, arm: str, group: str, item: str, before: str, after: str) -> Group:
        if len(before) != len(after) or (set(before) | set(after)) - {"0", "1"}:
            raise ValueError("use aligned, equal-length binary strings")
        freq = Counter(zip(before, after))
        return cls(arm, group, item, tuple(freq[str(i), str(j)] for i, j in CELLS))

    def compare(self) -> dict:
        """Classify contrast and count effects on both edited and untouched scores."""
        _, up, down, kept = self.counts
        n = sum(self.counts)
        old, new = down + kept, up + kept
        old_var, new_var = 0 < old < n, 0 < new < n
        if up + down == 0:
            kind = "unchanged"
        elif not old_var and not new_var:
            kind = "constant_swap"
        elif not new_var:
            kind = "contrast_removed"
        elif not old_var:
            kind = "contrast_created"
        else:
            kind = "contrast_reweighted"

        a, b = standardized(old, n), standardized(new, n)
        shifted = untouched = 0
        abs_shift = sq_shift = 0.0
        for (i, j), count in zip(CELLS, self.counts):
            if not count:
                continue
            # For fixed n each represented class has strictly decreasing
            # advantage as pass count increases. This avoids a float threshold.
            moves = (old_var or new_var) and (i != j or old != new)
            if moves:
                shifted += count
                untouched += count if i == j else 0
            delta = b[j] - a[i]
            abs_shift += count * abs(delta)
            sq_shift += count * delta**2
        components = (_decomposition(None, None) if up
                      else _downgrade_components(n, old, kept))
        return dict(arm=self.arm, group=self.group, item=self.item, kind=kind,
                    size=n, passes_before=old, passes_after=new, upgrades=up,
                    downgrades=down, splits_old_passes=bool(kept and down),
                    changed_advantages=shifted, unchanged_score_moved=untouched,
                    sum_abs_delta=abs_shift, sum_sq_delta=sq_shift,
                    decomposition=components)


def read_groups(path: Path, expected_size: int | None = None) -> Iterator[Group]:
    """Validate IDs, CSV structure and an optional expected group size."""
    if expected_size is not None and (
        type(expected_size) is not int or not 2 <= expected_size <= 1_000_000
    ):
        raise ValueError("expected group size must be between 2 and 1000000")
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f, strict=True)
        header = tuple(next(rows, ()))
        if header not in (COUNTS, PAIRS):
            raise ValueError(f"expected header {','.join(COUNTS)} or {','.join(PAIRS)}")
        blank_line = None
        for row in rows:
            if not row:
                blank_line = blank_line or rows.line_num
                continue
            if blank_line is not None:
                raise ValueError(f"line {blank_line}: blank line between CSV records")
            try:
                if len(row) != len(header):
                    raise ValueError("wrong number of columns")
                if header == PAIRS:
                    g = Group.paired(*row)
                else:
                    if any(not x.isascii() or not x.isdigit() for x in row[3:]):
                        raise ValueError("counts must be nonnegative integers")
                    g = Group(*row[:3], tuple(map(int, row[3:])))
                size = sum(g.counts)
                if expected_size is not None and size != expected_size:
                    hint = " (check for lost leading zeros)" if header == PAIRS else ""
                    raise ValueError(f"expected group size {expected_size}, got {size}{hint}")
                key = g.arm, g.group
                if key in seen:
                    raise ValueError(f"duplicate group within arm {key!r}")
                seen.add(key)
                yield g
            except ValueError as e:
                raise ValueError(f"line {rows.line_num}: {e}") from e
    if not seen:
        raise ValueError("expected at least one group")


def summarize(rows: Iterable[dict]) -> dict:
    """Aggregate within source policy. Each trajectory counts once."""
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    result = {}
    for arm, groups in sorted(by_arm.items()):
        def total(field):
            return sum(g[field] for g in groups)

        transitions = {}
        for g in groups:
            cell = transitions.setdefault(g["kind"], {"groups": 0, "edits": 0})
            cell["groups"] += 1
            cell["edits"] += g["upgrades"] + g["downgrades"]
        edited = [g for g in groups if g["kind"] != "unchanged"]
        split = [g for g in groups if g["splits_old_passes"]]
        moved = [g for g in groups if g["changed_advantages"]]
        abs_shift = fsum(g["sum_abs_delta"] for g in groups)
        if any(g["upgrades"] for g in groups):
            components = _decomposition(None, None)
        else:
            components = _decomposition(
                fsum(g["decomposition"]["reweight_sq"] for g in groups),
                fsum(g["decomposition"]["within_sq"] for g in groups),
            )
        result[arm] = dict(
            groups=len(groups), items=len({g["item"] for g in groups}),
            trajectories=total("size"), upgrades=total("upgrades"),
            downgrades=total("downgrades"),
            edited_groups=len(edited), edited_items=len({g["item"] for g in edited}),
            moved_groups=len(moved), moved_items=len({g["item"] for g in moved}),
            split_groups=len(split), split_items=sorted({g["item"] for g in split}),
            changed_advantages=total("changed_advantages"),
            unchanged_score_moved=total("unchanged_score_moved"),
            edited_score_unmoved=(total("upgrades") + total("downgrades")
                                  - total("changed_advantages") + total("unchanged_score_moved")),
            sum_abs_delta=abs_shift, mean_abs_delta=abs_shift / total("size"),
            sum_sq_delta=fsum(g["sum_sq_delta"] for g in groups),
            decomposition=components,
            transitions=transitions,
        )
    return result
