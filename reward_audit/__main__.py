"""Command-line interface. All operations are read-only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from .audit import read_groups, summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def verify_inputs() -> None:
    pending = {"groups.csv", "pilot_scenarios.csv", "bootstrap.csv.gz", "steps.csv",
               "base_context.csv", "diagnostics_chains.csv", "diagnostics_adam.csv",
               "prefix_breaks.csv", "prefix_case.json"}
    for line in (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ")
        if name not in pending:
            raise ValueError("invalid data manifest")
        pending.remove(name)
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {name}")
    if pending:
        raise ValueError("incomplete data manifest")


def audit_file(path: Path, details: bool = False, expected_size: int | None = None) -> dict:
    rows = [g.compare() for g in read_groups(path, expected_size)]
    result = {"audit": summarize(rows)}
    if details:
        result["groups"] = rows
    return result


def reproduce() -> dict:
    from . import pilot, prefix

    verify_inputs()
    report = audit_file(DATA / "groups.csv", details=True, expected_size=8)
    # The bundled item aliases are stable across visits and both policies.
    rows = report.pop("groups")
    report["pooled_items"] = {
        "edited_items": len({g["item"] for g in rows if g["upgrades"] or g["downgrades"]}),
        "moved_items": len({g["item"] for g in rows if g["changed_advantages"]}),
        "split_items": len({g["item"] for g in rows if g["splits_old_passes"]}),
    }
    totals = list(report["audit"].values())

    def total(key):
        return sum(t[key] for t in totals)

    score_only = total("edited_score_unmoved")
    advantage_only = total("unchanged_score_moved")
    both = total("changed_advantages") - advantage_only
    report["pooled_inventory"] = {
        "neither": total("trajectories") - both - score_only - advantage_only,
        "score_only": score_only, "advantage_only": advantage_only, "both": both,
        "split_items": sorted({i for t in totals for i in t["split_items"]}),
    }
    report["pilot"] = pilot.summary()
    report["sensitivity"] = pilot.sensitivity()
    report["engineering"] = prefix.summary()
    return report


def human(report: dict) -> None:
    def count(n, noun):
        return f"{n} {noun}{'' if n == 1 else 's'}"

    for name, a in report["audit"].items():
        print(f"\n{name}   {count(a['items'], 'item')} / {count(a['groups'], 'group')} / "
              f"{a['trajectories']} trajectories")
        print(f"  Reward edits        {a['downgrades']} down, {a['upgrades']} up"
              f" in {count(a['edited_groups'], 'group')} on {count(a['edited_items'], 'item')}")
        print(f"  Advantage changes   {a['changed_advantages']} trajectories"
              f" in {count(a['moved_groups'], 'group')} on {count(a['moved_items'], 'item')}")
        print(f"  Score only          {a['edited_score_unmoved']}")
        print(f"  Advantage only      {a['unchanged_score_moved']}")
        print(f"  Old passes split    {count(a['split_groups'], 'group')} on "
              f"{count(len(a['split_items']), 'item')}")
        print(f"  Absolute change     sum {a['sum_abs_delta']:.6g}, "
              f"mean {a['mean_abs_delta']:.6g} per trajectory")
        print(f"  Squared change      sum {a['sum_sq_delta']:.6g}")
        parts = a["decomposition"]
        if parts["applicable"]:
            fraction = parts["within_fraction"]
            share = f"{fraction:.2%}" if fraction is not None else "undefined at zero change"
            print(f"    Group rescaling   {parts['reweight_sq']:.6g}")
            print(f"    Within old passes {parts['within_sq']:.6g} ({share})")
        else:
            print("    Downgrade decomposition inapplicable because the arm includes upgrades")
        print(f"  {'Transition':<22} {'Groups':>7} {'Edits':>7}")
        for kind, cell in sorted(a["transitions"].items()):
            print(f"    {kind:<20} {cell['groups']:>7} {cell['edits']:>7}")
    if "groups" in report:
        print("\narm / group / item     passes     changes in A     sum |delta A|     transition")
        for g in report["groups"]:
            print(f"{g['arm']} / {g['group']} / {g['item']}   "
                  f"{g['passes_before']} -> {g['passes_after']}   "
                  f"{g['changed_advantages']}/{g['size']}   {g['sum_abs_delta']:.6g}   {g['kind']}")
    if "pilot" in report:
        counts = report["pooled_inventory"]
        print("\nBoth arms, descriptive totals only")
        print(f"  No change {counts['neither']}   score only {counts['score_only']}   "
              f"advantage only {counts['advantage_only']}   both {counts['both']}")
        items = report["pooled_items"]
        print(f"  Distinct items      {items['edited_items']} with edits, "
              f"{items['moved_items']} with advantage changes, "
              f"{items['split_items']} with split passes")
        print("  Split item IDs      " + ", ".join(counts["split_items"]))
        print("\nPilot     left - right / starts     difference [95% CI] in percentage points")
        for metric, m in report["pilot"].items():
            lo, hi = m["ci95_pp"]
            print(f"  {metric:14} ({m['left']:4} - {m['right']:4}) / {m['starts']:4}"
                  f"     {m['delta_pp']:+.2f} [{lo:.2f}, {hi:.2f}]")
        print("P1 compares visits 2 and 1. Other rows compare official and corrected arms.")
        print("Intervals resample scenarios conditional on one training seed.")
        print("Supplementary contrasts excluding disputed items, percentage points")
        for metric, m in report["sensitivity"].items():
            lo, hi = m["ci95_pp"]
            print(f"  {metric:14} ({m['left']:4} - {m['right']:4}) / {m['starts']:4}"
                  f"     {m['delta_pp']:+.3f} [{lo:.3f}, {hi:.3f}]")
        print("\nPrefix sharing, logical token positions per pass")
        for arm, m in report["engineering"].items():
            print(f"  {arm:14} {m['segment_positions']:,} -> {m['chain_positions']:,}"
                  f"   ({m['positions_saved_pct']:.2f}% fewer), clips at {m['clipped_steps']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    one = subs.add_parser("audit", help="compare two binary scores on the same groups")
    one.add_argument("csv", type=Path)
    one.add_argument("--size", type=int, help="require this many trajectories in every group")
    one.add_argument("--details", action="store_true", help="include individual groups")
    all_runs = subs.add_parser("reproduce", help="verify inputs and recompute the case study")
    for sub in (one, all_runs):
        sub.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args(argv)
    csv.field_size_limit(1_000_000)
    try:
        result = (reproduce() if args.command == "reproduce"
                  else audit_file(args.csv, args.details, args.size))
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    else:
        human(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
