"""Measure prefix sharing and check its masks on a synthetic causal model."""

import csv
from dataclasses import dataclass
from math import exp, fsum, isclose, isfinite, log1p, tanh
from pathlib import Path


STEPS = Path(__file__).resolve().parents[1] / "data" / "steps.csv"


@dataclass(frozen=True)
class Turn:
    """One character per token. The model generates A or B."""

    context: str
    answer: str

    def __post_init__(self):
        if not self.context or not self.answer or set(self.answer) - {"A", "B"}:
            raise ValueError("Each context needs an answer of one or more A/B tokens")

    @property
    def tokens(self) -> str:
        return self.context + self.answer


# T is a tool response. Revising T to U breaks the prefix at the third turn.
EXAMPLE = (
    Turn("Q", "AB"),
    Turn("QABT", "A"),
    Turn("QABUA", "BB"),
    Turn("QABUABBT", "A"),
)


def chains(turns):
    """Partition consecutive turns from ONE rollout by exact prefix agreement."""
    current = []
    for turn in turns:
        if current and not turn.context.startswith(current[-1].tokens):
            yield current
            current = []
        current.append(turn)
    if current:
        yield current


def _states(tokens, theta):
    """Yield the logit for B and its derivative after each observed token."""
    h = dh = 0.0
    for token in tokens:
        x = (ord(token) - ord("M")) / 12
        h = tanh(0.5 * h + theta * x)
        dh = (1 - h * h) * (0.5 * dh + x)
        yield h, dh


def score(turns, theta=0.6, *, share=True):
    """Return mean answer NLL, its derivative, and input positions processed.

    The scalar recurrent model makes differentiation transparent. Its objective
    is a teaching example, independent of the pilot's GRPO implementation.
    """
    blocks = chains(turns) if share else ([turn] for turn in turns)
    losses, gradients = [], []
    positions = 0
    for block in blocks:
        tokens = block[-1].tokens
        states = list(_states(tokens, theta))
        positions += len(tokens)
        for turn in block:
            for i, target in enumerate(turn.answer, start=len(turn.context)):
                # Position i-1 predicts token i. Tool observations affect context
                # but the mask never treats them as generated targets.
                logit, derivative = states[i - 1]
                y = float(target == "B")
                losses.append(log1p(exp(logit)) - y * logit)
                gradients.append((1 / (1 + exp(-logit)) - y) * derivative)
    if not losses:
        raise ValueError("No generated tokens to score")
    n = len(losses)
    return fsum(losses) / n, fsum(gradients) / n, positions


def summary():
    """Recompute per-arm engineering aggregates from the 120 recorded updates."""
    arms = {"official": [], "fix_credited": []}
    counts = ("segments", "chains", "generated_tokens", "segment_positions", "chain_positions")
    with STEPS.open(encoding="ascii", newline="") as f:
        for raw in csv.DictReader(f):
            arm = raw.pop("arm")
            step = int(raw.pop("step"))
            row = {k: int(v) if k in counts else float(v) for k, v in raw.items()}
            valid = (
                arm in arms and step == len(arms[arm]) + 1
                and all(isfinite(x) for x in row.values())
                and 0 < row["chains"] <= row["segments"] <= row["generated_tokens"]
                and row["generated_tokens"] <= row["chain_positions"] <= row["segment_positions"]
                and row["elapsed_seconds"] > 0 and row["grad_norm_before_clip"] >= 0
                and isclose(row["clip_factor"], min(1, 1 / (row["grad_norm_before_clip"] + 1e-6)))
                and 0 <= row["peak_chain_kl"] <= row["kl"] + 1e-12
            )
            if not valid:
                raise ValueError(f"Inconsistent telemetry for {arm} at step {step}")
            arms[arm].append(dict(row, step=step))

    result = {}
    for arm, rows in arms.items():
        if len(rows) != 60:
            raise ValueError(f"Expected 60 steps for {arm}")
        totals = {key: sum(r[key] for r in rows) for key in counts}
        retained = totals["chain_positions"] / totals["segment_positions"]
        clipped = [r for r in rows if r["clip_factor"] < 1]
        result[arm] = dict(
            totals, steps=len(rows), positions_saved_pct=round(100 * (1 - retained), 4),
            elapsed_seconds=round(fsum(r["elapsed_seconds"] for r in rows), 2),
            clipped_steps=[r["step"] for r in clipped],
            max_grad_norm_before_clip=max(r["grad_norm_before_clip"] for r in rows),
            peak_kl_share_pct_at_clips=[
                round(100 * r["peak_chain_kl"] / r["kl"], 2) if r["kl"] else None
                for r in clipped
            ],
        )
    return result


def main():
    print("Synthetic causal model")
    for label, share in (("Separate", False), ("Shared", True)):
        loss, grad, positions = score(EXAMPLE, share=share)
        print(f"  {label:<9} NLL {loss:.9f}   derivative {grad:.9f}   positions {positions}")
    print("Pilot telemetry")
    for arm, stats in summary().items():
        print(f"  {arm:<13} {stats['positions_saved_pct']:.2f}% fewer input positions"
              f"   clipped steps {stats['clipped_steps']}")


if __name__ == "__main__":
    main()
