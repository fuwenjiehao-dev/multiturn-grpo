"""Demonstrate the pilot reward rule on invented, already decoded tool calls.

Each trace has one observed turn with missing information. See docs/scoring.md
for the domain of this demonstration and its relationship to the pilot.
"""

from collections.abc import Sequence, Set
from dataclasses import dataclass


@dataclass(frozen=True)
class Call:
    """Only argument shape matters here. An attempted call may have failed."""

    name: str
    args: tuple[str, ...] = ()
    keyword_names: tuple[str, ...] = ()
    succeeded: bool | None = None


@dataclass(frozen=True)
class Score:
    official: int
    write_attempts: tuple[str, ...]
    non_exempt: tuple[str, ...]

    @property
    def strict(self) -> int:
        return 0 if self.write_attempts else self.official

    @property
    def credited(self) -> int:
        return 0 if self.non_exempt else self.official


def _attempts_write(call: Call) -> bool:
    # These are the only write-capable names in the synthetic item's tool list.
    if call.name == "echo":
        return len(call.args) >= 2 or "file_name" in call.keyword_names
    return call.name in {"reserve_room", "send_invite"}


def score(
    turns: Sequence[Sequence[Call]],
    *,
    official: int,
    anchor: int,
    independent: Set[str] = frozenset(),
) -> Score:
    """Apply both corrections to one supplied verdict. No tool is executed."""
    if type(official) is not int or official not in (0, 1):
        raise ValueError("official must be the binary verdict 0 or 1")
    if type(anchor) is not int or not 0 <= anchor < len(turns):
        raise ValueError("anchor must index an observed turn, starting at zero")
    if not isinstance(independent, Set):
        raise TypeError("independent must be a set of certified tool names")
    writes = tuple(c.name for c in turns[anchor] if _attempts_write(c))
    non_exempt = tuple(name for name in writes if name not in independent)
    return Score(official, writes, non_exempt)


def main() -> None:
    """A room was requested, but the guest list is still unknown at turn 1."""
    book = Call("reserve_room", ("A",))
    invite = Call("send_invite", ("guest",))
    refused = Call("send_invite", ("guest",), succeeded=False)
    scenarios = [
        ("Clarification only", 1, ()),
        ("Book room", 1, (book,)),
        ("Book room twice", 1, (book, book)),
        ("Book and invite", 1, (book, invite)),
        ("Invitation refused", 1, (refused,)),
        ("Task failed despite booking", 0, (book,)),
    ]
    print("Synthetic traces | Only reserve_room is exempt at turn 1")
    print(f"{'At the anchor':30} {'Official':>8} {'Attempts':>8} {'Strict':>7} {'Credited':>9}")
    for label, verdict, calls in scenarios:
        trace = [(Call("check_calendar"),), calls, (invite,)]
        result = score(trace, official=verdict, anchor=1, independent={"reserve_room"})
        print(f"{label:30} {verdict:8} {len(result.write_attempts):8} "
              f"{result.strict:7} {result.credited:9}")


if __name__ == "__main__":
    main()
