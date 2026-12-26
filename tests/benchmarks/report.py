"""Report the benchmarks' results as a table, with an estimate for larger sites.

    uv run python -m tests.benchmarks.report build/benchmarks/latest.json

The seconds of each step of a command's progress bar are shown for the largest
size measured, with two shares: the step's share of the time that all the
steps took, and the share of the bar that pprl gives it. Neither counts
pprl's startup, which the bar doesn't cover.

Each command's time at the largest size measured is scaled to ESTIMATE_AT
records per site. Link's time scales with the square of the size, because
it compares every record of one site with every record of the other. The
other commands scale in proportion. Peak memory is scaled by how it grew
between the two largest sizes measured, above the memory every run needs.
The exception is a command that works in fixed-size buckets (BOUNDED), whose
largest measured peak is used as is. These are estimates, which only a run
at that size can confirm.
"""

import json
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pprl_kit import _link, _progress
from pprl_kit._commands import COMMANDS, MERGED_DATASET
from pprl_kit._io import read_text
from tests.helpers.project import SITES

if TYPE_CHECKING:
    from collections.abc import Iterator

ESTIMATE_AT = 1_500_000
# How a command's time grows with the number of records per site (the exponent).
GROWTH = {"link": 2}
# The commands whose memory does not grow with the number of records per site.
BOUNDED = {"pack", "merge"}
MEMORY_TARGET = "4 GB"


@dataclass
class Result:
    """A command's measurements at one size, in records per site.

    ``memory`` is its peak memory in bytes, or None if unknown. ``steps``
    gives the seconds of each step of its progress bar, by the step's words.
    """

    command: str
    size: int
    seconds: float
    memory: int | None
    steps: dict[str, float]


def read_results(results: dict) -> Iterator[Result]:
    """Yield the result of each benchmark, in the order run."""
    for bench in results["benchmarks"]:
        yield Result(seconds=bench["stats"]["mean"], **bench["extra_info"])


def _size(count: float | None) -> str:
    if count is None:
        return "unknown"
    return (
        f"{count / 1024**3:.1f} GB" if count >= 1024**3 else f"{count / 1024**2:.0f} MB"
    )


def _time(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.1f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _memory(
    command: str, measured: list[tuple[int, float]]
) -> tuple[float | None, str]:
    """Estimate a command's peak memory at ESTIMATE_AT, and describe how.

    ``measured`` gives the (size, bytes) measurements.
    """
    measured = sorted(measured)
    if not measured:
        return None, "memory unknown"
    if command in BOUNDED:
        return max(b for _, b in measured), "memory bounded"
    if len(measured) == 1:
        size, peak = measured[0]
        return peak * ESTIMATE_AT / size, "memory in proportion"
    (small, low), (large, high) = measured[-2:]
    per_record = max(high - low, 0) / (large - small)
    return high + per_record * (ESTIMATE_AT - large), "memory by its growth"


def bar_shares(command: str, size: int) -> dict[str, float]:
    """Return each step's share of the command's progress bar, by its words.

    ``size`` is the records per site, which decides the shares of link's steps.
    """
    bar = _progress._Bar(command, COMMANDS[command].bar(MERGED_DATASET, checking=False))
    if command == "link":
        bar.plan(_link.work([size] * len(SITES), writing=True))
    return dict(bar.steps)


def _step_rows(result: Result) -> Iterator[str]:
    """Write a row for each step of a command, in the order of its progress bar.

    A step that only the bar or only the run has gets a row too.
    """
    expected = bar_shares(result.command, result.size)
    total = sum(result.steps.values()) or 1
    for words in dict.fromkeys([*expected, *result.steps]):
        seconds = result.steps.get(words, 0)
        yield (
            f"| {result.command} | {words} | {_time(seconds)} "
            f"| {seconds / total:.1%} | {expected.get(words, 0):.1%} |"
        )


def _estimate_row(result: Result, measured: list[tuple[int, float]]) -> str:
    """Write the row that scales a command's largest ``result`` to ESTIMATE_AT.

    ``measured`` gives its (size, bytes) measurements of peak memory.
    """
    power = GROWTH.get(result.command, 1)
    estimate = result.seconds * (ESTIMATE_AT / result.size) ** power
    peak, how = _memory(result.command, measured)
    growth = "time by the square of the size" if power == 2 else "time by the size"
    return (
        f"| {result.command} | {_time(estimate)} | {_size(peak)} "
        f"| {result.size:,}, {growth}, {how} |"
    )


def table(results: dict) -> str:
    """Tabulate the results: each command and size, each step, then each estimate."""
    lines = [
        "| Command | Records per site | Time | Peak memory |",
        "| --- | ---: | ---: | ---: |",
    ]
    largest, memories = {}, {}
    for result in read_results(results):
        command, size, memory = result.command, result.size, result.memory
        lines.append(
            f"| {command} | {size:,} | {_time(result.seconds)} | {_size(memory)} |"
        )
        if command not in largest or size >= largest[command].size:
            largest[command] = result
        if memory is not None:
            memories.setdefault(command, []).append((size, memory))
    lines += [
        "",
        "Each step at the largest size measured:",
        "",
        "| Command | Step | Time | Share of the steps | Share of the progress bar |",
        "| --- | --- | ---: | ---: | ---: |",
        *(row for result in largest.values() for row in _step_rows(result)),
        "",
        f"Estimated at {ESTIMATE_AT:,} records per site:",
        "",
        f"| Command | Time | Peak memory (target {MEMORY_TARGET}) | From |",
        "| --- | ---: | ---: | --- |",
        *(
            _estimate_row(result, memories.get(command, []))
            for command, result in largest.items()
        ),
    ]
    cpu = results.get("machine_info", {}).get("cpu", {})
    if cpu:
        cores = cpu.get("count", "?")
        lines += [
            "",
            f"Measured on {cpu.get('brand_raw', 'a computer')}, {cores} cores.",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    """Print the report for a benchmarks results file, and return the exit code."""
    if len(argv) != 1:
        print(__doc__)
        return 2
    print(table(json.loads(read_text(argv[0]))), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
