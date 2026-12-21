"""Benchmark how long each command takes, and its peak memory, by records per site.

These benchmarks are not part of the test suite, because they take minutes.
Run them, and then show the results as a table, with

    uv run pytest tests/benchmarks -q -p no:cacheprovider -n 0 \
        --benchmark-autosave --benchmark-json=build/benchmarks/latest.json
    uv run python -m tests.benchmarks.report build/benchmarks/latest.json

Each run is saved in build/benchmarks/. Each command runs once, as a user
runs it.
"""

from typing import TYPE_CHECKING

import pytest

from tests.benchmarks.project import WORKSPACES, Project

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_benchmark.fixture import BenchmarkFixture

pytestmark = pytest.mark.performance

SIZES = (1_000, 10_000, 100_000)
CASES = [(command, size) for command in WORKSPACES for size in SIZES]


@pytest.fixture(scope="session")
def projects(tmp_path_factory: pytest.TempPathFactory) -> Callable[[int], Project]:
    """Make the project for each size the first time it is needed.

    The project is kept for every command at that size.
    """
    made = {}

    def project(size: int) -> Project:
        if size not in made:
            made[size] = Project(tmp_path_factory.mktemp(f"records_{size}"), size)
        return made[size]

    return project


@pytest.mark.parametrize(
    ("command", "size"), CASES, ids=[f"{command}-{size}" for command, size in CASES]
)
def test_command(
    benchmark: BenchmarkFixture,
    projects: Callable[[int], Project],
    command: str,
    size: int,
) -> None:
    """Measure how long a command takes from start to finish, and its peak memory.

    The command runs with ``size`` records per site.
    """
    project = projects(size)
    project.prepare(command)  # Run the earlier commands, untimed.
    measure = benchmark.pedantic(project.run, args=(command,), rounds=1, iterations=1)
    benchmark.extra_info.update(
        command=command, size=size, memory=measure.memory, steps=measure.steps
    )
