"""Configure pytest: register the markers, start the slow tests first, and limit time.

Each test also runs pprl with one worker process, unless it asks for more,
and pprl invite writes a stand-in for each guide's PDF.

The shared test helpers live in the ``tests.helpers`` package.
"""

import hashlib
import signal
import sys
import time
from typing import TYPE_CHECKING

import pytest

import pprl_kit  # noqa: F401 (installs the handler restored below)
from pprl_kit import _progress, _system

if TYPE_CHECKING:
    from collections.abc import Generator
    from datetime import datetime

# Importing pprl installs a handler that makes Ctrl+C stop pprl quietly while
# it starts. Restore the default handler so pytest keeps its own handling of
# Ctrl+C. Only the pprl package and its standard-library-only _system module
# are imported here: the main pytest process loads this file before it starts
# any worker, and the libraries the helpers need would delay every worker.
signal.signal(signal.SIGINT, signal.default_int_handler)

# How long one test may take, in seconds. A test that takes longer fails,
# even if its checks pass.
TEST_LIMIT = 10

# How long a whole run may take, in seconds. A run that takes longer fails,
# even if every test passes.
RUN_LIMIT = 60

# How many times longer each limit is while coverage measures the tests,
# which slows them down.
COVERAGE_FACTOR = 3


def _limit_factor() -> int:
    """Return how many times its usual length each limit is in this process."""
    coverage = sys.modules.get("coverage")
    measuring = coverage is not None and coverage.Coverage.current() is not None
    return COVERAGE_FACTOR if measuring else 1


@pytest.fixture(autouse=True)
def _one_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have pprl use one worker process unless a test gives a number of workers.

    By default pprl uses a worker per processor. Every worker is a new Python
    process that imports pprl and its libraries, which takes far longer than
    the work a test hands it. The tests of parallel work give their number of
    workers.
    """
    monkeypatch.setattr(_system, "cpus", lambda: 1)


@pytest.fixture(autouse=True)
def _progress_counted() -> Generator[None]:
    """Fail a test whose finished progress bars miscounted a step.

    A step with a total must count exactly that many units by its end, and a
    step without one counts none. This way the bar fills as the work is
    done. A run that stops with a problem leaves its steps unfinished, which
    is not checked.
    """
    _progress._state.miscounted.clear()
    yield
    miscounted = list(_progress._state.miscounted)
    _progress._state.miscounted.clear()
    assert not miscounted, "Steps that counted other than their totals:\n" + (
        "\n".join(f"  {each}" for each in miscounted)
    )


def _guide_stand_in(source: str, generated: datetime) -> bytes:
    """Return a short stand-in for a guide's PDF, the same for the same guide."""
    digest = hashlib.sha256(f"{generated:%Y-%m-%dT%H:%M:%S%z}\n{source}".encode())
    return b"%PDF-stand-in\n" + digest.hexdigest().encode() + b"\n"


@pytest.fixture(autouse=True)
def _guides_not_compiled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have pprl invite write a stand-in for each guide's PDF instead of compiling it.

    Compiling a guide takes far longer than the rest of pprl invite. The
    guides' own tests compile every kind of guide, with the real compiler.
    """
    monkeypatch.setattr("pprl_kit._invite.pdf", _guide_stand_in)


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker ``slow``, and limit how long a whole set of tests takes.

    ``slow`` marks the tests that take longest (see
    ``pytest_collection_modifyitems``). The limit is ``_RunLimit``'s.
    """
    config.addinivalue_line("markers", "slow: one of the longest tests, started first")
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(_RunLimit(config), "pprl_run_limit")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Move the tests marked ``slow`` to the front, in the order they were collected.

    With ``--dist loadgroup``, xdist hands out each xdist_group first and then
    the other tests in the order the workers collected them. Starting the slow
    tests early spreads them over the workers while the quick tests fill in
    behind, so none of them starts last and holds up the end of the run.

    Only xdist workers reorder. A run on one worker keeps the collected order,
    so that a module's fixtures are built once.
    """
    if hasattr(config, "workerinput"):
        items.sort(key=lambda item: item.get_closest_marker("slow") is None)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Fail a test that passes but takes longer than its limit.

    The limit is TEST_LIMIT, longer while coverage measures (see
    COVERAGE_FACTOR). It applies only on xdist workers, so a run on one
    worker, such as one that profiles the tests, has no limit.
    """
    report = yield
    if report.when == "call" and report.passed and hasattr(item.config, "workerinput"):
        limit = TEST_LIMIT * _limit_factor()
        if call.duration > limit:
            report.outcome = "failed"
            report.longrepr = (
                f"The test took {call.duration:.1f} s, "
                f"more than the limit of {limit} s."
            )
    return report


class _RunLimit:
    """Fail a whole set of tests that takes longer than its limit.

    The limit is RUN_LIMIT, longer while coverage measures (see
    COVERAGE_FACTOR). A whole set runs every test in the test paths that
    its markers select, with no paths or ``-k`` given, on more than one
    worker.
    """

    def __init__(self, config: pytest.Config) -> None:
        self.config = config
        self.started = time.monotonic()
        self.limit = RUN_LIMIT
        self.message = ""

    def whole_set(self) -> bool:
        """Whether the run is a whole set of tests, on more than one worker."""
        config = self.config
        return (
            config.pluginmanager.has_plugin("dsession")
            and config.args_source == pytest.Config.ArgsSource.TESTPATHS
            and not config.getoption("keyword")
        )

    def pytest_sessionstart(self) -> None:
        """Note when the run started, and its limit.

        Coverage stops measuring before the run finishes, so the limit is
        set here.
        """
        self.started = time.monotonic()
        self.limit = RUN_LIMIT * _limit_factor()

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Fail the run if it is a whole set and took longer than its limit."""
        if not self.whole_set():
            return
        elapsed = time.monotonic() - self.started
        if elapsed > self.limit:
            self.message = (
                f"The test run took {elapsed:.1f} s, "
                f"more than the limit of {self.limit} s."
            )
            if session.exitstatus == pytest.ExitCode.OK:
                session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(
        self, terminalreporter: pytest.TerminalReporter
    ) -> None:
        """Say that the run took longer than its limit, if it did."""
        if self.message:
            terminalreporter.section("Time limit", red=True)
            terminalreporter.write_line(self.message, red=True)
