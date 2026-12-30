"""Configure pytest: limit the tests' time, and start the slow ones first.

Each test also runs pprl with one worker process, unless it asks for more, and with
stand-ins for the guides' PDFs.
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

# Importing pprl installs a handler that makes Ctrl+C stop pprl quietly while it starts.
# Restore the default handler, so that pytest handles Ctrl+C itself.
#
# Do not import the test helpers here. The main process loads this file before it starts
# any worker, so the libraries that they need would delay every worker.
signal.signal(signal.SIGINT, signal.default_int_handler)

# How long one test, and a whole run, may take, in seconds. If one takes longer, it
# fails, even if its checks pass.
TEST_LIMIT = 10
RUN_LIMIT = 60

# How many times longer the limits are while coverage measures the tests, which slows
# them down.
COVERAGE_FACTOR = 3


def _limit_factor() -> int:
    """Return how many times longer the limits are in this process."""
    coverage = sys.modules.get("coverage")
    measuring = coverage is not None and coverage.Coverage.current() is not None
    return COVERAGE_FACTOR if measuring else 1


@pytest.fixture(autouse=True)
def _one_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use one worker process, unless a test gives a number of workers.

    By default, pprl uses one for each processor. Starting a worker takes far longer
    than the work that a test gives it.
    """
    monkeypatch.setattr(_system, "cpus", lambda: 1)


@pytest.fixture(autouse=True)
def _progress_counted() -> Generator[None]:
    """Fail a test in which a finished progress bar miscounted a step.

    A step with a total must count exactly that many units, and a step without one must
    count none. A run that stops with a problem leaves its steps unfinished, so they are
    not checked.
    """
    _progress._state.miscounted.clear()
    yield
    miscounted = list(_progress._state.miscounted)
    _progress._state.miscounted.clear()
    assert not miscounted, "Steps that counted other than their totals:\n" + (
        "\n".join(f"  {each}" for each in miscounted)
    )


def _guide_stand_in(source: str, generated: datetime) -> bytes:
    """Return a stand-in for a guide's PDF, the same for the same guide."""
    digest = hashlib.sha256(f"{generated:%Y-%m-%dT%H:%M:%S%z}\n{source}".encode())
    return b"%PDF-stand-in\n" + digest.hexdigest().encode() + b"\n"


@pytest.fixture(autouse=True)
def _guides_not_compiled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Write a stand-in for each guide's PDF, because compiling one takes long.

    The guides' own tests compile every kind of guide.
    """
    monkeypatch.setattr("pprl_kit._invite.pdf", _guide_stand_in)


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker ``slow``, and limit how long a whole run takes."""
    config.addinivalue_line("markers", "slow: one of the longest tests, started first")
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(_RunLimit(config), "pprl_run_limit")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Start the tests marked ``slow`` first, so that none of them holds up the end.

    Only xdist workers reorder. A run on one worker keeps the collected order, so that a
    module's fixtures are built once.
    """
    if hasattr(config, "workerinput"):
        items.sort(key=lambda item: item.get_closest_marker("slow") is None)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Fail a test that passes, but takes longer than its limit.

    A run on one worker, such as one that profiles the tests, has no limit.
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
    """Fail a whole run that takes longer than its limit.

    A whole run is every test that its markers select, on more than one worker, with no
    paths and no ``-k``.
    """

    def __init__(self, config: pytest.Config) -> None:
        self.config = config
        self.started = time.monotonic()
        self.limit = RUN_LIMIT
        self.message = ""

    def whole_set(self) -> bool:
        """Tell whether this is a whole run."""
        config = self.config
        return (
            config.pluginmanager.has_plugin("dsession")
            and config.args_source == pytest.Config.ArgsSource.TESTPATHS
            and not config.getoption("keyword")
        )

    def pytest_sessionstart(self) -> None:
        """Note when the run started, and its limit.

        The limit is set now because coverage stops measuring before the run ends.
        """
        self.started = time.monotonic()
        self.limit = RUN_LIMIT * _limit_factor()

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Fail a whole run that took longer than its limit."""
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
