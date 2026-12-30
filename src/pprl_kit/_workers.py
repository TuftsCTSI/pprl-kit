"""Provide the pool of worker processes that hash and link use.

A terminal sends Ctrl+C to every process that it started. So the workers ignore it, and
the main process reports it once and stops the pool. If not, each worker would write its
own traceback into the log.

A worker describes its own crash. Sent to the main process, an error would lose its
places in the code, and bring its text, which can quote data.
"""

import contextlib
import multiprocessing
import signal
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from ._crashes import WorkerCrashError, describe

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

# Windows cannot wait for more processes at once, so Python refuses a larger pool there.
MAX_WINDOWS_WORKERS = 61


@dataclass
class _Worker:
    """What a worker process keeps from its start, for its tasks."""

    attached: tuple = ()  # What every task takes before its own arguments
    failed: WorkerCrashError | None = None  # Why the worker could not attach


_worker = _Worker()


def _start_worker(attach: tuple | None) -> None:
    """Set up a new worker process.

    ``attach`` is a function with its arguments. Keep its result for the worker's tasks.
    If it fails, the tasks report the error. An error here would only break the pool,
    without a reason.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if attach is not None:
        function, *arguments = attach
        try:
            _worker.attached = (function(*arguments),)
        except Exception as e:  # noqa: BLE001 (reported by the worker's tasks)
            _worker.failed = WorkerCrashError(describe(e))


def _run_task(task: Callable, *arguments: object) -> object:
    """Run ``task`` in this worker process, and describe any crash here."""
    if _worker.failed is not None:
        raise _worker.failed
    try:
        return task(*_worker.attached, *arguments)
    except Exception as e:  # noqa: BLE001 (the main process reports any error)
        raise WorkerCrashError(describe(e)) from None


class _WorkerProcess(multiprocessing.context.SpawnProcess):
    """A worker process that never receives Ctrl+C, on Linux and macOS.

    The process starts with Ctrl+C blocked. If not, a Ctrl+C that arrived while the
    worker was still loading would stop it with a traceback. The main process blocks
    Ctrl+C only while it starts the worker, and reports any Ctrl+C after that.

    Windows cannot block the signal. There, the worker ignores Ctrl+C as soon as it
    imports pprl.
    """

    def start(self) -> None:
        if not hasattr(signal, "pthread_sigmask"):  # Windows
            return super().start()
        before = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        try:
            super().start()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, before)


class _WorkerContext(multiprocessing.context.SpawnContext):
    Process = _WorkerProcess


@contextlib.contextmanager
def worker_pool(workers: int, attach: tuple | None = None) -> Generator[Callable]:
    """Open a pool of up to ``workers`` processes that ignore Ctrl+C.

    Yield a map(task, *arguments) function, which runs ``task`` in the workers and
    returns the results in order. An error in a task is raised as a
    ``WorkerCrashError``. If ``attach`` is given, each worker calls it once, and each
    task takes its result as a first argument.

    Workers start with "spawn" on every platform, because "fork" is unsafe with numpy
    and pandas.

    If the ``with`` block raises an exception, including Ctrl+C, the pool cancels the
    work that has not started, and waits for the work that is running.
    """
    if sys.platform == "win32":
        workers = min(workers, MAX_WINDOWS_WORKERS)
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=_WorkerContext(),
        initializer=_start_worker,
        initargs=(attach,),
    )
    try:
        yield lambda task, *arguments: pool.map(partial(_run_task, task), *arguments)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
