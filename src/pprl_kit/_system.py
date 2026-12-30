"""Gather the facts that the log's [INFO] lines report about the computer.

They say how pprl was installed, and describe the processors and the memory.

No function returns text from a data file, or a path on the computer. The only names are
those of pprl's own wheels and of hosts.
"""

import json
import os
import sys
import tomllib
from importlib.metadata import distribution
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from ._shared import DISTRIBUTION, is_text

# Each release's wheel is attached here on GitHub.
RELEASES = "https://github.com/TuftsCTSI/pprl-kit/releases/download/"
PYPI = "pypi.org"
# The keys that install_method can add to the kind and source, which it always gives.
_INSTALL_DETAILS = frozenset({"installer", "wheel", "host", "sha256", "commit"})
# The longest name that a file can have.
_LONGEST_DETAIL = 255


class _Metadata(Protocol):
    """The part of a distribution that ``install_method`` reads."""

    def read_text(self, filename: str, /) -> str | None: ...


def install_method(prefix: Path | None = None, dist: _Metadata | None = None) -> dict:
    """Find out how pprl was installed.

    Return a dict with these keys:

    - ``kind``: uv tool, uv, pip, other or unknown.
    - ``installer``: the installer's own name for itself.
    - ``source``: pypi, release wheel, remote wheel, local wheel, git, editable, source,
      other index or index.
    - ``wheel``, ``host``, ``sha256`` (of the wheel, if the installer recorded it) and
      ``commit`` (of a git install), if they apply.

    ``uv tool install`` leaves uv-receipt.toml in the tool's environment. An installer
    records its name in INSTALLER, and where it installed from in direct_url.json (PEP
    610). An install from a package index has no direct_url.json. uv's receipt names the
    index only if it is not the default, PyPI. Without a receipt, the index is unknown.
    """
    prefix = Path(sys.prefix if prefix is None else prefix)
    dist = distribution(DISTRIBUTION) if dist is None else dist
    installer = (dist.read_text("INSTALLER") or "").strip()
    receipt = prefix / "uv-receipt.toml"
    if receipt.is_file():
        kind = "uv tool"
    elif installer in ("uv", "pip"):
        kind = installer
    else:
        kind = "other" if installer else "unknown"
    method = {"kind": kind, "installer": installer}
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "null")
    except ValueError:
        direct = None
    if not isinstance(direct, dict):
        return method | _index(receipt if kind == "uv tool" else None)
    url = urlsplit(str(direct.get("url", "")))
    if isinstance(direct.get("vcs_info"), dict):
        commit = direct["vcs_info"].get("commit_id")
        return method | {"source": "git", "commit": str(commit or "")}
    if "dir_info" in direct:
        editable = bool(direct["dir_info"].get("editable"))
        return method | {"source": "editable" if editable else "source"}
    wheel = method | {"wheel": Path(url.path).name, "sha256": _wheel_hash(direct)}
    if url.scheme == "file":
        return wheel | {"source": "local wheel"}
    if str(direct["url"]).startswith(RELEASES):
        return wheel | {"source": "release wheel"}
    return wheel | {"source": "remote wheel", "host": url.hostname}


def known_install() -> dict | None:
    """Return how pprl was installed, or None if it is unknown.

    It is also unknown if a file could not record it. This only describes a build, so a
    failure must never stop a run.
    """
    try:
        method = install_method()
    except Exception:  # noqa: BLE001 (any failure at all)
        return None
    return method if is_install(method) else None


def is_install(value: object) -> bool:
    r"""Tell whether ``value`` has the form of what ``install_method`` returns.

    A pprl file from someone else records one, and messages and the log show it. So it
    can have only these keys, and each value must be short and printable, and not a
    path.

    >>> is_install({"kind": "pip", "source": "local wheel", "sha256": None})
    True
    >>> is_install({"kind": "pip", "source": "local wheel", "wheel": "/home/a.whl"})
    False
    >>> [is_install(v) for v in (None, {"kind": "pip"}, {"kind": "", "source": "git"})]
    [False, False, False]
    """
    return (
        isinstance(value, dict)
        and {"kind", "source"} <= set(value) <= {"kind", "source"} | _INSTALL_DETAILS
        and is_text(value["kind"])
        and is_text(value["source"])
        and all(detail is None or _is_detail(detail) for detail in value.values())
    )


def _is_detail(value: object) -> bool:
    """Tell whether ``value`` is short, printable text that holds no path."""
    return (
        isinstance(value, str)
        and len(value) <= _LONGEST_DETAIL
        and value.isprintable()
        and not {"/", "\\"} & set(value)
    )


def _index(receipt: Path | None) -> dict:
    """Say which package index pprl was installed from, by uv's ``receipt``.

    The ``source`` is pypi if the receipt names no other index. It is index if there is
    no receipt, or it cannot be read. For another index, ``host`` is "" if it is in a
    folder.
    """
    if receipt is None:
        return {"source": "index"}
    try:
        options = tomllib.loads(receipt.read_bytes().decode())["tool"].get("options")
        indexes = (options or {}).get("index") or []
        hosts = [urlsplit(str(index["url"])).hostname for index in indexes]
    except OSError, UnicodeError, ValueError, LookupError, TypeError, AttributeError:
        return {"source": "index"}
    others = [host for host in hosts if host != PYPI]
    if others:
        return {"source": "other index", "host": others[0] or ""}
    return {"source": "pypi"}


def _wheel_hash(direct: dict) -> str | None:
    """Return the wheel's SHA-256 that the installer recorded, or None.

    PEP 610 has it in ``hashes``, or in the older ``hash`` as "sha256=...".
    """
    archive = direct.get("archive_info")
    if not isinstance(archive, dict):
        return None
    hashes = archive.get("hashes")
    if isinstance(hashes, dict) and isinstance(hashes.get("sha256"), str):
        return hashes["sha256"]
    old = archive.get("hash")
    if isinstance(old, str) and old.startswith("sha256="):
        return old.removeprefix("sha256=")
    return None


def cpus() -> int:
    """Return the number of processors, which is the default number of workers."""
    return os.cpu_count() or 1


def total_memory() -> int | None:
    """Return the computer's total memory in bytes, or None if it is unknown."""
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415 (Windows only)

        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong),
                ("available", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("available_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended", ctypes.c_ulonglong),
            ]

        status = Status(length=ctypes.sizeof(Status))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total
        return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except AttributeError, OSError, ValueError:
        return None


def peak_memory() -> int | None:
    """Return the most memory that this run has used at one time, in bytes.

    This is the larger of pprl's own process and its largest worker process. Return None
    if it is unknown.
    """
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415 (Windows only)
        from ctypes import wintypes  # noqa: PLC0415 (Windows only)

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("page_faults", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t),
                ("working_set", ctypes.c_size_t),
                ("quota_peak_paged", ctypes.c_size_t),
                ("quota_paged", ctypes.c_size_t),
                ("quota_peak_non_paged", ctypes.c_size_t),
                ("quota_non_paged", ctypes.c_size_t),
                ("pagefile", ctypes.c_size_t),
                ("peak_pagefile", ctypes.c_size_t),
            ]

        counters = Counters(cb=ctypes.sizeof(Counters))
        process = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        ):
            return counters.peak_working_set
        return None
    try:
        import resource  # noqa: PLC0415 (not on Windows)
    except ImportError:
        return None
    # ru_maxrss is in kilobytes on Linux, but in bytes on macOS.
    unit = 1 if sys.platform == "darwin" else 1024
    own = _own_peak() or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    workers = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * unit
    return max(own, workers)


def _own_peak() -> int | None:
    """Return this process's peak memory in bytes on Linux, or None elsewhere.

    getrusage would include the process that started pprl. VmHWM, from /proc, starts
    from zero.
    """
    try:
        with Path("/proc/self/status").open("rb") as status:
            for line in status:
                if line.startswith(b"VmHWM:"):
                    return int(line.split()[1]) * 1024  # The value is in kB.
    except OSError, ValueError, IndexError:
        pass
    return None
