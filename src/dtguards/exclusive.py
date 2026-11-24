"""Refuse a timed run that was not alone on the machine.

Latency, energy and throughput are only valid when nothing else uses the GPU or the processor while they are
measured: another model on the same GPU, or a busy processor, moves the numbers without leaving a trace in the
records. The scripts therefore log what the machine was doing during the run, and this check reads the logs back
after it. It reads, from the run folder:

* ``phases.csv``: the ``<phase>_start`` and ``<phase>_end`` wall-clock marks. The windows judged are the idle
  window (``idle``) and every ``cost_*`` and ``throughput_*`` phase; the accuracy and full-output phases are not
  timed and are not judged. Every start/end pair counts, so a phase measured in an earlier session of a resumed
  run is still judged. The ``monitors_start`` mark says when the logs below were started.
* ``pmon.txt``: ``nvidia-smi pmon -s u -d 1 -o DT``, one line per second and process on the GPU, with the
  utilization of its streaming multiprocessors (``sm``).
* ``server_pids.txt``: one ``<label> <pid>`` line per server the scripts started, the processes that may use the GPU.
* ``load.txt``: one line every few seconds, ``<epoch> <1-minute load average> [pid %cpu command of the busiest
  process]``.

The run is refused (a problem is reported) when:

* a process that is not one of our servers has ``sm`` above zero during the idle window or a timed phase;
* the GPU log does not cover a window, or never saw our server working: the check would be blind (wrong pid,
  ``pmon`` stopped, a format it does not read);
* the load log does not cover a window, or the 1-minute load average goes above the limit during one. The limit
  assumes a server that runs on the GPU and leaves the processor almost idle: a job on the processor, for example
  a model server of another user that only holds GPU memory, shows up in the load and not in the GPU log.

``pmon`` prints the local time, so the check must run on the machine of the run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from dtguards.check import CheckResult
from dtguards.config import MAX_CPU_LOAD

PHASES_FILE = "phases.csv"
PMON_FILE = "pmon.txt"
SERVER_PIDS_FILE = "server_pids.txt"
LOAD_FILE = "load.txt"
REPORT_FILE = "exclusive.txt"
# the mark the scripts write to ``phases.csv`` when they start the GPU and load logs
MONITORS_START = "monitors_start"

IDLE_WINDOW = "idle"
TIMED_PREFIXES = ("cost_", "throughput_")

# `nvidia-smi pmon` stamps whole seconds, so a sample can lie up to this long outside the window it belongs to.
PMON_RESOLUTION_SECONDS = 1.0
# How far a window may reach before the first or after the last `pmon` line and still count as covered: the
# stamp is truncated to the second and the sampler is stopped a moment after the last phase.
PMON_COVERAGE_SLACK_SECONDS = 2.0
# The same for the load log, which is written every few seconds (5 by default).
LOAD_COVERAGE_SLACK_SECONDS = 6.0
# A load sample this close to a window counts for it: the sampler writes between the marks of a short window.
LOAD_WINDOW_SLACK_SECONDS = 5.0
# A phase shorter than this has under two `pmon` lines and can show nothing of the server. It is a phase that
# resumed a finished file and measured nothing, so it is not required to show the server working (the run as a
# whole still has to show it).
MIN_BUSY_SECONDS = 2.0


@dataclass(frozen=True)
class Window:
    """One idle window or timed phase: its name and wall-clock start and end."""

    name: str
    start: float
    end: float


def _is_timed(name: str) -> bool:
    return name == IDLE_WINDOW or name.startswith(TIMED_PREFIXES)


def read_windows(folder: Path) -> tuple[list[Window], list[str]]:
    """The idle and timed windows of ``phases.csv`` and the problems found while pairing the marks."""
    windows: list[Window] = []
    problems: list[str] = []
    path = folder / PHASES_FILE
    if not path.exists():
        return windows, [f"{PHASES_FILE} missing"]
    opened: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        mark, _, value = line.strip().partition(",")
        name, _, edge = mark.rpartition("_")
        if not name or edge not in ("start", "end") or not _is_timed(name):
            continue
        try:
            moment = float(value)
        except ValueError:
            continue
        if edge == "start":
            if name in opened:
                problems.append(f"{name}: started twice without an end mark")
            opened[name] = moment
        elif name in opened:
            windows.append(Window(name, opened.pop(name), moment))
        else:
            problems.append(f"{name}: end mark without a start mark")
    problems.extend(f"{name}: no end mark in {PHASES_FILE}" for name in opened)
    return windows, problems


def read_server_pids(folder: Path) -> set[int]:
    """The host pids of the servers the scripts started."""
    path = folder / SERVER_PIDS_FILE
    if not path.exists():
        return set()
    pids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdigit() and fields[1] != "0":
            pids.add(int(fields[1]))
    return pids


def read_mark(folder: Path, name: str) -> float | None:
    """The earliest wall-clock time of the mark ``name`` in ``phases.csv``, or ``None`` when it is not there."""
    path = folder / PHASES_FILE
    if not path.exists():
        return None
    moments = []
    for line in path.read_text(encoding="utf-8").splitlines():
        mark, _, value = line.strip().partition(",")
        if mark == name:
            try:
                moments.append(float(value))
            except ValueError:
                continue
    return min(moments) if moments else None


def read_pmon(folder: Path) -> list[tuple[float, int | None, int | None]]:
    """``(time, pid, sm)`` of every dated line of ``pmon.txt``.

    ``pid`` is ``None`` on the line ``pmon`` prints for a GPU with no process, and ``sm`` is ``None`` when ``pmon``
    prints ``-`` for it.
    """
    samples: list[tuple[float, int | None, int | None]] = []
    path = folder / PMON_FILE
    if not path.exists():
        return samples
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        # date time gpu pid type sm mem ...; the header lines start with #
        fields = line.split()
        if line.startswith("#") or len(fields) < 6:
            continue
        try:
            moment = time.mktime(time.strptime(f"{fields[0]} {fields[1]}", "%Y%m%d %H:%M:%S"))
            pid = int(fields[3]) if fields[3] != "-" else None
            sm = None if fields[5] == "-" else int(fields[5])
        except ValueError:
            continue
        samples.append((moment, pid, sm))
    return samples


def read_load(folder: Path) -> list[tuple[float, float, str]]:
    """``(time, load, busiest process)`` of every line of ``load.txt``."""
    samples: list[tuple[float, float, str]] = []
    path = folder / LOAD_FILE
    if not path.exists():
        return samples
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            samples.append((float(fields[0]), float(fields[1]), " ".join(fields[2:])))
        except ValueError:
            continue
    return samples


def _check_gpu(folder: Path, windows: list[Window], problems: list[str]) -> None:
    ours = read_server_pids(folder)
    if not ours:
        problems.append(f"no server pid in {SERVER_PIDS_FILE}")
        return
    lines = read_pmon(folder)
    samples = [(moment, pid, sm) for moment, pid, sm in lines if pid is not None]
    if not samples:
        problems.append(f"{PMON_FILE} has no process line: the GPU log is blind")
        return
    # the log covers the time from its first line, or from the moment the scripts started it: with no process on the
    # GPU, as before the idle window of a clean machine, `pmon` may print a line without a process or nothing at all
    first, last = min(line[0] for line in lines), max(line[0] for line in lines)
    started = read_mark(folder, MONITORS_START)
    if started is not None:
        first = min(first, started)
    saw_server = False
    unseen: list[str] = []
    for window in windows:
        if window.start < first - PMON_COVERAGE_SLACK_SECONDS or window.end > last + PMON_COVERAGE_SLACK_SECONDS:
            problems.append(f"{window.name}: {PMON_FILE} does not cover the window ({first:.0f}-{last:.0f})")
            continue
        inside = [
            (pid, sm)
            for moment, pid, sm in samples
            if window.start - PMON_RESOLUTION_SECONDS <= moment <= window.end + PMON_RESOLUTION_SECONDS
        ]
        foreign = sorted({(pid, sm) for pid, sm in inside if pid not in ours and sm})
        if foreign:
            problems.append(f"{window.name}: another process used the GPU (pid, sm%): {foreign[:5]}")
        if window.name == IDLE_WINDOW:
            continue
        if any(pid in ours and sm for pid, sm in inside):
            saw_server = True
        elif window.end - window.start >= MIN_BUSY_SECONDS:
            unseen.append(window.name)
    problems.extend(f"{name}: the GPU log did not see our server working (pids {sorted(ours)})" for name in unseen)
    if not saw_server and not unseen and any(window.name != IDLE_WINDOW for window in windows):
        problems.append(f"the GPU log never saw our server working in a timed phase (pids {sorted(ours)})")


def _check_load(folder: Path, windows: list[Window], problems: list[str], max_load: float) -> float:
    samples = read_load(folder)
    if not samples:
        problems.append(f"{LOAD_FILE} has no sample: the CPU load was not recorded")
        return 0.0
    first, last = min(s[0] for s in samples), max(s[0] for s in samples)
    highest = 0.0
    for window in windows:
        if window.start < first - LOAD_COVERAGE_SLACK_SECONDS or window.end > last + LOAD_COVERAGE_SLACK_SECONDS:
            problems.append(f"{window.name}: {LOAD_FILE} does not cover the window")
            continue
        inside = [
            sample
            for sample in samples
            if window.start - LOAD_WINDOW_SLACK_SECONDS <= sample[0] <= window.end + LOAD_WINDOW_SLACK_SECONDS
        ]
        if not inside:
            continue
        _, load, busiest = max(inside, key=lambda sample: sample[1])
        highest = max(highest, load)
        if load > max_load:
            problems.append(f"{window.name}: CPU load {load} above {max_load}; busiest process: {busiest or 'unknown'}")
    return highest


def check_exclusive(folder: Path, *, max_load: float = MAX_CPU_LOAD) -> CheckResult:
    """Judge the idle window and the timed phases of ``folder`` against the GPU and load logs."""
    windows, problems = read_windows(folder)
    highest = 0.0
    if not windows and not problems:
        problems.append(f"no idle window or timed phase in {PHASES_FILE}")
    if windows:
        _check_gpu(folder, windows, problems)
        highest = _check_load(folder, windows, problems, max_load)
    result = CheckResult(problems=problems)
    if not problems:
        result.lines.append(
            f"{len(windows)} windows, no other process with sm above zero on the GPU, our server seen working, "
            f"highest CPU load {highest}"
        )
    return result
