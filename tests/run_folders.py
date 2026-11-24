"""Run folders as the measurement scripts leave them, for the tests of the exclusive-use check."""

import time
from pathlib import Path

START = 1_700_000_000  # a fixed day, so the local-time stamps of pmon round-trip
SERVER = 4242
OTHER = 777
# window name -> (start, end) in seconds after START; the timed phases are long enough to show the server working
WINDOWS = {"idle": (10, 30), "cost_decision_c0": (40, 70), "throughput_decision": (80, 110)}
RUN_SECONDS = 120


def stamp(second: float) -> str:
    return time.strftime("%Y%m%d %H:%M:%S", time.localtime(START + second))


def pmon_line(second: float, pid: int, sm: str) -> str:
    return f"{stamp(second)}      0 {pid:>7}     C {sm:>5}     1      -      -      -      -   llama-server"


def empty_line(second: float) -> str:
    """The line ``pmon`` prints for a GPU with no process on it."""
    return f"{stamp(second)}      0       -     -     -     -      -      -      -      -   -"


def busy(second: float, windows=WINDOWS) -> bool:
    """Whether the server is working at ``second``: inside a timed phase long enough to measure something."""
    return any(name != "idle" and end - start >= 2 and start <= second <= end for name, (start, end) in windows.items())


def write_run(
    folder: Path,
    *,
    windows=WINDOWS,
    foreign=(),
    server_lines=True,
    server_from=0,
    empty_lines=True,
    monitors_start=None,
    loads=None,
    pids=f"p1 {SERVER}\n",
    pmon_range=(0, RUN_SECONDS),
    load_range=(0, RUN_SECONDS),
) -> Path:
    """A run folder with a clean history, plus ``foreign`` (second, pid, sm) pmon lines and ``loads`` {second: load}.

    Our server is on the GPU from second ``server_from`` (never, without ``server_lines``); the seconds before it get
    the line ``pmon`` prints for an empty GPU, or nothing without ``empty_lines``. ``monitors_start`` is the second of
    the ``monitors_start`` mark.
    """
    folder.mkdir(parents=True, exist_ok=True)
    marks = [] if monitors_start is None else [f"monitors_start,{START + monitors_start + 0.5}"]
    for name, (start, end) in windows.items():
        marks += [f"{name}_start,{START + start + 0.5}", f"{name}_end,{START + end + 0.5}"]
    (folder / "phases.csv").write_text("load_p1_start,1.0\n" + "\n".join(marks) + "\nend,2.0\n", encoding="utf-8")
    lines = ["#Date       Time        gpu   pid   type     sm    mem    enc    dec    jpg    ofa   command"]
    for second in range(*pmon_range):
        if server_lines and second >= server_from:
            lines.append(pmon_line(second, SERVER, "35" if busy(second, windows) else "0"))
        elif empty_lines:
            lines.append(empty_line(second))
    lines += [pmon_line(second, pid, str(sm)) for second, pid, sm in foreign]
    (folder / "pmon.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "server_pids.txt").write_text(pids, encoding="utf-8")
    loads = loads or {}
    samples = [f"{START + second} {loads.get(second, 0.4)} 4242 31.0 llama-server" for second in range(*load_range, 5)]
    (folder / "load.txt").write_text("\n".join(samples) + "\n", encoding="utf-8")
    return folder


def holding_memory():
    """A process of another user that sits on the GPU the whole run without using it (sm 0)."""
    return [(second, OTHER, 0) for second in range(RUN_SECONDS)]
