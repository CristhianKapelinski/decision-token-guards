"""A stand-in for ``nvidia-smi`` for the measurement scripts.

It answers the calls the scripts make:

* the idle probe (``--query-gpu=utilization.gpu``) prints 0 and appends a line to the file named by
  ``FAKE_SMI_PROBE_LOG``, so a test can count the waits for an idle GPU;
* the sampler (``--query-gpu=timestamp,... -lms N``) prints one sample and exits, ``--query-compute-apps`` prints
  nothing, and any other query prints one line of GPU facts;
* ``pmon -s u -d 1 -o DT`` runs until it is killed and prints, every ``FAKE_PMON_INTERVAL`` seconds (default 0.2),
  one line for each of our fake servers, the processes started with ``fake_llama.py --port $DTG_SERVER_PORT``
  (utilization 30), plus one line for the pid in ``FAKE_PMON_OTHER`` (utilization 20) when it is set; when
  ``FAKE_PMON_OTHER_FLAG`` names a file, that line is printed only while the file exists, so a test can make the
  other process go away. ``FAKE_PMON_BLIND=1`` leaves our servers out, as a ``pmon`` that cannot see them would.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

SERVER_UTILIZATION = 30
OTHER_UTILIZATION = 20


def server_pids() -> list[int]:
    """Pids of the fake llama servers listening on this run's port."""
    port = os.environ.get("DTG_SERVER_PORT", "")
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            words = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        is_fake_server = any(word.endswith("fake_llama.py") for word in words)
        if is_fake_server and "--port" in words and words[words.index("--port") + 1 :][:1] == [port]:
            found.append(int(entry.name))
    return found


def pmon_line(pid: int, utilization: int) -> str:
    return f"{time.strftime('%Y%m%d %H:%M:%S')}      0 {pid:>7}     C {utilization:>5}     1      -      -      -      -   llama-server"


def pmon() -> int:
    interval = float(os.environ.get("FAKE_PMON_INTERVAL", "0.2"))
    print("#Date       Time        gpu   pid   type     sm    mem    enc    dec    jpg    ofa   command", flush=True)
    print("#YYYYMMDD   HH:MM:SS    Idx     #    C/G      %      %      %      %      %      %   name", flush=True)
    while True:
        lines = (
            [] if os.environ.get("FAKE_PMON_BLIND") else [pmon_line(pid, SERVER_UTILIZATION) for pid in server_pids()]
        )
        flag = os.environ.get("FAKE_PMON_OTHER_FLAG")
        if os.environ.get("FAKE_PMON_OTHER") and (not flag or Path(flag).exists()):
            lines.append(pmon_line(int(os.environ["FAKE_PMON_OTHER"]), OTHER_UTILIZATION))
        if not lines:
            lines.append(
                f"{time.strftime('%Y%m%d %H:%M:%S')}      0       -     -     -     -      -      -      -      -   -"
            )
        print("\n".join(lines), flush=True)
        time.sleep(interval)


def main(argv: list[str]) -> int:
    text = " ".join(argv)
    if argv[:1] == ["pmon"]:
        return pmon()
    if "--query-gpu=utilization.gpu " in text + " ":
        probes = os.environ.get("FAKE_SMI_PROBE_LOG")
        if probes:
            with open(probes, "a", encoding="utf-8") as log:
                log.write("probe\n")
        print(0)
    elif "utilization.gpu" in text:
        print(0)
    elif "compute-apps" not in text:
        print("fake gpu, 0, 0, 0")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
