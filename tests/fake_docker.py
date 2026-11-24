"""A stand-in for the ``docker`` command, enough for the measurement scripts.

``docker run -d --name N ... -p 127.0.0.1:PORT:8080 IMAGE ...`` starts ``fake_llama.py`` on PORT, ``docker ps``
reports whether it is alive, ``docker logs`` prints its log, ``docker inspect`` its pid and ``docker rm -f`` stops
it. State lives in the folder named by ``FAKE_DOCKER_STATE``. Every call is appended to ``calls.log`` there.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = Path(os.environ["FAKE_DOCKER_STATE"])


def alive(name: str) -> bool:
    pid_file = STATE / f"{name}.pid"
    if not pid_file.exists():
        return False
    try:
        os.kill(int(pid_file.read_text()), 0)
    except OSError:
        return False
    return True


def option(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def main(args: list[str]) -> int:
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "calls.log", "a", encoding="utf-8") as log:
        log.write(" ".join(args) + "\n")
    command = args[0]
    if command == "image":
        print("sha256:fake 2026-01-01T00:00:00Z []")
    elif command == "inspect":  # docker inspect -f '{{.State.Pid}}' NAME: the pid of the container's main process
        pid_file = STATE / f"{args[-1]}.pid"
        print(pid_file.read_text() if pid_file.exists() else "0")
    elif command == "run" and "-d" not in args:
        pass  # a one-shot container such as the conversion: only the call is recorded, in calls.log
    elif command == "run":
        name = option(args, "--name")
        port = option(args, "-p").split(":")[1]
        log_file = open(STATE / f"{name}.log", "w", encoding="utf-8")  # noqa: SIM115
        process = subprocess.Popen(
            [sys.executable, str(HERE / "fake_llama.py"), "--port", port],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        (STATE / f"{name}.pid").write_text(str(process.pid))
        (STATE / f"{name}.args").write_text(" ".join(args))
        print("fake-container-id")
    elif command == "ps":
        name = option(args, "-f").removeprefix("name=^").removesuffix("$")
        if alive(name):
            print("fake-container-id")
    elif command == "logs":
        log_file = STATE / f"{args[1]}.log"
        print(log_file.read_text() if log_file.exists() else "")
    elif command == "rm":
        name = args[-1]
        if alive(name):
            os.kill(int((STATE / f"{name}.pid").read_text()), signal.SIGTERM)
            for _ in range(100):  # return only once the port is free again, as `docker rm -f` effectively does
                if not alive(name):
                    break
                time.sleep(0.02)
        (STATE / f"{name}.pid").unlink(missing_ok=True)
    else:
        print(f"fake docker: unsupported command {command}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
