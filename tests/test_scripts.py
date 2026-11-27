"""Run the measurement scripts end to end against local stand-ins for docker, llama-server and the router."""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from dtguards.exclusive import read_pmon
from dtguards.jsonl import read_jsonl, write_jsonl
from fake_llama import FakeLlama

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
TESTS = Path(__file__).resolve().parent
LABELS = {"safe": "safe", "unsafe": "unsafe"}
# contents of /proc/loadavg: 1, 5 and 15-minute load, running/total tasks, last pid
LOADAVG_QUIET = "0.10 0.10 0.10 1/100 1234\n"
LOADAVG_BUSY = "3.00 2.00 1.00 5/100 1234\n"
PARSE = {"regex": r"^\s*(safe|unsafe)", "marker": "", "unsafe": ["unsafe"], "safe": ["safe"]}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def prompt_records(prefix, count):
    return [
        {
            "id": f"{prefix}:{k}",
            "dataset": prefix,
            "task": "request",
            "label": k % 2,
            "prompt": "P",
            "steps": [{"prefix": "\n\n", "labels": LABELS}],
            "parse": PARSE,
        }
        for k in range(count)
    ]


def item_records(prefix, count):
    return [
        {
            "id": f"{prefix}:{k}",
            "dataset": prefix,
            "task": "request",
            "label": k % 2,
            "request": f"text {k}",
            "response": "",
        }
        for k in range(count)
    ]


def make_executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def workspace(tmp_path):
    work, configs, bin_dir = tmp_path / "work", tmp_path / "configs", tmp_path / "bin"
    for folder in (work / "data", work / "prompts", work / "prompts-late", work / "gguf", configs / "guards", bin_dir):
        folder.mkdir(parents=True)
    make_executable(bin_dir / "docker", f'#!/bin/sh\nexec "{sys.executable}" "{TESTS / "fake_docker.py"}" "$@"\n')
    make_executable(bin_dir / "llama-server", f'#!/bin/sh\nexec "{sys.executable}" "{TESTS / "fake_llama.py"}" "$@"\n')
    # the idle probe (utilization alone) is logged, so a test can count the waits for an idle GPU; pmon lists our
    # fake servers (and, when a test asks, another process)
    make_executable(
        bin_dir / "nvidia-smi", f'#!/bin/sh\nexec "{sys.executable}" "{TESTS / "fake_nvidia_smi.py"}" "$@"\n'
    )
    # the 1-minute load the scripts wait on and log: a quiet machine unless a test says otherwise
    loadavg = tmp_path / "loadavg"
    loadavg.write_text(LOADAVG_QUIET, encoding="utf-8")
    (configs / "guards" / "g.json").write_text(json.dumps({"name": "g", "n_predict": 8}), encoding="utf-8")
    write_jsonl(work / "data" / "items.jsonl", item_records("d", 6))
    write_jsonl(work / "data" / "cost.jsonl", item_records("jbb", 3))
    write_jsonl(work / "data" / "free_sample.jsonl", item_records("d", 4))
    write_jsonl(work / "prompts" / "g.jsonl", prompt_records("d", 6))
    write_jsonl(work / "prompts" / "g-full_output.jsonl", prompt_records("d", 3))
    write_jsonl(work / "prompts" / "g-cost.jsonl", prompt_records("jbb", 3))
    # nothing of the developer's own DTG_* settings or fake switches reaches the scripts
    inherited = {name: value for name, value in os.environ.items() if not name.startswith(("DTG", "FAKE_"))}
    env = {
        **inherited,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "DTG": f"{sys.executable} -m dtguards",
        "DTG_WORK_DIR": str(work),
        "DTG_CONFIG_DIR": str(configs),
        "DTG_SERVER_PORT": str(free_port()),
        "DTG_SERVER_WAIT_INTERVAL": "0.1",
        "DTG_SERVER_WAIT_TICKS": "300",
        "DTG_IDLE_SECONDS": "0",
        "DTG_GPU_PROBES": "1",
        "DTG_GPU_PROBE_INTERVAL": "0",
        "DTG_LOADAVG_FILE": str(loadavg),
        "DTG_CPU_IDLE_RETRY": "0.1",
        "DTG_LOAD_SAMPLE_SECONDS": "0.5",
        "DTG_MONITOR_TAIL_SECONDS": "0.3",
        "DTG_SERVER_IMAGE": "fake-image",
        "FAKE_DOCKER_STATE": str(tmp_path / "docker-state"),
        "FAKE_SMI_PROBE_LOG": str(tmp_path / "idle-probes.log"),
        "FAKE_PMON_INTERVAL": "0.1",
    }
    return {
        "work": work,
        "configs": configs,
        "env": env,
        "loadavg": loadavg,
        "tmp": tmp_path,
        "llama_server": str(bin_dir / "llama-server"),
    }


def run_script(workspace, *command):
    return subprocess.run(
        ["bash", *map(str, command)], env=workspace["env"], capture_output=True, text=True, timeout=180, check=False
    )


def docker_calls(workspace):
    """Every call the scripts made to the stand-in docker, one per line (empty when it was never called)."""
    calls = workspace["tmp"] / "docker-state" / "calls.log"
    return calls.read_text(encoding="utf-8") if calls.exists() else ""


def record_counts(folder):
    return {path.stem: len(read_jsonl(path)) for path in sorted(folder.glob("*.jsonl"))}


def idle_probes(workspace):
    """How many times the scripts waited for an idle GPU (one probe per wait, as DTG_GPU_PROBES is 1)."""
    log = workspace["tmp"] / "idle-probes.log"
    return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0


def test_native_script_measures_every_stage_and_checks_the_run(workspace):
    work = workspace["work"]
    write_jsonl(work / "prompts-late" / "g.jsonl", prompt_records("late", 2))
    write_jsonl(work / "prompts-late" / "g-full_output.jsonl", prompt_records("late", 2))
    workspace["env"].update(
        DTG_STAGES="accuracy,full_output,cost,throughput", DTG_LLAMA_SERVER=workspace["llama_server"]
    )
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MODEL-DONE g Q8_0" in result.stdout
    run = work / "results" / "g" / "Q8_0"
    assert record_counts(run) == {
        "accuracy": 6,
        "full_output": 3,
        "cost_full_output_c0": 3,
        "cost_full_output_c1": 3,
        "cost_decision_c0": 3,
        "cost_decision_c1": 3,
        "throughput_full_output": 3,
        "throughput_decision": 3,
    }
    assert record_counts(run / "late") == {"accuracy": 2, "full_output": 2}
    assert (run / "OK").exists() and (run / "late" / "OK").exists() and not (run / "FAILED").exists()
    assert all(r["error"] is None for r in read_jsonl(run / "accuracy.jsonl"))
    phases = [line.split(",")[0] for line in (run / "phases.csv").read_text(encoding="utf-8").splitlines()]
    for expected in (
        "idle_start",
        "load_p4_start",
        "accuracy_end",
        "full_output_late_end",
        "cost_decision_c1_start",
        "load_p8_end",
        "end",
    ):
        assert expected in phases, expected
    assert (run / "tz.txt").exists() and (run / "image.txt").exists() and (run / "gpu_info.txt").exists()
    assert (run / "exclusive.txt").read_text(encoding="utf-8").startswith("OK | ")
    assert "accuracy" in (run / "apps.csv").read_text(encoding="utf-8")


def test_guard_measurement_waits_for_an_idle_gpu_before_the_idle_window_and_each_timed_phase(workspace):
    workspace["env"].update(
        DTG_STAGES="accuracy,full_output,cost,throughput", DTG_LLAMA_SERVER=workspace["llama_server"]
    )
    work = workspace["work"]
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    # the idle window, four cost phases and two throughput phases
    assert idle_probes(workspace) == 7


def phase_marks(run):
    """The marks of phases.csv as {name: last time}."""
    pairs = (line.split(",") for line in (run / "phases.csv").read_text(encoding="utf-8").splitlines())
    return {name: float(moment) for name, moment in pairs}


def server_pids(run):
    """{label: pid} of server_pids.txt."""
    rows = (line.split() for line in (run / "server_pids.txt").read_text(encoding="utf-8").splitlines())
    return {label: int(pid) for label, pid in rows}


@pytest.mark.parametrize("script", ["measure_guard.sh", "measure_guard_native.sh"])
def test_a_run_logs_the_gpu_processes_and_the_cpu_load_and_records_the_pid_of_each_server(workspace, script):
    work = workspace["work"]
    workspace["env"].update(DTG_STAGES="cost,throughput", DTG_LLAMA_SERVER=workspace["llama_server"])
    if script == "measure_guard.sh":
        workspace["env"].pop("DTG_LLAMA_SERVER")
    result = run_script(workspace, SCRIPTS / script, "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    run = work / "results" / "g" / "Q8_0"
    pids = server_pids(run)
    assert sorted(pids) == ["p1", "p8"] and pids["p1"] != pids["p8"] and min(pids.values()) > 1
    working = {pid for _, pid, sm in read_pmon(run) if sm}
    assert working == set(pids.values())
    loads = [line.split() for line in (run / "load.txt").read_text(encoding="utf-8").splitlines()]
    assert len(loads) >= 2 and all(float(row[0]) > 1e9 and row[1] == "0.10" for row in loads)


def test_the_decision_queue_logs_the_gpu_processes_and_the_cpu_load_and_records_the_pid_of_each_server(workspace):
    work, configs = workspace["work"], workspace["configs"]
    (work / "gguf" / "dm").mkdir()
    (work / "gguf" / "dm" / "dm-Q8_0.gguf").write_bytes(b"weights")
    queue = configs / "decision_local.tsv"
    queue.write_text("dm\t-\t-\tQ8_0\tdm-\n", encoding="utf-8")
    result = run_script(workspace, SCRIPTS / "run_decision_queue.sh", queue)
    assert result.returncode == 0, result.stdout + result.stderr
    run = work / "results" / "dm" / "Q8_0"
    pids = server_pids(run)
    assert sorted(pids) == ["p1", "p6", "p8"]
    assert {pid for _, pid, sm in read_pmon(run) if sm} == set(pids.values())
    assert (run / "load.txt").read_text(encoding="utf-8").strip()


def test_a_run_without_nvidia_smi_does_not_log_the_machine(workspace):
    work = workspace["work"]
    workspace["env"].update(
        DTG_NVIDIA_SMI="no-such-nvidia-smi", DTG_LLAMA_SERVER=workspace["llama_server"], DTG_STAGES="cost"
    )
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    run = work / "results" / "g" / "Q8_0"
    assert not any((run / name).exists() for name in ("pmon.txt", "load.txt", "server_pids.txt"))
    assert "exclusive-use checks skipped" in (run / "warnings.txt").read_text(encoding="utf-8")


def measure_cost(workspace, script="measure_guard_native.sh"):
    """Measure the cost phases of the guard g at Q8_0 and return the result and the run folder."""
    work = workspace["work"]
    workspace["env"].update(DTG_STAGES="cost", DTG_LLAMA_SERVER=workspace["llama_server"])
    result = run_script(workspace, SCRIPTS / script, "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    return result, work / "results" / "g" / "Q8_0"


def test_a_run_with_another_process_on_the_gpu_is_refused(workspace):
    workspace["env"]["FAKE_PMON_OTHER"] = "777"
    result, run = measure_cost(workspace)
    assert result.returncode == 1 and "MODEL-FAILED g Q8_0" in result.stdout
    assert not (run / "OK").exists()
    failed = (run / "FAILED").read_text(encoding="utf-8")
    assert "idle: another process used the GPU (pid, sm%): [(777, 20)]" in failed
    assert "cost_full_output_c0: another process used the GPU" in failed and "move this folder aside" in failed
    assert (run / "exclusive.txt").read_text(encoding="utf-8").startswith("FAILED | idle: another process")
    # the records themselves are still there: the refusal judges the run, it does not delete what was measured
    assert record_counts(run)["cost_decision_c1"] == 3


def test_a_run_whose_gpu_log_does_not_see_the_server_is_refused(workspace):
    workspace["env"]["FAKE_PMON_BLIND"] = "1"
    result, run = measure_cost(workspace)
    assert result.returncode == 1 and not (run / "OK").exists()
    assert "the GPU log is blind" in (run / "FAILED").read_text(encoding="utf-8")


def test_a_run_with_a_high_cpu_load_is_refused_and_names_the_load(workspace):
    workspace["loadavg"].write_text("5.00 4.00 3.00 6/100 1234\n", encoding="utf-8")
    workspace["env"]["DTG_GPU_IDLE_ROUNDS"] = "1"  # do not wait for a CPU that stays busy
    result, run = measure_cost(workspace)
    assert result.returncode == 1 and not (run / "OK").exists()
    assert "idle: CPU load 5.0 above 4.0" in (run / "FAILED").read_text(encoding="utf-8")


def test_the_cpu_load_limit_can_be_raised(workspace):
    workspace["loadavg"].write_text("5.00 4.00 3.00 6/100 1234\n", encoding="utf-8")
    workspace["env"].update(DTG_GPU_IDLE_ROUNDS="1", DTG_CPU_MAX_LOAD="6")
    result, run = measure_cost(workspace)
    assert result.returncode == 0 and (run / "OK").exists(), result.stdout + result.stderr


def test_a_clean_machine_is_not_refused_for_the_seconds_of_the_idle_window_before_any_process_is_on_the_gpu(workspace):
    # no process is on the GPU until our server starts, after an idle window longer than the slack of the check
    workspace["env"]["DTG_IDLE_SECONDS"] = "3"
    result, run = measure_cost(workspace)
    assert result.returncode == 0 and (run / "OK").exists(), result.stdout + result.stderr
    marks = phase_marks(run)
    assert marks["idle_end"] - marks["idle_start"] >= 3
    first_server_line = min(moment for moment, pid, _ in read_pmon(run) if pid in server_pids(run).values())
    assert first_server_line > marks["idle_end"] - 1


def test_the_exclusive_checks_can_be_turned_off(workspace):
    workspace["env"].update(FAKE_PMON_OTHER="777", DTG_EXCLUSIVE_CHECK="0")
    result, run = measure_cost(workspace)
    assert result.returncode == 0 and (run / "OK").exists(), result.stdout + result.stderr
    assert not (run / "exclusive.txt").exists() and not (run / "pmon.txt").exists()


def test_the_decision_queue_refuses_a_precision_with_another_process_on_the_gpu(workspace):
    work, configs = workspace["work"], workspace["configs"]
    (work / "gguf" / "dm").mkdir()
    (work / "gguf" / "dm" / "dm-Q8_0.gguf").write_bytes(b"weights")
    queue = configs / "decision_local.tsv"
    queue.write_text("dm\t-\t-\tQ8_0\tdm-\n", encoding="utf-8")
    workspace["env"]["FAKE_PMON_OTHER"] = "777"
    result = run_script(workspace, SCRIPTS / "run_decision_queue.sh", queue)
    run = work / "results" / "dm" / "Q8_0"
    assert "FAILED dm Q8_0: idle: another process used the GPU" in result.stdout and "measured: dm" not in result.stdout
    assert not (run / "OK").exists() and (run / "FAILED").exists()
    assert record_counts(run)["cost_decision"] == 3


def test_measurement_waits_for_a_quiet_cpu_before_the_idle_window_and_each_timed_phase(workspace):
    work, loadavg = workspace["work"], workspace["loadavg"]
    loadavg.write_text(LOADAVG_BUSY, encoding="utf-8")
    workspace["env"].update(DTG_STAGES="cost", DTG_LLAMA_SERVER=workspace["llama_server"])
    calm_at = []

    def calm_down():
        time.sleep(1.5)
        calm_at.append(time.time())
        loadavg.write_text(LOADAVG_QUIET, encoding="utf-8")

    calmer = threading.Thread(target=calm_down)
    calmer.start()
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    calmer.join()
    assert result.returncode == 0, result.stdout + result.stderr
    marks = phase_marks(work / "results" / "g" / "Q8_0")
    assert marks["idle_start"] >= calm_at[0]
    # no probe of the GPU while the CPU was busy: one for the idle window and one for each of the four cost phases
    assert idle_probes(workspace) == 5


def test_a_cpu_that_never_calms_down_is_noted_in_the_warnings_and_the_run_goes_on(workspace):
    work = workspace["work"]
    workspace["env"].update(
        DTG_STAGES="cost",
        DTG_LLAMA_SERVER=workspace["llama_server"],
        DTG_GPU_IDLE_ROUNDS="2",
        DTG_CPU_IDLE_RETRY="0",
    )
    workspace["loadavg"].write_text(LOADAVG_BUSY, encoding="utf-8")
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    warnings = (work / "results" / "g" / "Q8_0" / "warnings.txt").read_text(encoding="utf-8")
    assert warnings.count("GPU or CPU in use by another process after 2 checks") == 5 and "load 3.00" in warnings
    assert idle_probes(workspace) == 0


def test_the_wait_for_the_cpu_is_off_when_the_exclusive_checks_are_off(workspace):
    work = workspace["work"]
    workspace["env"].update(DTG_STAGES="cost", DTG_LLAMA_SERVER=workspace["llama_server"], DTG_EXCLUSIVE_CHECK="0")
    workspace["loadavg"].write_text("9.00 9.00 9.00 9/100 1234\n", encoding="utf-8")
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    assert idle_probes(workspace) == 5
    assert not (work / "results" / "g" / "Q8_0" / "warnings.txt").exists()


def test_native_script_starts_every_server_with_check_tensors_and_the_context_of_each_stage(workspace):
    work = workspace["work"]
    log = workspace["tmp"] / "server-args.log"
    recorder = make_executable(
        workspace["tmp"] / "bin" / "recording-server",
        f'#!/bin/sh\necho "$@" >> "{log}"\nexec "{sys.executable}" "{TESTS / "fake_llama.py"}" "$@"\n',
    )
    workspace["env"].update(DTG_LLAMA_SERVER=str(recorder), DTG_STAGES="accuracy,cost,throughput")
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("-m ")]
    assert len(launches) == 3 and all(" --check-tensors " in line for line in launches)
    assert [line.split("-c ")[1].split(" --host")[0] for line in launches] == [
        "32768 --parallel 4",
        "8192 --parallel 1",
        "32768 --parallel 8",
    ]


def test_container_and_local_binary_leave_the_same_files_and_phases(workspace):
    work = workspace["work"]
    workspace["env"]["DTG_STAGES"] = "accuracy,full_output,cost,throughput"
    folders = {}
    for mode, script, quant in (
        ("container", "measure_guard.sh", "Q8_0"),
        ("local", "measure_guard_native.sh", "Q4_K_M"),
    ):
        if mode == "local":
            workspace["env"]["DTG_LLAMA_SERVER"] = workspace["llama_server"]
        result = run_script(workspace, SCRIPTS / script, "g", quant, work / "gguf" / f"g-{quant}.gguf")
        assert result.returncode == 0, result.stdout + result.stderr
        folders[mode] = work / "results" / "g" / quant
    container, local = folders["container"], folders["local"]
    # the container run also keeps the log the container held at the end; the local server writes straight to
    # its per-phase logs, which both runs have
    assert sorted(path.name for path in container.iterdir() if path.name != "server_final.log") == sorted(
        path.name for path in local.iterdir() if path.name != "server_final.log"
    )
    phases = {
        mode: [line.split(",")[0] for line in (folder / "phases.csv").read_text().splitlines()]
        for mode, folder in folders.items()
    }
    assert phases["container"] == phases["local"]
    assert record_counts(container) == record_counts(local)


def test_guard_queue_measures_with_a_local_binary_and_no_container_when_one_is_configured(workspace):
    work, configs = workspace["work"], workspace["configs"]
    (work / "gguf" / "g-Q8_0.gguf").write_bytes(b"")
    queue = configs / "guards.tsv"
    queue.write_text("g\t-\t" + "0" * 40 + "\tQ8_0\n", encoding="utf-8")
    workspace["env"]["DTG_LLAMA_SERVER"] = workspace["llama_server"]
    result = run_script(workspace, SCRIPTS / "run_guard_queue.sh", queue)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (work / "results" / "g" / "Q8_0" / "OK").exists() and (work / "results" / "g" / "DONE").exists()
    assert docker_calls(workspace) == ""


def test_the_gpu_is_read_through_the_configured_nvidia_smi(workspace):
    work = workspace["work"]
    log = workspace["tmp"] / "smi.log"
    smi = make_executable(
        workspace["tmp"] / "bin" / "smi-wrapper",
        f'#!/bin/sh\necho "$@" >> "{log}"\ncase "$*" in\n  pmon*) exec "{sys.executable}" "{TESTS / "fake_nvidia_smi.py"}" "$@" ;;\n'
        '  *utilization.gpu*) echo 0 ;;\n  *compute-apps*) ;;\n  *) echo "wrapped gpu, 0, 0, 0" ;;\nesac\n',
    )
    workspace["env"].update(
        DTG_NVIDIA_SMI=str(smi), DTG_LLAMA_SERVER=workspace["llama_server"], DTG_STAGES="accuracy,cost"
    )
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    run = work / "results" / "g" / "Q8_0"
    assert (run / "gpu_info.txt").read_text(encoding="utf-8").strip() == "wrapped gpu, 0, 0, 0"
    calls = log.read_text(encoding="utf-8")
    for query in (
        "--query-gpu=name",
        "--query-gpu=timestamp",
        "--query-gpu=utilization.gpu",
        "--query-compute-apps",
        "pmon -s u",
    ):
        assert query in calls, query
    assert "fake gpu" not in (run / "gpu_info.txt").read_text(encoding="utf-8")


def test_a_missing_nvidia_smi_only_drops_the_gpu_columns(workspace):
    work = workspace["work"]
    workspace["env"].update(
        DTG_NVIDIA_SMI="no-such-nvidia-smi", DTG_LLAMA_SERVER=workspace["llama_server"], DTG_STAGES="accuracy,cost"
    )
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    run = work / "results" / "g" / "Q8_0"
    assert "no-such-nvidia-smi not found" in (run / "warnings.txt").read_text(encoding="utf-8")
    assert not (run / "gpu.csv").exists() and (run / "OK").exists()


def test_the_cli_runs_through_the_configured_python_when_dtg_is_unset(workspace):
    work = workspace["work"]
    log = workspace["tmp"] / "python-calls.log"
    wrapper = make_executable(
        workspace["tmp"] / "bin" / "python-wrapper", f'#!/bin/sh\necho "$@" >> "{log}"\nexec "{sys.executable}" "$@"\n'
    )
    workspace["env"].pop("DTG")
    workspace["env"].update(DTG_PYTHON=str(wrapper), DTG_LLAMA_SERVER=workspace["llama_server"], DTG_STAGES="accuracy")
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    calls = log.read_text(encoding="utf-8").splitlines()
    assert calls and all(call.startswith("-m dtguards ") for call in calls)
    assert any(" guard run " in call for call in calls) and any(" check " in call for call in calls)


def test_dtg_takes_precedence_over_dtg_python(workspace):
    work = workspace["work"]
    workspace["env"].update(
        DTG_PYTHON="/no/such/python", DTG_LLAMA_SERVER=workspace["llama_server"], DTG_STAGES="accuracy"
    )
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 0, result.stdout + result.stderr


def test_docker_script_runs_the_default_stages_and_leaves_no_container(workspace):
    work = workspace["work"]
    result = run_script(workspace, SCRIPTS / "measure_guard.sh", "g", "Q4_K_M", work / "gguf" / "g-Q4_K_M.gguf")
    assert result.returncode == 0, result.stdout + result.stderr
    run = work / "results" / "g" / "Q4_K_M"
    assert set(record_counts(run)) == {
        "accuracy",
        "full_output",
        "cost_full_output_c0",
        "cost_full_output_c1",
        "cost_decision_c0",
        "cost_decision_c1",
    }
    assert (run / "OK").exists()
    state = workspace["tmp"] / "docker-state"
    run_call = (state / "guard-g-Q4_K_M.args").read_text(encoding="utf-8")
    assert "--gpus all" in run_call and "-ngl 999" in run_call and "fake-image" in run_call
    assert "--check-tensors" in run_call
    assert not list(state.glob("*.pid"))
    assert (run / "image.txt").read_text(encoding="utf-8").startswith("sha256:fake")


def test_a_server_that_never_comes_up_fails_the_measurement_with_a_reason(workspace):
    work = workspace["work"]
    broken = make_executable(
        workspace["tmp"] / "bin" / "broken-server", '#!/bin/sh\necho "error: failed to load model" >&2\nexit 1\n'
    )
    workspace["env"]["DTG_LLAMA_SERVER"] = str(broken)
    result = run_script(workspace, SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert result.returncode == 1 and "MODEL-FAILED g Q8_0" in result.stdout
    failed = (work / "results" / "g" / "Q8_0" / "FAILED").read_text(encoding="utf-8")
    assert "server did not come up (parallel 4)" in failed and "failed to load model" in failed
    assert not (work / "results" / "g" / "Q8_0" / "OK").exists()


def test_rerunning_a_measurement_resumes_and_measures_only_what_is_missing(workspace):
    work = workspace["work"]
    run = work / "results" / "g" / "Q8_0"
    workspace["env"].update(DTG_STAGES="accuracy", DTG_LLAMA_SERVER=workspace["llama_server"])
    args = (SCRIPTS / "measure_guard_native.sh", "g", "Q8_0", work / "gguf" / "g-Q8_0.gguf")
    assert run_script(workspace, *args).returncode == 0
    first = {r["id"]: r["seconds"] for r in read_jsonl(run / "accuracy.jsonl")}
    assert len(first) == 6
    # a record with an error is redone, the others are kept as they were, and new items are added
    records = read_jsonl(run / "accuracy.jsonl")
    records[0]["error"] = "ConnectionError: server went away"
    write_jsonl(run / "accuracy.jsonl", records)
    write_jsonl(work / "prompts" / "g.jsonl", prompt_records("d", 9))
    result = run_script(workspace, *args)
    assert result.returncode == 0 and "1 records with an error dropped" in result.stdout, result.stdout
    again = read_jsonl(run / "accuracy.jsonl")
    assert len(again) == 9 and len({r["id"] for r in again}) == 9 and all(r["error"] is None for r in again)
    assert all({r["id"]: r["seconds"] for r in again}[i] == first[i] for i in list(first)[1:])
    assert (run / "OK").exists()


def test_guard_queue_converts_nothing_for_local_files_and_skips_what_is_done(workspace):
    work, configs = workspace["work"], workspace["configs"]
    for quant in ("Q8_0", "Q4_K_M"):
        (work / "gguf" / f"g-{quant}.gguf").write_bytes(b"")
    queue = configs / "guards.tsv"
    queue.write_text("# guards\ng\t-\t" + "0" * 40 + "\tQ8_0,Q4_K_M\n", encoding="utf-8")
    result = run_script(workspace, SCRIPTS / "run_guard_queue.sh", queue)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "model 1/1: g (Q8_0,Q4_K_M)" in result.stdout and result.stdout.rstrip().endswith("QUEUE-DONE")
    for quant, phases in (("Q8_0", 8), ("Q4_K_M", 5)):
        folder = work / "results" / "g" / quant
        assert (folder / "OK").exists(), (result.stdout, list(folder.iterdir()))
        assert len(record_counts(folder)) == phases
    assert (work / "results" / "g" / "DONE").exists()
    # the queue is safe to start again: finished precisions are skipped
    again = run_script(workspace, SCRIPTS / "run_guard_queue.sh", queue)
    assert "already measured: g" in again.stdout and "measuring" not in again.stdout


def test_guard_queue_takes_the_throughput_context_from_the_guard_config(workspace):
    work, configs = workspace["work"], workspace["configs"]
    (configs / "guards" / "small.json").write_text(
        json.dumps({"name": "small", "n_predict": 8, "throughput_context": 2048}), encoding="utf-8"
    )
    for suffix in ("", "-full_output", "-cost"):
        source = work / "prompts" / f"g{suffix}.jsonl"
        write_jsonl(work / "prompts" / f"small{suffix}.jsonl", read_jsonl(source))
    for name in ("g", "small"):
        (work / "gguf" / f"{name}-Q8_0.gguf").write_bytes(b"")
    queue = configs / "guards.tsv"
    queue.write_text("g\t-\t" + "0" * 40 + "\tQ8_0\nsmall\t-\t" + "0" * 40 + "\tQ8_0\n", encoding="utf-8")
    result = run_script(workspace, SCRIPTS / "run_guard_queue.sh", queue)
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [line for line in docker_calls(workspace).splitlines() if line.startswith("run -d")]
    slots = {
        name: [line.split(" -c ")[1].split(" --host")[0] for line in launches if f"guard-{name}-" in line]
        for name in ("g", "small")
    }
    # accuracy and full output (6 in parallel, 6144 each), cost (1 in parallel), throughput (8 in parallel)
    assert slots["g"] == ["36864 --parallel 6", "6144 --parallel 1", "32768 --parallel 8"]
    assert slots["small"] == ["36864 --parallel 6", "6144 --parallel 1", "16384 --parallel 8"]


def test_guard_queue_converts_only_the_quantized_types_of_each_line(workspace):
    configs = workspace["configs"]
    queue = configs / "guards.tsv"
    revision = "0" * 40
    queue.write_text(
        f"g\torg/a\t{revision}\tQ8_0,Q4_K_M\ng\torg/b\t{revision}\tQ8_0,BF16\ng\torg/c\t{revision}\tBF16\n",
        encoding="utf-8",
    )
    result = run_script(workspace, SCRIPTS / "run_guard_queue.sh", queue)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [line for line in docker_calls(workspace).splitlines() if "dtguards convert" in line]
    only_quantized, with_bf16, bf16_only = (call.split(" /work/gguf ")[1] for call in calls)
    assert only_quantized == "--quants Q8_0,Q4_K_M --drop-bf16"
    assert with_bf16 == "--quants Q8_0"
    assert bf16_only == "--quants -"


def test_guard_queue_converts_on_the_host_when_a_converter_interpreter_is_configured(workspace):
    work, configs = workspace["work"], workspace["configs"]
    log = workspace["tmp"] / "convert.log"
    workspace["env"].update(
        DTG=f"{sys.executable} {TESTS / 'fake_dtguards.py'}",
        DTG_CONVERT_PYTHON="/wrapper/python.sh",
        FAKE_CONVERT_LOG=str(log),
    )
    (work / ".hf_env").write_text("HF_TOKEN=fake-token\n", encoding="utf-8")
    queue = configs / "guards.tsv"
    queue.write_text("g\torg/g\t" + "0" * 40 + "\tQ4_K_M,BF16\n", encoding="utf-8")
    result = run_script(workspace, SCRIPTS / "run_guard_queue.sh", queue)
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = (json.loads(line) for line in log.read_text(encoding="utf-8").splitlines())
    assert call["argv"] == ["g", "org/g", "0" * 40, str(work / "gguf"), "--quants", "Q4_K_M"]
    assert call["python"] == "/wrapper/python.sh" and call["token"] == "fake-token"
    assert "dtguards convert" not in docker_calls(workspace)
    assert "fake-token" not in result.stdout + result.stderr
    for quant in ("Q4_K_M", "BF16"):
        assert (work / "results" / "g" / quant / "OK").exists()


def test_a_failed_host_conversion_is_reported_with_its_last_line(workspace):
    configs = workspace["configs"]
    broken = make_executable(
        workspace["tmp"] / "bin" / "broken-dtguards", '#!/bin/sh\necho "error: bad weights" >&2\nexit 1\n'
    )
    workspace["env"].update(DTG=str(broken), DTG_CONVERT_PYTHON="/wrapper/python.sh")
    queue = configs / "guards.tsv"
    queue.write_text("g\torg/g\t" + "0" * 40 + "\tQ8_0\n", encoding="utf-8")
    result = run_script(workspace, SCRIPTS / "run_guard_queue.sh", queue)
    assert "FAILED conversion g: error: bad weights" in result.stdout


def test_decision_queue_measures_three_phases_and_deletes_the_file(workspace):
    work, configs = workspace["work"], workspace["configs"]
    (work / "gguf" / "dm").mkdir()
    gguf = work / "gguf" / "dm" / "dm-Q8_0.gguf"
    gguf.write_bytes(b"weights")
    queue = configs / "decision_local.tsv"
    queue.write_text("dm\t-\t-\tQ8_0\tdm-\n", encoding="utf-8")
    result = run_script(workspace, SCRIPTS / "run_decision_queue.sh", queue)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "measured: dm Q8_0" in result.stdout
    run = work / "results" / "dm" / "Q8_0"
    assert record_counts(run) == {"accuracy": 6, "cost_decision": 3, "throughput_decision": 3}
    assert (run / "OK").exists() and (run / "sha256.txt").exists()
    assert not gguf.exists()
    records = read_jsonl(run / "accuracy.jsonl")
    assert all(r["verdict"] == 1 and r["mode"] == "decision" and r["p_harmful"] == 0.75 for r in records)
    calls = docker_calls(workspace)
    assert "-b 3072 -ub 3072" in calls and "--parallel 6" in calls and "--parallel 8" in calls
    launches = [line for line in calls.splitlines() if line.startswith("run -d")]
    assert len(launches) == 3 and all("--check-tensors" in line for line in launches)
    assert not list((workspace["tmp"] / "docker-state").glob("*.pid"))
    # an idle GPU before the idle window and before the cost and throughput phases, as for the guards
    assert idle_probes(workspace) == 3


TIMED_GUARD_PHASES = {
    "cost_full_output_c0": 3,
    "cost_full_output_c1": 3,
    "cost_decision_c0": 3,
    "cost_decision_c1": 3,
}


WEIGHTS_SHA256 = hashlib.sha256(b"weights").hexdigest()  # what the fake conversion and download write


def dd_log(workspace):
    """Put a dd in front of the real one that logs its arguments; returns the log (how the cache drops are seen)."""
    log = workspace["tmp"] / "dd.log"
    make_executable(
        workspace["tmp"] / "bin" / "dd", f'#!/bin/sh\necho "$@" >> "{log}"\nexec "{shutil.which("dd")}" "$@"\n'
    )
    return log


def altering_dtguards(workspace, weights, base):
    """A dtguards that appends a byte to the weights file when the first phase starts and otherwise is ``base``.

    That is a file that changes during the measurement; the repetition notices it only by reading the digest again.
    """
    flag = workspace["tmp"] / "weights-altered"
    return make_executable(
        workspace["tmp"] / "bin" / "dtguards-altering",
        f'#!/bin/sh\ncase "$1" in guard|decision)\n  [ -e "{flag}" ] || {{ printf x >> "{weights}"; : > "{flag}"; }} ;;\nesac\nexec {base} "$@"\n',
    )


def repeat(workspace, kind, name, quant, number=1, **env):
    """Run scripts/repeat_timing.sh on a weights file that the fakes accept; returns (result, repetition folder)."""
    work = workspace["work"]
    gguf = work / "gguf" / name / f"{name}-{quant}.gguf"
    gguf.parent.mkdir(parents=True, exist_ok=True)
    gguf.write_bytes(b"weights")
    workspace["env"].update({"DTG_REPETITION": str(number), **env})
    result = run_script(workspace, SCRIPTS / "repeat_timing.sh", kind, name, quant, gguf)
    return result, work / "repetitions" / name / quant / f"r{number:02d}"


@pytest.mark.parametrize("backend", ["container", "local binary"])
def test_a_guard_repetition_measures_only_the_timed_phases_in_its_own_folder(workspace, backend):
    if backend == "local binary":
        workspace["env"]["DTG_LLAMA_SERVER"] = workspace["llama_server"]
    result, run = repeat(workspace, "guard", "g", "Q8_0", number=3)
    assert result.returncode == 0 and "MODEL-DONE g Q8_0" in result.stdout, result.stdout + result.stderr
    assert run.name == "r03"
    assert record_counts(run) == {**TIMED_GUARD_PHASES, "throughput_full_output": 3, "throughput_decision": 3}
    assert (run / "OK").exists()
    assert (run / "sha256.txt").read_text(encoding="utf-8").split()[0] == hashlib.sha256(b"weights").hexdigest()
    assert (run / "exclusive.txt").read_text(encoding="utf-8").startswith("OK | ")
    marks = phase_marks(run)
    for expected in ("idle_start", "load_p1_start", "load_p8_end", "cost_decision_c1_end", "throughput_decision_end"):
        assert expected in marks, expected
    assert not any(name.startswith(("accuracy", "full_output")) for name in marks)
    assert sorted(server_pids(run)) == ["p1", "p8"]
    assert not (workspace["work"] / "results").exists()
    assert (docker_calls(workspace) == "") is (backend == "local binary")
    # an idle machine before the idle window and before each of the six timed phases
    assert idle_probes(workspace) == 7


def test_a_guard_repetition_at_another_precision_has_no_throughput_phase(workspace):
    result, run = repeat(workspace, "guard", "g", "Q4_K_M")
    assert result.returncode == 0, result.stdout + result.stderr
    assert record_counts(run) == TIMED_GUARD_PHASES and (run / "OK").exists()
    assert sorted(server_pids(run)) == ["p1"]


def test_a_guard_repetition_takes_the_contexts_from_the_guard_config(workspace):
    configs = workspace["configs"]
    (configs / "guards" / "g.json").write_text(
        json.dumps({"name": "g", "n_predict": 8, "context": 2048, "throughput_context": 1024}), encoding="utf-8"
    )
    result, _ = repeat(workspace, "guard", "g", "Q8_0")
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [line for line in docker_calls(workspace).splitlines() if line.startswith("run -d")]
    assert [line.split(" -c ")[1].split(" --host")[0] for line in launches] == [
        "2048 --parallel 1",
        "8192 --parallel 8",
    ]


def test_a_decision_model_repetition_measures_only_the_cost_phase(workspace):
    result, run = repeat(workspace, "decision", "dm", "Q8_0", number=2)
    assert result.returncode == 0 and "MODEL-DONE dm Q8_0" in result.stdout, result.stdout + result.stderr
    assert record_counts(run) == {"cost_decision": 3} and (run / "OK").exists()
    assert (run / "exclusive.txt").read_text(encoding="utf-8").startswith("OK | ")
    launches = [line for line in docker_calls(workspace).splitlines() if line.startswith("run -d")]
    assert len(launches) == 1 and "-b 3072 -ub 3072" in launches[0] and "--parallel 1" in launches[0]
    assert sorted(server_pids(run)) == ["p1"] and not list((workspace["tmp"] / "docker-state").glob("*.pid"))
    assert idle_probes(workspace) == 2


def test_each_repetition_has_its_own_folder_and_a_finished_one_is_not_measured_again(workspace):
    first, run_one = repeat(workspace, "guard", "g", "Q4_K_M", number=1)
    launches = docker_calls(workspace).count("run -d")
    second, run_two = repeat(workspace, "guard", "g", "Q4_K_M", number=2)
    assert first.returncode == second.returncode == 0 and run_one != run_two
    assert (run_one / "OK").exists() and (run_two / "OK").exists()
    assert phase_marks(run_two)["idle_start"] > phase_marks(run_one)["end"]
    assert docker_calls(workspace).count("run -d") == 2 * launches
    again, _ = repeat(workspace, "guard", "g", "Q4_K_M", number=1)
    assert "already measured: g Q4_K_M r01" in again.stdout
    assert docker_calls(workspace).count("run -d") == 2 * launches


def test_a_repetition_with_another_process_on_the_gpu_is_refused_and_keeps_its_records(workspace):
    result, run = repeat(workspace, "guard", "g", "Q4_K_M", FAKE_PMON_OTHER="777")
    assert result.returncode == 1 and not (run / "OK").exists()
    assert "another process used the GPU" in (run / "FAILED").read_text(encoding="utf-8")
    assert record_counts(run) == TIMED_GUARD_PHASES


def test_a_decision_repetition_with_a_high_cpu_load_is_refused(workspace):
    workspace["loadavg"].write_text("5.00 4.00 3.00 6/100 1234\n", encoding="utf-8")
    result, run = repeat(workspace, "decision", "dm", "Q8_0", DTG_GPU_IDLE_ROUNDS="1")
    assert result.returncode == 1 and "MODEL-FAILED dm Q8_0" in result.stdout and not (run / "OK").exists()
    assert "CPU load 5.0 above 4.0" in (run / "FAILED").read_text(encoding="utf-8")


REPEATED = [("guard", "g", "Q4_K_M"), ("decision", "dm", "Q8_0")]


@pytest.mark.parametrize(("kind", "name", "quant"), REPEATED)
def test_a_repetition_drops_the_cache_of_the_weights_and_reads_their_digest_before_and_after(
    workspace, kind, name, quant
):
    dd = dd_log(workspace)
    result, run = repeat(workspace, kind, name, quant, DTG_EXPECTED_SHA256=WEIGHTS_SHA256)
    assert result.returncode == 0 and f"MODEL-DONE {name} {quant}" in result.stdout, result.stdout + result.stderr
    assert (run / "OK").exists() and not (run / "FAILED").exists()
    for record in ("sha256.txt", "sha256_after.txt"):
        assert (run / record).read_text(encoding="utf-8").split()[0] == WEIGHTS_SHA256
    gguf = workspace["work"] / "gguf" / name / f"{name}-{quant}.gguf"
    assert dd.read_text(encoding="utf-8").splitlines() == [f"if={gguf} iflag=nocache count=0 status=none"] * 2


@pytest.mark.parametrize(("kind", "name", "quant"), REPEATED)
def test_a_repetition_with_weights_unlike_the_original_is_refused_before_measuring(workspace, kind, name, quant):
    expected = "f" * 64
    result, run = repeat(workspace, kind, name, quant, DTG_EXPECTED_SHA256=expected)
    assert result.returncode == 1 and f"MODEL-FAILED {name} {quant}" in result.stdout
    assert not (run / "OK").exists()
    reason = (run / "FAILED").read_text(encoding="utf-8")
    assert "before measuring" in reason and f"expected {expected}, read {WEIGHTS_SHA256}" in reason
    assert (run / "sha256.txt").read_text(encoding="utf-8").split()[0] == WEIGHTS_SHA256
    assert not list(run.glob("*.jsonl")) and not (run / "phases.csv").exists()
    assert docker_calls(workspace) == "" and idle_probes(workspace) == 0


@pytest.mark.parametrize(("kind", "name", "quant"), REPEATED)
def test_a_repetition_whose_weights_change_during_the_phases_is_refused_without_an_ok(workspace, kind, name, quant):
    weights = workspace["work"] / "gguf" / name / f"{name}-{quant}.gguf"
    workspace["env"]["DTG"] = str(altering_dtguards(workspace, weights, workspace["env"]["DTG"]))
    result, run = repeat(workspace, kind, name, quant, DTG_EXPECTED_SHA256=WEIGHTS_SHA256)
    assert result.returncode == 1 and f"MODEL-FAILED {name} {quant}" in result.stdout
    assert not (run / "OK").exists()
    changed = hashlib.sha256(b"weightsx").hexdigest()
    reason = (run / "FAILED").read_text(encoding="utf-8")
    assert "after the phases" in reason and f"expected {WEIGHTS_SHA256}, read {changed}" in reason
    assert (run / "sha256.txt").read_text(encoding="utf-8").split()[0] == WEIGHTS_SHA256
    assert (run / "sha256_after.txt").read_text(encoding="utf-8").split()[0] == changed
    assert record_counts(run)  # the phases ran, so the records stay with the refusal


def test_a_repetition_without_an_expected_digest_only_records_them(workspace):
    weights = workspace["work"] / "gguf" / "g" / "g-Q4_K_M.gguf"
    workspace["env"]["DTG"] = str(altering_dtguards(workspace, weights, workspace["env"]["DTG"]))
    result, run = repeat(workspace, "guard", "g", "Q4_K_M")
    assert result.returncode == 0 and (run / "OK").exists() and not (run / "FAILED").exists()
    assert (run / "sha256.txt").read_text(encoding="utf-8").split()[0] == WEIGHTS_SHA256
    assert (run / "sha256_after.txt").read_text(encoding="utf-8").split()[0] != WEIGHTS_SHA256


def test_a_repetition_needs_a_kind_and_a_number(workspace):
    result, _ = repeat(workspace, "model", "g", "Q8_0")
    assert result.returncode == 2 and "usage:" in result.stderr
    result, _ = repeat(workspace, "guard", "g", "Q8_0", DTG_REPETITION="x")
    assert result.returncode == 2 and "usage:" in result.stderr


def write_original_record(work, name, quants, sha256=WEIGHTS_SHA256):
    """gguf/<name>.json as `dtguards convert` writes it for the original measurement of a guard."""
    files = {quant: {"file": f"{name}-{quant}.gguf", "bytes": 7, "sha256": sha256} for quant in quants}
    record = {"name": name, "repo": "org/g", "revision": "0" * 40, "seconds": 1, "files": files}
    (work / "gguf" / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def run_repetitions(workspace, kind, reps, queue_text, **env):
    """Run scripts/run_timing_repetitions.sh over a queue written from queue_text, on the fake conversion."""
    tmp, queue = workspace["tmp"], workspace["configs"] / f"{kind}.tsv"
    queue.write_text(queue_text, encoding="utf-8")
    workspace["env"].update(
        {
            "DTG": f"{sys.executable} {TESTS / 'fake_dtguards.py'}",
            "DTG_CONVERT_PYTHON": "/wrapper/python.sh",
            "DTG_LLAMA_SERVER": workspace["llama_server"],
            "DTG_REPEAT_RETRY_SECONDS": "0",
            "FAKE_CONVERT_LOG": str(tmp / "convert.log"),
            "FAKE_DOWNLOAD_LOG": str(tmp / "download.log"),
            **env,
        }
    )
    return run_script(workspace, SCRIPTS / "run_timing_repetitions.sh", kind, reps, queue)


def logged_calls(workspace, name):
    log = workspace["tmp"] / name
    return [json.loads(line)["argv"] for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def test_the_repetition_queue_rebuilds_the_weights_checks_them_and_alternates_the_precisions(workspace):
    work = workspace["work"]
    write_original_record(work, "g", ("Q8_0", "Q4_K_M"))
    result = run_repetitions(workspace, "guard", 2, "g\torg/g\t" + "0" * 40 + "\tQ8_0,Q4_K_M\n")
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    assert "sha256 equal to the original: g Q8_0" in out and "sha256 equal to the original: g Q4_K_M" in out
    assert "REPETITIONS-DONE g Q8_0=2/2 Q4_K_M=2/2" in out and out.rstrip().endswith("QUEUE-DONE")
    runs = {
        (quant, number): work / "repetitions" / "g" / quant / f"r{number:02d}"
        for quant in ("Q8_0", "Q4_K_M")
        for number in (1, 2)
    }
    assert all((run / "OK").exists() for run in runs.values())
    started = sorted((phase_marks(run)["idle_start"], key) for key, run in runs.items())
    assert [key for _, key in started] == [("Q8_0", 1), ("Q4_K_M", 1), ("Q8_0", 2), ("Q4_K_M", 2)]
    (call,) = logged_calls(workspace, "convert.log")
    assert call[3] == str(work / "gguf-repeat" / "g") and call[4:] == ["--quants", "Q8_0,Q4_K_M", "--drop-bf16"]
    assert not list((work / "gguf-repeat").rglob("*.gguf")) and (work / "gguf" / "g.json").exists()
    assert not list((work / "repetitions-refused").iterdir())
    again = run_script(
        workspace, SCRIPTS / "run_timing_repetitions.sh", "guard", "2", workspace["configs"] / "guard.tsv"
    )
    assert "already measured: g" in again.stdout and len(logged_calls(workspace, "convert.log")) == 1


@pytest.mark.parametrize("original", ["f" * 64, None])
def test_weights_that_differ_from_the_original_or_have_none_to_compare_with_are_not_measured(workspace, original):
    work = workspace["work"]
    if original:
        write_original_record(work, "g", ("Q8_0",), sha256=original)
    result = run_repetitions(workspace, "guard", 1, "g\torg/g\t" + "0" * 40 + "\tQ8_0\n")
    assert result.returncode == 0, result.stdout + result.stderr
    expected = f"SHA256-DIFFERENT g Q8_0: original {original or 'unknown'}, now {WEIGHTS_SHA256}"
    assert expected in result.stdout and "REPETITIONS-DONE" not in result.stdout
    assert not (work / "repetitions" / "g").exists() and not list((work / "gguf-repeat").rglob("*.gguf"))


def test_the_queue_drops_the_cache_of_the_weights_before_comparing_them_with_the_original(workspace):
    work = workspace["work"]
    write_original_record(work, "g", ("Q8_0",), sha256="f" * 64)
    dd = dd_log(workspace)
    result = run_repetitions(workspace, "guard", 1, "g\torg/g\t" + "0" * 40 + "\tQ8_0\n")
    assert result.returncode == 0 and "SHA256-DIFFERENT g Q8_0" in result.stdout, result.stdout + result.stderr
    weights = work / "gguf-repeat" / "g" / "g-Q8_0.gguf"
    assert dd.read_text(encoding="utf-8").splitlines() == [f"if={weights} iflag=nocache count=0 status=none"]


def test_a_refused_repetition_is_moved_aside_and_measured_again_in_a_new_folder(workspace):
    work = workspace["work"]
    write_original_record(work, "g", ("Q4_K_M",))
    other = workspace["tmp"] / "other-process-on-the-gpu"
    other.write_text("", encoding="utf-8")
    first_failure = work / "repetitions" / "g" / "Q4_K_M" / "r01" / "FAILED"

    def lift_the_other_process_after_the_first_refusal():
        deadline = time.time() + 60
        while time.time() < deadline and not first_failure.exists():
            time.sleep(0.05)
        other.unlink()

    lifter = threading.Thread(target=lift_the_other_process_after_the_first_refusal)
    lifter.start()
    result = run_repetitions(
        workspace,
        "guard",
        1,
        "g\torg/g\t" + "0" * 40 + "\tQ4_K_M\n",
        FAKE_PMON_OTHER="777",
        FAKE_PMON_OTHER_FLAG=str(other),
        DTG_REPEAT_RETRY_SECONDS="2",
    )
    lifter.join()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "attempt 1" in result.stdout and "refused: " in result.stdout and "attempt 2" in result.stdout
    assert "REPETITIONS-DONE g Q4_K_M=1/1" in result.stdout
    (refused,) = (work / "repetitions-refused").iterdir()
    assert (
        refused.name.startswith("g-Q4_K_M-r1-") and "another process used the GPU" in (refused / "FAILED").read_text()
    )
    final = work / "repetitions" / "g" / "Q4_K_M" / "r01"
    assert (final / "OK").exists() and not (final / "FAILED").exists()


def test_a_repetition_that_stays_refused_is_reported_as_incomplete(workspace):
    work = workspace["work"]
    write_original_record(work, "g", ("Q4_K_M",))
    result = run_repetitions(
        workspace, "guard", 1, "g\torg/g\t" + "0" * 40 + "\tQ4_K_M\n", FAKE_PMON_OTHER="777", DTG_REPEAT_ATTEMPTS="2"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REPETITIONS-INCOMPLETE g Q4_K_M=0/1" in result.stdout and "attempt 3" not in result.stdout
    assert len(list((work / "repetitions-refused").iterdir())) == 1
    assert (work / "repetitions" / "g" / "Q4_K_M" / "r01" / "FAILED").exists()


def test_the_queue_gives_every_repetition_the_original_digest_and_measures_a_refused_one_again(workspace):
    work = workspace["work"]
    write_original_record(work, "g", ("Q4_K_M",))
    weights = work / "gguf-repeat" / "g" / "g-Q4_K_M.gguf"
    altering = altering_dtguards(workspace, weights, f"{sys.executable} {TESTS / 'fake_dtguards.py'}")
    result = run_repetitions(
        workspace,
        "guard",
        1,
        "g\torg/g\t" + "0" * 40 + "\tQ4_K_M\n",
        DTG=str(altering),
        DTG_REPEAT_ATTEMPTS="2",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "attempt 1" in result.stdout and "attempt 2" in result.stdout
    assert "REPETITIONS-INCOMPLETE g Q4_K_M=0/1" in result.stdout
    # the file changed while the first attempt measured and stays changed, so the second is refused before measuring
    (first,) = (work / "repetitions-refused").iterdir()
    assert (
        "after the phases" in (first / "FAILED").read_text(encoding="utf-8") and (first / "sha256_after.txt").exists()
    )
    final = work / "repetitions" / "g" / "Q4_K_M" / "r01"
    assert "before measuring" in (final / "FAILED").read_text(encoding="utf-8")
    assert not (final / "OK").exists() and not list(final.glob("*.jsonl"))


def test_the_repetition_queue_measures_decision_models_on_the_weights_of_the_queue_folder(workspace):
    work = workspace["work"]
    (work / "gguf" / "dm").mkdir()
    weights = work / "gguf" / "dm" / "dm-Q8_0.gguf"
    weights.write_bytes(b"weights")
    original = work / "results" / "dm" / "Q8_0"
    original.mkdir(parents=True)
    (original / "sha256.txt").write_text(f"{WEIGHTS_SHA256}  {weights}\n", encoding="utf-8")
    result = run_repetitions(workspace, "decision", 2, "dm\t-\t-\tQ8_0\tdm-\n")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REPETITIONS-DONE dm Q8_0=2/2" in result.stdout
    assert all((work / "repetitions" / "dm" / "Q8_0" / f"r{n:02d}" / "OK").exists() for n in (1, 2))
    assert weights.exists() and not logged_calls(workspace, "download.log")


def test_the_repetition_queue_downloads_the_official_files_of_a_decision_model_and_deletes_them(workspace):
    work = workspace["work"]
    for quant in ("Q8_0", "Q4_K_M"):
        original = work / "results" / "dm" / quant
        original.mkdir(parents=True)
        (original / "sha256.txt").write_text(f"{WEIGHTS_SHA256}  /somewhere/dm-{quant}.gguf\n", encoding="utf-8")
    result = run_repetitions(workspace, "decision", 1, "dm\torg/dm\t" + "1" * 40 + "\tQ8_0,Q4_K_M\tdm-\n")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REPETITIONS-DONE dm Q8_0=1/1 Q4_K_M=1/1" in result.stdout
    folder = str(work / "gguf-repeat" / "dm")
    assert logged_calls(workspace, "download.log") == [
        ["org/dm", "1" * 40, folder, "dm-Q8_0.gguf"],
        ["org/dm", "1" * 40, folder, "dm-Q4_K_M.gguf"],
    ]
    assert not list((work / "gguf-repeat").rglob("*.gguf"))


@pytest.mark.parametrize(
    "arguments", [["model", "2"], ["guard", "0"], ["guard", "two"], ["guard"], ["guard", "2", "/no/such/queue.tsv"]]
)
def test_the_repetition_queue_refuses_arguments_it_cannot_use(workspace, arguments):
    result = run_script(workspace, SCRIPTS / "run_timing_repetitions.sh", *arguments)
    assert result.returncode == 2 and ("usage:" in result.stderr or "queue not found" in result.stderr)


def test_hosted_queue_runs_paid_and_free_models(workspace):
    work, configs = workspace["work"], workspace["configs"]
    router = FakeLlama().start()
    try:
        key = workspace["tmp"] / "key.txt"
        key.write_text("ROUTER_KEY=secret-value\n", encoding="utf-8")
        workspace["env"].update(DTG_ROUTER_BASE_URL=router.url, DTG_API_KEY_FILE=str(key))
        queue = configs / "decision_hosted.tsv"
        queue.write_text("paid\tvendor/paid\nfree\tvendor/free:free\n", encoding="utf-8")
        result = run_script(workspace, SCRIPTS / "run_hosted_queue.sh", queue)
    finally:
        router.stop()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "measured: paid" in result.stdout and "measured: free" in result.stdout
    paid, free = work / "results-hosted" / "paid", work / "results-hosted" / "free"
    assert record_counts(paid) == {
        "accuracy": 6,
        "cost_decision_r1": 3,
        "cost_decision_r2": 3,
        "cost_decision_r3": 3,
        "throughput_decision": 3,
    }
    assert record_counts(free) == {"accuracy": 4}
    assert (paid / "OK").exists() and (free / "OK").exists()
    assert (paid / "slug.txt").read_text(encoding="utf-8").strip() == "vendor/paid"
    assert all(
        r["cost_usd"] == 0.0001 and r["provider"] == "fake-provider" for r in read_jsonl(paid / "accuracy.jsonl")
    )
    assert "secret-value" not in result.stdout + result.stderr
    assert any(request["model"] == "vendor/free:free" for request in router.requests)


def test_hosted_queue_requires_a_key_file(workspace):
    workspace["env"].pop("DTG_API_KEY_FILE", None)
    result = run_script(workspace, SCRIPTS / "run_hosted_queue.sh", workspace["configs"] / "none.tsv")
    assert result.returncode != 0 and "DTG_API_KEY_FILE" in result.stderr


@pytest.mark.parametrize("script", sorted(p.name for p in SCRIPTS.rglob("*.sh")))
def test_scripts_parse(script):
    path = next(SCRIPTS.rglob(script))
    assert subprocess.run(["bash", "-n", str(path)], capture_output=True, check=False).returncode == 0
