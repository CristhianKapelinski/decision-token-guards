import time
from pathlib import Path

import pytest

from dtguards.check import MARKER_FAILED, MARKER_OK
from dtguards.cli import main
from dtguards.config import MAX_CPU_LOAD, Settings
from dtguards.exclusive import REPORT_FILE, check_exclusive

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


def busy(second: float, windows=WINDOWS) -> bool:
    """Whether the server is working at ``second``: inside a timed phase long enough to measure something."""
    return any(name != "idle" and end - start >= 2 and start <= second <= end for name, (start, end) in windows.items())


def write_run(
    folder: Path,
    *,
    windows=WINDOWS,
    foreign=(),
    server_lines=True,
    loads=None,
    pids=f"p1 {SERVER}\n",
    pmon_range=(0, RUN_SECONDS),
    load_range=(0, RUN_SECONDS),
) -> Path:
    """A run folder with a clean history, plus ``foreign`` (second, pid, sm) pmon lines and ``loads`` {second: load}."""
    folder.mkdir(parents=True, exist_ok=True)
    marks = []
    for name, (start, end) in windows.items():
        marks += [f"{name}_start,{START + start + 0.5}", f"{name}_end,{START + end + 0.5}"]
    (folder / "phases.csv").write_text("load_p1_start,1.0\n" + "\n".join(marks) + "\nend,2.0\n", encoding="utf-8")
    lines = ["#Date       Time        gpu   pid   type     sm    mem    enc    dec    jpg    ofa   command"]
    for second in range(*pmon_range):
        if server_lines:
            lines.append(pmon_line(second, SERVER, "35" if busy(second, windows) else "0"))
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


def test_a_run_that_was_alone_on_the_machine_passes(tmp_path):
    result = check_exclusive(write_run(tmp_path))
    assert result.ok, result.problems
    assert result.lines == [
        "3 windows, no other process with sm above zero on the GPU, our server seen working, highest CPU load 0.4"
    ]


def test_another_process_on_the_gpu_in_the_idle_window_refuses_the_run(tmp_path):
    run = write_run(tmp_path, foreign=[(20, OTHER, 12)])
    assert check_exclusive(run).problems == [f"idle: another process used the GPU (pid, sm%): [({OTHER}, 12)]"]


def test_another_process_on_the_gpu_in_a_timed_phase_names_the_phase(tmp_path):
    run = write_run(tmp_path, foreign=[(95, OTHER, 3)])
    assert check_exclusive(run).problems == [
        f"throughput_decision: another process used the GPU (pid, sm%): [({OTHER}, 3)]"
    ]


def test_a_process_between_the_windows_or_one_that_only_holds_memory_does_not_refuse(tmp_path):
    between = [(second, OTHER + 1, 40) for second in (2, 3, 34, 35, 36, 115, 116)]
    assert check_exclusive(write_run(tmp_path, foreign=holding_memory() + between)).ok


def test_a_process_with_a_dash_for_its_utilization_does_not_refuse(tmp_path):
    run = write_run(tmp_path)
    with open(run / "pmon.txt", "a", encoding="utf-8") as handle:
        handle.write(pmon_line(50, OTHER, "-") + "\n")
    assert check_exclusive(run).ok


def test_a_gpu_log_that_never_shows_our_server_is_blind(tmp_path):
    result = check_exclusive(write_run(tmp_path, server_lines=False, foreign=holding_memory()))
    assert result.problems == [
        f"cost_decision_c0: the GPU log did not see our server working (pids [{SERVER}])",
        f"throughput_decision: the GPU log did not see our server working (pids [{SERVER}])",
    ]


def test_a_blind_log_is_caught_when_every_timed_phase_is_too_short_to_show_the_server(tmp_path):
    short = {"idle": (10, 30), "cost_decision_c0": (40, 41), "cost_decision_c1": (50, 51)}
    result = check_exclusive(write_run(tmp_path, windows=short, server_lines=False, foreign=holding_memory()))
    assert result.problems == [f"the GPU log never saw our server working in a timed phase (pids [{SERVER}])"]


def test_a_short_phase_that_resumed_a_finished_file_is_not_asked_to_show_the_server(tmp_path):
    windows = {**WINDOWS, "cost_decision_c1": (112, 112.2)}
    run = write_run(tmp_path, windows=windows)
    # the server worked in the other phases and idled in the short one
    assert check_exclusive(run).ok


def test_a_pmon_log_that_misses_a_window_or_a_server_pid_refuses_the_run(tmp_path):
    late_start = write_run(tmp_path / "late", pmon_range=(60, RUN_SECONDS))
    problems = check_exclusive(late_start).problems
    assert any(p.startswith("idle: pmon.txt does not cover the window") for p in problems)
    no_pids = write_run(tmp_path / "pids", pids="p1 0\n")
    assert check_exclusive(no_pids).problems == ["no server pid in server_pids.txt"]
    empty = write_run(tmp_path / "empty")
    (empty / "pmon.txt").write_text("#Date Time gpu pid type sm\n", encoding="utf-8")
    assert check_exclusive(empty).problems == ["pmon.txt has no process line: the GPU log is blind"]


def test_cpu_load_above_the_limit_in_a_window_refuses_the_run_and_names_the_busiest_process(tmp_path):
    run = write_run(tmp_path, loads={50: 5.5})
    (problem,) = check_exclusive(run).problems
    assert problem == "cost_decision_c0: CPU load 5.5 above 4.0; busiest process: 4242 31.0 llama-server"


def test_the_load_limit_is_inclusive_and_can_be_changed(tmp_path):
    run = write_run(tmp_path, loads={50: MAX_CPU_LOAD})
    assert check_exclusive(run).ok
    assert not check_exclusive(run, max_load=MAX_CPU_LOAD - 1).ok
    assert Settings.from_env({"DTG_CPU_MAX_LOAD": "6"}).max_cpu_load == 6.0
    assert Settings.from_env({}).max_cpu_load == MAX_CPU_LOAD


def test_load_outside_every_window_does_not_refuse_the_run(tmp_path):
    # before the idle window (starts at 10) and after the last phase (ends at 110), farther than the slack
    assert check_exclusive(write_run(tmp_path, loads={0: 9.0, 120: 9.0}, load_range=(0, 125))).ok


def test_a_load_log_that_is_missing_or_does_not_cover_a_window_refuses_the_run(tmp_path):
    uncovered = write_run(tmp_path / "short", load_range=(0, 100))
    assert check_exclusive(uncovered).problems == [
        "throughput_decision: load.txt does not cover the window",
    ]
    missing = write_run(tmp_path / "missing")
    (missing / "load.txt").unlink()
    assert check_exclusive(missing).problems == ["load.txt has no sample: the CPU load was not recorded"]


def test_every_start_and_end_pair_is_judged_in_a_resumed_run(tmp_path):
    run = write_run(tmp_path, foreign=[(55, OTHER, 20)])
    # a later session found the phase finished and marked an instant window on a quiet GPU
    with open(run / "phases.csv", "a", encoding="utf-8") as handle:
        handle.write(f"cost_decision_c0_start,{START + 115}.0\ncost_decision_c0_end,{START + 115}.1\n")
    problems = check_exclusive(run).problems
    assert problems == [f"cost_decision_c0: another process used the GPU (pid, sm%): [({OTHER}, 20)]"]


def test_marks_without_a_partner_are_reported(tmp_path):
    run = write_run(tmp_path)
    with open(run / "phases.csv", "a", encoding="utf-8") as handle:
        handle.write(f"cost_decision_c1_start,{START + 112}.0\n")
    assert check_exclusive(run).problems == ["cost_decision_c1: no end mark in phases.csv"]
    (run / "phases.csv").write_text("load_p1_start,1.0\naccuracy_start,2.0\naccuracy_end,3.0\n", encoding="utf-8")
    assert check_exclusive(run).problems == ["no idle window or timed phase in phases.csv"]
    (run / "phases.csv").unlink()
    assert check_exclusive(run).problems == ["phases.csv missing"]


def test_the_command_writes_the_report_and_replaces_the_marker_of_a_refused_run(tmp_path, capsys):
    run = write_run(tmp_path, foreign=[(20, OTHER, 12)])
    (run / MARKER_OK).write_text("accuracy: 6 records of 6\n", encoding="utf-8")
    assert main(["exclusive", str(run)]) == 1
    assert capsys.readouterr().out.startswith("FAILED | idle: another process used the GPU")
    assert not (run / MARKER_OK).exists() and "another process used the GPU" in (run / MARKER_FAILED).read_text()
    assert (run / REPORT_FILE).read_text().startswith("FAILED | idle")


def test_the_command_leaves_the_marker_of_a_clean_run_alone(tmp_path, capsys):
    run = write_run(tmp_path)
    (run / MARKER_OK).write_text("accuracy: 6 records of 6\n", encoding="utf-8")
    assert main(["exclusive", str(run)]) == 0
    assert capsys.readouterr().out.startswith("OK | 3 windows")
    assert (run / MARKER_OK).read_text() == "accuracy: 6 records of 6\n" and not (run / MARKER_FAILED).exists()
    assert (run / REPORT_FILE).read_text().startswith("OK | 3 windows")


@pytest.mark.parametrize("name", ["accuracy", "full_output_late", "load_p4"])
def test_phases_that_are_not_timed_are_not_judged(tmp_path, name):
    run = write_run(tmp_path, foreign=[(125, OTHER, 90)], windows={**WINDOWS, name: (115, 124)})
    assert check_exclusive(run).ok
