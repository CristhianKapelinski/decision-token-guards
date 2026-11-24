"""Command line entry point: ``dtguards <command>``.

Every command reads its defaults from the ``DTG_*`` environment (see :mod:`dtguards.config`). Imports are
done per command so that the download and conversion commands, which only need the standard library, also run
inside the llama.cpp conversion image.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from dtguards import __version__
from dtguards.config import Settings

DEFAULT_WARMUP = 5
Handler = Callable[[argparse.Namespace, Settings], int]


def _guard_run(args: argparse.Namespace, settings: Settings) -> int:
    import json

    from dtguards.guard_client import run_guard

    config = json.loads(args.config.read_text(encoding="utf-8"))
    run_guard(
        config=config,
        prompts_path=args.prompts,
        out_path=args.out,
        mode=args.mode,
        concurrency=args.concurrency,
        url=args.url,
        phase=args.phase,
        phases_file=args.phases_file,
        warmup=args.warmup,
        cache=args.cache,
        settings=settings,
    )
    return 0


def _decision_run(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.decision_client import run_decision

    run_decision(
        model=args.model,
        items_path=args.items,
        out_path=args.out,
        concurrency=args.concurrency,
        url=args.url,
        phase=args.phase,
        phases_file=args.phases_file,
        warmup=args.warmup,
        settings=settings,
    )
    return 0


def _decision_reclassify(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.decision_client import reclassify_blocked

    for path, count in reclassify_blocked(args.files).items():
        print(f"{path}: {count} records became refusals")
    return 0


def _check(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.check import check_run, write_marker

    phases = {}
    for pair in args.phases:
        phase, separator, path = pair.partition("=")
        if not separator:
            raise ValueError(f"expected PHASE=INPUT_JSONL, got {pair!r}")
        phases[phase] = Path(path)
    result = check_run(
        args.folder,
        phases,
        max_error_rate=settings.max_error_rate,
        min_label_mass=settings.min_label_mass,
        max_low_mass_rate=settings.max_low_mass_rate,
        max_low_mass_rate_justified=settings.max_low_mass_rate_justified,
    )
    write_marker(args.folder, result)
    print(result.summary())
    return 0 if result.ok else 1


def _exclusive(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.check import write_marker
    from dtguards.exclusive import REPORT_FILE, check_exclusive

    result = check_exclusive(args.folder, max_load=settings.max_cpu_load)
    (args.folder / REPORT_FILE).write_text(result.summary() + "\n", encoding="utf-8")
    print(result.summary())
    if not result.ok:
        result.lines.append(
            "the timed records were measured on a busy machine: move this folder aside and measure again"
        )
        write_marker(args.folder, result)
    return 0 if result.ok else 1


def _download(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.hub import DATASETS, MODELS, download

    download(
        args.repo,
        args.revision,
        args.dest,
        args.patterns or None,
        repo_type=DATASETS if args.dataset else MODELS,
        settings=settings,
    )
    return 0


def _convert(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.convert import convert_model, parse_quants

    convert_model(
        args.name,
        args.repo,
        args.revision,
        args.out_dir,
        parse_quants(args.quants),
        keep_bf16=not args.drop_bf16,
        settings=settings,
    )
    return 0


def _datasets_build(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.datasets import build

    build(args.out_dir, settings)
    return 0


def _datasets_late(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.datasets import late_items

    print(f"{late_items(args.base, args.new, args.out)} late items")
    return 0


def _sample_items(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.sampling import write_sample

    print(f"{write_sample(args.items, args.n, args.out)} items in the sample ({args.n} per dataset)")
    return 0


def _sample_full_output(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.sampling import resample_full_output

    resample_full_output(args.prompts_dir, args.n, args.names or None)
    return 0


def _templates_fetch(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.queues import load_guards
    from dtguards.templates import fetch_templates

    fetch_templates(load_guards(args.queue), args.out_dir, settings)
    return 0


def _prompts_build(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.prompts import build_prompts

    build_prompts(args.items, args.templates_dir, args.out_dir, args.names.split(","), settings)
    return 0


def _quota(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.decision_client import load_api_key
    from dtguards.router import free_quota_remaining

    print(free_quota_remaining(load_api_key(settings.api_key_file), base_url=settings.router_base_url))
    return 0


def _summary(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.summary import summarize_run

    print("\n".join(summarize_run(args.folder)))
    return 0


def _schema_convert(args: argparse.Namespace, settings: Settings) -> int:
    from dtguards.schema import convert_path

    print(f"{convert_path(args.source, args.target)} written to {args.target}")
    return 0


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, required=True, help="result file (JSON Lines); resumed when it exists")
    parser.add_argument("--concurrency", type=int, required=True, help="requests in flight")
    parser.add_argument("--url", required=True, help="server base URL or endpoint")
    parser.add_argument("--phase", required=True, help="phase name used in the progress lines and phase table")
    parser.add_argument("--phases-file", type=Path, help="CSV that receives <phase>_start and <phase>_end times")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP, help="unrecorded warm-up calls")


def build_parser() -> argparse.ArgumentParser:
    """The ``dtguards`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="dtguards",
        description="Measure LLM safety guards by reading the decision token instead of generating the verdict.",
    )
    parser.add_argument("--version", action="version", version=f"dtguards {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def command(name: str, help_text: str, handler: Handler | None, parent=commands) -> argparse.ArgumentParser:
        sub = parent.add_parser(name, help=help_text, description=help_text)
        if handler is not None:
            sub.set_defaults(handler=handler)
        return sub

    sub = command("download", "download Hub files at a pinned revision, with digest checks", _download)
    sub.add_argument("repo")
    sub.add_argument("revision", help="commit hash")
    sub.add_argument("dest", type=Path)
    sub.add_argument("patterns", nargs="*", help="fnmatch patterns (default: weights, tokenizer and configs)")
    sub.add_argument("--dataset", action="store_true", help="the repository is a dataset")

    sub = command("convert", "download official weights, convert to GGUF and quantize", _convert)
    sub.add_argument("name")
    sub.add_argument("repo")
    sub.add_argument("revision", help="commit hash")
    sub.add_argument("out_dir", type=Path)
    sub.add_argument(
        "--quants", default="Q8_0,Q4_K_M", help="comma-separated llama-quantize types, or - for the BF16 file only"
    )
    sub.add_argument("--drop-bf16", action="store_true", help="delete the BF16 GGUF after quantizing")

    sub = command("datasets", "dataset tools", None)
    datasets = sub.add_subparsers(dest="datasets_command", required=True, metavar="subcommand")
    leaf = command("build", "build items.jsonl, cost.jsonl and sources.json", _datasets_build, datasets)
    leaf.add_argument("out_dir", type=Path)
    leaf = command("late", "items of NEW whose id is not in BASE", _datasets_late, datasets)
    leaf.add_argument("base", type=Path)
    leaf.add_argument("new", type=Path)
    leaf.add_argument("out", type=Path)

    sub = command("sample", "fixed samples chosen by item-id hash", None)
    samples = sub.add_subparsers(dest="sample_command", required=True, metavar="subcommand")
    leaf = command("items", "up to N items per dataset of an items file", _sample_items, samples)
    leaf.add_argument("items", type=Path)
    leaf.add_argument("n", type=int)
    leaf.add_argument("out", type=Path)
    leaf = command(
        "full-output", "rewrite the full-output sample of each guard's prompts", _sample_full_output, samples
    )
    leaf.add_argument("prompts_dir", type=Path)
    leaf.add_argument("n", type=int)
    leaf.add_argument("names", nargs="*", help="guards (default: all in the folder)")

    sub = command("templates", "chat-template tools", None)
    templates = sub.add_subparsers(dest="templates_command", required=True, metavar="subcommand")
    leaf = command("fetch", "fetch the pinned chat template of every guard of a queue", _templates_fetch, templates)
    leaf.add_argument("queue", type=Path, help="guards.tsv")
    leaf.add_argument("out_dir", type=Path)

    sub = command("prompts", "prompt tools", None)
    prompts = sub.add_subparsers(dest="prompts_command", required=True, metavar="subcommand")
    leaf = command("build", "render the official prompts and read steps of each guard", _prompts_build, prompts)
    leaf.add_argument("items", type=Path)
    leaf.add_argument("templates_dir", type=Path)
    leaf.add_argument("out_dir", type=Path)
    leaf.add_argument("names", help="comma-separated guard names")

    sub = command("guard", "measure a guard served by llama-server", None)
    guard = sub.add_subparsers(dest="guard_command", required=True, metavar="subcommand")
    leaf = command("run", "run one phase", _guard_run, guard)
    leaf.add_argument("--config", type=Path, required=True, help="configs/guards/<name>.json")
    leaf.add_argument("--prompts", type=Path, required=True, help="prompts file built by `prompts build`")
    leaf.add_argument("--mode", choices=("decision", "full_output"), required=True)
    leaf.add_argument("--cache", action="store_true", help="reuse the cached prompt prefix on the server")
    _add_run_options(leaf)

    sub = command("decision", "measure decision models (local or hosted)", None)
    decision = sub.add_subparsers(dest="decision_command", required=True, metavar="subcommand")
    leaf = command("run", "run one phase", _decision_run, decision)
    leaf.add_argument("--model", required=True, help="model name or hosted slug")
    leaf.add_argument("--items", type=Path, required=True, help="items.jsonl, cost.jsonl or a sample")
    _add_run_options(leaf)
    leaf = command(
        "reclassify", "turn provider blocks recorded as errors into refusals", _decision_reclassify, decision
    )
    leaf.add_argument("files", nargs="+", type=Path)

    sub = command("check", "decide whether a measured run counts as done (writes OK or FAILED)", _check)
    sub.add_argument("folder", type=Path)
    sub.add_argument("phases", nargs="+", metavar="PHASE=INPUT_JSONL")

    sub = command(
        "exclusive",
        "refuse a run (writes FAILED) in which another process used the GPU or the CPU load was high in a timed window",
        _exclusive,
    )
    sub.add_argument("folder", type=Path)

    command("quota", "free-model calls left today on the router", _quota)

    sub = command("summary", "summarize a measured run folder", _summary)
    sub.add_argument("folder", type=Path)

    sub = command("schema", "import results written with the earlier key names", None)
    schema = sub.add_subparsers(dest="schema_command", required=True, metavar="subcommand")
    leaf = command("convert", "convert a result file or a whole run folder", _schema_convert, schema)
    leaf.add_argument("source", type=Path)
    leaf.add_argument("target", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns the process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s", stream=sys.stdout, force=True
    )
    try:
        return args.handler(args, Settings.from_env())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
