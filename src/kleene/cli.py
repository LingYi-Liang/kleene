"""Command-line interface for verifying and inspecting Kleene JSONL traces."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from importlib.machinery import PathFinder
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from kleene.comparison import compare_runs, format_comparison
from kleene.continuity import verify_resume
from kleene.diagnostics import _wording, diagnose, format_diagnosis, format_verification
from kleene.doctor import CAPABILITIES, doctor, format_checks
from kleene.generate import generate_test
from kleene.language import LANGUAGES, resolve_language
from kleene.live import LiveAlerts
from kleene.otel import from_spans
from kleene.probes import exercise
from kleene.repro import export_repro
from kleene.schema import CoverageGap, EvidenceBundle, Verdict, append_line, iter_jsonl, read_jsonl
from kleene.sdk import PROVIDERS, project_request
from kleene.verifier import KleeneVerifier
from kleene.watch import watch_trace

EXIT_CODES = {
    Verdict.PASS: 0,
    Verdict.FAIL: 1,
    Verdict.UNKNOWN: 2,
}
_DEERFLOW_MODES = ("--print", "--json", "--cli", "--tui")
_DEERFLOW_USAGE = "kleene deerflow (--print | --json | --cli | --tui) [DeerFlow options] [message]"
_DEERFLOW_WORKER = "deerflow_extension_kleene.embedded"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kleene",
        description="Verify cross-stage tool-call and context consistency of AI agent traces.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "deerflow",
        usage=_DEERFLOW_USAGE,
        help="Run DeerFlow with Kleene in a dedicated process.",
        description="Choose a single DeerFlow mode first. The host owns stdin, stdout and the exit code.",
        epilog="Use the DeerFlow environment with deerflow-extension-kleene 0.2 installed and enabled in config.yaml.",
    )

    verify_cmd = sub.add_parser("verify", help="Verify a kleene.v1 JSONL trace file.")
    verify_cmd.add_argument("trace", help="Path to a kleene.v1 JSONL trace file.")

    inspect_cmd = sub.add_parser("inspect", help="Print a structural summary of a trace file.")
    inspect_cmd.add_argument("trace", help="Path to a kleene.v1 JSONL trace file.")
    explain = sub.add_parser("diagnose", help="Locate the first confirmed discrepancy in a trace or directory.")
    explain.add_argument("trace", type=Path, help="One JSONL file or a directory of independent traces")
    explain.add_argument("--latest", action="store_true", help="Read only the most recently modified trace")
    diff = sub.add_parser("diff", help="Compare two independently verified runs in capture order.")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    for command in (diff, verify_cmd, explain):
        command.add_argument(
            "--require-sdk", action="store_true", help="Require a serialized SDK observation for every model request"
        )
    sdk = sub.add_parser("sdk-check", help="Compare a local, serialized SDK request with one framework request.")
    sdk.add_argument("trace", type=Path)
    sdk.add_argument("body", type=Path, help="Local JSON body. Only tool metadata and digests are used.")
    sdk.add_argument("--request", type=int, required=True, help="One-based request index")
    sdk.add_argument("--provider", choices=PROVIDERS, required=True)
    export = sub.add_parser("export", help="Prepare an offline, relabeled replay ZIP. Never uploads.")
    export.add_argument("trace", type=Path)
    export.add_argument("--before", type=Path, help="Optional baseline to anonymize together")
    export.add_argument("-o", "--output", type=Path, default=Path("kleene-repro.zip"))
    export.add_argument("--preview", action="store_true", help="Show what would be included without creating a ZIP")
    export.add_argument("--include-usage", action="store_true", help="Keep reported token counts (omitted by default)")
    watch = sub.add_parser("watch", help="Read local alert events. Use --follow to wait for new complete lines.")
    watch.add_argument("trace", type=Path)
    watch.add_argument("--follow", action="store_true")
    watch.add_argument("--idle-timeout", type=float, help="Stop following after this many idle seconds")
    watch.add_argument("--repeat", type=int, default=3)
    watch.add_argument("--attempts", type=int, default=3)
    watch.add_argument("--input-budget", type=int)
    resume = sub.add_parser(
        "resume", help="Compare independent save and restore witnesses. Does not execute the agent."
    )
    resume.add_argument("saved", type=Path)
    resume.add_argument("restored", type=Path)
    health = sub.add_parser("doctor", help="Test the verifier and inspect actual observation coverage separately.")
    health.add_argument("--baseline", type=Path)
    health.add_argument("--require", choices=CAPABILITIES, action="append", default=[])
    inject = sub.add_parser("exercise", help="Run seeded offline controls or mutate copies of a passing trace.")
    inject.add_argument("--seed", type=int, default=0)
    inject.add_argument("--rounds", type=int, default=1)
    for cmd in (health, inject):
        cmd.add_argument("trace", type=Path, nargs="?")
    generate = sub.add_parser("reproduce", help="Create local pytest checks from a confirmed discrepancy.")
    generate.add_argument("trace", type=Path)
    generate.add_argument("--generate-test", action="store_true", help=argparse.SUPPRESS)
    generate.add_argument("--control", type=Path, help="Optional known-good trace for this case")
    generate.add_argument("-o", "--output", type=Path, default=Path("kleene-regression"))
    generate.add_argument("--require-candidate", action="store_true", help="Fail pytest if KLEENE_CANDIDATE is unset")
    generate.add_argument("--preview", action="store_true")
    otel = sub.add_parser("otel-import", help="Read local OTLP JSON or finished SDK spans.")
    otel.add_argument("source", type=Path)
    otel.add_argument("--output", "-o", type=Path)
    otel.add_argument("--trace-id")
    otel.add_argument("--span-id")

    reports = (verify_cmd, explain, diff, sdk, watch, resume, health, inject, generate, otel)
    for cmd in reports:
        cmd.add_argument("--format", choices=("text", "json"), default="text", help="Output format (default: text).")
    for cmd in (*reports, export):
        cmd.add_argument(
            "--lang",
            choices=LANGUAGES,
            default="auto",
            help="Report language. Auto uses the host time zone and language preferences.",
        )
    return parser


def _deerflow(argv: Sequence[str]) -> int:
    # Leave flag values, piped input and literal words after -- to the host.
    options = []
    for arg in argv:
        if arg == "--":
            break
        if arg in ("-h", "--help"):
            build_parser().parse_args(["deerflow", "--help"])
        if arg.startswith("--"):
            options.append(arg.partition("=")[0])
    # DeerFlow accepts abbreviated flags and otherwise selects a mode from the
    # terminal. Never allow an implicit mode or a management subcommand here.
    modes = [opt for opt in options if any(mode.startswith(opt) for mode in _DEERFLOW_MODES)]
    if (
        not argv
        or argv[0] not in _DEERFLOW_MODES
        or modes != [argv[0]]
        or (argv[0] != "--tui" and any("--tui-transparent".startswith(opt) for opt in options))
    ):
        print(_DEERFLOW_USAGE, file=sys.stderr)
        return 2

    # Resolving a dotted name using find_spec directly imports its parent.
    # Only the child may initialize an adapter or import the optional host.
    try:
        adapter = find_spec("deerflow_extension_kleene")
        if (
            not adapter
            or not adapter.submodule_search_locations
            or not PathFinder.find_spec(_DEERFLOW_WORKER, adapter.submodule_search_locations)
            or not find_spec("deerflow")
            or not find_spec("deerflow_extension_api")
        ):
            raise ImportError
    except (ImportError, OSError, ValueError):
        print(
            "请使用 DeerFlow 的 Python 环境，安装或升级到支持独立客户端的 deerflow-extension-kleene 0.2。"
            if resolve_language() == "zh"
            else "Use DeerFlow's Python environment with deerflow-extension-kleene 0.2 including embedded support.",
            file=sys.stderr,
        )
        return 2
    try:
        result = subprocess.run([sys.executable, "-P", "-m", _DEERFLOW_WORKER, *argv], check=False)
    except KeyboardInterrupt:
        return 130
    except OSError:
        print(
            "无法启动 DeerFlow。请检查当前 Python 环境。"
            if resolve_language() == "zh"
            else "Cannot launch DeerFlow. Check the current Python environment.",
            file=sys.stderr,
        )
        return 2
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


def _watch(args) -> int:
    lang = resolve_language(args.lang)

    def send(alert):
        line = (
            json.dumps(asdict(alert), ensure_ascii=False)
            if args.format == "json"
            else (f"{alert.severity} · {alert.code} · {alert.message}")
        )
        print(line, flush=True)

    try:
        if args.idle_timeout is not None and (not math.isfinite(args.idle_timeout) or not args.follow):
            raise ValueError("Expected a finite timeout with --follow")
        alerts = LiveAlerts(args.repeat, args.attempts, args.input_budget, lang, send)
        return watch_trace(args.trace, alerts, follow=args.follow, idle_timeout=args.idle_timeout)
    except (ValueError, OSError):
        print(
            json.dumps({"code": "WATCH_INCOMPLETE"})
            if args.format == "json"
            else (
                "无法完整读取单次运行。请检查轨迹和提醒阈值。"
                if lang == "zh"
                else "Cannot monitor this run. Check the trace and alert limits."
            )
        )
        return 2
    except KeyboardInterrupt:
        return 130


def _read(path: Path, *, require_sdk: bool = False) -> EvidenceBundle:
    bundle = EvidenceBundle()
    try:
        # Decode one line at a time so a torn UTF-8 tail does not discard
        # earlier, complete observations. Never join records across a bad line.
        with path.open("rb") as stream:
            for line in stream:
                if line.strip():
                    append_line(bundle, line.decode("utf-8-sig"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        # Never echo the broken JSON line, which may contain private content.
        bundle.coverage_gaps.append(CoverageGap("UNREADABLE_TRACE", "Cannot read a complete trace."))
    if require_sdk:
        for observed in bundle.walk():
            observed.mounted_stages.add("sdk_request")
    return bundle


def _diagnose(args: argparse.Namespace) -> int:
    lang = resolve_language(args.lang)
    path = args.trace
    batch = path.is_dir() and not args.latest
    try:
        paths = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        if args.latest and paths:
            paths = [max(paths, key=lambda item: (item.stat().st_mtime_ns, item.name))]
    except OSError:
        paths = []
    reports = []
    for item in paths or [path]:
        reports.append(dict(file=item.name, **diagnose(_read(item, require_sdk=args.require_sdk), lang=lang)))
    order = ["FAIL", "UNKNOWN", "PASS"]
    reports.sort(key=lambda r: order.index(r["verdict"]))
    status = reports[0]["verdict"]
    counts = Counter(r["verdict"] for r in reports)
    if args.format == "json":
        payload: dict[str, Any] = {"verdict": status, "counts": counts, "traces": reports} if batch else reports[0]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if batch:
            print(" · ".join(f"{v} {counts[v]}" for v in order))
        for report in reports:
            print(f"[{report['file']}] {format_diagnosis(report)}")
    return EXIT_CODES[Verdict(status)]


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "deerflow":
        return _deerflow(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "otel-import":
        try:
            text = args.source.read_text(encoding="utf-8-sig")
            try:
                spans = json.loads(text)
            except json.JSONDecodeError:
                spans = [json.loads(line) for line in text.splitlines() if line.strip()]
            imported = from_spans(spans, trace_id=args.trace_id, span_id=args.span_id)
            data = diagnose(imported, lang=args.lang)
            if args.output and not any(g.code in ("OTEL_INCOMPLETE", "OTEL_AMBIGUOUS") for g in imported.coverage_gaps):
                with args.output.open("x", encoding="utf-8") as stream:
                    for line in iter_jsonl(imported):
                        stream.write(line + "\n")
        except (OSError, ValueError, TypeError, RecursionError):
            msg = (
                "无法导入轨迹或输出文件已存在。"
                if resolve_language(args.lang) == "zh"
                else "Cannot import spans or destination exists."
            )
            print(json.dumps({"error": msg}, ensure_ascii=False) if args.format == "json" else msg)
            return 2
        print(json.dumps(data, ensure_ascii=False, indent=2) if args.format == "json" else format_diagnosis(data))
        return EXIT_CODES[Verdict(data["verdict"])]
    if args.command == "reproduce":
        zh = resolve_language(args.lang) == "zh"
        try:
            result = generate_test(
                read_jsonl(args.trace),
                args.output,
                control=read_jsonl(args.control) if args.control else None,
                preview=args.preview,
                require_candidate=args.require_candidate,
            )
        except (ValueError, OSError, TypeError):
            msg = (
                "需要确认的故障、可比的正常对照（如提供）和未占用的输出目录。"
                if zh
                else "Supply a confirmed failure, a comparable control if provided, and a new output directory."
            )
            print(json.dumps({"error": msg}, ensure_ascii=False) if args.format == "json" else msg)
            return 2
        if args.format == "json":
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(
                ("预览 · " if zh else "Preview · ") if args.preview else ("已生成 · " if zh else "Created · "),
                result["failure"]["code"],
                ", ".join(result["files"]),
            )
            print(
                "设置 KLEENE_CANDIDATE 指向同一场景的新轨迹，再运行 pytest。分享前请检查事件结构。"
                if zh
                else "Set KLEENE_CANDIDATE to a fresh trace for this case. Run pytest. Review before sharing."
            )
        return 0
    if args.command in ("doctor", "exercise"):
        observed = _read(args.trace) if args.trace else None
        if args.command == "doctor":
            if args.baseline and not args.trace:
                parser.error("--baseline needs a trace")
            result = doctor(observed, require=args.require, baseline=_read(args.baseline) if args.baseline else None)
        else:
            if not 1 <= args.rounds <= 256:
                parser.error("Expected between 1 and 256 rounds")
            result = exercise(observed, seed=args.seed, rounds=args.rounds)
        print(
            json.dumps(result, ensure_ascii=False, indent=2)
            if args.format == "json"
            else format_checks(result, resolve_language(args.lang) == "zh")
        )
        return EXIT_CODES[Verdict(result["verdict"])]
    if args.command == "watch":
        return _watch(args)
    if args.command == "resume":
        result = verify_resume(_read(args.saved), _read(args.restored))
        if args.format == "json":
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            zh = resolve_language(args.lang) == "zh"
            print(
                result["verdict"]
                + (
                    " · 仅核对恢复边界与已声明的提交回执"
                    if zh
                    else " · Restore boundary and declared commit receipts only"
                )
            )
            for f in result["findings"]:
                print(f["code"], *_wording(f["code"], zh))
        return EXIT_CODES[Verdict(result["verdict"])]

    if args.command == "diagnose":
        return _diagnose(args)
    if args.command == "export":
        lang = resolve_language(args.lang)
        try:
            result = export_repro(
                read_jsonl(args.trace),
                args.output,
                before=read_jsonl(args.before) if args.before else None,
                lang=lang,
                include_usage=args.include_usage,
                preview=args.preview,
            )
        except FileExistsError:
            print("目标已存在，请使用新的文件名。" if lang == "zh" else "Output exists. Choose a new name.")
            return 2
        except (OSError, ValueError, TypeError):
            print("无法读取、脱敏或写入复现包。" if lang == "zh" else "Could not read, redact or write the replay.")
            return 2
        print(
            ("预览" if args.preview else "本地复现包已生成")
            if lang == "zh"
            else ("Preview" if args.preview else "Local replay package created")
        )
        print(", ".join(result["files"]))
        if not args.include_usage:
            print(
                "默认省略 Token 用量。需要复查用量时可显式加 --include-usage。"
                if lang == "zh"
                else "Token counts omitted. Use --include-usage to reproduce usage analysis."
            )
        print(format_diagnosis(result["report"]))
        print(
            "仍保留事件顺序、数量和相等关系。分享前请检查。"
            if lang == "zh"
            else "Event order, counts and equality remain visible. Review before sharing."
        )
        return 0
    if args.command == "diff":
        result = compare_runs(
            _read(args.before, require_sdk=args.require_sdk),
            _read(args.after, require_sdk=args.require_sdk),
            lang=args.lang,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False) if args.format == "json" else format_comparison(result))
        return EXIT_CODES[Verdict(result["verdict"])]
    bundle = _read(Path(args.trace), require_sdk=getattr(args, "require_sdk", False))
    if args.command == "sdk-check":
        if args.request < 1:
            parser.error("--request must be a positive index")
        try:
            body = args.body.read_bytes()
        except OSError:
            body = b""
        bundle.sdk_requests.append(project_request(args.request, args.provider, body))
        data = diagnose(bundle, lang=args.lang)
        print(json.dumps(data, ensure_ascii=False, indent=2) if args.format == "json" else format_diagnosis(data))
        return EXIT_CODES[Verdict(data["verdict"])]
    if args.command == "inspect":
        summary = {
            "framework": bundle.framework,
            "mounted_stages": sorted(bundle.mounted_stages),
            "counts": {
                "tool_raw": len(bundle.tool_raw),
                "tool_visible": len(bundle.tool_visible),
                "model_physical": len(bundle.model_physical),
                "sdk_requests": len(bundle.sdk_requests),
                "token_usage": len(bundle.token_usage),
                "coverage_gaps": len(bundle.coverage_gaps),
                "children": len(bundle.children),
                "task_returns": len(bundle.returns),
                "compactions": len(bundle.compactions),
                "checkpoints": len(bundle.checkpoints),
                "effects": len(bundle.effects),
            },
            "coverage_gaps": [g.code for g in bundle.coverage_gaps],
            "tools": [
                {
                    "exec_seq": r.exec_seq,
                    "tool_call_id": r.tool_call_id,
                    "tool_name": r.tool_name,
                    "args_sha256": r.args_sha256[:12],
                    "raw_sha256": r.raw_sha256[:12],
                }
                for r in bundle.tool_raw
            ],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 2 if "UNREADABLE_TRACE" in summary["coverage_gaps"] else 0

    report = KleeneVerifier().verify(bundle)
    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_verification(report, lang=args.lang))
    return EXIT_CODES[report.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
