"""Build a local replay package from a strict subset of the recorded fields."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from kleene.comparison import compare_runs
from kleene.diagnostics import _GUIDE, diagnose
from kleene.language import resolve_language
from kleene.schema import (
    ChildTask,
    CoverageGap,
    EvidenceBundle,
    ObservedMessage,
    TransformDecl,
    read_jsonl,
    write_jsonl,
)
from kleene.sdk import PROVIDERS
from kleene.verifier import KleeneVerifier


class _Aliases:
    """One private identity map per export. A pair deliberately shares its map."""

    def __init__(self):
        self.values = defaultdict(dict)
        self.namespace = "k" + token_hex(5)

    def name(self, kind, value):
        if not value:
            return value
        table = self.values[kind]
        if value not in table:
            table[value] = f"{kind}-{self.namespace}-{len(table) + 1}"
        return table[value]

    def digest(self, value):
        if not value:
            return value
        table = self.values["digest"]
        if value not in table:
            table[value] = token_hex(32)
        return table[value]

    def transform(self, t: TransformDecl):
        return TransformDecl(
            t.kind
            if t.kind in ("truncated", "externalized", "structured_tool_result")
            else self.name("transform", t.kind),
            self.name("component", t.by),
            self.name("version", t.version),
            self.digest(t.source_sha256),
            t.unbound,
        )

    def message(self, m: ObservedMessage):
        role = m.role if m.role in ("tool", "ai", "human", "system", "user", "assistant") else self.name("role", m.role)
        return replace(
            m,
            role=role,
            content_sha256=self.digest(m.content_sha256),
            text_sha256=self.digest(m.text_sha256),
            status=m.status if m.status in (None, "success", "error") else self.name("status", m.status),
            tool_calls=tuple(
                replace(
                    c,
                    tool_call_id=self.name("call", c.tool_call_id),
                    tool_name=self.name("tool", c.tool_name),
                    args_sha256=self.digest(c.args_sha256),
                )
                for c in m.tool_calls
            ),
            tool_call_id=self.name("call", m.tool_call_id),
            tool_name=self.name("tool", m.tool_name),
            source_sha256=self.digest(m.source_sha256),
            transforms=tuple(self.transform(t) for t in m.transforms),
        )

    def gap(self, gap: CoverageGap):
        code = gap.code if gap.code in _GUIDE else "CUSTOM_GAP"
        details = {}
        for field, kind in (("run_id", "run"), ("caller", "caller")):
            if isinstance(gap.details.get(field), str):
                details[field] = self.name(kind, gap.details[field])
        return CoverageGap(code, "Coverage gap", details)

    def clean(self, b: EvidenceBundle, include_usage: bool) -> EvidenceBundle:
        keep = {"tool_raw", "tool_visible", "model_logical", "model_physical", "sdk_request", "summary_inputs"}
        out = EvidenceBundle(framework="replay", mounted_stages=b.mounted_stages & keep, host_outcome=b.host_outcome)

        def identity(r):
            return dict(
                run_id=self.name("run", r.run_id),
                caller=self.name("caller", r.caller),
                tool_call_id=self.name("call", r.tool_call_id),
                tool_name=self.name("tool", r.tool_name),
                status=r.status if r.status in ("success", "error") else self.name("status", r.status),
            )

        for r in b.tool_raw:
            out.tool_raw.append(
                replace(r, **identity(r), args_sha256=self.digest(r.args_sha256), raw_sha256=self.digest(r.raw_sha256))
            )
        for v in b.tool_visible:
            out.tool_visible.append(
                replace(
                    v,
                    **identity(v),
                    visible_sha256=self.digest(v.visible_sha256),
                    preview_sha256=self.digest(v.preview_sha256),
                    elided_args_sha256=self.digest(v.elided_args_sha256),
                    envelope_sha256=self.digest(v.envelope_sha256),
                    envelope_preview_sha256=self.digest(v.envelope_preview_sha256),
                    source_sha256=self.digest(v.source_sha256),
                    transforms=tuple(self.transform(t) for t in v.transforms),
                )
            )
        for req in b.model_physical:
            out.model_physical.append(
                replace(
                    req,
                    run_id=self.name("run", req.run_id),
                    caller=self.name("caller", req.caller),
                    messages=tuple(self.message(m) for m in req.messages),
                )
            )
        for send in b.sdk_requests:
            out.sdk_requests.append(
                replace(
                    send,
                    provider=send.provider if send.provider in PROVIDERS else "other",
                    messages=tuple(self.message(m) for m in send.messages),
                    gap=send.gap
                    if send.gap in (None, "SDK_PARTIAL_HISTORY", "SDK_INVALID_BINDING")
                    else "SDK_UNSUPPORTED_PAYLOAD",
                )
            )
        out.coverage_gaps = [self.gap(g) for g in b.coverage_gaps]
        out.checkpoints = [event.redacted(self.digest) for event in b.checkpoints]
        out.compactions = [event.redacted(self.digest) for event in b.compactions]
        out.windows = [event.redacted(self.digest) for event in b.windows]
        out.effects = [event.redacted(self.digest) for event in b.effects]
        out.starts = [
            replace(
                r,
                run_id=self.name("run", r.run_id),
                caller=self.name("caller", r.caller),
                tool_call_id=self.name("call", r.tool_call_id),
                tool_name=self.name("tool", r.tool_name),
                args_sha256=self.digest(r.args_sha256),
            )
            for r in b.starts
        ]
        for child in b.children:
            clean_child = ChildTask(
                self.name("child", child.task_id),
                self.name("call", child.call_id),
                self.name("run", child.parent_run_id),
                self.name("caller", child.parent_caller),
                self.name("agent", child.agent),
                child.exec_seq,
                self.clean(child.evidence, include_usage),
            )
            if child.status is not None:
                clean_child.finish(child.status, self.digest(child.output_sha256))
            out.children.append(clean_child)
        for receipt in b.returns:
            out.returns.append(
                replace(
                    receipt,
                    run_id=self.name("run", receipt.run_id),
                    caller=self.name("caller", receipt.caller),
                    call_id=self.name("call", receipt.call_id),
                    result_sha256=self.digest(receipt.result_sha256),
                    declared_sha256=self.digest(receipt.declared_sha256),
                    input_tokens=receipt.input_tokens if include_usage else None,
                    output_tokens=receipt.output_tokens if include_usage else None,
                )
            )
        out.direct = [
            replace(
                item,
                run_id=self.name("run", item.run_id),
                caller=self.name("caller", item.caller),
                call_id=self.name("call", item.call_id),
                content_sha256=self.digest(item.content_sha256),
            )
            for item in b.direct
        ]
        if include_usage:
            out.token_usage = list(b.token_usage)
        return out


def _evidence(b: EvidenceBundle):
    report = KleeneVerifier().verify(b)

    def location(f):
        return (
            f.code,
            f.details.get("task_path"),
            f.details.get("request_index"),
            f.details.get("exec_seq"),
            f.details.get("message_index"),
            f.details.get("send_index"),
            f.details.get("tool_message_index"),
            f.details.get("position"),
            f.details.get("occurrence"),
            f.details.get("tool_turn"),
        )

    failures = Counter(location(f) for f in report.findings if f.severity == "FAIL")
    first = report.first_failure
    return report.verdict, failures, location(first) if first else None


def export_repro(
    bundle: EvidenceBundle,
    output: str | Path,
    *,
    before: EvidenceBundle | None = None,
    lang: str = "auto",
    include_usage: bool = False,
    preview: bool = False,
) -> dict:
    """Export a single run or comparable pair. Nothing is uploaded or overwritten."""
    lang = resolve_language(lang)
    aliases = _Aliases()
    files = {}

    def prepare(source, name):
        clean = aliases.clean(source, include_usage)
        with TemporaryDirectory() as directory:
            path = write_jsonl(clean, Path(directory) / name)
            replay = read_jsonl(path)
            if _evidence(source) != _evidence(replay):
                raise ValueError("Cannot preserve the verdict and failure locations after redaction")
            files[name] = path.read_bytes()
        return replay

    trace = prepare(bundle, "trace.jsonl")
    report = diagnose(trace, lang=lang)
    files["report.json"] = json.dumps(report, ensure_ascii=False, indent=2).encode()
    commands = ["kleene diagnose trace.jsonl", "kleene verify trace.jsonl --format json"]
    if before is not None:
        baseline = prepare(before, "before.jsonl")
        diff = compare_runs(baseline, trace, lang=lang)
        files["diff.json"] = json.dumps(diff, ensure_ascii=False, indent=2).encode()
        commands.append("kleene diff before.jsonl trace.jsonl")
    note = (
        "解压后使用 Kleene 0.2 运行以下命令。包内保留事件顺序、相等关系和数量，"
        "请在分享前检查。不同包之间的别名不能直接比较。"
        if lang == "zh"
        else "Extract and run with Kleene 0.2. Review before sharing. Event order, equality and counts remain visible. "
        "Aliases cannot be compared across separate exports."
    )
    files["README.md"] = (note + "\n\n```sh\n" + "\n".join(commands) + "\n```\n").encode()
    if not preview:
        buf = BytesIO()
        with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
            for name, data in files.items():
                z.writestr(name, data)
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(buf.getvalue())
    return {"preview": preview, "files": list(files), "include_usage": include_usage, "report": report}
