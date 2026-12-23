"""Framework-agnostic evidence schema and portable ``kleene.v1`` JSONL serialization."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from kleene.boundaries import Checkpoint, Compaction, Effect, StateWindow, decode
from kleene.scope import HOST_OUTCOMES, coverage_line, pass_note

SCHEMA_VERSION = "kleene.v1"


class Verdict(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class TransformDecl:
    kind: str
    by: str
    version: str = "1"
    source_sha256: str | None = None
    # Known host transformation with no source digest in older protocols.
    unbound: bool = False


@dataclass(frozen=True)
class CoverageGap:
    """Explicit record of an unobserved or unsupported runtime boundary (forces UNKNOWN unless FAIL)."""

    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolStart:
    run_id: str
    caller: str
    exec_seq: int
    tool_call_id: str
    tool_name: str
    args_sha256: str

    def __post_init__(self):
        if (
            type(self.exec_seq) is not int
            or self.exec_seq < 1
            or not _digest(self.args_sha256)
            or not all(map(_text, (self.run_id, self.caller, self.tool_call_id, self.tool_name)))
        ):
            raise ValueError("Invalid tool start")


@dataclass(frozen=True)
class ToolRawRecord:
    run_id: str
    caller: str
    exec_seq: int
    tool_call_id: str
    tool_name: str
    args_sha256: str
    raw_sha256: str
    status: str = "success"
    delegated: bool = False


@dataclass(frozen=True)
class ToolVisibleRecord:
    run_id: str
    caller: str
    exec_seq: int
    tool_call_id: str
    tool_name: str
    visible_sha256: str
    source_sha256: str | None = None
    transforms: tuple[TransformDecl, ...] = ()
    status: str = "success"
    # Optional digest-only candidates computed from the original request and
    # result. Matching a known rewrite does not establish who applied it.
    preview_sha256: str | None = None
    elided_args_sha256: str | None = None
    envelope_sha256: str | None = None
    envelope_preview_sha256: str | None = None


@dataclass(frozen=True)
class ObservedToolCall:
    position: int
    tool_call_id: str
    tool_name: str
    args_sha256: str
    args_elided: bool = False


@dataclass(frozen=True)
class ObservedMessage:
    index: int
    role: str
    content_sha256: str
    tool_calls: tuple[ObservedToolCall, ...] = ()
    tool_call_id: str | None = None
    tool_name: str | None = None
    source_sha256: str | None = None
    transforms: tuple[TransformDecl, ...] = ()
    is_interrupted_placeholder: bool = False
    text_sha256: str | None = None
    status: str | None = None


@dataclass(frozen=True)
class ModelPhysicalRecord:
    run_id: str
    caller: str
    logical_call: int
    attempt: int
    messages: tuple[ObservedMessage, ...]
    # Number of TOOL_VISIBLE records in this (run_id, caller) at observation
    # time. None denotes a v1 trace without an observation boundary.
    visible_count: int | None = None


@dataclass(frozen=True)
class SDKRequest:
    """Tool-only projection of one send. Index refers to model_physical in capture order."""

    request_index: int
    provider: str
    messages: tuple[ObservedMessage, ...] = ()
    gap: str | None = None


@dataclass(frozen=True)
class TokenUsage:
    """Final reported counts for one physical request. Cached reads are part of input."""

    request_index: int
    input_tokens: int | None
    output_tokens: int | None
    cache_read_tokens: int | None = None

    def __post_init__(self) -> None:
        if type(self.request_index) is not int or self.request_index < 1:
            raise ValueError("Expected a positive request index")
        for n in (self.input_tokens, self.output_tokens, self.cache_read_tokens):
            if n is not None and (type(n) is not int or n < 0):
                raise ValueError("Expected a nonnegative token count")
        if self.cache_read_tokens is not None and (
            self.input_tokens is None or self.cache_read_tokens > self.input_tokens
        ):
            raise ValueError("Cache reads must be a subset of input tokens")


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str  # "FAIL" | "UNKNOWN"
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationReport:
    verdict: Verdict
    findings: tuple[Finding, ...]
    stats: dict[str, int]
    sdk_requests_observed: int = 0
    host_outcome: str | None = None
    children: tuple[dict[str, Any], ...] = ()

    @property
    def scope(self) -> dict[str, Any]:
        return {
            "check": "tool_result_consistency",
            "sdk_requests_observed": self.sdk_requests_observed,
            "not_assessed": ["tool_choice", "data_accuracy", "answer_quality", "task_success"],
        }

    @property
    def first_failure(self) -> Finding | None:
        """First confirmed discrepancy in observation order, independent of gaps."""
        return next((f for f in self.findings if f.severity == "FAIL"), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "verdict": self.verdict.value,
            "scope": self.scope,
            "host_outcome": self.host_outcome,
            "stats": dict(self.stats),
            "findings": [asdict(f) for f in self.findings],
            "children": list(self.children),
        }

    def format_text(self) -> str:
        lines = [
            f"Kleene Verdict: {self.verdict.value}",
            (
                f"Observed: tool_raw={self.stats.get('tool_raw', 0)}, "
                f"tool_visible={self.stats.get('tool_visible', 0)}, "
                f"model_physical={self.stats.get('model_physical', 0)}, "
                f"coverage_gaps={self.stats.get('coverage_gaps', 0)}"
            ),
        ]
        lines.append(
            coverage_line(self.sdk_requests_observed, self.stats.get("model_physical", 0), self.host_outcome, False)
        )
        if self.children:
            from kleene.tasks import format_children

            lines.extend(format_children(self.children, False))
        if self.verdict == Verdict.PASS:
            if not self.stats.get("tool_raw"):
                lines.append("No tool executions to compare.")
            lines.append(pass_note(False))
        if not self.findings:
            lines.append("Findings: none")
        else:
            lines.append(f"Findings ({len(self.findings)}):")
            for finding in self.findings:
                lines.append(f"  - [{finding.severity}] {finding.code}: {finding.message}")
        return "\n".join(lines)


@dataclass
class EvidenceBundle:
    """Framework-agnostic observation stream collected from any agent runtime."""

    tool_raw: list[ToolRawRecord] = field(default_factory=list)
    tool_visible: list[ToolVisibleRecord] = field(default_factory=list)
    model_physical: list[ModelPhysicalRecord] = field(default_factory=list)
    coverage_gaps: list[CoverageGap] = field(default_factory=list)
    mounted_stages: set[str] = field(default_factory=set)
    framework: str = "generic"
    sdk_requests: list[SDKRequest] = field(default_factory=list)
    token_usage: list[TokenUsage] = field(default_factory=list)
    host_outcome: str | None = None
    children: list[ChildTask] = field(default_factory=list)
    returns: list[TaskReturn] = field(default_factory=list)
    direct: list[DirectDelivery] = field(default_factory=list)
    starts: list[ToolStart] = field(default_factory=list)
    checkpoints: list[Checkpoint] = field(default_factory=list)
    effects: list[Effect] = field(default_factory=list)
    compactions: list[Compaction] = field(default_factory=list)
    windows: list[StateWindow] = field(default_factory=list)

    def walk(self) -> Iterator[EvidenceBundle]:
        """Parent first, never merge request or execution numbers across a task boundary."""
        yield self
        for child in self.children:
            yield from child.evidence.walk()


TASK_STATUSES = ("completed", "failed", "cancelled", "timed_out", "aborted")
MAX_TASK_DEPTH = 32


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class DirectDelivery:
    """A declared return_direct tool consumed in terminal state without another model turn."""

    run_id: str
    caller: str
    exec_seq: int
    call_id: str
    content_sha256: str

    def __post_init__(self):
        if (
            not all(map(_text, (self.run_id, self.caller, self.call_id)))
            or not _digest(self.content_sha256)
            or type(self.exec_seq) is not int
            or self.exec_seq < 1
        ):
            raise ValueError("Invalid direct delivery")


@dataclass
class ChildTask:
    """An independently observed execution. A call ID alone need not be unique."""

    task_id: str
    call_id: str
    parent_run_id: str
    parent_caller: str
    agent: str | None = None
    exec_seq: int | None = None
    evidence: EvidenceBundle = field(default_factory=EvidenceBundle)
    status: str | None = field(default=None, init=False)
    output_sha256: str | None = field(default=None, init=False)

    def __post_init__(self):
        if not all(map(_text, (self.task_id, self.parent_run_id, self.parent_caller))) or not isinstance(
            self.call_id, str
        ):
            raise ValueError("Invalid child identity")
        if self.exec_seq is not None and (type(self.exec_seq) is not int or self.exec_seq < 1):
            raise ValueError("Invalid child occurrence")
        if self.agent is not None and not _text(self.agent):
            raise ValueError("Invalid child name")

    def identity(self) -> dict[str, Any]:
        return dict(
            task_id=self.task_id,
            call_id=self.call_id,
            parent_run_id=self.parent_run_id,
            parent_caller=self.parent_caller,
            agent=self.agent,
            exec_seq=self.exec_seq,
        )

    def finish(self, status: str, output_sha256: str | None = None) -> None:
        if self.status is not None or status not in TASK_STATUSES:
            raise ValueError("Invalid or duplicate child termination")
        if output_sha256 is not None and not _digest(output_sha256):
            raise ValueError("Expected a child output digest")
        self.status = status
        self.output_sha256 = output_sha256


@dataclass(frozen=True)
class TaskReturn:
    """Parent-side reading of the unwrapped task result, observed at the raw tool boundary."""

    run_id: str
    caller: str
    exec_seq: int
    call_id: str
    status: str
    result_sha256: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    declared_sha256: str | None = None

    def __post_init__(self):
        if self.status not in (*TASK_STATUSES, "polling_timed_out", "unknown"):
            raise ValueError("Invalid task return status")
        if not all(map(_text, (self.run_id, self.caller))) or not isinstance(self.call_id, str):
            raise ValueError("Invalid return identity")
        if type(self.exec_seq) is not int or self.exec_seq < 1:
            raise ValueError("Invalid task return sequence")
        for digest in (self.result_sha256, self.declared_sha256):
            if digest is not None and not _digest(digest):
                raise ValueError("Expected a return digest")
        TokenUsage(1, self.input_tokens, self.output_tokens)


def _metadata(framework: str, mounted_stages: set[str], host_outcome: str | None) -> dict[str, Any]:
    meta: dict[str, Any] = {"framework": framework, "mounted_stages": sorted(mounted_stages)}
    if host_outcome is not None:
        if host_outcome not in HOST_OUTCOMES:
            raise ValueError("Invalid host task outcome")
        meta["host_outcome"] = host_outcome
    return meta


def _encode_record(kind: str, payload: dict[str, Any], scope: tuple[int, ...] = ()) -> str:
    data = {"schema_version": SCHEMA_VERSION, "record_type": kind, "data": payload}
    if scope:
        data["scope"] = list(scope)
    return json.dumps(data, ensure_ascii=False)


class JsonlTraceSink:
    """Append-only JSONL trace writer safe for live streaming during agent runs."""

    def __init__(self, path: str | Path, *, framework: str = "generic", scope: tuple[int, ...] = ()) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._framework = framework
        self._scope = scope

    def _write(self, kind: str, data: dict[str, Any]) -> None:
        line = _encode_record(kind, data, self._scope)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def child(self, index: int) -> JsonlTraceSink:
        if len(self._scope) >= MAX_TASK_DEPTH or type(index) is not int or index < 1:
            raise ValueError("Invalid task path")
        return JsonlTraceSink(self.path, framework=self._framework, scope=(*self._scope, index))

    def write_child_start(self, child: ChildTask) -> None:
        self._write("child_start", child.identity())

    def write_child_stop(self, index: int, child: ChildTask) -> None:
        self._write("child_stop", dict(index=index, status=child.status, output_sha256=child.output_sha256))

    def write_task_return(self, record: TaskReturn) -> None:
        self._write("task_return", asdict(record))

    def write_direct(self, record: DirectDelivery) -> None:
        self._write("direct", asdict(record))

    def write_start(self, record: ToolStart) -> None:
        self._write("tool_start", asdict(record))

    def write_checkpoint(self, record: Checkpoint) -> None:
        self._write("checkpoint", asdict(record))

    def write_effect(self, record: Effect) -> None:
        self._write("effect", asdict(record))

    def write_compaction(self, record: Compaction) -> None:
        self._write("compaction", asdict(record))

    def write_window(self, record: StateWindow) -> None:
        self._write("state_window", asdict(record))

    @classmethod
    def reserve(cls, path: str | Path, *, framework: str) -> JsonlTraceSink:
        """Give each observer an exclusive file, even across restarts."""
        target = Path(path)
        if target.suffix.lower() == ".jsonl" and not target.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.touch(exist_ok=False)
            except FileExistsError:
                target = target.with_name(f"{target.stem}-{uuid4().hex}.jsonl")
                target.touch(exist_ok=False)
        else:
            target.mkdir(parents=True, exist_ok=True)
            target = target / f"{uuid4().hex}.jsonl"
            target.touch(exist_ok=False)
        return cls(target, framework=framework)

    def write_meta(
        self, mounted_stages: set[str], *, framework: str | None = None, host_outcome: str | None = None
    ) -> None:
        fw = framework or self._framework
        self._write("meta", _metadata(fw, mounted_stages, host_outcome))

    def write_tool_raw(self, record: ToolRawRecord) -> None:
        self._write("tool_raw", asdict(record))

    def write_tool_visible(self, record: ToolVisibleRecord) -> None:
        self._write("tool_visible", asdict(record))

    def write_model_physical(self, record: ModelPhysicalRecord) -> None:
        self._write("model_physical", asdict(record))

    def write_coverage_gap(self, gap: CoverageGap) -> None:
        self._write("coverage_gap", asdict(gap))

    def write_sdk_request(self, record: SDKRequest) -> None:
        self._write("sdk_request", asdict(record))

    def write_token_usage(self, record: TokenUsage) -> None:
        self._write("token_usage", asdict(record))


def iter_jsonl(bundle: EvidenceBundle, scope: tuple[int, ...] = ()) -> Iterator[str]:
    """Yield complete records, preserving task-local indices in grouped replays."""
    if len(scope) > MAX_TASK_DEPTH:
        raise ValueError("Task tree is too deep")
    yield _encode_record("meta", _metadata(bundle.framework, bundle.mounted_stages, bundle.host_outcome), scope)
    for kind, records in (
        ("tool_raw", bundle.tool_raw),
        ("tool_visible", bundle.tool_visible),
        ("model_physical", bundle.model_physical),
        ("sdk_request", bundle.sdk_requests),
        ("token_usage", bundle.token_usage),
        ("coverage_gap", bundle.coverage_gaps),
        ("task_return", bundle.returns),
        ("direct", bundle.direct),
        ("tool_start", bundle.starts),
        ("checkpoint", bundle.checkpoints),
        ("effect", bundle.effects),
        ("compaction", bundle.compactions),
        ("state_window", bundle.windows),
    ):
        for record in records:
            yield _encode_record(kind, asdict(record), scope)
    for index, child in enumerate(bundle.children, 1):
        yield _encode_record("child_start", child.identity(), scope)
        yield from iter_jsonl(child.evidence, (*scope, index))
        if child.status is not None:
            yield _encode_record(
                "child_stop", dict(index=index, status=child.status, output_sha256=child.output_sha256), scope
            )


def write_jsonl(bundle: EvidenceBundle, path: str | Path) -> Path:
    """Serialize a full ``EvidenceBundle`` into portable ``kleene.v1`` JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(iter_jsonl(bundle)) + "\n", encoding="utf-8")
    return target


def _field(data: dict, key: str, expected: type, default: Any = ...) -> Any:
    value = data[key] if default is ... else data.get(key, default)
    if type(value) is expected or (default is None and value is None):
        return value
    raise ValueError(f"Invalid {key}")


def _transforms(data: dict) -> tuple[TransformDecl, ...]:
    return tuple(
        TransformDecl(
            kind=_field(item, "kind", str),
            by=_field(item, "by", str, "unknown"),
            version=_field(item, "version", str, "1"),
            source_sha256=_field(item, "source_sha256", str, None),
            unbound=_field(item, "unbound", bool, False),
        )
        for item in _field(data, "transforms", list, [])
    )


def _message(data: dict) -> ObservedMessage:
    calls = tuple(
        ObservedToolCall(
            position=_field(c, "position", int),
            tool_call_id=_field(c, "tool_call_id", str),
            tool_name=_field(c, "tool_name", str),
            args_sha256=_field(c, "args_sha256", str),
            args_elided=_field(c, "args_elided", bool, False),
        )
        for c in _field(data, "tool_calls", list, [])
    )
    return ObservedMessage(
        index=_field(data, "index", int),
        role=_field(data, "role", str),
        content_sha256=_field(data, "content_sha256", str),
        tool_calls=calls,
        tool_call_id=_field(data, "tool_call_id", str, None),
        tool_name=_field(data, "tool_name", str, None),
        source_sha256=_field(data, "source_sha256", str, None),
        transforms=_transforms(data),
        is_interrupted_placeholder=_field(data, "is_interrupted_placeholder", bool, False),
        text_sha256=_field(data, "text_sha256", str, None),
        status=_field(data, "status", str, None),
    )


def _append_record(bundle: EvidenceBundle, envelope: dict) -> None:
    if _field(envelope, "schema_version", str) != SCHEMA_VERSION:
        raise ValueError("Unsupported schema version")
    kind = _field(envelope, "record_type", str)
    data = _field(envelope, "data", dict)
    if kind == "meta":
        if "host_outcome" in data:
            outcome = _field(data, "host_outcome", str)
            if outcome not in HOST_OUTCOMES:
                raise ValueError("Invalid host task outcome")
            bundle.host_outcome = outcome
        bundle.framework = _field(data, "framework", str, bundle.framework)
        stages = _field(data, "mounted_stages", list, [])
        if not all(isinstance(stage, str) for stage in stages):
            raise ValueError("Invalid mounted_stages")
        bundle.mounted_stages.update(stages)
    elif kind == "coverage_gap":
        bundle.coverage_gaps.append(
            CoverageGap(_field(data, "code", str), _field(data, "message", str), _field(data, "details", dict, {}))
        )
    elif kind == "token_usage":
        bundle.token_usage.append(TokenUsage(**data))
    elif kind == "task_return":
        bundle.returns.append(TaskReturn(**data))
    elif kind == "direct":
        bundle.direct.append(DirectDelivery(**data))
    elif kind == "tool_start":
        bundle.starts.append(ToolStart(**data))
    elif kind == "checkpoint":
        bundle.checkpoints.append(decode(Checkpoint, data, ("messages", "pending")))
    elif kind == "effect":
        bundle.effects.append(Effect(**data))
    elif kind == "compaction":
        bundle.compactions.append(decode(Compaction, data, ("before", "sources", "kept", "required", "summary_inputs")))
    elif kind == "state_window":
        bundle.windows.append(decode(StateWindow, data, ("before", "kept")))
    elif kind == "child_start":
        if "evidence" in data:
            raise ValueError("Child records must be scoped")
        bundle.children.append(ChildTask(**data))
    elif kind == "child_stop":
        index = _field(data, "index", int)
        if not 1 <= index <= len(bundle.children):
            raise ValueError("Unknown child")
        bundle.children[index - 1].finish(_field(data, "status", str), _field(data, "output_sha256", str, None))
    elif kind == "sdk_request":
        bundle.sdk_requests.append(
            SDKRequest(
                request_index=_field(data, "request_index", int),
                provider=_field(data, "provider", str),
                messages=tuple(_message(m) for m in _field(data, "messages", list)),
                gap=_field(data, "gap", str, None),
            )
        )
    elif kind == "model_physical":
        bundle.model_physical.append(
            ModelPhysicalRecord(
                run_id=_field(data, "run_id", str),
                caller=_field(data, "caller", str),
                logical_call=_field(data, "logical_call", int),
                attempt=_field(data, "attempt", int),
                messages=tuple(_message(m) for m in _field(data, "messages", list)),
                visible_count=_field(data, "visible_count", int, None),
            )
        )
    elif kind in ("tool_raw", "tool_visible"):
        common = dict(
            run_id=_field(data, "run_id", str),
            caller=_field(data, "caller", str),
            exec_seq=_field(data, "exec_seq", int),
            tool_call_id=_field(data, "tool_call_id", str),
            tool_name=_field(data, "tool_name", str),
            status=_field(data, "status", str, "success"),
        )
        if kind == "tool_raw":
            bundle.tool_raw.append(
                ToolRawRecord(
                    **common,
                    args_sha256=_field(data, "args_sha256", str),
                    raw_sha256=_field(data, "raw_sha256", str),
                    delegated=_field(data, "delegated", bool, False),
                )
            )
        else:
            bundle.tool_visible.append(
                ToolVisibleRecord(
                    **common,
                    visible_sha256=_field(data, "visible_sha256", str),
                    preview_sha256=_field(data, "preview_sha256", str, None),
                    elided_args_sha256=_field(data, "elided_args_sha256", str, None),
                    envelope_sha256=_field(data, "envelope_sha256", str, None),
                    envelope_preview_sha256=_field(data, "envelope_preview_sha256", str, None),
                    source_sha256=_field(data, "source_sha256", str, None),
                    transforms=_transforms(data),
                )
            )
    else:
        raise ValueError("Unknown record type")


def append_line(bundle: EvidenceBundle, line: str) -> str:
    """Decode one record for both file replay and live incremental readers."""
    try:
        record = json.loads(line)
        scope = _field(record, "scope", list, [])
        if len(scope) > MAX_TASK_DEPTH or (len(scope) == MAX_TASK_DEPTH and record.get("record_type") == "child_start"):
            raise ValueError("Task tree is too deep")
        for index in scope:
            if type(index) is not int or not 1 <= index <= len(bundle.children):
                raise ValueError("Unknown task path")
            bundle = bundle.children[index - 1].evidence
        _append_record(bundle, record)
        return "child_event" if scope else record["record_type"]
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ValueError(f"Invalid {SCHEMA_VERSION} record") from exc


def read_jsonl(path: str | Path) -> EvidenceBundle:
    """Load one v1 trace, reporting a bad line without echoing its contents."""
    source = Path(path)
    bundle = EvidenceBundle()
    with source.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                append_line(bundle, line)
            except ValueError as exc:
                raise ValueError(f"{source}:{line_no}: invalid {SCHEMA_VERSION} record") from exc
    return bundle
