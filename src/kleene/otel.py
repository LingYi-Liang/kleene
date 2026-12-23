"""Opt-in OpenTelemetry bridge. Never configure global providers, storage or a network exporter."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from kleene.hashing import canonical_json_sha256, content_sha256
from kleene.repro import _Aliases, _evidence
from kleene.schema import (
    CoverageGap,
    EvidenceBundle,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    TokenUsage,
    ToolRawRecord,
    append_line,
    iter_jsonl,
)
from kleene.verifier import KleeneVerifier

_EVENT = "kleene.evidence.v1"
_MAX_CHUNKS = 1024
_MAX_CHARS = 8 * 1024 * 1024


def annotate_span(
    span: Any, bundle: EvidenceBundle, *, include_evidence: bool = False, chunk_size: int = 4096, max_chunks: int = 100
) -> bool:
    """Annotate an existing span. By default export only summary attributes.

    Returns False when unavailable or unable to fit the evidence. The caller's
    SDK can still truncate an accepted event. Import validates completeness.
    """
    if (
        type(chunk_size) is not int
        or not 256 <= chunk_size <= 65536
        or type(max_chunks) is not int
        or not 1 <= max_chunks <= _MAX_CHUNKS
    ):
        raise ValueError("Invalid event bounds")
    try:
        if not span.is_recording():
            return False
        report = KleeneVerifier().verify(bundle)
        span.set_attribute("kleene.verdict", report.verdict.value)
        span.set_attribute("kleene.scope", "tool_result_consistency")
        span.set_attribute("kleene.requests", report.stats["model_physical"])
        span.set_attribute("kleene.children", len(report.children))
        span.set_attribute("kleene.coverage_gaps", sum(f.severity == "UNKNOWN" for f in report.findings))
        if report.first_failure:
            span.set_attribute("kleene.first_failure", report.first_failure.code)
        if not include_evidence:
            return True
        clean = _Aliases().clean(bundle, False)
        if _evidence(clean) != _evidence(bundle):
            return False
        data = "\n".join(iter_jsonl(clean)) + "\n"
        n = (len(data) + chunk_size - 1) // chunk_size
        if n > max_chunks or len(data) > _MAX_CHARS:
            span.set_attribute("kleene.evidence_omitted", True)
            return False
        span.set_attribute("kleene.chunks", n)
        span.set_attribute("kleene.evidence_sha256", hashlib.sha256(data.encode()).hexdigest())
        for index in range(n):
            span.add_event(
                _EVENT,
                attributes={"kleene.index": index, "kleene.data": data[index * chunk_size : (index + 1) * chunk_size]},
            )
        return True
    except Exception:
        # Instrumentation must not alter the result of an observed application.
        return False


def _field(value, key, default=None):
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def _value(v):
    if not isinstance(v, dict):
        return v
    if "intValue" in v:
        return int(v["intValue"])
    if "arrayValue" in v:
        return [_value(i) for i in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return _attributes({"attributes": v["kvlistValue"].get("values", [])})
    for key in ("stringValue", "boolValue", "doubleValue"):
        if key in v:
            return v[key]
    return None


def _attributes(obj):
    values = _field(obj, "attributes", {})
    if isinstance(values, Mapping):
        return dict(values)
    attrs = {}
    for entry in values:
        if entry["key"] in attrs:
            raise ValueError("Duplicate attribute")
        attrs[entry["key"]] = _value(entry["value"])
    return attrs


def _flatten(items):
    if isinstance(items, Mapping):
        if "resourceSpans" in items:
            for resource in items["resourceSpans"]:
                for block in resource.get("scopeSpans", []):
                    yield from block.get("spans", [])
        elif "spans" in items:
            yield from items["spans"]
        else:
            yield items
    elif hasattr(items, "get_span_context") or hasattr(items, "attributes"):
        yield items
    else:
        for item in items:
            yield from _flatten(item) if isinstance(item, Mapping) else [item]


def _id(span: Any, key: str) -> str:
    value = _field(span, key + "Id") or _field(_field(span, "context"), key + "_id")
    if type(value) is int:
        return f"{value:0{32 if key == 'trace' else 16}x}"
    return str(value or "").removeprefix("0x")


def _gap(code="OTEL_INCOMPLETE"):
    return EvidenceBundle(
        framework="otel", coverage_gaps=[CoverageGap(code, "No single complete observation was recovered.")]
    )


def _replay(span, attrs):
    n = attrs.get("kleene.chunks")
    if type(n) is not int or not 1 <= n <= _MAX_CHUNKS:
        return _gap()
    parts = {}
    size = 0
    for event in _field(span, "events", []):
        if _field(event, "name") != _EVENT:
            continue
        fields = _attributes(event)
        i, data = fields["kleene.index"], fields["kleene.data"]
        if type(i) is not int or i in parts or not 0 <= i < n or not isinstance(data, str):
            return _gap()
        size += len(data)
        if size > _MAX_CHARS:
            return _gap()
        parts[i] = data
    if len(parts) != n:
        return _gap()
    text = "".join(parts[i] for i in range(n))
    if hashlib.sha256(text.encode()).hexdigest() != attrs.get("kleene.evidence_sha256"):
        return _gap()
    bundle = EvidenceBundle()
    for line in text.splitlines():
        append_line(bundle, line)
    if KleeneVerifier().verify(bundle).verdict.value != attrs["kleene.verdict"]:
        return _gap()
    return bundle


def _parse(value):
    return json.loads(value) if isinstance(value, str) else value


def _messages(values) -> tuple[ObservedMessage, ...]:
    messages = []
    for item in _parse(values):
        role = item["role"]
        parts = item["parts"]
        if role not in ("tool", "assistant", "system", "user", "developer") or not isinstance(parts, list):
            raise ValueError("Unknown message format")
        if role == "tool":
            for part in parts:
                if part["type"] != "tool_call_response" or not isinstance(part.get("id"), str):
                    raise ValueError("Incomplete tool output")
                messages.append(
                    ObservedMessage(len(messages), "tool", content_sha256(part["response"]), tool_call_id=part["id"])
                )
            continue
        calls = []
        for part in parts:
            if part.get("type") != "tool_call":
                continue
            args = _parse(part["arguments"])
            if (
                role != "assistant"
                or not isinstance(args, dict)
                or not all(isinstance(part[k], str) for k in ("id", "name"))
            ):
                raise ValueError("Incomplete call")
            calls.append(ObservedToolCall(len(calls), part["id"], part["name"], canonical_json_sha256(args)))
        messages.append(
            ObservedMessage(
                len(messages), {"assistant": "ai", "user": "human"}.get(role, role), content_sha256(parts), tuple(calls)
            )
        )
    return tuple(messages)


def _genai(rows):
    # The semantic conventions do not promise a separate raw and visible
    # observation. Never duplicate an execute_tool span to manufacture coverage.
    b = _gap("OTEL_PARTIAL")
    b.coverage_gaps.append(CoverageGap("PARTIAL_HISTORY", "Span capture may be sampled or truncated."))
    for idx, (span, attrs) in enumerate(rows, 1):
        operation = attrs.get("gen_ai.operation.name")
        caller = _id(span, "span") or f"span-{idx}"
        if operation == "execute_tool":
            keys = ["gen_ai.tool.call.id", "gen_ai.tool.name", "gen_ai.tool.call.arguments", "gen_ai.tool.call.result"]
            if all(k in attrs for k in keys):
                cid, name, args, result = [attrs[k] for k in keys]
                if not isinstance(cid, str) or not isinstance(name, str) or not isinstance(_parse(args), dict):
                    continue
                b.tool_raw.append(
                    ToolRawRecord(
                        "otel", caller, 1, cid, name, canonical_json_sha256(_parse(args)), content_sha256(result)
                    )
                )
                b.mounted_stages.add("tool_raw")
        if operation in ("chat", "generate_content", "text_completion") and "gen_ai.input.messages" in attrs:
            messages = _messages(attrs["gen_ai.input.messages"])
            b.model_physical.append(ModelPhysicalRecord("otel", caller, 1, 1, messages))
            b.mounted_stages.add("model_physical")
            inp, out = attrs.get("gen_ai.usage.input_tokens"), attrs.get("gen_ai.usage.output_tokens")
            if inp is not None or out is not None:
                b.token_usage.append(
                    TokenUsage(len(b.model_physical), inp, out, attrs.get("gen_ai.usage.cache_read.input_tokens"))
                )
    return b


def from_spans(spans: Any, *, trace_id: str | None = None, span_id: str | None = None) -> EvidenceBundle:
    """Read finished Python SDK spans or decoded OTLP JSON. Never join separate runs implicitly."""
    try:
        rows = [
            (s, _attributes(s))
            for s in _flatten(spans)
            if (not trace_id or _id(s, "trace") == trace_id.removeprefix("0x"))
            and (not span_id or _id(s, "span") == span_id.removeprefix("0x"))
        ]
        if not rows:
            return _gap()
        annotated = [(s, a) for s, a in rows if "kleene.verdict" in a or "kleene.chunks" in a]
        if len({_id(s, "trace") for s, _ in rows}) > 1 or len(annotated) > 1:
            return _gap("OTEL_AMBIGUOUS")
        if annotated:
            return _replay(*annotated[0])
        return _genai(rows)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError):
        return _gap()
