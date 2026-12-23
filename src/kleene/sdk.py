"""Opt-in SDK checks. Project tool bindings only, before transport, without saving request bodies."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any

from kleene.hashing import canonical_json_sha256, content_sha256
from kleene.pairing import Binding, RequestView, partial_history
from kleene.schema import EvidenceBundle, Finding, ObservedMessage, ObservedToolCall, SDKRequest

PROVIDERS = ("openai-chat", "openai-responses", "anthropic", "gemini")


def _string(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Absent or non-string identity")
    return value


def _call(name: str, cid: str, args: Any) -> ObservedToolCall:
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError("Expected argument object")
    return ObservedToolCall(0, _string(cid), _string(name), canonical_json_sha256(args))


class _InvalidBinding(ValueError):
    """An explicit provider role conflicts with its tool-call or output field."""


def plain_text_digest(value: Any) -> str | None:
    """Only a string and a single unannotated text block represent plain text."""
    if isinstance(value, list) and len(value) == 1:
        item = value[0]
        if isinstance(item, dict) and set(item) == {"type", "text"} and item["type"] == "text":
            value = item["text"]
    return content_sha256(value) if isinstance(value, str) else None


def _result(
    cid: str, value: Any, name: str | None = None, *, anthropic: bool = False, is_error: bool | None = None
) -> ObservedMessage:
    if name is not None and not isinstance(name, str):
        raise ValueError("Invalid tool name")
    if is_error is not None and not isinstance(is_error, bool):
        raise ValueError("Invalid tool status")
    status = None if is_error is None else ("error" if is_error else "success")
    if not isinstance(value, str) and not anthropic:
        raise ValueError("Only textual results can be compared")
    text = plain_text_digest(value)
    if text is None:
        raise ValueError("A structured or annotated tool result cannot be flattened")
    # When the SDK sent a string, retain its alternative one-block digest
    # to recognize legacy observations that only contain the raw digest.
    if anthropic and isinstance(value, str):
        text = content_sha256([{"type": "text", "text": value}])
    return ObservedMessage(
        0,
        "tool",
        content_sha256(value),
        tool_call_id=_string(cid),
        tool_name=name,
        text_sha256=text if anthropic else None,
        status=status,
    )


def _events(provider: str, body: dict) -> Iterator[ObservedToolCall | ObservedMessage | None]:
    key = {"openai-responses": "input", "gemini": "contents"}.get(provider, "messages")
    records = body[key]
    if not isinstance(records, list):
        raise ValueError("Expected full history")
    for msg in records:
        if provider == "openai-responses":
            kind = msg.get("type")
            if kind == "function_call":
                yield _call(msg["name"], msg["call_id"], msg["arguments"])
            elif kind == "function_call_output":
                yield _result(msg["call_id"], msg["output"])
            elif kind == "message" or (kind is None and "role" in msg):
                yield None
            elif kind != "reasoning":
                raise ValueError("Unsupported response item")
        elif provider == "openai-chat":
            if msg.get("function_call") or msg["role"] == "function":
                raise ValueError("Unkeyed legacy function call")
            if isinstance(msg.get("content"), list) and any(
                p.get("type") in ("tool_use", "tool_result") for p in msg["content"]
            ):
                raise ValueError("Unexpected provider-specific content")
            if msg.get("tool_calls") and msg["role"] != "assistant":
                raise _InvalidBinding
            if "tool_call_id" in msg and msg["role"] != "tool":
                raise _InvalidBinding
            if msg["role"] != "tool":
                yield None
            for item in msg.get("tool_calls") or ():
                function = item["function"]
                yield _call(function["name"], item["id"], function["arguments"])
            if msg["role"] == "tool":
                yield _result(msg["tool_call_id"], msg["content"], msg.get("name"))
        elif provider == "anthropic":
            parts = msg["content"]
            if isinstance(parts, str):
                yield None
                continue
            if msg["role"] == "assistant":
                yield None
            for item in parts:
                kind = item["type"]
                if kind == "tool_use":
                    if msg["role"] != "assistant":
                        raise _InvalidBinding
                    yield _call(item["name"], item["id"], item["input"])
                elif kind == "tool_result":
                    if msg["role"] != "user":
                        raise _InvalidBinding
                    yield _result(item["tool_use_id"], item["content"], anthropic=True, is_error=item.get("is_error"))
                elif kind not in ("thinking", "redacted_thinking", "text", "image", "document"):
                    raise ValueError("Unsupported Anthropic tool")
                elif msg["role"] == "user":
                    yield None
        else:
            if msg.get("role") == "model":
                yield None
            for part in msg["parts"]:
                if "functionCall" in part:
                    if msg["role"] != "model":
                        raise _InvalidBinding
                    item = part["functionCall"]
                    yield _call(item["name"], item["id"], item.get("args", {}))
                elif "functionResponse" in part:
                    if msg["role"] not in ("user", "function"):
                        raise _InvalidBinding
                    item = part["functionResponse"]
                    if set(item["response"]) != {"output"}:
                        raise ValueError("Non-textual native result")
                    yield _result(item["id"], item["response"]["output"], item["name"])
                elif not any(k in part for k in ("text", "inlineData", "fileData", "thoughtSignature")):
                    raise ValueError("Unsupported native part")
                elif msg.get("role") == "user":
                    yield None


def project_request(request_index: int, provider: str, body: dict | bytes | str) -> SDKRequest:
    """Project one full, text-tool request. Never retain URLs, credentials or prompt text."""
    if provider not in PROVIDERS or type(request_index) is not int or request_index < 1:
        raise ValueError("Expected a supported provider and one-based request index")
    try:
        if isinstance(body, (bytes, str)):
            body = json.loads(body)
        if body.get("previous_response_id") or body.get("conversation") or body.get("cachedContent"):
            return SDKRequest(request_index, provider, gap="SDK_PARTIAL_HISTORY")
        messages = []
        calls = []

        def flush():
            if calls:
                messages.append(ObservedMessage(len(messages), "ai", content_sha256(""), tuple(calls)))
                calls.clear()

        separated = False
        for item in _events(provider, body):
            if item is None:
                flush()
                separated = bool(messages)
            elif isinstance(item, ObservedToolCall):
                separated = False
                calls.append(replace(item, position=len(calls)))
            else:
                flush()
                if separated:
                    if provider in ("openai-chat", "anthropic"):
                        raise _InvalidBinding
                    raise ValueError("Cannot resolve a delayed provider result")
                messages.append(replace(item, index=len(messages)))
        flush()
        return SDKRequest(request_index, provider, tuple(messages))
    except _InvalidBinding:
        return SDKRequest(request_index, provider, gap="SDK_INVALID_BINDING")
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, IndexError):
        return SDKRequest(request_index, provider, gap="SDK_UNSUPPORTED_PAYLOAD")


# The scope exists only during a model invocation. Concurrent calls, nested
# invocations and internal SDK retries keep their own physical request index.
_active: ContextVar[Callable[[str, Any], None] | None] = ContextVar("kleene_sdk_capture", default=None)


@contextmanager
def sdk_capture(callback: Callable[[str, Any], None] | None) -> Iterator[None]:
    """Bind a hook for one invocation, or temporarily suspend an enclosing hook."""
    active = True

    def receive(provider, body):
        if active and callback is not None:
            callback(provider, body)

    token = _active.set(receive if callback is not None else None)
    try:
        yield
    finally:
        active = False
        _active.reset(token)


def sdk_request_hook(provider: str, *, asynchronous: bool = False) -> Callable:
    """An HTTPX request event hook for a dedicated model client. Never read a stream."""
    if provider not in PROVIDERS:
        raise ValueError("Unsupported provider")

    def inspect(request):
        receive = _active.get()
        if receive is None:
            return
        try:
            body = request.content
        except Exception:
            body = None
        try:
            receive(provider, body)
        except Exception:
            # Capture is optional. Never break a provider call.
            return

    async def ainspect(request):
        inspect(request)

    return ainspect if asynchronous else inspect


def _bindings(view: RequestView) -> dict[tuple[str, int], Binding]:
    # Match by ID and occurrence, but select the first error in message and
    # call order. Sorting by opaque ID makes diagnosis depend on relabeling.
    occurrences = Counter()
    result = {}
    slots = [binding for bindings in view.results.values() for binding in bindings]
    slots.extend(view.placeholders)
    for binding in sorted(slots, key=lambda item: (item.ai_index, item.call.position)):
        cid = binding.call.tool_call_id
        occurrences[cid] += 1
        result[cid, occurrences[cid]] = binding
    return result


def _turns(view: RequestView) -> list[list[str]]:
    return [sorted(c.tool_call_id for c in m.tool_calls) for m in view.request.messages if m.tool_calls]


def check_send(bundle: EvidenceBundle, record: SDKRequest, send_index: int = 1) -> Finding | None:
    """Return the first proven contradiction or coverage gap for this send."""
    return next(_send_findings(bundle, record, send_index), None)


def _send_findings(bundle: EvidenceBundle, record: SDKRequest, send_index: int) -> Iterator[Finding]:
    """Keep every independently comparable broken pair, in framework order."""
    index = record.request_index
    details = {"request_index": index, "stage": "sdk_request", "provider": record.provider, "send_index": send_index}

    def issue(code: str, message: str, *, unknown: bool = False, **extra):
        return Finding(code, "UNKNOWN" if unknown else "FAIL", message, {**details, **extra})

    if not 1 <= index <= len(bundle.model_physical):
        yield issue("SDK_REQUEST_UNBOUND", "The outgoing request has no matching observation.", unknown=True)
        return
    request = bundle.model_physical[index - 1]
    details.update(logical_call=request.logical_call, attempt=request.attempt)
    if record.gap == "SDK_INVALID_BINDING" and record.provider in PROVIDERS:
        yield issue("SDK_INVALID_BINDING", "Serialized tool fields conflict with their message role or turn.")
        return
    if record.gap or record.provider not in PROVIDERS:
        code = "SDK_PARTIAL_HISTORY" if record.gap == "SDK_PARTIAL_HISTORY" else "SDK_UNSUPPORTED_PAYLOAD"
        yield issue(code, "The outgoing tool history cannot be compared completely.", unknown=True)
        return
    partial = partial_history(bundle, request)
    wire = RequestView(index, replace(request, messages=record.messages, visible_count=0), partial=partial)
    wire.parse()
    for fault in wire.findings:
        if fault.severity == "FAIL":
            code = "SDK_TOOL_RESULT_ID_MISMATCH" if fault.code == "TOOL_RESULT_ID_MISMATCH" else "SDK_INVALID_BINDING"
            yield issue(code, fault.message, **{k: v for k, v in fault.details.items() if k not in details})
            return
    source = RequestView(index, request, partial=partial)
    source.parse()
    if (
        not partial
        and not source.findings
        and wire.findings
        and all(f.code == "MISSING_TOOL_RESULT" for f in wire.findings)
    ):
        yield issue(
            "SDK_CALL_COUNT_CHANGED",
            "A tool result is missing from the complete serialized request.",
            expected_count=len(source.signature),
            delivered_count=len(wire.signature),
        )
        return
    left, right = _bindings(source), _bindings(wire)
    incomplete = partial or bool(source.findings or wire.findings)
    if not incomplete and len(left) != len(right):
        yield issue(
            "SDK_CALL_COUNT_CHANGED",
            "Serialization changed the number of tool pairs.",
            expected_count=len(left),
            delivered_count=len(right),
        )
        return
    if not incomplete and left.keys() == right.keys() and _turns(source) != _turns(wire):
        yield issue("SDK_TURN_DRIFT", "Serialization changed the order or grouping of tool turns.")
        return
    uncertain = None
    if incomplete or left.keys() != right.keys():
        uncertain = issue(
            "SDK_AMBIGUOUS_BINDING", "A complete one-to-one binding could not be established.", unknown=True
        )

        # An unresolved sibling cannot erase a distinct, complete, unique pair.
        # IDs present more than once may refer to different retained occurrences.
        def unique(view: RequestView) -> set[str]:
            calls = Counter(c.tool_call_id for m in view.request.messages for c in m.tool_calls)
            results = Counter(m.tool_call_id for m in view.request.messages if m.role == "tool")
            return {cid for cid, n in calls.items() if cid and n == 1 and results[cid] == 1}

        shared = unique(source) & unique(wire)
        left = {
            key: v
            for key, v in left.items()
            if key in right and key[0] in shared and not v.call.args_elided and not right[key].call.args_elided
        }
    proven = False
    for key, a in left.items():
        b = right[key]
        loc = dict(**a.location(), occurrence=key[1])
        if a.call.tool_name != b.call.tool_name or a.call.args_sha256 != b.call.args_sha256:
            proven = True
            yield issue("SDK_CALL_DRIFT", "Tool name or arguments changed during serialization.", **loc)
            continue
        if a.result.status is not None and b.result.status is not None and a.result.status != b.result.status:
            proven = True
            yield issue("SDK_RESULT_STATUS_DRIFT", "Tool status changed during serialization.", **loc)
            continue
        result = a.result.content_sha256
        if result != b.result.content_sha256:
            if record.provider == "anthropic":
                alternate = b.result.text_sha256
                if a.result.text_sha256 and a.result.text_sha256 in (b.result.content_sha256, alternate):
                    continue
                if result == alternate or (a.result.text_sha256 is None and a.result.status is not None):
                    uncertain = uncertain or issue(
                        "SDK_AMBIGUOUS_BINDING",
                        "The source text representation is not verifiable.",
                        unknown=True,
                        **loc,
                    )
                    continue
            proven = True
            yield issue(
                "SDK_RESULT_DRIFT",
                "Tool result changed during serialization.",
                expected_sha256=result[:12],
                delivered_sha256=b.result.content_sha256[:12],
                **loc,
            )
    if uncertain and not proven:
        yield uncertain


def verify_sdk(bundle: EvidenceBundle) -> list[Finding]:
    findings = []
    attempts = Counter()
    for record in bundle.sdk_requests:
        attempts[record.request_index] += 1
        findings.extend(_send_findings(bundle, record, attempts[record.request_index]))
    if "sdk_request" in bundle.mounted_stages:
        for index in range(1, len(bundle.model_physical) + 1):
            if index not in attempts:
                findings.append(
                    Finding(
                        "SDK_REQUEST_MISSING",
                        "UNKNOWN",
                        "No SDK send observed for this request.",
                        {"request_index": index, "stage": "sdk_request"},
                    )
                )
    return findings
