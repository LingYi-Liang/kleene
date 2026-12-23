"""Real LangGraph 1.x adapter for Kleene (zero DeerFlow dependencies).

Plugs directly into ``langgraph.prebuilt.ToolNode(tools, wrap_tool_call=..., awrap_tool_call=...)``
and wraps any ``StateGraph`` model invocation without mutating messages or altering behavior.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage, convert_to_messages
from langchain_core.prompt_values import PromptValue
from langgraph.types import Command

from kleene.hashing import canonical_json_sha256, content_sha256
from kleene.live import LiveAlerts, RuntimeChecks
from kleene.recorder import TaskObserver
from kleene.schema import (
    CoverageGap,
    EvidenceBundle,
    JsonlTraceSink,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolVisibleRecord,
    TransformDecl,
    VerificationReport,
)
from kleene.sdk import plain_text_digest
from kleene.verifier import KleeneVerifier

KLEENE_TOOL_TRANSFORMS_KEY = "kleene_tool_transforms"
KLEENE_PROVENANCE_KEY = "kleene_synthetic_placeholder"
_KNOWN_TRANSFORM_KEYS = (KLEENE_TOOL_TRANSFORMS_KEY, "deerflow_tool_transforms")


def mark_tool_transform(
    message: ToolMessage,
    *,
    kind: str,
    by: str,
    source_content: Any,
    version: str = "1",
) -> ToolMessage:
    """Stamp a declared transform entry onto a ``ToolMessage`` copy."""
    new_kwargs = dict(getattr(message, "additional_kwargs", None) or {})
    trail = list(new_kwargs.get(KLEENE_TOOL_TRANSFORMS_KEY) or [])
    trail.append(
        {
            "kind": kind,
            "by": by,
            "version": version,
            "source_sha256": content_sha256(source_content),
        }
    )
    new_kwargs[KLEENE_TOOL_TRANSFORMS_KEY] = trail
    return message.model_copy(update={"additional_kwargs": new_kwargs})


def _extract_transforms(msg: Any) -> tuple[tuple[TransformDecl, ...], str | None]:
    kwargs = getattr(msg, "additional_kwargs", None)
    if not isinstance(kwargs, dict):
        return (), None
    decls: list[TransformDecl] = []
    first_source: str | None = None
    for key in _KNOWN_TRANSFORM_KEYS:
        raw_trail = kwargs.get(key)
        if not isinstance(raw_trail, list):
            continue
        for entry in raw_trail:
            if not isinstance(entry, dict) or not isinstance(entry.get("kind"), str):
                continue
            src = entry.get("source_sha256")
            if first_source is None and isinstance(src, str) and len(src) == 64:
                first_source = src
            decls.append(
                TransformDecl(
                    kind=entry["kind"],
                    by=str(entry.get("by", "unknown")),
                    version=str(entry.get("version", "1")),
                    source_sha256=src if isinstance(src, str) else None,
                )
            )
    return tuple(decls), first_source


type ToolOutput = ToolMessage | Command | list[ToolMessage | Command]


def tool_result(result: ToolOutput, call_id: str) -> ToolMessage | None:
    """Select the terminator for this execution, ignoring unrelated history in Commands."""
    if isinstance(result, ToolMessage):
        return result
    for item in result if isinstance(result, list) else [result]:
        if isinstance(item, ToolMessage) and item.tool_call_id == call_id:
            return item
        if isinstance(item, Command):
            messages = item.update.get("messages") if isinstance(item.update, dict) else item.update
            if isinstance(messages, list):
                for msg in messages:
                    if isinstance(msg, ToolMessage) and msg.tool_call_id == call_id:
                        return msg
    return None


def observe_tool_calls(msg: AIMessage) -> tuple[ObservedToolCall, ...]:
    """Keep malformed and provider-only calls paired even when arguments are unavailable."""
    calls = [*(msg.tool_calls or ()), *(msg.invalid_tool_calls or ())]
    if not calls:
        raw = (msg.additional_kwargs or {}).get("tool_calls")
        if isinstance(raw, list):
            calls = raw
    observed = []
    for pos, entry in enumerate(calls):
        tc = entry if isinstance(entry, dict) else {}
        function = tc.get("function")
        name, args = tc.get("name"), tc.get("args")
        if isinstance(function, dict):
            name, args = function.get("name"), function.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = None
        elided = not isinstance(args, dict)
        observed.append(
            ObservedToolCall(
                pos,
                str(tc.get("id") or ""),
                str(name or ""),
                "" if elided else canonical_json_sha256(args),
                args_elided=elided,
            )
        )
    return tuple(observed)


def observation_messages(messages: Sequence[Any] | PromptValue) -> list[BaseMessage] | None:
    """Use LangChain's input semantics on an observation copy, never the model's list."""
    try:
        if isinstance(messages, str):
            return [HumanMessage(content=messages)]
        if isinstance(messages, PromptValue):
            return messages.to_messages()
        if not isinstance(messages, Sequence):
            return None
        return convert_to_messages([m if isinstance(m, BaseMessage) else deepcopy(m) for m in messages])
    except Exception:
        # A custom model may accept additional forms. Preserve its normal
        # result or exception and never expose the rejected input in a gap.
        return None


def _extract_call_fields(request: Any) -> tuple[str, str, dict]:
    tc = getattr(request, "tool_call", None)
    if isinstance(tc, dict):
        tc_id = str(tc.get("id") or "")
        name = str(tc.get("name") or "")
        args = tc.get("args", {})
    else:
        tc_id, name, args = "", "", {}
    # A dispatch needs only the ID. Never digest arguments before calling the tool.
    return tc_id, name, args if isinstance(args, dict) else {}


@dataclass
class LangGraphKleene(TaskObserver):
    """Attach Kleene observation directly to a LangGraph ``ToolNode`` + ``StateGraph``."""

    run_id: str = "langgraph-run"
    caller: str = "agent"
    trace_path: str | Path | None = None
    mount_tool_raw: bool = True
    mount_tool_visible: bool = True
    mount_model_physical: bool = True
    bundle: EvidenceBundle = field(default_factory=lambda: EvidenceBundle(framework="langgraph"))
    alerts: LiveAlerts | None = None
    require_sdk: bool = False
    _checks: RuntimeChecks = field(init=False, repr=False)
    _sink: JsonlTraceSink | None = field(default=None, init=False, repr=False)
    _exec_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1), init=False, repr=False)
    _logical_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1), init=False, repr=False)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)
    _dispatch: ContextVar[tuple[int, str] | None] = field(
        default_factory=lambda: ContextVar("kleene_dispatch", default=None), init=False, repr=False
    )

    def delegate(self, task_id: str, *, agent: str | None = None) -> LangGraphKleene:
        """Open an isolated observer inside a delegating tool. Finish it independently before returning."""
        current = self._dispatch.get()
        if current is None:
            raise ValueError("delegate must run inside an observed tool")
        seq, cid = current
        child = LangGraphKleene(
            run_id=self.run_id,
            caller=task_id,
            alerts=self.alerts,
            require_sdk=self.require_sdk,
            mount_tool_raw=self.mount_tool_raw,
            mount_tool_visible=self.mount_tool_visible,
            mount_model_physical=self.mount_model_physical,
        )
        return self._attach(child, task_id, cid, seq, agent)

    def __post_init__(self) -> None:
        self._checks = RuntimeChecks(self.bundle, self._lock, self._emit, self.alerts, self.require_sdk)
        if self.mount_tool_raw:
            self.bundle.mounted_stages.add("tool_raw")
        if self.mount_tool_visible:
            self.bundle.mounted_stages.add("tool_visible")
        if self.mount_model_physical:
            self.bundle.mounted_stages.add("model_physical")
        if self.trace_path is not None:
            try:
                self._sink = JsonlTraceSink.reserve(self.trace_path, framework="langgraph")
                self.trace_path = self._sink.path
                self._sink.write_meta(self.bundle.mounted_stages)
            except (OSError, UnicodeError):
                self._trace_error()

    def _trace_error(self) -> None:
        self._sink = None
        self.bundle.coverage_gaps.append(CoverageGap("TRACE_IO_ERROR", "Trace I/O failed. Recording in memory only."))

    def _emit(self, write: Callable[[JsonlTraceSink], None]) -> None:
        if self._sink is not None:
            try:
                write(self._sink)
            except (OSError, UnicodeError):
                self._trace_error()

    def record_coverage_gap(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        gap = CoverageGap(code=code, message=message, details=dict(details or {}))
        with self._lock:
            self.bundle.coverage_gaps.append(gap)
            self._emit(lambda sink: sink.write_coverage_gap(gap))

    def _observe[T](self, stage: str, capture: Callable[[], T]) -> T | None:
        # A valid LangChain block may contain metadata that cannot be sorted
        # into canonical JSON. Keep application callbacks outside this guard.
        try:
            return capture()
        except (TypeError, ValueError, OverflowError, RecursionError):
            self.record_coverage_gap("PARTIAL_HISTORY", "Cannot encode observation.", details={"stage": stage})
            return None

    def _record_raw(self, seq: int, request: Any, result: ToolOutput) -> None:
        if not self.mount_tool_raw:
            return
        tc_id, name, args = _extract_call_fields(request)
        msg = tool_result(result, tc_id)
        if msg is None:
            self.record_coverage_gap(
                "MISSING_TOOL_TERMINATOR",
                "No matching result in the tool return.",
                details={"exec_seq": seq, "tool_call_id": tc_id, "tool_name": name},
            )
            return
        rec = ToolRawRecord(
            run_id=self.run_id,
            caller=self.caller,
            exec_seq=seq,
            tool_call_id=tc_id,
            tool_name=name,
            args_sha256=canonical_json_sha256(args),
            raw_sha256=content_sha256(msg.content),
            status=str(getattr(msg, "status", None) or "success"),
            delegated=any(c.exec_seq == seq for c in self.bundle.children),
        )
        with self._lock:
            self.bundle.tool_raw.append(rec)
            self._emit(lambda sink: sink.write_tool_raw(rec))
            if any(c.exec_seq == seq for c in self.bundle.children):
                self._receipt(seq, tc_id, "failed" if msg.status == "error" else "completed", msg.content)
        self._checks.tool(rec)
        if self.bundle.children:
            self._checks.boundaries()

    def _record_visible(self, seq: int, request: Any, result: ToolOutput) -> None:
        if not self.mount_tool_visible:
            return
        tc_id, name, _ = _extract_call_fields(request)
        msg = tool_result(result, tc_id)
        if msg is None:
            return
        transforms, src_sha = _extract_transforms(msg)
        rec = ToolVisibleRecord(
            run_id=self.run_id,
            caller=self.caller,
            exec_seq=seq,
            tool_call_id=str(msg.tool_call_id or tc_id),
            tool_name=str(msg.name or name),
            visible_sha256=content_sha256(msg.content),
            source_sha256=src_sha,
            transforms=transforms,
            status=str(getattr(msg, "status", None) or "success"),
        )
        with self._lock:
            self.bundle.tool_visible.append(rec)
            self._emit(lambda sink: sink.write_tool_visible(rec))

    def make_wrap_tool_call(
        self,
        *,
        post_processor: Callable[[Any, ToolOutput], ToolOutput] | None = None,
    ) -> Callable[[Any, Callable[[Any], ToolOutput]], ToolOutput]:
        """Return a ``ToolNode(wrap_tool_call=...)`` hook capturing both ``TOOL_RAW`` and ``TOOL_VISIBLE``."""

        def _wrap(request: Any, handler: Callable[[Any], ToolOutput]) -> ToolOutput:
            seq = next(self._exec_counter)
            token = self._dispatch.set((seq, _extract_call_fields(request)[0]))
            try:
                raw_result = handler(request)
            finally:
                self._dispatch.reset(token)
            self._observe("tool_raw", lambda: self._record_raw(seq, request, raw_result))
            visible_result = post_processor(request, raw_result) if post_processor is not None else raw_result
            self._observe("tool_visible", lambda: self._record_visible(seq, request, visible_result))
            return visible_result

        return _wrap

    def make_awrap_tool_call(
        self,
        *,
        post_processor: Callable[[Any, ToolOutput], ToolOutput | Awaitable[ToolOutput]] | None = None,
    ) -> Callable[[Any, Callable[[Any], Awaitable[ToolOutput]]], Awaitable[ToolOutput]]:
        """Return an async ``ToolNode(awrap_tool_call=...)`` hook capturing ``TOOL_RAW`` and ``TOOL_VISIBLE``."""

        async def _awrap(
            request: Any,
            handler: Callable[[Any], Awaitable[ToolOutput]],
        ) -> ToolOutput:
            seq = next(self._exec_counter)
            token = self._dispatch.set((seq, _extract_call_fields(request)[0]))
            try:
                raw_result = await handler(request)
            finally:
                self._dispatch.reset(token)
            self._observe("tool_raw", lambda: self._record_raw(seq, request, raw_result))
            if post_processor is None:
                visible_result = raw_result
            else:
                maybe = post_processor(request, raw_result)
                visible_result = await maybe if hasattr(maybe, "__await__") else maybe
            self._observe("tool_visible", lambda: self._record_visible(seq, request, visible_result))
            return visible_result

        return _awrap

    def observe_model_messages(
        self,
        messages: Sequence[Any] | PromptValue,
        *,
        logical_call: int | None = None,
        attempt: int = 1,
    ) -> int | None:
        """Record the supplied model input, before provider serialization."""
        if not self.mount_model_physical:
            return
        normalized = observation_messages(messages)
        if normalized is None:
            self.record_coverage_gap("PARTIAL_HISTORY", "Cannot normalize the supplied model input.")
            return None
        call_num = logical_call if logical_call is not None else next(self._logical_counter)
        return self._observe("model_physical", lambda: self._record_model(normalized, call_num, attempt))

    def _record_model(self, normalized: list[BaseMessage], call_num: int, attempt: int) -> int:
        observed: list[ObservedMessage] = []
        for idx, msg in enumerate(normalized):
            role = str(getattr(msg, "type", "unknown"))
            if isinstance(msg, AIMessage):
                calls = observe_tool_calls(msg)
                observed.append(
                    ObservedMessage(
                        index=idx,
                        role="ai",
                        content_sha256=content_sha256(msg.content),
                        tool_calls=calls,
                    )
                )
            elif isinstance(msg, ToolMessage):
                transforms, src_sha = _extract_transforms(msg)
                kwargs = getattr(msg, "additional_kwargs", None) or {}
                observed.append(
                    ObservedMessage(
                        index=idx,
                        role="tool",
                        content_sha256=content_sha256(msg.content),
                        text_sha256=plain_text_digest(msg.content),
                        status=msg.status,
                        tool_call_id=str(msg.tool_call_id or ""),
                        tool_name=str(msg.name or ""),
                        source_sha256=src_sha,
                        transforms=transforms,
                        is_interrupted_placeholder=bool(kwargs.get(KLEENE_PROVENANCE_KEY)),
                    )
                )
            else:
                observed.append(
                    ObservedMessage(
                        index=idx,
                        role=role,
                        content_sha256=content_sha256(getattr(msg, "content", "")),
                    )
                )
        with self._lock:
            rec = ModelPhysicalRecord(
                run_id=self.run_id,
                caller=self.caller,
                logical_call=call_num,
                attempt=attempt,
                messages=tuple(observed),
                visible_count=len(self.bundle.tool_visible),
            )
            self.bundle.model_physical.append(rec)
            self._emit(lambda sink: sink.write_model_physical(rec))
            index = len(self.bundle.model_physical)
        self._checks.request(index)
        return index

    def record_response(self, request_index: int | None, response: Any) -> None:
        """Record finalized usage for a previously observed physical request."""
        self._checks.response(request_index, response)

    def snapshot(self, phase: str, state: Any, *, requested_id: str | None = None) -> None:
        """Record a LangGraph StateSnapshot at save or load, before running any resumed nodes."""
        config = state.config["configurable"]
        history = observation_messages(state.values.get("messages", [])) if "messages" in state.values else None
        messages = (
            None
            if history is None
            else [
                (
                    m.type,
                    m.content,
                    getattr(m, "tool_call_id", None),
                    getattr(m, "tool_calls", None),
                    getattr(m, "name", None),
                    getattr(m, "status", None),
                )
                for m in history
            ]
        )
        thread = config.get("thread_id")
        if not isinstance(thread, str) or not thread:
            raise ValueError("A checkpoint requires a thread ID")
        pending = None
        if state.next is not None:
            # next and tasks are two views of the same work, not additive.
            tasks = [(task.name, task.id) for task in state.tasks]
            if sorted(name for name, _ in tasks) == sorted(state.next):
                pending = tasks
            elif not tasks:
                pending = [(name, None) for name in state.next]
        self.checkpoint(
            phase,
            stream=canonical_json_sha256([thread, config.get("checkpoint_ns", "")]),
            checkpoint_id=config["checkpoint_id"],
            messages=messages,
            pending=pending,
            requested_id=requested_id,
        )

    def sdk_scope(self, request_index: int | None):
        """Bind hooks on a dedicated client to this request, including SDK retries."""
        return self._checks.scope(request_index)

    def wrap_model_invoke(self, model: Any) -> Callable[[Sequence[Any]], Any]:
        """Return a read-only callable wrapping ``model.invoke(messages)``."""

        def _invoke(messages: Sequence[Any]) -> Any:
            index = self.observe_model_messages(messages)
            with self.sdk_scope(index):
                response = model.invoke(messages)
            self.record_response(index, response)
            return response

        return _invoke

    def wrap_model_ainvoke(self, model: Any) -> Callable[[Sequence[Any]], Awaitable[Any]]:
        """Asynchronous equivalent of wrap_model_invoke."""

        async def _ainvoke(messages: Sequence[Any]) -> Any:
            index = self.observe_model_messages(messages)
            with self.sdk_scope(index):
                response = await model.ainvoke(messages)
            self.record_response(index, response)
            return response

        return _ainvoke

    def verify(self) -> VerificationReport:
        """Verify all collected evidence immediately in-process."""
        with self._lock:
            return KleeneVerifier().verify(self.bundle)
