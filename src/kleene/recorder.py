"""Framework-neutral observer. Call at each actual boundary, never infer a missing stage."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from threading import RLock
from typing import Any, Self

from kleene.boundaries import Checkpoint, Compaction, Effect
from kleene.hashing import canonical_json_sha256, content_sha256
from kleene.schema import (
    MAX_TASK_DEPTH,
    ChildTask,
    CoverageGap,
    EvidenceBundle,
    JsonlTraceSink,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    TaskReturn,
    TokenUsage,
    ToolRawRecord,
    ToolStart,
    ToolVisibleRecord,
    TransformDecl,
    VerificationReport,
)
from kleene.sdk import project_request
from kleene.verifier import KleeneVerifier


def assistant(calls: Iterable[tuple[str, str, dict]], content: Any = "") -> ObservedMessage:
    """Project one model decision from (call ID, tool name, arguments) triples."""
    return ObservedMessage(
        0,
        "ai",
        content_sha256(content),
        tuple(ObservedToolCall(i, cid, name, canonical_json_sha256(args)) for i, (cid, name, args) in enumerate(calls)),
    )


def tool_message(call_id: str, content: Any, *, name: str | None = None, status: str | None = None) -> ObservedMessage:
    return ObservedMessage(0, "tool", content_sha256(content), tool_call_id=call_id, tool_name=name, status=status)


class TaskObserver:
    """Common parent/child lifecycle for explicit and LangGraph observers."""

    _binding: tuple[TaskObserver, int | None, ChildTask] | None = None
    _depth: int = 0

    def record_outcome(self, status: str) -> None:
        """Supply the root's observed terminal outcome, independently of the handoff verdict."""
        from kleene.scope import HOST_OUTCOMES

        if status not in HOST_OUTCOMES:
            raise ValueError("Expected a host outcome")
        with self._lock:
            if self.bundle.host_outcome is not None and self.bundle.host_outcome != status:
                raise ValueError("Conflicting terminal outcomes")
            self.bundle.host_outcome = status
            self._emit(lambda s: s.write_meta(self.bundle.mounted_stages, host_outcome=status))

    def checkpoint(self, phase: str, **fields: Any) -> None:
        record = Checkpoint.capture(phase, **fields)
        with self._lock:
            self.bundle.checkpoints.append(record)
            self._emit(lambda s: s.write_checkpoint(record))

    def compact(self, **fields: Any) -> None:
        record = Compaction.capture(**fields)
        with self._lock:
            self.bundle.compactions.append(record)
            self._emit(lambda s: s.write_compaction(record))

    def committed(self, operation: str, receipt: str, *, stream: str) -> None:
        record = Effect.capture(operation, receipt, stream=stream)
        with self._lock:
            self.bundle.effects.append(record)
            self._emit(lambda s: s.write_effect(record))

    def _attach(self, child: Self, task_id: str, call_id: str, exec_seq: int | None, agent: str | None) -> Self:
        with self._lock:
            branch = ChildTask(task_id, call_id, self.run_id, self.caller, agent, exec_seq, child.bundle)
            if self._depth >= MAX_TASK_DEPTH:
                # A child_start here would make the entire trace unreadable.
                # Keep the worker usable independently, without an index in this tree.
                gap = CoverageGap("SUBAGENT_UNSUPPORTED", "Task exceeds the trace depth limit.")
                self.bundle.coverage_gaps.append(gap)
                self._emit(lambda s: s.write_coverage_gap(gap))
                child._binding = (self, None, branch)
                return child
            child._depth = self._depth + 1
            self.bundle.children.append(branch)
            index = len(self.bundle.children)
            child._binding = (self, index, branch)
            child._lock = self._lock
            if hasattr(child, "_checks"):
                child._checks.lock = self._lock
            self._emit(lambda s: s.write_child_start(branch))
            if self._sink is not None:
                child._sink = self._sink.child(index)
                child.trace_path = self.trace_path
                child._emit(lambda s: s.write_meta(child.bundle.mounted_stages))
            return child

    def finish(self, status: str, *, output: Any = None) -> None:
        """Observe the child's terminal state independently of the parent's tool response."""
        if self._binding is None:
            raise ValueError("Use finish on a delegated observer")
        owner, index, branch = self._binding
        with self._lock:
            branch.finish(status, content_sha256(output) if output is not None else None)
            if index is not None:
                owner._emit(lambda s: s.write_child_stop(index, branch))

    def _receipt(self, seq: int, call_id: str, status: str, output: Any) -> None:
        record = TaskReturn(
            self.run_id, self.caller, seq, call_id, status, content_sha256(output) if output is not None else None
        )
        self.bundle.returns.append(record)
        self._emit(lambda s: s.write_task_return(record))

    def verify(self) -> VerificationReport:
        with self._lock:
            return KleeneVerifier().verify(self.bundle)


class Recorder(TaskObserver):
    """Explicit observer for frameworks exposing tool, model, and task callbacks.

    A one-based sequence is assigned at dispatch, before parallel handlers start.
    Only digests and diagnostic metadata are retained. Use opaque IDs.
    """

    def __init__(
        self,
        run_id: str,
        *,
        caller: str = "agent",
        framework: str = "generic",
        trace_path: str | Path | None = None,
        require_sdk: bool = False,
        stages: Iterable[str] = ("tool_raw", "tool_visible", "model_physical"),
    ):
        self.run_id = run_id
        self.caller = caller
        self._lock = RLock()
        self.bundle = EvidenceBundle(framework=framework, mounted_stages=set(stages))
        self._counter = itertools.count(1)
        self._calls: dict[int, ToolStart] = {}
        self._done: set[int] = set()
        self._visible: set[int] = set()
        if require_sdk:
            self.bundle.mounted_stages.add("sdk_request")
        self.trace_path = None
        self._sink = None
        if trace_path is not None:
            self._sink = JsonlTraceSink.reserve(trace_path, framework=framework)
            self.trace_path = self._sink.path
            self._emit(lambda s: s.write_meta(self.bundle.mounted_stages))

    def _emit(self, write: Callable[[JsonlTraceSink], None]) -> None:
        if self._sink is not None:
            try:
                write(self._sink)
            except (OSError, TypeError, ValueError):
                self._sink = None
                self.bundle.coverage_gaps.append(CoverageGap("TRACE_IO_ERROR", "Evidence retained in memory only."))

    def gap(self, code: str = "PARTIAL_HISTORY") -> None:
        with self._lock:
            gap = CoverageGap(code, "This boundary could not be observed.")
            self.bundle.coverage_gaps.append(gap)
            self._emit(lambda s: s.write_coverage_gap(gap))

    def begin(self, call_id: str, name: str, args: dict) -> int:
        with self._lock:
            seq = next(self._counter)
            call = ToolStart(self.run_id, self.caller, seq, call_id, name, canonical_json_sha256(args))
            self._calls[seq] = call
            self.bundle.starts.append(call)
            self._emit(lambda s: s.write_start(call))
            return seq

    def _call(self, seq: int) -> ToolStart:
        if type(seq) is not int or seq not in self._calls:
            raise ValueError("Unknown dispatch")
        return self._calls[seq]

    def raw(self, seq: int, content: Any, *, status: str = "success") -> None:
        with self._lock:
            call = self._call(seq)
            if seq in self._done:
                raise ValueError("Duplicate raw return")
            r = ToolRawRecord(
                self.run_id,
                self.caller,
                seq,
                call.tool_call_id,
                call.tool_name,
                call.args_sha256,
                content_sha256(content),
                status,
                delegated=any(c.exec_seq == seq for c in self.bundle.children),
            )
            self._done.add(seq)
            self.bundle.tool_raw.append(r)
            self._emit(lambda s: s.write_tool_raw(r))

    def visible(
        self,
        seq: int,
        content: Any,
        *,
        status: str = "success",
        call_id: str | None = None,
        name: str | None = None,
        transforms: tuple[TransformDecl, ...] = (),
    ) -> None:
        with self._lock:
            call = self._call(seq)
            if seq in self._visible:
                raise ValueError("Duplicate visible return")
            v = ToolVisibleRecord(
                self.run_id,
                self.caller,
                seq,
                call.tool_call_id if call_id is None else call_id,
                call.tool_name if name is None else name,
                content_sha256(content),
                transforms[0].source_sha256 if transforms else None,
                transforms,
                status,
            )
            self._visible.add(seq)
            self.bundle.tool_visible.append(v)
            self._emit(lambda s: s.write_tool_visible(v))

    def request(self, messages: Iterable[ObservedMessage], *, logical_call: int | None = None, attempt: int = 1) -> int:
        with self._lock:
            idx = len(self.bundle.model_physical) + 1
            req = ModelPhysicalRecord(
                self.run_id,
                self.caller,
                idx if logical_call is None else logical_call,
                attempt,
                tuple(replace(m, index=i) for i, m in enumerate(messages)),
                len(self.bundle.tool_visible),
            )
            self.bundle.model_physical.append(req)
            self._emit(lambda s: s.write_model_physical(req))
            return idx

    def sent(self, index: int, provider: str, body: dict | bytes | str) -> None:
        with self._lock:
            send = project_request(index, provider, body)
            self.bundle.sdk_requests.append(send)
            self._emit(lambda s: s.write_sdk_request(send))

    def usage(self, index: int, inputs: int | None, outputs: int | None, cached: int | None = None) -> None:
        with self._lock:
            record = TokenUsage(index, inputs, outputs, cached)
            self.bundle.token_usage.append(record)
            self._emit(lambda s: s.write_token_usage(record))

    def delegate(self, task_id: str, *, call_id: str, exec_seq: int, agent: str | None = None) -> Recorder:
        if self._call(exec_seq).tool_call_id != call_id:
            raise ValueError("Dispatch ID mismatch")
        child = Recorder(
            self.run_id, caller=task_id, framework=self.bundle.framework, stages=self.bundle.mounted_stages
        )
        return self._attach(child, task_id, call_id, exec_seq, agent)

    def received(self, seq: int, status: str, *, output: Any = None) -> None:
        """Record the unwrapped value read by the parent, not a copy of the child's evidence."""
        with self._lock:
            self._receipt(seq, self._call(seq).tool_call_id, status, output)
