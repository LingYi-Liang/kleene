"""Pair a complete model request within each assistant turn.

Arrival order of parallel results is irrelevant. A new assistant turn opens a
fresh set of IDs. No result can be silently skipped or consumed twice.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from kleene.schema import EvidenceBundle, Finding, ModelPhysicalRecord, ObservedMessage, ObservedToolCall


def partial_history(bundle: EvidenceBundle, req: ModelPhysicalRecord) -> bool:
    """An incomplete projection is local to its recorded run and caller."""
    return any(
        g.code == "PARTIAL_HISTORY"
        and g.details.get("run_id", req.run_id) == req.run_id
        and g.details.get("caller", req.caller) == req.caller
        for g in bundle.coverage_gaps
    )


@dataclass(frozen=True)
class Binding:
    ai_index: int
    call: ObservedToolCall
    result: ObservedMessage

    def location(self) -> dict[str, Any]:
        return {
            "message_index": self.ai_index,
            "ai_msg_index": self.ai_index,
            "tool_message_index": self.result.index,
            "position": self.call.position,
            "tool_call_id": self.call.tool_call_id,
            "tool_name": self.call.tool_name,
        }

    def signature(self) -> tuple:
        return (
            self.call.tool_call_id,
            self.call.tool_name,
            self.call.args_sha256,
            self.call.args_elided,
            self.result.content_sha256,
            self.result.is_interrupted_placeholder,
        )


@dataclass
class RequestView:
    number: int
    request: ModelPhysicalRecord
    findings: list[Finding] = field(default_factory=list)
    results: dict[str, list[Binding]] = field(default_factory=lambda: defaultdict(list))
    placeholders: list[Binding] = field(default_factory=list)
    signature: list[tuple] = field(default_factory=list)
    turns: list[tuple] = field(default_factory=list)
    turn_at: dict[int, int] = field(default_factory=dict)
    ambiguous: set[str] = field(default_factory=set)
    partial: bool = False

    def record(self, code: str, message: str, *, severity: str = "FAIL", **details: Any) -> None:
        req = self.request
        self.findings.append(
            Finding(
                code,
                severity,
                message,
                {
                    "run_id": req.run_id,
                    "caller": req.caller,
                    "request_index": self.number,
                    "logical_call": req.logical_call,
                    "attempt": req.attempt,
                    "stage": "model_physical",
                    **details,
                },
            )
        )

    def parse(self) -> None:
        messages = self.request.messages
        i = 0
        while i < len(messages):
            msg = messages[i]
            i += 1
            if msg.role == "tool":
                self._extra(msg, duplicate=False)
                continue
            if msg.role == "ai" and not msg.tool_calls and self.request.visible_count is None:
                # Older adapters omitted raw provider and invalid tool calls.
                # The adjacent result alone cannot prove a broken handoff.
                while i < len(messages) and messages[i].role == "tool":
                    cid = messages[i].tool_call_id or ""
                    self.ambiguous.add(cid)
                    self.record(
                        "UNRECORDED_CALL_SHAPE",
                        "The older trace may omit the issuing tool call.",
                        severity="UNKNOWN",
                        tool_call_id=cid,
                        message_index=msg.index,
                    )
                    i += 1
                continue
            if msg.role != "ai" or not msg.tool_calls:
                continue
            outputs: dict[str, deque[ObservedMessage]] = defaultdict(deque)
            while i < len(messages) and messages[i].role == "tool":
                output = messages[i]
                outputs[output.tool_call_id or ""].append(output)
                i += 1
            start = len(self.signature)
            self.turn_at[msg.index] = len(self.turns)
            self._turn(msg, outputs)
            # A retry can present parallel calls in any order. Keep the
            # response boundary so splitting one batch into turns is visible.
            self.turns.append(tuple(sorted(self.signature[start:])))

    def _extra(self, msg: ObservedMessage, *, duplicate: bool) -> None:
        self.record(
            "DUPLICATE_TOOL_RESULT" if duplicate else "ORPHAN_TOOL_RESULT",
            "A call has more than one result in the same turn."
            if duplicate
            else "A tool result has no owning call in the preceding assistant turn.",
            severity="UNKNOWN" if self.partial else "FAIL",
            message_index=msg.index,
            tool_call_id=msg.tool_call_id,
            tool_name=msg.tool_name,
        )

    def _turn(self, msg: ObservedMessage, outputs: dict[str, deque[ObservedMessage]]) -> None:
        counts = Counter(c.tool_call_id for c in msg.tool_calls)
        if len(msg.tool_calls) == 1 and len(outputs) == 1 and not self.partial:
            call = msg.tool_calls[0]
            returned, batch = next(iter(outputs.items()))
            if call.tool_call_id and returned and call.tool_call_id != returned and len(batch) == 1:
                self.record(
                    "TOOL_RESULT_ID_MISMATCH",
                    "The only call and result carry different IDs.",
                    message_index=msg.index,
                    tool_message_index=batch[0].index,
                    tool_name=call.tool_name,
                    expected_call_id=call.tool_call_id,
                    tool_call_id=returned,
                )
                return
        for call in msg.tool_calls:
            cid = call.tool_call_id
            location = dict(message_index=msg.index, tool_call_id=cid, tool_name=call.tool_name, position=call.position)
            if not cid or counts[cid] > 1:
                self.ambiguous.add(cid)
                self.record(
                    "AMBIGUOUS_CALL_ID",
                    "A turn needs a distinct ID for each parallel call.",
                    severity="UNKNOWN",
                    **location,
                )
                outputs.pop(cid, None)
                continue
            if not outputs.get(cid):
                self.record(
                    "MISSING_TOOL_RESULT",
                    "No adjacent tool result was observed for this call.",
                    severity="UNKNOWN",
                    **location,
                )
                continue
            if len(outputs[cid]) > 1:
                # Do not choose a result. Only a complete projection can
                # establish that no intervening call was omitted.
                self.ambiguous.add(cid)
                self._extra(outputs.pop(cid)[1], duplicate=True)
                continue
            result = outputs[cid].popleft()
            binding = Binding(msg.index, call, result)
            self.signature.append(binding.signature())
            if result.tool_name and result.tool_name != call.tool_name:
                self.record(
                    "TOOL_RESULT_NAME_MISMATCH",
                    "The result names a different tool than the call.",
                    result_tool_name=result.tool_name,
                    **binding.location(),
                )
            if result.is_interrupted_placeholder:
                self.placeholders.append(binding)
            else:
                if call.args_elided:
                    self.record(
                        "UNVERIFIED_ARGUMENTS",
                        "The request omits the original arguments.",
                        severity="UNKNOWN",
                        **binding.location(),
                    )
                self.results[cid].append(binding)
        for cid, remaining in outputs.items():
            for result in remaining:
                self._extra(result, duplicate=cid in counts)
