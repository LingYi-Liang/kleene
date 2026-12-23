"""Read local JSONL in append order. Keep offsets instead of retaining every model history."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from threading import RLock
from typing import BinaryIO

from kleene.live import LiveAlerts, RuntimeChecks
from kleene.schema import EvidenceBundle, TokenUsage, append_line
from kleene.sdk import check_send


def _replay_context(
    stream: BinaryIO, data: EvidenceBundle, *, follow: bool
) -> tuple[int, set[int], dict[int, int] | None]:
    """Preflight only the existing prefix, even if a writer keeps appending."""
    counts: dict[int, TokenUsage] = {}
    conflicts = set()
    visible = []
    boundaries = []
    size = stream.seek(0, 2)
    stream.seek(0)
    while stream.tell() < size:
        line = stream.readline(size - stream.tell())
        if not line or (follow and not line.endswith(b"\n")):
            break
        # The normal writer groups gaps after all requests. Keep this pass
        # bounded to metadata rather than retaining past message histories.
        if not line.strip():
            continue
        try:
            record = json.loads(line.decode("utf-8-sig"))
            if isinstance(record, dict) and (record.get("scope") or record.get("record_type") == "child_stop"):
                # The replay pass resolves these against the owning child_start.
                continue
            single = EvidenceBundle()
            kind = append_line(single, line.decode("utf-8-sig"))
        except (ValueError, RecursionError):
            # The replay pass will stop at the bad line after emitting valid
            # evidence from the prefix. Do not use later records to fill in gaps.
            break
        if kind == "coverage_gap":
            data.coverage_gaps.extend(single.coverage_gaps)
        elif kind == "tool_visible":
            visible.append(single.tool_visible[0].exec_seq)
        elif kind == "model_physical":
            req = single.model_physical[0]
            boundaries.append((req.visible_count, req.logical_call))
        elif kind == "token_usage":
            usage = single.token_usage[0]
            if usage.input_tokens is None and usage.output_tokens is None:
                continue
            if counts.setdefault(usage.request_index, usage) != usage:
                conflicts.add(usage.request_index)
    stream.seek(0)
    if not boundaries:
        return size, conflicts, None
    # Whole-bundle serialization groups all tools before all model inputs.
    # Assign each visible return to the preceding model decision. A batch
    # predating the first snapshot counts at most once; unknown boundaries
    # cannot establish distinct rounds.
    turns = {}
    start, prior = 0, 0
    for end, logical in [*boundaries, (len(visible), 0)]:
        if end is None or not start <= end <= len(visible):
            return size, conflicts, {}
        for seq in visible[start:end]:
            turns[seq] = prior
        start, prior = end, logical
    return size, conflicts, turns


def watch_trace(path: Path, alerts: LiveAlerts, *, follow: bool = False, idle_timeout: float | None = None) -> int:
    """Return 1 for confirmed live alerts, 2 for unreadable evidence and 0 otherwise.

    A quiet monitor does not certify a complete run. Use verify after collection.
    """
    if idle_timeout is not None and idle_timeout <= 0:
        raise ValueError("Expected a positive timeout")
    checks = RuntimeChecks(EvidenceBundle(), RLock(), lambda _: None, alerts)
    try:
        return _replay(path, checks, follow, idle_timeout)
    except KeyboardInterrupt:
        if checks.has_failure:
            return 1
        raise


def _replay(path: Path, checks: RuntimeChecks, follow: bool, idle_timeout: float | None) -> int:
    data = checks.bundle
    offsets = []
    scope = None
    dirty = False

    def flush() -> None:
        nonlocal dirty
        if dirty:
            checks.boundaries(include_internal=True)
            dirty = False

    def incomplete(message: str) -> int:
        # A broken tail cannot undo a contradiction in the committed prefix.
        flush()
        if checks.has_failure:
            return 1
        raise ValueError(message)

    with path.open("rb") as stream:
        size, conflicts, turns = _replay_context(stream, data, follow=follow)
        last = time.monotonic()
        while True:
            offset = stream.tell()
            line = stream.readline()
            if follow and not line.endswith(b"\n"):
                # Report completed handoffs before waiting for more data. The
                # uncommitted tail remains outside the evidence until newline.
                flush()
                if path.stat().st_size < offset:
                    return incomplete("Trace was truncated")
                if idle_timeout is not None and time.monotonic() - last >= idle_timeout:
                    if line:
                        return incomplete("Incomplete final line")
                    break
                stream.seek(offset)
                time.sleep(0.05)
                continue
            if not line:
                break
            last = time.monotonic()
            if not line.strip():
                continue
            try:
                kind = append_line(data, line.decode("utf-8-sig"))
            except ValueError:
                return incomplete("Invalid trace record")
            dirty = True
            if (kind == "meta" and data.host_outcome is not None) or kind in ("effect", "checkpoint", "compaction"):
                flush()
            if kind == "coverage_gap" and stream.tell() <= size:
                data.coverage_gaps.pop()
            if kind in ("tool_raw", "tool_visible", "model_physical"):
                record = getattr(data, kind)[-1]
                key = (record.run_id, record.caller)
                if scope is not None and key != scope:
                    return incomplete("Expected a single run and caller")
                scope = key
            if kind == "tool_raw":
                raw = data.tool_raw[-1]
                if turns is None or stream.tell() > size:
                    checks.tool(raw)
                elif raw.exec_seq in turns or offsets:
                    checks.tool(raw, logical_call=turns.get(raw.exec_seq))
            elif kind == "model_physical":
                offsets.append(offset)
                checks.check_request(len(offsets), data.model_physical.pop())
            elif kind == "token_usage":
                usage = data.token_usage.pop()
                if usage.request_index > len(offsets):
                    return incomplete("Unknown usage reference")
                if usage.request_index not in conflicts:
                    checks.charge(usage)
            elif kind == "sdk_request":
                send = data.sdk_requests.pop()
                index = send.request_index
                if not 1 <= index <= len(offsets):
                    return incomplete("Unknown SDK reference")
                # Concurrent model calls may complete out of order.
                cursor = stream.tell()
                stream.seek(offsets[index - 1])
                source = EvidenceBundle(coverage_gaps=list(data.coverage_gaps))
                append_line(source, stream.readline().decode("utf-8-sig"))
                stream.seek(cursor)
                fault = check_send(source, replace(send, request_index=1))
                if fault and fault.severity == "FAIL":
                    checks.problem(index, fault.code)
    flush()
    return int(checks.has_failure)
