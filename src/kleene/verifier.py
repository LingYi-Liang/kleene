"""Check execution-to-request bindings under the full-history protocol."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from kleene.continuity import check_transitions
from kleene.pairing import Binding, RequestView
from kleene.schema import (
    DirectDelivery,
    EvidenceBundle,
    Finding,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolStart,
    ToolVisibleRecord,
    TransformDecl,
    Verdict,
    VerificationReport,
)
from kleene.sdk import verify_sdk
from kleene.tasks import verify_children


def _unbound(trail: tuple[TransformDecl, ...]) -> bool:
    return bool(trail) and all(
        t.unbound and t.source_sha256 is None and t.kind in ("truncated", "externalized") for t in trail
    )


def _status_changed(before: str | None, after: str | None) -> bool:
    return before in ("success", "error") and after in ("success", "error") and before != after


@dataclass(frozen=True)
class _Execution:
    raw: ToolRawRecord
    visible: ToolVisibleRecord
    # Position in the stage stream, not the launch sequence. A parallel tool
    # with a higher exec_seq can finish first.
    completed: int
    first_request: RequestView | None

    def matches_call(self, call: ObservedToolCall) -> bool:
        return self.raw.tool_name == call.tool_name and (
            call.args_elided
            or self.raw.args_sha256 == call.args_sha256
            or (self.visible.elided_args_sha256 is not None and self.visible.elided_args_sha256 == call.args_sha256)
        )

    def _enveloped(self, msg: ObservedMessage) -> bool:
        return any(t.kind == "structured_tool_result" and t not in self.visible.transforms for t in msg.transforms)

    def _unbound_rewrite(self, msg: ObservedMessage) -> bool:
        # A copied declaration cannot justify a second change. Only a new
        # appended, explicitly recognized legacy transform creates a gap.
        n = len(self.visible.transforms)
        return (
            msg.content_sha256 != self.visible.visible_sha256
            and msg.transforms[:n] == self.visible.transforms
            and _unbound(msg.transforms[n:])
        )

    def matches_output(self, msg: ObservedMessage) -> bool:
        if self._enveloped(msg):
            # The host stamp does not by itself authenticate any new content.
            return self.visible.envelope_sha256 is None or msg.content_sha256 in (
                self.visible.envelope_sha256,
                self.visible.envelope_preview_sha256,
            )
        if self.visible.preview_sha256 is not None and self.visible.preview_sha256 == msg.content_sha256:
            return True
        if self.visible.visible_sha256 == msg.content_sha256:
            return True
        if self._unbound_rewrite(msg):
            return True
        # A carried-forward declaration only explains the change that has
        # already occurred. Require a new transform from the visible output.
        return any(
            t.kind and t.source_sha256 == self.visible.visible_sha256
            for t in msg.transforms
            if t not in self.visible.transforms
        )

    def check(self, view: RequestView, binding: Binding, occurrence: int) -> None:
        details = dict(**binding.location(), exec_seq=self.raw.exec_seq, occurrence=occurrence)
        envelope = self._enveloped(binding.result)
        if self._unbound_rewrite(binding.result):
            view.record(
                "TRANSFORM_SOURCE_UNOBSERVED",
                "No source digest for the request-local transform.",
                severity="UNKNOWN",
                **details,
            )
        preview = self.visible.preview_sha256 == binding.result.content_sha256 or (
            envelope and self.visible.envelope_preview_sha256 == binding.result.content_sha256
        )
        uncertain = (
            preview
            or (envelope and self.visible.envelope_sha256 is None)
            or self.visible.elided_args_sha256 == binding.call.args_sha256
        )
        if uncertain:
            view.record(
                "UNCONFIRMED_REWRITE", "A deterministic host rewrite matches this call.", severity="UNKNOWN", **details
            )
        if uncertain or (envelope and self.visible.envelope_sha256 == binding.result.content_sha256):
            # Compare retries in the same representation only for this exact
            # execution. Wrong paths, edited prefixes and other changes still fail.
            idx = view.turn_at[binding.ai_index]
            original = binding.signature()
            normalized = list(original)
            if preview or (envelope and self.visible.envelope_sha256 == binding.result.content_sha256):
                normalized[4] = self.visible.visible_sha256
            if self.visible.elided_args_sha256 == binding.call.args_sha256:
                normalized[2] = self.raw.args_sha256
            view.turns[idx] = tuple(tuple(normalized) if slot == original else slot for slot in view.turns[idx])
        if _status_changed(self.visible.status, binding.result.status):
            view.record(
                "TOOL_STATUS_DRIFT",
                "The tool's success/error status changed before model delivery.",
                expected_status=self.visible.status,
                delivered_status=binding.result.status,
                **details,
            )
        if not self.matches_output(binding.result):
            view.record(
                "REQUEST_TOOL_RESULT_DRIFT",
                "This result differs from the visible output of the corresponding execution.",
                expected_sha256=self.visible.visible_sha256[:12],
                delivered_sha256=binding.result.content_sha256[:12],
                **details,
            )
        elif not self.matches_call(binding.call):
            view.record(
                "ARGS_RESULT_MISMATCH",
                "The execution and request disagree on tool name or arguments.",
                executed_tool=self.raw.tool_name,
                expected_args_sha256=binding.call.args_sha256[:12],
                actual_exec_args_sha256=self.raw.args_sha256[:12],
                **details,
            )


@dataclass
class _Scope:
    """Isolate execution sequences, retry numbers and history by run and caller."""

    raw: list[ToolRawRecord] = field(default_factory=list)
    direct: list[DirectDelivery] = field(default_factory=list)
    starts: list[ToolStart] = field(default_factory=list)
    visible: list[ToolVisibleRecord] = field(default_factory=list)
    requests: list[RequestView] = field(default_factory=list)
    executions: dict[str, list[_Execution]] = field(default_factory=lambda: defaultdict(list))
    # The first visible record after which an ID cannot be aligned reliably.
    uncertain_from: dict[str, int] = field(default_factory=dict)
    accounted: set[int] = field(default_factory=set)
    previous: RequestView | None = None
    completed_run: bool = False
    restored: dict[str, list[tuple]] = field(default_factory=dict)

    def _uncertain(self, cid: str, boundary: int) -> None:
        self.uncertain_from[cid] = min(self.uncertain_from.get(cid, boundary), boundary)

    def pair_executions(self) -> list[Finding]:
        faults = []
        raw = {r.exec_seq: r for r in self.raw}
        visible = {r.exec_seq: (i, r) for i, r in enumerate(self.visible, 1)}
        boundaries = [v.request.visible_count for v in self.requests]
        ordered = all(type(n) is int and 0 <= n <= len(self.visible) for n in boundaries)
        ordered = ordered and boundaries == sorted(boundaries)
        duplicates = {
            seq
            for records in (self.raw, self.visible)
            for seq, n in Counter(r.exec_seq for r in records).items()
            if n > 1
        }
        missing_visible: set[str] = set()
        for seq in sorted(raw.keys() | visible.keys()):
            source = raw.get(seq)
            index, target = visible.get(seq, (0, None))
            record = source or target
            assert record is not None
            if target and target.tool_call_id in missing_visible:
                self._uncertain(target.tool_call_id, index)
            details = dict(
                run_id=record.run_id,
                caller=record.caller,
                exec_seq=seq,
                tool_name=record.tool_name,
                tool_call_id=record.tool_call_id,
                stage="tool_visible",
            )
            first_request = None
            if index and boundaries and ordered:
                position = bisect_left(boundaries, index)
                if position:
                    details["after_request_index"] = self.requests[position - 1].number
                if position < len(boundaries):
                    first_request = self.requests[position]
                    details["before_request_index"] = first_request.number
            if seq in duplicates or source is None or target is None:
                # Unfinished later work must not erase an earlier contradiction.
                # With only a raw record, the next visible occurrence of this
                # ID is the earliest ambiguous one.
                if target is None:
                    missing_visible.add(record.tool_call_id)
                self._uncertain(record.tool_call_id, index or len(self.visible) + 1)
                if seq in duplicates:
                    faults.append(
                        Finding(
                            "DUPLICATE_EXECUTION_RECORD",
                            "UNKNOWN",
                            "Multiple records share one execution sequence at the same stage.",
                            details,
                        )
                    )
                else:
                    faults.append(
                        Finding(
                            "INCOMPLETE_TOOL_OBSERVATION",
                            "UNKNOWN",
                            "Missing raw or visible observation for this execution.",
                            dict(**details, has_raw=source is not None, has_visible=target is not None),
                        )
                    )
                continue
            if target.tool_call_id != source.tool_call_id or target.tool_name != source.tool_name:
                faults.append(
                    Finding(
                        "TOOL_STAGE_IDENTITY_DRIFT",
                        "FAIL",
                        "The tool identity changed between execution and visible output.",
                        details,
                    )
                )
                self._uncertain(source.tool_call_id, index)
                self._uncertain(target.tool_call_id, index)
                continue
            if _status_changed(source.status, target.status):
                faults.append(
                    Finding(
                        "TOOL_STATUS_DRIFT",
                        "FAIL",
                        "The tool's success/error status changed before visible output.",
                        dict(**details, expected_status=source.status, delivered_status=target.status),
                    )
                )
            if target.visible_sha256 != source.raw_sha256 and not (
                target.source_sha256 == source.raw_sha256
                and any(t.kind and t.source_sha256 == source.raw_sha256 for t in target.transforms)
            ):
                unbound = target.source_sha256 is None and _unbound(target.transforms)
                faults.append(
                    Finding(
                        "TRANSFORM_SOURCE_UNOBSERVED" if unbound else "UNDECLARED_TRANSFORM",
                        "UNKNOWN" if unbound else "FAIL",
                        "The declared transform lacks a source digest."
                        if unbound
                        else "Output changed without a matching transform from the raw result.",
                        dict(**details, raw_sha256=source.raw_sha256[:12], visible_sha256=target.visible_sha256[:12]),
                    )
                )
            self.executions[source.tool_call_id].append(_Execution(source, target, index, first_request))
        return faults

    def _bindings(
        self, view: RequestView, cid: str, slots: list[Binding], available: list[_Execution], *, compacted: bool
    ) -> None:
        # Each same-ID occurrence gets a distinct execution in launch order.
        # Never search the entire run for a digest that happens to match.
        # A legacy prefix could be an earlier run's history. Use the last
        # snapshot to rule out false matches with future executions.
        observed_slots = len(slots)
        if view.request.visible_count is None:
            observed_slots = max(observed_slots, len(self.requests[-1].results.get(cid, ())))
        if observed_slots > len(available):
            view.record(
                "UNOBSERVED_TOOL_RESULT_IN_REQUEST",
                "This history contains more results than observed executions for the call ID.",
                severity="UNKNOWN",
                **slots[0].location(),
                extra_results=observed_slots - len(available),
            )
            # History may predate this run. No safe positional alignment.
            self.accounted.update(e.raw.exec_seq for e in available)
            return

        if len(slots) < len(available):
            if view.request.visible_count is None and view is not self.requests[-1]:
                # Old v1 snapshots lack a completion boundary. A growing history
                # can only establish its prefix until the last request.
                available = available[: len(slots)]
            elif compacted or (self.previous and cid in self.previous.results):
                # A shifted history can hide which occurrence was retained.
                # Check for a contradiction independent of that choice.
                if not compacted and self.previous:
                    view.record(
                        "HISTORY_WINDOW_CHANGED",
                        "A previously visible history window changed.",
                        severity="UNKNOWN",
                        last_seen_request=self.previous.number,
                        **slots[0].location(),
                    )
                # A retained subsequence must still be in execution order.
                # Walk backwards so equal outputs consume distinct occurrences.
                remaining = enumerate(reversed(available))
                for slot in reversed(slots):
                    wrong_status = False
                    for reverse_index, match in remaining:
                        if not (match.matches_output(slot.result) and match.matches_call(slot.call)):
                            continue
                        if _status_changed(match.visible.status, slot.result.status):
                            wrong_status = True
                            continue
                        self.accounted.add(match.raw.exec_seq)
                        match.check(view, slot, len(available) - reverse_index)
                        break
                    else:
                        view.record(
                            "TOOL_STATUS_DRIFT" if wrong_status else "REQUEST_TOOL_RESULT_DRIFT",
                            "No ordered delivery matches the retained results.",
                            **slot.location(),
                        )
                        self.accounted.update(e.raw.exec_seq for e in available)
                        break
                return

        for occurrence, (slot, execution) in enumerate(zip(slots, available, strict=False), 1):
            execution.check(view, slot, occurrence)
            self.accounted.add(execution.raw.exec_seq)

    def _check_placeholder_slots(self, view: RequestView) -> None:
        """Protect the observed prefix when identical calls span an interruption."""
        prior = self.previous
        if not prior or len(prior.turns) > len(view.turns) or not (prior.placeholders or view.placeholders):
            return
        # A shifted window cannot identify the earlier slot by position.
        for old, new in zip(prior.turns, view.turns, strict=False):
            if [s[:4] for s in old] != [s[:4] for s in new]:
                return
        markers = {s[:4] for s in view.signature if s[-1]}
        returned = {s[:4] for s in view.signature if not s[-1]}
        repeated = markers & returned
        for turn, (old, new) in enumerate(zip(prior.turns, view.turns, strict=False), 1):
            for earlier, current in zip(old, new, strict=True):
                if earlier[-1] == current[-1] or current[3] or current[:4] not in repeated:
                    continue
                view.record(
                    "PLACEHOLDER_OCCURRENCE_DRIFT",
                    "A previously observed occurrence changed between a result and an interruption marker.",
                    tool_call_id=current[0],
                    tool_name=current[1],
                    tool_turn=turn,
                    last_seen_request=prior.number,
                )

    def _placeholders(self, view: RequestView, limit: int, *, compacted: bool) -> None:
        if view.request.visible_count is None and view is not self.requests[-1]:
            # A later execution is not evidence that a legacy placeholder
            # displaced it. Only the final snapshot has a complete prefix.
            return
        if not compacted:
            self._check_placeholder_slots(view)
        for placeholder in view.placeholders:
            call = placeholder.call
            cid = call.tool_call_id
            if self.uncertain_from.get(cid, limit + 1) <= limit or cid in view.ambiguous:
                continue
            executed = [e for e in self.executions.get(cid, ()) if e.completed <= limit and e.matches_call(call)]
            # An interrupted older occurrence may legitimately precede a
            # successful execution with the very same arguments.
            actual = sum(
                s.call.tool_name == call.tool_name and s.call.args_sha256 == call.args_sha256
                for s in view.results.get(cid, ())
            )
            if len(executed) > actual:
                seq = executed[actual].raw.exec_seq
                if compacted and seq in self.accounted:
                    # The previous delivery may have left the compacted
                    # window before a later interrupted call reused this ID.
                    continue
                self.accounted.add(seq)
                view.record(
                    "EXECUTED_CALL_REPLACED_WITH_PLACEHOLDER",
                    "An executed call is represented by an interruption placeholder.",
                    exec_seq=seq,
                    **placeholder.location(),
                )

    def _deliveries(self, view: RequestView, limit: int, *, compacted: bool) -> None:
        for cid in view.ambiguous:
            self.accounted.update(e.raw.exec_seq for e in self.executions.get(cid, ()) if e.completed <= limit)
        for cid, slots in view.results.items():
            if self.uncertain_from.get(cid, limit + 1) <= limit or cid in view.ambiguous:
                continue
            eligible = [e for e in self.executions.get(cid, ()) if e.completed <= limit]
            if view.request.visible_count == 0:
                self.restored[cid] = [s.signature() for s in slots]
            elif prefix := self.restored.get(cid):
                # Remove a witnessed pre-run prefix from both the execution
                # and placeholder checks. Keep the original retry signature.
                if [s.signature() for s in slots[: len(prefix)]] == prefix:
                    original = slots
                    slots = view.results[cid] = slots[len(prefix) :]
                    if not slots:
                        if not any(p.call.tool_call_id == cid for p in view.placeholders):
                            # Equal values leave occurrence ownership ambiguous. A distinct
                            # pending result still needs some delivery before the run ends.
                            self.accounted.update(
                                e.raw.exec_seq
                                for e in eligible
                                if not self.completed_run
                                or any(e.matches_call(s.call) and e.matches_output(s.result) for s in original)
                            )
                        continue
            self._bindings(view, cid, slots, eligible, compacted=compacted)
        self._placeholders(view, limit, compacted=compacted)
        if self.previous and not compacted:
            for cid in sorted(self.previous.results.keys() - view.results.keys()):
                if not self.previous.results[cid]:
                    continue
                prior = self.previous.results[cid][-1]
                view.record(
                    "HISTORY_WINDOW_CHANGED",
                    "An earlier tool result is absent from this request.",
                    tool_call_id=cid,
                    tool_name=prior.call.tool_name,
                    last_seen_request=self.previous.number,
                    severity="UNKNOWN",
                )
        if self.previous:
            self.previous.results.clear()
            self.previous.placeholders.clear()
            self.previous.turns = []
            self.previous.turn_at.clear()
        self.previous = view

    def verify(self, *, compacted: bool, mounted: bool, partial: bool, windows: set[int]) -> list[Finding]:
        stage_faults = self.pair_executions()
        if self.starts:
            observed = {r.exec_seq: r for r in self.raw}
            starts = Counter(r.exec_seq for r in self.starts)
            for start in self.starts:
                result = observed.get(start.exec_seq)
                loc = dict(stage="tool_raw", exec_seq=start.exec_seq, tool_call_id=start.tool_call_id)
                if starts[start.exec_seq] != 1 or result is None:
                    stage_faults.append(Finding("PENDING_DISPATCH", "UNKNOWN", "Unresolved tool dispatch.", loc))
                elif (start.tool_call_id, start.tool_name, start.args_sha256) != (
                    result.tool_call_id,
                    result.tool_name,
                    result.args_sha256,
                ):
                    stage_faults.append(Finding("DISPATCH_DRIFT", "FAIL", "Tool identity changed at dispatch.", loc))
        counts = Counter(r.exec_seq for r in self.direct)
        for item in self.direct:
            matches = [e for e in self.executions.get(item.call_id, ()) if e.raw.exec_seq == item.exec_seq]
            loc = dict(stage="direct", exec_seq=item.exec_seq, tool_call_id=item.call_id)
            if len(matches) != 1 or counts[item.exec_seq] != 1:
                stage_faults.append(Finding("DIRECT_UNOBSERVED", "UNKNOWN", "Unresolved direct delivery.", loc))
                continue
            execution = matches[0]
            if execution.visible.visible_sha256 != item.content_sha256:
                stage_faults.append(
                    Finding(
                        "DIRECT_RESULT_DRIFT",
                        "FAIL",
                        "Terminal tool result changed.",
                        dict(
                            loc,
                            expected_sha256=execution.visible.visible_sha256[:12],
                            delivered_sha256=item.content_sha256[:12],
                        ),
                    )
                )
            self.accounted.add(item.exec_seq)
        if not self.requests:
            if mounted:
                stage_faults.append(
                    Finding(
                        "NO_MODEL_PHYSICAL_OBSERVED",
                        "UNKNOWN",
                        "No model request was captured for this execution scope.",
                    )
                )
            return stage_faults

        previous_limit = 0
        retries: dict[int, list[tuple]] = {}
        remaining = Counter(v.request.logical_call for v in self.requests)
        attempts: set[tuple[int, int]] = set()
        valid = True
        last = self.requests[-1]
        last.partial = partial
        last.parse()
        for view in self.requests:
            req = view.request
            if view is not last:
                view.partial = partial
                view.parse()
            limit = req.visible_count
            if limit is None:
                limit = len(self.visible)
            elif type(limit) is not int or not previous_limit <= limit <= len(self.visible):
                view.record(
                    "INVALID_OBSERVATION_BOUNDARY",
                    "The recorded number of visible results is inconsistent.",
                    severity="UNKNOWN",
                )
                valid = False
                continue
            previous_limit = limit
            if (req.logical_call, req.attempt) in attempts:
                view.record(
                    "DUPLICATE_REQUEST_RECORD", "A request attempt was observed more than once.", severity="UNKNOWN"
                )
            attempts.add((req.logical_call, req.attempt))
            shifted = compacted or view.number in windows
            self._deliveries(view, limit, compacted=shifted)
            baseline = retries.setdefault(req.logical_call, view.turns)
            if baseline != view.turns:
                retained_suffix = not view.turns or baseline[-len(view.turns) :] == view.turns
                if not retained_suffix:
                    view.record(
                        "RETRY_BINDING_DRIFT", "Tool bindings changed between attempts of the same logical call."
                    )
                elif not shifted and not any(f.code == "HISTORY_WINDOW_CHANGED" for f in view.findings):
                    view.record(
                        "HISTORY_WINDOW_CHANGED",
                        "Retry omitted an older prefix of complete tool turns.",
                        severity="UNKNOWN",
                    )
            # A long run already retains its message snapshots. Discard
            # derived pairings once neither history nor retry needs them.
            remaining[req.logical_call] -= 1
            if not remaining[req.logical_call]:
                del retries[req.logical_call]
            view.signature = []

        if valid and mounted and not compacted:
            for cid, items in self.executions.items():
                for e in items:
                    if cid in self.uncertain_from or e.raw.exec_seq in self.accounted:
                        continue
                    details = dict(exec_seq=e.raw.exec_seq, tool_name=e.raw.tool_name, tool_call_id=cid)
                    if e.completed > previous_limit:
                        stage_faults.append(
                            Finding(
                                "NO_REQUEST_AFTER_EXECUTION",
                                "UNKNOWN",
                                "No request after tool completion was observed.",
                                details,
                            )
                        )
                    elif e.first_request and e.first_request.number in windows:
                        e.first_request.record(
                            "COMPACTED_BEFORE_DELIVERY",
                            "No independent delivery before compaction.",
                            severity="UNKNOWN",
                            **details,
                        )
                    else:
                        (e.first_request or last).record(
                            "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST",
                            "An executed result was never delivered to an observed request.",
                            **details,
                        )
        return [*stage_faults, *(f for view in self.requests for f in view.findings)]


class KleeneVerifier:
    """Verify a trace, preserving independent violations even if other evidence is missing."""

    REQUIRED_STAGES = frozenset({"tool_raw", "tool_visible", "model_physical"})

    def verify(self, bundle: EvidenceBundle) -> VerificationReport:
        findings = [Finding(g.code, "UNKNOWN", g.message, dict(g.details)) for g in bundle.coverage_gaps]
        missing_stages = sorted(self.REQUIRED_STAGES - bundle.mounted_stages)
        if missing_stages:
            findings.append(
                Finding(
                    "MISSING_OBSERVER_STAGE",
                    "UNKNOWN",
                    "One or more required observers were not mounted.",
                    {"missing_stages": missing_stages},
                )
            )
        scopes: dict[tuple[str, str], _Scope] = defaultdict(_Scope)
        for raw in bundle.tool_raw:
            scopes[raw.run_id, raw.caller].raw.append(raw)
        for visible in bundle.tool_visible:
            scopes[visible.run_id, visible.caller].visible.append(visible)
        for item in bundle.direct:
            scopes[item.run_id, item.caller].direct.append(item)
        for start in bundle.starts:
            scopes[start.run_id, start.caller].starts.append(start)
        for i, req in enumerate(bundle.model_physical, 1):
            scopes[req.run_id, req.caller].requests.append(RequestView(i, req))

        if not scopes and not missing_stages:
            findings.append(Finding("NO_MODEL_PHYSICAL_OBSERVED", "UNKNOWN", "No model request was captured."))
        windows = {c.request_index for c in bundle.compactions if c.request_index is not None}
        windows.update(w.request_index for w in bundle.windows)
        for (run_id, caller), scope in scopes.items():
            scope.completed_run = bundle.host_outcome == "completed" and len(scopes) == 1
            gaps = {
                g.code
                for g in bundle.coverage_gaps
                if g.details.get("run_id", run_id) == run_id and g.details.get("caller", caller) == caller
            }
            partial = "PARTIAL_HISTORY" in gaps
            findings.extend(
                scope.verify(
                    compacted=partial or "COMPACTION_UNSUPPORTED" in gaps,
                    mounted=not missing_stages and "UNREADABLE_TRACE" not in gaps,
                    partial=partial,
                    windows=windows,
                )
            )

        findings.extend(verify_sdk(bundle))
        findings.extend(check_transitions(bundle))
        findings.sort(key=_order)
        children = ()
        if bundle.children or bundle.returns or any(r.delegated for r in bundle.tool_raw):
            nested, children = verify_children(bundle, self.verify)
            findings.extend(nested)
        verdict = (
            Verdict.FAIL
            if any(f.severity == "FAIL" for f in findings)
            else (Verdict.UNKNOWN if findings else Verdict.PASS)
        )
        stats = dict(
            tool_raw=len(bundle.tool_raw),
            tool_visible=len(bundle.tool_visible),
            model_physical=len(bundle.model_physical),
            coverage_gaps=len(bundle.coverage_gaps),
        )
        sdk_requests = {
            r.request_index for r in bundle.sdk_requests if 1 <= r.request_index <= len(bundle.model_physical)
        }
        return VerificationReport(verdict, tuple(findings), stats, len(sdk_requests), bundle.host_outcome, children)


def _order(finding: Finding) -> tuple[int, int, int]:
    if finding.severity != "FAIL":
        return (0, 0, 0)
    details = finding.details
    if details.get("stage") == "sdk_request":
        return (2 * details["request_index"], 1, details.get("send_index", 0))
    if details.get("stage") == "tool_visible":
        return (2 * details.get("after_request_index", 0) + 1, 0, 0)
    return (2 * details.get("request_index", 0), 0, details.get("message_index", 0))
