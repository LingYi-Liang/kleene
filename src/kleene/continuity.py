"""Evidence checks for state transitions, independent of answer quality and prompt rendering."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from typing import Any

from kleene.boundaries import Checkpoint, Compaction, Effect
from kleene.schema import EvidenceBundle, Finding


def _effects(events: list[Effect]) -> list[Finding]:
    receipts = defaultdict(set)
    faults = []
    for index, event in enumerate(events, 1):
        key = (event.stream, event.operation)
        known = receipts[key]
        if known and event.receipt not in known:
            faults.append(
                Finding(
                    "DUPLICATE_EFFECT",
                    "FAIL",
                    "Distinct commits for one once-only operation.",
                    dict(stage="commit", event_index=index),
                )
            )
        known.add(event.receipt)
    return faults


def _resume(events: list[Checkpoint], previous: list[Checkpoint] | None = None) -> list[Finding]:
    saves = defaultdict(set)
    findings = []
    for event in previous or ():
        if event.phase == "save":
            saves[event.stream, event.checkpoint_id].add(event)
    for index, item in enumerate(events, 1):
        key = (item.stream, item.checkpoint_id)
        details = dict(stage="checkpoint", event_index=index)
        if item.phase == "save":
            saves[key].add(item)
            continue
        if item.phase == "rejected":
            findings.append(Finding("RESUME_REJECTED", "UNKNOWN", "The host rejected this restore.", details))
            continue
        if item.requested_id is not None and item.checkpoint_id != item.requested_id:
            findings.append(Finding("RESUME_CHECKPOINT_DRIFT", "FAIL", "A different checkpoint was restored.", details))
            continue
        if len(saves[key]) != 1:
            findings.append(
                Finding("CHECKPOINT_UNOBSERVED", "UNKNOWN", "The saved checkpoint is missing or ambiguous.", details)
            )
            continue
        original = next(iter(saves[key]))
        if item.messages is not None and original.messages is not None and item.messages != original.messages:
            findings.append(
                Finding(
                    "RESUME_HISTORY_DRIFT",
                    "FAIL",
                    "Restored history differs from the selected snapshot.",
                    dict(details, expected_count=len(original.messages), delivered_count=len(item.messages)),
                )
            )
        if (
            item.pending is not None
            and original.pending is not None
            and Counter(item.pending) != Counter(original.pending)
        ):
            findings.append(
                Finding(
                    "RESUME_PENDING_DRIFT",
                    "FAIL",
                    "Pending work changed during restoration.",
                    dict(details, expected_count=len(original.pending), delivered_count=len(item.pending)),
                )
            )
        if None in (item.messages, original.messages, item.pending, original.pending):
            findings.append(Finding("RESUME_PARTIAL", "UNKNOWN", "History or pending work was not observed.", details))
    return findings


def verify_resume(saved: EvidenceBundle, resumed: EvidenceBundle) -> dict[str, Any]:
    """Check the exact resume boundary on two traces, without conflating the runs' request numbers."""
    findings = _resume(resumed.checkpoints, saved.checkpoints)
    commits = [e for b in (saved, resumed) for node in b.walk() for e in node.effects]
    findings.extend(_effects(commits))
    if not any(e.phase in ("load", "rejected") for e in resumed.checkpoints):
        findings.append(Finding("CHECKPOINT_UNOBSERVED", "UNKNOWN", "No restore boundary was observed."))
    if any(g.code in ("TRACE_IO_ERROR", "UNREADABLE_TRACE") for b in (saved, resumed) for g in b.coverage_gaps):
        findings.append(Finding("UNREADABLE_TRACE", "UNKNOWN", "A trace was not fully captured."))
    paired = bool(
        {(r.stream, r.checkpoint_id) for r in saved.checkpoints if r.phase == "save"}
        & {(r.stream, r.checkpoint_id) for r in resumed.checkpoints if r.phase == "load"}
    )
    if not paired and not findings:
        findings.append(Finding("CHECKPOINT_UNOBSERVED", "UNKNOWN", "No matching restore across traces."))
    return dict(
        verdict="FAIL" if any(f.severity == "FAIL" for f in findings) else ("UNKNOWN" if findings else "PASS"),
        scope="checkpoint_restore",
        findings=[asdict(f) for f in findings],
        saves=sum(e.phase == "save" for e in saved.checkpoints),
        loads=sum(e.phase == "load" for e in resumed.checkpoints),
        commits=len(commits),
    )


def _ordered_partition(before: tuple, selected: tuple, kept: tuple) -> bool | None:
    """Can two order-preserving streams consume every original occurrence exactly once?"""
    if before == selected + kept:
        return True
    # When both next values match, preserve both choices. Picking one greedily
    # loses valid partitions. Cap work for highly repetitive large histories.
    positions = {0}
    budget = 1_000_000
    for offset, value in enumerate(before):
        budget -= len(positions)
        if budget < 0:
            return None
        following = set()
        for i in positions:
            j = offset - i
            if i < len(selected) and value == selected[i]:
                following.add(i + 1)
            if j < len(kept) and value == kept[j]:
                following.add(i)
        if not following:
            return False
        positions = following
    return len(selected) in positions


def _compact(item: Compaction, index: int, requests: int, require_inputs: bool) -> list[Finding]:
    faults = []
    loc = dict(
        stage="compaction",
        event_index=index,
        compacted_message_count=item.source_count,
        kept_message_count=item.kept_count,
    )
    if item.request_index is not None:
        loc["request_index"] = item.request_index
    if len(item.sources) != item.source_count or (item.kept is not None and len(item.kept) != item.kept_count):
        faults.append(
            Finding("COMPACTION_COUNT_DRIFT", "FAIL", "Compaction counts disagree with observed messages.", loc)
        )
    if item.before is not None and item.kept is not None:
        if Counter(item.before) != Counter(item.sources) + Counter(item.kept):
            faults.append(
                Finding("COMPACTION_PARTITION_DRIFT", "FAIL", "A message was lost, duplicated or replaced.", loc)
            )
        else:
            valid_order = _ordered_partition(item.before, item.sources, item.kept)
            if valid_order is False:
                faults.append(
                    Finding(
                        "COMPACTION_ORDER_CHANGED",
                        "FAIL" if item.preserve_order else "UNKNOWN",
                        "The selected and retained streams cannot preserve the original order.",
                        loc,
                    )
                )
            elif valid_order is None:
                faults.append(Finding("COMPACTION_PARTIAL", "UNKNOWN", "Ordering could not be resolved.", loc))
    if item.kept is not None and Counter(item.required) - Counter(item.kept):
        faults.append(Finding("COMPACTION_REQUIRED_LOST", "FAIL", "Required context was not retained.", loc))
    if item.stored is not None and item.summary != item.stored:
        faults.append(
            Finding(
                "COMPACTION_SUMMARY_DRIFT",
                "FAIL",
                "The new summary did not reach stored state.",
                dict(loc, expected_sha256=item.summary[:12], delivered_sha256=item.stored[:12]),
            )
        )
    if item.summary_inputs is not None and item.summary_inputs != item.sources:
        faults.append(Finding("COMPACTION_INPUT_DRIFT", "FAIL", "Summarizer input differs from the selection.", loc))
    if (
        item.before is None
        or item.kept is None
        or item.stored is None
        or (item.request_index is not None and item.request_index > requests)
        or (require_inputs and item.summary_inputs is None)
    ):
        faults.append(Finding("COMPACTION_PARTIAL", "UNKNOWN", "The transition is only partially observed.", loc))
    return faults


def check_transitions(b: EvidenceBundle) -> list[Finding]:
    findings = _resume(b.checkpoints)
    findings.extend(_effects(b.effects))
    # Match only application-declared once-only operations. A retry with the
    # same durable receipt, even if observed by a parent too, is still one commit.
    seen = defaultdict(set)
    for e in b.effects:
        seen[e.stream, e.operation].add(e.receipt)
    for index, child in enumerate(b.children, 1):
        local = defaultdict(set)
        for task in child.evidence.walk():
            for e in task.effects:
                local[e.stream, e.operation].add(e.receipt)
        for key, ids in local.items():
            if seen[key] and ids - seen[key]:
                findings.append(
                    Finding(
                        "DUPLICATE_EFFECT",
                        "FAIL",
                        "One operation has distinct commits across branches.",
                        dict(stage="commit", task_path=str(index), child_task=child.task_id),
                    )
                )
            seen[key].update(ids)
    # A host notification may arrive before the model request, or after the
    # run stops. Never join solely by arrival order or by summary text alone.
    unmatched = set(range(len(b.windows)))
    matches = defaultdict(list)
    for j, w in enumerate(b.windows):
        matches[w.stored].append(j)
    counts = Counter(c.summary for c in b.compactions)
    for i, c in enumerate(b.compactions, 1):
        if (
            c.before is None
            and c.stored is None
            and c.kept is None
            and c.request_index is None
            and counts[c.summary] == 1
            and len(matches[c.summary]) == 1
        ):
            j = matches[c.summary][0]
            w = b.windows[j]
            # Other middleware can rewrite state inside this window. A mismatch
            # without a stable boundary is not enough to attribute a fault.
            if c.kept_count == len(w.kept) and Counter(w.before) == Counter(c.sources) + Counter(w.kept):
                c = replace(c, before=w.before, kept=w.kept, stored=w.stored, request_index=w.request_index)
                unmatched.remove(j)
        findings.extend(_compact(c, i, len(b.model_physical), "summary_inputs" in b.mounted_stages))
    for index in sorted(unmatched):
        findings.append(
            Finding(
                "COMPACTION_PARTIAL",
                "UNKNOWN",
                "Unmatched change to stored summary.",
                dict(stage="compaction", request_index=b.windows[index].request_index),
            )
        )
    return findings


def transition_counts(b: EvidenceBundle) -> dict[str, int]:
    return dict(
        compactions=len(b.compactions),
        summary_inputs_observed=sum(c.summary_inputs is not None for c in b.compactions),
        checkpoints=sum(c.phase == "save" for c in b.checkpoints),
        restores=sum(c.phase == "load" for c in b.checkpoints),
        rejections=sum(c.phase == "rejected" for c in b.checkpoints),
        commits=len(b.effects),
    )
