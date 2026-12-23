"""Verify parent/child handoffs by occurrence, never by matching a convenient result."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

from kleene.schema import ChildTask, EvidenceBundle, Finding, TaskReturn, VerificationReport
from kleene.usage import usage_summary


def _identity(item: ChildTask | TaskReturn) -> tuple[str, str, str]:
    if isinstance(item, ChildTask):
        return item.parent_run_id, item.parent_caller, item.call_id
    return item.run_id, item.caller, item.call_id


def _handoff(child: ChildTask, receipt: TaskReturn | None, ambiguous: bool) -> Finding | None:
    details = dict(child_task=child.task_id, tool_call_id=child.call_id, stage="task_return")
    if receipt:
        details["exec_seq"] = receipt.exec_seq
    if ambiguous:
        return Finding("CHILD_AMBIGUOUS", "UNKNOWN", "Cannot uniquely associate the execution and its caller.", details)
    if receipt is None or not child.status or receipt.status in ("unknown", "polling_timed_out"):
        return Finding("CHILD_INCOMPLETE", "UNKNOWN", "A terminal event or parent receipt is missing.", details)
    if receipt.status != child.status:
        # Cancellation and deadline races do not establish a wrong binding.
        if {child.status, receipt.status} & {"cancelled", "timed_out", "aborted"}:
            return Finding("CHILD_INCOMPLETE", "UNKNOWN", "Terminal notifications cannot be reconciled.", details)
        return Finding(
            "CHILD_STATUS_DRIFT",
            "FAIL",
            "The child's final status and the parent's receipt disagree.",
            dict(details, expected_status=child.status, delivered_status=receipt.status),
        )
    if child.status != "completed":
        # Only terminal status is in scope when the task produced no answer.
        return None
    if not child.output_sha256 or not receipt.result_sha256:
        return Finding(
            "CHILD_OUTPUT_UNOBSERVED", "UNKNOWN", "One side of the returned result was not measured.", details
        )
    if child.output_sha256 != receipt.result_sha256:
        return Finding(
            "CHILD_RESULT_DRIFT",
            "FAIL",
            "Returned result differs from the independent child output.",
            dict(details, expected_sha256=child.output_sha256[:12], delivered_sha256=receipt.result_sha256[:12]),
        )
    return None


def _task_usage(child: ChildTask, receipt: TaskReturn | None) -> dict[str, Any]:
    """The parent snapshot duplicates (and can cover more than) child request usage."""
    usage = usage_summary(child.evidence)
    fields = ("input_tokens", "output_tokens")
    if receipt and any(getattr(receipt, k) is not None for k in fields):
        values = {k: getattr(receipt, k) for k in fields}
        if usage["coverage"] == "complete":
            different = [k for k in fields if values[k] is not None and values[k] != usage[k]]
            if different:
                for key in different:
                    values[key] = None
                return dict(values, usage_source="conflict")
        return dict(values, usage_source="parent_snapshot")
    return dict({k: usage[k] for k in fields}, usage_source="requests" if usage["reported_requests"] else None)


def verify_children(b: EvidenceBundle, verify: Callable[[EvidenceBundle], VerificationReport]):
    rows = []
    findings = []
    candidates = defaultdict(list)
    receipt_faults = {}
    executions = defaultdict(list)
    raw_counts = Counter()
    for raw in b.tool_raw:
        executions[raw.run_id, raw.caller, raw.tool_call_id].append(raw.exec_seq)
        raw_counts[raw.run_id, raw.caller, raw.exec_seq] += 1
    for index, rec in enumerate(b.returns):
        candidates[_identity(rec)].append(index)
        if rec.result_sha256 and rec.declared_sha256 and rec.result_sha256 != rec.declared_sha256:
            receipt_faults[index] = Finding(
                "RETURN_METADATA_DRIFT",
                "FAIL",
                "Task payload conflicts with its receipt.",
                dict(
                    stage="task_return",
                    tool_call_id=rec.call_id,
                    exec_seq=rec.exec_seq,
                    expected_sha256=rec.declared_sha256[:12],
                    delivered_sha256=rec.result_sha256[:12],
                ),
            )
    tasks = Counter(c.task_id for c in b.children)
    received = {(t.run_id, t.caller, t.exec_seq, t.call_id) for t in b.returns}
    for raw in b.tool_raw:
        if raw.delegated and (raw.run_id, raw.caller, raw.exec_seq, raw.tool_call_id) not in received:
            findings.append(
                Finding(
                    "CHILD_INCOMPLETE",
                    "UNKNOWN",
                    "Missing return record for a delegated tool.",
                    dict(stage="task_return", exec_seq=raw.exec_seq, tool_call_id=raw.tool_call_id),
                )
            )
    links = []
    for c in b.children:
        possible = candidates[_identity(c)]
        if c.exec_seq is not None:
            possible = [i for i in possible if b.returns[i].exec_seq == c.exec_seq]
        links.append(possible)
    references = Counter(i for possible in links for i in possible)
    used = set()
    for index, (child, possible) in enumerate(zip(b.children, links, strict=True), 1):
        rec = None
        raw = executions[_identity(child)]
        if len(possible) == 1 and references[possible[0]] == 1 and child.call_id and tasks[child.task_id] == 1:
            item = b.returns[possible[0]]
            if (
                item.exec_seq in raw
                and (child.exec_seq is not None or len(raw) == 1)
                and raw_counts[item.run_id, item.caller, item.exec_seq] == 1
            ):
                rec = item
                used.add(possible[0])
        fault = _handoff(child, rec, rec is None and bool(possible))
        issue = fault
        if rec is not None and possible[0] in receipt_faults:
            extra = receipt_faults.pop(possible[0])
            issue = replace(extra, details=dict(extra.details, child_task=child.task_id, task_path=str(index)))
            findings.append(issue)
        report = verify(child.evidence)
        if fault:
            findings.append(replace(fault, details=dict(fault.details, task_path=str(index))))
        for f in report.findings:
            child_path = f.details.get("task_path")
            path = f"{index}.{child_path}" if child_path else str(index)
            findings.append(
                replace(
                    f,
                    details={**f.details, "task_path": path, "child_task": f.details.get("child_task", child.task_id)},
                )
            )
        first = report.first_failure
        rows.append(
            dict(
                task_id=child.task_id,
                agent=child.agent,
                call_id=child.call_id,
                exec_seq=rec.exec_seq if rec else child.exec_seq,
                status=child.status,
                internal=report.verdict.value,
                handoff=issue.severity if issue else "PASS",
                check="result" if child.status == "completed" else "status",
                issue=issue.code if issue else None,
                first_failure=first.code if first else None,
                first_request=first.details.get("request_index") if first else None,
                requests=report.stats["model_physical"],
                sdk_requests=report.sdk_requests_observed,
                children=list(report.children),
                **_task_usage(child, rec),
            )
        )
    for i, rec in enumerate(b.returns):
        if i not in used and not references[i]:
            findings.append(
                Finding(
                    "CHILD_UNOBSERVED",
                    "UNKNOWN",
                    "Parent return has no matching child observation.",
                    dict(stage="task_return", tool_call_id=rec.call_id, exec_seq=rec.exec_seq),
                )
            )
    findings.extend(receipt_faults.values())
    return findings, tuple(rows)


def delegation_summary(b: EvidenceBundle, rows: tuple[dict[str, Any], ...]) -> dict:
    """Direct child counts only. A cumulative receipt can include nested work."""
    if not rows and not b.returns:
        return {}
    summary = {
        "count": len(rows),
        "receipts": len(b.returns),
        "repeat_groups": [],
        "conflicts": sum(r["usage_source"] == "conflict" for r in rows),
    }
    for field in ("input", "output"):
        values = [
            r[field + "_tokens"] for r in rows if r[field + "_tokens"] is not None and r["issue"] != "CHILD_AMBIGUOUS"
        ]
        summary[field + "_tokens"] = sum(values) if values else None
        summary[field + "_reports"] = len(values)
    if len(b.model_physical) < 2 or any(r.visible_count is None for r in b.model_physical):
        return summary
    # Completion order may differ from dispatch order. Never infer rounds from
    # sibling arrival times or child UUIDs.
    slots = {(r.run_id, r.caller, r.exec_seq): r for r in b.tool_raw}
    delegates = {(r.run_id, r.caller, r.exec_seq) for r in b.returns}
    turns = defaultdict(lambda: defaultdict(list))
    prefix = 0
    for req in b.model_physical:
        end = req.visible_count
        if not prefix <= end <= len(b.tool_visible):
            return summary
        for v in b.tool_visible[prefix:end]:
            key = (v.run_id, v.caller, v.exec_seq)
            raw = slots.get(key)
            if raw and key in delegates and key[:2] == (req.run_id, req.caller):
                turns[(*key[:2], raw.tool_name, raw.args_sha256)][req.logical_call].append(raw.exec_seq)
        prefix = end
    for group in turns.values():
        if len(group) > 1:
            first, *later = group.values()
            summary["repeat_groups"].append(
                {
                    "first_executions": sorted(first),
                    "later_executions": sorted(seq for batch in later for seq in batch),
                    "rounds": len(group),
                }
            )
    return summary


def format_delegation(summary: dict, zh: bool) -> list[str]:
    if not summary:
        return []
    n = summary["count"]

    def count(field):
        value = summary[field + "_tokens"]
        return f"{value if value is not None else '?'} ({summary[field + '_reports']}/{n})"

    lines = []
    if n:
        lines.append(
            f"直属子任务 · 已报告输入 {count('input')} · 输出 {count('output')}，与下方主任务分列"
            if zh
            else f"Direct children · input {count('input')} · output {count('output')}, separate from parent"
        )
    if summary["conflicts"]:
        lines.append(
            "父回执与子请求用量不同，冲突值未计入。" if zh else "Conflicting receipt and request counts excluded."
        )
    for group in summary["repeat_groups"]:
        a, b = group["first_executions"], group["later_executions"]
        lines.append(
            f"提示 · 执行 {a} 与后续 {b} 使用相同参数重复委派，请确认是否需要复查。"
            if zh
            else f"Advisory · repeated delegation with the same arguments in {a} and later {b}. Check intent."
        )
    return lines


def format_children(rows: Iterable[dict[str, Any]], zh: bool, indent="") -> list[str]:
    lines = []
    statuses = {
        "completed": "已完成",
        "failed": "失败",
        "cancelled": "已取消",
        "timed_out": "超时",
        "aborted": "已中止",
    }
    for item in rows:
        label = item["task_id"]
        if item["agent"]:
            label += f" ({item['agent']})"
        status = item["status"] or ("未报告" if zh else "unreported")
        status = statuses.get(status, status) if zh else status
        parts = [
            ("子任务 " if zh else "Child ") + label,
            status,
            ("内部 " if zh else "internal ") + item["internal"],
            ("结果交接 " if zh else "output ") + item["handoff"]
            if item["check"] == "result"
            else ("状态交接 " if zh else "status ") + item["handoff"],
        ]
        if item["issue"]:
            parts.append(item["issue"])
        if item["first_failure"]:
            parts.append(item["first_failure"] + (f" #{item['first_request']}" if item["first_request"] else ""))
        if item["usage_source"]:
            counts = [str(item[k]) if item[k] is not None else "?" for k in ("input_tokens", "output_tokens")]
            source = (
                ("父回执" if zh else "receipt")
                if item["usage_source"] == "parent_snapshot"
                else ("子请求" if zh else "requests")
            )
            if item["usage_source"] == "conflict":
                source = "冲突" if zh else "conflicting counts"
            parts.append(("输入/输出 " if zh else "in/out ") + "/".join(counts) + f" ({source})")
        lines.append(indent + " · ".join(parts))
        lines.extend(format_children(item["children"], zh, indent + "  "))
    return lines
