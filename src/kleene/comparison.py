"""Describe changes across runs. Only independent within-run evidence can prove a fault."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import zip_longest
from typing import Any

from kleene.diagnostics import format_diagnosis, summarize
from kleene.language import resolve_language
from kleene.schema import ChildTask, EvidenceBundle, ModelPhysicalRecord, VerificationReport
from kleene.scope import outcome_label, pass_note
from kleene.usage import format_usage
from kleene.verifier import KleeneVerifier

_LABELS = {
    "HOST_OUTCOME_CHANGED": (
        "Host task outcomes differ. Both sets of tool handoffs passed.",
        "宿主报告的任务状态不同，两次工具交接检查均通过。",
    ),
    "USAGE_CHANGED": ("Reported token usage or its coverage changed.", "报告的 Token 用量或统计覆盖范围发生变化。"),
    "COVERAGE_CHANGED": ("Observation coverage changed.", "两次运行的观测范围不同。"),
    "NEW_FAILURE": ("A failure is confirmed only in the second run.", "仅后一次运行出现已确认的执行错误。"),
    "FAILURE_PRESENT": (
        "The second run fails. Its cause need not be new.",
        "后一次运行有执行错误，不能据此认定是新增故障。",
    ),
    "NO_LONGER_OBSERVED": ("The earlier failure was not observed in this run.", "后一次运行未再观察到前一次的错误。"),
    "INCONCLUSIVE": (
        "Incomplete evidence prevents a clean comparison.",
        "证据不完整，无法确认两次运行的差异是否已消除。",
    ),
    "BEHAVIOR_CHANGED": (
        "Behavior differs. Both runs pass the binding checks.",
        "行为有变化，两次运行的执行一致性检查均通过。",
    ),
    "UNCHANGED": ("No change in the compared observations.", "本次对比的观测项没有变化。"),
}
_REASONS = {
    "sdk": ("serialized tool bindings", "SDK 序列化后的工具配对"),
    "request_count": ("one run has an additional request", "一侧多出一次请求"),
    "retry": ("retry attempt", "重试次数"),
    "calls": ("tool choice or arguments", "工具选择或参数"),
    "results": ("tool results", "工具结果"),
    "messages": ("message content or order", "消息内容或顺序"),
}
_METRICS = {
    "child_input_tokens": ("Direct child input tokens", "直属子任务输入 Token"),
    "child_output_tokens": ("Direct child output tokens", "直属子任务输出 Token"),
    "children": ("Child executions", "子任务执行"),
    "review_input_tokens": ("Retry/repeat input, counted once", "重复和重试的已知输入（去重）"),
    "input_tokens": ("Reported input tokens", "已报告输入 Token"),
    "output_tokens": ("Reported output tokens", "已报告输出 Token"),
    "cached_input_tokens": ("Reported cached input", "已报告缓存读取"),
    "reported_requests": ("Requests with token data", "有用量记录的请求"),
    "tool_raw": ("Tool executions", "工具执行"),
    "model_physical": ("Model requests", "模型请求"),
    "retries": ("Extra attempts", "额外尝试"),
    "repeats": ("Repeated results", "相同参数与结果的重复执行"),
    "compactions": ("Compaction notifications", "压缩通知"),
}


def _view(req: ModelPhysicalRecord) -> dict[str, tuple | int]:
    # IDs, run names and completion order are local to one run. Within each
    # turn bind outputs to semantic calls first, then normalize parallel order.
    names, calls, results, messages = {}, [], [], []
    for m in req.messages:
        if m.role == "tool":
            signature = names.get(m.tool_call_id, (m.tool_name or "", ""))
            results.append((len(calls), signature, m.content_sha256, m.is_interrupted_placeholder, m.status or ""))
        else:
            messages.append((m.role, m.content_sha256))
            names = {c.tool_call_id: (c.tool_name, c.args_sha256) for c in m.tool_calls}
            if m.tool_calls:
                calls.append(tuple(sorted((c.tool_name, c.args_sha256) for c in m.tool_calls)))
    return {"retry": req.attempt, "calls": tuple(calls), "results": tuple(sorted(results)), "messages": tuple(messages)}


def _request_changes(a: EvidenceBundle, b: EvidenceBundle) -> tuple[dict | None, list[str]]:
    sdk = []
    for bundle in (a, b):
        by_index = defaultdict(list)
        for record in bundle.sdk_requests:
            if 1 <= record.request_index <= len(bundle.model_physical):
                source = bundle.model_physical[record.request_index - 1]
                by_index[record.request_index].append(
                    (record.provider, record.gap, _view(replace(source, messages=record.messages)))
                )
        sdk.append(by_index)
    first = None
    changed = set()
    for index, (left, right) in enumerate(zip_longest(a.model_physical, b.model_physical), 1):
        if left is None or right is None:
            fields = ["request_count"]
        else:
            x, y = _view(left), _view(right)
            fields = [key for key in x if x[key] != y[key]]
        if fields:
            changed.add("model_physical")
        if index in sdk[0] and index in sdk[1] and sdk[0][index] != sdk[1][index]:
            fields.append("sdk")
            changed.add("sdk_request")
        if fields and first is None:
            first = {"request_index": index, "fields": fields}
    return first, sorted(changed)


def _metrics(b: EvidenceBundle) -> dict[str, int]:
    keys = {(r.run_id, r.caller, r.logical_call) for r in b.model_physical}
    results = {(r.run_id, r.caller, r.tool_name, r.args_sha256, r.raw_sha256, r.status) for r in b.tool_raw}
    return {
        "children": sum(1 for _ in b.walk()) - 1,
        "tool_raw": len(b.tool_raw),
        "model_physical": len(b.model_physical),
        "retries": len(b.model_physical) - len(keys),
        "repeats": len(b.tool_raw) - len(results),
        "compactions": len(b.compactions) + sum(g.code == "COMPACTION_UNSUPPORTED" for g in b.coverage_gaps),
    }


def _stage_values(bundle: EvidenceBundle):
    # A changed raw value can be obscured by the same visible preview.
    return (
        Counter((r.tool_name, r.args_sha256, r.raw_sha256, r.status) for r in bundle.tool_raw),
        Counter(
            (r.tool_name, r.visible_sha256, r.status, tuple(t.kind for t in r.transforms)) for r in bundle.tool_visible
        ),
    )


def _user_inputs(bundle: EvidenceBundle) -> tuple:
    # Keep window replacements, even at equal lengths. Repeated snapshots
    # and ordinary prefix growth do not count as separate histories.
    windows = []
    for req in bundle.model_physical:
        current = tuple(m.content_sha256 for m in req.messages if m.role in ("human", "user"))
        if not current:
            continue
        if windows and current[: len(windows[-1])] == windows[-1]:
            windows[-1] = current
        else:
            windows.append(current)
    return tuple(windows)


def _sdk_coverage(bundle: EvidenceBundle) -> set[int]:
    return {
        r.request_index
        for r in bundle.sdk_requests
        if r.gap in (None, "SDK_INVALID_BINDING") and 1 <= r.request_index <= len(bundle.model_physical)
    }


def _branches(b: EvidenceBundle):
    # A change of worker UUID or completion order alone is immaterial.
    return Counter(
        (
            c.agent,
            c.status,
            c.output_sha256,
            tuple(str(_view(req)) for req in c.evidence.model_physical),
            tuple((s.request_index, s.provider) for s in c.evidence.sdk_requests),
        )
        for node in b.walk()
        for c in node.children
    )


def _branch_usage(rows):
    # Do not let scheduling order or a regenerated task ID masquerade as a change.
    counts = Counter()
    for row in rows:
        counts[row["agent"], row["input_tokens"], row["output_tokens"], row["usage_source"]] += 1
        counts.update(_branch_usage(row["children"]))
    return counts


def _scopes(bundle: EvidenceBundle, route=(), path="", branch=None):
    # task_path indexes this run only. Compare the sequence of agent roles,
    # never the UUID, arrival order or position of a worker across runs.
    yield path, route, bundle, branch
    for i, child in enumerate(bundle.children, 1):
        step = f"{path}.{i}" if path else str(i)
        yield from _scopes(child.evidence, (*route, child.agent), step, child)


def _delivered(bundle: EvidenceBundle, name: str | None, *, sdk: bool, turns: int = 1) -> bool:
    requests = bundle.sdk_requests if sdk else bundle.model_physical
    for req in requests:
        results = {m.tool_call_id for m in req.messages if m.role == "tool" and not m.is_interrupted_placeholder}
        delivered = Counter()
        for msg in req.messages:
            # Several parallel calls in one assistant message are still one poll round.
            delivered.update(
                {c.tool_name for c in msg.tool_calls if c.tool_call_id in results and (not name or c.tool_name == name)}
            )
        if any(count >= turns for count in delivered.values()):
            return True
    return False


def _status_observed(node: EvidenceBundle, tool: str | None, stage: str) -> bool:
    """A content digest does not tell us whether success/error was preserved."""
    known = {"success", "error"}
    visible = [v for v in node.tool_visible if v.status in known and (not tool or v.tool_name == tool)]
    if stage == "tool_visible":
        raw = {(r.run_id, r.caller, r.exec_seq) for r in node.tool_raw if r.status in known}
        return any((v.run_id, v.caller, v.exec_seq) in raw for v in visible)

    def ids(request):
        issued = {c.tool_call_id for m in request.messages for c in m.tool_calls if not tool or c.tool_name == tool}
        return {
            m.tool_call_id
            for m in request.messages
            if m.role == "tool" and m.status in known and not m.is_interrupted_placeholder and m.tool_call_id in issued
        }

    if stage == "sdk_request":
        return any(
            ids(send) & ids(node.model_physical[send.request_index - 1])
            for send in node.sdk_requests
            if not send.gap and 1 <= send.request_index <= len(node.model_physical)
        )
    recorded = {(v.run_id, v.caller, v.tool_call_id) for v in visible}
    return any((req.run_id, req.caller, cid) in recorded for req in node.model_physical for cid in ids(req))


def _retried(node: EvidenceBundle) -> bool:
    seen = set()
    for req in node.model_physical:
        key = (req.run_id, req.caller, req.logical_call)
        if key in seen:
            return True
        seen.add(key)
    return False


@dataclass(frozen=True)
class _Boundary:
    code: str
    route: tuple[str | None, ...]
    tool: str | None
    stage: str
    retry: bool
    provider: str = ""
    turns: int = 1


def _gap(boundary: _Boundary, candidates: list[tuple[EvidenceBundle, ChildTask | None]]) -> str | None:
    code, tool, stage = boundary.code, boundary.tool, boundary.stage
    if not candidates:
        return "child_task"
    nodes = [node for node, _ in candidates]
    if boundary.retry:
        nodes = [n for n in nodes if _retried(n)]
        if not nodes:
            return "retry"
    if code.startswith("SDK_"):
        if any(not n.model_physical or len(_sdk_coverage(n)) < len(n.model_physical) for n in nodes):
            return "child_sdk" if boundary.route else "sdk_request"
        if boundary.provider:
            # A hook on another branch or a different serializer cannot vouch for this send.
            nodes = [
                replace(n, sdk_requests=[s for s in n.sdk_requests if s.provider == boundary.provider]) for n in nodes
            ]
            if not any(n.sdk_requests for n in nodes):
                return "sdk_provider"
        if code in {
            "SDK_RESULT_DRIFT",
            "SDK_RESULT_STATUS_DRIFT",
            "SDK_CALL_DRIFT",
            "SDK_CALL_COUNT_CHANGED",
            "SDK_TURN_DRIFT",
            "SDK_TOOL_RESULT_ID_MISMATCH",
        } and not any(_delivered(n, tool, sdk=True, turns=boundary.turns) for n in nodes):
            return "tool_delivery"
    if code in {
        "ARGS_RESULT_MISMATCH",
        "REQUEST_TOOL_RESULT_DRIFT",
        "EXECUTED_CALL_REPLACED_WITH_PLACEHOLDER",
        "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST",
    } and not any(
        n.tool_raw and n.tool_visible and _delivered(n, tool, sdk=False, turns=boundary.turns) for n in nodes
    ):
        return "tool_delivery"
    if code in {"TOOL_STATUS_DRIFT", "SDK_RESULT_STATUS_DRIFT"} and not any(
        _status_observed(n, tool, stage) for n in nodes
    ):
        return "tool_status"
    if code in {"TOOL_STAGE_IDENTITY_DRIFT", "UNDECLARED_TRANSFORM", "DISPATCH_DRIFT"} and not any(
        n.tool_raw and n.tool_visible and (code != "DISPATCH_DRIFT" or n.starts) for n in nodes
    ):
        return "tool_delivery"
    if code == "CHILD_RESULT_DRIFT":
        if not any(c and c.status == "completed" and c.output_sha256 for _, c in candidates):
            return "child_task"
    if code == "RETURN_METADATA_DRIFT" and not any(
        r.declared_sha256 and r.result_sha256 for n in nodes for r in n.returns
    ):
        return "child_task"
    if code.startswith("DIRECT_") and not any(n.direct for n in nodes):
        return "direct"
    if code.startswith("COMPACTION_"):
        events = [c for n in nodes for c in n.compactions]
        if not events or (code == "COMPACTION_INPUT_DRIFT" and not any(c.summary_inputs is not None for c in events)):
            return code.lower()
        if code == "COMPACTION_REQUIRED_LOST" and not any(c.required for c in events):
            return code.lower()
    if code.startswith("RESUME_") and not any(c.phase == "load" for n in nodes for c in n.checkpoints):
        return code.lower()
    if code == "DUPLICATE_EFFECT" and not any(n.effects for n in nodes):
        return code.lower()
    return None


def _failed_paths(example: EvidenceBundle, report: VerificationReport) -> set[_Boundary]:
    routes = {path: (route, node) for path, route, node, _ in _scopes(example)}
    required = set()
    for f in report.findings:
        if f.severity != "FAIL":
            continue
        path = f.details.get("task_path", "")
        if f.code == "RETURN_METADATA_DRIFT" and f.details.get("child_task"):
            # The declaration is on the parent's receipt, not the child.
            path = path.rpartition(".")[0]
        retry = f.code == "RETRY_BINDING_DRIFT" or (f.details.get("attempt") or 1) > 1
        route, node = routes[path]
        tool = f.details.get("tool_name")
        turns = 1
        occurrence = f.details.get("occurrence", 1)
        if occurrence > 1 and tool and "request_index" in f.details:
            # Only require repeats actually present in this request. Older turns
            # may have been compacted or reused the ID for a different tool.
            request = node.model_physical[f.details["request_index"] - 1]
            rounds = sum(any(c.tool_name == tool for c in m.tool_calls) for m in request.messages)
            turns = max(1, min(occurrence, rounds))
        required.add(
            _Boundary(f.code, route, tool, f.details.get("stage", ""), retry, f.details.get("provider", ""), turns)
        )
    return required


def _retested(base: EvidenceBundle, required: set[_Boundary], *, anonymous: bool = False) -> tuple[set[str], set[str]]:
    """One comparable failure suffices for a regression. Recovery needs all failing paths."""
    candidates = defaultdict(list)
    for _, route, node, branch in _scopes(base):
        # Redacted regression fixtures preserve delegation depth, not role names.
        candidates[(None,) * len(route) if anonymous else route].append((node, branch))
    missing, covered = set(), set()
    for boundary in required:
        if reason := _gap(boundary, candidates[boundary.route]):
            missing.add(reason)
        else:
            covered.add(boundary.code)
    return missing, covered


def compare_runs(before: EvidenceBundle, after: EvidenceBundle, *, lang: str = "auto") -> dict[str, Any]:
    """Compare independent verdicts and ordinal observations without assuming the same task."""
    lang = resolve_language(lang)
    verifier = KleeneVerifier()
    previous, current = verifier.verify(before), verifier.verify(after)
    a, b = summarize(previous, before, lang=lang), summarize(current, after, lang=lang)
    old_paths, new_paths = _failed_paths(before, previous), _failed_paths(after, current)
    # A recurring contradiction is itself evidence that the boundary was exercised.
    untested, _ = _retested(after, old_paths - new_paths)
    baseline, comparable = _retested(before, new_paths - old_paths)
    left, right = _metrics(before), _metrics(after)
    metrics = {key: [left[key], right[key]] for key in left}
    if a["children"] or b["children"]:
        for key in ("input_tokens", "output_tokens"):
            metrics["child_" + key] = [side["delegation"].get(key) for side in (a, b)]
    for key in ("reported_requests", "input_tokens", "output_tokens", "cached_input_tokens", "review_input_tokens"):
        metrics[key] = [a["usage"][key], b["usage"][key]]
    x, y = (Counter(r.tool_name for r in bundle.tool_raw) for bundle in (before, after))
    tools = {key: [x[key], y[key]] for key in sorted(x.keys() | y.keys())}
    difference, request_stages = _request_changes(before, after)
    stages = [
        name
        for name, old_values, new_values in zip(
            ("tool_raw", "tool_visible"), _stage_values(before), _stage_values(after), strict=True
        )
        if old_values != new_values
    ]
    stages.extend(request_stages)
    if _branches(before) != _branches(after):
        stages.append("child_task")
    inputs_a, inputs_b = _user_inputs(before), _user_inputs(after)
    inputs = "unavailable" if not inputs_a or not inputs_b else "same" if inputs_a == inputs_b else "different"
    coverage_a, coverage_b = _sdk_coverage(before), _sdk_coverage(after)
    lost = []
    child_old = list(before.walk())[1:]
    child_new = list(after.walk())[1:]
    had_child_sdk = any(_sdk_coverage(n) for n in child_old)
    if (
        had_child_sdk
        and child_new
        and all(len(_sdk_coverage(n)) == len(n.model_physical) for n in child_old)
        and any(len(_sdk_coverage(n)) < len(n.model_physical) for n in child_new)
    ):
        lost.append("child_sdk")
    lost.extend(sorted(untested - set(lost)))
    if (
        "child_task" not in lost
        and left["children"] > right["children"]
        and any(
            f.get("child_task") or f.get("code", "").startswith("CHILD_")
            for f in [a["first_failure"] or {}, *a["coverage"]]
        )
    ):
        lost.append("child_task")
    if (
        "sdk_request" not in lost
        and coverage_a
        and (
            not coverage_b
            or (
                len(coverage_b) < len(after.model_physical)
                and (coverage_a - coverage_b or len(coverage_a) == len(before.model_physical))
            )
        )
    ):
        lost.append("sdk_request")
    # An unknown baseline cannot establish a regression. An unknown candidate
    # cannot establish recovery. Never turn a changed action or count into FAIL.
    old, new = a["verdict"], b["verdict"]
    if new == "FAIL":
        status = "NEW_FAILURE" if old == "PASS" and comparable else "FAILURE_PRESENT"
        verdict = "FAIL"
    elif "UNKNOWN" in (old, new) or lost:
        status, verdict = "INCONCLUSIVE", "UNKNOWN"
    elif old == "FAIL":
        status, verdict = "NO_LONGER_OBSERVED", "PASS"
    else:
        status = "BEHAVIOR_CHANGED" if stages or x != y or left != right else "UNCHANGED"
        if status == "UNCHANGED" and coverage_a != coverage_b:
            status = "COVERAGE_CHANGED"
        if status == "UNCHANGED" and (
            a["usage"] != b["usage"] or _branch_usage(a["children"]) != _branch_usage(b["children"])
        ):
            status = "USAGE_CHANGED"
        if status == "UNCHANGED" and a["host_outcome"] != b["host_outcome"]:
            status = "HOST_OUTCOME_CHANGED" if a["host_outcome"] and b["host_outcome"] else "COVERAGE_CHANGED"
        verdict = "PASS"
    added = sorted(b["failures"].keys() - a["failures"].keys()) if old != "UNKNOWN" else []
    added = [code for code in added if code in comparable]
    absent = sorted(a["failures"].keys() - b["failures"].keys()) if new != "UNKNOWN" and not lost else []
    return {
        "language": lang,
        "status": status,
        "verdict": verdict,
        "before": a,
        "after": b,
        "metrics": metrics,
        "tools": tools,
        "first_difference": difference,
        "new_failure_codes": added,
        "absent_failure_codes": absent,
        "changed_stages": stages,
        "user_inputs": inputs,
        "user_input_scope": "model_request_user_role",
        "coverage_lost": lost,
        "baseline_missing": sorted(baseline),
    }


def format_comparison(result: dict[str, Any]) -> str:
    zh = result["language"] == "zh"
    a, b = result["before"], result["after"]
    status = result["status"]
    lines = [f"{a['verdict']} → {b['verdict']} · {status} · {_LABELS[status][zh]}"]
    if "PASS" in (a["verdict"], b["verdict"]):
        lines.append(pass_note(zh))
    if a.get("host_outcome") or b.get("host_outcome"):
        outcomes = " → ".join(outcome_label(side.get("host_outcome"), zh) for side in (a, b))
        lines.append(("宿主任务 · " if zh else "Host task · ") + outcomes)
    if "child_task" in result["coverage_lost"]:
        lines.append(
            "子任务覆盖减少，无法确认原问题消失。" if zh else "Child coverage decreased. Recovery is unconfirmed."
        )
    if "sdk_request" in result["coverage_lost"]:
        lines.append(
            "后一次缺少对应的 SDK 观测，不能确认旧问题已解决。"
            if zh
            else "SDK evidence was lost. Recovery cannot be confirmed."
        )
    if "child_sdk" in result["coverage_lost"]:
        lines.append(
            "子任务的 SDK 观测减少，无法确认修复。" if zh else "Child SDK coverage decreased. Recovery is unconfirmed."
        )
    if "tool_delivery" in result["coverage_lost"]:
        lines.append(
            "后一次没有重测出错的工具交接，请在相同路径复测。"
            if zh
            else "The candidate skipped the failed tool handoff. Retest that path."
        )
    if "tool_status" in result["coverage_lost"]:
        lines.append("工具状态缺少双端记录，无法确认修复。" if zh else "Missing tool status at one or both boundaries.")
    if "retry" in result["coverage_lost"]:
        lines.append("本次未重测出错的重试路径。" if zh else "The failed retry path was not exercised.")
    if "sdk_provider" in result["coverage_lost"]:
        lines.append("本次没有重测原来出错的 SDK 接口。" if zh else "The original SDK provider was not retested.")
    described = {"child_task", "child_sdk", "sdk_request", "sdk_provider", "tool_delivery", "tool_status", "retry"}
    if set(result["coverage_lost"]) - described:
        lines.append("缺少原故障所在的观测环节，无法确认修复。" if zh else "The failed boundary was not retested.")
    incomplete = set(result.get("baseline_missing", ()))
    if status == "NEW_FAILURE" and incomplete:
        lines.append("另有部分错误缺少可比基线。" if zh else "Some other failures lack a comparable baseline.")
        incomplete.clear()
    if "tool_delivery" in incomplete:
        lines.append(
            "基线没有测试相应工具交接，不能确认这是新增故障。"
            if zh
            else "The baseline did not exercise the affected tool handoff. A regression is unconfirmed."
        )
    if incomplete - {"tool_delivery", "sdk_request", "child_sdk", "sdk_provider"}:
        lines.append(
            "基线未覆盖出错环节，无法确认是新增故障。" if zh else "The baseline did not cover the failed path."
        )
    if {"sdk_request", "child_sdk", "sdk_provider"} & incomplete:
        lines.append(
            "前一次缺少完整的 SDK 观测，不能确认这是新增故障。"
            if zh
            else "Incomplete SDK baseline. This failure may have been present earlier."
        )
    if result["user_inputs"] == "different":
        lines.append(
            "发给模型的用户角色消息有差异。框架可能追加了提示，请核对原始提问。"
            if zh
            else "User-role messages sent to the model differ. Check the original input and any middleware reminders."
        )
    elif result["user_inputs"] == "unavailable":
        lines.append("用户角色消息不足，无法确认任务相同。" if zh else "User-role messages could not be compared.")
    if result["changed_stages"]:
        lines.append(("变化线索 · " if zh else "Observed changes · ") + ", ".join(result["changed_stages"]))
    for key, (left, right) in result["metrics"].items():
        if key == "review_input_tokens" and left is None and right is None:
            continue
        lines.append(
            f"  {_METRICS[key][zh]}  {left if left is not None else '?'} → {right if right is not None else '?'}"
        )
    if a["usage"]["coverage"] != "complete" or b["usage"]["coverage"] != "complete":
        lines.append(
            "  用量记录不全。问号表示未知，不能据此计算节省量。"
            if zh
            else "  Usage coverage is incomplete. A question mark means unknown, not zero."
        )
    changes = [f"{name} {x} → {y}" for name, (x, y) in result["tools"].items() if x != y]
    if changes:
        lines.append(("调用次数变化 · " if zh else "Tool counts · ") + ", ".join(changes))
    if diff := result["first_difference"]:
        fields = ", ".join(_REASONS[k][zh] for k in diff["fields"])
        n = diff["request_index"]
        lines.append(
            f"按记录顺序，首次不同在第 {n} 次请求 · {fields}"
            if zh
            else f"First difference by capture order at request #{n} · {fields}"
        )
    for side, label in [(a, "前一次" if zh else "Before"), (b, "后一次" if zh else "After")]:
        if side["verdict"] != "PASS":
            lines.extend([label, format_diagnosis(side)])
        elif side.get("children"):
            from kleene.tasks import format_children

            lines.extend([label, *format_children(side["children"], zh)])
        elif side["usage"]["review_requests"]:
            lines.extend([label, *format_usage(side["usage"], zh=zh)])
    lines.append(
        "只有单次运行内的证据能确认错误。对比无法单独证明升级是原因。"
        if zh
        else "Failures require evidence within a run. This comparison alone cannot establish the cause."
    )
    return "\n".join(lines)
