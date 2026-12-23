"""Per-run observation callbacks. No polling process, task control or external transports."""

from __future__ import annotations

import logging
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock
from typing import Any
from weakref import WeakMethod

from kleene.continuity import check_transitions
from kleene.diagnostics import _wording
from kleene.language import LANGUAGES, resolve_language
from kleene.pairing import RequestView, partial_history
from kleene.schema import EvidenceBundle, JsonlTraceSink, TokenUsage, ToolRawRecord
from kleene.sdk import check_send, project_request, sdk_capture
from kleene.tasks import verify_children
from kleene.usage import response_usage
from kleene.verifier import KleeneVerifier

logger = logging.getLogger("kleene.live")


@dataclass(frozen=True)
class Alert:
    code: str
    severity: str
    message: str
    request_index: int | None = None
    exec_seq: int | None = None


@dataclass(frozen=True)
class LiveAlerts:
    """Opt in to local advisory events. Thresholds never change the verification verdict."""

    repeat: int = 3
    attempts: int = 3
    input_budget: int | None = None
    lang: str = "auto"
    on_alert: Callable[[Alert], None] | None = None

    def __post_init__(self):
        for name in ("repeat", "attempts"):
            value = getattr(self, name)
            if type(value) is not int or value < 2:
                raise ValueError(f"{name} must be an integer of at least 2")
        if self.input_budget is not None and (type(self.input_budget) is not int or self.input_budget < 1):
            raise ValueError("input_budget must be a positive integer")
        if self.lang not in LANGUAGES:
            raise ValueError("Unsupported alert language")
        if self.on_alert is not None and not callable(self.on_alert):
            raise ValueError("on_alert must be callable")


class RuntimeChecks:
    """One instance per run. Hook writes share the adapter's lock and trace I/O policy."""

    def __init__(
        self,
        bundle: EvidenceBundle,
        lock: RLock,
        emit: Callable[[Callable[[JsonlTraceSink], None]], None],
        alerts: LiveAlerts | None = None,
        require_sdk: bool = False,
    ):
        self.bundle = bundle
        self.lock = lock
        # The DeerFlow task store must remain the sole owner of live runs.
        self._writer = WeakMethod(emit) if getattr(emit, "__self__", None) is not None else None
        self._plain_writer = emit if self._writer is None else None
        self.config = alerts
        if require_sdk:
            bundle.mounted_stages.add("sdk_request")
        self._recent = deque(maxlen=3 * alerts.repeat if alerts else 0)
        self._turn: int | None = None
        self._turn_patterns: set[tuple] = set()
        self._looping = False
        self._budget_spent = 0
        self._usage_seen: dict[int, TokenUsage | None] = {}
        self._budget_warned = False
        self._sends = Counter()
        self._confirmed = set()
        self._historical_ids = set()
        self._lang = None

    def emit(self, write):
        writer = self._writer() if self._writer is not None else self._plain_writer
        if writer is not None:
            writer(write)

    def _notify(
        self, code: str, en: str, zh: str, *, index: int | None = None, seq: int | None = None, proven: bool = False
    ):
        if self.config is None:
            return
        try:
            if self._lang is None:
                self._lang = resolve_language(self.config.lang)
            alert = Alert(code, "FAIL" if proven else "ADVISORY", zh if self._lang == "zh" else en, index, seq)
            if self.config.on_alert is not None:
                self.config.on_alert(alert)
            else:
                logger.warning("Kleene %s · %s · %s", alert.severity, code, alert.message)
        except Exception:
            # A reporting hook must never change an agent's result.
            logger.warning("Kleene alert callback unavailable")

    def _begin_turn(self, logical_call: int):
        if self._turn != logical_call:
            self._turn = logical_call
            self._turn_patterns.clear()

    def tool(self, r: ToolRawRecord, *, logical_call: int | None = None):
        if self.config is None:
            return
        with self.lock:
            if logical_call is not None:
                self._begin_turn(logical_call)
            pattern = (r.tool_name, r.args_sha256, r.raw_sha256, r.status)
            if self._turn is not None:
                # One model decision can emit a batch of identical tool calls.
                # Count that pattern once in this turn, including its retries.
                if pattern in self._turn_patterns:
                    return
                self._turn_patterns.add(pattern)
            self._recent.append(pattern)
            recent = list(self._recent)
            n = self.config.repeat
            # Detect a constant result or short alternating cycle. A batch of
            # files passed to the same tool does not by itself indicate a loop.
            looping = any(
                len(recent) >= period * n and recent[-period * n :] == recent[-period:] * n for period in (1, 2, 3)
            )
            warn = looping and not self._looping
            self._looping = looping
        if warn:
            self._notify(
                "REPEAT_LOOP",
                f"Execution #{r.exec_seq}: arguments and results repeated for {n} cycles. Check for polling.",
                f"执行 #{r.exec_seq} 时发现参数和结果模式已重复 {n} 轮。请确认是否在正常轮询。",
                seq=r.exec_seq,
            )

    def request(self, index: int):
        if self.config is None:
            return
        req = self.bundle.model_physical[index - 1]
        self.check_request(index, req)

    def check_request(self, index, req):
        if self.config is None:
            return
        with self.lock:
            self._begin_turn(req.logical_call)
        if req.attempt == self.config.attempts:
            self._notify(
                "RETRY_BURST",
                f"Request #{index} reached attempt {req.attempt}. Review the retry reason.",
                f"请求 #{index} 已是第 {req.attempt} 次尝试。请检查重试原因。",
                index=index,
            )
        # Check just this request. Historical cross-request checks run at verification.
        partial = partial_history(self.bundle, req)
        view = RequestView(index, req, partial=partial)
        view.parse()
        if req.visible_count == 0:
            self._historical_ids.update(view.results)
        for issue in view.findings:
            if issue.severity == "FAIL":
                self.problem(index, issue.code)
                return
        if req.visible_count is None or not req.visible_count or partial:
            return
        # Reuse the same verifier on one bounded request view. The next
        # request might still deliver a result, so never warn about omission here.
        with self.lock:
            visible = self.bundle.tool_visible[: req.visible_count]
            completed = {r.exec_seq for r in visible}
            snapshot = EvidenceBundle(
                tool_raw=[r for r in self.bundle.tool_raw if r.exec_seq in completed],
                tool_visible=visible,
                model_physical=[req],
                mounted_stages=set(self.bundle.mounted_stages) - {"sdk_request"},
                coverage_gaps=list(self.bundle.coverage_gaps),
            )
        counts = Counter(r.tool_call_id for r in visible)
        for finding in KleeneVerifier().verify(snapshot).findings:
            if finding.code in ("REQUEST_TOOL_RESULT_DRIFT", "ARGS_RESULT_MISMATCH"):
                cid = finding.details.get("tool_call_id")
                # The live view has no reliable alignment after a window shift
                # or restore. Defer those cases to the full-run verifier.
                if cid in self._historical_ids or len(view.results.get(cid, ())) != counts[cid]:
                    continue
            if finding.severity == "FAIL" and finding.code in {
                "REQUEST_TOOL_RESULT_DRIFT",
                "ARGS_RESULT_MISMATCH",
                "TOOL_STAGE_IDENTITY_DRIFT",
                "TOOL_STATUS_DRIFT",
                "UNDECLARED_TRANSFORM",
            }:
                self.problem(index, finding.code)
                break

    @property
    def has_failure(self) -> bool:
        return bool(self._confirmed)

    def problem(self, index: int, code: str):
        with self.lock:
            if code in self._confirmed:
                return
            self._confirmed.add(code)
        en, action_en = _wording(code, False)
        zh, action_zh = _wording(code, True)
        self._notify(
            code,
            f"Request #{index} · {en} {action_en}",
            f"第 {index} 次请求 · {zh}{action_zh}",
            index=index,
            proven=True,
        )

    def boundaries(self, *, include_internal: bool = False) -> None:
        """Check closed child receipts and explicit state boundaries, never infer missing future events."""
        if self.config is None:
            return
        with self.lock:
            found = check_transitions(self.bundle)
            if self.bundle.returns or self.bundle.children:
                nested, _ = verify_children(self.bundle, KleeneVerifier().verify)
                found.extend(nested)
        for f in found:
            if f.severity != "FAIL":
                continue
            path = f.details.get("task_path")
            if path and not include_internal and f.details.get("stage") != "task_return":
                continue
            key = (path, f.code)
            with self.lock:
                if key in self._confirmed:
                    continue
                self._confirmed.add(key)
            en, _ = _wording(f.code, False)
            zh, _ = _wording(f.code, True)
            self._notify(
                f.code,
                (f"Child #{path} · " if path else "") + en,
                (f"子任务 #{path} · " if path else "") + zh,
                index=f.details.get("request_index"),
                seq=f.details.get("exec_seq"),
                proven=True,
            )

    def scope(self, index: int | None):
        if index is None:
            # Mask any enclosing model's hook until this unobserved call exits.
            return sdk_capture(None)

        def receive(provider, body):
            record = project_request(index, provider, body)
            with self.lock:
                self.bundle.sdk_requests.append(record)
                self.emit(lambda sink: sink.write_sdk_request(record))
                self._sends[index] += 1
                send_index = self._sends[index]
            if self.config is not None:
                fault = check_send(self.bundle, record, send_index)
                if fault and fault.severity == "FAIL":
                    self.problem(index, fault.code)

        return sdk_capture(receive)

    def response(self, index: int | None, response: Any):
        if index is None:
            return
        try:
            usage = response_usage(index, response)
        except Exception:
            # The host can return an opaque object with lazy properties.
            return
        if usage is None:
            return
        with self.lock:
            self.bundle.token_usage.append(usage)
            self.emit(lambda sink: sink.write_token_usage(usage))
        self.charge(usage)

    def charge(self, usage: TokenUsage):
        index = usage.request_index
        with self.lock:
            if self.config is None or self.config.input_budget is None or self._budget_warned:
                return
            if usage.input_tokens is None and usage.output_tokens is None:
                return
            if index in self._usage_seen:
                prior = self._usage_seen[index]
                if prior is not None and usage != prior:
                    # Conflicting reports invalidate the entire request.
                    self._usage_seen[index] = None
                    self._budget_spent -= prior.input_tokens or 0
                return
            self._usage_seen[index] = usage
            self._budget_spent += usage.input_tokens or 0
            spent = self._budget_spent
            if spent < self.config.input_budget:
                return
            self._budget_warned = True
            self._usage_seen.clear()
        self._notify(
            "INPUT_BUDGET",
            f"Request #{index}: reported input reached {spent} tokens, including any cache reads.",
            f"请求 #{index} 后，已报告输入累计达到 {spent} Token（含缓存读取）。",
            index=index,
        )
