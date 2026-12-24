"""Report what was tested and what was observed as two independent claims."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from kleene.probes import exercise
from kleene.schema import EvidenceBundle, VerificationReport
from kleene.sdk import PROVIDERS
from kleene.usage import usage_by_request
from kleene.verifier import KleeneVerifier

CAPABILITIES = ("messages", "tools", "sdk", "children", "handoff", "restore", "compaction", "summary_inputs", "usage")


def coverage(bundle: EvidenceBundle, report: VerificationReport) -> dict[str, str]:
    nodes = list(bundle.walk())
    requests = sum(len(b.model_physical) for b in nodes)
    raw = Counter((i, r.run_id, r.caller, r.exec_seq) for i, b in enumerate(nodes) for r in b.tool_raw)
    visible = Counter((i, r.run_id, r.caller, r.exec_seq) for i, b in enumerate(nodes) for r in b.tool_visible)
    sends = {
        (i, r.request_index)
        for i, b in enumerate(nodes)
        for r in b.sdk_requests
        if r.provider in PROVIDERS
        and r.gap in (None, "SDK_INVALID_BINDING")
        and 1 <= r.request_index <= len(b.model_physical)
    }
    usage = [group for b in nodes for group in usage_by_request(b).values()]
    gaps = {f.code for f in report.findings if f.severity == "UNKNOWN"}
    children = [c for b in nodes for c in b.children]
    returns = sum(len(b.returns) for b in nodes)
    compactions = [c for b in nodes for c in b.compactions]
    restores = [c for b in nodes for c in b.checkpoints if c.phase == "load"]

    def consistent(rows):
        return all(row["usage_source"] != "conflict" and consistent(row["children"]) for row in rows)

    def state(seen, full):
        return "observed" if seen and full else ("partial" if seen else "absent")

    return {
        "messages": state(
            requests,
            all(b.model_physical and "model_physical" in b.mounted_stages for b in nodes)
            and not (gaps & {"PARTIAL_HISTORY", "INVALID_OBSERVATION_BOUNDARY", "UNREADABLE_TRACE"}),
        ),
        "tools": state(
            raw or visible,
            raw == visible
            and all(n == 1 for n in raw.values())
            and all({"tool_raw", "tool_visible"} <= b.mounted_stages for b in nodes),
        ),
        "sdk": state(
            any(b.sdk_requests for b in nodes),
            len(sends) == requests and not any(code.startswith("SDK_") for code in gaps),
        ),
        "children": state(
            children or returns,
            children
            and all(c.status and c.evidence.model_physical for c in children)
            and not (gaps & {"CHILD_UNOBSERVED", "SUBAGENT_UNSUPPORTED"}),
        ),
        "handoff": state(
            children or returns,
            children and len(children) == returns and not any(g.startswith(("CHILD_", "SUBAGENT_")) for g in gaps),
        ),
        "restore": state(restores, not any(g.startswith(("CHECKPOINT_", "RESUME_")) for g in gaps)),
        "compaction": state(
            compactions or any(b.windows for b in nodes),
            compactions and not any(g.startswith("COMPACTION_") for g in gaps),
        ),
        "summary_inputs": state(
            any(c.summary_inputs is not None for c in compactions),
            all(c.summary_inputs is not None for c in compactions),
        ),
        "usage": state(
            usage,
            len(usage) == requests
            and consistent(report.children)
            and all(len(group) == 1 for group in usage)
            and all(u.input_tokens is not None and u.output_tokens is not None for group in usage for u in group),
        ),
    }


def doctor(
    bundle: EvidenceBundle | None = None, *, require: Iterable[str] = (), baseline: EvidenceBundle | None = None
) -> dict:
    """A successful self-check does not certify a framework, model or host installation."""
    required = set(require)
    if not required <= set(CAPABILITIES):
        raise ValueError("Unknown observation layer")
    probes = exercise()
    verifier = KleeneVerifier()
    current = verifier.verify(bundle) if bundle is not None else None
    observed = coverage(bundle, current) if current is not None else None
    prior = coverage(baseline, verifier.verify(baseline)) if baseline is not None else {}
    invalid = baseline is not None and any(g.code == "UNREADABLE_TRACE" for g in baseline.coverage_gaps)
    levels = {"absent": 0, "partial": 1, "observed": 2}
    lost = sorted(k for k, v in prior.items() if levels[(observed or {}).get(k, "absent")] < levels[v])
    missing = sorted(k for k in required if (observed or {}).get(k) != "observed")
    verdict = probes["verdict"]
    if current is not None and current.verdict == "FAIL":
        verdict = "FAIL"
    if verdict != "FAIL" and (invalid or missing or lost or (current is not None and current.verdict == "UNKNOWN")):
        verdict = "UNKNOWN"
    return dict(
        verdict=verdict,
        scope="self_check" if bundle is None else "self_check_and_trace",
        self_check={
            "count": len(probes["checks"]),
            "failed": probes["failed"],
            "unexpected": [x for x in probes["checks"] if not x["matched"]],
        },
        trace_verdict=current.verdict.value if current else None,
        findings=sorted(
            ({f.code for f in current.findings} if current else set())
            | ({"BASELINE_UNREADABLE_TRACE"} if invalid else set())
        ),
        coverage=observed,
        lost=lost,
        missing=missing,
    )


def format_checks(result: dict, zh: bool) -> str:
    if "self_check" in result:
        check = result["self_check"]
        lines = [
            result["verdict"] + (" · 采集自检" if zh else " · Observation checks"),
            (
                f"内置对照 {check['count']} 组，异常 {check['failed']} 组"
                if zh
                else f"Built-in probes {check['count']}, unexpected {check['failed']}"
            ),
        ]
        if result["coverage"] is None:
            lines.append(
                "未提供轨迹，仅测试内置样本，未验证宿主接入。"
                if zh
                else "No trace supplied. Built-in probes do not verify a host installation."
            )
        else:
            names = {"observed": "已观测", "partial": "部分观测", "absent": "未观测"}
            lines.extend(f"{k} · {names[v] if zh else v}" for k, v in result["coverage"].items())
        if result["findings"]:
            lines.append(("轨迹发现 · " if zh else "Trace findings · ") + ", ".join(result["findings"]))
        if result["lost"]:
            lines.append(("与基线相比缺少观测 · " if zh else "Reduced coverage · ") + ", ".join(result["lost"]))
        if result["missing"]:
            lines.append(("未满足要求 · " if zh else "Missing required evidence · ") + ", ".join(result["missing"]))
        return "\n".join(lines)
    lines = [
        result["verdict"] + (" · 离线故障对照" if zh else " · Offline fault probes"),
        ("仅检查检测能力，不执行实际工具。" if zh else "Tests detection only. No tools executed."),
        f"seed={result['seed']} · {len(result['checks'])} checks · {result['failed']} unexpected",
    ]
    if not result["checks"]:
        lines.append(
            "需要一条通过检查且有可变更证据的轨迹。" if zh else "A passing trace with a testable boundary is required."
        )
    for check in result["checks"]:
        if check["round"] == 1 or not check["matched"]:
            lines.append(f"  {check['name']} · {check['expected']} → {check['actual']} " + ", ".join(check["observed"]))
    if result["skipped"]:
        lines.append(("无可用证据，已跳过 · " if zh else "Not exercised · ") + ", ".join(result["skipped"]))
    return "\n".join(lines)
