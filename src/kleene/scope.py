"""Shared definitions for human-readable and machine-readable verification scope."""

from __future__ import annotations

HOST_OUTCOMES = {"completed": "已完成", "aborted": "已中止", "failed": "失败"}


def pass_note(zh: bool) -> str:
    if zh:
        return "PASS 仅表示已观测的工具交接符合一致性规则。工具选择、数据真伪、回答正确性和任务成败均不在判定范围内。"
    return (
        "PASS covers consistency of observed tool handoffs only. "
        "It does not assess tool choice, data accuracy, answer quality or task success."
    )


def outcome_label(outcome: str | None, zh: bool) -> str:
    if outcome not in HOST_OUTCOMES:
        return "未报告" if zh else "unreported"
    return HOST_OUTCOMES[outcome] if zh else outcome


def coverage_line(sdk: int, requests: int, outcome: str | None, zh: bool) -> str:
    if zh:
        layer = f"SDK 观测 · {sdk}/{requests} 次请求" if sdk else "未采集 SDK 发送记录"
        return f"宿主任务 · {outcome_label(outcome, zh)}  |  {layer}"
    layer = f"SDK observations · {sdk}/{requests} requests" if sdk else "No SDK sends captured"
    return f"Host task · {outcome_label(outcome, zh)}  |  {layer}"
