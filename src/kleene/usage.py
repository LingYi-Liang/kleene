"""Account for finalized usage. The absence of a measurement is distinct from zero."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from kleene.schema import EvidenceBundle, TokenUsage


def _get(value: Any, field: str):
    return value.get(field) if isinstance(value, Mapping) else getattr(value, field, None)


def _count(value: Any, *fields: str) -> int | None:
    for field in fields:
        n = _get(value, field)
        if type(n) is int and n >= 0:
            return n
    return None


def response_usage(index: int, response: Any) -> TokenUsage | None:
    """Read a final LangChain message, ModelResponse or provider usage block. No chunk summation."""
    result = _get(response, "result")
    if isinstance(result, (list, tuple)):
        # Structured responses can append a synthetic tool confirmation
        # after the final AI message. Never bill that tool or sum the history.
        response = next(
            (
                m
                for m in reversed(result)
                if (_get(m, "type") or _get(m, "role")) not in ("tool", "human", "user", "system")
            ),
            None,
        )
        if response is None:
            return None
    normalized = _get(response, "usage_metadata")
    meta = _get(response, "response_metadata")
    usage = normalized or _get(response, "usage") or _get(meta, "token_usage") or _get(meta, "usage")
    if not usage:
        return None
    inputs = _count(usage, "input_tokens", "prompt_tokens", "prompt_token_count")
    outputs = _count(usage, "output_tokens", "completion_tokens", "candidates_token_count")
    # Native GenerateContent separates tool inputs and thinking output.
    # Normalized LangChain and OpenAI counts already include the details.
    if inputs is not None and _count(usage, "input_tokens", "prompt_tokens") is None:
        inputs += _count(usage, "tool_use_prompt_token_count") or 0
    if outputs is not None and _count(usage, "output_tokens", "completion_tokens") is None:
        outputs += _count(usage, "thoughts_token_count") or 0
    details = (
        _get(usage, "input_token_details")
        or _get(usage, "prompt_tokens_details")
        or _get(usage, "input_tokens_details")
    )
    cached = _count(details, "cache_read", "cached_tokens")
    if cached is None:
        cached = _count(usage, "cached_content_token_count")
    # Native Anthropic counts separately. LangChain usage_metadata is already normalized.
    if normalized is None and _get(usage, "cache_read_input_tokens") is not None:
        cached = _count(usage, "cache_read_input_tokens")
        if inputs is not None and cached is not None:
            inputs += cached + (_count(usage, "cache_creation_input_tokens") or 0)
    if inputs is None and outputs is None:
        return None
    if inputs is None or (cached is not None and cached > inputs):
        cached = None
    return TokenUsage(index, inputs, outputs, cached)


def usage_by_request(bundle: EvidenceBundle) -> dict[int, set[TokenUsage]]:
    """Ignore empty reports and exact duplicates, keeping conflicts visible."""
    total = len(bundle.model_physical)
    records: dict[int, set[TokenUsage]] = defaultdict(set)
    for usage in bundle.token_usage:
        if 1 <= usage.request_index <= total and (usage.input_tokens is not None or usage.output_tokens is not None):
            records[usage.request_index].add(usage)
    return records


def usage_summary(bundle: EvidenceBundle) -> dict[str, Any]:
    """Count each physical request at most once. Repetition and retry subsets can overlap."""
    total = len(bundle.model_physical)
    records = usage_by_request(bundle)
    reliable = {i: next(iter(group)) for i, group in records.items() if len(group) == 1}
    repeated = []
    retry = []
    seen = {}
    first_seen = {}
    logical = set()
    for i, req in enumerate(bundle.model_physical, 1):
        key = (req.run_id, req.caller, req.logical_call)
        if key in logical:
            retry.append(i)
        logical.add(key)
        # Only compare messages that were actually observed. Tool definitions
        # and provider-side implicit state may still differ across requests.
        signature = (req.run_id, req.caller, req.messages)
        if req.messages and signature in seen:
            repeated.append(i)
            first_seen[i] = seen[signature]
        seen.setdefault(signature, i)

    def values(indices, field):
        return [value for i in indices if i in reliable and (value := getattr(reliable[i], field)) is not None]

    def subtotal(counts):
        return sum(counts) if counts else None

    inputs = values(reliable, "input_tokens")
    outputs = values(reliable, "output_tokens")
    cache = values(reliable, "cache_read_tokens")
    review = sorted(set(repeated) | set(retry))
    review_input = values(review, "input_tokens")
    review_uncached = [
        u.input_tokens - u.cache_read_tokens
        for i in review
        if (u := reliable.get(i)) and u.input_tokens is not None and u.cache_read_tokens is not None
    ]
    largest = max(
        (i for i in review if i in reliable and reliable[i].input_tokens is not None),
        key=lambda i: reliable[i].input_tokens,
        default=None,
    )
    uncached = [
        u.input_tokens - u.cache_read_tokens
        for i in repeated
        if (u := reliable.get(i)) and u.input_tokens is not None and u.cache_read_tokens is not None
    ]
    complete = bool(total) and len(inputs) == len(outputs) == total
    return {
        "coverage": "complete" if complete else "partial" if inputs or outputs else "unavailable",
        "reported_requests": len(reliable),
        "requests": total,
        "conflicting_requests": len(records) - len(reliable),
        "input_tokens": subtotal(inputs),
        "output_tokens": subtotal(outputs),
        "cached_input_tokens": subtotal(cache),
        "input_reports": len(inputs),
        "output_reports": len(outputs),
        "cache_reports": len(cache),
        "retry_requests": len(retry),
        "retry_input_tokens": subtotal(values(retry, "input_tokens")),
        "repeated_requests": len(repeated),
        "repeated_input_tokens": subtotal(values(repeated, "input_tokens")),
        "repeated_uncached_input_tokens": subtotal(uncached),
        "repeated_uncached_reports": len(uncached),
        "repeated_indices": repeated,
        "retry_indices": retry,
        "review_requests": review,
        "review_input_tokens": subtotal(review_input),
        "review_input_reports": len(review_input),
        "review_uncached_input_tokens": subtotal(review_uncached),
        "review_uncached_reports": len(review_uncached),
        "largest_review_request": None
        if largest is None
        else {
            "request_index": largest,
            "input_tokens": reliable[largest].input_tokens,
            "same_messages_as": first_seen.get(largest),
            "retry": largest in retry,
        },
    }


def format_usage(usage: dict, *, zh: bool) -> list[str]:
    def n(key):
        return "?" if usage[key] is None else str(usage[key])

    total = usage["requests"]
    if not total:
        return []
    if usage["coverage"] == "unavailable":
        lines = ["Token 用量未报告，不能按 0 计算。" if zh else "Token usage unavailable. Missing counts are not zero."]
    else:
        i, o, c = n("input_tokens"), n("output_tokens"), n("cached_input_tokens")
        ni, no, nc = usage["input_reports"], usage["output_reports"], usage["cache_reports"]
        lines = [
            f"已报告 Token · 输入 {i}（{ni}/{total}） · 输出 {o}（{no}/{total}） · 其中缓存读取 {c}（{nc}/{total}）"
            if zh
            else f"Tokens · input {i} ({ni}/{total}) · output {o} ({no}/{total}) · cached input {c} ({nc}/{total})"
        ]
    if usage["conflicting_requests"]:
        lines.append("同一请求有冲突的用量记录，已排除。" if zh else "Conflicting usage records were excluded.")
    if usage["repeated_requests"] or usage["retry_requests"]:
        repeat, retry = n("repeated_input_tokens"), n("retry_input_tokens")
        extra = n("repeated_uncached_input_tokens")
        lines.append(
            f"重复消息请求 {usage['repeated_requests']} 次 · 已知输入 {repeat} · 其中可确认未命中缓存 {extra}"
            if zh
            else f"Repeated snapshots {usage['repeated_requests']} · measured input {repeat} · known uncached {extra}"
        )
        lines.append(
            f"重试 {usage['retry_requests']} 次 · 已知输入 {retry}。两项可能重叠，不能相加或当作可节省费用。"
            if zh
            else f"Retries {usage['retry_requests']} · input {retry}. Subsets may overlap. Savings are unknown."
        )
        count = len(usage["review_requests"])
        known = usage["review_input_reports"]
        measured = n("review_input_tokens")
        cache_n = usage["review_uncached_reports"]
        distinct = n("review_uncached_input_tokens")
        lines.append(
            f"去重后有 {count} 次请求值得复查 · 已知输入 {measured}（{known}/{count}）"
            f" · 已知未命中缓存 {distinct}（{cache_n}/{count}）"
            if zh
            else f"Review {count} distinct requests · input {measured} ({known}/{count})"
            f" · known uncached {distinct} ({cache_n}/{count})"
        )
        if top := usage["largest_review_request"]:
            idx, tokens, prior = top["request_index"], top["input_tokens"], top["same_messages_as"]
            if prior:
                lines.append(
                    f"先查第 {idx} 次请求（输入 {tokens}）。可见消息与第 {prior} 次相同，请检查是否需要再次提交。"
                    if zh
                    else f"Inspect request #{idx} ({tokens} input tokens). Its messages match #{prior}."
                )
            else:
                lines.append(
                    f"先查第 {idx} 次请求（输入 {tokens}），核对重试原因和保留的上下文。"
                    if zh
                    else f"Inspect retry #{idx} ({tokens} input tokens) and its retained context."
                )
    return lines
