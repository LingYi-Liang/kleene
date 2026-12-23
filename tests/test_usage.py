"""Token counts come from finalized response metadata, never message lengths."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from kleene import TokenUsage, compare_runs, content_sha256, diagnose, doctor, read_jsonl, write_jsonl

CASES = Path(__file__).parent / "regressions"


def test_real_gateway_loop_is_advisory_even_with_a_completed_host_outcome(capsys):
    import json

    from kleene.cli import main

    loop, control = [CASES / "usage" / f"df-220-gateway-{case}.jsonl" for case in ("loop", "control")]
    traces = [read_jsonl(p) for p in (loop, control)]
    repeated, normal = map(diagnose, traces)
    assert repeated["host_outcome"] == normal["host_outcome"] == "completed"
    assert repeated["verdict"] == normal["verdict"] == "PASS"
    assert not normal["observations"]
    [obs] = repeated["observations"]
    assert (obs["code"], obs["count"], obs["first_exec"], obs["last_exec"]) == ("REPEATED_OUTPUT", 4, 2, 5)
    assert repeated["usage"]["review_requests"] == [6]
    assert repeated["usage"]["retry_requests"] == 1
    diff = compare_runs(*traces)
    assert diff["status"] == "BEHAVIOR_CHANGED"
    # The same user prompt was submitted to the Gateway in both runs.
    # The host added its own HumanMessage warning before the fifth request.
    assert diff["user_inputs"] == "different"
    assert diff["user_input_scope"] == "model_request_user_role"
    for lang, hint in [("zh", "框架"), ("en", "middleware")]:
        assert main(["diff", str(loop), str(control), "--lang", lang]) == 0
        text = capsys.readouterr().out
        assert hint in text and "已观察的用户输入不同" not in text and "Observed user inputs differ" not in text
    assert main(["watch", str(loop), "--format", "json"]) == 0
    [notice] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (notice["severity"], notice["code"], notice["exec_seq"]) == ("ADVISORY", "REPEAT_LOOP", 4)
    assert main(["watch", str(control), "--format", "json"]) == 0
    assert not capsys.readouterr().out.strip()


def test_missing_usage_and_reported_zero_are_different():
    b = read_jsonl(CASES / "df-9546-after.jsonl")
    missing = diagnose(b)["usage"]
    assert missing["input_tokens"] is None
    assert missing["coverage"] == "unavailable"
    b.token_usage.append(TokenUsage(1, 0, 0, 0))
    zero = diagnose(b)["usage"]
    assert zero["input_tokens"] == 0 and zero["coverage"] == "complete"


def test_repeated_messages_retry_and_cache_counts_are_not_additive(tmp_path):
    b = read_jsonl(CASES / "adk-8829-explicit.jsonl")
    req = b.model_physical[0]
    b.model_physical.extend([replace(req, attempt=2), replace(req, logical_call=2)])
    b.token_usage.extend([TokenUsage(1, 100, 30, 0), TokenUsage(2, 100, 10, 80), TokenUsage(3, 100, 22, 60)])
    summary = diagnose(b)
    assert summary["verdict"] == "PASS"
    u = summary["usage"]
    assert (u["input_tokens"], u["output_tokens"], u["cached_input_tokens"]) == (300, 62, 140)
    assert u["repeated_requests"] == 2 and u["retry_requests"] == 1
    assert u["repeated_input_tokens"] == 200 and u["retry_input_tokens"] == 100
    assert u["repeated_uncached_input_tokens"] == 60
    assert read_jsonl(write_jsonl(b, tmp_path / "tokens.jsonl")) == b


def test_same_tool_different_messages_do_not_imply_redundant_inputs():
    b = read_jsonl(CASES / "df-9546-after.jsonl")
    req = b.model_physical[0]
    b.model_physical.append(
        replace(
            req,
            logical_call=2,
            messages=(replace(req.messages[0], content_sha256=content_sha256("continue")), *req.messages[1:]),
        )
    )
    b.token_usage.append(TokenUsage(1, 100, 22))
    u = diagnose(b)["usage"]
    assert u["repeated_requests"] == 0
    assert u["coverage"] == "partial" and u["cached_input_tokens"] is None
    assert u["input_tokens"] == 100 and u["reported_requests"] == 1


def test_duplicate_usage_cannot_double_count():
    b = read_jsonl(CASES / "df-9546-after.jsonl")
    b.token_usage = [TokenUsage(1, 100, 20)] * 2
    assert diagnose(b)["usage"]["input_tokens"] == 100
    b.token_usage.append(TokenUsage(1, 90, 15))
    u = diagnose(b)["usage"]
    assert u["input_tokens"] is None and u["conflicting_requests"] == 1


def test_doctor_agrees_with_final_usage_deduplication():
    b = read_jsonl(CASES / "usage/df-5195-after.jsonl")
    b.token_usage *= 2
    for extra in (None, TokenUsage(1, None, None)):
        if extra is not None:
            b.token_usage.append(extra)
        assert diagnose(b)["usage"]["coverage"] == "complete"
        check = doctor(b, require=["usage"])
        assert check["verdict"] == "PASS" and check["coverage"]["usage"] == "observed"
    b.token_usage.append(TokenUsage(1, 99, 20))
    check = doctor(b, require=["usage"])
    assert check["verdict"] == "UNKNOWN" and check["coverage"]["usage"] == "partial"


def test_coverage_change_does_not_turn_into_execution_error():
    a, b = (read_jsonl(CASES / "df-9546-after.jsonl") for _ in range(2))
    b.token_usage = [TokenUsage(1, 100, 20)]
    c = compare_runs(a, b)
    assert c["verdict"] == "PASS" and c["status"] == "USAGE_CHANGED"
    assert c["metrics"]["input_tokens"] == [None, 100]
    assert c["after"]["usage"]["coverage"] == "complete"


@pytest.mark.parametrize("counts", [(-1, 2, None), (True, 1, None), (1, 2, 3), (None, 1, 1)])
def test_invalid_counts(counts):
    with pytest.raises(ValueError):
        TokenUsage(1, *counts)


def test_normalize_final_usage_in_model_response():
    from kleene.usage import response_usage

    msg = SimpleNamespace(
        usage_metadata={"input_tokens": 110, "output_tokens": 8, "input_token_details": {"cache_read": 15}}
    )
    assert response_usage(1, SimpleNamespace(result=[msg])) == TokenUsage(1, 110, 8, 15)
    assert response_usage(
        2, {"usage": {"prompt_tokens": 12, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 9}}}
    ) == TokenUsage(2, 12, 5, 9)
    assert response_usage(3, None) is None
    assert response_usage(3, {"usage": {"input_tokens": -1, "output_tokens": True}}) is None


def test_real_deerflow_5195_usage_loss_stays_out_of_integrity_verdict():
    before = read_jsonl(CASES / "usage/df-5195-before.jsonl")
    after = read_jsonl(CASES / "usage/df-5195-after.jsonl")
    result = compare_runs(before, after)
    assert result["verdict"] == "PASS"
    assert result["status"] == "USAGE_CHANGED"
    assert result["metrics"]["input_tokens"] == [None, 100]
    assert result["metrics"]["output_tokens"] == [None, 20]
    assert result["first_difference"] is None


def test_review_candidates_count_overlapping_retry_once():
    from kleene import format_diagnosis

    b = read_jsonl(CASES / "adk-8829-explicit.jsonl")
    req = b.model_physical[0]
    b.model_physical.extend([replace(req, attempt=2), replace(req, logical_call=2)])
    b.token_usage = [TokenUsage(1, 25, 1, 0), TokenUsage(2, 100, 5, 80), TokenUsage(3, 50, 6, 10)]
    d = diagnose(b, lang="zh")
    assert d["usage"]["review_input_tokens"] == 150
    assert d["usage"]["review_uncached_input_tokens"] == 60
    assert d["usage"]["review_requests"] == [2, 3]
    assert "第 2 次请求" in format_diagnosis(d)


def test_partial_cache_and_usage_never_infer_zero_savings():
    b = read_jsonl(CASES / "adk-8829-explicit.jsonl")
    req = b.model_physical[0]
    b.model_physical.extend([replace(req, attempt=2), replace(req, logical_call=2)])
    b.token_usage = [TokenUsage(2, 60, 3)]
    data = diagnose(b)["usage"]
    assert data["review_requests"] == [2, 3]
    assert data["review_input_tokens"] == 60 and data["review_input_reports"] == 1
    assert data["review_uncached_input_tokens"] is None
