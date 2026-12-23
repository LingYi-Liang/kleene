"""Regressions for incomplete traces, changing windows and final usage reports."""

import json
from dataclasses import replace
from pathlib import Path
from threading import RLock

import pytest

from kleene import (
    CoverageGap,
    EvidenceBundle,
    LiveAlerts,
    ModelPhysicalRecord,
    ObservedMessage,
    RuntimeChecks,
    TokenUsage,
    ToolRawRecord,
    ToolVisibleRecord,
    compare_runs,
    content_sha256,
    read_jsonl,
    response_usage,
    usage_summary,
    write_jsonl,
)
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"


def _request(i, text):
    return ModelPhysicalRecord("r", "agent", i, 1, (ObservedMessage(0, "human", content_sha256(text)),))


def test_equal_length_windows_still_compare_later_user_inputs():
    a, b = (read_jsonl(CASES / "df-9569-after.jsonl") for _ in range(2))
    a.model_physical = [_request(1, "same"), _request(2, "left")]
    b.model_physical = [_request(1, "same"), _request(2, "right")]
    result = compare_runs(a, b)
    assert result["user_inputs"] == "different"
    assert result["verdict"] == "PASS"
    assert result["first_difference"]["request_index"] == 2
    b.model_physical = [*a.model_physical, _request(3, "left")]
    assert compare_runs(a, b)["user_inputs"] == "same"


def test_first_different_request_does_not_hide_later_sdk_fault():
    before = read_jsonl(CASES / "sdk/df-9546-after.jsonl")
    after = read_jsonl(CASES / "sdk/df-9546-before.jsonl")
    for bundle, text in [(before, "left"), (after, "right")]:
        bundle.model_physical.insert(0, _request(1, text))
        bundle.sdk_requests[0] = replace(bundle.sdk_requests[0], request_index=2)
    diff = compare_runs(before, after)
    assert diff["first_difference"] == {"request_index": 1, "fields": ["messages"]}
    assert diff["after"]["first_failure"]["request_index"] == 2
    assert diff["changed_stages"] == ["model_physical", "sdk_request"]


def test_final_ai_usage_precedes_structured_tool_confirmation():
    response = {
        "result": [
            {"type": "ai", "usage_metadata": {"input_tokens": 12, "output_tokens": 3}},
            {"type": "ai", "usage_metadata": {"input_tokens": 100, "output_tokens": 20}},
            {"type": "tool", "content": "structured output"},
        ]
    }
    assert response_usage(1, response) == TokenUsage(1, 100, 20)


def test_native_gemini_usage_includes_tool_inputs_and_thoughts_once():
    native = {
        "prompt_token_count": 100,
        "candidates_token_count": 20,
        "tool_use_prompt_token_count": 5,
        "thoughts_token_count": 75,
        "total_token_count": 200,
        "cached_content_token_count": 30,
    }
    assert response_usage(1, {"usage_metadata": native}) == TokenUsage(1, 105, 95, 30)
    normalized = {**native, "input_tokens": 105, "output_tokens": 95}
    assert response_usage(1, {"usage_metadata": normalized}) == TokenUsage(1, 105, 95, 30)


def test_absent_usage_fields_never_inflate_coverage():
    b = EvidenceBundle(model_physical=[_request(1, "a")], token_usage=[TokenUsage(1, None, None)])
    assert usage_summary(b)["reported_requests"] == 0
    b.token_usage.append(TokenUsage(1, 0, 0))
    assert usage_summary(b)["coverage"] == "complete"


def test_conflicting_reports_remove_the_first_charge():
    events = []
    checks = RuntimeChecks(
        EvidenceBundle(), RLock(), lambda _: None, LiveAlerts(on_alert=events.append, input_budget=100)
    )
    for i, n in [(1, 80), (1, 20), (1, 80), (2, 21)]:
        checks.charge(TokenUsage(i, n, 1))
    assert not events
    checks.charge(TokenUsage(3, 79, 1))
    assert [a.request_index for a in events] == [3]
    checks.charge(TokenUsage(3, 5, 1))
    checks.charge(TokenUsage(4, 80, 1))
    assert [a.request_index for a in events] == [3]


def test_replay_observes_existing_history_gaps_at_the_end(tmp_path, capsys):
    b = read_jsonl(CASES / "df-9569-before.jsonl")
    b.coverage_gaps.append(CoverageGap("PARTIAL_HISTORY", "server-managed history"))
    path = write_jsonl(b, tmp_path / "gap.jsonl")
    assert main(["watch", str(path)]) == 0
    assert "FAIL" not in capsys.readouterr().out
    b.coverage_gaps[0] = CoverageGap("PARTIAL_HISTORY", "other", {"run_id": "other"})
    assert main(["watch", str(write_jsonl(b, path))]) == 1
    assert "ORPHAN_TOOL_RESULT" in capsys.readouterr().out


@pytest.mark.parametrize("suffix", [b'{"record_type":"private', b"\xff", b'{"record_type":"private\n'])
def test_unreadable_tail_preserves_an_independent_contradiction(tmp_path, capsys, suffix):
    path = tmp_path / "broken.jsonl"
    path.write_bytes((CASES / "df-9569-before.jsonl").read_bytes() + suffix)
    assert main(["verify", str(path), "--format", "json"]) == 1
    output = capsys.readouterr().out
    assert "private" not in output
    assert {"UNREADABLE_TRACE", "ORPHAN_TOOL_RESULT"} <= {f["code"] for f in json.loads(output)["findings"]}


def test_damage_cannot_turn_an_incomplete_prefix_into_proof_of_loss(tmp_path, capsys):
    b = read_jsonl(CASES / "adk-8829-explicit.jsonl")
    req = b.model_physical[0]
    b.model_physical.insert(0, replace(req, logical_call=0, messages=()))
    path = write_jsonl(b, tmp_path / "broken.jsonl")
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join([*lines[:-1], b'{"broken":\n', lines[-1]]))
    assert main(["verify", str(path), "--format", "json"]) == 2
    body = capsys.readouterr().out
    assert "UNREADABLE_TRACE" in body and "EXECUTED_RESULT_MISSING" not in body


@pytest.mark.parametrize("rounds,width", [(1, 3), (2, 6), (3, 1), (3, 6)])
def test_loop_warning_requires_distinct_model_rounds(rounds, width, tmp_path, capsys):
    events = []
    b = EvidenceBundle()
    checks = RuntimeChecks(b, RLock(), lambda _: None, LiveAlerts(on_alert=events.append))
    for i in range(rounds):
        b.model_physical.append(replace(_request(i + 1, "same"), visible_count=len(b.tool_visible)))
        checks.request(i + 1)
        for _ in range(width):
            seq = len(b.tool_raw) + 1
            key = ("r", "agent", seq, f"call-{seq}", "status")
            raw = ToolRawRecord(*key, "args", "ok")
            b.tool_raw.append(raw)
            checks.tool(raw)
            b.tool_visible.append(ToolVisibleRecord(*key, "ok"))
    assert [a.code for a in events] == (["REPEAT_LOOP"] if rounds == 3 else [])
    # Full bundle writes group tool records ahead of all model records.
    b.model_physical.append(replace(_request(rounds + 1, "end"), visible_count=len(b.tool_visible)))
    path = write_jsonl(b, tmp_path / "grouped.jsonl")
    assert main(["watch", str(path)]) == 0
    assert capsys.readouterr().out.count("REPEAT_LOOP") == int(rounds == 3)
    assert main(["watch", str(path), "--follow", "--idle-timeout", "0.02"]) == 0
    assert capsys.readouterr().out.count("REPEAT_LOOP") == int(rounds == 3)


def test_offline_budget_does_not_charge_late_conflicts(tmp_path, capsys):
    b = EvidenceBundle(
        model_physical=[_request(1, "a"), _request(2, "b")],
        token_usage=[TokenUsage(1, 110, 1), TokenUsage(1, 20, 1), TokenUsage(2, 40, 2)],
    )
    path = write_jsonl(b, tmp_path / "conflicts.jsonl")
    assert main(["watch", str(path), "--input-budget", "100"]) == 0
    assert "INPUT_BUDGET" not in capsys.readouterr().out


def test_invalid_sdk_binding_is_observed_evidence():
    a = read_jsonl(CASES / "sdk/df-9546-after.jsonl")
    a.sdk_requests[0] = replace(a.sdk_requests[0], gap="SDK_INVALID_BINDING", messages=())
    b = replace(a, sdk_requests=[])
    assert compare_runs(a, b)["coverage_lost"] == ["sdk_request"]
