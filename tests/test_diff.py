"""Behavioral differences cannot by themselves establish incorrect execution."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from kleene import CoverageGap, ObservedMessage, content_sha256, read_jsonl, write_jsonl
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"
PAIRS = [
    ("df-9261-after", "df-9261-before", "ARGS_RESULT_MISMATCH"),
    ("df-9569-after", "df-9569-before", "ORPHAN_TOOL_RESULT"),
    ("df-9546-after", "df-9546-before", "REQUEST_TOOL_RESULT_DRIFT"),
    ("langgraph-7989-normal", "langgraph-7989-extra", "DUPLICATE_TOOL_RESULT"),
    ("adk-8829-explicit", "adk-8829-fallback", "TOOL_RESULT_ID_MISMATCH"),
]


def sample(name):
    return CASES / f"{name}.jsonl"


def compare_cli(before, after, capsys, expected):
    assert main(["diff", str(before), str(after), "--format", "json"]) == expected
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(("good", "bad", "fault"), PAIRS)
def test_historical_difference_both_directions(good, bad, fault, capsys):
    result = compare_cli(sample(good), sample(bad), capsys, 1)
    assert result["status"] == "NEW_FAILURE"
    assert result["after"]["first_failure"]["code"] == fault
    assert result["after"]["first_failure"]["request_index"] == 1
    assert fault in result["new_failure_codes"]
    reverse = compare_cli(sample(bad), sample(good), capsys, 0)
    assert reverse["status"] == "NO_LONGER_OBSERVED"
    assert reverse["after"]["verdict"] == "PASS"
    assert fault in reverse["absent_failure_codes"]


def test_same_failure_is_still_a_failure(capsys):
    path = sample("df-9546-before")
    r = compare_cli(path, path, capsys, 1)
    assert r["status"] == "FAILURE_PRESENT"
    assert r["new_failure_codes"] == []
    assert r["first_difference"] is None


def test_unknown_is_neither_fix_nor_regression(tmp_path, capsys):
    path = sample("adk-8829-fallback")
    unknown = tmp_path / "partial.jsonl"
    unknown.write_text("{", encoding="utf-8")
    r = compare_cli(path, unknown, capsys, 2)
    assert r["status"] == "INCONCLUSIVE" and r["absent_failure_codes"] == []
    r = compare_cli(unknown, path, capsys, 1)
    assert r["status"] == "FAILURE_PRESENT" and r["new_failure_codes"] == []
    r = compare_cli(unknown, sample("df-9546-after"), capsys, 2)
    assert r["status"] == "INCONCLUSIVE"


def test_renumbering_and_parallel_result_order_have_no_semantic_effect(tmp_path, capsys):
    path = sample("langgraph-7989-normal")
    b = read_jsonl(path)
    ids = {"a": "unique-a", "b": "unique-b"}

    def rename(r):
        return replace(r, run_id="new-run", tool_call_id=ids[r.tool_call_id])

    b.tool_raw = [rename(r) for r in reversed(b.tool_raw)]
    b.tool_visible = [rename(r) for r in reversed(b.tool_visible)]
    req = b.model_physical[0]
    ai, left, right = req.messages
    ai = replace(ai, tool_calls=tuple(replace(c, tool_call_id=ids[c.tool_call_id]) for c in ai.tool_calls))
    b.model_physical[0] = replace(
        req,
        run_id="new-run",
        messages=(
            ai,
            replace(right, index=1, tool_call_id="unique-b"),
            replace(left, index=2, tool_call_id="unique-a"),
        ),
    )
    r = compare_cli(path, write_jsonl(b, tmp_path / "renumber.jsonl"), capsys, 0)
    assert r["status"] == "UNCHANGED"
    assert r["first_difference"] is None


@pytest.mark.parametrize("change", ["name", "arguments", "output", "message", "extra_request", "retry"])
def test_consistent_model_behavior_is_not_execution_failure(change, tmp_path, capsys):
    path = sample("adk-8829-explicit")
    b = read_jsonl(path)
    req = b.model_physical[0]
    ai, result = req.messages
    call = ai.tool_calls[0]
    raw, visible = b.tool_raw[0], b.tool_visible[0]
    h = content_sha256("new value")
    if change == "name":
        call = replace(call, tool_name="search")
        raw = replace(raw, tool_name="search")
        visible = replace(visible, tool_name="search")
    if change == "arguments":
        call = replace(call, args_sha256=h)
        raw = replace(raw, args_sha256=h)
    if change == "output":
        result = replace(result, content_sha256=h)
        raw = replace(raw, raw_sha256=h)
        visible = replace(visible, visible_sha256=h)
    if change == "message":
        ai = replace(ai, content_sha256=h)
    b.tool_raw[0], b.tool_visible[0] = raw, visible
    b.model_physical[0] = replace(req, messages=(replace(ai, tool_calls=(call,)), result))
    if change == "retry":
        b.model_physical.append(replace(req, attempt=2))
    if change == "extra_request":
        b.model_physical.append(replace(req, logical_call=2, messages=(*req.messages, ObservedMessage(2, "human", h))))
    r = compare_cli(path, write_jsonl(b, tmp_path / "other.jsonl"), capsys, 0)
    assert r["status"] == "BEHAVIOR_CHANGED"
    assert r["after"]["first_failure"] is None
    assert r["first_difference"]["request_index"] == (2 if change in ("extra_request", "retry") else 1)
    assert r["new_failure_codes"] == []
    assert h not in json.dumps(r)


def test_other_tool_is_only_a_behavior_change_even_if_call_count_changed(capsys):
    r = compare_cli(sample("df-9546-after"), sample("langgraph-7989-normal"), capsys, 0)
    assert r["status"] == "BEHAVIOR_CHANGED"
    assert r["tools"]["status"] == [2, 0] and r["tools"]["left"] == [0, 1]


def test_behavior_change_and_contradiction_are_located_separately(tmp_path, capsys):
    path = sample("adk-8829-explicit")
    original = read_jsonl(path)
    b = read_jsonl(path)
    req = b.model_physical[0]
    original.model_physical.append(replace(req, logical_call=2))
    b.model_physical[0] = replace(
        req, messages=(replace(req.messages[0], content_sha256=content_sha256("different")), req.messages[1])
    )
    b.model_physical.append(
        replace(
            req,
            logical_call=2,
            messages=(req.messages[0], replace(req.messages[1], content_sha256=content_sha256("wrong"))),
        )
    )
    r = compare_cli(write_jsonl(original, tmp_path / "a.jsonl"), write_jsonl(b, tmp_path / "b.jsonl"), capsys, 1)
    assert r["first_difference"]["request_index"] == 1
    assert r["after"]["first_failure"]["request_index"] == 2


def test_known_gap_does_not_claim_fix(tmp_path, capsys):
    b = read_jsonl(sample("df-9546-after"))
    b.coverage_gaps.append(CoverageGap("PARTIAL_HISTORY", "partial"))
    r = compare_cli(sample("df-9546-before"), write_jsonl(b, tmp_path / "partial.jsonl"), capsys, 2)
    assert r["status"] == "INCONCLUSIVE"


def test_bilingual_human_output(capsys):
    for lang, word in (("zh", "首次确认"), ("en", "First confirmed")):
        assert main(["diff", str(sample("df-9546-after")), str(sample("df-9546-before")), "--lang", lang]) == 1
        output = capsys.readouterr().out
        assert word in output and "REQUEST_TOOL_RESULT_DRIFT" in output


def test_sdk_coverage_loss_is_not_recovery(capsys):
    # Same clean framework observation in both files, SDK contradicted it in the first.
    b = CASES / "sdk/df-9546-before.jsonl"
    good_without_sdk = CASES / "df-9546-after.jsonl"
    r = compare_cli(b, good_without_sdk, capsys, 2)
    assert r["status"] == "INCONCLUSIVE" and r["absent_failure_codes"] == []
    assert "sdk_request" in r["coverage_lost"]


def test_only_raw_output_changed_after_declared_transform(tmp_path, capsys):
    from kleene import TransformDecl

    same = read_jsonl(sample("adk-8829-explicit"))
    for i in range(2):
        raw = content_sha256(str(i))
        same.tool_raw[0] = replace(same.tool_raw[0], raw_sha256=raw)
        transform = TransformDecl("truncated", "budget", source_sha256=raw)
        same.tool_visible[0] = replace(same.tool_visible[0], transforms=(transform,), source_sha256=raw)
        write_jsonl(same, tmp_path / f"{i}.jsonl")
    r = compare_cli(tmp_path / "0.jsonl", tmp_path / "1.jsonl", capsys, 0)
    assert r["status"] == "BEHAVIOR_CHANGED"
    assert r["changed_stages"] == ["tool_raw"]
    assert r["first_difference"] is None


def test_different_user_inputs_are_reported_without_echo(tmp_path, capsys):
    b = read_jsonl(sample("df-9569-after"))
    original = b.model_physical[0]
    changed = [
        replace(m, content_sha256=content_sha256("different input")) if m.role == "human" else m
        for m in original.messages
    ]
    b.model_physical[0] = replace(original, messages=tuple(changed))
    r = compare_cli(sample("df-9569-after"), write_jsonl(b, tmp_path / "next.jsonl"), capsys, 0)
    assert r["user_inputs"] == "different"
    assert "different input" not in json.dumps(r)
    assert r["status"] == "BEHAVIOR_CHANGED"


def test_added_observer_exposes_a_fault_without_proving_a_regression(tmp_path, capsys):
    bad = CASES / "sdk/df-9546-before.jsonl"
    old = read_jsonl(bad)
    old.sdk_requests.clear()
    r = compare_cli(write_jsonl(old, tmp_path / "old.jsonl"), bad, capsys, 1)
    assert r["status"] == "FAILURE_PRESENT"
    assert not r["new_failure_codes"]
    assert r["after"]["first_failure"]["code"] == "SDK_RESULT_DRIFT"


def test_a_partial_baseline_does_not_prove_a_new_sdk_regression(tmp_path, capsys):
    old = read_jsonl(CASES / "sdk/df-9546-after.jsonl")
    new = read_jsonl(CASES / "sdk/df-9546-after.jsonl")
    for b in [old, new]:
        b.model_physical.append(replace(b.model_physical[0], logical_call=2))
    new.sdk_requests.append(replace(read_jsonl(CASES / "sdk/df-9546-before.jsonl").sdk_requests[0], request_index=2))
    r = compare_cli(write_jsonl(old, tmp_path / "old.jsonl"), write_jsonl(new, tmp_path / "new.jsonl"), capsys, 1)
    assert r["status"] == "FAILURE_PRESENT"
    assert not r["new_failure_codes"]
