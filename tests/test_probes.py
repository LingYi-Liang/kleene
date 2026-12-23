"""Offline disruption and installation checks. Use real production verifier paths."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

import kleene as k
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"
GOOD = CASES / "sdk" / "df-9546-after.jsonl"
BAD = CASES / "sdk" / "df-9546-before.jsonl"


def test_reproducible_bounded_faults_with_legal_variations():
    one = k.exercise(seed=5, rounds=3)
    two = k.exercise(seed=5, rounds=3)
    assert one == two and one["verdict"] == "PASS"
    assert one["rounds"] == 3 and len(one["checks"]) >= 30
    assert {r["expected"] for r in one["checks"]} == {"UNKNOWN", "FAIL", "PASS"}
    assert all(r["matched"] for r in one["checks"])
    assert {
        "parallel_reorder",
        "sdk_swap",
        "response_swap",
        "legitimate_poll",
        "reused_id",
        "retry",
        "duplicate_commit",
        "missing_child",
        "child_swap",
        "late_cancel",
        "summary_cut",
        "restore_pending",
        "no_sdk",
    } <= {r["name"] for r in one["checks"]}
    assert any(r["expected"] == "FAIL" and r["actual"] == "FAIL" for r in one["checks"])
    for value in (0, 257, -1, True):
        with pytest.raises(ValueError):
            k.exercise(rounds=value)


def test_selfcheck_detects_verifier_that_passes_everything(monkeypatch):
    original = k.KleeneVerifier.verify

    def blind(self, b):
        return replace(original(self, b), verdict=k.Verdict.PASS, findings=())

    monkeypatch.setattr(k.KleeneVerifier, "verify", blind)
    report = k.doctor()
    assert report["verdict"] == "FAIL" and report["self_check"]["failed"] > 0


def test_actual_adapter_callback_receives_disposable_cases():
    seen = []

    def faulty(case):
        seen.append(case.name)
        if case.name == "sdk_swap":
            case.bundle.sdk_requests.clear()
        return case.bundle

    result = k.exercise(adapter=faulty)
    assert result["verdict"] == "FAIL" and len(seen) == len(result["checks"])
    assert "sdk_swap" in {r["name"] for r in result["checks"] if not r["matched"]}


def test_real_trace_faults_are_isolated_and_unavailable_layers_are_explicit(tmp_path, capsys):
    sample = k.read_jsonl(GOOD)
    path = k.write_jsonl(sample, tmp_path / "case.jsonl")
    before = path.read_bytes()
    assert main(["exercise", str(path), "--seed", "13", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["source"] == "trace"
    assert path.read_bytes() == before and sample == k.read_jsonl(path)
    checks = {r["name"] for r in data["checks"]}
    assert {"drop_sdk", "alter_sdk", "alter_visible"} <= checks
    assert "child_swap" in data["skipped"]
    assert k.exercise(k.read_jsonl(BAD))["verdict"] == "UNKNOWN"
    assert k.exercise(k.read_jsonl(CASES / "tasks/df-6083-fixed.jsonl"))["verdict"] == "PASS"
    assert k.exercise(k.read_jsonl(CASES / "usage/df-5195-after.jsonl"))["verdict"] == "UNKNOWN"


def test_doctor_never_certifies_absent_integration_or_zero_tools(capsys):
    assert main(["doctor", "--format", "json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["scope"] == "self_check" and info["coverage"] is None
    assert main(["doctor", "--require", "sdk", "--format", "json"]) == 2
    assert main(["doctor", str(GOOD), "--require", "tools", "--require", "sdk", "--format", "json"]) == 0
    capsys.readouterr()
    assert main(["doctor", str(CASES / "df-9546-after.jsonl"), "--baseline", str(GOOD), "--lang", "zh"]) == 2
    assert "sdk" in capsys.readouterr().out
    assert main(["doctor", str(CASES / "df-9569-after.jsonl"), "--require", "tools"]) == 2
    assert main(["doctor", str(CASES / "df-9569-after.jsonl"), "--require", "messages"]) == 0
    assert main(["doctor", str(BAD), "--lang", "zh"]) == 1
    assert "SDK_RESULT_DRIFT" in capsys.readouterr().out


def test_doctor_requires_valid_scope_not_just_number_of_hook_calls():
    b = k.read_jsonl(GOOD)
    b.sdk_requests.append(b.sdk_requests[0])
    assert k.doctor(b, require=["sdk"])["coverage"]["sdk"] == "observed"
    b.model_physical.append(replace(b.model_physical[0], logical_call=2))
    report = k.doctor(b, require=["sdk"])
    assert report["coverage"]["sdk"] == "partial" and report["verdict"] == "UNKNOWN"
    b.sdk_requests = [
        replace(b.sdk_requests[0], gap="SDK_PARTIAL_HISTORY"),
        replace(b.sdk_requests[1], request_index=2),
    ]
    assert k.doctor(b, require=["sdk"])["verdict"] == "UNKNOWN"
    assert (
        k.doctor(k.read_jsonl(CASES / "continuity/df-6918-fixed.jsonl"), require=["summary_inputs"])["verdict"]
        == "PASS"
    )


def test_doctor_partial_sdk_observation_cannot_disappear_silently(tmp_path, capsys):
    base = k.read_jsonl(GOOD)
    base.model_physical.append(replace(base.model_physical[0], logical_call=2))
    blind = replace(base, sdk_requests=[])
    assert k.doctor(base)["coverage"]["sdk"] == "partial"
    assert k.doctor(base, baseline=base)["lost"] == []
    assert k.doctor(base, baseline=blind)["lost"] == []
    left = k.write_jsonl(base, tmp_path / "base.jsonl")
    right = k.write_jsonl(blind, tmp_path / "blind.jsonl")
    assert main(["doctor", str(right), "--baseline", str(left), "--format", "json"]) == 2
    assert json.loads(capsys.readouterr().out)["lost"] == ["sdk"]


def test_doctor_observes_a_proven_invalid_sdk_binding_but_not_a_partial_projection():
    b = k.read_jsonl(GOOD)
    wrong = {"messages": [{"role": "user", "tool_call_id": "a", "content": "result"}]}
    b.sdk_requests = [k.project_request(1, "openai-chat", wrong)]
    bad = k.doctor(b, require=["sdk"])
    assert bad["verdict"] == "FAIL" and bad["coverage"]["sdk"] == "observed"
    assert bad["missing"] == [] and "SDK_INVALID_BINDING" in bad["findings"]
    lost = k.doctor(replace(b, sdk_requests=[]), baseline=b)
    assert lost["verdict"] == "UNKNOWN" and lost["lost"] == ["sdk"]
    partial = replace(b, sdk_requests=[replace(b.sdk_requests[0], gap="SDK_PARTIAL_HISTORY")])
    check = k.doctor(partial, require=["sdk"])
    assert check["verdict"] == "UNKNOWN" and check["missing"] == ["sdk"]
