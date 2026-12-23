"""A disappearing branch or boundary must not be reported as a successful repair."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

import kleene as k
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"


def _nested(sdk):
    b = k.read_jsonl(CASES / "tasks/df-6083-fixed.jsonl")
    b.sdk_requests.append(k.SDKRequest(1, "openai-chat", b.model_physical[0].messages))
    child = b.children[0].evidence
    if sdk:
        child.sdk_requests.append(k.SDKRequest(1, "openai-chat", child.model_physical[0].messages))
    return b


def _bad():
    b = _nested(True)
    b.children[0].evidence.sdk_requests[0] = k.SDKRequest(1, "openai-chat", gap="SDK_INVALID_BINDING")
    return b


def test_invisible_child_sdk_is_not_recovery_or_new_failure():
    clean, blind, bad = _nested(True), _nested(False), _bad()
    assert k.compare_runs(clean, bad)["status"] == "NEW_FAILURE"
    lost = k.compare_runs(bad, blind)
    assert lost["status"] == "INCONCLUSIVE" and not lost["absent_failure_codes"]
    added = k.compare_runs(blind, bad)
    assert added["status"] == "FAILURE_PRESENT" and not added["new_failure_codes"]
    assert k.compare_runs(clean, blind)["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("n", ["9314", "6918"])
def test_compaction_needs_a_comparable_boundary(n):
    old, new = [k.read_jsonl(CASES / f"continuity/df-{n}-{v}.jsonl") for v in ("old", "fixed")]
    blank = replace(new, compactions=[])
    assert k.compare_runs(old, new)["status"] == "NO_LONGER_OBSERVED"
    assert k.compare_runs(old, blank)["status"] == "INCONCLUSIVE"
    assert k.compare_runs(blank, old)["status"] == "FAILURE_PRESENT"
    assert not k.compare_runs(blank, old)["new_failure_codes"]
    if n == "6918":
        uninstrumented = replace(new, compactions=[replace(new.compactions[0], summary_inputs=None)])
        assert k.compare_runs(old, uninstrumented)["status"] == "INCONCLUSIVE"


def test_lost_child_status_does_not_hide_unrelated_failure():
    b = _nested(True)
    b.children[0].status = None
    r = _bad()
    r.children[0].status = None
    assert k.KleeneVerifier().verify(r).verdict == "FAIL"
    assert k.compare_runs(b, r)["status"] == "FAILURE_PRESENT"


def test_damaged_baseline_does_not_certify_coverage(capsys, tmp_path):
    assert main(["doctor", str(CASES / "df-9546-after.jsonl"), "--baseline", str(tmp_path / "missing.jsonl")]) == 2
    assert "UNREADABLE_TRACE" in capsys.readouterr().out


def test_watch_replays_cross_agent_and_state_faults(capsys, tmp_path):
    for path, code in [
        (CASES / "tasks/df-6083-old.jsonl", "CHILD_RESULT_DRIFT"),
        (CASES / "continuity/df-6918-old.jsonl", "COMPACTION_INPUT_DRIFT"),
        (k.write_jsonl(_bad(), tmp_path / "child.jsonl"), "SDK_INVALID_BINDING"),
    ]:
        assert main(["watch", str(path), "--format", "json"]) == 1
        alerts = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
        assert [a["code"] for a in alerts].count(code) == 1
    assert main(["watch", str(CASES / "tasks/df-6083-fixed.jsonl")]) == 0


def test_nested_corrupted_scope_cannot_be_silently_read(tmp_path):
    path = k.write_jsonl(_bad(), tmp_path / "child.jsonl")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps({"schema_version": "kleene.v1", "record_type": "meta", "scope": [0], "data": {}}) + "\n"
        )
    assert main(["verify", str(path)]) == 1
    with pytest.raises(ValueError):
        k.read_jsonl(path)


def test_identical_same_call_on_two_turns_does_not_prove_cross_link():
    rec = k.Recorder("app")
    messages = []
    for i in range(2):
        seq = rec.begin("reused", "same", {})
        child = rec.delegate("sub-" + str(i), call_id="reused", exec_seq=seq)
        child.request([k.ObservedMessage(0, "human", k.content_sha256("ask"))])
        child.finish("completed", output=str(i))
        rec.raw(seq, str(i))
        rec.visible(seq, str(i))
        rec.received(seq, "completed", output=str(i))
        messages.extend([k.assistant([("reused", "same", {})]), k.tool_message("reused", str(i))])
        rec.request(messages)
    assert rec.verify().verdict == "PASS"
    rec.bundle.children[0].exec_seq = None
    rec.bundle.children[1].exec_seq = None
    rec.bundle.children.reverse()
    assert rec.verify().verdict == "UNKNOWN"


def test_valid_json_unknown_observer_record_does_not_echo_metadata(tmp_path, capsys):
    m = {
        "schema_version": "kleene.v1",
        "record_type": "child_start",
        "data": {"task_id": "s", "call_id": "c", "parent_caller": "lead", "parent_run_id": "r", "evidence": "private"},
    }
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(m), encoding="utf8")
    assert main(["verify", str(path)]) == 2
    assert "private" not in capsys.readouterr().out
