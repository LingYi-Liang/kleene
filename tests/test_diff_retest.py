"""A passing answer can bypass the exact boundary which failed in the other trace."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

import kleene as k
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"


def test_identical_failure_is_not_missing_coverage():
    bad = k.read_jsonl(CASES / "sdk/adk-8829-fallback.jsonl")
    result = k.compare_runs(bad, bad)
    assert result["status"] == "FAILURE_PRESENT"
    assert result["coverage_lost"] == result["baseline_missing"] == []
    assert not result["new_failure_codes"] and not result["absent_failure_codes"]


def reply(rec, fault=None, tool="read"):
    if tool:
        seq = rec.begin("t", tool, {})
        rec.raw(seq, "fresh")
        rec.visible(seq, "fresh")
        messages = [k.assistant([("t", tool, {})]), k.tool_message("t", "old" if fault == "model" else "fresh")]
    else:
        messages = [k.ObservedMessage(0, "human", k.content_sha256("What is the current state?"))]
    req = rec.request(messages)
    sent = rec.bundle.model_physical[-1].messages
    if fault == "sdk":
        sent = (*sent[:-1], replace(sent[-1], content_sha256=k.content_sha256("other")))
    rec.bundle.sdk_requests.append(k.SDKRequest(req, "openai-chat", sent))
    return rec.bundle


def team(fault=None, *, tool="read", failed=False, agent="worker", observe_lead=True):
    r = k.Recorder("p")
    seq = r.begin("dispatch", "task", {})
    c = r.delegate("c", call_id="dispatch", exec_seq=seq, agent=agent)
    reply(c, fault, tool)
    status = "failed" if failed else "completed"
    c.finish(status, output=None if failed else "answer")
    value = "error" if failed else "stale" if fault == "return" else "answer"
    r.raw(seq, value)
    r.visible(seq, value)
    r.received(seq, status, output=None if failed else value)
    req = r.request([k.assistant([("dispatch", "task", {})]), k.tool_message("dispatch", value)])
    if observe_lead:
        r.bundle.sdk_requests.append(k.SDKRequest(req, "openai-chat", r.bundle.model_physical[-1].messages))
    return r.bundle


def assert_unretested(fault, skipped):
    assert k.diagnose(fault)["verdict"] == "FAIL"
    assert k.diagnose(skipped)["verdict"] == "PASS"
    lost = k.compare_runs(fault, skipped)
    assert lost["status"] == "INCONCLUSIVE" and lost["verdict"] == "UNKNOWN"
    assert lost["coverage_lost"] and not lost["absent_failure_codes"]
    new = k.compare_runs(skipped, fault)
    assert new["status"] == "FAILURE_PRESENT" and new["verdict"] == "FAIL"
    assert not new["new_failure_codes"]


@pytest.mark.parametrize("layer", ["model", "sdk"])
def test_no_tool_request_cannot_prove_repair_or_regression(layer, tmp_path, capsys):
    bad = reply(k.Recorder("a"), layer)
    plain = reply(k.Recorder("b"), tool=None)
    clean = reply(k.Recorder("c"))
    assert k.compare_runs(clean, plain)["status"] == "BEHAVIOR_CHANGED"
    assert k.compare_runs(bad, clean)["status"] == "NO_LONGER_OBSERVED"
    assert k.compare_runs(clean, bad)["status"] == "NEW_FAILURE"
    assert_unretested(bad, plain)
    a, b = [str(k.write_jsonl(t, tmp_path / (name + ".jsonl"))) for t, name in [(bad, "bad"), (plain, "plain")]]
    assert main(["diff", a, b, "--lang", "zh"]) == 2
    assert "工具交接" in capsys.readouterr().out
    assert main(["diff", b, a, "--lang", "en"]) == 1
    assert "baseline" in capsys.readouterr().out.lower()


@pytest.mark.parametrize("layer", ["model", "sdk"])
def test_lead_delivery_cannot_substitute_for_unexercised_child(layer):
    assert_unretested(team(layer), team(tool=None))
    assert_unretested(team(layer), team(agent="different"))
    assert k.compare_runs(team(layer), team())["status"] == "NO_LONGER_OBSERVED"


def test_failed_child_without_a_result_does_not_retest_completed_handoff():
    assert_unretested(team("return"), team(failed=True))


def test_same_child_sdk_exercised_without_lead_hook_on_both_sides():
    good, bad = team(observe_lead=False), team("sdk", observe_lead=False)
    assert k.compare_runs(good, bad)["status"] == "NEW_FAILURE"
    assert k.compare_runs(bad, good)["status"] == "NO_LONGER_OBSERVED"


@pytest.mark.parametrize("layer", ["return", "sdk", "model"])
def test_generated_test_rejects_unexercised_child_boundary(layer, tmp_path):
    bad, good = team(layer), team()
    skipped = team(failed=True) if layer == "return" else team(tool=None)
    dest = tmp_path / "regression"
    with pytest.raises(ValueError, match="boundary"):
        k.generate_test(bad, dest, control=skipped)
    assert not dest.exists()
    k.generate_test(bad, dest, control=good)
    expected = json.loads((dest / "expected.json").read_text("utf8"))
    k.assert_regression(good, expected)
    with pytest.raises(AssertionError):
        k.assert_regression(skipped, expected)


def test_generated_child_sdk_check_does_not_require_a_lead_hook(tmp_path):
    bad, good = team("sdk", observe_lead=False), team(observe_lead=False)
    dest = tmp_path / "regression"
    k.generate_test(bad, dest, control=good)
    k.assert_regression(good, json.loads((dest / "expected.json").read_text("utf8")))


@pytest.mark.parametrize("source", ["df-9546-before.jsonl", "sdk/df-9546-before.jsonl"])
def test_replayed_poll_fault_vs_a_tool_free_answer(source):
    assert_unretested(k.read_jsonl(CASES / source), reply(k.Recorder("plain"), tool=None))


@pytest.mark.parametrize("layer", ["sdk", "model", "visible"])
def test_status_requires_explicit_evidence_at_both_ends(layer):
    def status_trace(change, measured):
        b = reply(k.Recorder("worker"))
        if not measured:
            b.tool_visible[0] = replace(b.tool_visible[0], status=None)
        if change and layer == "visible":
            b.tool_raw[0] = replace(b.tool_raw[0], status="error")
        ai, msg = b.model_physical[0].messages
        msg = replace(msg, status=("error" if change and layer == "model" else "success") if measured else None)
        b.model_physical[0] = replace(b.model_physical[0], messages=(ai, msg))
        wire = replace(msg, status="error") if change and layer == "sdk" else msg
        b.sdk_requests[0] = replace(b.sdk_requests[0], messages=(ai, wire))
        return b

    bad = status_trace(True, True)
    assert_unretested(bad, status_trace(False, False))
    assert k.compare_runs(bad, status_trace(False, True))["status"] == "NO_LONGER_OBSERVED"


def test_passing_first_attempt_does_not_exercise_a_retry():
    def replay(change):
        b = reply(k.Recorder("worker"))
        b.sdk_requests.clear()
        if change is not None:
            req = b.model_physical[0]
            ai, msg = req.messages
            if change:
                msg = replace(msg, content_sha256=k.content_sha256("wrong"))
            b.model_physical.append(replace(req, attempt=2, messages=(ai, msg)))
        return b

    bad = replay(True)
    assert "RETRY_BINDING_DRIFT" in k.diagnose(bad)["failures"]
    assert_unretested(bad, replay(None))
    assert k.compare_runs(bad, replay(False))["status"] == "NO_LONGER_OBSERVED"


@pytest.mark.parametrize("layer", ["model", "sdk"])
def test_an_unrelated_tool_cannot_stand_in_for_the_failed_one(layer):
    assert_unretested(reply(k.Recorder("a"), layer), reply(k.Recorder("b"), tool="think"))


@pytest.mark.parametrize("folder", ["", "sdk/"])
def test_one_poll_cannot_retest_a_stale_second_poll(folder):
    bad, good = [k.read_jsonl(CASES / f"{folder}df-9546-{side}.jsonl") for side in ("before", "after")]
    request = good.model_physical[0]
    single = replace(
        good,
        tool_raw=good.tool_raw[:1],
        tool_visible=good.tool_visible[:1],
        model_physical=[replace(request, messages=request.messages[:-2], visible_count=1)],
        sdk_requests=[replace(s, messages=s.messages[:2]) for s in good.sdk_requests],
    )
    assert_unretested(bad, single)
    assert k.compare_runs(bad, good)["status"] == "NO_LONGER_OBSERVED"


def test_provider_switch_cannot_retest_a_serializer_or_look_like_an_upgrade_regression():
    bad, good = [k.read_jsonl(CASES / f"sdk/df-9546-{v}.jsonl") for v in ("before", "after")]
    switched = replace(good, sdk_requests=[replace(good.sdk_requests[0], provider="openai-chat")])
    assert_unretested(bad, switched)
    assert k.compare_runs(good, switched)["status"] == "BEHAVIOR_CHANGED"
    assert "sdk_provider" in k.compare_runs(bad, switched)["coverage_lost"]


def test_child_serializer_cannot_borrow_the_parent_hook(tmp_path):
    bad, good, switched = team("sdk"), team(), team()
    child = switched.children[0].evidence
    child.sdk_requests[0] = replace(child.sdk_requests[0], provider="anthropic")
    assert_unretested(bad, switched)
    assert k.compare_runs(good, switched)["status"] == "BEHAVIOR_CHANGED"
    with pytest.raises(ValueError, match="boundary"):
        k.generate_test(bad, tmp_path / "wrong", control=switched, preview=True)
    k.generate_test(bad, tmp_path / "suite", control=good)
    expected = json.loads((tmp_path / "suite/expected.json").read_text("utf8"))
    with pytest.raises(AssertionError):
        k.assert_regression(switched, expected)
    k.assert_regression(good, expected)
    # Early 0.2 previews supplied four fields, before the provider was recorded.
    expected["boundaries"] = [fields[:4] for fields in expected["boundaries"]]
    k.assert_regression(good, expected)


@pytest.mark.parametrize("names", [("new", "read"), ("read", "new")])
def test_one_comparable_error_is_sufficient_but_recovery_needs_all(names):
    good = reply(k.Recorder("old"))
    r = k.Recorder("new")
    for name in names:
        seq = r.begin(name, name, {})
        r.raw(seq, name)
        r.visible(seq, name)
    r.request([k.assistant([(name, name, {}) for name in names]), *(k.tool_message(name, name) for name in names)])
    ai, one, two = r.bundle.model_physical[0].messages
    bad = (ai, replace(one, content_sha256=two.content_sha256), replace(two, content_sha256=one.content_sha256))
    r.bundle.sdk_requests.append(k.SDKRequest(1, "openai-chat", bad))
    diff = k.compare_runs(good, r.bundle)
    assert diff["status"] == "NEW_FAILURE" and diff["new_failure_codes"] == ["SDK_RESULT_DRIFT"]
    assert diff["after"]["first_failure"]["tool_name"] == names[0]
    assert diff["after"]["failures"]["SDK_RESULT_DRIFT"] == 2
    lost = k.compare_runs(r.bundle, good)
    assert lost["status"] == "INCONCLUSIVE" and not lost["absent_failure_codes"]
