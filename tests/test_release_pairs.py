"""Independent enumeration of request histories, including the external report in Kleene #1."""

from collections import Counter
from dataclasses import replace
from itertools import product

import pytest

import kleene as k
from kleene.cli import main


def capture(ids, returns, *, partial=False):
    r = k.Recorder("control")
    for cid in ids:
        if cid in returns:
            seq = r.begin(cid, "read", {})
            r.raw(seq, "ok")
            r.visible(seq, "ok")
    if partial:
        r.gap("PARTIAL_HISTORY")
    r.request(
        ([k.assistant([(cid, "read", {}) for cid in ids])] if ids else [])
        + [k.tool_message(cid, "ok", name="read") for cid in returns]
    )
    return r.bundle


@pytest.mark.parametrize("legacy", [True, False])
def test_enumerated_results_are_a_bijection_before_passing(legacy):
    total = passed = 0
    for ids in ("", "A", "AB"):
        for n in range(4):
            for returns in product("ABC", repeat=n):
                if not (ids or returns):
                    continue
                b = capture(ids, returns)
                if legacy:
                    b.starts.clear()
                    b.model_physical[0] = replace(b.model_physical[0], visible_count=None)
                ok = k.KleeneVerifier().verify(b).verdict == "PASS"
                assert ok == (Counter(ids) == Counter(returns)), (ids, returns)
                total += 1
                passed += int(ok)
    assert (total, passed) == (119, 3)


def test_extra_mid_batch_result_in_complete_and_partial_inputs(tmp_path):
    for partial, verdict in [(False, "FAIL"), (True, "UNKNOWN")]:
        b = capture("AB", "BCA", partial=partial)
        report = k.KleeneVerifier().verify(b)
        f = next(f for f in report.findings if f.code == "ORPHAN_TOOL_RESULT")
        assert report.verdict == f.severity == verdict
        assert f.details["message_index"] == 2 and f.details["tool_call_id"] == "C"
        assert main(["verify", str(k.write_jsonl(b, tmp_path / "test.jsonl"))]) == (2 if partial else 1)
    assert k.KleeneVerifier().verify(capture("AB", "BA")).verdict == "PASS"


def test_dropped_call_between_two_results_must_not_look_like_a_proven_duplicate():
    # A partial projection may omit the next call while preserving its result.
    # In a complete turn the same two results do prove an extra return.
    assert k.KleeneVerifier().verify(capture("A", "AA")).verdict == "FAIL"
    assert k.KleeneVerifier().verify(capture("A", "AA", partial=True)).verdict == "UNKNOWN"


def test_unobserved_call_in_partial_source_and_send_is_not_an_sdk_contradiction(tmp_path, capsys):
    b = capture("AB", "BCA", partial=True)
    b.sdk_requests.append(k.SDKRequest(1, "openai-chat", b.model_physical[0].messages))
    report = k.KleeneVerifier().verify(b)
    assert report.verdict == "UNKNOWN"
    assert not report.first_failure
    assert main(["watch", str(k.write_jsonl(b, tmp_path / "partial.jsonl"))]) == 0
    assert "FAIL" not in capsys.readouterr().out


def test_a_complete_pair_still_detects_content_change_despite_partial_history():
    b = capture("AB", "BA", partial=True)
    ai, one, two = b.model_physical[0].messages
    b.sdk_requests.append(
        k.SDKRequest(1, "openai-chat", (ai, one, replace(two, content_sha256=k.content_sha256("altered"))))
    )
    assert k.KleeneVerifier().verify(b).first_failure.code == "SDK_RESULT_DRIFT"


def test_a_partial_ambiguous_history_cannot_mask_the_independent_sdk_drift(tmp_path, capsys):
    b = capture("AB", "BCA", partial=True)
    messages = list(b.model_physical[0].messages)
    messages[-1] = replace(messages[-1], content_sha256=k.content_sha256("other"))
    b.sdk_requests.append(k.SDKRequest(1, "openai-chat", tuple(messages)))
    assert k.KleeneVerifier().verify(b).first_failure.code == "SDK_RESULT_DRIFT"
    assert main(["watch", str(k.write_jsonl(b, tmp_path / "partial.jsonl"))]) == 1
    assert "SDK_RESULT_DRIFT" in capsys.readouterr().out


def test_partial_server_history_does_not_require_an_identical_pair_count():
    b = capture("A", "A", partial=True)
    b.sdk_requests.append(k.SDKRequest(1, "openai-chat", ()))
    assert k.KleeneVerifier().verify(b).verdict == "UNKNOWN"
    b.coverage_gaps[0] = k.CoverageGap("PARTIAL_HISTORY", "other", {"caller": "someone-else"})
    assert k.KleeneVerifier().verify(b).first_failure.code == "SDK_CALL_COUNT_CHANGED"


def test_legacy_provider_call_with_uncertain_arguments_is_not_a_confirmed_orphan():
    b = capture("A", "A")
    req = b.model_physical[0]
    b.model_physical[0] = replace(
        req, visible_count=None, messages=(replace(req.messages[0], tool_calls=()), req.messages[1])
    )
    assert k.KleeneVerifier().verify(b).verdict == "UNKNOWN"


@pytest.mark.parametrize("wrong", ["content", "id", "status", "source"])
def test_unsigned_budget_observation_still_checks_the_next_boundary(wrong, tmp_path):
    from zipfile import ZipFile

    b = capture("A", "A")
    clip = k.content_sha256("preview")
    trail = (k.TransformDecl("truncated", "runtime", unbound=True),)
    b.tool_visible[0] = replace(b.tool_visible[0], visible_sha256=clip, transforms=trail)
    ai, tool = b.model_physical[0].messages
    observed = replace(tool, content_sha256=clip, transforms=trail, status="success")
    b.model_physical[0] = replace(b.model_physical[0], messages=(ai, observed))
    base = k.KleeneVerifier().verify(b)
    assert base.verdict == "UNKNOWN" and [f.code for f in base.findings] == ["TRANSFORM_SOURCE_UNOBSERVED"]
    archive = tmp_path / "case.zip"
    k.export_repro(b, archive)
    with ZipFile(archive) as z:
        path = tmp_path / "replay.jsonl"
        path.write_bytes(z.read("trace.jsonl"))
    assert k.KleeneVerifier().verify(k.read_jsonl(path)).verdict == "UNKNOWN"
    if wrong == "source":
        b.tool_visible[0] = replace(b.tool_visible[0], source_sha256=k.content_sha256("other"))
    else:
        field = {
            "content": {"content_sha256": k.content_sha256("other")},
            "id": {"tool_call_id": "B"},
            "status": {"status": "error"},
        }[wrong]
        b.model_physical[0] = replace(b.model_physical[0], messages=(ai, replace(observed, **field)))
    assert k.KleeneVerifier().verify(b).verdict == "FAIL"
