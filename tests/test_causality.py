"""Counterexamples, legitimate windows and incomplete observations."""

from dataclasses import replace

import pytest

from kleene import (
    CoverageGap,
    EvidenceBundle,
    KleeneVerifier,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolVisibleRecord,
    TransformDecl,
    Verdict,
    canonical_json_sha256,
    content_sha256,
    read_jsonl,
    write_jsonl,
)


def observed(*outputs, run="r", caller="agent"):
    bundle = EvidenceBundle(mounted_stages={"tool_raw", "tool_visible", "model_physical"})
    for i, result in enumerate(outputs, start=1):
        key = (run, caller, i, "c", "lookup")
        bundle.tool_raw.append(ToolRawRecord(*key, canonical_json_sha256({}), content_sha256(result)))
        bundle.tool_visible.append(ToolVisibleRecord(*key, content_sha256(result)))
    return bundle


def pair(value, *, cid="c", name="lookup", args=None, placeholder=False):
    call = ObservedToolCall(0, cid, name, canonical_json_sha256(args or {}))
    return (
        ObservedMessage(0, "ai", content_sha256(""), tool_calls=(call,)),
        ObservedMessage(
            1, "tool", content_sha256(value), tool_call_id=cid, tool_name=name, is_interrupted_placeholder=placeholder
        ),
    )


def request(*messages, logical=1, attempt=1, run="r", caller="agent", count=None):
    indexed = tuple(replace(m, index=i) for i, m in enumerate(messages))
    req = ModelPhysicalRecord(run, caller, logical, attempt, indexed)
    return replace(req, visible_count=count) if count is not None else req


def codes(bundle, expected):
    report = KleeneVerifier().verify(bundle)
    assert report.verdict == expected, report
    return {f.code for f in report.findings}


def test_no_reuse_even_when_both_executions_have_same_bytes():
    bundle = observed("same", "same")
    bundle.model_physical = [request(*pair("same"))]
    assert "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST" in codes(bundle, Verdict.FAIL)
    bundle.model_physical = [request(*pair("same"), *pair("same"))]
    assert not codes(bundle, Verdict.PASS)


def test_out_of_order_parallel_returns_are_not_sequential_turns():
    bundle = observed("left", "right")
    bundle.tool_raw[1] = replace(bundle.tool_raw[1], tool_call_id="d")
    bundle.tool_visible[1] = replace(bundle.tool_visible[1], tool_call_id="d")
    bundle.tool_raw.reverse()
    bundle.tool_visible.reverse()
    a, left = pair("left")
    b, right = pair("right", cid="d")
    ai = replace(a, tool_calls=(*a.tool_calls, replace(b.tool_calls[0], position=1)))
    bundle.model_physical = [request(ai, right, left), request(ai, left, right, attempt=2)]
    assert not codes(bundle, Verdict.PASS)


def test_restored_history_cannot_borrow_a_later_execution():
    bundle = observed("fresh")
    bundle.model_physical = [
        request(*pair("prior"), count=0),
        request(*pair("prior"), *pair("fresh"), logical=2, count=1),
    ]
    assert "UNOBSERVED_TOOL_RESULT_IN_REQUEST" in codes(bundle, Verdict.UNKNOWN)
    bundle.model_physical = [request(*pair("prior"), *pair("fresh"), count=1)]
    assert "UNOBSERVED_TOOL_RESULT_IN_REQUEST" in codes(bundle, Verdict.UNKNOWN)


def test_history_only_result_never_counts_as_proof_of_future_delivery():
    bundle = observed("same")
    bundle.model_physical = [request(*pair("same"), count=0)]
    assert "NO_REQUEST_AFTER_EXECUTION" in codes(bundle, Verdict.UNKNOWN)


def test_restored_id_with_only_the_old_value_cannot_account_for_a_distinct_new_execution():
    b = observed("fresh")
    b.model_physical = [request(*pair("old"), count=0), request(*pair("old"), logical=2, count=1)]
    for outcome in (None, "aborted", "failed"):
        b.host_outcome = outcome
        assert "UNOBSERVED_TOOL_RESULT_IN_REQUEST" in codes(b, Verdict.UNKNOWN)
    b.host_outcome = "completed"
    assert "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST" in codes(b, Verdict.FAIL)
    b.model_physical.append(request(*pair("old"), *pair("fresh"), logical=3, count=1))
    assert "UNOBSERVED_TOOL_RESULT_IN_REQUEST" in codes(b, Verdict.UNKNOWN)


def test_same_value_is_not_enough_to_identify_a_restored_slot():
    b = observed("same")
    b.model_physical = [request(*pair("same"), count=0), request(*pair("same"), logical=2, count=1)]
    b.host_outcome = "completed"
    assert "UNOBSERVED_TOOL_RESULT_IN_REQUEST" in codes(b, Verdict.UNKNOWN)
    b.coverage_gaps = [CoverageGap("PARTIAL_HISTORY", "server history")]
    assert "PARTIAL_HISTORY" in codes(b, Verdict.UNKNOWN)


def test_replay_does_not_erase_earlier_conflict(tmp_path):
    bundle = observed("first", "second")
    bundle.model_physical = [
        request(*pair("second"), count=1),
        request(*pair("first"), *pair("second"), logical=2, count=2),
    ]
    assert "REQUEST_TOOL_RESULT_DRIFT" in codes(bundle, Verdict.FAIL)
    snapshot = read_jsonl(write_jsonl(bundle, tmp_path / "observations.jsonl"))
    assert snapshot == bundle
    assert KleeneVerifier().verify(snapshot) == KleeneVerifier().verify(bundle)


def test_compaction_and_window_changes_do_not_imply_first_delivery_failed():
    bundle = observed("a", "b")
    bundle.model_physical = [request(*pair("a"), count=1), request(*pair("b"), logical=2, count=2)]
    assert "HISTORY_WINDOW_CHANGED" in codes(bundle, Verdict.UNKNOWN)
    bundle.coverage_gaps = [CoverageGap("COMPACTION_UNSUPPORTED", "summary")]
    assert "COMPACTION_UNSUPPORTED" in codes(bundle, Verdict.UNKNOWN)
    bundle.model_physical[-1] = request(*pair("bad"), logical=2, count=2)
    assert "REQUEST_TOOL_RESULT_DRIFT" in codes(bundle, Verdict.FAIL)


def test_non_tool_message_indices_can_change_on_retry_but_bindings_cannot():
    bundle = observed("a")
    intro = ObservedMessage(0, "system", content_sha256("discardable hint"))
    bundle.model_physical = [request(intro, *pair("a")), request(*pair("a"), attempt=2)]
    assert not codes(bundle, Verdict.PASS)
    bundle.model_physical.append(request(*pair("a", name="other"), attempt=3))
    assert {"RETRY_BINDING_DRIFT", "ARGS_RESULT_MISMATCH"} <= codes(bundle, Verdict.FAIL)


def test_incomplete_ai_call_and_unknown_arguments_are_not_passes():
    bundle = observed()
    ai, result = pair("ok")
    bundle.model_physical = [request(ai)]
    assert "MISSING_TOOL_RESULT" in codes(bundle, Verdict.UNKNOWN)
    bundle = observed("ok")
    bundle.model_physical = [request(replace(ai, tool_calls=(replace(ai.tool_calls[0], args_elided=True),)), result)]
    assert "UNVERIFIED_ARGUMENTS" in codes(bundle, Verdict.UNKNOWN)


def test_placeholder_for_earlier_interruption_is_not_a_displaced_later_poll():
    bundle = observed("done")
    bundle.model_physical = [request(*pair("interrupted", placeholder=True), *pair("done"))]
    assert not codes(bundle, Verdict.PASS)
    bundle.model_physical = [request(*pair("interrupted", placeholder=True))]
    assert "EXECUTED_CALL_REPLACED_WITH_PLACEHOLDER" in codes(bundle, Verdict.FAIL)


@pytest.mark.parametrize("scope", [{"run": "other"}, {"caller": "other"}])
def test_identity_and_retry_scope_isolation(scope):
    bundle = observed("one")
    other = observed("two", **scope)
    bundle.tool_raw.extend(other.tool_raw)
    bundle.tool_visible.extend(other.tool_visible)
    bundle.model_physical = [request(*pair("one")), request(*pair("two"), **scope)]
    assert not codes(bundle, Verdict.PASS)
    bundle.model_physical[0] = request(*pair("two"))
    assert "REQUEST_TOOL_RESULT_DRIFT" in codes(bundle, Verdict.FAIL)


def test_partial_execution_is_not_a_substitute_for_a_complete_one():
    bundle = observed("a", "b")
    bundle.tool_raw.pop(0)
    bundle.model_physical = [request(*pair("a"), *pair("b"))]
    assert "INCOMPLETE_TOOL_OBSERVATION" in codes(bundle, Verdict.UNKNOWN)
    bundle = observed("a")
    bundle.tool_raw *= 2
    bundle.model_physical = [request(*pair("a"))]
    assert "DUPLICATE_EXECUTION_RECORD" in codes(bundle, Verdict.UNKNOWN)


def test_transform_annotation_cannot_justify_unrelated_later_changes():
    bundle = observed("full")
    raw = content_sha256("full")
    trail = (TransformDecl("truncated", "budget", source_sha256=raw),)
    bundle.tool_visible[0] = replace(
        bundle.tool_visible[0], visible_sha256=content_sha256("cut"), source_sha256=raw, transforms=trail
    )
    ai, message = pair("changed")
    for declarations in [(), trail]:
        bundle.model_physical = [request(ai, replace(message, source_sha256=raw, transforms=declarations))]
        assert "REQUEST_TOOL_RESULT_DRIFT" in codes(bundle, Verdict.FAIL)
    more = (*trail, TransformDecl("excerpt", "context", source_sha256=content_sha256("cut")))
    bundle.model_physical = [request(ai, replace(message, source_sha256=raw, transforms=more))]
    assert not codes(bundle, Verdict.PASS)


def test_conflicting_message_name_and_extra_result_are_detected():
    bundle = observed("a")
    ai, msg = pair("a")
    bundle.model_physical = [request(ai, replace(msg, tool_name="different"))]
    assert "TOOL_RESULT_NAME_MISMATCH" in codes(bundle, Verdict.FAIL)
    bundle.model_physical = [request(ai, msg, replace(msg, content_sha256=content_sha256("b")))]
    assert "DUPLICATE_TOOL_RESULT" in codes(bundle, Verdict.FAIL)
    bundle.model_physical = [request(ai, msg, replace(msg, tool_call_id="other"))]
    assert "ORPHAN_TOOL_RESULT" in codes(bundle, Verdict.FAIL)


def test_proven_stage_fault_survives_missing_later_stage():
    bundle = observed("a")
    bundle.tool_visible[0] = replace(bundle.tool_visible[0], visible_sha256=content_sha256("tampered"))
    bundle.mounted_stages.discard("model_physical")
    assert {"UNDECLARED_TRANSFORM", "MISSING_OBSERVER_STAGE"} <= codes(bundle, Verdict.FAIL)
