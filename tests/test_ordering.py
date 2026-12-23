from dataclasses import replace

from test_causality import codes, observed, pair, request

from kleene import CoverageGap, KleeneVerifier, Verdict, content_sha256


def test_a_later_tool_fault_does_not_hide_first_bad_request():
    bundle = observed("first", "second")
    bundle.model_physical = [
        request(*pair("wrong"), count=1),
        request(*pair("first"), *pair("changed"), logical=2, count=2),
    ]
    bundle.tool_visible[1] = replace(bundle.tool_visible[1], visible_sha256=content_sha256("changed"))
    report = KleeneVerifier().verify(bundle)
    first = report.first_failure
    assert first.code == "REQUEST_TOOL_RESULT_DRIFT"
    assert first.details["exec_seq"] == 1
    assert report.findings[1].code == "UNDECLARED_TRANSFORM"


def test_same_id_later_return_cannot_satisfy_previous_unobserved_history():
    bundle = observed("new")
    bundle.model_physical = [
        request(*pair("prior"), count=0),
        request(*pair("prior"), *pair("wrong"), logical=2, count=1),
    ]
    assert "REQUEST_TOOL_RESULT_DRIFT" in codes(bundle, Verdict.FAIL)


def test_shorter_history_cannot_reuse_a_single_execution_twice():
    bundle = observed("a", "b", "c")
    bundle.model_physical = [
        request(*pair("a"), *pair("b"), count=2),
        request(*pair("c"), *pair("c"), logical=2, count=3),
    ]
    assert "REQUEST_TOOL_RESULT_DRIFT" in codes(bundle, Verdict.FAIL)


def test_stale_window_does_not_prove_delivery_of_a_new_result():
    bundle = observed("a", "b")
    bundle.model_physical = [request(*pair("a"), count=1), request(*pair("a"), logical=2, count=2)]
    assert "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST" in codes(bundle, Verdict.FAIL)


def test_history_loss_identifies_request_and_missing_result():
    bundle = observed("a")
    bundle.model_physical = [request(*pair("a"), count=1), request(logical=2, count=1)]
    report = KleeneVerifier().verify(bundle)
    assert report.verdict == Verdict.UNKNOWN
    assert report.findings[0].details["last_seen_request"] == 1
    assert report.findings[0].details["tool_name"] == "lookup"
    assert report.findings[0].details["request_index"] == 2


def test_placeholder_in_earlier_snapshot_is_independent_of_a_later_execution():
    bundle = observed("new")
    bundle.model_physical = [
        request(*pair("interrupted", placeholder=True)),
        request(*pair("interrupted", placeholder=True), *pair("new"), logical=2),
    ]
    assert not codes(bundle, Verdict.PASS)


def test_compaction_cannot_hide_a_missing_delivery_in_another_run():
    bundle = observed("result")
    bundle.model_physical = [request(count=1)]
    bundle.coverage_gaps.append(CoverageGap("COMPACTION_UNSUPPORTED", "summary", {"run_id": "other"}))
    assert "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST" in codes(bundle, Verdict.FAIL)


def test_partial_history_is_explicitly_inconclusive():
    bundle = observed()
    _, tool = pair("prior")
    bundle.model_physical = [request(tool)]
    bundle.coverage_gaps.append(CoverageGap("PARTIAL_HISTORY", "server state"))
    assert "PARTIAL_HISTORY" in codes(bundle, Verdict.UNKNOWN)


def test_ambiguous_same_turn_id_cannot_prove_omission():
    bundle = observed("a")
    ai, result = pair("a")
    calls = (ai.tool_calls[0], replace(ai.tool_calls[0], position=1))
    bundle.model_physical = [request(replace(ai, tool_calls=calls), result)]
    assert "AMBIGUOUS_CALL_ID" in codes(bundle, Verdict.UNKNOWN)


def test_legal_retry_after_explicit_compaction():
    bundle = observed("old")
    bundle.model_physical = [request(*pair("old"), count=1), request(attempt=2, count=1)]
    bundle.coverage_gaps.append(CoverageGap("COMPACTION_UNSUPPORTED", "summary"))
    assert "COMPACTION_UNSUPPORTED" in codes(bundle, Verdict.UNKNOWN)


def test_retry_drift_on_replacement_still_fails_with_compaction():
    bundle = observed("old")
    bundle.model_physical = [request(*pair("old"), count=1), request(*pair("new"), attempt=2, count=1)]
    bundle.coverage_gaps.append(CoverageGap("COMPACTION_UNSUPPORTED", "summary"))
    assert "RETRY_BINDING_DRIFT" in codes(bundle, Verdict.FAIL)


def test_legacy_full_snapshot_exposes_unobserved_previous_run():
    bundle = observed("new")
    bundle.model_physical = [request(*pair("previous")), request(*pair("previous"), *pair("new"), logical=2)]
    assert "UNOBSERVED_TOOL_RESULT_IN_REQUEST" in codes(bundle, Verdict.UNKNOWN)


def test_first_missing_delivery_has_a_known_request_boundary():
    bundle = observed("a")
    bundle.model_physical = [request(count=0), request(logical=2, count=1), request(logical=3, count=1)]
    fault = KleeneVerifier().verify(bundle).first_failure
    assert fault.code == "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST"
    assert fault.details["request_index"] == 2


def test_inconsistent_history_must_not_draw_conclusions_from_untrusted_identifiers():
    bundle = observed("a")
    bundle.coverage_gaps.append(
        CoverageGap(
            "CUSTOM", "user-defined coverage", {"stage": "model_physical", "request_index": "legacy", "run_id": "r"}
        )
    )
    bundle.model_physical = [request(*pair("b"))]
    assert "REQUEST_TOOL_RESULT_DRIFT" in codes(bundle, Verdict.FAIL)


def test_restore_then_retain_only_a_new_window():
    bundle = observed("current")
    bundle.model_physical = [request(*pair("previous"), count=0), request(*pair("current"), logical=2, count=1)]
    assert "UNOBSERVED_TOOL_RESULT_IN_REQUEST" in codes(bundle, Verdict.UNKNOWN)


def test_incomplete_scope_does_not_implicate_another_execution_with_same_sequence():
    bundle = observed("a")
    bundle.tool_visible[0] = replace(bundle.tool_visible[0], caller="other")
    bundle.model_physical = [request(*pair("a"))]
    assert "INCOMPLETE_TOOL_OBSERVATION" in codes(bundle, Verdict.UNKNOWN)


def test_old_observer_may_have_omitted_provider_only_calls():
    # Before 0.2 the collector only recorded AIMessage.tool_calls. A raw
    # provider call next to its result could look like an empty assistant turn.
    b = observed()
    ai, msg = pair("previous")
    b.model_physical = [request(replace(ai, tool_calls=()), msg)]
    assert "UNRECORDED_CALL_SHAPE" in codes(b, Verdict.UNKNOWN)


def test_historical_placeholder_does_not_consume_current_delivery():
    b = observed("new")
    previous = pair("historical")
    b.model_physical = [
        request(*previous, count=0),
        request(*previous, *pair("interrupted", placeholder=True), logical=2, count=1),
    ]
    assert "EXECUTED_CALL_REPLACED_WITH_PLACEHOLDER" in codes(b, Verdict.FAIL)


def test_partial_history_does_not_invalidate_a_complete_contradiction_within_one_turn():
    b = observed("replaced")
    ai, msg = pair("new")
    b.model_physical = [request(ai, msg, count=1)]
    b.coverage_gaps.append(CoverageGap("PARTIAL_HISTORY", "delta"))
    assert "REQUEST_TOOL_RESULT_DRIFT" in codes(b, Verdict.FAIL)
