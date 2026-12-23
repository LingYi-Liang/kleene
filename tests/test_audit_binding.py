"""Check temporal evidence without assuming that IDs are unique across turns."""

from dataclasses import replace

import pytest
from test_causality import codes, observed, pair, request

from kleene import CoverageGap, KleeneVerifier, Verdict


@pytest.mark.parametrize("interrupted_first", [False, True])
def test_reused_id_preserves_the_already_observed_placeholder_slot(interrupted_first):
    b = observed("done")
    result = pair("done")
    marker = pair("interrupted", placeholder=True)
    first, second = (marker, result) if interrupted_first else (result, marker)
    b.model_physical = [
        request(*first, count=int(not interrupted_first)),
        request(*first, *second, logical=2, count=1),
    ]
    assert not codes(b, Verdict.PASS)
    b.model_physical[1] = request(*second, *first, logical=2, count=1)
    fault = KleeneVerifier().verify(b).first_failure
    assert fault is not None
    assert fault.code == "PLACEHOLDER_OCCURRENCE_DRIFT"
    assert fault.details["request_index"] == 2


@pytest.mark.parametrize("gap", ["COMPACTION_UNSUPPORTED", "PARTIAL_HISTORY"])
def test_earlier_delivered_result_can_be_absent_after_compaction(gap):
    b = observed("old")
    b.model_physical = [
        request(*pair("old"), count=1),
        request(*pair("interrupted", placeholder=True), logical=2, count=1),
    ]
    b.coverage_gaps.append(CoverageGap(gap, "Incomplete window"))
    assert gap in codes(b, Verdict.UNKNOWN)


def parallel():
    b = observed("one", "two")
    b.tool_raw[1] = replace(b.tool_raw[1], tool_call_id="d")
    b.tool_visible[1] = replace(b.tool_visible[1], tool_call_id="d")
    a, left = pair("one")
    c, right = pair("two", cid="d")
    together = replace(a, tool_calls=(a.tool_calls[0], replace(c.tool_calls[0], position=1)))
    b.model_physical = [request(together, left, right, count=2)]
    return b, a, left, c, right


def test_parallel_call_permutation_on_retry_is_harmless():
    b, a, left, c, right = parallel()
    reversed_calls = replace(c, tool_calls=(c.tool_calls[0], replace(a.tool_calls[0], position=1)))
    b.model_physical.append(request(reversed_calls, right, left, attempt=2, count=2))
    assert not codes(b, Verdict.PASS)


@pytest.mark.parametrize("merge", [False, True])
def test_splitting_or_merging_turns_on_retry_changes_causality(merge):
    b, a, left, c, right = parallel()
    b.model_physical.append(request(a, left, c, right, attempt=2, count=2))
    if merge:
        first, second = b.model_physical
        b.model_physical = [replace(second, attempt=1), replace(first, attempt=2)]
    assert "RETRY_BINDING_DRIFT" in codes(b, Verdict.FAIL)


def test_retry_trimming_a_complete_prefix_needs_more_evidence():
    b, a, left, c, right = parallel()
    b.model_physical = [request(a, left, c, right, count=2), request(c, right, attempt=2, count=2)]
    assert "HISTORY_WINDOW_CHANGED" in codes(b, Verdict.UNKNOWN)
    b.model_physical[1] = request(a, left, attempt=2, count=2)
    assert "RETRY_BINDING_DRIFT" in codes(b, Verdict.FAIL)


@pytest.mark.parametrize("stage", ["tool_raw", "tool_visible"])
def test_later_incomplete_pair_cannot_cancel_an_earlier_proof(stage):
    b = observed("one", "two")
    getattr(b, stage).pop()
    b.model_physical = [
        request(*pair("wrong"), count=1),
        request(*pair("one"), *pair("two"), logical=2, count=len(b.tool_visible)),
    ]
    assert {"INCOMPLETE_TOOL_OBSERVATION", "REQUEST_TOOL_RESULT_DRIFT"} <= codes(b, Verdict.FAIL)
    b.model_physical[0] = request(*pair("one"), count=1)
    assert "INCOMPLETE_TOOL_OBSERVATION" in codes(b, Verdict.UNKNOWN)


def test_status_changes_are_checked_separately_from_content():
    b = observed("same")
    b.tool_raw[0] = replace(b.tool_raw[0], status="error")
    b.model_physical = [request(*pair("same"), count=1)]
    assert "TOOL_STATUS_DRIFT" in codes(b, Verdict.FAIL)
    b.tool_visible[0] = replace(b.tool_visible[0], status="error")
    assert not codes(b, Verdict.PASS)
    ai, tool = pair("same")
    b.model_physical = [request(ai, replace(tool, status="error"), count=1)]
    assert not codes(b, Verdict.PASS)
    b.model_physical = [request(ai, replace(tool, status="success"), count=1)]
    assert "TOOL_STATUS_DRIFT" in codes(b, Verdict.FAIL)


def test_unreadable_tail_cannot_prove_omission_or_hide_structural_conflict():
    b = observed("one")
    b.model_physical = [request(count=1)]
    b.coverage_gaps.append(CoverageGap("UNREADABLE_TRACE", "Partial file"))
    assert "UNREADABLE_TRACE" in codes(b, Verdict.UNKNOWN)
    b.model_physical = [request(pair("one")[1], count=1)]
    assert "ORPHAN_TOOL_RESULT" in codes(b, Verdict.FAIL)


def test_retained_result_with_unambiguous_status_flip_is_still_a_fault():
    b = observed("first", "second")
    b.coverage_gaps.append(CoverageGap("COMPACTION_UNSUPPORTED", "Earlier turn omitted"))
    ai, result = pair("second")
    b.model_physical = [request(ai, replace(result, status="success"), count=2)]
    assert "COMPACTION_UNSUPPORTED" in codes(b, Verdict.UNKNOWN)
    b.model_physical = [request(ai, replace(result, status="error"), count=2)]
    assert "TOOL_STATUS_DRIFT" in codes(b, Verdict.FAIL)
    # Identical output with different observed statuses is ambiguous.
    b.tool_raw[0] = replace(b.tool_raw[1], exec_seq=1, status="error")
    b.tool_visible[0] = replace(b.tool_visible[1], exec_seq=1, status="error")
    assert "COMPACTION_UNSUPPORTED" in codes(b, Verdict.UNKNOWN)
