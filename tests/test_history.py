"""Regression cases from real production modules. See regressions/README.md."""

from pathlib import Path

import pytest

from kleene import KleeneVerifier, Verdict, read_jsonl

CASES = Path(__file__).parent / "regressions"


@pytest.mark.parametrize(
    ("pr", "reason", "location"),
    [
        ("9261", "ARGS_RESULT_MISMATCH", 0),
        ("9569", "ORPHAN_TOOL_RESULT", 1),
        ("9546", "REQUEST_TOOL_RESULT_DRIFT", 2),
    ],
)
def test_deerflow_module_before_and_after(pr, reason, location):
    def replay(version):
        return KleeneVerifier().verify(read_jsonl(CASES / f"df-{pr}-{version}.jsonl"))

    before, after = replay("before"), replay("after")
    assert after.verdict is Verdict.PASS
    assert before.verdict is Verdict.FAIL
    fault = next(f for f in before.findings if f.code == reason)
    assert fault.details["request_index"] == 1
    assert fault.details["message_index"] == location
    if pr == "9546":
        assert fault.details["exec_seq"] == 2


def test_google_adk_8829_ids_must_match_even_when_execution_was_not_observed():
    fallback = read_jsonl(CASES / "adk-8829-fallback.jsonl")
    explicit = read_jsonl(CASES / "adk-8829-explicit.jsonl")
    report = KleeneVerifier().verify(fallback)
    assert report.verdict is Verdict.FAIL
    assert report.first_failure.code == "TOOL_RESULT_ID_MISMATCH"
    assert report.first_failure.details["expected_call_id"] == "call_adk_fallback_0"
    assert report.first_failure.details["tool_call_id"] == "call_adk_fallback_1"
    assert KleeneVerifier().verify(explicit).verdict is Verdict.PASS
    # With both observations limited to just the outgoing request, only
    # the contradictory pair can be decided conclusively.
    explicit.tool_raw.clear()
    explicit.tool_visible.clear()
    explicit.mounted_stages = fallback.mounted_stages.copy()
    assert KleeneVerifier().verify(explicit).verdict is Verdict.UNKNOWN


def test_langgraph_7989_batch_has_one_owner_per_result():
    good = read_jsonl(CASES / "langgraph-7989-normal.jsonl")
    extra = read_jsonl(CASES / "langgraph-7989-extra.jsonl")
    assert KleeneVerifier().verify(good).verdict is Verdict.PASS
    report = KleeneVerifier().verify(extra)
    assert report.verdict is Verdict.FAIL
    # Both results claim the same call. Choosing the first to make a content
    # comparison would turn an ordering accident into an unsupported cause.
    assert [f.code for f in report.findings] == ["DUPLICATE_TOOL_RESULT"]
    assert report.first_failure.details["tool_call_id"] == "b"
