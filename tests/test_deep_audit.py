"""Relations lost from aggregate counts and from a status-only report."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

import kleene as k

BASE = Path(__file__).parent / "regressions"


def populated():
    return k.read_jsonl(BASE / "tasks/df-6083-fixed.jsonl")


def test_child_usage_changes_without_invoking_a_different_worker():
    original = populated()
    current = deepcopy(original)
    current.children[0].evidence.token_usage.append(k.TokenUsage(1, 118, 14))
    result = k.compare_runs(original, current)
    assert result["verdict"] == "PASS" and result["status"] == "USAGE_CHANGED"
    assert result["metrics"]["child_input_tokens"] == [None, 118]
    current.returns[0] = replace(current.returns[0], input_tokens=229)
    assert k.doctor(current)["coverage"]["usage"] != "observed"
    assert k.compare_runs(original, current)["status"] == "USAGE_CHANGED"


@pytest.mark.parametrize("strict", [False, True])
def test_compaction_order_requires_a_contract(strict, tmp_path):
    b = populated()
    event = k.Compaction.capture(
        before=["a", "b", "a", "c"], sources=["a", "a"], kept=["c", "b"], summary="s", stored="s", preserve_order=strict
    )
    b.compactions.append(event)
    report = k.KleeneVerifier().verify(k.read_jsonl(k.write_jsonl(b, tmp_path / "reordered.jsonl")))
    assert report.verdict == ("FAIL" if strict else "UNKNOWN")
    assert report.findings[0].code == "COMPACTION_ORDER_CHANGED"
    b.compactions[0] = replace(event, kept=tuple(reversed(event.kept)))
    assert k.KleeneVerifier().verify(b).verdict == "PASS"


def test_identical_digests_can_have_more_than_one_valid_partition():
    # Picking the earliest 'a' for the source would lose the only legal placement of b.
    b = populated()
    event = k.Compaction.capture(
        before=["a", "b", "a", "c"], sources=["a", "c"], kept=["a", "b"], summary="s", stored="s"
    )
    b.compactions.append(event)
    assert k.KleeneVerifier().verify(b).verdict == "PASS"
    # Both arrays separately appear as subsequences, but they need the very same first 'a'.
    b.compactions[0] = k.Compaction.capture(
        before=["a", "b", "c", "a"], sources=["a", "c"], kept=["a", "b"], summary="s", stored="s"
    )
    assert k.KleeneVerifier().verify(b).verdict == "UNKNOWN"


def test_a_real_compaction_can_be_exercised_as_a_source_drop():
    b = k.read_jsonl(BASE / "continuity/df-6918-fixed.jsonl")
    r = k.exercise(b)
    assert r["verdict"] == "PASS" and "summary_cut" in {x["name"] for x in r["checks"]}


def test_parallel_order_controls_with_sdk_evidence_replay_through_a_user_adapter():
    observed = []

    def keep(case):
        if case.name == "parallel_reorder":
            observed.append(case.bundle)
        return case.bundle

    k.exercise(adapter=keep)
    b = observed[0]
    tool = b.model_physical[0]
    b.sdk_requests.append(k.SDKRequest(1, "openai-chat", tool.messages))
    got = k.exercise(b)
    assert got["verdict"] == "PASS"
    assert {"parallel_reorder", "sdk_swap"} <= {r["name"] for r in got["checks"]}


def test_without_verified_child_profile_different_episodes_are_inconclusive(tmp_path):
    original = k.read_jsonl(BASE / "tasks/df-6083-old.jsonl")
    blank = populated()
    blank.direct.clear()
    blank.children[0].evidence.direct.clear()
    assert k.compare_runs(original, blank)["status"] == "INCONCLUSIVE"
