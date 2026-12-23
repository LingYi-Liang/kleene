"""Regression cases for incomplete traces and opt-in partial histories."""

import json
from dataclasses import asdict

import pytest

from kleene import EvidenceBundle, KleeneVerifier, ModelPhysicalRecord, ObservedMessage, Verdict, write_jsonl
from kleene.cli import main


@pytest.mark.parametrize(
    "bad",
    [
        {"messages": "not an array"},
        {"messages": [{"index": 0, "role": "tool", "tool_call_id": [], "content_sha256": "a"}]},
        {"messages": [{"index": 0, "role": "tool", "tool_call_id": "id", "content_sha256": 123}]},
        {"messages": [{"index": 0, "role": "ai", "content_sha256": "", "tool_calls": {}}]},
        {"messages": [{"index": 0, "role": "human", "content_sha256": "", "is_interrupted_placeholder": "false"}]},
        {"run_id": {"secret": "bad"}},
        {"visible_count": True},
        {"attempt": False},
    ],
)
def test_malformed_record_does_not_abort_or_clear_a_batch(tmp_path, bad, capsys):
    b = EvidenceBundle(mounted_stages={"tool_raw", "tool_visible", "model_physical"})
    request = ModelPhysicalRecord("r", "a", 1, 1, (ObservedMessage(0, "human", "digest"),))
    b.model_physical.append(request)
    path = write_jsonl(b, tmp_path / "good.jsonl")
    meta, model = path.read_text(encoding="utf-8").splitlines()
    broken = dict(json.loads(model), data={**asdict(request), **bad})
    (tmp_path / "broken.jsonl").write_text(meta + "\n" + json.dumps(broken), encoding="utf-8")
    assert main(["diagnose", str(tmp_path), "--format", "json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["counts"] == {"UNKNOWN": 1, "PASS": 1}
    assert result["traces"][0]["coverage"][0]["code"] == "UNREADABLE_TRACE"


def test_boundary_cannot_see_future_records():
    b = EvidenceBundle(mounted_stages={"tool_raw", "tool_visible", "model_physical"})
    b.model_physical.append(ModelPhysicalRecord("r", "a", 1, 1, (), visible_count=1))
    report = KleeneVerifier().verify(b)
    assert report.verdict is Verdict.UNKNOWN
    assert report.findings[0].code == "INVALID_OBSERVATION_BOUNDARY"
