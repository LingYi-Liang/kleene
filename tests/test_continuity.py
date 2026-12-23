"""Recovery and compaction compare independent observations, never semantic similarity."""

import json
from dataclasses import replace

import pytest

import kleene as k
from kleene.cli import main


def trace():
    rec = k.Recorder("agent")
    rec.request([k.ObservedMessage(0, "human", k.content_sha256("hello"))])
    return rec


def save_and_load(saved=None, **changes):
    left = trace()
    right = trace()
    args = dict(
        stream="sensitive-thread",
        checkpoint_id="sensitive-cp",
        messages=["private-history", "two"],
        pending=["job-B", "job-A"],
    )
    left.checkpoint("save", **(args | (saved or {})))
    right.checkpoint("load", **(args | {"pending": ["job-A", "job-B"]} | changes))
    return left, right


@pytest.mark.parametrize(
    "change,expected,code",
    [
        ({}, "PASS", None),
        ({"messages": ["two", "private-history"]}, "FAIL", "RESUME_HISTORY_DRIFT"),
        ({"messages": ["private-history", "two", "two"]}, "FAIL", "RESUME_HISTORY_DRIFT"),
        ({"pending": ["job-A"]}, "FAIL", "RESUME_PENDING_DRIFT"),
        ({"pending": ["job-B", "job-B"]}, "FAIL", "RESUME_PENDING_DRIFT"),
        ({"stream": "different"}, "UNKNOWN", "CHECKPOINT_UNOBSERVED"),
        ({"checkpoint_id": "different"}, "UNKNOWN", "CHECKPOINT_UNOBSERVED"),
        ({"checkpoint_id": "different", "requested_id": "sensitive-cp"}, "FAIL", "RESUME_CHECKPOINT_DRIFT"),
        ({"pending": None}, "UNKNOWN", "RESUME_PARTIAL"),
    ],
)
def test_fresh_process_boundary(change, expected, code, tmp_path, capsys):
    a, b = save_and_load(**change)
    pa = k.write_jsonl(a.bundle, tmp_path / "x.jsonl")
    pb = k.write_jsonl(b.bundle, tmp_path / "y.jsonl")
    for path in (pa, pb):
        assert not any(v in path.read_text(encoding="utf-8") for v in ("sensitive-", "private-", "job-"))
    assert k.read_jsonl(pa) == a.bundle
    result = k.verify_resume(k.read_jsonl(pa), k.read_jsonl(pb))
    assert result["verdict"] == expected
    if code:
        assert result["findings"][0]["code"] == code
    assert main(["resume", str(pa), str(pb), "--format", "json"]) == {"FAIL": 1, "UNKNOWN": 2, "PASS": 0}[expected]
    assert json.loads(capsys.readouterr().out) == result


def test_recovery_requires_source_and_observed_destination():
    a, b = save_and_load()
    assert b.verify().verdict == "UNKNOWN"
    assert k.verify_resume(a.bundle, trace().bundle)["verdict"] == "UNKNOWN"
    assert k.verify_resume(b.bundle, a.bundle)["verdict"] == "UNKNOWN"
    b.bundle.checkpoints[0] = replace(b.bundle.checkpoints[0], phase="rejected")
    assert k.verify_resume(a.bundle, b.bundle)["verdict"] == "UNKNOWN"
    a.checkpoint("save", stream="sensitive-thread", checkpoint_id="sensitive-cp", messages=["different"], pending=[])
    assert k.verify_resume(a.bundle, save_and_load()[1].bundle)["verdict"] == "UNKNOWN"


def test_repeated_commit_needs_explicit_operation_identity_and_distinct_receipts():
    a, b = save_and_load()
    a.committed("write-1", "txn-1", stream="acme")
    b.committed("write-1", "txn-1", stream="acme")
    b.committed("write-1", "txn-2", stream="other")
    assert k.verify_resume(a.bundle, b.bundle)["verdict"] == "PASS"
    b.committed("write-1", "txn-2", stream="acme")
    result = k.verify_resume(a.bundle, b.bundle)
    assert result["verdict"] == "FAIL"
    assert result["findings"][0]["code"] == "DUPLICATE_EFFECT"


def test_real_langgraph_checkpoint_identity_and_pending_tasks():
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph

    from kleene.adapters.langgraph import LangGraphKleene

    g = StateGraph(MessagesState)
    g.add_node("resume_here", lambda _: {})
    g.add_edge(START, "resume_here")
    g.add_edge("resume_here", END)
    app = g.compile(checkpointer=InMemorySaver(), interrupt_before=["resume_here"])
    cfg = {"configurable": {"thread_id": "job"}}
    app.invoke({"messages": [HumanMessage("hello")]}, cfg)
    observer = LangGraphKleene()
    snapshot = app.get_state(cfg)
    assert snapshot.next == ("resume_here",)
    observer.snapshot("save", snapshot)
    observer.snapshot("load", app.get_state(snapshot.config))
    observer.observe_model_messages(snapshot.values["messages"])
    assert observer.verify().verdict == "PASS"
    observer.snapshot("load", snapshot._replace(next=(), tasks=()))
    assert observer.verify().first_failure.code == "RESUME_PENDING_DRIFT"


def compact(**change):
    args = dict(
        before=["q", "a", "b", "a"],
        sources=["a", "a"],
        kept=["q", "b"],
        summary="condensed",
        stored="condensed",
        required=["q"],
        summary_inputs=["a", "a"],
    )
    rec = trace()
    rec.compact(**(args | change))
    return rec


@pytest.mark.parametrize(
    "change,code",
    [
        ({}, None),
        ({"sources": ["a"]}, "COMPACTION_PARTITION_DRIFT"),
        ({"kept": ["q", "a"]}, "COMPACTION_PARTITION_DRIFT"),
        ({"required": ["a"]}, "COMPACTION_REQUIRED_LOST"),
        ({"stored": "stale"}, "COMPACTION_SUMMARY_DRIFT"),
        ({"summary_inputs": ["a"]}, "COMPACTION_INPUT_DRIFT"),
        ({"summary_inputs": ["b", "a"]}, "COMPACTION_INPUT_DRIFT"),
        ({"source_count": 3}, "COMPACTION_COUNT_DRIFT"),
    ],
)
def test_scoped_compaction_includes_duplicates_and_protected_context(change, code, tmp_path):
    rec = compact(**change)
    report = rec.verify()
    d = k.diagnose(rec.bundle)
    assert d["continuity"]["compactions"] == 1
    assert report.verdict == ("FAIL" if code else "PASS")
    if code:
        assert code in d["failures"]
    assert k.read_jsonl(k.write_jsonl(rec.bundle, tmp_path / "compacted.jsonl")) == rec.bundle


@pytest.mark.parametrize("change", [{"before": None}, {"stored": None}, {"kept": None, "kept_count": 2}])
def test_compaction_never_guesses_missing_state(change):
    r = compact(**change).verify()
    assert r.verdict == "UNKNOWN" and "COMPACTION_PARTIAL" in {f.code for f in r.findings}


def test_exact_compaction_is_local_to_one_window_and_does_not_hide_later_omissions():
    r = k.Recorder("r")
    s = r.begin("a", "read", {})
    r.raw(s, "x")
    r.visible(s, "x")
    r.request([k.assistant([("a", "read", {})]), k.tool_message("a", "x")])
    r.compact(before=["call", "x"], sources=["call", "x"], kept=[], summary="new", stored="new", request_index=2)
    r.request([k.ObservedMessage(0, "human", k.content_sha256("new"))])
    assert r.verify().verdict == "PASS"
    t = r.begin("b", "read", {})
    r.raw(t, "y")
    r.visible(t, "y")
    r.request([k.ObservedMessage(0, "human", k.content_sha256("new"))])
    assert r.verify().first_failure.code == "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST"


def test_partial_history_and_cross_run_coverage_do_not_clear_a_proven_fault(tmp_path):
    a, b = save_and_load(pending=[])
    b.bundle.checkpoints.insert(0, a.bundle.checkpoints[0])
    b.gap()
    b.compact(before=None, sources=["x"], kept=[], summary="value", stored=None)
    assert b.verify().verdict == "FAIL"
    from zipfile import ZipFile

    out = tmp_path / "sample.zip"
    k.export_repro(b.bundle, out)
    with ZipFile(out) as z:
        data = z.read("trace.jsonl")
        assert k.content_sha256("value").encode() not in data
        assert b"private-history" not in data
        f = tmp_path / "redacted.jsonl"
        f.write_bytes(data)
    assert k.KleeneVerifier().verify(k.read_jsonl(f)).first_failure.code == "RESUME_PENDING_DRIFT"


@pytest.mark.parametrize("number,code", [("9314", "COMPACTION_REQUIRED_LOST"), ("6918", "COMPACTION_INPUT_DRIFT")])
def test_deerflow_historical_compaction(number, code):
    from pathlib import Path

    cases = Path(__file__).parent / "regressions/continuity"
    old, new = [k.read_jsonl(cases / f"df-{number}-{name}.jsonl") for name in ("old", "fixed")]
    assert code in k.diagnose(old)["failures"]
    assert k.diagnose(new)["verdict"] == "PASS"


def test_delta_resume_7441_equal_queue_lengths_are_not_enough():
    from pathlib import Path

    cases = Path(__file__).parent / "regressions/continuity"

    def result(ver):
        return k.verify_resume(*(k.read_jsonl(cases / f"df-7441-{ver}-{side}.jsonl") for side in ("save", "restore")))

    assert result("old")["verdict"] == "FAIL"
    assert result("old")["findings"][0]["code"] == "RESUME_PENDING_DRIFT"
    assert result("fixed")["verdict"] == "UNKNOWN"
    assert result("fixed")["findings"][0]["code"] == "RESUME_REJECTED"
