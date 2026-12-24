from pathlib import Path

import pytest

import kleene as k
from kleene.schema import MAX_TASK_DEPTH


@pytest.mark.parametrize("mode,verdict", [("normal", "PASS"), ("strict", "FAIL"), ("unspecified", "UNKNOWN")])
def test_deepagents_8328_distinguishes_a_strict_handoff_from_an_unknown_policy(mode, verdict):
    base = Path(__file__).parent / "regressions/tasks"
    b = k.read_jsonl(base / f"deepagents-8328-{mode}.jsonl")
    row = k.diagnose(b)
    assert row["verdict"] == verdict
    assert row["children"][0]["internal"] == "PASS"
    assert row["children"][0]["handoff"] == verdict


def test_direct_result_from_real_deerflow_pair():
    base = Path(__file__).parent / "regressions/tasks"
    old, new = [k.read_jsonl(base / f"df-6083-{v}.jsonl") for v in ("old", "fixed")]
    assert k.KleeneVerifier().verify(old).first_failure.code == "CHILD_RESULT_DRIFT"
    assert k.KleeneVerifier().verify(new).verdict == "PASS"
    child = new.children[0].evidence
    from dataclasses import replace

    original = child.direct.pop()
    assert k.KleeneVerifier().verify(new).verdict == "UNKNOWN"
    child.direct.append(replace(original, content_sha256=k.content_sha256("tampered")))
    assert k.KleeneVerifier().verify(new).first_failure.code == "DIRECT_RESULT_DRIFT"


@pytest.mark.parametrize("bad", [True, False])
def test_public_recorder_observes_separate_raw_visible_model_and_sdk(bad, tmp_path):
    recorder = k.Recorder("run", framework="app", trace_path=tmp_path / "app.jsonl", require_sdk=True)
    call = recorder.begin("check", "status", {"id": 2})
    recorder.raw(call, "success")
    recorder.visible(call, "success")
    idx = recorder.request([k.assistant([("check", "status", {"id": 2})]), k.tool_message("check", "success")])
    recorder.sent(
        idx,
        "openai-chat",
        {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "check", "function": {"name": "status", "arguments": '{"id":2}'}}],
                },
                {"role": "tool", "tool_call_id": "check", "content": "changed" if bad else "success"},
            ]
        },
    )
    recorder.usage(idx, 100, 20, 10)
    recorder.record_outcome("completed")
    with pytest.raises(ValueError):
        recorder.record_outcome("failed")
    b = k.read_jsonl(recorder.trace_path)
    assert b == recorder.bundle
    assert recorder.verify().verdict == ("FAIL" if bad else "PASS")
    assert "changed" not in Path(recorder.trace_path).read_text(encoding="utf8")


def test_handoff_contract_in_plain_python(tmp_path):
    parent = k.Recorder("supervisor", trace_path=tmp_path / "teams.jsonl")
    seq = parent.begin("call-1", "delegate", {})
    sub = parent.delegate("extractor-1", call_id="call-1", exec_seq=seq)
    sub.request([k.ObservedMessage(0, "human", k.content_sha256("question"))])
    sub.finish("completed", output="value")
    parent.raw(seq, "wrapped: value")
    parent.received(seq, "completed", output="value")
    parent.visible(seq, "wrapped: value")
    parent.request([k.assistant([("call-1", "delegate", {})]), k.tool_message("call-1", "wrapped: value")])
    assert parent.verify().verdict == "PASS"
    assert k.read_jsonl(parent.trace_path) == parent.bundle
    with pytest.raises(ValueError):
        parent.raw(seq, "another")


def test_unfinished_tool_cannot_pass():
    rec = k.Recorder("job")
    rec.begin("first", "slow", {})
    rec.request([k.ObservedMessage(0, "human", k.content_sha256("work"))])
    assert rec.verify().verdict == "UNKNOWN"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("overflow", [False, True])
def test_delegation_depth_preserves_the_last_replayable_task(tmp_path, stream, overflow):
    path = tmp_path / "tasks.jsonl"
    root = parent = k.Recorder("team", trace_path=path if stream else None)
    chain = []
    for i in range(MAX_TASK_DEPTH + int(overflow)):
        seq = parent.begin("shared", "delegate", {})
        child = parent.delegate(f"agent-{i}", call_id="shared", exec_seq=seq)
        chain.append((parent, seq, child))
        parent = child
    parent.request([k.ObservedMessage(0, "human", k.content_sha256("work"))])
    for parent, seq, child in reversed(chain):
        child.finish("completed", output="ok")
        parent.raw(seq, "ok")
        parent.received(seq, "completed", output="ok")
        parent.visible(seq, "ok")
        parent.request([k.assistant([("shared", "delegate", {})]), k.tool_message("shared", "ok")])
    if not stream:
        k.write_jsonl(root.bundle, path)
    assert k.read_jsonl(path) == root.bundle
    assert len(list(root.bundle.walk())) == MAX_TASK_DEPTH + 1
    assert root.verify().verdict == ("UNKNOWN" if overflow else "PASS")


def test_deep_langgraph_delegation_keeps_tool_results_and_reports_incomplete_coverage(tmp_path):
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from kleene.adapters.langgraph import LangGraphKleene

    root = LangGraphKleene(trace_path=tmp_path / "graph.jsonl")
    call = dict(id="job", name="delegate", args={})
    completed = []

    def visit(parent, depth):
        if depth == 0:
            parent.observe_model_messages([HumanMessage("work")])
            return

        def run(request):
            worker = parent.delegate(f"agent-{depth}")
            visit(worker, depth - 1)
            worker.finish("completed", output="done")
            completed.append(depth)
            return ToolMessage(content="done", tool_call_id=request.tool_call["id"], name="delegate")

        result = parent.make_wrap_tool_call()(SimpleNamespace(tool_call=call), run)
        assert result.content == "done"
        parent.observe_model_messages([AIMessage("", tool_calls=[call]), result])

    visit(root, MAX_TASK_DEPTH + 1)
    assert completed == list(range(1, MAX_TASK_DEPTH + 2))
    assert k.read_jsonl(root.trace_path) == root.bundle
    assert root.verify().verdict == "UNKNOWN"
    assert "SUBAGENT_UNSUPPORTED" in {f.code for f in root.verify().findings}
    assert k.doctor(root.bundle)["coverage"]["children"] == "partial"


@pytest.mark.parametrize("bad", [False, True])
def test_two_real_tool_nodes_share_only_their_handoff(tmp_path, bad):
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    from kleene.adapters.langgraph import LangGraphKleene

    observer = LangGraphKleene(trace_path=tmp_path / "parent.jsonl")

    def invoke(node, decision):
        g = StateGraph(MessagesState)
        g.add_node("tools", node)
        g.add_edge(START, "tools")
        g.add_edge("tools", END)
        return g.compile().invoke({"messages": [decision]})["messages"][1:]

    @tool
    def ask(item: str) -> str:
        """Run an independent graph."""
        inner = observer.delegate("child-" + item)

        @tool
        def lookup() -> str:
            """Get this branch's result."""
            return item

        node = ToolNode([lookup], wrap_tool_call=inner.make_wrap_tool_call())
        ai = AIMessage("", tool_calls=[{"name": "lookup", "args": {}, "id": "local"}])
        result = invoke(node, ai)[0]
        inner.observe_model_messages([HumanMessage("lookup"), ai, result])
        inner.finish("completed", output=result.content)
        return ("b" if item == "a" else "a") if bad else result.content

    node = ToolNode([ask], wrap_tool_call=observer.make_wrap_tool_call())
    ai = AIMessage("", tool_calls=[{"name": "ask", "args": {"item": x}, "id": x} for x in "ab"])
    messages = invoke(node, ai)
    observer.observe_model_messages([ai, *messages])
    b = k.read_jsonl(observer.trace_path)
    assert b == observer.bundle
    assert len(b.children) == 2
    assert observer.verify().verdict == ("FAIL" if bad else "PASS")
    if bad:
        assert observer.verify().first_failure.code == "CHILD_RESULT_DRIFT"
