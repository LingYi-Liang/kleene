"""ToolNode/StateGraph controls and the extra sibling result from LangGraph #7989."""

from importlib.metadata import version
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from kleene import KleeneVerifier, Verdict, read_jsonl
from kleene.adapters.langgraph import LangGraphKleene


@pytest.mark.parametrize("extra", [False, True])
def test_langgraph_7989_parallel_sibling(extra, tmp_path: Path):
    if extra and version("langgraph-prebuilt") != "1.1.0":
        pytest.skip("Host behavior is version-specific. The frozen #7989 regression runs on every build.")

    @tool
    def left() -> list[ToolMessage]:
        """Return a batch of tool results."""
        messages = [ToolMessage(content="left", tool_call_id="a", name="left")]
        if extra:
            messages.append(ToolMessage(content="unexpected", tool_call_id="b", name="right"))
        return messages

    @tool
    def right() -> ToolMessage:
        """Return the right result."""
        return ToolMessage(content="right", tool_call_id="b", name="right")

    observer = LangGraphKleene(trace_path=tmp_path / "parallel.jsonl")
    graph = StateGraph(MessagesState)
    graph.add_node(
        "tools", ToolNode([left, right], wrap_tool_call=observer.make_wrap_tool_call(), handle_tool_errors=False)
    )
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    calls = [dict(id="a", name="left", args={}), dict(id="b", name="right", args={})]
    result = graph.compile().invoke({"messages": [AIMessage("", tool_calls=calls)]})
    messages = result["messages"]
    ids = [m.tool_call_id for m in messages if isinstance(m, ToolMessage)]
    assert ids == (["a", "b", "b"] if extra else ["a", "b"])
    observer.observe_model_messages(messages)
    report = observer.verify()
    assert report.verdict == (Verdict.FAIL if extra else Verdict.PASS)
    assert len(observer.bundle.tool_raw) == len(observer.bundle.tool_visible) == 2
    if extra:
        assert "DUPLICATE_TOOL_RESULT" in {f.code for f in report.findings}
    assert report == KleeneVerifier().verify(read_jsonl(tmp_path / "parallel.jsonl"))


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("swap", [True, False])
def test_two_polls_same_arguments(reuse, swap, tmp_path):
    states = iter(["PENDING", "DONE"])

    @tool
    def status(build: str) -> str:
        """Poll the build twice."""
        assert build == "build-7"
        return next(states)

    observer = LangGraphKleene(trace_path=tmp_path / "poll.jsonl")
    graph = StateGraph(MessagesState)
    submitted = []

    def model(state):
        messages = list(state["messages"])
        outputs = [i for i, msg in enumerate(messages) if isinstance(msg, ToolMessage)]
        if swap and len(outputs) == 2:
            a, b = outputs
            early, late = messages[a], messages[b]
            messages[a] = early.model_copy(update={"content": late.content})
            messages[b] = late.model_copy(update={"content": early.content})
        observer.observe_model_messages(messages)
        submitted.append([messages[i].content for i in outputs])
        call_id = "call_0" if reuse else f"call_{len(outputs)}"
        call = {"name": "status", "id": call_id, "args": {"build": "build-7"}}
        return {"messages": [AIMessage("", tool_calls=[call] if len(outputs) < 2 else [])]}

    graph.add_node("model", model)
    graph.add_node("tools", ToolNode([status], wrap_tool_call=observer.make_wrap_tool_call()))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    graph.add_edge("tools", "model")
    graph.compile().invoke({"messages": [HumanMessage("check twice")]})
    assert submitted == [[], ["PENDING"], ["DONE", "PENDING"] if swap else ["PENDING", "DONE"]]
    report = observer.verify()
    assert report.verdict == (Verdict.FAIL if swap else Verdict.PASS)
    assert report == KleeneVerifier().verify(read_jsonl(tmp_path / "poll.jsonl"))
    if swap:
        assert report.findings[0].code == "REQUEST_TOOL_RESULT_DRIFT"
        assert report.findings[0].details["request_index"] == 3
        assert report.findings[0].details["exec_seq"] == 1
    assert [r.visible_count for r in observer.bundle.model_physical] == [0, 1, 2]


def test_parallel_file_writes_and_reusing_the_same_trace_path(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    path = tmp_path / "session.jsonl"
    observer = LangGraphKleene(trace_path=path)
    calls = [dict(name="read", args={"i": n}, id=str(n)) for n in range(40)]
    invoke = observer.make_wrap_tool_call()

    def execute(call):
        return invoke(
            SimpleNamespace(tool_call=call), lambda _: ToolMessage(content="ok", tool_call_id=call["id"], name="read")
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(execute, calls))
    observer.observe_model_messages([AIMessage("", tool_calls=calls), *reversed(results)])
    assert observer.verify().verdict is Verdict.PASS
    assert read_jsonl(path) == observer.bundle
    snapshot = path.read_bytes()
    again = LangGraphKleene(trace_path=path)
    again.observe_model_messages([HumanMessage("later")])
    assert path.read_bytes() == snapshot
    assert again.trace_path != path and read_jsonl(again.trace_path) == again.bundle


def test_unsupported_returns_and_io_failures_do_not_mutate_results(tmp_path):
    from types import SimpleNamespace

    from langgraph.types import Command

    blocker = tmp_path / "cannot-be-a-directory"
    blocker.write_text("occupied", encoding="utf-8")
    observer = LangGraphKleene(trace_path=blocker / "session.jsonl")
    req = SimpleNamespace(tool_call=dict(id="a", name="read", args={}))
    result = Command(update={"messages": [ToolMessage("other", tool_call_id="different")]})
    assert observer.make_wrap_tool_call()(req, lambda _: result) is result
    observer.observe_model_messages([HumanMessage("done")])
    report = observer.verify()
    assert report.verdict is Verdict.UNKNOWN
    assert {"MISSING_TOOL_TERMINATOR", "TRACE_IO_ERROR"} <= {f.code for f in report.findings}


def test_raw_provider_shape_stays_paired_before_trimming():
    from types import SimpleNamespace

    observer = LangGraphKleene()
    raw_call = {"id": "old", "type": "function", "function": {"name": "read", "arguments": '{"key":1}'}}
    ai = AIMessage.model_construct(
        content="", type="ai", tool_calls=[], invalid_tool_calls=[], additional_kwargs={"tool_calls": [raw_call]}
    )
    req = SimpleNamespace(tool_call={"id": "old", "name": "read", "args": {"key": 1}})
    result = ToolMessage("done", tool_call_id="old", name="read")
    observer.make_wrap_tool_call()(req, lambda _: result)
    observer.observe_model_messages([ai, result])
    assert observer.verify().verdict is Verdict.PASS

    malformed = AIMessage("", invalid_tool_calls=[{"name": "read", "id": "old", "args": "{", "error": "invalid"}])
    observer.observe_model_messages([malformed, result])
    report = observer.verify()
    assert report.verdict is Verdict.UNKNOWN
    assert {f.code for f in report.findings} == {"UNVERIFIED_ARGUMENTS"}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("stage", ["arguments", "raw", "visible", "model"])
def test_unhashable_metadata_does_not_change_execution(tmp_path, stage, asynchronous):
    import asyncio
    from types import SimpleNamespace

    meta = {1: "line 1", "summary": "private-value"}
    rich = ToolMessage(content=[{"type": "text", "text": "ok", "metadata": meta}], tool_call_id="shared", name="read")
    assert "private-value" in rich.model_dump_json()
    simple = ToolMessage("ok", tool_call_id="shared", name="read")
    args = {"meta": meta} if stage == "arguments" else {}
    call = dict(id="shared", name="read", args=args)
    request = SimpleNamespace(tool_call=call)
    observer = LangGraphKleene(trace_path=tmp_path / "rich.jsonl")
    seen = []

    def execute(req):
        assert req is request
        seen.append("tool")
        return rich if stage == "raw" else simple

    def process(req, output):
        assert req is request and output is (rich if stage == "raw" else simple)
        seen.append("post")
        return rich if stage == "visible" else simple

    answer = AIMessage(content="done")

    def send(messages):
        assert messages[-1] is (rich if stage in ("visible", "model") else simple)
        seen.append("model")
        return answer

    async def run():
        async def aexecute(req):
            return execute(req)

        async def asend(messages):
            return send(messages)

        if asynchronous:
            output = await observer.make_awrap_tool_call(post_processor=process)(request, aexecute)
        else:
            output = observer.make_wrap_tool_call(post_processor=process)(request, execute)
        assert output is (rich if stage == "visible" else simple)
        messages = [AIMessage("", tool_calls=[call]), rich if stage == "model" else output]
        model = SimpleNamespace(invoke=send, ainvoke=asend)
        if asynchronous:
            assert await observer.wrap_model_ainvoke(model)(messages) is answer
        else:
            assert observer.wrap_model_invoke(model)(messages) is answer

    asyncio.run(run())
    assert seen == ["tool", "post", "model"]
    assert observer.verify().verdict is Verdict.UNKNOWN
    assert read_jsonl(observer.trace_path) == observer.bundle
    assert "private-value" not in observer.trace_path.read_text("utf8")


def test_capture_error_never_replaces_application_exception():
    from types import SimpleNamespace

    observer = LangGraphKleene()
    error = TypeError("application error")
    meta = {1: "a", "b": "c"}
    request = SimpleNamespace(tool_call=dict(id="shared", name="read", args={"meta": meta}))
    calls = []

    def fail(*args):
        calls.append(args)
        raise error

    with pytest.raises(TypeError) as tool:
        observer.make_wrap_tool_call()(request, fail)
    assert tool.value is error
    with pytest.raises(TypeError) as model:
        observer.wrap_model_invoke(SimpleNamespace(invoke=fail))([HumanMessage([{"type": "text", "metadata": meta}])])
    assert model.value is error
    assert len(calls) == 2
