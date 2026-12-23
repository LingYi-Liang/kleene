"""Live checks must remain advisory, isolated and read-only."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import kleene
from kleene.adapters.langgraph import LangGraphKleene


def invoke_tool(observer, i, arg="task", result="ok", status="success"):
    call = dict(id=f"id-{i}", name="read", args={"path": arg})
    req = SimpleNamespace(tool_call=call)
    msg = ToolMessage(content=result, name="read", tool_call_id=call["id"], status=status)
    assert observer.make_wrap_tool_call()(req, lambda _: msg) is msg
    return [AIMessage(content="", tool_calls=[call]), msg]


def test_legitimate_batch_and_polling_vs_repeated_identical_results():
    alerts = []
    obs = LangGraphKleene(alerts=kleene.LiveAlerts(on_alert=alerts.append))
    messages = []
    # Exercise the distinction in DeerFlow #2511 and #2116 on synthetic documents.
    for i in range(52):
        messages.extend(invoke_tool(obs, i, arg=f"file-{i}", result="ok"))
    for i in range(52, 57):
        messages.extend(invoke_tool(obs, i, result=f"progress-{i}"))
    assert alerts == []
    for i in range(57, 64):
        messages.extend(invoke_tool(obs, i, arg="private", result="private"))
        if i == 59:
            assert alerts[0].code == "REPEAT_LOOP"
            assert alerts[0].severity == "ADVISORY"
    assert len(alerts) == 1 and "private" not in str(alerts)
    obs.observe_model_messages(messages)
    assert obs.verify().verdict == "PASS"


def test_repeated_pair_loop_warning_resets():
    events = []
    obs = LangGraphKleene(alerts=kleene.LiveAlerts(on_alert=events.append))
    for n in range(10):
        invoke_tool(obs, n, arg=str(n % 2))
    assert [e.code for e in events] == ["REPEAT_LOOP"]
    for n in range(10, 14):
        invoke_tool(obs, n, arg="different")
    assert [e.code for e in events] == ["REPEAT_LOOP"] * 2


def test_live_advice_retry_limit_budget_and_callback_errors(tmp_path):
    events = []

    def alert(event):
        events.append(event)
        raise RuntimeError("callback failed")

    obs = LangGraphKleene(
        trace_path=tmp_path / "trace.jsonl", alerts=kleene.LiveAlerts(attempts=2, input_budget=20, on_alert=alert)
    )
    for i in range(1, 4):
        n = obs.observe_model_messages([HumanMessage("secret")], logical_call=1, attempt=i)
        obs.record_response(
            n, AIMessage("ok", usage_metadata={"input_tokens": 12, "output_tokens": 2, "total_tokens": 14})
        )
    assert [e.code for e in events] == ["RETRY_BURST", "INPUT_BUDGET"]
    assert all(e.request_index == 2 for e in events)
    assert obs.verify().verdict == "PASS"
    b = kleene.read_jsonl(obs.trace_path)
    assert b == obs.bundle and kleene.usage_summary(b)["input_tokens"] == 36


def test_live_issued_call_and_result_conflict_warns_immediately():
    events = []
    obs = LangGraphKleene(alerts=kleene.LiveAlerts(on_alert=events.append))
    ai, result = invoke_tool(obs, 1)
    obs.observe_model_messages([ai, result, result])
    assert [e.code for e in events] == ["DUPLICATE_TOOL_RESULT"]
    assert events[0].severity == "FAIL"


@pytest.mark.parametrize("key, value", [("repeat", 1), ("repeat", True), ("attempts", 0), ("input_budget", -5)])
def test_bad_limits(key, value):
    with pytest.raises(ValueError):
        kleene.LiveAlerts(**{key: value})


def test_scoped_hook_and_usage_never_affect_model_result(tmp_path):
    hook = kleene.sdk_request_hook("openai-chat")
    events = []
    obs = LangGraphKleene(
        trace_path=tmp_path / "lg.jsonl", require_sdk=True, alerts=kleene.LiveAlerts(on_alert=events.append)
    )
    messages = invoke_tool(obs, 1)
    response = AIMessage("done", usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7})
    sdk_body = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "id-1", "type": "function", "function": {"name": "read", "arguments": '{"path":"task"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "id-1", "content": "stale"},
        ]
    }
    req = SimpleNamespace(content=json.dumps(sdk_body).encode())
    hook(req)

    def invoke(data):
        assert data is messages
        hook(req)
        assert events[0].code == "SDK_RESULT_DRIFT"
        return response

    assert obs.wrap_model_invoke(SimpleNamespace(invoke=invoke))(messages) is response
    hook(req)
    assert len(obs.bundle.sdk_requests) == 1
    assert obs.verify().first_failure.code == "SDK_RESULT_DRIFT"
    assert obs.bundle == kleene.read_jsonl(obs.trace_path)
    assert obs.bundle.token_usage == [kleene.TokenUsage(1, 5, 2)]
    text = obs.trace_path.read_text(encoding="utf-8")
    assert "stale" not in text and "task" not in text


def test_async_concurrent_model_calls_do_not_mix_sdk_or_response_evidence():
    async def exercise():
        hook = kleene.sdk_request_hook("openai-responses", asynchronous=True)
        obs = LangGraphKleene(require_sdk=True)
        barrier = asyncio.Barrier(2)

        async def send(messages):
            ordinal = int(messages[0].content)
            await barrier.wait()
            if ordinal == 1:
                await asyncio.sleep(0.01)
            body = {"input": []} if ordinal == 1 else {"previous_response_id": "old"}
            await hook(SimpleNamespace(content=json.dumps(body).encode()))
            return AIMessage(
                "ok", usage_metadata={"input_tokens": ordinal, "output_tokens": 1, "total_tokens": ordinal + 1}
            )

        wrapped = obs.wrap_model_ainvoke(SimpleNamespace(ainvoke=send))
        await asyncio.gather(wrapped([HumanMessage("1")]), wrapped([HumanMessage("2")]))
        assert {s.request_index: s.gap for s in obs.bundle.sdk_requests} == {1: None, 2: "SDK_PARTIAL_HISTORY"}
        assert {s.request_index: s.input_tokens for s in obs.bundle.token_usage} == {1: 1, 2: 2}
        assert obs.verify().verdict == "UNKNOWN"

    asyncio.run(exercise())


def test_unobservable_nested_invocation_cannot_write_into_the_parent_request():
    parent = LangGraphKleene(require_sdk=True)
    child = LangGraphKleene(mount_model_physical=False)
    hook = kleene.sdk_request_hook("openai-chat")

    def nested(messages):
        hook(SimpleNamespace(content=b'{"messages":[]}'))
        return AIMessage("child")

    def outer(messages):
        child.wrap_model_invoke(SimpleNamespace(invoke=nested))([HumanMessage("inner")])
        body = {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"type": "function", "id": "id-1", "function": {"name": "read", "arguments": '{"path":"task"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "id-1", "content": "ok"},
            ]
        }
        hook(SimpleNamespace(content=json.dumps(body).encode()))
        return AIMessage("done")

    result = parent.wrap_model_invoke(SimpleNamespace(invoke=outer))(invoke_tool(parent, 1))
    assert result.content == "done"
    assert parent.verify().verdict == "PASS"
    assert len(parent.bundle.sdk_requests) == 1
    assert not child.bundle.sdk_requests
    assert child.verify().verdict == "UNKNOWN"


def test_model_exception_resets_hook_and_propagates():
    obs = LangGraphKleene(require_sdk=True)

    def fail(_):
        raise ValueError("from model")

    with pytest.raises(ValueError, match="from model"):
        obs.wrap_model_invoke(SimpleNamespace(invoke=fail))([HumanMessage("hi")])
    kleene.sdk_request_hook("openai-chat")(SimpleNamespace(content=b"{}"))
    assert obs.bundle.sdk_requests == [] and obs.bundle.token_usage == []
    assert obs.verify().verdict == "UNKNOWN"


def test_live_catches_repeated_id_swaps_before_stop():
    events = []
    obs = LangGraphKleene(alerts=kleene.LiveAlerts(on_alert=events.append))
    a, one = invoke_tool(obs, 1, result="a")
    obs.observe_model_messages([a, one])
    b, two = invoke_tool(obs, 1, result="b")
    obs.observe_model_messages([a, two, b, one])
    assert [(e.code, e.request_index) for e in events] == [("REQUEST_TOOL_RESULT_DRIFT", 2)]


def test_live_history_from_previous_task_cannot_trigger_a_false_alarm():
    events = []
    obs = LangGraphKleene(alerts=kleene.LiveAlerts(on_alert=events.append))
    call = {"id": "id-1", "name": "read", "args": {"path": "task"}}
    prior = [AIMessage("", tool_calls=[call]), ToolMessage("old", name="read", tool_call_id="id-1")]
    obs.observe_model_messages(prior)
    obs.observe_model_messages([*prior, *invoke_tool(obs, 1, result="new")])
    assert not events
    assert obs.verify().verdict == "UNKNOWN"


def test_live_does_not_call_history_trimming_a_binding_error():
    events = []
    obs = LangGraphKleene(alerts=kleene.LiveAlerts(on_alert=events.append))
    obs.observe_model_messages(invoke_tool(obs, 1, result="a"))
    obs.observe_model_messages(invoke_tool(obs, 1, result="b"))
    assert obs.verify().verdict == "UNKNOWN"
    assert not events


def test_live_resumed_prefix_does_not_borrow_a_newer_execution():
    events = []
    obs = LangGraphKleene(alerts=kleene.LiveAlerts(on_alert=events.append))
    call = {"id": "id-1", "name": "read", "args": {"path": "task"}}
    prior = [AIMessage("", tool_calls=[call]), ToolMessage("old", name="read", tool_call_id="id-1")]
    obs.observe_model_messages(prior)
    invoke_tool(obs, 1, result="new")
    obs.observe_model_messages(prior)
    assert obs.verify().verdict == "UNKNOWN"
    assert not events
