"""Regression coverage for real LangChain inputs and provider transformations."""

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, convert_to_messages
from langchain_core.prompt_values import ChatPromptValue

from kleene import KleeneVerifier, Verdict, export_repro, project_request, read_jsonl, write_jsonl
from kleene.adapters.langgraph import LangGraphKleene


def _execute(observer, cid="one", name="lookup", value="sunny", status="success"):
    tc = {"name": name, "id": cid, "args": {"id": 1}}
    message = ToolMessage(content=value, tool_call_id=cid, name=name, status=status)
    observer.make_wrap_tool_call()(SimpleNamespace(tool_call=tc), lambda _: message)
    return tc, message


def _chat():
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "id": "one", "function": {"name": "lookup", "arguments": '{"id":1}'}}],
        },
        {"role": "tool", "name": "lookup", "tool_call_id": "one", "content": "sunny"},
    ]


def _anthropic(content, is_error=False):
    return {
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "name": "lookup", "id": "one", "input": {"id": 1}}]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "one", "content": content, "is_error": is_error}],
            },
        ]
    }


def _observed(value="sunny", status="success"):
    observer = LangGraphKleene()
    tc, msg = _execute(observer, value=value, status=status)
    observer.observe_model_messages([AIMessage("", tool_calls=[tc]), msg])
    return observer.bundle


def test_standard_message_forms_share_a_binding_without_mutating_input():
    observer = LangGraphKleene()
    _execute(observer)
    messages = [("user", "check"), *_chat()]
    original = deepcopy(messages)
    invoke = observer.wrap_model_invoke(FakeListChatModel(responses=["first", "second"]))
    assert invoke(messages).content == "first"
    assert invoke(ChatPromptValue(messages=convert_to_messages(messages))).content == "second"
    assert observer.verify().verdict == Verdict.PASS
    first, second = observer.bundle.model_physical
    assert first.messages == second.messages
    assert messages == original
    observer = LangGraphKleene()
    observer.observe_model_messages("one prompt")
    assert observer.bundle.model_physical[0].messages[0].role == "human"
    assert len(observer.bundle.model_physical[0].messages) == 1


def test_dict_bad_id_cannot_disappear_as_empty_content():
    observer = LangGraphKleene()
    messages = _chat()
    messages[1]["tool_call_id"] = "wrong"
    observer.wrap_model_invoke(FakeListChatModel(responses=["ignored"]))(messages)
    assert observer.verify().first_failure.code == "TOOL_RESULT_ID_MISMATCH"


def test_unsupported_input_is_a_gap_and_does_not_interrupt_a_model_call():
    observer = LangGraphKleene()
    _execute(observer)
    messages = [{"unhandled": "private-value"}]
    response = object()

    def call(submitted):
        assert submitted is messages
        return response

    assert observer.wrap_model_invoke(SimpleNamespace(invoke=call))(messages) is response
    assert observer.verify().verdict == Verdict.UNKNOWN
    assert "private-value" not in repr(observer.bundle)


@pytest.mark.parametrize(
    "source, sent",
    [
        ([{"type": "text", "text": "sunny"}], [{"type": "text", "text": "sunny"}]),
        ([{"type": "text", "text": "sunny"}], "sunny"),
        ("sunny", [{"type": "text", "text": "sunny"}]),
    ],
)
def test_anthropic_plain_text_equivalence_survives_roundtrip(source, sent, tmp_path):
    b = _observed(source)
    b.sdk_requests.append(project_request(1, "anthropic", _anthropic(sent)))
    assert KleeneVerifier().verify(b).verdict == Verdict.PASS
    assert KleeneVerifier().verify(read_jsonl(write_jsonl(b, tmp_path / "case.jsonl"))).verdict == Verdict.PASS
    b.sdk_requests = [project_request(1, "anthropic", _anthropic([{"type": "text", "text": "other"}]))]
    assert KleeneVerifier().verify(b).first_failure.code == "SDK_RESULT_DRIFT"


def test_multimodal_or_annotated_text_does_not_qualify_for_single_text_equivalence():
    for value in (
        [{"type": "image", "data": "irrelevant"}],
        [{"type": "text", "text": "sunny", "other": "annotation"}],
    ):
        b = _observed()
        b.sdk_requests.append(project_request(1, "anthropic", _anthropic(value)))
        assert KleeneVerifier().verify(b).verdict == Verdict.UNKNOWN


@pytest.mark.parametrize("status,is_error", [("error", False), ("success", True)])
def test_anthropic_status_flip_is_distinct_from_text_drift(status, is_error):
    b = _observed(status=status)
    b.sdk_requests.append(project_request(1, "anthropic", _anthropic("sunny", is_error)))
    assert KleeneVerifier().verify(b).first_failure.code == "SDK_RESULT_STATUS_DRIFT"
    b.sdk_requests = [project_request(1, "anthropic", _anthropic("sunny", not is_error))]
    assert KleeneVerifier().verify(b).verdict == Verdict.PASS


def test_anthropic_missing_legacy_projection_does_not_invent_text_drift():
    b = _observed([{"type": "text", "text": "sunny"}])
    req = b.model_physical[0]
    b.model_physical[0] = replace(req, messages=(req.messages[0], replace(req.messages[1], text_sha256=None)))
    b.sdk_requests = [project_request(1, "anthropic", _anthropic("sunny"))]
    assert KleeneVerifier().verify(b).verdict == Verdict.UNKNOWN


@pytest.mark.parametrize("provider", ["openai-chat", "anthropic", "gemini"])
@pytest.mark.parametrize("mutation", ["role", "output_role", "interposed"])
def test_wire_envelope_cannot_repair_illegal_roles_or_cross_turns(provider, mutation, tmp_path):
    b = _observed()
    if provider == "openai-chat":
        records = _chat()
        payload = {"messages": records}
    elif provider == "anthropic":
        payload = _anthropic("sunny")
        records = payload["messages"]
    else:
        records = [
            {"role": "model", "parts": [{"functionCall": {"name": "lookup", "id": "one", "args": {"id": 1}}}]},
            {
                "role": "user",
                "parts": [{"functionResponse": {"name": "lookup", "id": "one", "response": {"output": "sunny"}}}],
            },
        ]
        payload = {"contents": records}
    if mutation == "role":
        records[0]["role"] = "user"
    elif mutation == "output_role":
        records[1]["role"] = "model" if provider == "gemini" else "assistant"
    else:
        marker = (
            {"role": "user", "parts": [{"text": "other"}]}
            if provider == "gemini"
            else {"role": "user", "content": "other"}
        )
        records.insert(1, marker)
    b.sdk_requests.append(project_request(1, provider, payload))
    report = KleeneVerifier().verify(b)
    if provider == "gemini" and mutation == "interposed":
        assert report.verdict == Verdict.UNKNOWN
    else:
        assert report.verdict == Verdict.FAIL
        assert report.first_failure.code == "SDK_INVALID_BINDING"
    export_repro(b, tmp_path / "case.zip")


def test_legal_anthropic_followup_text_does_not_break_completed_pair():
    b = _observed()
    payload = _anthropic("sunny")
    payload["messages"][1]["content"].append({"type": "text", "text": "what next?"})
    b.sdk_requests.append(project_request(1, "anthropic", payload))
    assert KleeneVerifier().verify(b).verdict == Verdict.PASS
    assert "what next?" not in repr(b.sdk_requests)


def test_unsupported_status_is_unknown_and_absence_does_not_invent_a_flip():
    b = _observed(status="error")
    payload = _anthropic("sunny")
    del payload["messages"][1]["content"][0]["is_error"]
    b.sdk_requests.append(project_request(1, "anthropic", payload))
    assert KleeneVerifier().verify(b).verdict == Verdict.PASS
    b.sdk_requests = [project_request(1, "anthropic", _anthropic("sunny", "false"))]
    assert KleeneVerifier().verify(b).verdict == Verdict.UNKNOWN


def test_responses_can_have_reasoning_but_should_not_bind_across_another_user():
    b = _observed()
    call = {"type": "function_call", "call_id": "one", "name": "lookup", "arguments": '{"id":1}'}
    result = {"type": "function_call_output", "call_id": "one", "output": "sunny"}
    for middle, verdict in (
        ({"type": "reasoning"}, Verdict.PASS),
        ({"role": "user", "content": "other"}, Verdict.UNKNOWN),
    ):
        b.sdk_requests = [project_request(1, "openai-responses", {"input": [call, middle, result]})]
        assert KleeneVerifier().verify(b).verdict == verdict


def test_discrepancy_location_follows_framework_order_after_relabeling(tmp_path):
    observer = LangGraphKleene()
    left, a = _execute(observer, "z", "left", "a")
    right, b = _execute(observer, "a", "right", "b")
    observer.observe_model_messages([HumanMessage("question"), AIMessage("", tool_calls=[left, right]), b, a])
    calls = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
                }
                for tc in (right, left)
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "bad-b"},
        {"role": "tool", "tool_call_id": "z", "content": "bad-a"},
    ]
    observer.bundle.sdk_requests.append(project_request(1, "openai-chat", {"messages": calls}))
    first = observer.verify().first_failure
    assert first.details["tool_name"] == "left"
    assert first.details["message_index"] == 1 and first.details["position"] == 0
    export_repro(observer.bundle, tmp_path / "record.zip")
    with ZipFile(tmp_path / "record.zip") as z:
        (tmp_path / "trace.jsonl").write_bytes(z.read("trace.jsonl"))
    replay = read_jsonl(tmp_path / "trace.jsonl")
    fault = KleeneVerifier().verify(replay).first_failure
    assert fault.details["message_index"] == 1 and fault.details["position"] == 0
    assert fault.details["tool_name"] == replay.tool_raw[0].tool_name
