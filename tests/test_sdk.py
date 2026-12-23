"""Only the tool fields of a matching outbound request are compared."""

import json
from pathlib import Path

import pytest

from kleene import KleeneVerifier, Verdict, read_jsonl, write_jsonl
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"


def capture(payload, *, case="adk-8829-explicit", provider="openai-responses"):
    from kleene.sdk import project_request

    bundle = read_jsonl(CASES / f"{case}.jsonl")
    bundle.sdk_requests.append(project_request(1, provider, payload))
    return bundle


def responses(*, output="yes", result_id="original"):
    return {
        "input": [
            {"type": "message", "role": "user", "content": "never persist this"},
            {"type": "function_call", "name": "lookup", "arguments": '{"n":1}', "call_id": "original"},
            {"type": "function_call_output", "output": output, "call_id": result_id},
        ]
    }


def test_sdk_consistent_and_unexpected_ids(tmp_path):
    b = capture(responses())
    assert KleeneVerifier().verify(b).verdict == Verdict.PASS
    path = write_jsonl(b, tmp_path / "a.jsonl")
    assert read_jsonl(path) == b
    assert "never persist" not in path.read_text(encoding="utf-8")
    wrong = capture(responses(result_id="different"))
    r = KleeneVerifier().verify(wrong)
    assert r.verdict == Verdict.FAIL
    assert r.first_failure.code == "SDK_TOOL_RESULT_ID_MISMATCH"
    assert r.first_failure.details["stage"] == "sdk_request"


def test_cli_compares_outbound_request_without_echoing_body(tmp_path, capsys):
    path = tmp_path / "request.json"
    payload = responses(output="confidential-output")
    path.write_text(json.dumps(payload), encoding="utf-8")
    before = path.read_bytes()
    args = [
        "sdk-check",
        str(CASES / "adk-8829-explicit.jsonl"),
        str(path),
        "--provider",
        "openai-responses",
        "--request",
        "1",
    ]
    assert main([*args, "--format", "json"]) == 1
    body = capsys.readouterr().out
    assert "confidential" not in body
    assert json.loads(body)["first_failure"]["code"] == "SDK_RESULT_DRIFT"
    assert path.read_bytes() == before
    assert main([*args, "--lang", "zh"]) == 1
    assert "序列化" in capsys.readouterr().out
    path.write_bytes(b"{")
    assert main(args) == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"input": [], "previous_response_id": "response-x"},
        {"input": [{"type": "item_reference", "id": "item-x"}]},
        {"input": [{"type": "function_call", "arguments": "{bad", "call_id": "x", "name": "tool"}]},
        {"input": [{"type": "function_call_output", "call_id": "x", "output": [{"image": "unsupported"}]}]},
        {"messages": []},
        None,
    ],
)
def test_incomplete_or_unsupported_wire_evidence_never_implies_loss(payload):
    r = KleeneVerifier().verify(capture(payload))
    assert r.verdict == Verdict.UNKNOWN
    assert r.first_failure is None


@pytest.mark.parametrize(
    "provider,payload",
    [
        (
            "anthropic",
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "name": "lookup", "id": "original", "input": {"n": 1}}],
                    },
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "original", "content": "yes"}]},
                ]
            },
        ),
        (
            "openai-chat",
            {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": "original",
                                "function": {"name": "lookup", "arguments": '{"n":1}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "original", "content": "yes"},
                ]
            },
        ),
        (
            "gemini",
            {
                "contents": [
                    {
                        "role": "model",
                        "parts": [{"functionCall": {"name": "lookup", "id": "original", "args": {"n": 1}}}],
                    },
                    {
                        "role": "user",
                        "parts": [
                            {"functionResponse": {"name": "lookup", "id": "original", "response": {"output": "yes"}}}
                        ],
                    },
                ]
            },
        ),
    ],
)
def test_provider_projections(provider, payload):
    assert KleeneVerifier().verify(capture(payload, provider=provider)).verdict == Verdict.PASS
    changed = json.loads(json.dumps(payload).replace('"yes"', '"old"'))
    assert KleeneVerifier().verify(capture(changed, provider=provider)).first_failure.code == "SDK_RESULT_DRIFT"


def test_every_transport_attempt_is_checked():
    from kleene.sdk import project_request

    b = capture(responses())
    b.sdk_requests.append(project_request(1, "openai-responses", responses(output="old")))
    r = KleeneVerifier().verify(b)
    assert r.first_failure.details["send_index"] == 2
    assert r.first_failure.details["request_index"] == 1
    assert r.verdict == Verdict.FAIL


def test_missing_required_observer_and_unknown_reference():
    b = read_jsonl(CASES / "df-9546-after.jsonl")
    b.mounted_stages.add("sdk_request")
    assert KleeneVerifier().verify(b).verdict == Verdict.UNKNOWN
    from kleene.sdk import project_request

    b.sdk_requests.append(project_request(4, "openai-responses", responses()))
    r = KleeneVerifier().verify(b)
    assert r.verdict == Verdict.UNKNOWN
    assert {"SDK_REQUEST_MISSING", "SDK_REQUEST_UNBOUND"} <= {f.code for f in r.findings}


def test_payload_lost_call_and_changed_arguments_are_separate():
    assert KleeneVerifier().verify(capture({"input": []})).first_failure.code == "SDK_CALL_COUNT_CHANGED"
    changed = responses()
    changed["input"][1]["arguments"] = '{"n":2}'
    assert KleeneVerifier().verify(capture(changed)).first_failure.code == "SDK_CALL_DRIFT"


def test_real_gemini_request_fails_only_after_serialization():
    from kleene import compare_runs

    bad = read_jsonl(CASES / "sdk/df-9546-before.jsonl")
    good = read_jsonl(CASES / "sdk/df-9546-after.jsonl")
    result = compare_runs(good, bad)
    assert result["status"] == "NEW_FAILURE"
    assert result["after"]["first_failure"]["code"] == "SDK_RESULT_DRIFT"
    assert result["after"]["first_failure"]["occurrence"] == 2
    assert result["first_difference"] == {"request_index": 1, "fields": ["sdk"]}
    bad.sdk_requests.clear()
    assert KleeneVerifier().verify(bad).verdict == Verdict.PASS


def test_real_adk_fallback_has_no_complete_framework_evidence():
    b = read_jsonl(CASES / "sdk/adk-8829-fallback.jsonl")
    c = read_jsonl(CASES / "sdk/adk-8829-explicit.jsonl")
    assert KleeneVerifier().verify(b).first_failure.code == "SDK_TOOL_RESULT_ID_MISMATCH"
    assert KleeneVerifier().verify(c).verdict == Verdict.PASS
    b.sdk_requests.clear()
    assert KleeneVerifier().verify(b).verdict == Verdict.UNKNOWN


def test_missing_result_is_conclusive_in_a_complete_wire_message():
    payload = responses()
    payload["input"].pop()
    r = KleeneVerifier().verify(capture(payload))
    assert r.verdict == "FAIL" and r.first_failure.code == "SDK_CALL_COUNT_CHANGED"


def test_reversal_of_complete_turns_is_not_parallel_reordering():
    from dataclasses import replace

    from kleene import project_request

    source = read_jsonl(CASES / "df-9546-after.jsonl")
    req = source.model_physical[0]
    a, x, b, y = req.messages
    b = replace(b, tool_calls=(replace(b.tool_calls[0], tool_call_id="call_1"),))
    y = replace(y, tool_call_id="call_1")
    source.model_physical[0] = replace(req, messages=(a, x, b, y))
    source.tool_raw[1] = replace(source.tool_raw[1], tool_call_id="call_1")
    source.tool_visible[1] = replace(source.tool_visible[1], tool_call_id="call_1")
    sent = []
    for cid, out in (("call_1", "DONE"), ("call_0", "PENDING")):
        sent.extend(
            [
                {"type": "function_call", "call_id": cid, "name": "status", "arguments": '{"build":"same"}'},
                {"type": "function_call_output", "call_id": cid, "output": out},
            ]
        )
    source.sdk_requests = [project_request(1, "openai-responses", {"input": sent})]
    r = KleeneVerifier().verify(source)
    assert r.verdict == "FAIL" and r.first_failure.code == "SDK_TURN_DRIFT"


def test_parallel_issuance_and_result_order_can_change_together():
    from kleene import project_request

    b = read_jsonl(CASES / "langgraph-7989-normal.jsonl")
    sent = [
        {"type": "function_call", "call_id": cid, "name": name, "arguments": "{}"}
        for cid, name in (("b", "right"), ("a", "left"))
    ]
    sent.extend(
        [
            {"type": "function_call_output", "call_id": cid, "output": text}
            for cid, text in (("a", "left"), ("b", "right"))
        ]
    )
    b.sdk_requests = [project_request(1, "openai-responses", {"input": sent})]
    assert KleeneVerifier().verify(b).verdict == "PASS"


def test_coherent_sdk_rekey_and_unobserved_mapping_are_not_proof_of_loss():
    payload = responses(result_id="new")
    payload["input"][1]["call_id"] = "new"
    assert KleeneVerifier().verify(capture(payload)).verdict == "UNKNOWN"


def test_foreign_provider_shape_is_inconclusive():
    body = {
        "messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "tool", "input": {}}]}]
    }
    assert KleeneVerifier().verify(capture(body, provider="openai-chat")).verdict == "UNKNOWN"


@pytest.mark.parametrize("cmd", ["verify", "diagnose", "diff"])
def test_strict_sdk_check_is_opt_in_for_legacy_files(cmd, capsys):
    trace = CASES / "df-9546-after.jsonl"
    args = [cmd, str(trace)]
    if cmd == "diff":
        args.append(str(trace))
    assert main([*args, "--require-sdk", "--format", "json"]) == 2
    assert "SDK_REQUEST_MISSING" in capsys.readouterr().out
    assert main(args) == 0


def test_ambiguous_mixed_payload_does_not_claim_failure():
    data = {
        "input": [
            {"type": "function_call", "name": "read", "call_id": "a", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a", "output": [{"type": "image"}]},
        ]
    }
    assert KleeneVerifier().verify(capture(data)).verdict == "UNKNOWN"


def test_redacted_projection_rejects_non_string_names():
    body = {"messages": [{"role": "tool", "tool_call_id": "a", "content": "ok", "name": {"input": "sensitive"}}]}
    projected = capture(body, provider="openai-chat").sdk_requests[0]
    assert projected.gap == "SDK_UNSUPPORTED_PAYLOAD"
    assert "sensitive" not in repr(projected)


def test_nested_callbacks_restore_original_context_after_failure():
    from types import SimpleNamespace

    from kleene import sdk_capture, sdk_request_hook

    received = []
    hook = sdk_request_hook("openai-chat")
    request = SimpleNamespace(content=b'{"messages":[]}')
    with sdk_capture(lambda *_: received.append("outer")):
        hook(request)
        with sdk_capture(lambda *_: received.append("inner")):
            hook(request)
        with sdk_capture(lambda *_: (_ for _ in ()).throw(ValueError("ignored"))):
            hook(request)
        hook(request)
    hook(request)
    assert received == ["outer", "inner", "outer"]
