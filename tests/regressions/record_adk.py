"""Reproduce google/adk-python #8829 locally. The control uses explicit IDs."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx
from google.adk.integrations.openai import OpenAIResponsesLlm
from google.adk.models.llm_request import LlmRequest
from google.genai import types
from openai import AsyncOpenAI

from kleene import (
    EvidenceBundle,
    KleeneVerifier,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolVisibleRecord,
    canonical_json_sha256,
    content_sha256,
    project_request,
    sdk_capture,
    sdk_request_hook,
    write_jsonl,
)


async def observe(output: Path, sdk: bool = False) -> None:
    captured = []

    def offline(request):
        captured.append(json.loads(request.content)["input"])
        response = dict(id="resp_1", object="response", model="gpt-4o", status="completed", output=[], created_at=0)
        return httpx.Response(200, json=response)

    async with AsyncOpenAI(
        base_url="https://offline.invalid",
        api_key="offline",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(offline),
            event_hooks={"request": [sdk_request_hook("openai-responses", asynchronous=True)]},
        ),
    ) as client:
        model = OpenAIResponsesLlm(client=client, model="gpt-4o")
        for label, identity in (("fallback", None), ("explicit", "original")):
            args, result = {"n": 1}, {"result": "yes"}
            call = types.FunctionCall(name="lookup", args=args, id=identity)
            response = types.FunctionResponse(name=call.name, response=result, id=identity)
            request = LlmRequest(
                contents=[
                    types.Content(role="model", parts=[types.Part(function_call=call)]),
                    types.Content(role="user", parts=[types.Part(function_response=response)]),
                ]
            )
            sends = []
            with sdk_capture(lambda provider, body: sends.append(project_request(1, provider, body))):
                async for _ in model.generate_content_async(request):
                    pass

            [items] = captured
            captured.clear()
            issued, delivered = items
            assert issued["type"] == "function_call" and delivered["type"] == "function_call_output"
            ids = issued["call_id"], delivered["call_id"]
            if identity is None:
                assert ids[0] != ids[1]
            else:
                assert ids == (identity, identity)
            assert delivered["output"] == result["result"]

            # The single synthetic tool response predates SDK conversion.
            # Only the explicit-ID control supplies the full binding evidence.
            # Never invent an execution ID for the missing-ID case.
            name = f"adk-8829-{label}"
            stages = {"model_physical"}
            bundle = EvidenceBundle(mounted_stages=stages, framework="adk-responses-http-projection")
            if identity is not None:
                stages.update(("tool_raw", "tool_visible"))
                key = (name, "agent", 1, identity, call.name)
                bundle.tool_raw.append(
                    ToolRawRecord(*key, canonical_json_sha256(args), content_sha256(result["result"]))
                )
                bundle.tool_visible.append(ToolVisibleRecord(*key, content_sha256(result["result"])))
            observed = ObservedToolCall(
                0, ids[0], issued["name"], canonical_json_sha256(json.loads(issued["arguments"]))
            )
            messages = (
                ObservedMessage(0, "ai", content_sha256(""), tool_calls=(observed,)),
                ObservedMessage(1, "tool", content_sha256(delivered["output"]), tool_call_id=ids[1]),
            )
            if sdk:
                assert len(sends) == 1
                bundle.sdk_requests.extend(sends)
                bundle.framework = "adk"
                original = ObservedToolCall(0, identity or "", call.name, canonical_json_sha256(args))
                messages = (
                    ObservedMessage(0, "ai", content_sha256(""), tool_calls=(original,)),
                    ObservedMessage(1, "tool", content_sha256(result["result"]), tool_call_id=identity or ""),
                )
            bundle.model_physical.append(ModelPhysicalRecord(name, "agent", 1, 1, messages))
            path = write_jsonl(bundle, output / f"{name}.jsonl")
            report = KleeneVerifier().verify(bundle)
            print(path.name, ids, report.verdict.value, [f.code for f in report.findings])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--sdk", action="store_true", help="Include the pre-serialization call and HTTPX observation")
    parsed = parser.parse_args()
    asyncio.run(observe(parsed.output, parsed.sdk))
