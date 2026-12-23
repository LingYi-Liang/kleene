"""Rebuild the small offline fixtures in a trusted, local DeerFlow test environment.

This optional recorder loads each changed Python module from the pinned commit
and its parent. Other host modules come from the common test environment.
See README.md for exact versions and boundaries. Never collected by pytest.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import httpx
from deerflow_extension_kleene.adapter import (
    DeerFlowKleeneCollector,
    ModelPhysicalObserverMiddleware,
    ToolRawObserverMiddleware,
    ToolVisibleObserverMiddleware,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from kleene import write_jsonl

REVISIONS = {
    "9261": (
        "5c8f8cf732d621deefd417533ce0dbcb22c50f07",
        "022ce0ffbf8110ae8ac5957daa8699ffd84a4a1d",
        "agents/middlewares/dangling_tool_call_middleware.py",
    ),
    "9569": (
        "12b454d02a8c33a9f209a97fdb3e9c32e866a79a",
        "f8fa22e2e23adef1ad27a17b9a006b7f39b56f8f",
        "agents/middlewares/context_window.py",
    ),
    "9546": (
        "52e6736ebfab59a977cbb784d5b7773b1a7e806f",
        "eb8aa890540b704f9942c351700d45396e04c85b",
        "models/gemini.py",
    ),
}


def load_module(repo: Path, revision: str, file: str) -> ModuleType:
    source = f"{revision}:backend/packages/harness/deerflow/{file}"
    code = subprocess.check_output(["git", "--no-lazy-fetch", "-C", str(repo), "show", source])
    module = ModuleType(f"case_{revision}")
    sys.modules[module.__name__] = module
    exec(compile(code, source, "exec", dont_inherit=True), module.__dict__)
    return module


class Capture:
    def __init__(self, name: str):
        self.collector = DeerFlowKleeneCollector(run_id=name, allow_legacy_dangling_marker=True)
        self.raw = ToolRawObserverMiddleware(self.collector)
        self.visible = ToolVisibleObserverMiddleware(self.collector)
        self.model = ModelPhysicalObserverMiddleware(self.collector)

    def execute(self, call, result):
        req = SimpleNamespace(tool_call=call)
        msg = ToolMessage(content=result, name=call["name"], tool_call_id=call["id"])
        return self.visible.wrap_tool_call(req, lambda r: self.raw.wrap_tool_call(r, lambda _: msg))

    def observe(self, messages):
        self.model.wrap_model_call(SimpleNamespace(messages=messages), lambda _: None)


def poll(build: str):
    return {"id": "call_0", "name": "status", "args": {"build": build}}


def interrupted(module, capture, fixed):
    early, later = poll("cancelled"), poll("current")
    messages = [
        AIMessage("", tool_calls=[early]),
        HumanMessage("retry"),
        AIMessage("", tool_calls=[later]),
        capture.execute(later, "DONE"),
    ]
    repaired = module.DanglingToolCallMiddleware()._build_patched_messages(messages)
    results = [m for m in repaired if isinstance(m, ToolMessage)]
    assert len(results) == 2
    assert [m.status for m in results] == (["error", "success"] if fixed else ["success", "error"])
    assert results[int(fixed)].content == "DONE"
    capture.observe(repaired)
    return [m.status for m in results]


def trimmed(module, capture, fixed):
    # A raw provider call with no normalized tool_calls. This is old history,
    # not an execution observed in this run.
    raw = AIMessage.model_construct(
        content="",
        type="ai",
        tool_calls=[],
        invalid_tool_calls=[],
        response_metadata={},
        additional_kwargs={
            "tool_calls": [{"id": "old", "type": "function", "function": {"name": "status", "arguments": "{}"}}]
        },
    )
    old = ToolMessage(content="PENDING", tool_call_id="old", name="status")
    messages = [SystemMessage("system"), raw, old, HumanMessage("now")]
    sent = module.trim_messages_to_budget(messages, target_tokens=3, token_counter=len)
    assert [m.type for m in sent] == (["system", "human"] if fixed else ["system", "tool", "human"])
    capture.observe(sent)
    return [m.type for m in sent]


def serialized(module, capture, fixed, *, sdk=False):
    # Capture the actual native generateContent body. No live service.
    sent = []

    def offline(client, request, **kwargs):
        sent.append(json.loads(request.content))
        response = {"role": "model", "parts": [{"text": "done"}]}
        return httpx.Response(
            200, request=request, json={"candidates": [{"content": response, "finishReason": "STOP"}]}
        )

    messages = [HumanMessage("check twice")]
    for status in ("PENDING", "DONE"):
        call = poll("same")
        messages.extend([AIMessage("", tool_calls=[call]), capture.execute(call, status)])

    with patch.object(httpx.Client, "send", offline):
        model = module.Gemini38FlashChatModel(model="gemini-3.8-flash", api_key="offline", max_retries=0)
        model.invoke(messages)
    [payload] = sent
    # Project only the call and text result fields from the transmitted JSON.
    # The normal DeerFlow hook cannot see this post-serialization boundary.
    projected, states = [], []
    for content in payload["contents"]:
        for part in content["parts"]:
            if call := part.get("functionCall"):
                projected.append(AIMessage("", tool_calls=[{k: call[k] for k in ("id", "name", "args")}]))
            if result := part.get("functionResponse"):
                value = result["response"]["output"]
                states.append(value)
                projected.append(ToolMessage(content=value, tool_call_id=result["id"], name=result["name"]))
    assert states == ["PENDING", "DONE" if fixed else "PENDING"]
    assert len(projected) == 4
    if sdk:
        from kleene import project_request

        capture.observe(messages)
        capture.collector.bundle.sdk_requests.append(project_request(1, "gemini", payload))
        return states
    capture.observe(projected)
    capture.collector.bundle.framework = "deerflow-gemini-http-projection"
    return states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path, help="Local trusted DeerFlow Git checkout with the pinned files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--sdk", action="store_true", help="Capture both sides of the Gemini serializer")
    args = parser.parse_args()
    for number, run in (("9261", interrupted), ("9569", trimmed), ("9546", serialized)):
        if args.sdk and number != "9546":
            continue
        before, after, file = REVISIONS[number]
        for label, revision in (("before", before), ("after", after)):
            name = f"df-{number}-{label}"
            module = load_module(args.repo, revision, file)
            capture = Capture(name)
            observed = run(module, capture, label == "after", **({"sdk": True} if args.sdk else {}))
            path = write_jsonl(capture.collector.bundle, args.output / f"{name}.jsonl")
            report = capture.collector.verify()
            print(path.name, revision, observed, report.verdict.value, [f.code for f in report.findings])


if __name__ == "__main__":
    main()
