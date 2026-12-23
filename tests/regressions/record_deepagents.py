"""Replay the pinned result selection from langchain-ai/deepagents #8328.

Usage: python record_deepagents.py /path/to/subagents.py ./recorded
Supply the trusted source from commit 019342e835. Only the two named
functions are loaded. No model and no Deep Agents installation are required.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.types import Command

import kleene as k

BLOB = "848505a96112967a8a5eb8bac490d171e6ded81a"


def load_selector(path: Path):
    code = path.read_bytes()
    if hashlib.sha1(b"blob " + str(len(code)).encode() + b"\0" + code).hexdigest() != BLOB:
        raise ValueError("Expected the exact upstream Git blob")
    tree = ast.parse(code)
    names = {"_return_command_with_state_update", "_refusal_in"}
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(funcs) != 2:
        raise ValueError("Unexpected upstream implementation")
    # Only 'messages' is present in this minimal result. All other state is absent.
    env = dict(
        AIMessage=AIMessage,
        BaseMessage=BaseMessage,
        ToolMessage=ToolMessage,
        Command=Command,
        _EXCLUDED_STATE_KEYS={"messages"},
        private_state_keys=set(),
        json=json,
        dataclasses=dataclasses,
    )
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), env)
    return env["_return_command_with_state_update"]


def capture(selector, mode):
    rec = k.Recorder("root", framework="deepagents")
    outer = ("task-1", "task", {"subagent_type": "counter", "description": "Count the rows"})
    index = rec.begin(*outer)
    child = rec.delegate("worker-1", call_id="task-1", exec_seq=index)
    inner = ("probe", "lookup", {"query": "input"})
    seq = child.begin(*inner)
    child.raw(seq, "42 rows")
    child.visible(seq, "42 rows")
    preamble = AIMessage(
        content="Looking up the record count.", tool_calls=[{"id": inner[0], "name": inner[1], "args": inner[2]}]
    )
    response = ToolMessage(content="42 rows", tool_call_id=inner[0], name=inner[1])
    child.request([k.assistant([inner], preamble.content), k.tool_message(inner[0], response.content, name=inner[1])])
    end = AIMessage(content="42 rows" if mode == "normal" else "", response_metadata={"finish_reason": "stop"})
    # Only the strict contract promises to forward the terminal message verbatim.
    child.finish("completed", output=end.content if mode != "unspecified" else None)
    command = selector({"messages": [preamble, response, end]}, outer[0], {}, checkpoint_ns=None)
    value = command.update["messages"][0].content
    assert value == (end.content or preamble.content)
    rec.raw(index, value)
    rec.received(index, "completed", output=value)
    rec.visible(index, value)
    rec.request([k.assistant([outer]), k.tool_message(outer[0], value)])
    return rec


def main(path: Path, out: Path):
    selector = load_selector(path)
    for mode, expected in [("strict", "FAIL"), ("normal", "PASS"), ("unspecified", "UNKNOWN")]:
        rec = capture(selector, mode)
        report = rec.verify()
        print(mode, report.verdict, [f.code for f in report.findings])
        assert report.verdict == expected
        k.write_jsonl(rec.bundle, out / f"deepagents-8328-{mode}.jsonl")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
