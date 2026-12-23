"""Rebuild state-transition fixtures using local, pinned production sources.

Run in a disposable DeerFlow test process. This sets a local-only application
config and loads historical summarizers. The model is a fake implementation.
The old and fixed worker functions use the same surrounding runtime.
See tests/regressions/README.md for the source manifest and limitations.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path

from deerflow.agents.thread_state import get_thread_state_schema
from deerflow.config.app_config import AppConfig, set_app_config
from deerflow.runtime.checkpoint_mode import inject_checkpoint_mode
from deerflow.runtime.checkpoint_state import CheckpointStateAccessor
from deerflow.runtime.runs import worker
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

import kleene as k
from kleene.adapters.langgraph import LangGraphKleene

REFS = {
    "7441-old-worker.py": "4568c94cc7ae8b3f0547dd76f3be9faa63813175",
    "7441-fixed-worker.py": "8fb613b7dc74ecaae1616a3de7be348b25203dc9",
    "9314-old-summarization_middleware.py": "354361fb45c0b1f40e1c089dc27a0b039889f52b",
    "9314-fixed-summarization_middleware.py": "54d229f7fc91282be4fec0ab62962f9f90deb33e",
    "9314-old-todo_middleware.py": "634a9b1d18c35255b8391d2c59488c6dfd23939a",
    "9314-fixed-todo_middleware.py": "6b45a5641c67b9463a31d750d23eb8fd47b6c827",
    "6918-old-summarization_middleware.py": "3c0f20be0b8619f8547aef91db76b099678a4160",
    "6918-fixed-summarization_middleware.py": "4ef5a3a914bd132921943b550660fd60cdca55a0",
}


def source(name):
    p = UP / name
    raw = p.read_bytes()
    h = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if h != REFS[name]:
        raise ValueError("Unexpected source revision")
    return p, raw


def load(n, version, file):
    p, raw = source(f"{n}-{version}-{file}.py")
    spec = importlib.util.spec_from_file_location("df_capture_" + p.stem.replace("-", "_"), p)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(raw, str(p), "exec", dont_inherit=True), module.__dict__)
    return module


class Local(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self._prompts.append(messages[0].content)
        return super()._generate(messages, *args, **kwargs)


def observer():
    rec = k.Recorder("local", framework="deerflow")
    rec.request([k.ObservedMessage(0, "human", k.content_sha256("offline test"))])
    return rec


def summarizer(n, version, budget):
    if n == 9314:
        sys.modules["deerflow.agents.middlewares.todo_middleware"] = load(n, version, "todo_middleware")
    mod = load(n, version, "summarization_middleware")
    model = Local(responses=[AIMessage(content="compact")])
    model._prompts = []

    def count(messages):
        return sum(len(m.content) for m in messages)

    obj = mod.DeerFlowSummarizationMiddleware(
        model=model,
        trigger=("messages", 4),
        keep=("messages", 2),
        token_counter=count,
        trim_tokens_to_summarize=budget,
        app_config=config,
    )
    return obj, model


def partition(version):
    obj, model = summarizer(9314, version, 1024)
    original = [
        HumanMessage(content="Alpha"),
        AIMessage(content="A1"),
        HumanMessage(content="Beta"),
        AIMessage(content="B2"),
        HumanMessage(content="preserve request", name="todo_reminder"),
    ]
    original_values = [m.content for m in original]
    result = obj.compact_state({"messages": original}, Runtime(context={}), force=True, raise_on_failure=True)
    sources = [m.content for m in result.messages_to_summarize]
    kept = [m.content for m in result.preserved_messages]
    rec = observer()
    rec.compact(
        before=original_values,
        sources=sources,
        kept=kept,
        summary=result.summary_text,
        stored=result.summary_text,
        required=["preserve request"],
    )
    save(rec, "9314", version)
    print("partition", version, sources, kept)


def summarize(version):
    obj, model = summarizer(6918, version, 170)
    records = ["ITEM" + str(i) + "-" + "q" * 46 for i in range(8)]
    messages = [HumanMessage(content=txt) for txt in records]
    summary = obj._summarize_with(messages)
    assert summary
    observed = [x for prompt in model._prompts for x in records if x in prompt]
    print("summary calls", version, len(model._prompts), "input records", len(observed))
    rec = observer()
    rec.compact(before=records, sources=records, kept=[], summary=summary, stored=summary, summary_inputs=observed)
    save(rec, "6918", version)


def save(rec, n, version):
    r = rec.verify()
    print(n, version, r.verdict, [f.code for f in r.findings])
    path = k.write_jsonl(rec.bundle, OUT / f"df-{n}-{version}.jsonl")
    assert k.read_jsonl(path) == rec.bundle
    assert r.verdict == ("FAIL" if version == "old" else "PASS")


async def replay(version):
    p, raw = source(f"7441-{version}-worker.py")
    tree = ast.parse(raw)
    tree.body = [
        node
        for node in tree.body
        if getattr(node, "name", None)
        in (
            "_linearize_delta_checkpoint_resume",
            "_checkpoint_id",
            "_complete_state_replacement_values",
            "CheckpointResumeRejected",
        )
    ]
    env = vars(worker).copy()
    exec(compile(tree, str(p), "exec"), env)
    func = env["_linearize_delta_checkpoint_resume"]
    saver = InMemorySaver()

    @tool
    def demo() -> str:
        """Test a paused task."""
        raise AssertionError("tool must remain paused")

    model = Local(responses=[AIMessage(content="", tool_calls=[{"name": "demo", "id": "call", "args": {}}])])
    model._prompts = []
    graph = create_agent(model, tools=[demo], state_schema=get_thread_state_schema("delta"), checkpointer=saver)
    cfg = {"configurable": {"thread_id": "isolated", "checkpoint_ns": ""}}
    inject_checkpoint_mode(cfg, "delta")
    await graph.ainvoke({"messages": [HumanMessage(content="pause")]}, cfg, interrupt_before=["tools"])
    selected = await graph.aget_state(cfg)
    assert selected.next == ("tools",), selected.next
    # A later head makes that paused checkpoint historical without resuming the tool.
    await graph.aupdate_state(cfg, {"messages": [HumanMessage(content="different head")]}, as_node="tools")
    head = await graph.aget_state(cfg)
    target = selected.config["configurable"]["checkpoint_id"]
    assert target != head.config["configurable"]["checkpoint_id"]
    source_cfg = {"configurable": dict(cfg["configurable"], checkpoint_id=target)}
    observer = LangGraphKleene()

    # The compatibility helper writes a new physical checkpoint for the same logical
    # selection. Compare the actual node queue on both sides, not the storage IDs.
    def witness(phase, snapshot):
        observer.checkpoint(
            phase,
            stream="isolated",
            checkpoint_id="selected",
            messages=[(m.type, m.content, getattr(m, "tool_calls", None)) for m in snapshot.values["messages"]],
            pending=snapshot.next,
        )

    witness("save", selected)
    args = dict(
        accessor=CheckpointStateAccessor.bind(graph, saver, mode="delta"),
        checkpointer=saver,
        config=source_cfg,
        thread_id="isolated",
        run_id="r",
    )
    if "resume_command" in inspect.signature(func).parameters:
        args["resume_command"] = True
    try:
        await func(**args)
    except env["CheckpointResumeRejected"] as e:
        assert "pending execution" in str(e)
        print("rejected unsafe historical rewrite")
        assert (await graph.aget_state(cfg)).config == head.config
        witness("rejected", selected)
    else:
        loaded = await graph.aget_state(cfg)
        # Bind the replacement to its explicitly selected logical source, the storage write uses a fresh physical ID.
        print("pending", selected.next, loaded.next)
        witness("load", loaded)
    paths = []
    for side, cp in zip(["save", "restore"], observer.bundle.checkpoints, strict=True):
        b = k.EvidenceBundle(framework="deerflow", checkpoints=[cp])
        paths.append(k.write_jsonl(b, OUT / f"df-7441-{version}-{side}.jsonl"))
    r = k.verify_resume(*map(k.read_jsonl, paths))
    print("7441", version, r)
    assert r["findings"][0]["code"] == ("RESUME_PENDING_DRIFT" if version == "old" else "RESUME_REJECTED")


if __name__ == "__main__":
    UP, OUT = map(Path, sys.argv[1:])
    OUT.mkdir(exist_ok=True, parents=True)
    config = AppConfig.model_validate({"sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"}})
    set_app_config(config)
    for version in ("old", "fixed"):
        asyncio.run(replay(version))
        summarize(version)
        partition(version)
