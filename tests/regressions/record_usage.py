"""Rebuild MindIE #5195 fixtures offline from a trusted local DeerFlow Git checkout."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
from pathlib import Path
from types import ModuleType, SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from kleene import response_usage, write_jsonl
from kleene.adapters.langgraph import LangGraphKleene

REVISIONS = {
    "before": ("3c36217a5151c5febc7fd20df9fbc590b7a058f7", "6d88e7e13ca3a7cb0c61b3fbcbace2456de75a40"),
    "after": ("27b2b6768032010efb65d77e15d058e5d0882a25", "581389d406eb851f8e3ac13893e20211d0bf8ca2"),
}


async def main(args):
    async def generate(*a, **kw):
        message = AIMessage(
            "The build status has been retrieved.",
            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    for label, (revision, blob) in REVISIONS.items():
        git = ["git", "--no-lazy-fetch", "-C", str(args.repo)]
        if label == "before" and args.parent_file is not None:
            code = args.parent_file.read_bytes()
        else:
            code = subprocess.check_output(
                [*git, "show", revision + ":backend/packages/harness/deerflow/models/mindie_provider.py"]
            )
        assert subprocess.check_output([*git, "hash-object", "--stdin"], input=code).decode().strip() == blob
        module = ModuleType(f"mindie_{label}")
        exec(compile(code, revision, "exec", dont_inherit=True), module.__dict__)
        prompt = [HumanMessage("check build")]
        observer = LangGraphKleene(run_id="mindie")
        observer.observe_model_messages(prompt)
        # Only provider generation is stubbed. The actual SDK adapter splits
        # the result into chunks. LangChain combines those chunks normally.
        stream = module.MindIEChatModel._astream(
            SimpleNamespace(_agenerate=generate), prompt, tools=[{"name": "status"}]
        )
        chunks = [chunk.message async for chunk in stream]
        merged = chunks[0]
        for part in chunks[1:]:
            merged = merged + part
        assert merged.content == "The build status has been retrieved."
        record = response_usage(1, merged)
        if label == "before":
            assert record is None
        else:
            assert (record.input_tokens, record.output_tokens) == (100, 20)
            observer.bundle.token_usage.append(record)
        outfile = write_jsonl(observer.bundle, args.output / f"df-5195-{label}.jsonl")
        print(outfile.name, revision, len(chunks), record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent-file", type=Path, help="Pinned parent module for a partial Git clone")
    asyncio.run(main(parser.parse_args()))
