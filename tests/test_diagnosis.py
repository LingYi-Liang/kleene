import json
import os
from pathlib import Path

import pytest

from kleene import (
    CoverageGap,
    EvidenceBundle,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolVisibleRecord,
    TransformDecl,
    canonical_json_sha256,
    content_sha256,
    read_jsonl,
    write_jsonl,
)
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"


def test_diagnose_first_failure_beats_earlier_gap_and_later_retry(tmp_path, capsys):
    bundle = read_jsonl(CASES / "df-9546-before.jsonl")
    bundle.coverage_gaps.append(CoverageGap("SUBAGENT_UNSUPPORTED", "do not render arbitrary content"))
    bundle.model_physical.insert(0, ModelPhysicalRecord("df-9546-before", "lead", 7, 1, ()))
    path = write_jsonl(bundle, tmp_path / "test.jsonl")
    assert main(["diagnose", str(path), "--lang", "zh"]) == 1
    text = capsys.readouterr().out
    assert "第 2 次请求" in text and "执行 #2" in text
    assert "status" in text and "下一步" in text
    assert "SUBAGENT_UNSUPPORTED" in text and "do not render" not in text
    assert main(["diagnose", str(path), "--format", "json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "FAIL"
    assert report["first_failure"]["request_index"] == 2
    assert report["first_failure"]["exec_seq"] == 2
    assert "action" in report["first_failure"]


def test_batch_keeps_traces_independent_and_selects_latest(tmp_path, capsys):
    for label in ("before", "after"):
        (tmp_path / f"{label}.jsonl").write_bytes((CASES / f"df-9569-{label}.jsonl").read_bytes())
    (tmp_path / "other.txt").write_text("ignored", encoding="utf-8")
    (tmp_path / "partial.jsonl").write_bytes(b'{"invalid":"incomplete')
    assert main(["diagnose", str(tmp_path), "--format", "json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["counts"] == {"FAIL": 1, "PASS": 1, "UNKNOWN": 1}
    assert [item["file"] for item in data["traces"]] == ["before.jsonl", "partial.jsonl", "after.jsonl"]
    assert data["traces"][1]["coverage"][0]["code"] == "UNREADABLE_TRACE"
    for i, name in enumerate(("partial", "before", "after"), 1):
        os.utime(tmp_path / f"{name}.jsonl", (i, i))
    assert main(["diagnose", str(tmp_path), "--latest"]) == 0
    text = capsys.readouterr().out
    assert "after.jsonl" in text and "partial.jsonl" not in text


@pytest.mark.parametrize("invalid", [b"[]", b"null", b"{", b"\xff", b"", b'{"schema_version": "other"}'])
def test_incomplete_input_is_inconclusive_without_echoing_raw_data(tmp_path, capsys, invalid):
    path = tmp_path / "incomplete.jsonl"
    path.write_bytes(invalid)
    for command in ["diagnose", "verify"]:
        assert main([command, str(path), "--format", "json"]) == 2
        assert json.loads(capsys.readouterr().out)["verdict"] == "UNKNOWN"


def test_no_files_is_not_a_pass(tmp_path, capsys):
    assert main(["diagnose", str(tmp_path)]) == 2
    assert "UNKNOWN" in capsys.readouterr().out


def test_repeated_truncated_output_is_advice_only(tmp_path, capsys):
    b = EvidenceBundle(mounted_stages={"model_physical", "tool_raw", "tool_visible"})
    args = canonical_json_sha256({"path": "private/input"})
    raw, preview = content_sha256("private/result"), content_sha256("secret preview")
    messages = []
    for i in range(3):
        key = ("r", "lead", i + 1, f"c{i}", "read")
        b.tool_raw.append(ToolRawRecord(*key, args, raw))
        transform = TransformDecl("truncated", "limiter", source_sha256=raw)
        b.tool_visible.append(ToolVisibleRecord(*key, preview, raw, (transform,)))
        messages.extend(
            [
                ObservedMessage(2 * i, "ai", content_sha256(""), (ObservedToolCall(0, f"c{i}", "read", args),)),
                ObservedMessage(2 * i + 1, "tool", preview, tool_call_id=f"c{i}", tool_name="read"),
            ]
        )
    b.model_physical.append(ModelPhysicalRecord("r", "lead", 1, 1, tuple(messages)))
    path = write_jsonl(b, tmp_path / "long.jsonl")
    assert main(["diagnose", str(path), "--format", "json"]) == 0
    body = capsys.readouterr().out
    assert "private/" not in body and "secret preview" not in body
    data = json.loads(body)
    assert data["first_failure"] is None
    assert {a["code"]: a["count"] for a in data["observations"]} == {"REPEATED_OUTPUT": 3, "DECLARED_TRANSFORM": 3}
    assert main(["diagnose", str(path), "--lang", "zh"]) == 0
    text = capsys.readouterr().out
    assert "截断" in text and "轮询" in text and "3 次" in text


def test_unknown_only_reports_usable_coverage_details(tmp_path, capsys):
    b = read_jsonl(CASES / "df-9569-after.jsonl")
    b.coverage_gaps.append(
        CoverageGap(
            "COMPACTION_UNSUPPORTED",
            "private note",
            {"compacted_message_count": 14, "kept_message_count": 7, "private": "omit"},
        )
    )
    path = write_jsonl(b, tmp_path / "compact.jsonl")
    assert main(["diagnose", str(path), "--lang", "zh"]) == 2
    text = capsys.readouterr().out
    assert "压缩" in text and "14" in text and "7" in text
    assert "private" not in text and "omit" not in text


def test_replayed_gemini_result_points_to_observed_source_without_guessing(capsys):
    path = CASES / "df-9546-before.jsonl"
    assert main(["diagnose", str(path), "--format", "json"]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["first_failure"]["same_output_as_exec_seq"] == 1
    assert main(["diagnose", str(path), "--lang", "zh"]) == 1
    assert "与执行 #1 的结果摘要相同" in capsys.readouterr().out


def test_multiple_equal_outputs_cannot_identify_one_source():
    from dataclasses import replace

    from kleene import diagnose

    bundle = read_jsonl(CASES / "df-9546-before.jsonl")
    bundle.tool_raw.insert(0, replace(bundle.tool_raw[0], exec_seq=0))
    bundle.tool_visible.insert(0, replace(bundle.tool_visible[0], exec_seq=0))
    req = bundle.model_physical[0]
    bundle.model_physical[0] = replace(
        req, messages=tuple(replace(m, index=i) for i, m in enumerate((*req.messages[:2], *req.messages)))
    )
    summary = diagnose(bundle)
    assert summary["first_failure"]["code"] == "REQUEST_TOOL_RESULT_DRIFT"
    assert "same_output_as_exec_seq" not in summary["first_failure"]
