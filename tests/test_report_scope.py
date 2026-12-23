"""A consistent handoff is compatible with a wrong answer or failed host task."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from kleene import CoverageGap, KleeneVerifier, diagnose, export_repro, read_jsonl, write_jsonl
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"
GOOD = CASES / "df-9546-after.jsonl"


@pytest.mark.parametrize("command", ["verify", "diagnose", "diff"])
@pytest.mark.parametrize(
    ("language", "examples"),
    [
        ("en", ("tool choice", "data accuracy", "answer quality", "task success")),
        ("zh", ("工具选择", "数据真伪", "回答正确性", "任务成败")),
    ],
)
def test_pass_scope_in_human_reports(command, language, examples, capsys):
    args = [command, str(GOOD)]
    if command == "diff":
        args.append(str(GOOD))
    assert main([*args, "--lang", language]) == 0
    output = capsys.readouterr().out
    assert "PASS" in output
    for word in examples:
        assert word in output


def test_machine_scope_and_sdk_coverage(capsys):
    for path, sends in [(GOOD, 0), (CASES / "sdk" / GOOD.name, 1)]:
        assert main(["verify", str(path), "--format", "json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["verdict"] == "PASS"
        scope = data["scope"]
        assert scope["check"] == "tool_result_consistency"
        assert scope["sdk_requests_observed"] == sends
        assert set(scope["not_assessed"]) == {"tool_choice", "data_accuracy", "answer_quality", "task_success"}
        assert diagnose(read_jsonl(path))["scope"] == scope


def test_no_executions_and_gaps_are_distinct(capsys):
    assert main(["diagnose", str(CASES / "df-9569-after.jsonl"), "--lang", "zh"]) == 0
    output = capsys.readouterr().out
    assert "没有工具执行可核对" in output
    assert "未采集 SDK" in output
    b = read_jsonl(GOOD)
    b.coverage_gaps.append(CoverageGap("SUBAGENT_UNSUPPORTED", "child"))
    assert diagnose(b)["verdict"] == "UNKNOWN"
    assert "PASS" not in KleeneVerifier().verify(b).format_text()


def test_replay_preserves_host_status_and_verification_scope(tmp_path):
    b = read_jsonl(GOOD)
    b.host_outcome = "failed"
    path = write_jsonl(b, tmp_path / "run.jsonl")
    assert read_jsonl(path).host_outcome == "failed"
    assert KleeneVerifier().verify(b).verdict == "PASS"
    package = tmp_path / "example.zip"
    export_repro(b, package)
    with ZipFile(package) as z:
        record = json.loads(z.read("report.json"))
        assert record["host_outcome"] == "failed" and record["verdict"] == "PASS"
        assert record["scope"]["check"] == "tool_result_consistency"


def test_corrupt_host_outcome_must_not_echo_arbitrary_text(tmp_path, capsys):
    path = tmp_path / "run.jsonl"
    text = GOOD.read_text(encoding="utf-8").replace('"framework":', '"host_outcome":"private-details","framework":')
    path.write_text(text, encoding="utf-8")
    assert main(["diagnose", str(path)]) == 2
    assert "private-details" not in capsys.readouterr().out


def test_host_failure_is_visible_without_changing_handoff_status(tmp_path, capsys):
    b = read_jsonl(GOOD)
    b.host_outcome = "completed"
    before = write_jsonl(b, tmp_path / "ok.jsonl")
    b.host_outcome = "failed"
    after = write_jsonl(b, tmp_path / "failed.jsonl")
    assert main(["diff", str(before), str(after), "--lang", "zh"]) == 0
    text = capsys.readouterr().out
    assert "HOST_OUTCOME_CHANGED" in text and "已完成 → 失败" in text
    assert "PASS → PASS" in text
