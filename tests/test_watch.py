import json
from pathlib import Path

import pytest

from kleene import JsonlTraceSink, ModelPhysicalRecord, TokenUsage, ToolRawRecord
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"


def test_watch_actual_sdk_failure_without_reporting_success(capsys):
    for label, status in (("before", 1), ("after", 0)):
        assert main(["watch", str(CASES / f"sdk/df-9546-{label}.jsonl"), "--lang", "zh"]) == status
        out = capsys.readouterr().out
        assert ("SDK_RESULT_DRIFT" in out) == (status == 1)
        assert "PASS" not in out


def test_cli_watch_replay_emits_at_threshold_and_suppresses_duplicates(tmp_path, capsys):
    path = tmp_path / "run.jsonl"
    sink = JsonlTraceSink(path)
    sink.write_meta({"tool_raw", "tool_visible", "model_physical"})
    for i in range(9):
        sink.write_tool_raw(ToolRawRecord("r", "agent", i, "c", "private", "arg", "same"))
    assert main(["watch", str(path), "--format", "json", "--repeat", "4"]) == 0
    alerts = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert["code"] == "REPEAT_LOOP" and alert["exec_seq"] == 3
    assert alert["severity"] == "ADVISORY" and "private" not in str(alert)


def test_newline_is_a_commit_boundary(tmp_path, capsys):
    path = tmp_path / "stopped.jsonl"
    path.write_text('{"partial":', encoding="utf-8")
    assert main(["watch", str(path), "--follow", "--idle-timeout", "0.05"]) == 2
    assert "partial" not in capsys.readouterr().out


@pytest.mark.parametrize("last", ["task_return", "child_stop"])
def test_follow_reports_closed_handoff_before_waiting_again(last, tmp_path, capsys, monkeypatch):
    from kleene.live import RuntimeChecks

    path = tmp_path / "child.jsonl"
    lines = (CASES / "tasks/df-6083-old.jsonl").read_bytes().splitlines()
    final = next(line for line in lines if json.loads(line)["record_type"] == last)
    lines.remove(final)
    path.write_bytes(b"\n".join([*lines, final]))
    checks = []
    original = RuntimeChecks.boundaries

    def observe(self, **kwargs):
        checks.append(True)
        return original(self, **kwargs)

    waits = 0

    def pause(_):
        nonlocal waits
        waits += 1
        if waits == 1:
            # The last record is valid JSON, but the writer has not committed its newline.
            assert not capsys.readouterr().out
            with path.open("ab") as writer:
                writer.write(b"\n")
            checks.clear()
        elif waits == 2:
            assert capsys.readouterr().out.count("CHILD_RESULT_DRIFT") == 1
        else:
            assert len(checks) == 1 and not capsys.readouterr().out
            raise KeyboardInterrupt

    monkeypatch.setattr(RuntimeChecks, "boundaries", observe)
    monkeypatch.setattr("kleene.watch.time.sleep", pause)
    assert main(["watch", str(path), "--follow"]) == 1


def test_follow_interrupt_without_failure_returns_interrupt_status(monkeypatch, capsys):
    def stop(_):
        raise KeyboardInterrupt

    monkeypatch.setattr("kleene.watch.time.sleep", stop)
    assert main(["watch", str(CASES / "tasks/df-6083-fixed.jsonl"), "--follow"]) == 130
    assert not capsys.readouterr().out


def test_watch_preserves_confirmed_failure_on_idle_partial_tail(tmp_path, capsys):
    path = tmp_path / "stopped.jsonl"
    prefix = (CASES / "sdk/df-9546-before.jsonl").read_bytes().rstrip()
    for tail in (b"{", b"{\n"):
        path.write_bytes(prefix + b"\n" + tail)
        assert main(["watch", str(path), "--follow", "--idle-timeout", "0.02", "--format", "json"]) == 1
        alerts = [json.loads(line)["code"] for line in capsys.readouterr().out.splitlines()]
        assert alerts == ["SDK_RESULT_DRIFT"]


def test_dangling_references_do_not_override_an_earlier_failure(tmp_path, capsys):
    path = tmp_path / "interrupted.jsonl"
    for kind in ("token_usage", "sdk_request"):
        data = {"request_index": 99}
        if kind == "token_usage":
            data.update(input_tokens=10, output_tokens=12)
        else:
            data.update(provider="openai-chat", messages=[])
        tail = json.dumps(dict(schema_version="kleene.v1", record_type=kind, data=data))
        for label, expected in [("before", 1), ("after", 2)]:
            prefix = (CASES / f"sdk/df-9546-{label}.jsonl").read_text("utf-8").rstrip()
            path.write_text(prefix + "\n" + tail + "\n", encoding="utf-8")
            assert main(["watch", str(path), "--format", "json"]) == expected
            assert ("SDK_RESULT_DRIFT" in capsys.readouterr().out) == (expected == 1)


def test_cli_watches_only_one_run_at_a_time(tmp_path, capsys):
    path = tmp_path / "mixed.jsonl"
    sink = JsonlTraceSink(path)
    for i in range(8):
        sink.write_tool_raw(ToolRawRecord(f"run-{i}", "a", 1, "id", "read", "arg", "same"))
    assert main(["watch", str(path)]) == 2
    assert "REPEAT_LOOP" not in capsys.readouterr().out


def test_watch_streamed_usage_is_not_counted_twice(tmp_path, capsys):
    path = tmp_path / "u.jsonl"
    sink = JsonlTraceSink(path)
    for i in (1, 2, 3):
        sink.write_model_physical(ModelPhysicalRecord("r", "agent", i, 1, ()))
    for i in (1, 1, 2, 3):
        sink.write_token_usage(TokenUsage(i, 10, 3))
    assert main(["watch", str(path), "--input-budget", "20", "--format", "json"]) == 0
    alerts = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert["code"] == "INPUT_BUDGET" and alert["request_index"] == 2
