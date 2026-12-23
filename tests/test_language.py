"""Report language is local presentation state. Verdict and evidence stay stable."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import kleene
from kleene.cli import main

SAMPLE = Path(__file__).parent / "regressions" / "df-9546-before.jsonl"


def test_default_diagnosis_follows_named_timezone_without_storing_it(monkeypatch, capsys):
    monkeypatch.setenv("TZ", "Asia/Shanghai")
    assert main(["diagnose", str(SAMPLE)]) == 1
    zh = capsys.readouterr().out
    assert "下一步" in zh and "Asia/Shanghai" not in zh
    monkeypatch.setenv("TZ", "America/New_York")
    assert main(["diagnose", str(SAMPLE)]) == 1
    assert "Next" in capsys.readouterr().out


@pytest.mark.parametrize("flag", ["zh", "en", "auto"])
def test_report_override_is_consistent_from_json_to_text(monkeypatch, flag):
    monkeypatch.setenv("TZ", "Asia/Taipei")
    data = kleene.diagnose(kleene.read_jsonl(SAMPLE), lang=flag)
    expected = "en" if flag == "en" else "zh"
    assert data["language"] == expected
    monkeypatch.setenv("TZ", "America/New_York")
    restored = json.loads(json.dumps(data))
    text = kleene.format_diagnosis(restored)
    assert ("下一步" in text) == (expected == "zh")
    assert "Asia/Taipei" not in json.dumps(data)
    for lang, yes, no in (("zh", "下一步", "Compare the tool"), ("en", "Next", "请求中的结果")):
        rendered = kleene.format_diagnosis(restored, lang=lang)
        assert yes in rendered and no not in rendered


def test_auto_never_changes_the_machine_verdict(monkeypatch, capsys):
    outputs = []
    for zone, lang in (("Asia/Hong_Kong", "zh"), ("Europe/London", "en")):
        monkeypatch.setenv("TZ", zone)
        assert main(["diagnose", str(SAMPLE), "--lang", "auto", "--format", "json"]) == 1
        result = json.loads(capsys.readouterr().out)
        assert result["language"] == lang
        assert result["first_failure"]["request_index"] == 1
        assert main(["verify", str(SAMPLE), "--format", "json"]) == 1
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1]


def test_directory_resolves_language_once(monkeypatch, capsys):
    import kleene.language as language

    calls = []
    monkeypatch.setattr(language, "_system_zone", lambda: calls.append(1) or "Asia/Shanghai")
    assert main(["diagnose", str(SAMPLE.parent), "--format", "json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert calls == [1]
    assert report["counts"] == {"FAIL": 5, "PASS": 5}
    assert {t["language"] for t in report["traces"]} == {"zh"}


@pytest.mark.parametrize(
    ("zone", "ui", "expected"),
    [
        ("China Standard Time", "en-US", "zh"),
        ("Taipei Standard Time", "en", "zh"),
        (":Asia/Shanghai", "en", "zh"),
        (":/usr/share/zoneinfo/Asia/Macau", "en", "zh"),
        ("America/Los_Angeles", "zh-CN", "en"),
        ("Pacific Standard Time", "zh", "en"),
        ("Singapore Standard Time", "zh-CN", "zh"),
        ("Asia/Singapore", "en_SG", "en"),
        ("Asia/Singapore", "zh_Hans_SG", "zh"),
        ("UTC", "zh_TW.UTF-8", "zh"),
        ("CST", "en", "en"),
        ("UTC+08:00", "en", "en"),
        ("Asia/Tokyo", "ja_JP.UTF-8", "en"),
        ("", "Chinese (Simplified)_China", "zh"),
        ("Unknown", None, "en"),
    ],
)
def test_local_policy(monkeypatch, zone, ui, expected):
    from kleene import language

    monkeypatch.setenv("TZ", zone)
    monkeypatch.setattr(language, "_system_zone", lambda: zone)
    monkeypatch.setattr(language, "_user_language", lambda: ui)
    assert language.resolve_language("auto") == expected


def test_explicit_setting_never_reads_host_preferences(monkeypatch):
    from kleene import language

    def forbid():
        pytest.fail("explicit language must bypass host lookup")

    monkeypatch.setattr(language, "_system_zone", forbid)
    monkeypatch.setattr(language, "_user_language", forbid)
    assert language.resolve_language("zh") == "zh"
    assert language.resolve_language("en") == "en"
    with pytest.raises(ValueError):
        language.resolve_language("unsupported")


def test_verify_console_auto_localizes_details_and_keeps_status(monkeypatch, capsys):
    monkeypatch.setenv("TZ", "Asia/Shanghai")
    assert main(["verify", str(SAMPLE)]) == 1
    text = capsys.readouterr().out
    assert "Kleene Verdict: FAIL" in text and "请求中的结果" in text
    assert main(["verify", str(SAMPLE), "--lang", "en"]) == 1
    assert "请求中的结果" not in capsys.readouterr().out


def test_specific_incomplete_observation_guidance_in_both_languages():
    bundle = kleene.read_jsonl(SAMPLE)
    bundle.tool_raw.clear()
    report = kleene.diagnose(bundle, lang="zh")
    assert report["verdict"] == "UNKNOWN"
    assert "原始结果" in kleene.format_diagnosis(report)
    assert "raw" in kleene.format_diagnosis(report, lang="en")


def test_zone_and_language_detection_can_be_unavailable(monkeypatch):
    from kleene import language

    monkeypatch.setattr(language, "_system_zone", lambda: "")
    monkeypatch.setattr(language, "_user_language", lambda: None)
    assert language.resolve_language("auto") == "en"
