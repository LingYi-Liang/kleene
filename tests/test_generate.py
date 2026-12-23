"""Run the generated file in a fresh pytest process, including a red/green/reverted host check."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import kleene as k
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"
BAD = CASES / "sdk/df-9546-before.jsonl"
GOOD = CASES / "sdk/df-9546-after.jsonl"


def generated(path, candidate=None):
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONPATH": str(Path(k.__file__).parents[1])}
    env.pop("KLEENE_CANDIDATE", None)
    if candidate:
        env["KLEENE_CANDIDATE"] = str(candidate.resolve())
    return subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", str(path)],
        cwd=path,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=35,
    )


def test_generate_and_check_live_candidate_with_real_pair(tmp_path):
    target = tmp_path / "suite"
    assert (
        main(
            [
                "reproduce",
                str(BAD),
                "--generate-test",
                "--control",
                str(GOOD),
                "-o",
                str(target),
                "--require-candidate",
                "--lang",
                "zh",
            ]
        )
        == 0
    )
    text = b"".join(p.read_bytes() for p in target.iterdir() if p.is_file())
    assert all(
        v not in text
        for v in (b"call_0", b"df-9546", str(BAD).encode(), k.read_jsonl(BAD).tool_raw[0].raw_sha256.encode())
    )
    assert generated(target).returncode == 1
    red = generated(target, BAD)
    assert red.returncode == 1 and "SDK_RESULT_DRIFT" in red.stdout
    green = generated(target, GOOD)
    assert green.returncode == 0 and "3 passed" in green.stdout
    assert generated(target, CASES / "df-9546-after.jsonl").returncode == 1
    assert generated(target, CASES / "usage/df-5195-after.jsonl").returncode == 1
    assert generated(target, BAD).returncode == 1
    assert main(["reproduce", str(BAD), "-o", str(target)]) == 2
    assert text == b"".join(p.read_bytes() for p in target.iterdir() if p.is_file())


def test_no_accidental_green_without_a_current_run_and_no_embedded_source(tmp_path):
    b = k.read_jsonl(CASES / "tasks/df-6083-old.jsonl")
    b.children[0].agent = "private-argument\ninvalid-name"
    target = tmp_path / "child"
    k.generate_test(b, target)
    assert generated(target).returncode == 0
    assert "1 skipped" in generated(target).stdout
    assert not any(b"private-argument" in f.read_bytes() for f in target.iterdir() if f.is_file())
    assert generated(target, CASES / "tasks/df-6083-fixed.jsonl").returncode == 0
    assert generated(target, GOOD).returncode == 1


def test_minimize_only_preserves_witness_not_future_requests(tmp_path):
    b = k.read_jsonl(BAD)
    for i in range(2, 20):
        b.model_physical.append(replace(b.model_physical[0], logical_call=i))
        b.sdk_requests.append(replace(b.sdk_requests[0], request_index=i))
    target = tmp_path / "case"
    report = k.generate_test(b, target, preview=True)
    assert not target.exists()
    assert report["requests_after"] == 1 and report["requests_before"] == 19
    assert len(b.model_physical) == len(b.sdk_requests) == 19
    k.generate_test(b, target)
    assert len(k.read_jsonl(target / "failure.jsonl").model_physical) == 1
    assert json.loads((target / "expected.json").read_text("utf8"))["failure"]["code"] == "SDK_RESULT_DRIFT"


def test_never_generate_test_from_unproven_or_unreadable_input(tmp_path):
    for source in (GOOD, tmp_path / "not-found.jsonl"):
        assert main(["reproduce", str(source), "-o", str(tmp_path / "suite")]) == 2
    with pytest.raises(ValueError):
        k.generate_test(k.read_jsonl(BAD), tmp_path / "suite", control=k.read_jsonl(BAD))
    assert not (tmp_path / "suite").exists()
