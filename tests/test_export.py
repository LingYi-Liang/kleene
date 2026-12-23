"""A reproducer contains only reconstructed, relabeled evidence."""

import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

from kleene import CoverageGap, KleeneVerifier, TokenUsage, compare_runs, read_jsonl, write_jsonl
from kleene.cli import main

CASES = Path(__file__).parent / "regressions"


def unpack(path, tmp_path):
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert set(z.namelist()) <= {"trace.jsonl", "before.jsonl", "report.json", "diff.json", "README.md"}
        data = {n: z.read(n) for n in z.namelist()}
    for name, blob in data.items():
        (tmp_path / name).write_bytes(blob)
    return b"".join(data.values()).decode()


def test_private_values_and_unknown_metadata_cannot_leak(tmp_path, capsys):
    source = tmp_path / "business-secret-trace.jsonl"
    b = read_jsonl(CASES / "sdk/df-9546-before.jsonl")
    secret = "Project-Private-123"
    b.framework = secret
    b.coverage_gaps.append(CoverageGap(secret, secret, {"private": secret, "request_index": secret, "run_id": secret}))
    b.tool_raw = [replace(r, status=secret) for r in b.tool_raw]
    b.tool_visible = [replace(r, status=secret) for r in b.tool_visible]
    b.token_usage.append(TokenUsage(1, 123456789, 3, 4))
    write_jsonl(b, source)
    original = source.read_bytes()
    target = tmp_path / "repro.zip"
    args = ["export", str(source), "-o", str(target), "--lang", "zh"]
    assert main([*args, "--preview"]) == 0
    assert not target.exists()
    preview = capsys.readouterr().out
    assert main(args) == 0
    text = unpack(target, tmp_path)
    for private in (
        secret,
        "business-secret",
        "call_0",
        '"status"' + ': "status"',
        b.tool_raw[0].run_id,
        "123456789",
        b.tool_raw[0].args_sha256[:12],
        b.tool_raw[0].raw_sha256[:12],
    ):
        assert private not in text + preview + capsys.readouterr().out
    assert "SDK_RESULT_DRIFT" in text and "SDK_RESULT_DRIFT" in preview
    sanitized = read_jsonl(tmp_path / "trace.jsonl")
    assert sanitized.token_usage == []
    assert sanitized.tool_raw[0].tool_name != "status"
    assert KleeneVerifier().verify(sanitized).first_failure.code == "SDK_RESULT_DRIFT"
    assert source.read_bytes() == original
    original_zip = target.read_bytes()
    assert main(args) != 0
    assert target.read_bytes() == original_zip


@pytest.mark.parametrize("path", sorted(CASES.rglob("*.jsonl")), ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_all_real_cases_survive_roundtrip(path, tmp_path):
    from kleene import export_repro

    b = read_jsonl(path)
    out = tmp_path / "sample.zip"
    export_repro(b, out, include_usage=True)
    unpack(out, tmp_path)
    rebuilt = read_jsonl(tmp_path / "trace.jsonl")
    old, new = [KleeneVerifier().verify(x) for x in (b, rebuilt)]
    assert old.verdict == new.verdict
    assert [x.code for x in old.findings] == [x.code for x in new.findings]
    assert rebuilt.token_usage == b.token_usage


def test_export_pair_shares_aliases_but_independent_packages_do_not(tmp_path):
    from kleene import export_repro

    a = read_jsonl(CASES / "sdk/df-9546-after.jsonl")
    b = read_jsonl(CASES / "sdk/df-9546-before.jsonl")
    out = tmp_path / "pair.zip"
    export_repro(b, out, before=a)
    unpack(out, tmp_path)
    left, right = read_jsonl(tmp_path / "before.jsonl"), read_jsonl(tmp_path / "trace.jsonl")
    assert left.tool_raw[0].args_sha256 == right.tool_raw[0].args_sha256
    diff = compare_runs(left, right)
    assert diff["first_difference"] == {"request_index": 1, "fields": ["sdk"]}
    assert diff["status"] == "NEW_FAILURE"
    assert json.loads((tmp_path / "diff.json").read_text(encoding="utf-8"))["status"] == "NEW_FAILURE"
    second = tmp_path / "another.zip"
    export_repro(b, second)
    unpack(second, tmp_path)
    assert read_jsonl(tmp_path / "trace.jsonl").tool_raw[0].args_sha256 != right.tool_raw[0].args_sha256


def test_invalid_input_cannot_produce_a_package(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{", encoding="utf-8")
    out = tmp_path / "broken.zip"
    assert main(["export", str(path), "-o", str(out)]) != 0
    assert not out.exists()


def test_custom_transforms_and_gaps_cannot_reveal_fields(tmp_path):
    from kleene import TransformDecl, content_sha256, export_repro

    b = read_jsonl(CASES / "adk-8829-explicit.jsonl")
    private = "do-not-share-PROJECT"
    raw_hash = content_sha256(private)
    b.tool_raw[0] = replace(b.tool_raw[0], raw_sha256=raw_hash)
    b.tool_visible[0] = replace(
        b.tool_visible[0], source_sha256=raw_hash, transforms=(TransformDecl(private, private, private, raw_hash),)
    )
    b.coverage_gaps.append(CoverageGap("PARTIAL_HISTORY", private, {"note": private, "run_id": private}))
    target = tmp_path / "clean.zip"
    export_repro(b, target)
    contents = unpack(target, tmp_path)
    assert private not in contents and raw_hash[:12] not in contents
    assert KleeneVerifier().verify(read_jsonl(tmp_path / "trace.jsonl")).verdict == "UNKNOWN"


def test_export_refuses_replay_that_changes_verdict(tmp_path, monkeypatch):
    from kleene import export_repro, repro

    b = read_jsonl(CASES / "df-9569-before.jsonl")

    def drop_bad_trace(*_):
        return read_jsonl(CASES / "df-9569-after.jsonl")

    monkeypatch.setattr(repro._Aliases, "clean", drop_bad_trace)
    path = tmp_path / "wrong.zip"
    with pytest.raises(ValueError, match="preserve"):
        export_repro(b, path)
    assert not path.exists()
