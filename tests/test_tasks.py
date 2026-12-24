"""Without independent observations, an apparently plausible task result is not proof."""

import json
from dataclasses import replace
from itertools import permutations
from zipfile import ZipFile

import pytest

import kleene as k


def request(run, caller, values, ids):
    b = k.EvidenceBundle(mounted_stages={"tool_raw", "tool_visible", "model_physical"})
    calls = []
    msgs = []
    for n, (cid, v) in enumerate(zip(ids, values, strict=True), 1):
        key = (run, caller, n, cid, "task")
        output = k.content_sha256(v)
        arg = k.canonical_json_sha256({"branch": n})
        b.tool_raw.append(k.ToolRawRecord(*key, arg, output))
        b.tool_visible.append(k.ToolVisibleRecord(*key, output))
        calls.append(k.ObservedToolCall(n - 1, cid, "task", arg))
        msgs.append(k.ObservedMessage(n, "tool", output, tool_call_id=cid, tool_name="task"))
    b.model_physical.append(
        k.ModelPhysicalRecord(
            run, caller, 1, 1, (k.ObservedMessage(0, "ai", k.content_sha256(""), tuple(calls)), *msgs), len(msgs)
        )
    )
    return b


def delegated(ids=("one", "two", "three"), values=("east", "west", "south")):
    parent = request("parent", "lead", values, ids)
    for seq, (cid, value) in enumerate(zip(ids, values, strict=True), 1):
        child = request("child", "worker", ["secret child fact"], ["local"])
        child.token_usage.append(k.TokenUsage(1, 10, 2))
        task = k.ChildTask(
            "private-exec-" + str(seq), cid, "parent", "lead", agent="private-worker", exec_seq=seq, evidence=child
        )
        task.finish("completed", k.content_sha256(value))
        parent.children.append(task)
        parent.returns.append(
            k.TaskReturn(
                "parent", "lead", seq, cid, "completed", k.content_sha256(value), input_tokens=10, output_tokens=2
            )
        )
    return parent


def verify(b):
    return k.KleeneVerifier().verify(b)


def test_all_completion_orders_and_return_permutations():
    for order in permutations(range(3)):
        for swaps in permutations(range(3)):
            p = delegated()
            p.children = [p.children[n] for n in order]
            p.returns = [replace(r, result_sha256=p.returns[swaps[n]].result_sha256) for n, r in enumerate(p.returns)]
            d = k.diagnose(p, lang="zh")
            expected = sum(i != n for i, n in enumerate(swaps))
            assert d["failures"].get("CHILD_RESULT_DRIFT", 0) == expected
            assert d["verdict"] == ("FAIL" if expected else "PASS")
            assert all(x["internal"] == "PASS" for x in d["children"])
            assert sum(x["input_tokens"] for x in d["children"]) == 30


def test_more_delegations_in_a_passing_control_do_not_become_mandatory(tmp_path):
    bad = delegated(("a", "b"), ("one", "two"))
    bad.children[0].output_sha256 = k.content_sha256("stale")
    control = delegated(("a", "b", "c", "d"), ("one", "two", "one", "two"))
    fresh = delegated(("x", "y"), ("one", "two"))
    dest = tmp_path / "regression"
    k.generate_test(bad, dest, control=control)
    expected = json.loads((dest / "expected.json").read_text("utf8"))
    k.assert_regression(fresh, expected)


def test_child_fault_not_masked_by_missing_sibling_or_parent_indices(tmp_path):
    p = delegated()
    p.children.pop()
    child = p.children[1].evidence
    repeat = replace(child.model_physical[0], logical_call=2)
    child.model_physical.append(
        replace(
            repeat, messages=(repeat.messages[0], replace(repeat.messages[1], content_sha256=k.content_sha256("other")))
        )
    )
    r = k.diagnose(p, lang="zh")
    assert r["verdict"] == "FAIL"
    assert r["first_failure"]["request_index"] == 2
    assert r["first_failure"]["child_task"] == "private-exec-2"
    assert r["first_failure"]["code"] == "REQUEST_TOOL_RESULT_DRIFT"
    assert "CHILD_UNOBSERVED" in {g["code"] for g in r["coverage"]}
    assert "private-exec-2" in k.format_diagnosis(r)
    assert p == k.read_jsonl(k.write_jsonl(p, tmp_path / "p.jsonl"))
    k.export_repro(p, tmp_path / "case.zip")
    with ZipFile(tmp_path / "case.zip") as z:
        text = b"".join(z.read(n) for n in z.namelist())
        for token in (
            b"private-worker",
            b"private-exec-2",
            b"secret child fact",
            k.content_sha256("west").encode(),
            b'"token_usage"',
        ):
            assert token not in text
        (tmp_path / "clean.jsonl").write_bytes(z.read("trace.jsonl"))
    assert verify(k.read_jsonl(tmp_path / "clean.jsonl")).first_failure.code == "REQUEST_TOOL_RESULT_DRIFT"


def test_ambiguous_or_stale_link_is_not_a_confirmed_swap():
    p = delegated()
    p.children[0].exec_seq = None
    assert verify(p).verdict == "PASS"
    p.children[1].call_id = "one"
    p.children[1].exec_seq = None
    assert verify(p).verdict == "UNKNOWN"
    p = delegated()
    p.children[1].parent_run_id = "elsewhere"
    assert verify(p).verdict == "UNKNOWN"
    p = delegated()
    p.children[0].task_id = p.children[1].task_id
    assert verify(p).verdict == "UNKNOWN"
    p = delegated()
    p.returns.append(p.returns[0])
    assert verify(p).verdict == "UNKNOWN"


def test_failed_status_separate_from_handoff_and_no_invented_output():
    p = delegated()
    p.children[0].status = "failed"
    p.children[0].output_sha256 = None
    p.returns[0] = replace(p.returns[0], status="failed", result_sha256=None)
    assert verify(p).verdict == "PASS"
    d = k.diagnose(p)
    assert d["children"][0]["status"] == "failed"
    p.returns[0] = replace(p.returns[0], status="completed")
    assert verify(p).first_failure.code == "CHILD_STATUS_DRIFT"
    p.returns[0] = replace(p.returns[0], status="polling_timed_out")
    assert verify(p).verdict == "UNKNOWN"
    p = delegated()
    p.children[0].output_sha256 = None
    assert verify(p).verdict == "UNKNOWN"
    p = delegated()
    p.children[0].status = None
    assert verify(p).verdict == "UNKNOWN"
    p = delegated()
    p.returns.clear()
    assert verify(p).verdict == "UNKNOWN"


def test_recursive_sdk_requirement_and_incomplete_child(tmp_path, capsys):
    from kleene.cli import main

    p = delegated()
    p.sdk_requests.append(k.SDKRequest(1, "openai-chat", p.model_physical[0].messages))
    path = k.write_jsonl(p, tmp_path / "p.jsonl")
    assert main(["verify", str(path)]) == 0
    assert main(["verify", str(path), "--require-sdk"]) == 2
    assert "SDK_REQUEST_MISSING" in capsys.readouterr().out
    p.children[0].evidence = k.EvidenceBundle()
    assert verify(p).verdict == "UNKNOWN"


def test_no_coincidental_alias_or_arbitrary_status():
    p = delegated()
    p.children[0].output_sha256 = k.content_sha256("west")
    r = verify(p)
    assert r.verdict == "FAIL"
    assert r.first_failure.details["child_task"] == "private-exec-1"
    with pytest.raises(ValueError):
        p.children[1].finish("completed", k.content_sha256("evil"))
    with pytest.raises(ValueError):
        replace(p.returns[0], status="some details")
    assert k.compare_runs(delegated(), p)["status"] == "NEW_FAILURE"
    assert k.compare_runs(p, request("parent", "lead", ["east"], ["one"]))["status"] == "INCONCLUSIVE"


def test_repeated_delegation_is_advisory_and_excludes_parallel_siblings():
    r = k.Recorder("job")
    messages = []
    for batch in range(2):
        calls = []
        results = []
        for letter in "ab":
            cid = f"{batch}-{letter}"
            call = (cid, "task", {"key": "identical"})
            calls.append(call)
            seq = r.begin(*call)
            c = r.delegate("exec-" + cid, exec_seq=seq, call_id=cid)
            c.usage(c.request([k.ObservedMessage(0, "human", k.content_sha256("question"))]), 100, 10)
            c.finish("completed", output=cid)
            r.raw(seq, cid)
            r.visible(seq, cid)
            r.received(seq, "completed", output=cid)
            results.append(k.tool_message(cid, cid))
        messages.extend([k.assistant(calls), *results])
        r.request(messages)
        d = k.diagnose(r.bundle, lang="zh")
        assert d["verdict"] == "PASS"
        assert len(d["delegation"]["repeat_groups"]) == batch
    assert d["delegation"]["input_tokens"] == 400
    assert d["delegation"]["repeat_groups"][0]["later_executions"] == [3, 4]
    assert "重复委派" in k.format_diagnosis(d)


def test_receipts_and_worker_counts_do_not_double_charge_or_mask_conflicts():
    p = delegated()
    assert k.diagnose(p)["delegation"]["input_tokens"] == 30
    p.returns[0] = replace(p.returns[0], input_tokens=2000)
    info = k.diagnose(p)["delegation"]
    assert info["input_tokens"] == 20 and info["input_reports"] == 2
    assert info["conflicts"] == 1
    assert k.diagnose(p)["verdict"] == "PASS"


def test_destinations_are_isolated_but_distinct_commits_in_one_scope_cannot_hide():
    p = delegated()
    p.children[0].evidence.effects = [k.Effect.capture("one", "job-A", stream="workspace")]
    p.children[1].evidence.effects = [k.Effect.capture("one", "job-A", stream="workspace")]
    p.children[2].evidence.effects = [k.Effect.capture("one", "job-B", stream="other")]
    assert verify(p).verdict == "PASS"
    p.children[1].evidence.effects = [k.Effect.capture("one", "job-B", stream="workspace")]
    assert verify(p).first_failure.code == "DUPLICATE_EFFECT"


def test_branch_records_removed_cannot_produce_a_green_parent():
    from pathlib import Path

    fixture = Path(__file__).parent / "regressions/tasks/df-6083-fixed.jsonl"
    p = k.read_jsonl(fixture)
    p.tool_raw[0] = replace(p.tool_raw[0], delegated=True)
    p.children.clear()
    p.returns.clear()
    assert verify(p).verdict == "UNKNOWN"


def test_unowned_branch_limits_child_coverage_without_masking_a_proven_swap():
    p = delegated()
    assert k.doctor(p)["coverage"]["children"] == "observed"
    p.coverage_gaps.append(k.CoverageGap("SUBAGENT_UNSUPPORTED", "Unowned branch"))
    check = k.doctor(p, require=["children", "handoff"])
    assert check["verdict"] == "UNKNOWN"
    assert check["missing"] == ["children", "handoff"]
    p.returns[0] = replace(p.returns[0], result_sha256=p.returns[1].result_sha256)
    assert k.doctor(p, require=["children"])["verdict"] == "FAIL"


def test_never_join_a_child_to_the_wrong_physical_occurrence():
    p = delegated()
    p.children[0].exec_seq = 2
    p.children[0].output_sha256 = k.content_sha256("wrong")
    assert verify(p).verdict == "UNKNOWN"


def test_missing_child_output_cannot_look_like_status_only_success():
    p = delegated()
    p.returns[0] = replace(p.returns[0], result_sha256=None)
    assert verify(p).verdict == "UNKNOWN"


def test_duplicate_ignored_receipts_must_not_use_invalid_digest_to_claim_a_known_result():
    p = delegated()
    p.returns[0] = replace(p.returns[0], declared_sha256=k.content_sha256("another value"))
    r = k.diagnose(p)
    assert r["verdict"] == "FAIL"
    assert r["children"][0]["handoff"] == "FAIL"
    assert r["first_failure"]["child_task"] == "private-exec-1"
