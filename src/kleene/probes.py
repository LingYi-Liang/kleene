"""Bounded, offline fault campaigns. All perturbations operate on fresh observations."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass, replace

from kleene.hashing import content_sha256
from kleene.recorder import Recorder, assistant, tool_message
from kleene.schema import EvidenceBundle, ObservedMessage
from kleene.verifier import KleeneVerifier


@dataclass(frozen=True)
class Probe:
    name: str
    bundle: EvidenceBundle
    expected: str
    code: str | None = None


def _base() -> Recorder:
    rec = Recorder("probe")
    rec.request([ObservedMessage(0, "human", content_sha256("example"))])
    return rec


def _parallel(rng: random.Random, mode: str) -> EvidenceBundle:
    # Each item is distinct. Only the association changes, not the multiset of answers.
    labels = list(range(rng.randint(2, 5)))
    order = rng.sample(labels, len(labels))
    if order == labels:
        order.reverse()
    answers = [f"sample-{rng.getrandbits(64)}-{i}" for i in labels]
    other = answers[1:] + answers[:1]
    calls = [(str(i), "task", {"item": i}) for i in labels]
    rec = Recorder("root")
    slots = [rec.begin(*call) for call in calls]
    parent = other if mode == "child_swap" else answers
    for i in order:
        seq = slots[i]
        if not (mode == "missing_child" and i == 0):
            worker = rec.delegate(f"worker-{i}", call_id=str(i), exec_seq=seq)
            worker.request([ObservedMessage(0, "human", content_sha256(i))])
            worker.finish("cancelled" if mode == "late_cancel" and i == 0 else "completed", output=answers[i])
        rec.raw(seq, parent[i])
        rec.visible(seq, parent[i])
        rec.received(seq, "polling_timed_out" if mode == "late_cancel" and i == 0 else "completed", output=parent[i])
    delivered = other if mode == "response_swap" else parent
    messages = [assistant(calls), *(tool_message(str(i), delivered[i]) for i in order)]
    idx = rec.request(messages)
    if mode == "sdk_swap":
        rec.sent(
            idx,
            "openai-responses",
            {
                "input": [
                    *[dict(type="function_call", call_id=cid, name=name, arguments=args) for cid, name, args in calls],
                    *[dict(type="function_call_output", call_id=str(i), output=other[i]) for i in order],
                ]
            },
        )
    if mode == "no_sdk":
        rec.bundle.mounted_stages.add("sdk_request")
    return rec.bundle


def _poll(mode: str, rng: random.Random) -> EvidenceBundle:
    rec = Recorder("poll")
    messages = []
    cid = str(rng.randrange(100))
    for i, value in enumerate(["pending", "done"], 1):
        call = (cid, "read", {})
        seq = rec.begin(*call)
        rec.raw(seq, value)
        rec.visible(seq, value)
        delivered = "pending" if mode == "reused_id" else value
        messages.extend([assistant([call]), tool_message(cid, delivered)])
        rec.request(messages, logical_call=i)
    if mode in ("retry", "legal_retry"):
        if mode == "retry":
            messages[-1] = tool_message(cid, "pending")
        rec.request(messages, logical_call=2, attempt=2)
    return rec.bundle


def _builtin(rng: random.Random) -> Iterator[Probe]:
    for name, status, code in (
        ("parallel_reorder", "PASS", None),
        ("child_swap", "FAIL", "CHILD_RESULT_DRIFT"),
        ("missing_child", "UNKNOWN", "CHILD_UNOBSERVED"),
        ("late_cancel", "UNKNOWN", "CHILD_INCOMPLETE"),
        ("response_swap", "FAIL", "REQUEST_TOOL_RESULT_DRIFT"),
        ("sdk_swap", "FAIL", "SDK_RESULT_DRIFT"),
        ("no_sdk", "UNKNOWN", "SDK_REQUEST_MISSING"),
    ):
        yield Probe(name, _parallel(rng, name), status, code)
    for name, code in (
        ("legitimate_poll", None),
        ("legal_retry", None),
        ("reused_id", "REQUEST_TOOL_RESULT_DRIFT"),
        ("retry", "RETRY_BINDING_DRIFT"),
    ):
        yield Probe(name, _poll(name, rng), "FAIL" if code else "PASS", code)
    for missing in (True, False):
        r = _base()
        for phase in ("save", "load"):
            r.checkpoint(
                phase,
                stream="one",
                checkpoint_id="same",
                messages=["request"],
                pending=[] if missing and phase == "load" else ["first", "second"],
            )
        yield Probe(
            "restore_pending" if missing else "legal_restore",
            r.bundle,
            "FAIL" if missing else "PASS",
            "RESUME_PENDING_DRIFT" if missing else None,
        )
        r = _base()
        r.compact(
            before=["a", "b", "c"],
            sources=["a", "b"],
            kept=["c"],
            summary="short",
            stored="short",
            summary_inputs=["b"] if missing else ["a", "b"],
        )
        yield Probe(
            "summary_cut" if missing else "legal_summary",
            r.bundle,
            "FAIL" if missing else "PASS",
            "COMPACTION_INPUT_DRIFT" if missing else None,
        )
    r = _base()
    for receipt in ("one", "two"):
        r.committed("effect", receipt, stream="one")
    yield Probe("duplicate_commit", r.bundle, "FAIL", "DUPLICATE_EFFECT")


def _on_trace(source: EvidenceBundle, rng: random.Random) -> Iterator[Probe]:
    # Snapshot-derived tests are deliberately restricted to changes with an
    # unambiguous oracle. No invocation, external tool or framework state is mutated.
    def clone():
        return deepcopy(source)

    def changed(*exclude):
        while (v := content_sha256(str(rng.getrandbits(96)))) in exclude:
            continue
        return v

    verified = list(source.walk())

    def branch(i):
        copy = clone()
        return copy, list(copy.walk())[i]

    def choose(items):
        return rng.choice(items) if items else None

    target = choose([(i, j) for i, b in enumerate(verified) for j, r in enumerate(b.tool_visible) if not r.transforms])
    if target:
        i, j = target
        copy, node = branch(i)
        v = node.tool_visible[j]
        node.tool_visible[j] = replace(v, visible_sha256=changed(v.visible_sha256))
        yield Probe("alter_visible", copy, "FAIL", "UNDECLARED_TRANSFORM")
    target = choose([(i, j) for i, b in enumerate(verified) for j, r in enumerate(b.sdk_requests)])
    if target:
        i, j = target
        copy, node = branch(i)
        index = node.sdk_requests[j].request_index
        node.sdk_requests = [r for r in node.sdk_requests if r.request_index != index]
        node.mounted_stages.add("sdk_request")
        yield Probe("drop_sdk", copy, "UNKNOWN", "SDK_REQUEST_MISSING")
    target = choose(
        [
            (i, j, m)
            for i, b in enumerate(verified)
            for j, r in enumerate(b.sdk_requests)
            for m, msg in enumerate(r.messages)
            if msg.role == "tool" and r.provider != "anthropic"
        ]
    )
    if target:
        i, j, m = target
        copy, node = branch(i)
        record = node.sdk_requests[j]
        msgs = list(record.messages)
        msgs[m] = replace(msgs[m], content_sha256=changed(msgs[m].content_sha256), text_sha256=None)
        node.sdk_requests[j] = replace(record, messages=tuple(msgs))
        yield Probe("alter_sdk", copy, "FAIL", "SDK_RESULT_DRIFT")
    # Adjacent responses within one parallel batch can change order. A
    # permutation of just their values, retaining the original IDs, cannot.
    target = choose(
        [
            (i, j, m)
            for i, b in enumerate(verified)
            for j, r in enumerate(b.sdk_requests)
            for m, (a, z) in enumerate(zip(r.messages, r.messages[1:], strict=False))
            if a.role == z.role == "tool"
            and a.tool_call_id != z.tool_call_id
            and a.content_sha256 != z.content_sha256
            and r.provider != "anthropic"
        ]
    )
    if target:
        i, j, m = target
        for legal in (True, False):
            copy, node = branch(i)
            send = node.sdk_requests[j]
            messages = list(send.messages)
            first, second = messages[m : m + 2]
            if legal:
                messages[m : m + 2] = [replace(second, index=first.index), replace(first, index=second.index)]
            else:
                messages[m : m + 2] = [
                    replace(first, content_sha256=second.content_sha256),
                    replace(second, content_sha256=first.content_sha256),
                ]
            node.sdk_requests[j] = replace(send, messages=tuple(messages))
            yield Probe(
                "parallel_reorder" if legal else "sdk_swap",
                copy,
                "PASS" if legal else "FAIL",
                None if legal else "SDK_RESULT_DRIFT",
            )
    target = choose(
        [
            (i, j)
            for i, b in enumerate(verified)
            for j, c in enumerate(b.children)
            if c.status == "completed" and c.output_sha256
        ]
    )
    if target:
        i, j = target
        copy, node = branch(i)
        child = node.children[j]
        child.output_sha256 = changed(child.output_sha256)
        yield Probe("child_swap", copy, "FAIL", "CHILD_RESULT_DRIFT")
    target = choose([(i, j) for i, b in enumerate(verified) for j, c in enumerate(b.compactions) if c.stored])
    if target:
        i, j = target
        copy, node = branch(i)
        c = node.compactions[j]
        node.compactions[j] = replace(c, stored=changed(c.stored))
        yield Probe("summary_swap", copy, "FAIL", "COMPACTION_SUMMARY_DRIFT")
    target = choose([(i, j) for i, b in enumerate(verified) for j, c in enumerate(b.compactions) if c.summary_inputs])
    if target:
        i, j = target
        copy, node = branch(i)
        c = node.compactions[j]
        node.compactions[j] = replace(c, summary_inputs=c.summary_inputs[1:])
        yield Probe("summary_cut", copy, "FAIL", "COMPACTION_INPUT_DRIFT")
    target = choose([(i, j) for i, b in enumerate(verified) for j, c in enumerate(b.checkpoints) if c.phase == "load"])
    if target:
        i, j = target
        copy, node = branch(i)
        c = node.checkpoints[j]
        node.checkpoints[j] = replace(c, pending=(*c.pending, changed()))
        yield Probe("restore_pending", copy, "FAIL", "RESUME_PENDING_DRIFT")


def exercise(
    bundle: EvidenceBundle | None = None,
    *,
    seed: int = 0,
    rounds: int = 1,
    adapter: Callable[[Probe], EvidenceBundle] | None = None,
) -> dict:
    """Inject faults into supplied observations or use independent generated controls.

    An optional test-only adapter can serialize and recapture each disposable observation.
    No callback is loaded from a trace or CLI argument.
    """
    if type(rounds) is not int or not 1 <= rounds <= 256 or type(seed) is not int:
        raise ValueError("Expected an integer seed and 1 to 256 rounds")
    source = "builtin" if bundle is None else "trace"
    skipped = (
        set()
        if bundle is None
        else {
            "drop_sdk",
            "alter_sdk",
            "alter_visible",
            "child_swap",
            "summary_swap",
            "restore_pending",
            "parallel_reorder",
            "sdk_swap",
            "summary_cut",
        }
    )
    checks = []
    verifier = KleeneVerifier()
    baseline = None if bundle is None else verifier.verify(bundle).verdict.value
    rng = random.Random(seed)
    if baseline in (None, "PASS"):
        for i in range(rounds):
            cases = _builtin(rng) if bundle is None else _on_trace(bundle, rng)
            for case in cases:
                skipped.discard(case.name)
                observation = case.bundle if adapter is None else adapter(case)
                report = verifier.verify(observation)
                codes = sorted({f.code for f in report.findings if f.severity == case.expected})
                matched = report.verdict.value == case.expected and (not case.code or case.code in codes)
                checks.append(
                    dict(
                        round=i + 1,
                        name=case.name,
                        expected=case.expected,
                        actual=report.verdict.value,
                        expected_code=case.code,
                        observed=codes,
                        matched=matched,
                    )
                )
    failed = sum(not c["matched"] for c in checks)
    return dict(
        verdict="FAIL" if failed else "PASS" if checks else "UNKNOWN",
        source=source,
        baseline=baseline,
        seed=seed,
        rounds=rounds,
        checks=checks,
        failed=failed,
        skipped=sorted(skipped),
    )
