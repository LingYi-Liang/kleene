"""Turn a proven failure into a portable pytest regression, without generating code from trace values."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from kleene.comparison import _Boundary, _failed_paths, _retested
from kleene.repro import _Aliases, _evidence
from kleene.schema import EvidenceBundle, Finding, iter_jsonl
from kleene.verifier import KleeneVerifier


def _location(f: Finding) -> dict:
    fields = (
        "request_index",
        "send_index",
        "exec_seq",
        "message_index",
        "tool_message_index",
        "position",
        "occurrence",
        "event_index",
        "task_path",
    )
    return dict(code=f.code, **{k: f.details[k] for k in fields if k in f.details})


def _first(b: EvidenceBundle) -> Finding:
    first = KleeneVerifier().verify(b).first_failure
    if first is None:
        raise ValueError("A confirmed failure is required")
    return first


def _minimize(b: EvidenceBundle, first: Finding) -> EvidenceBundle:
    """Trim a suffix only when the same first counterexample survives independent verification."""
    limit = first.details.get("request_index")
    if first.details.get("task_path") or not limit or limit >= len(b.model_physical):
        return b
    candidate = replace(
        b,
        model_physical=b.model_physical[:limit],
        sdk_requests=[s for s in b.sdk_requests if s.request_index <= limit],
        token_usage=[t for t in b.token_usage if t.request_index <= limit],
        host_outcome=None,
    )
    found = KleeneVerifier().verify(candidate).first_failure
    if found and _location(found) == _location(first):
        return candidate
    return b


def _profile(b: EvidenceBundle) -> dict:
    nodes = list(b.walk())
    return dict(
        children=len(nodes) - 1,
        direct=sum(len(n.direct) for n in nodes),
        commits=sum(len(n.effects) for n in nodes),
        loads=sum(e.phase == "load" for n in nodes for e in n.checkpoints),
        compactions=sum(len(n.compactions) for n in nodes),
        summary_inputs=sum(e.summary_inputs is not None for n in nodes for e in n.compactions),
        providers=sorted({s.provider for n in nodes for s in n.sdk_requests}),
        # Counts are lower bounds on the observed fault boundary, never on model text.
        tool_calls=max(
            (sum(len(m.tool_calls) for m in r.messages) for n in nodes for r in n.model_physical), default=0
        ),
    )


def assert_regression(b: EvidenceBundle, expected: dict, *, original: bool = False) -> None:
    """Assert on current evidence, or assert the location of the captured negative control."""
    report = KleeneVerifier().verify(b)
    if original:
        if not report.first_failure or _location(report.first_failure) != expected["failure"]:
            raise AssertionError("The original counterexample no longer reproduces at the recorded location")
        return
    if report.verdict != "PASS":
        codes = sorted({f.code for f in report.findings})
        raise AssertionError(f"Candidate {report.verdict.value} · {', '.join(codes)}")
    observed = _profile(b)
    for k, required in expected["minimum"].items():
        if k == "providers":
            if not set(required) <= set(observed[k]):
                raise AssertionError("Missing SDK observation for the original provider")
        elif observed[k] < required:
            raise AssertionError(f"Candidate did not exercise the required boundary · {k}")
    if "boundaries" in expected:
        required = {_Boundary(code, (None,) * depth, None, *fields) for code, depth, *fields in expected["boundaries"]}
        missing, _ = _retested(b, required, anonymous=True)
        if missing:
            raise AssertionError(f"Candidate did not exercise the required boundary · {', '.join(sorted(missing))}")
    elif expected["failure"]["code"].startswith("SDK_"):
        # Suites generated before boundary checks required an SDK hook on every branch.
        for n in b.walk():
            indexed = {s.request_index for s in n.sdk_requests if not s.gap}
            if len(indexed) != len(n.model_physical):
                raise AssertionError("Incomplete SDK capture")


# Never interpolate a trace, ID, path, or free text into executable Python.
_TEMPLATE = '''"""Run with pytest. Supply a fresh application trace via KLEENE_CANDIDATE."""

import json
import os
from pathlib import Path

import pytest

from kleene import assert_regression, read_jsonl

HERE = Path(__file__).parent
EXPECTED = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))


def test_recorded_counterexample():
    assert_regression(read_jsonl(HERE / "failure.jsonl"), EXPECTED, original=True)


def test_current_application():
    path = os.environ.get("KLEENE_CANDIDATE")
    if not path:
        if EXPECTED["require_candidate"]:
            pytest.fail("Set KLEENE_CANDIDATE to a fresh trace from the same scenario")
        pytest.skip("Only replayed the counterexample. Set KLEENE_CANDIDATE to test a fresh run.")
    assert_regression(read_jsonl(path), EXPECTED)
'''

_CONTROL = """

def test_known_good_control():
    assert_regression(read_jsonl(HERE / "control.jsonl"), EXPECTED)
"""


def generate_test(
    bundle: EvidenceBundle,
    target: str | Path,
    *,
    control: EvidenceBundle | None = None,
    preview: bool = False,
    require_candidate: bool = False,
) -> dict:
    """Save only relabelled observations. No network, model calls or destructive overwrites."""
    original = _first(bundle)
    reduced = _minimize(bundle, original)
    aliases = _Aliases()
    sanitized = aliases.clean(reduced, False)
    if _evidence(sanitized) != _evidence(reduced):
        raise ValueError("Could not preserve the failure after redaction")
    healthy = aliases.clean(control, False) if control is not None else None
    paths = _failed_paths(reduced, KleeneVerifier().verify(reduced))
    # A successful control may happen to do more work, including redundant fan-out.
    # Only the counterexample establishes the minimum for later runs.
    expected = dict(
        failure=_location(original),
        minimum=_profile(sanitized),
        boundaries=sorted({(p.code, len(p.route), p.stage, p.retry, p.provider, p.turns) for p in paths}),
        require_candidate=bool(require_candidate),
    )
    if healthy is not None:
        if KleeneVerifier().verify(control).verdict != "PASS":
            raise ValueError("Control must pass")
        if _retested(control, paths)[0]:
            raise ValueError("The positive control omits the failed boundary")
        try:
            assert_regression(healthy, expected)
        except AssertionError as exc:
            raise ValueError("The positive control omits the failed boundary") from exc
    contents = {
        "failure.jsonl": "\n".join(iter_jsonl(sanitized)) + "\n",
        "expected.json": json.dumps(expected, indent=2) + "\n",
        "test_kleene_regression.py": _TEMPLATE + (_CONTROL if healthy else ""),
    }
    if healthy:
        contents["control.jsonl"] = "\n".join(iter_jsonl(healthy)) + "\n"
    if not preview:
        dest = Path(target)
        dest.mkdir(parents=True, exist_ok=False)
        for name, text in contents.items():
            with (dest / name).open("x", encoding="utf-8") as fh:
                fh.write(text)
    return dict(
        preview=preview,
        files=list(contents),
        failure=expected["failure"],
        requests_before=len(bundle.model_physical),
        requests_after=len(reduced.model_physical),
    )
