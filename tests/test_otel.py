"""Exercise both a real optional SDK and plain JSON without an SDK dependency."""

import json
from pathlib import Path

import pytest

import kleene as k
from kleene.cli import main

D = Path(__file__).parent / "regressions"


class Span:
    def __init__(self):
        self.attributes = {}
        self.events = []

    def set_attribute(self, name, value):
        self.attributes[name] = value

    def add_event(self, name, attributes):
        self.events.append({"name": name, "attributes": attributes})

    def is_recording(self):
        return True


def dump(source, **opts):
    span = Span()
    assert k.annotate_span(span, k.read_jsonl(source), **opts)
    return {"traceId": "abc", "spanId": "def", "attributes": span.attributes, "events": span.events}


@pytest.mark.parametrize(
    "name,verdict",
    [
        ("sdk/df-9546-before.jsonl", "FAIL"),
        ("sdk/df-9546-after.jsonl", "PASS"),
        ("tasks/df-6083-old.jsonl", "FAIL"),
        ("tasks/df-6083-fixed.jsonl", "PASS"),
        ("continuity/df-6918-old.jsonl", "FAIL"),
        ("continuity/df-9314-fixed.jsonl", "PASS"),
    ],
)
def test_reordered_redacted_chunks_roundtrip(name, verdict):
    span = dump(D / name, include_evidence=True, chunk_size=512)
    assert span["attributes"]["kleene.verdict"] == verdict
    assert all(w not in json.dumps(span) for w in ("call_0", "df-9546", "artifact-A", "writer", "child-1", "task-1"))
    span["events"].reverse()
    b = k.from_spans([span])
    assert k.KleeneVerifier().verify(b).verdict == verdict
    old = k.KleeneVerifier().verify(k.read_jsonl(D / name))
    assert [f.code for f in k.KleeneVerifier().verify(b).findings] == [f.code for f in old.findings]


@pytest.mark.parametrize(
    "mode", ["missing", "truncated", "duplicate", "unrelated", "wrong_size", "wrong_verdict", "bad_digest"]
)
def test_collector_loss_or_mixed_evidence_never_silently_passes(mode):
    span = dump(D / "sdk/df-9546-after.jsonl", include_evidence=True, chunk_size=512)
    spans = [span]
    if mode == "missing":
        span["events"].pop()
    if mode == "truncated":
        span["events"][0]["attributes"]["kleene.data"] = "short"
    if mode == "duplicate":
        span["events"].append(span["events"][0])
    if mode == "unrelated":
        spans.append(dict(span, traceId="xyz"))
    if mode == "wrong_size":
        span["attributes"]["kleene.chunks"] = 999999999
    if mode == "wrong_verdict":
        span["attributes"]["kleene.verdict"] = "FAIL"
    if mode == "bad_digest":
        span["attributes"]["kleene.evidence_sha256"] = "0" * 64
    r = k.KleeneVerifier().verify(k.from_spans(spans))
    assert r.verdict == "UNKNOWN" and any(f.code.startswith("OTEL_") for f in r.findings)
    if mode == "unrelated":
        assert k.KleeneVerifier().verify(k.from_spans(spans, trace_id="abc")).verdict == "PASS"


def test_summary_only_cannot_reestablish_pass():
    span = dump(D / "sdk/df-9546-after.jsonl")
    assert span["events"] == []
    assert k.KleeneVerifier().verify(k.from_spans([span])).verdict == "UNKNOWN"
    assert not k.annotate_span(object(), k.EvidenceBundle())


def test_otel_optional_in_memory_sdk_and_otlp_json(tmp_path):
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        with provider.get_tracer("local.test").start_as_current_span("example") as span:
            assert k.annotate_span(span, k.read_jsonl(D / "tasks/df-6083-fixed.jsonl"), include_evidence=True)
        finished = exporter.get_finished_spans()
        assert k.KleeneVerifier().verify(k.from_spans(finished)).verdict == "PASS"
        p = tmp_path / "export.json"
        p.write_text(finished[0].to_json(), encoding="utf-8")
        out = tmp_path / "run.jsonl"
        assert main(["otel-import", str(p), "--output", str(out)]) == 0
        assert k.KleeneVerifier().verify(k.read_jsonl(out)).verdict == "PASS"
        assert main(["otel-import", str(p), "--output", str(out)]) == 2
        pytest.importorskip("opentelemetry.exporter.otlp.proto.common.trace_encoder")
        from google.protobuf.json_format import MessageToDict
        from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

        proto = MessageToDict(encode_spans(finished))
        assert k.KleeneVerifier().verify(k.from_spans(proto)).verdict == "PASS"
    finally:
        provider.shutdown()


def test_standard_otel_only_does_not_fabricate_an_independent_visible_stage():
    spans = [
        dict(
            traceId="one",
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "lookup",
                "gen_ai.tool.call.id": "slot",
                "gen_ai.tool.call.arguments": '{"key":"secret-value"}',
                "gen_ai.tool.call.result": "private-result",
            },
        ),
        dict(
            traceId="one",
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.usage.input_tokens": 45,
                "gen_ai.input.messages": json.dumps(
                    [
                        {
                            "role": "assistant",
                            "parts": [
                                dict(type="tool_call", name="lookup", id="slot", arguments={"key": "secret-value"})
                            ],
                        },
                        {
                            "role": "tool",
                            "parts": [dict(type="tool_call_response", id="slot", response="private-result")],
                        },
                    ]
                ),
            },
        ),
    ]
    b = k.from_spans(spans)
    assert len(b.tool_raw) == len(b.model_physical) == 1
    assert b.token_usage[0].input_tokens == 45
    assert not b.tool_visible
    assert k.KleeneVerifier().verify(b).verdict == "UNKNOWN"
    assert "private-result" not in repr(b) and "secret-value" not in repr(b)


def test_import_reports_invalid_without_echo(tmp_path, capsys):
    x = tmp_path / "bad.json"
    x.write_text('{"secret-customer":', encoding="utf8")
    assert main(["otel-import", str(x)]) == 2
    assert "secret-customer" not in capsys.readouterr().out
