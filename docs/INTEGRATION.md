# Integrating Kleene 0.2

## Pick the evidence you own

| Integration | What it observes | What needs an explicit hook |
| --- | --- | --- |
| DeerFlow extension | Task stores, raw and visible results, submitted requests, child status and returned text | Capture compaction with `observe_compaction`. Instrument the SDK client to inspect serialized tool fields |
| LangGraph | ToolNode invocations, model inputs, responses | Open a child inside a delegating tool and sample checkpoint state on each side of a restore |
| Python `Recorder` | Exactly the events supplied by the application | Call each adapter method at the real event. Use `gap()` for unavailable evidence |
| OpenTelemetry | Summary attributes or an optional, relabeled replay on an existing span | Standard GenAI spans alone may omit a stage. Never synthesize missing tool results |

All traces remain local unless your application chooses to export them. Keep each root execution in its own file. Do not concatenate traces to compare them.

## DeerFlow installation boundaries

In a checkout of [DeerFlow v2.2.0](https://github.com/bytedance/deer-flow/releases/tag/v2.2.0), the harness pins `deerflow-extension-api==0.2.9`. Keep that pin. Use Kleene 0.2 with the matching adapter. The local preview includes an installable source directory with a sibling core wheel inside it. From the DeerFlow root, use an absolute path to the directory.

```sh
uv run --project backend --no-sync deerflow extensions install /absolute/path/deerflow-extension-kleene --yes
uv run --project backend --no-sync deerflow extensions list --json
```

Use only trusted source directories. The manager snapshots the directory, resolves dependencies and updates the host's configuration. A wheel path is not an installable source for this command. The preview supplies its own core, but uv may still need the host's normal dependency index or cache. Use `upgrade` for an existing managed copy.

In the existing `deerflow_extension_kleene:install` entry, replace the empty `config: {}` with the settings below. Keep other plugins in the same list.

```yaml
config:
  trace_path: ./kleene-traces/
  report_language: auto
  observe_subagents: true
  observe_compaction: true
```

Prefer an absolute, writable path seen by the worker. Relative paths use its process directory. If the worker starts in `backend`, run `uv run --directory backend --no-sync python -m deerflow_extension_kleene doctor --config ../config.yaml` from the checkout. READY confirms only local settings. Apply the configuration at the next host startup, run a tool task, then check the new trace with `python -m kleene doctor path/to/run.jsonl --require tools` using the same environment.

On v2.2.0, the Gateway loads `plugins` during application startup. For a standalone client use the [explicit embedded entry](#embedded-client-and-terminal). Both use the same installed observer.

The 0.2.9 lifecycle supplies child identities on task start. Anonymous compaction notices are never charged to the last active task. A matching task-local model input, output and the corresponding before/after state can establish a complete text handoff. When a budget transform has no source digest the report shows `TRANSFORM_SOURCE_UNOBSERVED`. Later mutations of a visible result are checked independently. Task-bound notifications and source digests on newer hosts provide additional evidence.

## A complete handoff without a framework

This runnable example uses controlled values. In an application, obtain the child output at its terminal state and the receipt independently at the parent. A child can have the same tool ID as the parent because the observer has its own request and occurrence counters.

```python
from kleene import Recorder, assistant, tool_message

lead = Recorder("r1", framework="example")
outer = ("c1", "delegate", {"region": "west"})
dispatch = lead.begin(*outer)
worker = lead.delegate("worker-1", call_id="c1", exec_seq=dispatch)

inner = ("c1", "read", {"key": "build"})
seq = worker.begin(*inner)
worker.raw(seq, "ready")
worker.visible(seq, "ready")
worker.request([assistant([inner]), tool_message("c1", "ready")])
worker.finish("completed", output="ready")

lead.raw(dispatch, "Result: ready")
lead.received(dispatch, "completed", output="ready")
lead.visible(dispatch, "Result: ready")
lead.request([assistant([outer]), tool_message("c1", "Result: ready")])
assert lead.verify().verdict == "PASS"
```

Pass `trace_path="runs/"` to the root recorder to stream scoped JSONL. `begin` reserves the sequence before parallel dispatch. `raw` reads the producer's output. `visible` reads the consumer-facing result after middleware. `received` records the extracted payload, excluding the known wrapper. Supply the observed ID and name to `visible` when they are available. `request` returns a one-based index for `sent(index, provider, body)` and `usage(index, inputs, outputs, cached)`.

Only promise equality when the handoff contract forwards that value. If the parent can intentionally summarize or replace an answer and you cannot independently reconstruct the transfer, omit `output`. The result remains inconclusive. A failed task can deliver its failure correctly. For unsuccessful tasks only the terminal status is compared at that boundary.

### LangGraph

Use the [ToolNode wiring](../README.md#record-a-langgraph-run). Inside a delegating tool, call `worker = observer.delegate(task_id, agent="reader")`. Give that worker's own tool and model hooks to the child graph and call `worker.finish("completed", output=final_text)` when it ends. The parent wrapper observes the actual tool result. This convenience path assumes a plain, unchanged child return. For a custom wrapper, use explicit `Recorder.received`. See the [nested StateGraph test](../tests/test_recorder.py).

### What the statuses mean

Call `observer.record_outcome("completed")` only once a root execution has actually completed. The other supported outcomes are `failed` and `aborted`. An in-progress restore with only a historical result cannot prove that a new result never arrived. A completed full-history trace can establish the omission when the values are distinct.

- `internal` covers the child's observed calls, including any explicitly attached descendant evidence.
- `handoff` compares the terminal observation to the parent's return for the same execution. `check` distinguishes a result from status-only verification.
- `CHILD_AMBIGUOUS` leaves ownership unresolved. Never guess by choosing the nearest sibling, the first matching ID or an identical answer.
- A trace can contain 32 levels of delegation below the root. At the next level, the recorder marks `SUBAGENT_UNSUPPORTED` in the last recorded task. The worker can still run and finish independently. The original trace stays readable and reports incomplete coverage.
- Request indices are local to each execution. Within a branch, inspect the first confirmed discrepancy. Concurrent branches have no implied global time order.
- Direct child usage comes from one source per task. Totals can overlap across nested layers. Never add every level of a tree to estimate billing.

## Recovery across processes

Sample the exact logical snapshot before new input, replay or processing. Use the same stream and checkpoint ID for the save and the corresponding restore. A sequence of pending node descriptors may be reordered, but duplicates count. Include an occurrence identifier when jobs have the same name.

```python
from kleene import Recorder, verify_resume

before, after = Recorder("before"), Recorder("after")
before.checkpoint("save", stream="thread", checkpoint_id="p3",
                  messages=["question", "tool call"], pending=["job-7"])
after.checkpoint("load", stream="thread", checkpoint_id="p3",
                 messages=["question", "tool call"], pending=[])
result = verify_resume(before.bundle, after.bundle)
assert result["findings"][0]["code"] == "RESUME_PENDING_DRIFT"
```

For a LangGraph checkpoint, call `observer.snapshot("save", graph.get_state(config))` and `observer.snapshot("load", restored_snapshot, requested_id=selected_id)` on the respective observers. The recorder stores hashes of thread, namespace, messages and pending work. A deliberate fork or a legitimate rewrite with a different physical ID requires an application-supplied logical mapping. Pass `None` when the queue is unknown. Use `[]` only for an observed empty queue.

Run `kleene resume saved.jsonl restored.jsonl`. This command evaluates only the checkpoint boundary and declared commit receipts. It never resumes the agent. A refusal to resume is `RESUME_REJECTED` and stays UNKNOWN. A load viewed without the matching save is also inconclusive. Use `verify` on the executions for tool and model evidence.

Only for a business operation with an explicit once-only contract, record `observer.committed(operation_id, durable_receipt_id, stream=scope)`. Repeat observations of one receipt are harmless. Different durable receipts for the same operation in the same scope produce `DUPLICATE_EFFECT`. Use a committed transaction identifier, never a request or attempt ID. The verifier cannot infer a real commit from an agent's text.

## Context compaction

Record the messages eligible for **this** transformation. Exclude only omissions allowed by the host contract, with the same normalization throughout. Record raw state before and after, before any prompt escaping.

```python
from kleene import Recorder

r = Recorder("run")
r.compact(before=["A", "B", "keep"], sources=["A", "B"], kept=["keep"],
          required=["keep"], summary="short", stored="short", summary_inputs=["B"])
```

This records a dropped source before generation. `summary_inputs` must represent the ordered, independently observed inputs after reassembling any chunks. Omit the field when they cannot be reconstructed. Use `request_index` for the first physical request following a specific transition. The verifier checks content multiplicity and whether two order-preserving streams can consume every occurrence. Reordering without a policy is inconclusive. Set `preserve_order=True` to enforce a known ordering requirement. Very ambiguous sequences can exhaust the bounded order check and remain inconclusive. The verifier still checks tool bindings on later requests. Summary meaning remains outside the contract.

## Verify an installation and reproduce a failure

```sh
kleene doctor
kleene doctor run.jsonl --require tools --require sdk --require handoff
kleene doctor run.jsonl --baseline last-week.jsonl
kleene exercise --seed 17 --rounds 32
kleene exercise run.jsonl --format json
kleene reproduce failed.jsonl --control passing.jsonl --require-candidate -o regression
KLEENE_CANDIDATE=/path/to/fresh.jsonl python -m pytest -q regression
```

`doctor` without a file checks only the local verifier. Add a real trace to check its actual evidence. Required layers include `messages`, `tools`, `sdk`, `children`, `handoff`, `restore`, `compaction`, `summary_inputs` and `usage`. Missing required evidence returns 2. A proven discrepancy takes precedence and returns 1.

`exercise` generates known-good controls, known faults and incomplete observations. With a trace, it alters independent copies of a passing recording. Unsupported perturbations are listed as skipped. The CLI never contacts a tool or model. To test an adapter's capture and replay code, pass a Python callback to `exercise(adapter=...)`. It receives a disposable `Probe` and returns an observed bundle. Run application callbacks only in an isolated test environment. A check passes when the verifier returns the expected verdict and finding code. Probe counts are not production accuracy estimates.

`reproduce` requires a proven failure. It trims trailing requests only if the first counterexample survives, then relabels identifiers and digests. Review the generated event structure before sharing. The generated code contains no trace-derived instructions. One test checks that the recorded fault is still detectable. Another optionally checks a passing control.

The application test needs a **fresh capture from the same scenario**. Without one it skips, or fails with `--require-candidate`. The failed trace sets minimum coverage. Extra delegations in a passing control do not become mandatory. The generated check uses observation stages, delegation depth and, when applicable, the SDK provider and repeated tool turns. Redaction prevents it from verifying the original tool and agent names. Collect the same application scenario before running the generated suite.

## Embedded client and terminal

Run these commands in the DeerFlow backend environment with both matching 0.2 packages installed, one enabled Kleene entry and a writable `trace_path`. The default core installation needs no host dependencies.

```sh
kleene deerflow --print "List the files in this workspace."
kleene deerflow --json "Summarize the project structure."
kleene diagnose ./kleene-traces --latest
```

Use the same interpreter for Python. Each turn creates its own client and binds a fresh observer during graph execution. Pass `thread_id` and client constructor options such as `model_name` as needed. Set `DEER_FLOW_CONFIG_PATH` before startup. Per-call `config_path` would change shared settings and is rejected.

```python
from contextlib import closing
from kleene.deerflow import chat_once, stream_once

answer = chat_once("List the files in this workspace.")
with closing(stream_once("Summarize the project structure.")) as events:
    for event in events:
        print(event.type)
```

Consume streams to exhaustion. Closing early preserves incomplete evidence when available. One-shot traces are written at the end of the call. Normal completion also produces a text report if `report_language` is configured. These snapshots have no native lead-task outcome. Python preserves the host's answer and marks an explicitly flagged final model error fallback as inconclusive unless a discrepancy is proven. Unobserved children or prior turns can leave a gap. Use the Gateway when native task lifecycle coverage is required.

The terminal runs a dedicated worker. Supply the mode first. `--print`, `--json` and `--cli` preserve host stdout and exit status. Use `kleene verify` on the resulting trace to check integrity separately. `--tui` requires the host's optional TUI dependency and writes live traces only. After a turn, use `kleene diagnose` to read its trace. The launcher loads only the named Kleene plugin, while configured tools and ordinary middleware still follow host policy.

## OpenTelemetry

The bridge uses an existing recording span. It never installs a global tracer, sends network traffic itself, or changes the span's status. If your application's exporter transmits that span, the new attributes and any opted-in evidence travel with it.

```python
from kleene import annotate_span, from_spans

# Inside an application-owned recording span
annotate_span(span, observer.bundle)
# To replay a separate, dedicated span, explicitly opt in to evidence
written = annotate_span(evidence_span, observer.bundle, include_evidence=True)
recovered = from_spans(finished_spans, span_id=selected_span_id)
```

Summary-only mode emits the verdict, check scope, counts and first error code. Opt-in evidence uses numbered events with a completeness checksum and relabeled identifiers. Usage and original digests are omitted. Event structure, lengths and equality relationships may still be sensitive. Even when `written` is true, an exporter can drop or shorten events. Check the imported result. Missing, repeated or truncated fragments and ambiguous spans cannot certify a pass. A checksum detects transport damage and does not authenticate the producer.

`kleene otel-import local.json --trace-id ID --span-id ID -o trace.jsonl` reads local JSON, JSON Lines or OTLP JSON. Selectors use the IDs in the input. A normal GenAI trace with only `execute_tool` and `gen_ai.input.messages` lacks independent observations of intermediate processing. The bridge reports partial coverage. No remote collector is required. Treat source spans and local trace files as private.
