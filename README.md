# Kleene

[中文指南](docs/QUICKSTART.zh-CN.md) · [Run comparison, SDK hooks and alerts](docs/WORKFLOWS.md) · [Delegation, recovery and CI](docs/INTEGRATION.md) · [Reproducible cases](tests/regressions/README.md)

**Kleene checks whether an agent runtime delivered the right result to the right tool call.** It compares the original tool output, the result after middleware and the messages submitted to the model interface. A dedicated SDK hook can also check serialized tool bindings before transport.

## What PASS means

**PASS covers only the consistency of observed tool handoffs.** Kleene does not assess tool choice, data accuracy, answer quality or task success. A tool can return a stale value or a legitimate error and the runtime can deliver it faithfully.

| What happened | How to read the result |
| --- | --- |
| The tool returned a stale `PENDING` value and the request carried that same value | PASS is possible. Check the data source |
| The tool returned `SUCCESS` and an older `PENDING` result silently replaced it | FAIL when the discrepancy is observed |
| A required SDK record is missing or a child execution was unobserved | UNKNOWN unless a violation is proven |

Read the host task outcome and SDK coverage alongside the verdict. A failed task can have a PASS. With zero executions there is no tool output to check. Request structure and explicitly supplied state transitions can still be checked. Use `--require-sdk` to require serialized observations in both lead and child requests.

For example, a build can change from pending to done between two identical polls. An agent can replay the old answer even though every tool name, argument and ID looks right. In the [DeerFlow Gemini regression](https://github.com/bytedance/deer-flow/pull/9546), the diagnosis points to execution #2 and shows that the delivered content matches the digest of execution #1.

## Try a real regression offline

The core uses Python 3.12+ and has no runtime dependencies. From this source checkout, install the local core or use the CLI from the matching wheel.

```sh
python -m pip install .
kleene diagnose tests/regressions/df-9546-before.jsonl
kleene diagnose tests/regressions/df-9546-after.jsonl
```

The first command that diagnoses a trace intentionally exits 1. The second exits 0. The example is a projection of the serialized SDK request captured by a test transport. To compare the framework and SDK separately, use the paired captures below.

```sh
kleene diff tests/regressions/sdk/df-9546-before.jsonl tests/regressions/sdk/df-9546-after.jsonl
kleene diff tests/regressions/usage/df-5195-before.jsonl tests/regressions/usage/df-5195-after.jsonl
```

The first pair isolates a change in SDK serialization. The second shows missing token counts becoming available. Changes in tool choice, response text, count or duration alone never prove a binding error. Each run is checked independently.

## When a child finishes but the parent gets the wrong result

In [DeerFlow #6083](https://github.com/bytedance/deer-flow/pull/6083), a worker ran a direct-return tool. No later model call was expected. The executor selected the worker's earlier introduction instead of the completed output. Replay the return to the parent and compare the fix.

```sh
kleene diagnose tests/regressions/tasks/df-6083-old.jsonl
kleene diff tests/regressions/tasks/df-6083-old.jsonl tests/regressions/tasks/df-6083-fixed.jsonl
kleene doctor tests/regressions/tasks/df-6083-fixed.jsonl --require handoff
```

The first command reports `CHILD_RESULT_DRIFT`. The child execution itself passes. The report separates its internal calls, its final status and the checked handoff. Reused IDs without a unique execution link, missing terminal evidence and unsupported message projections remain inconclusive.

## Commands

| Command | When to use it |
| --- | --- |
| `kleene diagnose ./traces --latest` | Read the most recently modified JSONL file |
| `kleene deerflow --print "List workspace files"` | Run the installed DeerFlow client with the optional Kleene adapter |
| `kleene diagnose ./traces --lang zh` | Check each file separately and put failures first |
| `kleene diagnose run.jsonl --format json` | Get the first contradiction, next action, coverage and observations |
| `kleene verify run.jsonl --format json` | Get all findings, including execution and request locations |
| `kleene inspect run.jsonl` | Inspect mounted stages and digest prefixes |
| `kleene diff old.jsonl new.jsonl` | Compare two verified runs and locate the first observed difference |
| `kleene sdk-check run.jsonl body.json --request 3 --provider openai-chat` | Verify a locally captured SDK request against request #3 |
| `kleene watch run.jsonl --follow --input-budget 50000` | Receive local warnings as complete records arrive |
| `kleene export new.jsonl --before old.jsonl --preview` | Preview a relabeled two-run reproducer |
| `kleene doctor run.jsonl --baseline previous.jsonl --require sdk` | Check the verifier, then the actual observation layers |
| `kleene exercise --rounds 32 --seed 7` | Check generated errors, valid variations and gaps offline |
| `kleene exercise run.jsonl` | Perturb disposable copies of a passing trace |
| `kleene resume saved.jsonl restored.jsonl` | Compare paired checkpoint and commit observations across processes |
| `kleene reproduce failed.jsonl --control passing.jsonl -o regression` | Generate a relabeled pytest counterexample and control |
| `kleene otel-import spans.json --output local.jsonl` | Inspect local OpenTelemetry data or replay embedded evidence |

No network exporter, model or external tool is launched by these commands. A successful `doctor` without a trace covers built-in tests only. A generated suite needs a fresh trace from the same workload to test an application fix. See [integration recipes](docs/INTEGRATION.md).

**FAIL (1)** means there is a counterexample. **UNKNOWN (2)** means coverage is incomplete without a proven violation. **PASS (0)** means the required observations are present and the checked rules hold. A directory gets the strongest verdict in that order. An empty selection is inconclusive. An unreadable tail cannot clear an earlier contradiction. Inspect operates on structure only.

Truncation, externalization and three or more executions with identical tool, arguments, result and status are reported separately. Repeated polling can be intentional. Kleene makes no cost estimate.

### Report language

`diagnose` and the text form of `verify` default to `--lang auto`. Use `--lang en` or `--lang zh` to force English or Simplified Chinese. The Python helper `diagnose(bundle)` uses the same default and returns the resolved `language`. `format_diagnosis(summary)` preserves it when the summary is moved to another machine. Verification JSON, finding codes and exit codes are independent of language.

Auto checks the report host's named time zone, honoring `TZ` first. Recognized Chinese and English zones such as Asia/Shanghai and America/New_York have local defaults. Multilingual and unrecognized zones, UTC and ambiguous abbreviations use the host language preference. English is the fallback. A container may have different settings from your desktop. No network lookup is involved, and zone names are not added to the trace.

## Record a LangGraph run

Install `python -m pip install ".[langgraph]"` from this checkout. Create one observer per execution. Wire both tool hooks and observe the actual messages immediately before invoking the model.

```python
from kleene import LiveAlerts, diagnose, format_diagnosis
from kleene.adapters.langgraph import LangGraphKleene
from langgraph.prebuilt import ToolNode

observer = LangGraphKleene(run_id="build-42", trace_path="./traces/", alerts=LiveAlerts(input_budget=50000))
node = ToolNode(
    tools,
    wrap_tool_call=observer.make_wrap_tool_call(),
    awrap_tool_call=observer.make_awrap_tool_call(),
)

invoke = observer.wrap_model_invoke(model)

def call_model(state):
    return {"messages": [invoke(state["messages"])]}

# After invoking the graph that uses node and call_model
print(format_diagnosis(diagnose(observer.bundle)))
```

See the [runnable StateGraph example](tests/test_langgraph_occurrences.py) for the complete setup. Pass the same `logical_call` and a distinct `attempt` on retries. Supply a directory or a new file for each run. Reusing a filename creates a unique sibling, available as `observer.trace_path`. An I/O failure keeps in-memory observations and marks the gap. A partial file cannot witness events that were never written.

For [DeerFlow](https://github.com/deer-flow/deerflow-extension-kleene), install both 0.2 packages in the backend environment. Keep the host's extension API pin. The adapter supports API 0.2.9 (DeerFlow v2.2.0) through versions below 0.3. Enable the plugin and set `trace_path` and `report_language: auto` in its configuration.

Use `from kleene.deerflow import chat_once, stream_once` in an embedded application. The terminal entry supports `--print`, `--json`, `--cli` and `--tui`. The original client and terminal commands are unchanged. [Setup, completion and coverage](docs/INTEGRATION.md#embedded-client-and-terminal).

Existing 0.1 JSONL traces can be inspected directly. Use a 0.2 reader for traces containing scoped child events, checkpoints, compaction, SDK or usage records. Older readers may reject new records or be unaware of child scopes. Use `python -m kleene` when the shell's `kleene` points to another interpreter.

## What is being checked

- Each assistant turn owns its adjacent tool results. Parallel results may arrive in either order. Reused IDs in later turns consume distinct executions in launch order within the same run and caller.
- A result must agree on ID, tool, argument digest and visible content. A changed result needs a matching transform record. A provenance declaration cannot prove semantic equivalence.
- Interrupted placeholders must not displace completed executions. Results absent from every eligible request are checked separately from history that disappears after a successful delivery.
- Retries must preserve tool bindings. Request numbers start at one in capture order. Message indices start at zero. A logical request can have several physical attempts.

The default contract assumes complete, ordered request snapshots. If your integration only sends deltas, record `observer.record_coverage_gap("PARTIAL_HISTORY", "Server retains earlier turns")`. Compaction and child execution without full evidence are also inconclusive unless another check proves a contradiction. A verdict does not establish model comprehension, tool truthfulness or server receipt.

## Trace and privacy

The additive `kleene.v1` field `visible_count` counts completed visible observations for this run and caller at request capture. Older snapshots lack this timing evidence. They can still be checked for structural errors and ordered occurrence mismatches under the full-history contract. A historical trace cannot reconstruct omitted provider fields or missing events.

Default adapters store digests instead of prompt, argument and output text. Tool names, IDs, transform metadata and caller-supplied gap details remain visible. Use opaque IDs, avoid private text in custom metadata and manage local retention. No model or telemetry service is required by the verifier.

## Development

```sh
python -m pip install ".[langgraph,dev]"
python -m pytest
ruff check src tests
ruff format --check src tests
```

The historical snapshots run offline. Rebuilding them against the originating projects is optional. See [evidence and controls](tests/regressions/README.md).
