# Investigating a changed run

## Read the verdict in context

**PASS covers only the consistency of observed tool handoffs.** Kleene does not assess tool choice, data accuracy, answer quality or task success. A tool can return a stale value or a legitimate error and the runtime can deliver it faithfully.

In JSON reports, `scope` names the check, SDK coverage and the limits of the verdict. The independent `host_outcome` field carries the host's task status, or null if unreported. A change in that status alone cannot establish an integrity violation.

## Compare execution evidence

```sh
kleene diff before.jsonl after.jsonl --format json
kleene diff before.jsonl after.jsonl --require-sdk
```

Use two independent files for comparable tasks. The first difference compares recorded request positions, starting at one. An extra step can shift later positions. The verifier checks each run separately and reports the first confirmed inconsistency within it.

The JSON field `user_inputs` compares the user-role messages seen at the model interface (`user_input_scope: model_request_user_role`). Middleware can insert reminders with this role. A difference cannot establish that the person changed the prompt. Matching messages cannot prove identical server state, tool availability or model settings.

| Status | Meaning | Exit |
| --- | --- | --- |
| UNCHANGED | No differences in the compared observations | 0 |
| BEHAVIOR_CHANGED | Both runs passed, but actions, results or messages differ | 0 |
| USAGE_CHANGED / COVERAGE_CHANGED | Reported counts or observations differ | 0 |
| HOST_OUTCOME_CHANGED | The host reports different task outcomes and both runs pass consistency checks | 0 |
| NEW_FAILURE | A complete baseline passed and the candidate contains a counterexample | 1 |
| FAILURE_PRESENT | An error is confirmed in the candidate. It may have existed before | 1 |
| NO_LONGER_OBSERVED | The earlier error was absent from this passing candidate | 0 |
| INCONCLUSIVE | Incomplete evidence or a skipped boundary prevents a clean comparison | 2 |

Suppose a serialized tool result changed in transit. A later answer with no tool use can pass on its own. Comparing it against the failed trace is still inconclusive. Reversing the files confirms a failure without proving a regression. If both runs passed, skipping a tool is a behavior change.

Check `coverage_lost` for evidence missing in the candidate and `baseline_missing` for gaps in the earlier run. The comparison looks for the failed boundary, including status fields, retries and returned child results when relevant. It groups child evidence by the path of recorded agent roles. This cannot identify the same business task across runs.

A comparison cannot attribute a change to the upgrade. IDs can be regenerated across runs and parallel tools can finish in a different order. Within a run, missing or conflicting results are still checked against that run's own calls. A failure in the candidate takes priority over unknown baseline coverage.

For a serialization fault, retest the same SDK provider on the affected branch. If the second poll returned a stale result, a single successful poll leaves that failure untested. Switching providers between two passing runs is a behavior change.

The first discrepancy follows framework call order. A batch can contain more than one independently confirmed mismatch. One comparable failure is sufficient to report a regression against a passing baseline. To conclude that earlier failures were no longer observed, the candidate must exercise all affected boundaries.

## Check the last handoff

The normal observation ends at the framework model interface. To inspect **serialized text tool bindings**, attach a request hook to a dedicated client you control. Install the hook last, after any intentional request transformations. It reads an already-buffered body without consuming a stream, inspecting headers or modifying the request. A send proves what was observable at that hook. It cannot prove delivery or interpretation by a remote service.

```python
import httpx
from kleene import LiveAlerts, sdk_request_hook
from kleene.adapters.langgraph import LangGraphKleene

hooks = {"request": [sdk_request_hook("openai-chat", asynchronous=True)]}
client = httpx.AsyncClient(event_hooks=hooks)
# Pass client as the model's own async HTTP client and close it with the application.
observer = LangGraphKleene(trace_path="./traces/", require_sdk=True, alerts=LiveAlerts())
invoke = observer.wrap_model_ainvoke(model)
# Inside the model node, await invoke(messages). Use the same observer for ToolNode.
```

Use `sdk_request_hook(provider)` with a synchronous client. For an existing manual model node, keep the physical request index and register the final response once.

```python
index = observer.observe_model_messages(messages, logical_call=1, attempt=1)
with observer.sdk_scope(index):
    response = model.invoke(messages)
observer.record_response(index, response)
```

The invocation wrappers already perform these steps. Use one method per call. Set `require_sdk=True` or use `--require-sdk` with verify, diagnose or diff to make missing send evidence inconclusive. Multiple sends inside one SDK retry loop are checked individually. Coverage is limited to calls observed by the dedicated client within the current invocation. Background workers that lose the invocation context need explicit instrumentation.

| Provider argument | Accepted projection |
| --- | --- |
| openai-chat | Function tool calls and text tool messages |
| openai-responses | Full input list with function_call and function_call_output |
| anthropic | Messages with tool_use and text tool_result blocks |
| gemini | Native generateContent with functionCall IDs and functionResponse.response.output text |

Only compare equivalent request shapes. Missing IDs, coherent ID remapping without a declared mapping, incomplete histories and unsupported result encodings can give UNKNOWN. If your SDK uses deltas, cached state or a different transport, capture an equivalent complete history before enforcing a full-history check. A missing body cannot count as a verified send. For child scopes and cross-process observations, see [the integration guide](INTEGRATION.md).

For a pre-existing local capture use `kleene sdk-check run.jsonl request.json --provider gemini --request 1`. This command reads the JSON body locally. Its report does not contain the raw body. Keep the original capture private.

## Find expensive repetition

Diagnose and diff include reported token counts. Input includes cache reads. Counts cover only the responses with usable final metadata. A question mark indicates missing evidence. Exact repeats compare the observed message sequence, including tool bindings within one run and caller. Hidden prompts, schemas or server state may still differ. A retry can be a repeat, so the review total counts each physical request once. Look at the largest review candidate first. Legitimate polling and retries do not prove waste.

Use finalized response metadata or a fully aggregated message for streaming. Do not record every chunk as a complete response. Duplicate identical counts are counted once, conflicting counts are excluded. These figures cannot recover unreported usage or internal SDK billing.

## Monitor without interrupting work

```sh
kleene watch run.jsonl --follow --repeat 3 --attempts 3 --input-budget 50000
kleene watch run.jsonl --format json
```

The first command reads an existing append-only file and waits for newline-terminated records. Use Ctrl+C or `--idle-timeout 30` to stop following. The second replays alerts in file order. Use one run and caller per watched file. A reserialized file may group events by type. Watch exits 1 on a confirmed live conflict, 2 on unreadable input and 0 if no live conflict fired. A quiet monitor does not imply a verified run.

For in-process monitoring use `LiveAlerts(repeat=3, attempts=3, input_budget=50000, on_alert=callback)`. The callback receives a local Alert. Keep it short. The default sink is a warning logger. A repeated pattern of one to three identical tool, argument, result and status tuples, an attempt threshold or crossing the input budget is advisory. With observed model boundaries, identical calls in one parallel batch count once per decision. Without model boundaries, only tool-event repetition can be observed. The monitor never retries, cancels or changes a response. Verify the complete trace after the task stops. Live alerts cannot be retracted if conflicting metadata arrives later.

## Interpreting incomplete evidence

An incomplete JSONL tail cannot clear a confirmed contradiction in the readable prefix. The CLI stops at the first malformed record. Use the strict Python reader for complete files. A retry that only omits older, complete turns is inconclusive. Switching a tool from error to success without changing its result is a contradiction when both statuses are known. The same error reported consistently is a valid handoff. A passing result cannot certify that a tool read the correct source.

Under the complete-history contract, a tool result without an owning call or an additional result in a completed batch is a contradiction. Missing observations alone are inconclusive. For a known partial projection, declare `PARTIAL_HISTORY` on the appropriate execution. A missing earlier turn can explain an apparent extra result. An independently comparable, unique call with a conflicting payload still fails even if an adjacent pair is incomplete.

## Share a local reproducer

```sh
kleene export after.jsonl --before before.jsonl --preview
kleene export after.jsonl --before before.jsonl -o case.zip
```

The preview writes no archive. Export reconstructs a trace with per-package aliases and fresh replacement digests. Original free-text gap details and paths are discarded. Counts are omitted unless `--include-usage` is supplied. Use this flag for token regressions. Both sides share one map to preserve equality. Export replays the reconstructed evidence and checks verdicts and confirmed fault locations. Existing outputs are never overwritten. Extract the archive and follow README.md.

This is pseudonymized evidence. Event order, counts, shapes and equality patterns remain visible. Review before sharing. Nothing is uploaded. Exit 0 indicates successful packaging even when the example reproduces a failure.
