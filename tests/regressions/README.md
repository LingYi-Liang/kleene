# Where these regressions came from

Run `kleene diagnose tests/regressions` from the checkout. The ten top-level files deliberately include five failures and five controls. The expected directory exit code is 1. `python -m pytest tests/test_history.py` asserts the outcomes without importing any framework. The `sdk`, `usage`, `tasks` and `continuity` directories are separate groups.

## Unmatched tool results

[EwertonLealBR reported in Kleene #1](https://github.com/LingYi-Liang/kleene/pull/1) that two calls A and B followed by results B, C, A could pass on 0.1. [The pairing regression](../test_release_pairs.py) enumerates 119 small histories. B, A is a valid parallel completion order. In a complete request, C is an orphan. In a partial capture, its call may have been omitted and the result alone is inconclusive. An independently observed change to a uniquely bound result still fails.

## Delegation and durable state

These compact records are projections of real framework paths with controlled inputs. They are not production customer transcripts. A historical bug case and an injected mutation are counted separately.

| Upstream case | What is observed | Expected |
| --- | --- | --- |
| [DeerFlow #6083](https://github.com/bytedance/deer-flow/pull/6083) | Two direct-return tools complete in reverse order. The old selector returns an assistant introduction. The corrected selector returns both outputs in call order | `CHILD_RESULT_DRIFT` then PASS |
| [DeerFlow #7441](https://github.com/bytedance/deer-flow/pull/7441) | A historical delta checkpoint still has a pending tool. A state-only rewrite changes the next node to the model. The fixed worker refuses that operation | `RESUME_PENDING_DRIFT` then `RESUME_REJECTED` (UNKNOWN) |
| [DeerFlow #6918](https://github.com/bytedance/deer-flow/pull/6918) | The old summarizer presents only two of eight marked inputs to its model. The fixed fold covers all eight in four calls | `COMPACTION_INPUT_DRIFT` then PASS |
| [DeerFlow #9314](https://github.com/bytedance/deer-flow/pull/9314) | A caller message named `todo_reminder` is omitted before partitioning. The control retains that message | Partition and required-context failures then PASS |
| [Deep Agents #8328](https://github.com/langchain-ai/deepagents/issues/8328) | With an empty final reply, the original selector walks back to an earlier introduction. A terminal-only adapter requires the last reply verbatim. Without an explicit policy the same transfer is inconclusive | Strict FAIL, nonempty control PASS, unspecified UNKNOWN |

The four recovery files are pairs. Each contains only its own boundary observation. Use `kleene resume tests/regressions/continuity/df-7441-old-save.jsonl tests/regressions/continuity/df-7441-old-restore.jsonl`. Replace both occurrences of `old` with `fixed` for the refused operation. A refusal does not demonstrate a successful recovery.

### Rebuild the additional cases

Use a disposable, trusted local environment. The common host was [DeerFlow 64c63b17](https://github.com/bytedance/deer-flow/commit/64c63b17dd4e060f3cb8dbc69d5476f9439329d1) with extension API 0.2.16, Python 3.12.14, LangGraph 1.2.14, langgraph-sdk 0.4.10 and langchain-core 1.4.9. The recorders check the pinned Git blobs before loading any historical source. They run selected functions or modules against shared dependencies, not complete historical installations.

For each DeerFlow row below, place the specified files under `sources/` with names `<number>-fixed-<basename>` from the named commit and `<number>-old-<basename>` from its first parent. Preserve original bytes. All paths are under `backend/packages/harness/deerflow/`.

| Number | Commit | File |
| --- | --- | --- |
| 6083 | `4d5607229ef1ebe8a66c9b9644b91da9082c3221` | `subagents/executor.py` |
| 7441 | `ccb5fbfa8c0c47247d8ecca1c87a5b15a80bb099` | `runtime/runs/worker.py` |
| 6918 | `2464566942ace4ffe71d347fde3dd9868e2ecd5d` | `agents/middlewares/summarization_middleware.py` |
| 9314 | `4e1441fe3710c8380d804cb9dddfb5e872f3bd65` | `agents/middlewares/summarization_middleware.py` and `agents/middlewares/todo_middleware.py` |

Run [record_boundaries.py](record_boundaries.py) with the sources directory and a fresh output directory. It uses a real in-memory checkpointer, a fake model, a deterministic character counter and synthetic records. The input check for #6918 uses complete, unique markers. It does not generalize that procedure to arbitrary documents or assess summary quality. The direct-return recorder lives with the DeerFlow adapter and requires its tests. For Deep Agents use the [pinned subagents.py](https://github.com/langchain-ai/deepagents/blob/019342e835/libs/deepagents/deepagents/middleware/subagents.py) with [record_deepagents.py](record_deepagents.py). This is a controlled comparison on one version, without an upstream fix claim.

```sh
python tests/regressions/record_boundaries.py sources recorded/continuity
python ../deerflow-extension-kleene/tests/record_direct.py sources recorded/tasks
python tests/regressions/record_deepagents.py sources/subagents.py recorded/tasks
```

### Two-stage and accounting regressions

The two `usage/df-220-gateway-*` files are redacted observations of a local [DeerFlow v2.2.0](https://github.com/bytedance/deer-flow/releases/tag/v2.2.0) Gateway task. Both runs used the native worker, SQLite, a deterministic build-status tool, Qwen2.5 7B Instruct Q4_K_M and Ollama 0.40.25 on CPU. No tool result was altered. The task asked for one status lookup. With a 4,096-token context, server logs showed input truncation to 2,050 tokens. After the status lookup the agent listed uploaded files four times and the host stopped the loop. With a 16,384-token context, the model returned the status after one tool call. This is a single local comparison. The trace alone cannot establish truncation, causality or task success.

Both traces preserve observed handoffs, including one retry on the loop path. The host marked both runs completed. `kleene watch tests/regressions/usage/df-220-gateway-loop.jsonl` warns at the third repetition, without treating a possible poll as a delivery error. To make a similar capture use a fresh Gateway with a local tool and model, enable collection, run the task once at each context setting and export the pair with `--include-usage`. Model choices and counts can vary. The redacted replay in `test_usage.py` is deterministic.

Both tasks started with the same user message. In the loop trace, the fifth request contains an additional user-role message. Its digest before redaction matched the warning added by [DeerFlow's loop middleware](https://github.com/bytedance/deer-flow/blob/v2.2.0/backend/packages/harness/deerflow/agents/middlewares/loop_detection_middleware.py). The comparison labels the difference at the model boundary.

The four `sdk/` files capture both the model input and the outbound tool fields for #9546 and #8829. These are two additional views of the same defects. The old Gemini adapter passes at the framework boundary and fails after serialization. The missing-ID ADK case is undecidable until the inconsistent generated IDs appear in the request. Use `--sdk` on the respective recorder to rebuild these pairs.

The `usage/` files cover [DeerFlow #5192](https://github.com/bytedance/deer-flow/issues/5192) and its [fix #5195](https://github.com/bytedance/deer-flow/pull/5195). Run `python tests/regressions/record_usage.py /path/to/deer-flow ./recorded/usage`. The recorder loads the original MindIE modules at 3c36217a and 27b2b676, checking both Git blob IDs. Only generation is stubbed. The same response with 100 input and 20 output tokens is split into three chunks. The real LangChain aggregation loses usage on the old path and preserves it once on the fixed path. Both traces pass tool integrity checks. The difference is USAGE_CHANGED.

The batch test in `test_live.py` models the legitimate repeated-operation pattern in [DeerFlow #2511](https://github.com/bytedance/deer-flow/issues/2511) with synthetic documents. It does not run the reporter's workload.

| Upstream evidence | Failing sample | Control | Boundary |
| --- | --- | --- | --- |
| [DeerFlow #9261](https://github.com/bytedance/deer-flow/pull/9261) | `df-9261-before` · a result went to a previously interrupted call | `df-9261-after` | Output of the original dangling-call repair |
| [DeerFlow #9569](https://github.com/bytedance/deer-flow/pull/9569) | `df-9569-before` · trimming left a tool message on its own | `df-9569-after` | Actual output of the context trimmer with a raw provider call |
| [DeerFlow #9546](https://github.com/bytedance/deer-flow/pull/9546) | `df-9546-before` · second poll replayed the first result | `df-9546-after` | Native Gemini request body at a local HTTPX test transport |
| [LangGraph #7989](https://github.com/langchain-ai/langgraph/issues/7989) | `langgraph-7989-extra` · one tool emitted an extra result for its sibling | `langgraph-7989-normal` | Real ToolNode and StateGraph, with and without an extra message |
| [Google ADK #8829](https://github.com/google/adk-python/issues/8829) | `adk-8829-fallback` · generated call and output IDs differed | `adk-8829-explicit` | OpenAI Responses request body with supplied or absent IDs |

The three DeerFlow pairs use the source of the changed module from a merged commit and its immediate parent, loaded in the same test host. The two other pairs vary the inputs on one version. Neither is evidence that the upstream report has been fixed. Tools and business data are synthetic. No live model, billing, server state or incident frequency is involved.

## Rebuilding the examples

Runtime versions used for capture are listed below. Use an existing compatible test environment for each host. The optional recorders write to a separate output directory. The normal suite only needs the recorded files.

**DeerFlow.** Use a trusted local source checkout containing the six Git objects in [record_deerflow.py](record_deerflow.py). The recorder executes only the selected module versions. The remaining imports use the common host at [18113de7](https://github.com/bytedance/deer-flow/commit/18113de7ae1eb4246291ce836448dfd15914d8d7), with its harness and extension API 0.2.16 on the import path. Original capture used Kleene 0.1.0 and the merged [extension #2](https://github.com/deer-flow/deerflow-extension-kleene/pull/2), Python 3.12.14, LangChain 1.3.14, langchain-core 1.4.9, langchain-google-genai 4.2.2, google-genai 1.73.1 and HTTPX 0.28.1. Re-recording with the 0.2 adapters adds the optional visible-count field.

```sh
python tests/regressions/record_deerflow.py /path/to/deer-flow ./recorded/deerflow
```

The interruption case opts into the historical error-marker convention. The trimmer uses a deterministic length counter. For Gemini, the capture code projects only the issued calls and text results from the outgoing JSON back to messages. This demonstrates the need for an observation after serialization. The default DeerFlow extension cannot capture this wire-level fault on its own.

**LangGraph.** Python 3.12.14, LangGraph 1.2.9, langgraph-prebuilt 1.1.0 and langchain-core 1.4.9. Run `python -m pytest tests/test_langgraph_occurrences.py -k 7989` to produce a fresh `parallel.jsonl` in each pytest temporary directory. The tools reproduce the reported sibling pattern with short names. Parallel completion order may vary. The live extra-result test is specific to the observed prebuilt version. Frozen replay remains independent of any host fixes. The separate two-poll test swaps values deliberately and is excluded from the five historical incidents.

**Google ADK.** Run [record_adk.py](record_adk.py) with the local integration source corresponding to [f78149a](https://github.com/google/adk-python/blob/f78149a97e109e9c947ade06e3a9ab8a45385e0e/src/google/adk/integrations/openai/_openai_responses_llm.py), ADK 2.12.0, google-genai 2.31.0, OpenAI Python 2.54.0 and HTTPX 0.28.1. These versions differ from the issue reporter's. The mock transport captures the real request constructed by that local combination.

```sh
python tests/regressions/record_adk.py ./recorded/adk
```

With absent IDs, a structural contradiction is observable at the request boundary alone. For the explicit-ID control, the synthetic input supplies execution evidence as well. The regression also removes this extra evidence to check that a consistent request alone returns UNKNOWN. This projection is a test fixture, not an installed ADK adapter.
