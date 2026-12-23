"""Actionable local summaries. Repeated work and declared transforms are informational."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from kleene.continuity import transition_counts
from kleene.language import resolve_language
from kleene.schema import EvidenceBundle, Finding, VerificationReport
from kleene.scope import coverage_line, pass_note
from kleene.tasks import delegation_summary, format_delegation
from kleene.usage import format_usage, usage_summary
from kleene.verifier import KleeneVerifier

# English explanation, next action, Chinese explanation, next action.
_GUIDE = {
    "TRANSFORM_SOURCE_UNOBSERVED": (
        "The host declared a transformation without identifying its source.",
        "Check an independent source digest. The transformed result can still be checked against later requests.",
        "宿主声明已截断或外置结果，但未记录原始内容摘要。",
        "需要独立采集来源摘要。后续仍会核对可见结果与实际请求。",
    ),
    "COMPACTION_ORDER_CHANGED": (
        "Selected and retained messages cannot preserve the earlier order.",
        "Check the retention policy, including intentionally moved context.",
        "压缩来源和保留部分的顺序无法同时与原记录一致。",
        "检查是否有约定的上下文移动规则。",
    ),
    "OTEL_INCOMPLETE": (
        "The telemetry evidence was incomplete or inconsistent.",
        "Check sampling, event limits, selection, and whether evidence export was enabled.",
        "遥测证据不完整或不一致。",
        "检查采样、事件上限、筛选条件和证据导出开关。",
    ),
    "OTEL_AMBIGUOUS": (
        "Several traces or evidence spans matched.",
        "Select one trace and span ID.",
        "匹配到多个轨迹或证据跨度。",
        "请指定一条 trace 和 span ID。",
    ),
    "OTEL_PARTIAL": (
        "Only standard GenAI observations were available.",
        "Capture raw, visible and submitted values independently for full verification.",
        "只有标准 GenAI 观测记录。",
        "分别采集原始返回、可见结果与模型请求以完整核对。",
    ),
    "CHECKPOINT_UNOBSERVED": (
        "The source or load observation is missing or ambiguous.",
        "Compare the save and restore traces using kleene resume.",
        "没有唯一可配对的存档和恢复记录。",
        "用 kleene resume 比对保存与恢复两次采集的轨迹。",
    ),
    "RESUME_HISTORY_DRIFT": (
        "Checkpoint history changed during restore.",
        "Compare the saved and restored message sequence before executing new steps.",
        "恢复后的历史与存档不同。",
        "核对新步骤执行前的消息及顺序。",
    ),
    "RESUME_CHECKPOINT_DRIFT": (
        "A different checkpoint was loaded.",
        "Check the selected checkpoint and thread namespace.",
        "实际加载的检查点与指定检查点不同。",
        "检查选中的存档及线程命名空间。",
    ),
    "RESUME_PENDING_DRIFT": (
        "Pending work changed during restore.",
        "Check pending sends and paused tasks before the first resumed step.",
        "恢复过程中待执行任务发生变化。",
        "在恢复后的第一个步骤前检查待执行列表和暂停任务。",
    ),
    "RESUME_PARTIAL": (
        "The history or pending queue was not captured.",
        "Use an explicit empty list only for a known empty queue.",
        "未采集完整的历史或待办队列。",
        "仅在确认队列为空时显式记录空列表。",
    ),
    "RESUME_REJECTED": (
        "The host refused to restore this checkpoint.",
        "No continuation was verified. Check the host rejection.",
        "宿主拒绝了这次恢复。",
        "没有实际恢复可核对，请检查宿主拒绝原因。",
    ),
    "DUPLICATE_EFFECT": (
        "One once-only operation has distinct commit receipts.",
        "Check idempotency at the destination. Repeated attempts alone do not prove a duplicate.",
        "同一项声明只执行一次的操作出现不同提交回执。",
        "核对目标系统的幂等处理，单凭重试次数无法确认重复提交。",
    ),
    "COMPACTION_PARTITION_DRIFT": (
        "The source and retained partitions do not account for the original messages.",
        "Check omitted or duplicated messages, including those with equal content.",
        "压缩源与保留部分合起来无法还原原消息的数量和内容。",
        "检查遗漏或复制的消息，包括内容相同的消息。",
    ),
    "COMPACTION_COUNT_DRIFT": (
        "Recorded counts conflict with the observed partition.",
        "Check the capture boundary for the compaction event.",
        "压缩声明的数量与实际记录不一致。",
        "核对事件采集位置。",
    ),
    "COMPACTION_REQUIRED_LOST": (
        "Protected messages were not retained.",
        "Inspect the retention rule for required messages.",
        "指定必须保留的消息未出现在保留部分。",
        "检查保留条件和消息来源。",
    ),
    "COMPACTION_SUMMARY_DRIFT": (
        "Stored summary differs from the emitted summary.",
        "Check the raw state write before any prompt formatting.",
        "持久化摘要与压缩生成的摘要不符。",
        "核对写入的原始状态，避免混用格式化后的提示词。",
    ),
    "COMPACTION_INPUT_DRIFT": (
        "Input to the summarizer differs from the selected messages.",
        "Inspect token trimming and chunk order before summarization.",
        "交给摘要模型的输入与选中消息不同。",
        "核对分块顺序和摘要前的长度裁剪。",
    ),
    "COMPACTION_PARTIAL": (
        "Only part of the compaction was observed.",
        "Capture input, retained context and unrendered summary at the same transition.",
        "只观察到部分压缩过程。",
        "在同一次变换中采集原消息、保留上下文及未渲染的摘要。",
    ),
    "COMPACTED_BEFORE_DELIVERY": (
        "Context changed before the first observed result delivery.",
        "Check whether that result was intentionally summarized.",
        "首次核对结果前发生了压缩。",
        "检查该结果是否已按预期进入摘要。",
    ),
    "PENDING_DISPATCH": (
        "An observed dispatch has no unique result.",
        "Check the cancellation or restore boundary.",
        "派发的工具缺少唯一结果。",
        "核对取消或恢复边界。",
    ),
    "DISPATCH_DRIFT": (
        "Tool identity changed during execution.",
        "Compare the dispatch and raw return.",
        "工具身份在执行时改变。",
        "核对派发记录和原始返回。",
    ),
    "DIRECT_UNOBSERVED": (
        "Direct tool delivery cannot be associated with one execution.",
        "Check the final state and direct tool declaration.",
        "直接返回的结果无法关联到唯一执行。",
        "检查最终状态和直接返回声明。",
    ),
    "DIRECT_RESULT_DRIFT": (
        "A direct tool result changed before terminal state.",
        "Check the terminal tool batch before the child returns.",
        "直接返回的工具结果进入最终状态时发生变化。",
        "核对子任务结束前最后一批工具结果。",
    ),
    "CHILD_AMBIGUOUS": (
        "The child and its parent call cannot be associated uniquely.",
        "Check the parent execution number and repeated call IDs.",
        "子任务无法唯一关联到父调用。",
        "检查父执行序号和重复使用的调用 ID。",
    ),
    "CHILD_INCOMPLETE": (
        "The terminal event or matching parent receipt is missing or inconclusive.",
        "Check cancellation, deadlines and delayed returns.",
        "子任务结束事件或对应的父回执不完整。",
        "核对取消、超时及延迟回传记录。",
    ),
    "CHILD_UNOBSERVED": (
        "Only the parent side of a delegation was observed.",
        "Enable lifecycle and tool observations in the child worker.",
        "仅观测到父任务回执。",
        "检查子任务的生命周期与工具观察器是否启用。",
    ),
    "CHILD_OUTPUT_UNOBSERVED": (
        "No comparable independent child output was captured.",
        "Check direct returns, formatting and the final state observer.",
        "缺少可独立比对的子任务输出。",
        "检查直接返回、封装格式和最终状态的采集。",
    ),
    "CHILD_RESULT_DRIFT": (
        "The task return differs from the observed child output.",
        "Check the result selected by the parent before its task wrapper ran.",
        "父任务收到的结果与子任务最终输出不一致。",
        "检查父任务封装结果前是否取错了子执行。",
    ),
    "CHILD_STATUS_DRIFT": (
        "The terminal status changed on return.",
        "Compare the child stop event to the parent receipt.",
        "子任务结束状态在回传时改变。",
        "比对子任务结束事件与父任务回执。",
    ),
    "RETURN_METADATA_DRIFT": (
        "Returned content conflicts with the recorded result digest.",
        "Check the parent result renderer and its metadata.",
        "回传正文与回执声明的结果摘要不一致。",
        "检查父任务的结果封装和元数据。",
    ),
    "UNCONFIRMED_REWRITE": (
        "The request exactly matches a known host preview or argument elision.",
        "Check the context budget policy. The trace cannot prove what applied the rewrite.",
        "请求与宿主的历史预览或参数省略格式完全吻合。",
        "核对上下文预算配置。当前记录无法确认由哪一步改写，不据此判定执行错误。",
    ),
    "PLACEHOLDER_OCCURRENCE_DRIFT": (
        "An earlier call switched between an interruption marker and a result.",
        "Compare the original and replayed turns for this reused ID.",
        "同一历史调用在中断标记和执行结果之间发生了替换。",
        "对照上次请求，核对复用 ID 后的每一轮是否保留了原来的结果位置。",
    ),
    "TOOL_STATUS_DRIFT": (
        "The recorded tool status changed between success and error.",
        "Check the tool status before and after middleware and at model input.",
        "同一次工具调用的成功与错误状态发生了翻转。",
        "核对工具返回、中间件处理后以及提交给模型时的状态。",
    ),
    "SDK_RESULT_STATUS_DRIFT": (
        "Serialization changed the tool result status.",
        "Check the outgoing error flag and its mapping from the tool message.",
        "序列化后工具结果的成功与错误状态发生了翻转。",
        "检查 SDK 发送前的错误标记与工具返回状态的映射。",
    ),
    "SDK_TURN_DRIFT": (
        "The grouping or order of tool turns changed during serialization.",
        "Check the SDK history conversion across assistant turns.",
        "序列化改变了工具调用所在的轮次或轮次顺序。",
        "检查 SDK 转换历史时是否合并或调换了不同轮次的调用。",
    ),
    "SDK_CALL_COUNT_CHANGED": (
        "Serialization added or removed tool bindings.",
        "Compare the adapter output with the final SDK body.",
        "序列化前后的工具配对数量不同。",
        "检查适配器是否在生成最终请求时漏掉或重复添加了工具调用。",
    ),
    "SDK_CALL_DRIFT": (
        "The SDK sent a different tool name or arguments.",
        "Check the serializer's tool and argument mapping.",
        "序列化后工具名称或参数发生了变化。",
        "检查 SDK 转换工具名称和参数的步骤。",
    ),
    "SDK_RESULT_DRIFT": (
        "A serialized result differs from the model input.",
        "Check the SDK's response pairing across turns.",
        "序列化后的工具结果与框架提交的结果不一致。",
        "对照 SDK 发送前的结果，检查复用 ID 时有没有重放旧值。",
    ),
    "SDK_TOOL_RESULT_ID_MISMATCH": (
        "The serialized call and its result have different IDs.",
        "Check fallback ID generation for both sides.",
        "序列化后的调用与结果使用了不同的 ID。",
        "检查缺省 ID 是否只生成一次且两侧共用。",
    ),
    "SDK_INVALID_BINDING": (
        "The outgoing tool history contains a broken pair.",
        "Inspect tool pairing in the serialized body.",
        "序列化请求中出现不完整或重复的工具配对。",
        "核对最终请求中的调用、结果和数量。",
    ),
    "SDK_PARTIAL_HISTORY": (
        "The SDK references server-side history.",
        "Compare against a complete request or obtain the missing state.",
        "SDK 仅发送了增量，服务端还保留着历史。",
        "补齐先前状态或使用完整请求复核。",
    ),
    "SDK_UNSUPPORTED_PAYLOAD": (
        "The serialized request could not be compared.",
        "Check the provider, body format and textual tool fields.",
        "无法完整解析 SDK 请求中的工具配对。",
        "检查供应商类型、请求体格式以及工具结果是否为受支持的文本。",
    ),
    "SDK_AMBIGUOUS_BINDING": (
        "The two layers could not be paired reliably.",
        "Check ID remapping or incomplete calls before comparing.",
        "无法可靠地关联两层调用。",
        "检查 ID 是否被重新映射，以及调用和结果是否齐全。",
    ),
    "SDK_REQUEST_UNBOUND": (
        "The SDK record has no matching request.",
        "Check the one-based request index and selected trace.",
        "找不到对应的框架请求。",
        "检查从 1 开始的请求编号及轨迹文件是否正确。",
    ),
    "SDK_REQUEST_MISSING": (
        "The requested SDK observation was not captured.",
        "Check the HTTP client hook and invocation scope.",
        "要求核对 SDK，但没有采集到这次发送。",
        "检查模型客户端的请求钩子和调用范围。",
    ),
    "REQUEST_TOOL_RESULT_DRIFT": (
        "The request carries a different result from the observed execution.",
        "Compare the tool output with this request. Check history replay and serialization for reused IDs.",
        "请求中的结果和对应执行的输出不一致。",
        "对照工具输出与这次请求，检查重放历史或序列化时是否把相同 ID 的旧结果填进了新一轮。",
    ),
    "ARGS_RESULT_MISMATCH": (
        "This result is attached to a different tool or argument set.",
        "Compare the original call with its request slot, especially after an interrupted turn.",
        "执行时的工具或参数与请求中的调用不一致。",
        "核对这次执行和对应的调用位置。若此前有中断，检查旧调用是否拿走了新结果。",
    ),
    "EXECUTED_CALL_REPLACED_WITH_PLACEHOLDER": (
        "An interruption marker displaced an executed call.",
        "Check interruption repair and call ID reuse across turns.",
        "已执行的调用被标成了中断。",
        "检查中断修复步骤以及跨轮复用的调用 ID。",
    ),
    "ORPHAN_TOOL_RESULT": (
        "A result has no matching call in its assistant turn.",
        "Check whether trimming removed the call but kept its result.",
        "保留了工具结果，却找不到对应的调用。",
        "检查上下文裁剪时有没有把调用和结果拆开。",
    ),
    "DUPLICATE_TOOL_RESULT": (
        "Several results claim one call in the same turn.",
        "Check batched tool returns and parallel siblings for an extra result with this ID.",
        "同一轮有多份结果指向同一个调用。",
        "检查批量返回或并行工具是否多交了一份使用此 ID 的结果。",
    ),
    "TOOL_RESULT_ID_MISMATCH": (
        "The call and result in this turn carry different IDs.",
        "Check fallback ID allocation. Generate an ID once and reuse it for the corresponding result.",
        "这轮唯一的调用和结果使用了不同的 ID。",
        "检查缺省 ID 的生成逻辑，确保调用和对应结果共用同一个 ID。",
    ),
    "RETRY_BINDING_DRIFT": (
        "A retry changed the tool bindings.",
        "Compare this attempt with the first attempt of the same logical request.",
        "重试时工具调用与结果的对应关系发生了变化。",
        "对比本次尝试和同一逻辑请求的首次尝试。",
    ),
    "EXECUTED_RESULT_MISSING_FROM_MODEL_REQUEST": (
        "The execution has no corresponding delivery in the observed requests.",
        "Check message assembly and whether history truncation was recorded.",
        "观察到一次执行，但后续请求缺少与之对应的结果。",
        "检查请求组装，以及有无未记录的裁剪或压缩。",
    ),
    "UNDECLARED_TRANSFORM": (
        "The visible output changed without matching provenance.",
        "Check output middleware and record each intentional transformation with its source digest.",
        "工具输出发生变化，缺少与原始结果匹配的变换记录。",
        "检查输出处理中间件，确认截断或外置时保留了来源摘要。",
    ),
    "TOOL_STAGE_IDENTITY_DRIFT": (
        "The call ID or tool name changed between tool stages.",
        "Compare the return metadata with the original execution.",
        "执行与可见结果之间的调用 ID 或工具名发生变化。",
        "核对工具返回的元数据和原始调用。",
    ),
    "TOOL_RESULT_NAME_MISMATCH": (
        "The result names a different tool than the issuing call.",
        "Check the name and ID on the returned tool message.",
        "结果中的工具名与发起调用的工具名不同。",
        "检查返回消息中的名称和调用 ID。",
    ),
    "HISTORY_WINDOW_CHANGED": (
        "Previously observed tool history is no longer complete.",
        "Check intentional trimming or server-side continuation before treating this as loss.",
        "后续请求不再包含完整的工具历史。",
        "先核对主动裁剪和服务端续接，单凭这条记录不能认定结果丢失。",
    ),
    "COMPACTION_UNSUPPORTED": (
        "The run contains context compaction.",
        "Compare retained messages around compaction. Summary meaning was not verified.",
        "运行中发生了上下文压缩。",
        "检查压缩前后的保留消息。当前无法验证摘要是否保留原意。",
    ),
    "SUBAGENT_UNSUPPORTED": (
        "Child-agent execution is outside this trace.",
        "Check the child run independently before drawing conclusions.",
        "子代理执行不在当前证据范围内。",
        "单独查看子代理的运行记录。",
    ),
    "UNOBSERVED_TOOL_RESULT_IN_REQUEST": (
        "Some tool results have no observed execution in this run.",
        "Check earlier runs or start collection before the first tool executes.",
        "部分结果缺少本次运行中的执行记录。",
        "检查是否从历史恢复，或在第一个工具执行前启用采集。",
    ),
    "UNREADABLE_TRACE": (
        "The trace is unreadable or incomplete.",
        "Check the path and format, then retry after the writer finishes.",
        "轨迹无法读取或记录不完整。",
        "核对路径和格式，等待本次记录写完后重试。",
    ),
    "EMBEDDED_FALLBACK": (
        "The host marked the final reply as a model error fallback.",
        "Check the model provider error before relying on this reply.",
        "宿主标记了最后一条回复来自模型错误回退。",
        "请检查模型服务的错误记录，再使用这条回复。",
    ),
    "EMBEDDED_INCOMPLETE": (
        "The embedded invocation ended before collection completed.",
        "Read the stream to completion and check the host exit status.",
        "嵌入调用结束时尚未完成采集。",
        "请完整读取事件流，并核对宿主退出状态。",
    ),
    "TRACE_IO_ERROR": (
        "Writing trace evidence failed.",
        "Check the trace directory and available space.",
        "记录写入失败，文件证据可能不全。",
        "检查输出目录和可用空间。",
    ),
    "NO_REQUEST_AFTER_EXECUTION": (
        "Collection ended before the next model request.",
        "Check for cancellation or a direct tool return. Delivery cannot be established.",
        "工具执行后未观察到新的模型请求。",
        "检查是否取消了任务或直接返回了工具结果。",
    ),
    "MISSING_OBSERVER_STAGE": (
        "A required observation stage is missing.",
        "Mount raw, visible and model request observers together.",
        "缺少必要的观察点。",
        "检查工具原始结果、可见结果、模型请求三个观察点是否同时启用。",
    ),
    "INCOMPLETE_TOOL_OBSERVATION": (
        "A raw or visible tool result is missing.",
        "Compare the two observation hooks for this execution, including exception paths.",
        "这次执行缺少工具原始结果或处理后的可见结果。",
        "检查这次执行的两个工具观察点，尤其是发生异常时的返回路径。",
    ),
    "NO_MODEL_PHYSICAL_OBSERVED": (
        "No model request was observed.",
        "Check whether the run ended early or the model observer was skipped.",
        "没有采集到模型请求。",
        "确认任务是否提前结束，模型调用前是否经过请求观察点。",
    ),
    "MISSING_TOOL_TERMINATOR": (
        "The tool return contains no result matching its call ID.",
        "Check the returned message list or Command update for the original ID.",
        "工具返回中没有与本次调用 ID 对应的结果。",
        "检查返回的消息列表或 Command 更新里是否保留了原始调用 ID。",
    ),
    "AMBIGUOUS_CALL_ID": (
        "A call ID is missing or shared by parallel calls in this turn.",
        "Assign each simultaneous call a distinct ID and carry it into its result.",
        "本轮调用 ID 缺失，或多个并行调用共用了同一个 ID。",
        "为同轮并行调用分配不同的 ID，并在各自的返回消息中保留它。",
    ),
    "UNVERIFIED_ARGUMENTS": (
        "The original tool arguments could not be compared.",
        "Check raw call parsing and any intentional argument elision.",
        "无法核对工具调用的原始参数。",
        "检查参数解析是否成功，或参数是否因裁剪而省略。",
    ),
    "DUPLICATE_EXECUTION_RECORD": (
        "One stage recorded the same execution number more than once.",
        "Check for duplicate observers or concatenated runs.",
        "同一观察点重复记录了同一个执行编号。",
        "检查观察点是否重复注册，或轨迹是否来自多次运行。",
    ),
    "DUPLICATE_REQUEST_RECORD": (
        "A request attempt appears more than once.",
        "Check the retry counter and whether the same observer is attached twice.",
        "同一次请求尝试出现了多条记录。",
        "核对重试编号和观察点注册次数。",
    ),
    "INVALID_OBSERVATION_BOUNDARY": (
        "The request's completed result count conflicts with the trace.",
        "Check for reordered or truncated trace records.",
        "请求记录的已完成结果数和轨迹不符。",
        "检查轨迹是否被截断或重新排序。",
    ),
    "MISSING_TOOL_RESULT": (
        "A call has no adjacent result.",
        "Check for interruption, ID changes or a response delivered in another turn.",
        "调用后没有观察到对应结果。",
        "检查任务中断、请求序列化时的 ID 变化和跨轮返回。",
    ),
    "UNRECORDED_CALL_SHAPE": (
        "A legacy trace may omit a provider-only call.",
        "Record again with the 0.2 adapter before treating this result as an orphan.",
        "旧版记录可能没有保留原始供应商格式的调用。",
        "使用 0.2 适配器重新采集，确认这条结果是否真的缺少对应调用。",
    ),
    "PARTIAL_HISTORY": (
        "Only a partial request history was available.",
        "Include earlier calls or server acknowledgements.",
        "本次只记录了部分历史。",
        "补充之前的工具调用或服务端已接收的证据。",
    ),
}

_GENERIC_GAP = (
    "The evidence does not establish this binding.",
    "Check observer coverage, execution IDs and whether this trace is complete.",
    "当前证据不足以确定调用与结果的对应关系。",
    "检查观察点是否齐全、执行标识是否正确，以及轨迹是否完整。",
)
_FIELDS = {
    "event_index",
    "task_path",
    "child_task",
    "request_index",
    "logical_call",
    "attempt",
    "message_index",
    "tool_message_index",
    "exec_seq",
    "tool_name",
    "tool_call_id",
    "expected_call_id",
    "stage",
    "provider",
    "send_index",
    "expected_count",
    "delivered_count",
    "occurrence",
    "tool_turn",
    "position",
    "expected_status",
    "delivered_status",
    "compacted_message_count",
    "kept_message_count",
    "expected_sha256",
    "delivered_sha256",
    "expected_args_sha256",
    "actual_exec_args_sha256",
    "raw_sha256",
    "visible_sha256",
    "last_seen_request",
    "before_request_index",
    "after_request_index",
}


def _wording(code: str, zh: bool) -> tuple[str, str]:
    wording = _GUIDE.get(code, _GENERIC_GAP)
    return wording[2:] if zh else wording[:2]


def _example(f: Finding, zh: bool) -> dict[str, Any]:
    reason, action = _wording(f.code, zh)
    return {
        "code": f.code,
        "reason": reason,
        "action": action,
        **{k: v for k, v in f.details.items() if k in _FIELDS and isinstance(v, (str, int))},
    }


def _observations(bundle: EvidenceBundle) -> list[dict[str, Any]]:
    repeated = defaultdict(list)
    for r in bundle.tool_raw:
        repeated[r.run_id, r.caller, r.tool_name, r.args_sha256, r.raw_sha256, r.status].append(r.exec_seq)
    observations = []
    for (_, _, name, _, _, _), group in repeated.items():
        if len(group) >= 3:
            observations.append(
                dict(
                    code="REPEATED_OUTPUT",
                    tool_name=name,
                    count=len(group),
                    first_exec=min(group),
                    last_exec=max(group),
                )
            )
    transforms = Counter((r.tool_name, t.kind) for r in bundle.tool_visible for t in r.transforms)
    for (tool, kind), count in transforms.items():
        observations.append(dict(code="DECLARED_TRANSFORM", tool_name=tool, kind=kind, count=count))
    return observations


def _first_failure(fault: Finding, bundle: EvidenceBundle, zh: bool) -> dict[str, Any]:
    item = _example(fault, zh)
    if "task_path" in item:
        return item
    if fault.code != "REQUEST_TOOL_RESULT_DRIFT" or "exec_seq" not in item:
        return item
    request = bundle.model_physical[item["request_index"] - 1]
    if request.visible_count is None and item["request_index"] < len(bundle.model_physical):
        return item
    delivered = next(m for m in request.messages if m.index == item["tool_message_index"])
    # An equal digest is a pointer for investigation, never proof of origin.
    # Exclude later results, other scopes and ambiguous multiple matches.
    visible = [v for v in bundle.tool_visible if (v.run_id, v.caller) == (request.run_id, request.caller)]
    matches = [
        v.exec_seq
        for v in visible[: request.visible_count]
        if v.exec_seq != item["exec_seq"] and v.visible_sha256 == delivered.content_sha256
    ]
    if len(matches) == 1:
        item["same_output_as_exec_seq"] = matches[0]
    return item


def diagnose(bundle: EvidenceBundle, *, lang: str = "auto") -> dict[str, Any]:
    """Build a compact, JSON-ready diagnosis without original messages or argument values."""
    return summarize(KleeneVerifier().verify(bundle), bundle, lang=lang)


def summarize(report: VerificationReport, bundle: EvidenceBundle, *, lang: str) -> dict[str, Any]:
    lang = resolve_language(lang)
    zh = lang == "zh"
    gaps: dict[str, dict[str, Any]] = {}
    failures = Counter()
    for finding in report.findings:
        if finding.severity == "FAIL":
            failures[finding.code] += 1
        elif finding.code not in gaps:
            gaps[finding.code] = _example(finding, zh)
    first = report.first_failure
    return {
        "framework": bundle.framework,
        "language": lang,
        "verdict": report.verdict.value,
        "scope": report.scope,
        "host_outcome": report.host_outcome,
        "continuity": transition_counts(bundle),
        "children": list(report.children),
        "delegation": delegation_summary(bundle, report.children),
        "stats": report.stats,
        "first_failure": _first_failure(first, bundle, zh) if first else None,
        "failures": dict(failures),
        "coverage": list(gaps.values()),
        "observations": _observations(bundle),
        "usage": usage_summary(bundle),
        "sdk": {
            "sends": len(bundle.sdk_requests),
            "requests_observed": report.sdk_requests_observed,
        },
    }


def _location(f: dict[str, Any], zh: bool) -> str:
    fields = (
        ("event_index", "event #{}", "事件 #{}"),
        ("child_task", "child {}", "子任务 {}"),
        ("request_index", "request #{}", "第 {} 次请求"),
        ("after_request_index", "after request #{}", "第 {} 次请求之后"),
        ("before_request_index", "before request #{}", "第 {} 次请求之前"),
        ("last_seen_request", "previously present in request #{}", "上次见于第 {} 次请求"),
        ("logical_call", "call #{}", "逻辑请求 #{}"),
        ("attempt", "attempt {}", "尝试 #{}"),
        ("provider", "{}", "{}"),
        ("send_index", "SDK send #{}", "SDK 发送 #{}"),
        ("message_index", "message[{}]", "消息[{}]"),
        ("exec_seq", "execution #{}", "执行 #{}"),
        ("tool_name", "{}", "{}"),
        ("expected_call_id", "issued ID {}", "调用 ID {}"),
        (
            "tool_call_id",
            "result ID {}" if "expected_call_id" in f else "ID {}",
            "结果 ID {}" if "expected_call_id" in f else "ID {}",
        ),
        ("occurrence", "occurrence #{}", "同 ID 第 {} 次"),
        ("position", "slot[{}]", "调用位置[{}]"),
        ("tool_turn", "tool turn #{}", "工具轮次 #{}"),
        ("expected_status", "previous status {}", "原状态 {}"),
        ("delivered_status", "delivered status {}", "当前状态 {}"),
        ("compacted_message_count", "{} compacted", "压缩 {} 条"),
        ("kept_message_count", "{} retained", "保留 {} 条"),
    )
    return " · ".join((cn if zh else en).format(f[k]) for k, en, cn in fields if k in f)


def format_verification(report: VerificationReport, *, lang: str = "auto") -> str:
    """Localize the CLI's detailed text while retaining the stable first line and codes."""
    if resolve_language(lang) == "en":
        return report.format_text()
    stats = report.stats
    lines = [
        f"Kleene Verdict: {report.verdict.value}",
        f"已记录 · 原始结果 {stats['tool_raw']} · 可见结果 {stats['tool_visible']} "
        f"· 模型请求 {stats['model_physical']} · 证据缺口 {stats['coverage_gaps']}",
        f"检查发现 {len(report.findings)} 项",
    ]
    lines.append(coverage_line(report.sdk_requests_observed, stats["model_physical"], report.host_outcome, True))
    if report.children:
        from kleene.tasks import format_children

        lines.extend(format_children(report.children, True))
    if report.verdict == "PASS":
        if not stats["tool_raw"]:
            lines.append("没有工具执行可核对。")
        lines.append(pass_note(True))
    for finding in report.findings:
        item = _example(finding, True)
        where = _location(item, True)
        lines.append(f"  - [{finding.severity}] {finding.code} · {item['reason']} {where}".rstrip())
    return "\n".join(lines)


def format_diagnosis(data: dict[str, Any], *, lang: str | None = None) -> str:
    """Render one diagnosis. Show the first confirmed failure separately from gaps."""
    lang = resolve_language(data.get("language", "auto") if lang is None else lang)
    zh = lang == "zh"
    stats = data["stats"]
    tools, reqs = stats["tool_raw"], stats["model_physical"]
    summary = (
        f"已记录 {tools} 次工具执行 · {reqs} 次模型请求"
        if zh
        else f"executions recorded {tools} · model requests {reqs}"
    )
    if data.get("children"):
        summary = ("主任务 · " if zh else "Lead · ") + summary
    lines = [f"{data['verdict']} · {data['framework']} · {summary}"]
    sdk = data.get("sdk", {})
    line = coverage_line(sdk.get("requests_observed", 0), reqs, data.get("host_outcome"), zh)
    if sends := sdk.get("sends"):
        line += f" · {sends} 次发送" if zh else f" · {sends} sends"
    lines.append(line)
    if data.get("children"):
        from kleene.tasks import format_children

        lines.extend(format_children(data["children"], zh))
        lines.extend(format_delegation(data.get("delegation"), zh))
    counts = data.get("continuity", {})
    if counts.get("compactions"):
        n, i = counts["compactions"], counts["summary_inputs_observed"]
        lines.append(
            f"压缩 {n} 次 · 独立采集摘要模型输入 {i}/{n} 次 · 未评估摘要语义"
            if zh
            else f"Compactions {n} · summarizer input observed {i}/{n} · summary meaning not assessed"
        )
    if any(counts.get(k) for k in ("checkpoints", "restores", "rejections", "commits")):
        values = [counts[k] for k in ("checkpoints", "restores", "rejections", "commits")]
        lines.append(
            ("存档 / 恢复 / 拒绝 / 提交 · " if zh else "Saved / restored / rejected / commits · ")
            + " / ".join(map(str, values))
        )
    items = []
    if first := data["first_failure"]:
        items.append(("首次确认的偏差" if zh else "First confirmed discrepancy", first))
    elif data["verdict"] == "PASS" and tools == 0:
        lines.append(
            "请求中未发现工具配对错误，没有工具执行可核对。"
            if zh
            else "No structural issues. No tool executions to compare."
        )
    if data["verdict"] == "PASS":
        lines.append(pass_note(zh))
    items.extend(("证据缺口" if zh else "Coverage gap", f) for f in data["coverage"])
    for title, item in items:
        lines.append(f"{title} · {item['code']}")
        if location := _location(item, zh):
            lines.append(f"  {location}")
        reason, action = _wording(item["code"], zh)
        lines.append(f"  {reason}")
        if "same_output_as_exec_seq" in item:
            seq = item["same_output_as_exec_seq"]
            lines.append(
                f"  本次请求中的内容与执行 #{seq} 的结果摘要相同。"
                if zh
                else f"  The delivered digest matches the result of execution #{seq}."
            )
        if "expected_sha256" in item:
            label = "预期与实际摘要" if zh else "Expected and observed digests"
            lines.append(f"  {label} · {item['expected_sha256']} / {item['delivered_sha256']}")
        lines.append(("  下一步 · " if zh else "  Next · ") + action)
    if sum(data["failures"].values()) > 1:
        counts = ", ".join(f"{code} × {count}" for code, count in data["failures"].items())
        lines.append(("全部偏差 · " if zh else "Findings · ") + counts)
    for observation in data["observations"]:
        n, tool = observation["count"], observation["tool_name"]
        if observation["code"] == "REPEATED_OUTPUT":
            lines.append(
                f"观察 · {tool} 在执行 #{observation['first_exec']} 至 #{observation['last_exec']} 之间有 {n} 次"
                "参数和返回结果相同，可能是正常轮询。"
                if zh
                else f"Note · {tool} had identical arguments and output {n} times. This may be normal polling."
            )
        else:
            kind = observation["kind"]
            if zh:
                kind = {"truncated": "截断", "externalized": "外置"}.get(kind, kind)
            lines.append(
                f"观察 · {tool} 记录了 {n} 次变换（{kind}）。"
                if zh
                else f"Note · {tool} declared {n} transformation(s) ({kind})."
            )
    if "usage" in data:
        lines.extend(format_usage(data["usage"], zh=zh))
    return "\n".join(lines)
