# Kleene 0.2 中文使用指南

[真实案例与来源](../tests/regressions/README.md)

## PASS 能说明什么

Kleene 核对工具实际返回了什么、框架把结果交给了哪次调用，以及可选的 SDK 序列化过程。**PASS 只表示已观测的工具交接符合一致性规则。** 工具选择、业务数据真伪、回答正确性和任务成败需要分别判断。

| 例子 | 如何判断 |
| --- | --- |
| 构建已经成功，工具仍返回旧值 PENDING，框架原样交付 | 交接可以 PASS。先查数据源或缓存 |
| 工具返回 SUCCESS，框架却把上一轮的 PENDING 交给模型 | 有明确错配证据时 FAIL |
| 要求检查 SDK 但没有采到发送记录，或缺少子代理内部证据 | 没有其他确证错误时 UNKNOWN |

报告单列宿主状态与 SDK 采集范围。即使任务失败，正确传递的错误结果也可以通过交接检查。没有工具执行时可检查请求结构和显式提供的状态变化，无法核对工具输出。

## 回放故障

如果 Agent 查到过新结果，最终回答却仍然使用旧值，先看执行和请求之间有没有可观察的偏差。下面两份样本保留了同一故障修复前后的关键字段。

```powershell
kleene diagnose tests/regressions/df-9546-before.jsonl
kleene diagnose tests/regressions/df-9546-after.jsonl
```

第一份样本预期退出 1。两次查询使用相同 ID、工具和参数。执行 #2 的结果已经改变，但请求携带的摘要仍与执行 #1 一致。第二份样本预期退出 0。这里核对的是离线捕获的 SDK 请求。通常安装的观察器只能看到框架交给模型接口的消息。

## 从哪一步开始排查

`diagnose` 和 `verify` 的文本输出默认使用 `--lang auto`。可加 `--lang zh` 固定简体中文，或加 `--lang en` 固定英文。`verify --format json`、错误码与退出码不随语言变化。

自动模式先读取生成报告的主机时区，优先采用环境变量 `TZ` 指定的时区。上海、纽约等已识别的时区分别使用中文和英文。新加坡等多语言地区、UTC 或无法明确判断的时区会参考系统语言。无法识别时使用英文。运行在容器或远程服务器上时，主机设置可能与阅读报告的电脑不同。

| 想查什么 | 命令 |
| --- | --- |
| 最近修改的轨迹 | `kleene diagnose ./traces --latest --lang zh` |
| 整个目录，用故障优先排序 | `kleene diagnose ./traces --lang zh` |
| 第一处偏差和建议，供程序读取 | `kleene diagnose run.jsonl --lang zh --format json` |
| 逐项核对每个观察点 | `kleene verify run.jsonl --format json` |
| 查看工具 ID 和内容摘要前缀 | `kleene inspect run.jsonl` |

请求编号从 1 开始，按采集顺序计数。消息下标从 0 开始。同一逻辑请求可能因为重试产生多次实际请求。先核对报告中首次确认的偏差，再看证据缺口。最早能看到的偏差不一定是根因。

- **FAIL，退出 1**。有证据表明至少一项规则被违反。即使同时缺少部分观察点，已确认的偏差仍然成立。
- **UNKNOWN，退出 2**。缺少判断依据，例如仅观察到恢复后的历史、请求经过压缩或轨迹尚未写完。先补齐证据，再判断是否有故障。
- **PASS，退出 0**。所查的调用与结果符合约定。模型是否理解这些内容和任务本身是否成功需要另外确认。

同一目录内每份 JSONL 都独立验证。任何文件出现 FAIL，批量命令就返回 1。没有 FAIL 但有 UNKNOWN 时返回 2。最新文件仍可能在写入，重要结论请在任务结束后复查。

## 核对子任务结果

在 DeerFlow 中，普通 `task` 委派默认分别记录子执行和父回执。报告列出每个子任务的宿主状态、内部交接、结果或状态回传、输入与输出 Token。一次交接出错时，即使另一支缺少记录，总体也会报告已确认的错误。不同分支的请求编号各自从 1 开始。

- 子任务正常结束，内部通过，结果交接失败时，先排查选取最终回复的逻辑和父任务封装。
- 工具直接返回完整产物后，模型不一定还要发起下一次请求。先确认有直接返回声明和最终状态。
- 子任务失败且错误状态原样返回时，状态交接可以通过。未取得结果的超时、无法区分的重复调用 ID 和未观测的子任务不能据此判为正常。
- 使用 `Recorder` 或 LangGraph 时，每份轨迹最多记录根任务以下 32 层委派。更深的任务仍可执行和结束，原轨迹会保留并标记 `SUBAGENT_UNSUPPORTED`。已有部分子任务记录时，`doctor` 会把子任务覆盖标为 `partial`。
- 父回执中的累计用量和子请求的用量只选一份。冲突值单列，缺失不当成 0。跨轮出现相同参数的委派只提示复查，不代表这些调用多余。

```powershell
kleene diagnose tests/regressions/tasks/df-6083-old.jsonl --lang zh
kleene diff tests/regressions/tasks/df-6083-old.jsonl tests/regressions/tasks/df-6083-fixed.jsonl --lang zh
kleene doctor tests/regressions/tasks/df-6083-fixed.jsonl --require children --require handoff
```

第一份样本中，子任务实际完成了直接返回的工具调用，父任务却拿到了介绍语。修复后两份工具结果按调用顺序交付。

## 恢复和上下文压缩

```powershell
kleene resume tests/regressions/continuity/df-7441-old-save.jsonl tests/regressions/continuity/df-7441-old-restore.jsonl
kleene diagnose tests/regressions/continuity/df-6918-old.jsonl
kleene diagnose tests/regressions/continuity/df-9314-fixed.jsonl
```

`resume` 只比较存档与恢复边界，不会启动或修改任务。需要在持久化时和恢复新工作前分别记录同一流、同一逻辑存档的消息与待办。队列可以重排，不能丢失或多出任务。宿主拒绝恢复时显示 `RESUME_REJECTED`，没有成功恢复可验证。仅对业务明确规定只提交一次的操作提供稳定标识和真实提交回执，重试次数不能证明重复提交。

DeerFlow 配置 `observe_compaction: true` 后会额外读取压缩前后状态，核对来源、保留部分和未渲染的摘要。这会增加图执行步骤。如需严格核对摘要模型收到的文本，可设置 `require_summary_inputs: true`。分块、脱敏处理或多次生成使输入无法唯一关联时会提示缺口。消息交接一致不能证明摘要没有遗漏语义。

使用 Python 直接记录压缩事件时，Kleene 会核对每条消息出现的次数和相对顺序。未声明保序规则时，顺序变化会给出 UNKNOWN。若应用承诺保序，可在 `compact` 中设置 `preserve_order=True`，出现可证明的重排时判 FAIL。

## 自检、故障注入与 pytest

```powershell
kleene doctor
kleene doctor run.jsonl --baseline previous.jsonl --require sdk
kleene exercise --rounds 32 --seed 7
kleene exercise tests/regressions/sdk/df-9546-after.jsonl
kleene reproduce tests/regressions/sdk/df-9546-before.jsonl --control tests/regressions/sdk/df-9546-after.jsonl --require-candidate -o regression
$env:KLEENE_CANDIDATE = (Resolve-Path "tests/regressions/sdk/df-9546-after.jsonl").Path
python -m pytest -q regression
```

无轨迹的 `doctor` 只检查验证器内置对照。传入轨迹后可分别要求 `tools`、`messages`、`sdk`、`children`、`handoff`、`restore`、`compaction`、`summary_inputs` 和 `usage`。减少采集不能证明修复。离线注入只操作副本，不会执行工具、访问模型或改写原始轨迹。

生成测试时会尝试去除与首个故障无关的后续请求，并替换业务标识和摘要。示例使用已知正常样本演示验收。正式 CI 请让待测应用运行同一用例，设置 `KLEENE_CANDIDATE` 指向新产生的轨迹。未提供时，候选测试默认跳过，指定 `--require-candidate` 则失败。回放原始反例能验证检测能力，无法单独证明应用已经修复。

故障样本决定最低采集要求。正常对照中多做的委派不会变成硬性要求。脱敏后的测试会核对故障环节和委派层级，无法确认原始工具名和代理名是否相同。

## OpenTelemetry 与自定义框架

`kleene otel-import spans.json --trace-id ID --span-id ID -o local.jsonl` 可读取本地 OTLP JSON 或 Python SDK 导出的 JSON。常规 GenAI 跨度不保证有独立的原始返回和中间件观察点，未能完整验证时返回 UNKNOWN。应用可对自己的跨度调用 `annotate_span`，默认只写结论和计数。显式开启 `include_evidence=True` 才附带替换标识后的回放事件。应用原有导出器可能会把这些内容发送到外部，请先审查事件结构。

自有框架可以接入 `Recorder`。每次派发先分配执行序号，分别记录工具原始返回、中间件处理结果和实际模型请求。子任务输出和父回执应在两处独立采集。详见[Python 接入示例](INTEGRATION.md)。

## 对比两次运行

```powershell
kleene diff tests/regressions/sdk/df-9546-before.jsonl tests/regressions/sdk/df-9546-after.jsonl
kleene diff tests/regressions/usage/df-5195-before.jsonl tests/regressions/usage/df-5195-after.jsonl
```

第一组在 SDK 序列化后才出现新旧结果错配。第二组只有用量信息从缺失变成可用，执行检查均通过。

比较时先分别验证两个文件，再按请求采集顺序找第一次不同。更换工具、调整参数、改变回答、增加步骤或并行返回顺序变化都不能独自证明执行出错。新增一步会让后续序号整体移动。若用户输入不同，请先确认两次任务能否比较。即使出现新故障，也需要其他证据才能归因于升级。

| 结果 | 如何理解 |
| --- | --- |
| UNCHANGED / BEHAVIOR_CHANGED | 没有可见变化，或行为有变化但两侧都通过 |
| USAGE_CHANGED / COVERAGE_CHANGED | 计数或观测范围变化 |
| HOST_OUTCOME_CHANGED | 宿主报告的任务状态不同，两次交接检查均通过 |
| NEW_FAILURE / FAILURE_PRESENT | 后一次有明确错误。前者有通过的可比基线，后者不能断言是新增 |
| NO_LONGER_OBSERVED | 后一次未观察到先前的错误，不保证其他场景也已解决 |
| INCONCLUSIVE | 证据不足，或没有重测先前出错的环节，无法确认修复 |

例如，上次 SDK 发错了工具结果，本次模型直接回答。即使本次检查通过，也没有再验证这次工具交接。对比会返回 `INCONCLUSIVE`。交换文件顺序会得到 `FAILURE_PRESENT`，只能确认当前错误。两次交接都正常时，少调用一次工具仍然只是行为变化。

JSON 中的 `coverage_lost` 说明后一次缺少哪些必要的观测，`baseline_missing` 说明基线缺少哪些观测。多代理按委派层级和记录的代理角色检查覆盖，同一角色的不同运行不保证执行了同一业务任务。

`user_inputs` 比较发给模型的用户角色消息。框架也会使用这个角色追加提示。例如下面的 Gateway 循环样本和正常样本收到了相同的原始提问，前者在第 5 次请求中多了一条宿主的循环警告。看到消息有差异时，请先核对原始提问。

## 核对最终请求

### 正常交接也可能伴随重复调用

以下脱敏案例来自 DeerFlow v2.2.0 Gateway 与本地 Qwen。一次运行中，同一个工具连续四轮返回相同内容。另一份只查了一次构建状态。两次交接均通过，前一次触发重复提醒。模型服务内的输入截断由本地服务日志确认，仅凭轨迹无法判定成因。

```powershell
kleene watch tests/regressions/usage/df-220-gateway-loop.jsonl --lang zh
kleene diff tests/regressions/usage/df-220-gateway-loop.jsonl tests/regressions/usage/df-220-gateway-control.jsonl --lang zh
```

### 发送前检查

常规观察点位于框架的模型接口。若已有本地请求体，可执行 `kleene sdk-check run.jsonl body.json --provider openai-responses --request 3`。请求编号从 1 开始。只比较工具配对字段，原始请求体仍需由持有人妥善保管。

客户端接入支持 `openai-chat`、`openai-responses`、`anthropic` 和 `gemini` 的完整文本工具请求。为模型专用的 HTTPX 客户端安装 [发送前观察钩子](WORKFLOWS.md#check-the-last-handoff)，并用同一个观察器关联模型调用。核对时加上 `--require-sdk`，缺少对应发送记录会得到 UNKNOWN。客户端钩子无法证明模型服务实际接收或理解了请求。

## 查用量与实时提醒

诊断报告显示能核对的输入、输出、缓存读取和覆盖次数。相同可见消息重复提交时，会标注最值得复查的请求。重试与重复输入可能重叠，合计时按请求去重。缓存读取包含在输入内，不要再加一次。只采集最终响应的用量，流式调用应传入完整聚合结果。没有用量记录时显示未知。

```powershell
kleene watch run.jsonl --follow --repeat 3 --attempts 3 --input-budget 50000
```

跟读已存在的单次运行文件。每行写完后再处理，按 Ctrl+C 停止。省略 `--follow` 只回放已有记录。重复模式、重试和输入用量到达阈值只会提示，不会中断任务。未提醒也不等于执行已验证，请在任务结束后运行 `verify`。

## 导出复现包

```powershell
kleene export after.jsonl --before before.jsonl --preview
kleene export after.jsonl --before before.jsonl -o case.zip
```

单次运行可省略 `--before`。工具会替换调用标识、工具名和内容摘要，删除自由文本元数据，自动复核结论和故障位置。两份轨迹在同一包里使用相同映射。默认不带用量，若要复现统计问题请加 `--include-usage`。顺序、数量和相等关系仍可能暴露业务特征，分享前请检查。不会自动上传或覆盖已有文件。

## 在 DeerFlow 中安装

适用于 Python 3.12+ 的 DeerFlow 源码部署。已按 v2.2.0 的扩展 API 0.2.9 和较新的 0.2.16 接口验证。请保留宿主固定的 API 版本。使用容器时，安装与配置应进入容器实际使用的后端环境。

### 1. 在已有宿主里安装

使用本地体验包时先完整解压。使用已经完成初始化的 DeerFlow，在项目根目录执行下面的 PowerShell 命令，把示例路径替换为解压目录。安装器执行第三方代码，请先确认来源。

```powershell
$bundle = (Resolve-Path (Join-Path $HOME "Downloads/Kleene-0.2.0")).Path
$source = Join-Path $bundle "deerflow-extension-kleene"
uv run --project backend --no-sync deerflow extensions install "$source" --yes
uv run --project backend --no-sync deerflow extensions list --json
```

Linux 和 macOS 也可以在 DeerFlow 项目根目录使用同样的两个 uv 命令，提前设置 `source=/absolute/path/to/deerflow-extension-kleene`。不要把单个 wheel 传给扩展管理器。管理器会保存源码快照、更新项目依赖和配置。目录内的核心 wheel 用于本地预览，其他依赖仍可能需要宿主原有索引或缓存。普通离线回放不需要安装 DeerFlow。

已有受管理的 Kleene 扩展时，用 `upgrade` 替代 `install`。需要停用或卸载时，分别执行 `uv run --project backend --no-sync deerflow extensions disable kleene` 或 `uv run --project backend --no-sync deerflow extensions remove kleene`。已写出的诊断记录不随卸载删除。

### 2. 设置报告目录

v2.2.0 的 Gateway 启动时会加载 `plugins`。独立客户端和终端请使用下方的显式入口。安装列表里的“启用”仅表示配置状态。

官方命令创建的条目默认含 `config: {}`。请在宿主实际读取的 `config.yaml` 中找到 `deerflow_extension_kleene:install`，仅替换它下面的 `config`。不要粘贴第二个 `plugins`，也不要重复注册同一个插件。以下展示完整条目，已有的 name、package、enabled、required 及其他插件都应保留。

```yaml
plugins:
  - use: deerflow_extension_kleene:install
    config:
      trace_path: ./kleene-traces/
      report_language: auto
      observe_subagents: true
      observe_compaction: true
      require_summary_inputs: false
      require_sdk: false
```

`trace_path` 按工作进程的运行目录解析。正式服务建议选择有写权限的绝对路径。可选的压缩状态检查会增加图执行步骤。未安装 SDK 请求钩子时请保持 `require_sdk: false`。

### 3. 检查并使用

```powershell
uv run --directory backend --no-sync python -m deerflow_extension_kleene doctor --config ../config.yaml --lang zh
```

上例假设工作进程从 `backend` 目录启动。仅指定 `--project backend` 会沿用命令所在目录，相对路径可能指向不同位置。若实际启动目录不同，请在该目录核对配置，或将 `trace_path` 设为绝对路径。

| 检查结果 | 下一步 |
| --- | --- |
| `READY` | 当前解释器和本地配置通过静态检查。继续运行一次真实任务 |
| `NO_OUTPUT` | 当前只在内存收集。设置 `trace_path` 和 `report_language` |
| `MISPLACED_SETTING` | 检查 YAML 缩进，将 `trace_path` 等选项放在插件的 `config` 下 |
| `DYNAMIC_SETTING` | 由工作进程解析 `$变量名`。在实际服务环境核对，静态检查不会读取变量值 |

配置在下次宿主启动时生效。完成一次实际调用工具的任务，打开目标目录内同名的 `.jsonl` 与 `.report.txt`。用宿主环境的 `python -m kleene doctor 实际轨迹.jsonl --require tools` 核对采集是否生效。检查命令不改写配置，也不会重启服务。

### 独立客户端和终端

在已经安装两个匹配的 0.2 包的 DeerFlow 项目中运行。先启用上面的插件条目并设置 `trace_path`。只做离线回放时不需要宿主。直接运行原版 `deerflow` 或创建普通 `DeerFlowClient` 不会自动启用 Kleene。

```powershell
uv run --directory backend --no-sync kleene deerflow --print "列出工作区里的文件"
uv run --directory backend --no-sync kleene deerflow --json "概括项目结构"
uv run --directory backend --no-sync kleene diagnose ./kleene-traces --latest --lang zh
```

把模式放在 `deerflow` 后面。也支持 `--cli` 和管道输入。终端命令启动独立进程，不接管管理命令。标准输出保留 DeerFlow 的回答或 JSON 事件，收尾提示写到标准错误。退出码沿用 DeerFlow。需要判断证据时单独运行 `kleene verify 轨迹.jsonl`，需要核实观察点时运行 `kleene doctor 轨迹.jsonl --require tools`。

Python 使用同一个后端环境，每个函数构建自己的单次客户端。可传 `thread_id` 和客户端构造选项，例如 `model_name`。如需指定配置，在进程启动前设置 `DEER_FLOW_CONFIG_PATH`，请勿向函数传入会更改进程配置的 `config_path`。

```python
from contextlib import closing
from kleene.deerflow import chat_once, stream_once

answer = chat_once("列出工作区里的文件")
with closing(stream_once("概括项目结构。")) as events:
    for event in events:
        print(event.type)
```

- 单次调用先在内存采集，结束时写入 JSONL。启用了 `report_language` 才生成文本报告。流式迭代请一直读到耗尽，提前退出用 `closing`。中断或缺少结束事件时，已有观察会带缺证标记，可能没有文件。已确认的错误仍优先。
- 当宿主明确标记最终回复为模型错误回退时，Python 入口仍返回原回答，并标注 `EMBEDDED_FALLBACK`。终端命令异常退出或流中断时，已有记录标注 `EMBEDDED_INCOMPLETE`，不生成常规完成报告。
- `kleene deerflow --tui` 使用独立进程内的宿主注册表，需安装宿主的终端 UI 依赖。交互模式持续写轨迹，请在每轮结束后运行 `kleene diagnose`，不自动生成每轮报告。
- 独立入口显式加载 Kleene，不代为启动其他 `plugins`。宿主本身配置的工具、固定位置中间件仍按原规则运行。独立入口没有 Gateway 的主任务结束通知，不能从返回值或退出码推断任务成功。跨轮历史、缺少子任务内部观察、未接 SDK 钩子时，都请核对报告范围。

### 稳定版的证据边界

- v2.2.0 的部分工具截断和外置只声明进行了变换，未提供原始内容摘要。报告会给出 `TRANSFORM_SOURCE_UNOBSERVED`，对处理后的交接继续检查。
- 稳定版压缩通知缺少任务身份。仅使用同一个任务的压缩前后状态及可独立核对的摘要调用。来源无法唯一对应时保留 UNKNOWN。
- 仅做短期、手动的隔离测试时，可以在装好宿主依赖的环境里执行 `uv pip install --offline --no-index --python backend/.venv/Scripts/python.exe --find-links "$bundle" kleene==0.2.0 deerflow-extension-kleene==0.2.0`。Linux 和 macOS 使用 `backend/.venv/bin/python`。该路径需手动配置插件，后续精确同步可能移除未登记的包，日常使用优先选官方管理命令。

## 何时不能下结论

- 仅把增量发送给服务端的接入，需显式标记 `PARTIAL_HISTORY`。无法从客户端还原服务端的全部历史。
- 如果出现截断和外置，报告会列出已声明的处理。仅凭来源摘要无法证明语义完整。
- 同一工具的参数、输出和状态有三次或更多次相同，报告会标出执行范围。轮询可能完全合理，不能直接换算成浪费的费用。
- 默认不保存提示词、参数或工具输出原文。工具名、ID 和自定义缺口描述仍可能带有业务信息。分享前先检查，按需要清理本地记录。
