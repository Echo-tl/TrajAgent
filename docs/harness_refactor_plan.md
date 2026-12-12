# TrajAgent Harness 化改造细则

> 适用代码版本：当前仓库 `TrajAgent-main`
> 目标：把现有「过程式总控脚本 + 多个手写 ReAct Agent + Shell/文件桥接」结构，改造为「统一运行时（Harness）驱动的 Agent 系统」。
> 原则：**底层领域资产尽量复用**（`UniEnv/model_lib`、`data_augmentation/da_operator`、`preprocess/` 算法），**上层编排、LLM 接入、工具协议、状态与记忆全部收敛进 Harness**。

---

## 目录

1. [改造目标与架构对照](#1-改造目标与架构对照)
2. [修改总清单（按优先级）](#2-修改总清单按优先级)
3. [分模块修改细则](#3-分模块修改细则)
   - 3.1 入口与编排层
   - 3.2 LLM 接入层
   - 3.3 Agent 循环统一
   - 3.4 Prompt 与输出解析
   - 3.5 工具层（Tool Registry）
   - 3.6 环境执行层（UniEnv 桥接）
   - 3.7 状态、工作区与实验账本
   - 3.8 上下文与记忆管理
   - 3.9 护栏与验证器
   - 3.10 反思与 Critic 闭环
   - 3.11 可观测性与断点续跑
   - 3.12 评测 Harness
   - 3.13 配置治理
   - 3.14 安全问题
4. [文件级处置清单](#4-文件级处置清单)
5. [实施阶段与里程碑](#5-实施阶段与里程碑)
6. [总体验收清单](#6-总体验收清单)

---

## 1. 改造目标与架构对照

### 1.1 现状结构

```text
plan_agent_run.py（硬编码串联）
  ├─ nl_input_parser          规则 + LLM 兜底解析参数
  ├─ PlanAgent                单次问答，选 A(DA)/B(PO)/C(Joint)
  ├─ SelReflectAgent          手写 Thought→Action 选模型
  ├─ FormatAgent              LLM 生成代码 → 写 UniEnv/test.py → sh 执行
  ├─ PreAgent                 确定性预处理
  ├─ ReactReflectAgent / ParamReflectAgent   手写循环 + subprocess 调 .sh 训练 + 读 JSON 分数
  └─ OptimizeAgent            读结果文件做总结（未闭环）
```

主要问题：
- 没有统一 Agent 基类和运行时，`parse_thought`、`format_memory`、`is_halted`、`__reset_agent` 在多个文件里各写一份。
- LLM 只支持单轮纯文本，靠第二个 LLM（`extract_llm`）+ `eval()` 抠出结构化结果。
- 模块之间靠约定路径、`uuid.json`、文件名下划线切分来传递信息。
- 反思（`get_reflect`）和结果优化（`OptimizeAgent`）都是空壳或 TODO。
- 外部训练用 `subprocess.call` 黑盒执行，不检查返回码，不捕获报错。

### 1.2 目标结构

```text
cli.py
  └─ HarnessOrchestrator（外层阶段状态机）
       PLAN → SELECT_MODEL → FORMAT → PREPROCESS → OPTIMIZE(DA/PO) → CRITIC → DONE
                                                         ▲                │
                                                         └── Critic 回跳 ──┘
       每个推理阶段由 UnifiedAgentLoop 执行：
         ContextBuilder → ModelProvider(Tool Calling) → Guardrail → ToolRegistry → Verifier
       横切能力：RunState / ExperimentLedger / WorkspaceManager / EnvRunner / TraceLogger / Checkpoint
```

选「外层状态机 + 内层工具循环」而不是一个完全自由的 ReAct 循环，原因是轨迹建模各阶段有硬依赖（没格式化不能预处理，没预处理不能训练），外层用状态机锁住流程，内层给模型自主纠错的空间。

---

## 2. 修改总清单（按优先级）

优先级说明：
- **P0**：不改会导致主流程跑不通或结果失真，必须最先处理。
- **P1**：Harness 结构的核心组成部分。
- **P2**：增强项，提升稳定性、可观测性和可评测性。

| 编号 | 优先级 | 修改项 | 涉及位置 |
|---|---|---|---|
| H-01 | P0 | 修复主流程调用 `pa_main` 参数缺失、Joint 分支类型不匹配 | `plan_agent_run.py`、`param_agent_run.py` |
| H-02 | P0 | 修复 DA 决策误用 `extract_llm` | `data_augmentation/da_agent.py` |
| H-03 | P0 | 修复 PO 对 dict 使用 `getattr` 导致超参不生效 | `param_optimize/pa_agent.py` |
| H-04 | P0 | 修复 `nl_input_parser` LLM 兜底永远失效、`generate_agent` 导入失败 | `nl_input_parser.py`、`data_generate/generate_agent.py` |
| H-05 | P0 | 移除硬编码 API Key，改为环境变量 | `evaluate_model.py` |
| H-06 | P1 | 统一入口 + 强类型配置，删除 6 份 `class Args` | 全部 `*_agent_run.py` → `cli.py`、`harness/schemas.py` |
| H-07 | P1 | 重写 LLM 接入层：标准 messages、Tool Calling、结构化输出 | `data_augmentation/utils/base_llm.py` → `harness/llm_provider.py` |
| H-08 | P1 | 抽象统一 Agent 循环，合并 DA/PO 两套重复骨架 | `da_agent.py`、`pa_agent.py`、`sel_agent.py` → `harness/loop.py`、`stages/` |
| H-09 | P1 | 取消二次 LLM 抽取与 `eval()`，改为 Schema 校验 | 所有 `parse_*` 方法 |
| H-10 | P1 | 建立 Tool Registry，把领域能力封装为标准工具 | 新增 `harness/tool_base.py`、`tools/` |
| H-11 | P1 | 建立 EnvRunner，替换 `subprocess.call(['sh', ...])` | `llm_da_utils.py`、`param_optimize/utils/utils.py`、`UniEnv/**/*.sh` |
| H-12 | P1 | 按 `run_id` 隔离工作区，废弃 `uuid.json` 和文件名解析 | `llm_da_utils.py`、`param_optimize/utils/utils.py`、`optimize_agent.py` |
| H-13 | P1 | 结构化实验账本替代 `memory_part` 字符串列表 | `da_agent.py`、`pa_agent.py`、`sel_agent.py` |
| H-14 | P1 | 上下文分层装配与压缩，替换头部暴力截断 | `base_llm.py`、`da_agent.py::_optimize_memory` |
| H-15 | P1 | 执行前参数护栏、Format 输出校验与自修复循环 | `fm_agent_run.py`、`da_agent.py`、`pa_agent.py` |
| H-16 | P1 | 实现反思与 Critic 闭环 | 各 `get_reflect`、`result_optimize/optimize_agent.py` |
| H-17 | P2 | 统一 Trace 日志与 Checkpoint 断点续跑 | `base_llm.py` 日志部分、新增 `harness/telemetry.py` |
| H-18 | P2 | 离线评测 Harness（含 Mock 训练环境） | `evaluate_userQuery/`、`evaluate_model.py` |
| H-19 | P2 | 配置外置：平台/模型/环境/任务能力矩阵 | `settings.py`、`base_llm.py`、`UniEnv/**/*.sh` |
| H-20 | P2 | 将 Prompt 优化模块接入 Harness 作为可选阶段 | `prompt_optimize/prompt_agent.py`、`prompt_agent_run.py` |

---

## 3. 分模块修改细则

每一项按「位置 → 现状问题 → 修改方案 → 验收标准」给出。

### 3.1 入口与编排层（H-01、H-06）

#### H-01 主流程接口断裂（P0）

- **位置**：`plan_agent_run.py` 第 58、61 行；`param_agent_run.py` 第 13 行。
- **现状问题**
  1. `pa_main(sample_one_traj_per_user, prompt_num, traj_min_len, traj_max_len, ...)` 前 4 个参数没有默认值，`plan_agent_run.py` 调用时没传，走 B/C 分支直接 `TypeError`。
  2. Joint 分支把 `da_main` 返回的 `list[int]`（如 `[1, 2]`）当作 `aug_methods_name` 传入，而 `param_optimize/utils/utils.py` 第 42 行对它执行 `split("_")`，需要的是字符串 `"1_2"`。
- **修改方案**
  - 过渡期：给这 4 个参数补默认值（与 CLI 默认值一致：`False, 200, 3, 100`），Joint 分支传参前做 `"_".join(map(str, best_augment))`。
  - 目标态：由 H-06 的 `TaskSpec`/`RunConfig` 统一承载这些参数，阶段之间通过 `RunState` 传递，不再手工拼参数。
- **验收标准**：`--task Next_Location_Prediction --source agentmove` 在 A/B/C 三个分支下都能进入对应优化阶段，不再出现参数类错误。

#### H-06 统一入口与强类型配置（P1）

- **位置**：`plan_agent_run.py`、`da_agent_run.py`、`param_agent_run.py`、`sel_agent_run.py`、`fm_agent_run.py`、`op_agent_run.py`、`prompt_agent_run.py`。
- **现状问题**：每个 runner 内部都定义了一个 `class Args`，字段大量重复且命名不一致（`base_model` / `bs_model`，`max_step` / `max_steps`）；路径在各 runner 中各自拼接。
- **修改方案**
  1. 新建 `harness/schemas.py`，用 Pydantic 定义：
     - `TaskSpec`：`task`、`source_dataset`、`target_format`、`city`、`optimize_mode`、`metric_name`、`higher_is_better`。
     - `BudgetConfig`：`max_total_steps`、`max_stage_steps`、`max_total_tokens`、`max_wall_time_sec`、`single_train_timeout_sec`、`enhance_stop_ratio`、`no_improve_patience`。
     - `RunConfig`：`llm_profile`、`gpu_id`、`max_epoch`、`trial_num`、`seed`、`budget`。
  2. 新建 `cli.py` 作为唯一入口，支持 `run`（全流程）、`run --stage <name>`（单阶段调试）、`resume --run-id`（断点续跑）。
  3. 新建 `harness/orchestrator.py`，阶段枚举为 `PLAN / SELECT_MODEL / FORMAT / PREPROCESS / OPTIMIZE_DA / OPTIMIZE_PO / CRITIC / DONE / FAILED`，状态转移规则写成表，不写在 if/else 里。
  4. 非 checkin 数据集「直接走 PO」的规则（`plan_agent_run.py` 第 44–45 行）放入状态机的转移条件中。
  5. 原 `*_agent_run.py` 保留为薄包装（内部调用 `cli`），保证旧命令可用，稳定后删除。
- **验收标准**：所有阶段只读 `RunState` 和 `RunConfig`；全仓库不再存在 `class Args`。

### 3.2 LLM 接入层（H-07）

- **位置**：`data_augmentation/utils/base_llm.py`，以及所有在构造函数默认参数里实例化 `LLMWrapper` 的类（`task_plan/plan_agent.py`、`data_format/format_agent.py`、`result_optimize/optimize_agent.py`）。
- **现状问题**
  1. 只支持单条 user 消息，不支持多轮对话、Tool Calling、结构化输出。
  2. 第 20 行硬编码 `PROXY = "http://127.0.0.1:10190"`；各 Agent 写死 `platform="DeepInfra"`、`model_name="llama3-70b"`。
  3. 第 380–381 行：模型名含 `gpt` 时强行注入「预测下一位置」的 system prompt，对格式转换、模型选择等阶段是错误的。
  4. 第 386–389 行把 `max_tokens`（输出长度）当输入上限，并从头部截断，任务说明会被截掉。
  5. `LLMWrapper(...)` 写在函数默认参数里，在 import 时就会实例化，没有配置 API Key 时导入模块就报错。
  6. `_session_id` 是类属性，多进程/并发运行会互相覆盖日志。
- **修改方案**
  1. 新建 `harness/llm_provider.py`，接口：
     ```python
     class ModelProvider:
         def complete(self, messages, tools=None, response_schema=None,
                      temperature=0.0, max_output_tokens=2048) -> LLMResponse: ...
     ```
     `LLMResponse` 包含 `content`、`tool_calls`、`input_tokens`、`output_tokens`、`finish_reason`。
  2. 平台、模型别名映射、base_url、代理、超时、重试全部移到 `configs/providers.yaml`，Key 只从环境变量读取。
  3. 区分 `context_window`（输入上限）和 `max_output_tokens`；超限交给 `ContextCompactor`（H-14），Provider 本身不做截断。
  4. 去掉按模型名注入 system prompt 的逻辑，system prompt 由各阶段策略提供。
  5. 不支持原生 Tool Calling 的模型（部分开源模型）走「JSON Schema 约束 + 校验重试」降级路径，仍由 Provider 统一处理。
  6. Provider 实例由 Harness 创建并注入阶段，禁止在默认参数中实例化。
  7. 日志会话 ID 改为 `run_id`，由 `TraceLogger`（H-17）负责写入。
- **验收标准**：切换模型/平台只改配置文件；同一阶段可在 OpenAI 兼容接口与 DeepInfra 之间切换且不改代码；导入任意模块不触发网络连接或 Key 读取。

### 3.3 Agent 循环统一（H-02、H-03、H-08）

#### H-02 DA 决策误用抽取模型（P0）

- **位置**：`data_augmentation/da_agent.py` 第 291–292 行。
- **现状问题**：`prompt_agent()` 调用的是 `self.extract_llm`（写死 `llama3-70b`），用户传入的 `--base_model` 实际没有参与 DA 决策，论文对比不同底座模型的实验会因此失真。
- **修改方案**：过渡期改为 `self.llm`；目标态由统一循环注入 Provider，不再区分「推理 LLM」和「抽取 LLM」。
- **验收标准**：日志中 DA 阶段的 Thought/Action 调用记录的模型名等于配置的底座模型。

#### H-03 PO 中 LLM 超参不生效（P0）

- **位置**：`param_optimize/pa_agent.py` 第 463–470 行，以及 `get_trajectories` 中 `getattr(params, 'context_len', 6)` 等。
- **现状问题**：`params` 是 dict，`getattr(dict, 'temperature', 0.01)` 永远返回默认值，PO 搜索出的超参从未被使用。
- **修改方案**：过渡期改为 `params.get(...)`；目标态把超参解析为对应模型的 Pydantic 参数模型，在工具入口校验后传入。
- **验收标准**：修改 `temperature` 后，Trace 中实际请求参数随之变化。

#### H-08 合并重复的 Agent 骨架（P1）

- **位置**：`data_augmentation/da_agent.py`（`ReactAgent` / `ReactReflectAgent`）、`param_optimize/pa_agent.py`（`ParamAgent` / `ParamReflectAgent`）、`model_selection/sel_agent.py`（`SelAgent` / `SelReflectAgent`）、`task_plan/plan_agent.py`、`data_format/format_agent.py`、`result_optimize/optimize_agent.py`、`prompt_optimize/prompt_agent.py`。
- **现状问题**
  - 7 个 Agent 各自实现循环、记忆、停止条件；DA 与 PO 骨架几乎一致。
  - 指标方向判断（`MAE` 越小越好）在 `pa_agent.py` 中以 if/else 分散在 `run`、`step`、`get_memory` 三处，DA 中则完全没有处理。
  - `ParamAgent` 中第 189–638 行混入了 LLMZS/LLMMove/LIMP 的采样、Prompt 构造、推理和评测逻辑。
  - `trial_num` 的重复运行在 `ReactReflectAgent.run` 中用裸 `except` 吞掉异常，失败时还写入一个固定的假分数 `0.1707`（第 531 行）。
- **修改方案**
  1. 新建 `harness/loop.py::UnifiedAgentLoop`，统一实现：构建上下文 → 调模型 → 执行工具 → 记录观测 → 判断停止 → 必要时反思。
  2. 新建 `stages/`，每个阶段只声明一个 `StagePolicy`：`system_prompt`、`allowed_tools`、`max_turns`、`stop_condition`、`reflect_every_k_failures`。
     - `stages/planner.py`：替代 `PlanAgent`，输出结构化 `PlanDecision(mode, reason)`。
     - `stages/selector.py`：替代 `SelAgent`，模型名必须来自 `get_model_catalog` 返回的合法集合。
     - `stages/formatter.py`：替代 `FormatAgent`，带自修复循环（见 H-15）。
     - `stages/optimizer.py`：DA 与 PO 共用，同一循环，只是工具集合和策略提示词不同；Joint 模式允许同时使用两类工具。
     - `stages/critic.py`：替代 `OptimizeAgent`（见 H-16）。
  3. 指标方向统一由 `TaskSpec.higher_is_better` 决定，提供 `is_better(a, b)` 工具函数，全局只此一处。
  4. LLM 类模型的推理评测代码从 `pa_agent.py` 中迁出，放入 `tools/train_tools.py` 中的 LLM 模型运行器，优化循环只看到「训练/评测工具返回的指标」。
  5. 多次 trial 由 Orchestrator 管理，失败记录为 `status="failed"` 的实验，不写入任何伪造分数。
- **验收标准**：DA、PO、Joint 走同一个循环类；新增一个优化维度（例如 Prompt 优化）只需新增工具和策略，不新增循环代码。

### 3.4 Prompt 与输出解析（H-09）

- **位置**：`data_augmentation/utils/prompts.py`、`param_optimize/utils/prompt.py`、`model_selection/utils/prompts.py`、`data_format/utils/prompt_simple.py`、`task_plan/prompt.py`，以及所有 `parse_*` 方法。
- **现状问题**
  1. 解析链路为「推理文本 → 第二个 LLM 抽取 → `replace("'", '"')` → `eval()`」：多一次调用、易失败、`eval()` 有代码执行风险。涉及：`SelAgent.parse_model`、`FormatAgent.parse_code`、`ReactAgent.parse_pa_choice / parse_choices`、`ParamAgent.parse_choice`、`OptimizeAgent.parse_choice`。
  2. `data_augmentation/utils/prompts.py` 中 `PA_QUESTION` 定义了两次（第 27 行、第 62 行）。
  3. `PA_THOUGHT` 中的 `{threshold}` 只在 `ReactReflectAgent.__init__`（`da_agent.py` 第 501 行）格式化一次，之后阈值更新了，提示词里仍是基线分数。
  4. `model_selection/utils/prompts.py` 的 `THOUGHT` 中 `{task}` 从未被格式化（`sel_agent.py` 第 143 行只格式化了 `question`），模型看到的是字面量 `{task}`。
  5. `data_format/utils/prompt_simple.py` 第 53–57 行的示例代码有错：时间转换写了两遍，且把整个 DataFrame 赋给了单列，会误导模型生成错误脚本。
  6. 算子参数和模型超参的取值范围以自然语言写在 Prompt 里（`settings.py::PARAM_OF_OPERATORS`、`param_optimize/utils/params.py::PARAMS_DESCRIPTION`），无法用于程序校验。
  7. `fm_agent_run.py` 第 53 行 `program.strip('```python\n')` 按字符集合去除首尾字符，而不是去掉前后缀，代码以 `n`、`o`、`h` 等字母结尾时会被误删。
- **修改方案**
  1. 每个阶段的输出定义成 Pydantic 模型，例如：
     ```python
     class DAAction(BaseModel):
         operators: List[Literal["Ti-crop", "Ti-insert_unvisited", ...]]
         operator_params: Dict[str, Dict[str, Any]]
         rationale: str
     ```
     通过 Tool Calling 参数或结构化输出直接得到对象，解析失败时把校验错误返回给模型重试（限定次数）。
  2. 删除所有 `extract_llm` 和 `eval()`。
  3. Prompt 模板改为在每轮构建上下文时渲染（阈值、任务名、最优记录等动态字段每轮更新）；建议改用 Jinja2 或 `string.Template`，模板集中放在 `stages/prompts/`。
  4. 修正 Format 示例代码，并为示例补一个可运行的单元测试。
  5. 把算子参数范围、模型超参范围改写成结构化规格（YAML/JSON：类型、取值区间、枚举值、默认值），Prompt 中的说明从规格自动生成，护栏也读同一份规格。
  6. 代码块提取改用正则匹配 ```` ```python ... ``` ````，或者直接让工具参数接收纯代码字符串。
- **验收标准**：全仓库搜索不到 `eval(`；所有阶段输出都能通过对应 Schema 校验；提示词中不存在未替换的 `{...}` 占位符（加一个渲染后检查）。

### 3.5 工具层（H-10）

- **位置**：新增 `harness/tool_base.py`、`tools/`。
- **现状问题**：Agent 的「行动」是直接调用 Python 函数或 shell，没有统一的入参规范、返回结构和权限控制。
- **修改方案**
  1. 定义工具协议：
     ```python
     class ToolResult(BaseModel):
         ok: bool
         summary: str                 # 给模型看的简短结果
         data: Dict[str, Any] = {}
         metrics: Dict[str, float] = {}
         artifacts: List[ArtifactRef] = []
         error_type: Optional[str] = None   # validation_error / runtime_error / timeout / oom
         error_detail: Optional[str] = None # 截断后的 stderr 或校验差异

     class BaseTool(ABC):
         name: str
         description: str
         args_schema: Type[BaseModel]
         def execute(self, args, state) -> ToolResult: ...
     ```
  2. `ToolRegistry.invoke()` 统一执行：阶段白名单检查 → Schema 校验 → 护栏 → 执行 → Trace 记录。
  3. 工具清单与原代码映射：

     | 工具 | 阶段 | 复用的原代码 |
     |---|---|---|
     | `get_model_catalog` | PLAN / SELECT / CRITIC | `model_selection/utils/prompts.py::MODEL_DESCRIPTION`、`settings.py::MODEL_TYPE` |
     | `inspect_dataset_sample` | PLAN / FORMAT | 新增；替代纯静态的 `DATA_DESCRIPTION` |
     | `run_format_script` | FORMAT | `fm_agent_run.py`、`data_format/run_format/run_format.sh` |
     | `run_preprocess` | PREPROCESS | `preprocess/traj_preprocess.py`、`traj_preprocess_gps.py` |
     | `get_operator_specs` | OPTIMIZE_DA | `settings.py::MEANING_OF_OPERATORS / PARAM_OF_OPERATORS`、`UniEnv/etc/da_config/*.yaml` |
     | `apply_data_augmentation` | OPTIMIZE_DA | `llm_da_utils.py::ParallelDA`、`da_operator/` |
     | `get_model_param_space` | OPTIMIZE_PO | `UniEnv/etc/model_config/*.json`、`param_optimize/utils/params.py` |
     | `train_and_eval_model` | PREPROCESS / DA / PO | `UniEnv/base_model/*.sh`、`UniEnv/param_optimize/base_model/*.sh`、迁出的 LLM 模型评测代码 |
     | `query_experiment_ledger` | DA / PO / CRITIC | 替代 `OptimizeAgent.read_input / parse_files` |

  4. `preprocess/` 中各函数改为显式入参（输入路径、输出目录、配置对象），不再依赖全局路径常量，方便工具层把输出写入 `run_id` 工作区。
- **验收标准**：每个阶段只能调用白名单内工具；每个工具都有单元测试（含非法参数用例）。

### 3.6 环境执行层（H-11）

- **位置**：`data_augmentation/utils/llm_da_utils.py::train_model`（第 435–474 行）、`param_optimize/utils/utils.py::train_model`（第 33–54 行）、`fm_agent_run.py` 第 56 行、`UniEnv/base_model/*.sh`（14 个）、`UniEnv/param_optimize/base_model/*.sh`（19 个）、`data_format/run_format/run_format.sh`。
- **现状问题**
  1. `subprocess.call` 不检查返回码，不捕获输出，训练失败后只能在读取结果文件时报 `FileNotFoundError`。
  2. 没有超时与 GPU 互斥，训练卡死会拖住整个流程。
  3. 每个 `.sh` 写死 `BASE_ENV_PATH="your_base_env_path"`；`run_format.sh` 写死 `/usr/local/anaconda3/envs/torch-1.9.0-cu111-py38/bin/python`。
  4. `.sh` 依赖 `cd` 相对路径，必须在仓库根目录启动；Windows 下 `sh` 不可用。
  5. 两套 `.sh`（普通训练与调参训练）内容几乎一样，只差 `--param_op` 等参数。
- **修改方案**
  1. 新建 `harness/env_runner.py`：
     ```python
     class ExecResult(BaseModel):
         exit_code: int
         stdout_tail: str
         stderr_tail: str
         duration_sec: float
         timed_out: bool = False
         oom_detected: bool = False

     class EnvRunner:
         def run_in_env(self, env_name, cmd, cwd, env_vars, timeout_sec, log_file) -> ExecResult: ...
     ```
     使用 `subprocess.run(..., capture_output, timeout)`，完整日志写文件，返回给模型的只保留尾部和识别出的错误类型（OOM、找不到文件、CUDA 错误等）。
  2. 新建 `configs/environments.yaml`：`模型类型 → 解释器路径/conda 环境名 → 工作目录 → 入口脚本 → 参数模板`。两套 `.sh` 合并为一份模板，调参只是多传参数。
  3. 训练命令显式传入 `--output_json <runs/{run_id}/metrics/{exp_id}.json>`，结果路径由 Harness 决定，不再由模型代码自行命名（见 H-12）。若暂不修改 `model_lib`，在 EnvRunner 外层加一个适配器：训练结束后按旧命名规则找到结果文件，移动到新路径。
  4. 加 GPU 锁（文件锁或进程内信号量），同一张卡同时只跑一个训练任务。
  5. `.sh` 文件保留一段时间作为兼容层，最终删除。
- **验收标准**：训练脚本报错时，模型能在 Observation 中看到错误类型与 stderr 摘要；训练超时会被终止并记录 `status="timeout"`；在不修改 `.sh` 的情况下，只改 `environments.yaml` 就能切换解释器路径。

### 3.7 状态、工作区与实验账本（H-12、H-13）

#### H-12 工作区隔离与废弃隐式文件契约

- **位置**：`llm_da_utils.py::save_pa_da_config`（第 410–432 行）、`get_model_result`（第 476–496 行）、`copy_allfiles`（第 500 行）；`param_optimize/utils/utils.py::get_model_result`（第 56–67 行）；`result_optimize/optimize_agent.py::read_input / parse_files`（第 57–88 行）；`UniEnv/etc/settings.py` 中的全局路径。
- **现状问题**
  1. DA 用 `uuid.json` 记录「最新一轮」，PO 依赖外部训练脚本写 `uuid.json`，再遍历目录按后缀匹配结果文件。训练失败时会读到上一轮的旧文件（拿到假分数），或因变量未赋值报错；无法并发。
  2. 运行前用 `copy_allfiles` 覆盖配置目录，运行中原地覆写 `{model}.json`、`{Operator}.yaml`，历史配置无法和实验结果一一对应。
  3. `OptimizeAgent` 用 `file.split("_")[3:-6]` 从文件名反推增强方法，文件名格式稍有变化就会出错。
- **修改方案**
  1. 新建 `harness/state.py::WorkspaceManager`，每次运行创建：
     ```text
     runs/{run_id}/
       state.json                 # RunState 快照
       ledger.jsonl               # 实验账本
       trace.jsonl                # 事件轨迹
       artifacts/
         formatted/               # 格式化后的数据
         preprocessed/
         aug_{exp_id}/            # 每次增强的数据
         configs/{exp_id}/        # 每次实验的算子参数和模型超参快照
       metrics/{exp_id}.json
       logs/{exp_id}.log
     ```
  2. 每个实验分配 `exp_id`，配置快照、数据、指标、日志都按 `exp_id` 存放，删除 `uuid.json` 机制和 `copy_allfiles`。
  3. 默认配置（`UniEnv/etc/model_config`、`da_config`）变为只读模板，任何修改只写入工作区副本。
  4. 原 `PROCESS_DATA_OUTPUT_PATH` 等全局路径改为从 `WorkspaceManager` 获取；与数据集相关、可跨运行复用的缓存（如 `traj_mid.csv`）放在单独的 `cache/` 目录，用「数据集 + 城市 + 预处理配置哈希」作为键。
- **验收标准**：两个不同配置的运行可以并行且互不影响；任意一条实验记录都能找到当时使用的配置、数据和日志。

#### H-13 结构化实验账本

- **位置**：`da_agent.py::get_memory / format_memory`、`pa_agent.py::get_memory / format_memory`、`sel_agent.py::get_memory`。
- **现状问题**：记忆是 `["step num:", 1, "score:", 0.3, "experience:..."]` 这样的列表，再整体转成字符串塞进 Prompt；排序依赖 `x[-2]`、`x[3]` 这类位置索引，无效记录（缺少字段）会导致索引错位。
- **修改方案**
  ```python
  class ExperimentRecord(BaseModel):
      exp_id: str
      stage: Stage
      step: int
      model_name: str
      aug_operators: List[str] = []
      aug_params: Dict[str, Dict[str, Any]] = {}
      model_hyperparams: Dict[str, Any] = {}
      metric_name: str
      metric_value: Optional[float] = None
      status: Literal["success", "invalid_params", "train_failed", "timeout"]
      error_summary: Optional[str] = None
      duration_sec: float = 0.0
  ```
  账本提供 `best()`、`top_k()`、`recent()`、`failures()` 等查询，Prompt 中的历史由账本渲染为紧凑表格。
- **验收标准**：代码中不再出现按位置索引访问记忆字段；无效实验也有完整记录且不影响排序。

### 3.8 上下文与记忆管理（H-14）

- **位置**：`base_llm.py` 第 386–389 行；`da_agent.py::_optimize_memory`（第 315–431 行）；各 Agent 的 `scratchpad`。
- **现状问题**
  1. 超长时从头部截断，任务说明、参数规格被截掉。
  2. `_optimize_memory` 注释写「递归筛选」但没有递归；当没有记录高于 `threshold * 0.9` 时会把记忆整个清空（第 366–368 行）。
  3. Observation 实际没写进 `scratchpad`（`da_agent.py` 第 163 行、`pa_agent.py` 第 732 行只写了标题），模型看不到本轮结果。
  4. 每轮都完整重复模型描述、算子说明等长文本。
- **修改方案**：新建 `harness/context.py`，上下文分三层：
  1. **固定区**（不裁剪）：阶段 system prompt、任务规格、工具 Schema。
  2. **状态视图**（每轮重新渲染）：基线分数、当前最优、Top-K 成功实验、最近 N 条实验、最近失败原因、反思结论。
  3. **对话窗口**：最近 2 轮完整的模型输出与工具结果；更早的部分在超过预算（如上下文窗口的 65%）时压缩成摘要。
  大段静态资料（模型描述、算子说明）改由工具按需查询，不每轮注入。
- **验收标准**：长时间运行（例如 20 步）时，固定区内容始终完整存在于请求中；工具结果在下一轮请求中可见。

### 3.9 护栏与验证器（H-15）

- **位置**：`fm_agent_run.py` 第 50–58 行；`da_agent.py` 第 183–191 行；`pa_agent.py` 第 724–747 行；新增 `harness/guardrails.py`、`harness/verifiers.py`。
- **现状问题**
  1. Format 阶段生成的代码直接写入并执行，失败被裸 `except` 吞掉，只打印错误率。
  2. 算子参数和超参在训练前没有校验，非法值要等训练失败（或者训练出一个无意义结果）才暴露，浪费 GPU 时间。
  3. 没有 Token、时间、步数的全局预算。
- **修改方案**
  1. **执行前护栏**
     - 参数护栏：按 H-09 的结构化规格校验类型、区间、枚举（例如 `0 <= dropout_prob < 1`、`mask_value != 0`、`learning_rate > 0`、算子名必须在 `AUG_LIST` 中）；不通过直接返回 `validation_error`，不触发训练。
     - 代码护栏：对生成的 Python 做 AST 检查，限制可导入模块（`pandas`、`numpy`、`os.path` 等），禁止网络访问、删除文件、执行子进程；输出路径必须位于工作区内。
     - 预算护栏：每轮检查累计 Token、总耗时、总步数，超限即终止并标记原因。
  2. **执行后验证**
     - Format：在小样本上试跑 → 检查目标 CSV 的列名、列顺序、非空率、时间格式 → 通过后全量执行。失败时把 stderr 和列差异返回给模型修复，最多 3 次。
     - 预处理：检查输出文件存在且非空，用户数、轨迹数不低于阈值。
     - 训练：检查指标文件存在、指标字段存在、数值有限（非 NaN/Inf）。
  3. 移除所有裸 `except:`，按异常类型分类处理；无法判断的异常向上抛出，由 Orchestrator 记录为阶段失败。
- **验收标准**：故意构造非法参数时不会启动训练；Format 阶段遇到错误能自动修复或给出明确失败原因。

### 3.10 反思与 Critic 闭环（H-16）

- **位置**：`sel_agent.py::get_reflect`、`da_agent.py::get_reflect`、`pa_agent.py::get_reflect`（均为空实现或 TODO）；`result_optimize/optimize_agent.py`（第 50 行 TODO）。
- **现状问题**
  1. 反思从未真正执行。
  2. `OptimizeAgent` 只做总结，不会把建议用于下一轮实验；`analyse_result` 中 `self.llm(prompt)` 直接调用对象，而 `LLMWrapper` 并不可调用；`is_halted` 引用了不存在的 `self.step`。
- **修改方案**
  1. **阶段内反思**：在 `UnifiedAgentLoop` 中，当连续 K 次没有提升或连续失败时触发，输入账本中的成功与失败记录，输出结构化 `Reflection(patterns, avoid, next_hypotheses)`，写入 `RunState.reflections`，下一轮通过状态视图注入。
  2. **跨阶段 Critic**：`stages/critic.py` 输出
     ```python
     class CriticDecision(BaseModel):
         action: Literal["finish", "refine_da", "refine_po", "switch_model"]
         reason: str
         next_hypothesis: Optional[str] = None
         target_model: Optional[str] = None
     ```
     Orchestrator 按决策回跳对应阶段，受全局预算限制，回跳次数设上限（如 2 次）。
  3. `finish` 时生成最终报告：基线、最优配置、提升幅度、所有实验摘要、经验总结，写入 `runs/{run_id}/report.md`。
- **验收标准**：日志中能看到反思被触发及其内容；Critic 的决策能实际驱动新一轮实验。

### 3.11 可观测性与断点续跑（H-17）

- **位置**：`base_llm.py` 中的日志与 Token 统计；`pa_agent.py::_get_experiment_token_stats`；`param_agent_run.py` 第 155–195 行（打印路径时写死了 `llama3-70b`）。
- **修改方案**
  1. 新建 `harness/telemetry.py::TraceLogger`，统一写 `runs/{run_id}/trace.jsonl`，事件类型：`stage_start`、`stage_end`、`llm_call`、`tool_call`、`guardrail_block`、`reflection`、`critic_decision`、`error`。每个事件带 `run_id`、`stage`、`turn`、`exp_id`、耗时、Token。
  2. 运行结束输出汇总：各阶段耗时、LLM 调用次数、Token 消耗、训练次数与成功率、最优指标。
  3. 新建 Checkpoint：每轮结束保存 `state.json`；`cli.py resume --run-id` 从最近阶段和轮次继续，已完成的训练不重复执行。
  4. 删除 `pa_agent.py`、`param_agent_run.py` 中分散的 Token 统计代码。
- **验收标准**：中途终止进程后可以续跑；通过 `trace.jsonl` 可以完整回放一次运行的决策过程。

### 3.12 评测 Harness（H-18）

- **位置**：`evaluate_userQuery/`、`evaluate_model.py`；新增 `eval_harness/`。
- **修改方案**
  1. `eval_harness/mock_env.py`：Mock 版 `train_and_eval_model`，按配置返回可控分数（可模拟超时、OOM、非法结果），用于不占用 GPU 地测试 Agent 决策和状态机。
  2. `eval_harness/runner.py`：批量运行「任务 × 数据集 × 底座 LLM」组合，统计：
     - 流程完成率；
     - 工具参数一次通过校验的比例；
     - 相对基线的指标提升；
     - 平均步数、Token 消耗、耗时。
  3. 把 `evaluate_userQuery` 的自然语言解析评测纳入同一 runner。
  4. 为 Orchestrator 状态转移、护栏、账本、上下文压缩编写单元测试，在 Mock 环境下跑集成测试。
- **验收标准**：在没有 GPU 的机器上能跑通完整状态机的集成测试；更换 Prompt 或底座模型后能自动给出对比报告。

### 3.13 配置治理（H-19）

- **位置**：`UniEnv/etc/settings.py`、`base_llm.py`、`UniEnv/**/*.sh`、`param_optimize/utils/params.py`。
- **现状问题**：`MODEL_TYPE`、`DATA_TYPE`、`EVALUATE_METRIC`、`AUG_LIST`、`OPERATOR_DICT` 等以 Python 字典散落在 `settings.py`；任务支持哪些模型只写在 README 中；模型与平台映射写在 `LLMAPI` 构造函数里。
- **修改方案**
  1. `configs/tasks.yaml`：任务 → 支持的数据类型 → 支持的模型 → 评测指标 → 指标方向。
  2. `configs/providers.yaml`：平台、模型别名、base_url、默认参数。
  3. `configs/environments.yaml`：见 H-11。
  4. `configs/operators.yaml` 与 `configs/model_params/*.yaml`：结构化参数规格（见 H-09）。
  5. `settings.py` 只保留路径根目录等少量常量，其余从配置加载；加载时用 Pydantic 校验配置本身。
- **验收标准**：新增一个模型只需新增配置项和模型代码，无需修改 Python 编排代码。

### 3.14 安全问题（H-05 及相关）

- **H-05 硬编码凭据（P0）**：`evaluate_model.py` 第 14–17 行把 API Key 和内部服务地址写在代码中。应立即改为读取环境变量，并轮换该 Key；同时检查 Git 历史是否已提交过该 Key。
- **`eval()` 执行模型输出**：见 H-09，全部移除。
- **执行 LLM 生成的代码**：见 H-15 代码护栏，并在受限子进程（或容器）中运行，限制工作目录和超时。
- **路径安全**：所有工具接收的路径必须解析到工作区或数据只读目录内，拒绝 `..` 越界。
- **日志脱敏**：Trace 中不记录 Key、代理地址等敏感配置。

### 3.15 其他导入错误（H-04，P0）

- `nl_input_parser.py` 第 8 行尝试导入 `AnyOpenAILLM`，但 `base_llm.py` 中该类已被注释删除，导入总是失败并把 `_LLM` 设为 `None`，所以 README 中描述的 LLM 兜底解析从未生效。修改：改为使用新的 `ModelProvider`，并在解析失败时明确提示缺少哪些字段。
- `data_generate/generate_agent.py` 第 3 行导入 `AnyOpenAILLM, CityGPT`，同样不存在，模块无法导入。修改：迁移到 `ModelProvider`，或暂时从主流程和文档中标注为不可用。

---

## 4. 文件级处置清单

| 文件 / 目录 | 处置方式 | 说明 |
|---|---|---|
| `plan_agent_run.py` | 改造 → 薄包装 | 先修 H-01，再改为调用 `cli.py`，最终删除 |
| `da_agent_run.py`、`param_agent_run.py`、`sel_agent_run.py`、`fm_agent_run.py`、`op_agent_run.py`、`prompt_agent_run.py`、`ge_agent_run.py` | 改造 → 薄包装 → 删除 | 逻辑迁入 Orchestrator 与 stages |
| `nl_input_parser.py` | 改造 | 保留规则解析，LLM 兜底改用 `ModelProvider`，输出 `TaskSpec` |
| `task_plan/plan_agent.py` | 替换 | 由 `stages/planner.py` 替代；`task_plan/prompt.py` 的任务描述迁入配置 |
| `model_selection/sel_agent.py` | 替换 | 由 `stages/selector.py` 替代；`MODEL_DESCRIPTION` 迁入配置 |
| `data_format/format_agent.py` | 替换 | 由 `stages/formatter.py` + `run_format_script` 工具替代 |
| `data_format/utils/prompt_simple.py` | 修复后迁移 | 修正示例代码，迁入 `stages/prompts/` |
| `data_format/run_format/run_format.sh` | 删除 | 由 EnvRunner 替代 |
| `data_augmentation/da_agent.py` | 替换 | 由 `stages/optimizer.py`（DA 策略）替代 |
| `data_augmentation/utils/base_llm.py` | 替换 | 由 `harness/llm_provider.py` 替代 |
| `data_augmentation/utils/llm_da_utils.py` | 拆分改造 | `ParallelDA` 保留并参数化输出路径，封装为 `apply_data_augmentation`；`train_model / get_model_result / save_pa_da_config / copy_allfiles` 删除，由工具和 EnvRunner 替代 |
| `data_augmentation/utils/prompts.py` | 迁移 | 删除重复定义，改为动态渲染模板 |
| `data_augmentation/da_operator/` | 保留 | 领域算子，不改动 |
| `param_optimize/pa_agent.py` | 拆分替换 | 优化循环由 `stages/optimizer.py`（PO 策略）替代；LLM 模型评测代码迁入 `tools/train_tools.py` |
| `param_optimize/utils/utils.py` | 删除 | 由工具与工作区机制替代 |
| `param_optimize/utils/params.py` | 改写 | 转为结构化参数规格 `configs/model_params/` |
| `result_optimize/optimize_agent.py` | 替换 | 由 `stages/critic.py` 替代 |
| `prompt_optimize/` | 改造接入 | 作为 `OPTIMIZE_PROMPT` 可选阶段，复用统一循环 |
| `data_generate/` | 修复或标注不可用 | 见 H-04 |
| `preprocess/` | 保留并参数化 | 去掉全局路径依赖，封装为 `run_preprocess` |
| `UniEnv/model_lib/` | 保留 | 可选：增加 `--output_json` 参数，否则由适配器兼容 |
| `UniEnv/base_model/*.sh`、`UniEnv/param_optimize/base_model/*.sh` | 兼容期保留 → 删除 | 由 `configs/environments.yaml` + EnvRunner 替代 |
| `UniEnv/etc/settings.py` | 精简 | 只保留路径根目录，其余迁入 `configs/` |
| `UniEnv/etc/model_config/`、`UniEnv/etc/da_config/` | 保留为只读模板 | 运行时副本写入工作区 |
| `evaluate_model.py` | 立即修复 + 迁移 | 移除硬编码 Key；纳入 `eval_harness/` |
| `evaluate_userQuery/` | 迁移 | 纳入 `eval_harness/runner.py` |
| **新增** `cli.py` | 新建 | 统一入口 |
| **新增** `harness/` | 新建 | `schemas.py`、`state.py`、`llm_provider.py`、`context.py`、`tool_base.py`、`guardrails.py`、`verifiers.py`、`env_runner.py`、`loop.py`、`orchestrator.py`、`telemetry.py` |
| **新增** `tools/` | 新建 | `dataset_tools.py`、`preprocess_tools.py`、`da_tools.py`、`train_tools.py`、`ledger_tools.py` |
| **新增** `stages/` | 新建 | `planner.py`、`selector.py`、`formatter.py`、`optimizer.py`、`critic.py`、`prompts/` |
| **新增** `configs/` | 新建 | `providers.yaml`、`environments.yaml`、`tasks.yaml`、`operators.yaml`、`model_params/` |
| **新增** `eval_harness/` | 新建 | `runner.py`、`mock_env.py` |

---

## 5. 实施阶段与里程碑

### 阶段 0：止血修复（约 1–2 天）
- 完成 H-01 ~ H-05。
- 里程碑：现有 `plan_agent_run.py` 在 A/B/C 三个分支都能跑通；仓库中没有明文凭据。

### 阶段 1：Harness 底座（约 1 周）
- 完成 H-06、H-07、H-11、H-12、H-13、H-19。
- 新旧并存：旧 Agent 通过适配层改用新的 `ModelProvider`、`EnvRunner`、`WorkspaceManager`。
- 里程碑：一次运行的所有产物都位于 `runs/{run_id}/`；`uuid.json` 不再使用；训练失败能看到错误原因。

### 阶段 2：统一循环与工具化（约 1–2 周）
- 完成 H-08、H-09、H-10、H-14、H-15。
- 先选定一个最小闭环：`Next_Location_Prediction` + `agentmove(London)` + `DeepMove`。先在 Mock 环境跑通完整状态机，再接真实训练。
- 里程碑：DA、PO、Joint 共用一个循环；全仓库没有 `eval(` 和 `extract_llm`；Format 阶段可自修复。

### 阶段 3：闭环与评测（约 1 周）
- 完成 H-16、H-17、H-18、H-20。
- 里程碑：Critic 能驱动回跳；支持断点续跑；能批量对比不同底座 LLM。

### 阶段 4：清理
- 删除旧 runner、旧 `.sh`、旧 Agent 类与工具函数；更新 README 的项目结构和使用说明。

---

## 6. 总体验收清单

- [ ] 主流程在 DA / PO / Joint 三种模式下都能完整运行。
- [ ] 全仓库只有一个运行入口，没有 `class Args`。
- [ ] 所有 LLM 调用通过 `ModelProvider`，模型与平台可通过配置切换。
- [ ] 全仓库没有 `eval(`、没有 `extract_llm`、没有裸 `except:`。
- [ ] 所有阶段输出都经过 Pydantic Schema 校验。
- [ ] 非法参数在训练前被拦截，不占用 GPU。
- [ ] 外部训练通过 `EnvRunner` 执行，有超时、返回码检查和错误摘要。
- [ ] 每次运行有独立工作区，实验配置、数据、指标、日志可按 `exp_id` 追溯；不再使用 `uuid.json`。
- [ ] 长时间运行时任务说明不会被截断，工具结果在下一轮可见。
- [ ] 反思和 Critic 被实际触发并影响后续决策。
- [ ] 中断后可通过 `resume` 续跑，已完成的训练不重复执行。
- [ ] 在 Mock 环境下可以无 GPU 跑通集成测试。
- [ ] 代码与 Git 历史中没有明文凭据。
