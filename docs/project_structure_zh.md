# 项目结构

[返回 README 英文版项目结构](../README.md#-project-structure)

`harness/` 管理一次实验中的数据准备、记忆、决策和训练调用。`eval_harness/` 用固定配置运行和对比多次实验。`traj_rsi/` 从历史实验中诊断问题，在多轮实验之间更新参数优化（PO）策略。原版 TrajAgent 的入口是 `plan_agent_run.py`。

```text
TrajAgent-main/
├── cli.py                      # 启动一次 Harness 实验
├── harness/                    # 单次实验的运行框架
│   ├── orchestrator.py         # 准备数据并调度基线、数据增强（DA）和参数优化（PO）阶段
│   ├── loop.py                 # 执行 Optim Agent 决策、工具调用和结果反馈
│   ├── context.py              # 为每一轮优化决策构建上下文
│   ├── llm_provider.py         # 本地提案策略与 OpenAI 兼容的大模型接口
│   ├── memory.py               # 生成工作记忆快照并加载历史运行记录
│   ├── experience.py           # 管理经验检索、证据追加和经验库更新
│   ├── diagnostic_context.py   # 校验诊断提示并匹配当前实验状态
│   ├── experiment_tools.py     # 基线训练、数据增强和参数优化工具
│   ├── tool_base.py            # 注册工具、校验入参并执行调用
│   ├── backend.py              # 定义与注册训练后端
│   ├── env_runner.py           # 启动外部训练进程并控制超时
│   ├── libcity_backend.py      # 调用 LibCity 训练并收集评测指标
│   ├── libcity_data.py         # 准备轨迹片段、固定数据划分和仅对训练集做增强
│   ├── profile.py              # 从 Skill 的 catalog.json 加载模型配置并生成参数校验规则
│   ├── schemas.py              # 运行、预算和策略的数据结构
│   ├── policy_registry.py      # 读取与更新当前生效的策略版本
│   └── state.py                # 保存运行产物、事件轨迹和训练台账
├── eval_harness/               # 固定评测与配对对比
│   ├── runner.py               # 运行固定评测并执行配对对比
│   ├── suite.py                # 定义评测配置、检查数据划分并计算指纹
│   ├── report.py               # 汇总分数、决策和运行成本的差异
│   ├── replay.py               # 从历史日志回放工作记忆和经验检索
│   ├── mock_env.py             # 集成测试使用的模拟训练后端
│   ├── foursquare_nyc.json     # H0 固定评测配置
│   ├── foursquare_nyc_po*.json # PO 诊断、策略选择、发布后监测和最终测试配置
│   └── h0.lock.json            # 记录 H0 基线使用的源码指纹
├── traj_rsi/                   # 跨实验运行的外层 PO 策略演化
│   ├── __main__.py             # 从历史日志生成轨迹诊断的命令入口
│   ├── diagnosis.py            # 关联轨迹与训练台账，对照结果并识别反复出现的问题
│   ├── strategy.py             # 基于规则生成候选策略，并判断是否接纳
│   ├── evolution.py            # 编排多轮演化，记录每轮保留的策略版本
│   ├── release.py              # 检查已发布策略的监测结果，并在退步达阈值时回滚
│   ├── distill.py              # 从历史轨迹提炼候选经验规则
│   └── writeback.py            # 检查蒸馏经验是否满足在线检索的准入条件
├── plan_agent_run.py           # 原版 TrajAgent 的端到端入口
├── nl_input_parser.py          # 原版流程的自然语言输入解析
├── *_agent_run.py              # 原版各阶段的独立运行入口
├── task_plan/                  # 任务规划
├── preprocess/                 # 轨迹预处理
├── data_format/                # 数据格式转换
├── data_augmentation/          # 数据增强算子及原版增强 Agent
├── model_selection/            # 模型选择
├── param_optimize/             # 原版超参数优化
├── prompt_optimize/            # 原版提示词优化
├── data_generate/              # 原版数据生成
├── result_optimize/            # 原版优化 Agent 与结果处理
├── UniEnv/                     # 共享的模型执行环境
│   ├── base_model/             # 各模型的启动脚本
│   ├── model_lib/              # 安装后的外部模型库
│   └── etc/                    # UniEnv、数据增强和模型配置
├── environment/                # Conda 环境配置
├── tests/                      # Harness、评测、诊断、记忆和 RSI 的测试
├── docs/                       # Harness 重构方案和项目结构导览
├── runs/                       # 单次 Harness 实验的默认输出目录
└── eval_runs/                  # 固定评测的默认输出目录，也保存已有研究实验结果
```

## 按流程读代码

| 想看的流程 | 入口 | 代码阅读顺序 |
| --- | --- | --- |
| 原版 TrajAgent | [`plan_agent_run.py`](../plan_agent_run.py) | [`task_plan/`](../task_plan/) → 对应阶段脚本 → [`UniEnv/`](../UniEnv/) |
| 单次 Harness 实验 | `python cli.py run` | [`orchestrator.py`](../harness/orchestrator.py) → [`loop.py`](../harness/loop.py) → [`experiment_tools.py`](../harness/experiment_tools.py) → [`libcity_backend.py`](../harness/libcity_backend.py) |
| 固定评测与配对对比 | `python -m eval_harness.runner` | [`suite.py`](../eval_harness/suite.py) → [`runner.py`](../eval_harness/runner.py) → [`report.py`](../eval_harness/report.py) |
| 轨迹诊断和外层 PO 策略演化 | `python -m traj_rsi`，再看 `python -m traj_rsi.evolution` | [`diagnosis.py`](../traj_rsi/diagnosis.py) → [`evolution.py`](../traj_rsi/evolution.py) 与 [`strategy.py`](../traj_rsi/strategy.py) → 固定评测调用 Harness |

## 到哪里看实验结果

| 想找什么 | 先打开哪个文件 |
| --- | --- |
| 单次运行的整体结果 | `runs/<run_id>/summary.json` |
| Optim Agent 每轮用了什么工具、为什么这样选 | 运行目录里的 `trace.jsonl`，按 `step_id` 关联状态快照、决策和工具结果 |
| 实际训练了哪些配置、得分多少 | 同一目录的 `ledger.jsonl`，用 `exp_id` 查看训练记录 |
| 检索或更新了哪些经验 | 同一目录的 `trace.jsonl` 和 `experience_memory.json`，分别看决策时的检索记录与运行保存的经验库 |
| 固定评测每个案例的结果 | 评测批次里的 `report.json` |
| RSI 每轮修改了什么、为何接纳或拒绝 | 从演化输出目录的 `study.json` 开始，按轮次打开 `patch.json` 和 `decision.json`，再看 `retained_policy.json` 确认保留的策略 |

数据可放在仓库外，通过 `--data-root` 指定数据目录，或用 `--formatted-input` 直接提供已格式化的签到 CSV。
