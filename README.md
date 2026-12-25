# TrajRSI：让轨迹模型的调参过程自我改进

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

TrajRSI 在 TrajAgent 的基础上加了两层循环：

- **内层：** 大模型给一个轨迹模型调参。每次搜索默认 4 步，每步改参数、训练、看内层验证分数，再决定下一步。
- **外层：** 大模型查看这些搜索记录，改进内层做决定的方式，得到新的**策略**（搜索规则和指导）。同时把实测过的修改整理成**记忆**。

策略说的是“该怎么搜”，记忆说的是“哪些修改试过、效果如何”。

## 相对 V1 改了什么

V1 指提交 `3a1b521`。整体流程不变：多种子开局探索、诊断、最多三个提案、完整搜索竞争、新种子复核、写回记忆。改的是每一步怎么判断。

| 环节 | V1 | 现在 |
|-|-|-|
| 接受门槛 | 只看复核：三个种子里多数变好，且平均提升大于一倍标准误 | 复核平均提升为正，且竞争加复核六对的平均提升大于两倍标准误 |
| 复核 | 竞争第一名一定进入复核 | 只有比参照好的候选才复核，并提前留好复核的训练预算 |
| 配对比较 | 参照和候选每一步都各自询问大模型 | 候选先沿用参照的决定，直到新策略第一次改变决策条件，减少大模型随机性的影响 |
| 调参起点 | 每次都从固定的初始配置改 | 从目前最好的配置接着改 |
| 无效修改 | 重复或不合规的修改直接浪费一步 | 把错误返回一次，允许在同一步内改正 |
| 提案依据 | 可能是记忆更新前的旧搜索记录 | 记忆更新后，先用现有策略带新记忆搜三个单独的种子，再诊断和提案 |
| 提案检查 | 不改变任何决定的规则也可能进入训练 | 训练前用已有记录重放，什么都不改变的提案直接退回 |
| 三个候选位 | 共用同一套提示词，一个放弃，后面的就不再提 | 分工为修补失败、设计完整策略、自由探索，各自可以单独放弃 |

**记忆**

- 每次训练还会和之前所有只差一个参数的配置比较。有害的修改不会因为仍好于初始配置，就被记成有效。
- 同一个修改在至少两种起点、三个种子上结论一致，才总结成通用规则。
- 检索时优先给出适用于当前最好配置的经验，并跳过已经试过的修改。
- 没有产生新策略的轮次，也会继续积累记忆。

**稳定性和速度**

- API 余额用完（HTTP 402）时原地等待，充值后自动继续，最多等 24 小时。
- 一个开局探索分支失败，不再中断整个实验。
- MulT-TTE 的输入改为批量处理。

### 目前的结果

封存测试集，同时使用策略和记忆，三个种子的均值：

| 任务 | 指标 | V1 | 后续版本 |
|-|-|-|-|
| S2TUL，Foursquare NewYork | Acc@5 | 0.8105 | 0.8170 |
| TrajCL，Porto | Hit@5 | 0.9625 | 0.9687 |

- 后续版本的成绩来自 V1 到当前提交之间的开发版本，当前提交还没有跑完完整实验。
- 提升来自记忆。不用记忆时，新策略对 TrajCL 有帮助（0.9030 到 0.9448）；用上记忆后没有额外提升。S2TUL 那次运行没有接受新策略。
- 只有三个种子，提升也不到 0.01，只能说明方向，还不能算定论。

## 运行流程

```mermaid
flowchart TD
    A[开局：3 个种子的普通搜索，加 2 个探索分支] --> B{上次搜索后记忆更新过吗？}
    B -- 是 --> C[现有策略带新记忆，搜 3 个单独的种子]
    B -- 否 --> D[诊断]
    C --> D
    D --> E[提案：修补、完整策略、探索]
    E --> F[用已有记录重放]
    F -- 什么都没改变 --> E
    F -- 有效 --> G[竞争：3 个种子完整搜索]
    G -- 第一名有提升 --> H[复核：3 个新种子]
    G -- 没有提升 --> J[保留原策略]
    H -- 通过门槛 --> I[接受新策略]
    H -- 没通过 --> J
    I --> K[写回记忆]
    J --> K
    K -- 最多 3 轮 --> B
    K --> L[冻结策略和记忆，进入终测]
```

## 快速开始

需要 Python 3.9 或以上、Pydantic 2、`openai`，以及所选模型的训练依赖。

```bash
export TRAJAGENT_LLM_BASE_URL=https://your-endpoint
export TRAJAGENT_LLM_API_KEY=...
```

运行一次进化实验：

```bash
python cli.py evolve --model S2TUL --dataset foursquare --city NewYork --mode po \
  --llm-model MODEL --data-root /path/to/data --gpu-id 0 --output-dir runs/s2tul
```

跑 TrajCL 时改用 `--model TrajCL --dataset porto --city Porto`。`--parallel` 设置同时在一张 GPU 上跑几个训练，`--search-turns` 设置每次搜索的步数。

实验结束后，用冻结的结果跑终测。`--ablation` 会跑全部四组：

```bash
python -m traj_rsi.final --ablation --workflow /path/to/workflow.json --data-root /path/to/data
```

| 组 | 策略 | 记忆 |
|-|-|-|
| A | 初始 | 无 |
| B | 新 | 无 |
| C | 初始 | 有 |
| D | 新 | 有 |

如果没有接受新策略，B 直接使用 A 的结果，D 直接使用 C 的结果。

目前不支持断点恢复：进程退出后要从头跑。等待 API 充值只在进程还在时有效。

## 输出文件

| 文件 | 内容 |
|-|-|
| `workflow.json` | 最终状态，冻结的策略和记忆的校验值 |
| `study.json` | 每轮的判断和剩余训练预算 |
| `round-NN-candidates.json` | 提案、被退回的尝试、竞争和复核分数 |
| `trajectory_diagnosis_round_N.json` | 交给提案模型的诊断 |
| `online_experiences_round_N.json` | 每轮结束后的记忆 |
| `trace.jsonl`、`llm_calls.jsonl` | 内层每一步的决定，以及大模型的完整输入输出 |

## 代码结构

| 路径 | 作用 |
|-|-|
| [`cli.py`](cli.py) | 命令行入口 |
| [`harness/`](harness) | 内层循环、工具、搜索规则、记忆检索、训练后端 |
| [`traj_rsi/`](traj_rsi) | 诊断、提案、竞争、记忆写回、终测 |
| [`eval_harness/`](eval_harness) | 固定评测集、单次运行、报告 |
| [`skills/traj-modeling/`](skills/traj-modeling) | 模型目录和参数范围 |
| [`UniEnv/`](UniEnv) | 模型实现 |
| [`tests/`](tests) | 测试，运行 `python -m pytest tests` |

## 更多文档

- [详细用法（英文）](docs/usage.md)：单次运行、其他模型、评测、策略发布和回滚，以及原 TrajAgent 的流程、数据格式和引用方式
- [项目结构](docs/project_structure_zh.md)
