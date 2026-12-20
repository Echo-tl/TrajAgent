# 模型卡片：DSTPP

> [TrajRSI 训练预算](../../specs/training_budgets.json) · Earthquake 校准上限 100，预筛 1，正式 5，正式阶段暂未启用早停，PO 最多 2 次决策。新版固定 30 条内层和 4 组各 5 条外层，终测单独评估。旧版按历史协议读取 950 / 50 / 50 条事件序列，校准使用整份验证集。演化沿原顺序将验证集分成 13、13、12、12 条，没有独立内层验证集。正式输入应另核查事件窗口是否跨集重叠。

- **任务大类**：轨迹生成（`Trajectory_Generation`）
- **子任务**：时空点过程生成（`Trajectory_Generation`）
- **数据类别**：时空事件序列（`time_series`）｜推荐数据集：`Earthquake`
- **论文模式与接入候选**：TrajAgent 表 1 在 Earthquake 报告 `baseline` / `po`。
- **评测指标**：TrajAgent 表 1 与旧 UniEnv 使用 `MAE`，越低越好。
- **当前接入状态** Earthquake 支持 `baseline`、`po`。使用 100 步条件扩散采样下一个事件。主指标是原始时间单位的相邻事件时间间隔 MAE，另报坐标欧氏距离。归一化仅拟合训练集。

---

## 一、原论文模型语义描述

DSTPP（Diffusion Spatio-Temporal Point Process）是一种基于**去噪扩散模型与 Transformer** 的时空点过程建模与生成框架。相比假设固定参数形式（如经典 Hawkes 过程）的传统点过程方法，DSTPP 借助扩散生成机制联合刻画复杂非参数化的时空耦合条件分布，能够在地震事件、共享单车需求、疫情传播等不规则时空事件序列上同时实现高精度的事件时刻与空间位置生成及预测。在 TrajAgent 表 1 的 `Earthquake` 基准上，经 PO 优化后 MAE 相对基线降低了 `22.27%`。

---

## 二、输入数据与数据增强方式

- **输入格式**：时空事件序列 `[(timestamp, x, y), ...]`（如 `Earthquake` 地震时空事件记录）。
- **数据增强（DA）**：当前提供基线及 PO 训练，输入为原始事件序列。

---

## 三、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/DSTPP.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 合法枚举 | 参数含义与调参指导 |
|---|---|---|---|---|
| `batch_size` | `int` | `64` | `[32, 64, 128, 256]` | 每次迭代的训练样本数，影响扩散训练梯度方差与收敛速度。 |
| `d_inner` | `int` | `64` | `[32, 64, 128, 256]` | Transformer 前馈内部层（FFN）维度；更大维度提升时空分布表达力，但小数据集上易过拟合。 |
| `n_layers` | `int` | `4` | `[2, 3, 4, 5]` | Transformer 编解码块层数；层数增加可捕捉更长程的事件交互依赖，同时增加计算开销与过拟合风险。 |
| `learning_rate` | `float` | `1e-3` | `[1e-4, 5e-3]` | AdamW 学习率。扩散训练对步长敏感，过大损失易发散（非有限损失会判为训练失败），过小在固定预算内欠拟合。 |
| `dropout` | `float` | `0.1` | `[0, 0.3]` | Transformer 编码器 Dropout 比例；事件数较少时可适当调高。 |
| `weight_decay` | `float` | `0.01` | `[0, 0.1]` | AdamW 解耦权重衰减。 |

**固定不开放**：epochs 由 Harness 统一预算控制；`d_model`（64）、注意力头数（4）、`d_k/d_v`（16）、扩散步数（100）和 `d_rnn`（256）相互耦合或直接决定采样成本，因此保持写死。

---

## 四、约束条件

1. 仅适用于 `time_series` 时空事件点过程数据，不可用于离散 POI 签到预测或路网匹配。
2. 优化模式限定为 `po` 或 `baseline`。
3. 目录指标 `MAE` 越低越好（`higher_is_better = false`）。
