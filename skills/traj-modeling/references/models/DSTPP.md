# 模型卡片：DSTPP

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

---

## 四、约束条件

1. 仅适用于 `time_series` 时空事件点过程数据，不可用于离散 POI 签到预测或路网匹配。
2. 优化模式限定为 `po` 或 `baseline`。
3. 目录指标 `MAE` 越低越好（`higher_is_better = false`）。
