# 模型卡片：TrajBERT

- **任务大类**：轨迹恢复（`Trajectory_Recovery`）
- **子任务**：稀疏轨迹恢复（`Trajectory_Recovery`）
- **数据类别**：GPS 轨迹（`gps`）｜推荐数据集：`Porto`、`Chengdu`
- **论文模式与接入候选**：TrajAgent 表 1 在 Porto 报告 `baseline` / `po`，表 7 在 Porto、Chengdu 另报告 `joint`。
- **评测指标**：`MAE`（位置恢复误差，**越低越好**）
- **当前接入状态** Porto 和 Chengdu 均支持 `baseline`、`po`。当前 AugMove 实现用连续坐标投影和双向 BERT 回归缺失坐标。仅训练集可见点参与坐标标准化，按缺失点原坐标计算 MAE（度）。

---

## 一、原论文模型语义描述

TrajBERT 是基于 **BERT 双向掩码语言模型范式** 的轨迹恢复框架，专门用于从低采样率、稀疏或存在隐式缺失的观测轨迹中重建高密度完整轨迹。它将离散化/网格化后的轨迹点编码为序列 token，借助多层双向 Transformer 编码器捕捉上下文空间与时间双侧依赖，并引入**跨阶段时间精化（Cross-stage Temporal Refinement）**与**时空感知损失函数**，在多类稀疏 GPS 轨迹恢复任务上显著优于传统插值与单向 RNN 方法。

---

## 二、输入数据与数据增强方式

- **输入格式**：预制 NPZ 中的 traj、attn_mask、miss_mask、miss_label。
- **数据增强（DA）**：用掩码缺失点构造恢复监督。TrajAgent 表 7 的 JO 属于独立实验配置，复现时核实 GPS 增强与监督标签。

---

## 三、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/TrajBERT.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 合法范围 | 参数含义与调参指导 |
|---|---|---|---|---|
| `hidden_size` | `int` | `128` | `[32, 512]`（常用 `64/128/256`） | BERT 隐层与位置嵌入维度；较大维度能捕捉复杂空间位置关系，但过大在稀疏轨迹上易过拟合。 |
| `num_attention_heads` | `int` | `4` | `[1, 16]`（常用 `2/4/8`） | 多头自注意力头数；对规则出行模式通常 2–4 头已足够，过多头数可能降低泛化能力。 |
| `num_hidden_layers` | `int` | `2` | `[1, 8]`（常用 `2/3/4`） | Transformer 编码器堆叠层数，需在模型容量与防过拟合之间权衡。 |

---

## 四、约束条件

1. **硬结构约束**：`hidden_size` 必须能被 `num_attention_heads` 整除（`hidden_size % num_attention_heads == 0`），否则 Transformer 多头切分会直接报错。
2. 仅适用于 `gps` 轨迹恢复任务，指标 `MAE` 越低越好（`higher_is_better = false`）。
3. PO 提案应将覆盖值与基础配置合并后校验整除规则。
