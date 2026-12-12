# 模型卡片：TrajCL

- **任务大类**：轨迹检索（`Trajectory_Retrieval`）
- **子任务**：轨迹相似度检索（`Trajectory_Retrieval`）
- **数据类别**：GPS 轨迹（`gps`）｜推荐数据集：`Porto`、`Chengdu`
- **论文模式与接入候选**：模型论文报告在 Porto、Chengdu 上的检索实验，`po` 为待验证接入候选。
- **评测指标**：模型论文的独立检索用平均排名（越低越好），微调检索用 `HR@5`（越高越好）。旧 UniEnv 读取 `Hit@5`。
- **当前接入状态**：参考选型，尚未注册到当前 Harness（原仓库脚本：`UniEnv/param_optimize/base_model/TrajCL.sh`）

---

## 一、原论文模型语义描述

TrajCL（Contrastive Trajectory Learning）是面向**GPS 轨迹相似度计算与高效检索**的自监督对比学习表征模型。它采用双特征自注意力（Dual-Feature Self-Attention）Transformer 架构，同时编码轨迹的**空间几何特征**与**网格结构特征**，并通过专门设计的轨迹对比增强视图（如点掩码、子轨迹截断、空间偏移等）进行自监督对比训练，使几何与语义相近的轨迹在向量空间中距离更近。训练完成后，可将任意 GPS 轨迹编码为定长稠密向量，用于快速 Top-K 相似轨迹检索。

---

## 二、输入数据与数据增强方式

- **输入格式**：连续采样的 GPS 坐标轨迹（经空间网格划分后同时输入空间坐标与结构网格特征，典型数据集为 `Porto`、`Chengdu`）。
- **数据增强（DA）**：模型内训练构造对比视图。接入候选的 `po` 针对其 Transformer 与表征维度。

---

## 三、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/TrajCL.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 合法枚举 | 参数含义与调参指导 |
|---|---|---|---|---|
| `trans_attention_head` | `int` | `2` | `[2, 4]` | 双特征 Transformer 多头注意力头数，决定并行关注不同时空子空间的能力。 |
| `trans_attention_dropout` | `float` | `0.1` | `[0.05, 0.1, 0.15]` | Transformer 注意力层的 Dropout 比例，用于正则化防止检索表征过拟合。 |
| `trans_attention_layer` | `int` | `2` | `[1, 2, 3, 4]` | Transformer 编码器层数；更深层数可融合长轨迹全局结构，但会显著增大编码延迟。 |
| `embedding_dim` | `int` | `128` | `[32, 64, 128, 256]` | 空间与结构特征联合嵌入维度（也是最终检索向量维度）；增大可提升细粒度区分度，同时增加检索存储与计算开销。 |

---

## 四、约束条件

1. **硬结构约束**：`embedding_dim % trans_attention_head == 0`。当前候选维度均不能被 3 整除，故搜索枚举保留 2、4。 [TrajCL 实现](https://github.com/changyanchuan/TrajCL/blob/master/model/dual_attention.py#L23-L33)
2. 仅适用于 `gps` 轨迹相似度检索与向量表征任务；PO 属于接入候选。
3. 按检索实验设置选指标并保留其方向。 [TrajCL 论文 §V](https://people.eng.unimelb.edu.au/jianzhongq/papers/ICDE2023_TrajCL.pdf#page=7)
