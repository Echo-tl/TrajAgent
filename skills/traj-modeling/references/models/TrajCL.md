# 模型卡片：TrajCL

**本轮实验**　轨迹检索 · 主指标 `Hit@5` ↑。核对 Hit@5 与上游 HR@5 的定义后再映射结果键。

**建议分区单位**　查询轨迹组。按查询轨迹 ID 分组。固定候选库、相关性标注和自匹配排除规则，封存终测查询及其标注。

- **任务大类**：轨迹检索（`Trajectory_Retrieval`）
- **子任务**：轨迹相似度检索（`Trajectory_Retrieval`）
- **数据类别**：GPS 轨迹（`gps`）｜推荐数据集：`Porto`、`Chengdu`
- **Baseline 角色**：GPS 轨迹检索的**首选**模型（ICDE 2023，OpenAlex 引用 163），完全不依赖路网。备选为 [TrajGAT](TrajGAT.md)。官方仓库：[changyanchuan/TrajCL](https://github.com/changyanchuan/TrajCL)，论文 [arXiv:2210.05155](https://arxiv.org/abs/2210.05155)。作者在 README 里推荐其后续工作 TSMini，但飞书基线表指定的是 TrajCL。
- **论文模式与接入候选**：模型论文报告在 Porto、Chengdu 上的检索实验；当前 Harness 已在 `porto` 与 `chengdu` 接入 `baseline` 与 `po`。
- **评测指标**：主指标 `Hit@5`（越高越好，等价于 `HR@5`），附报 `Hit@1`、`Hit@10`、`MRR`、`MeanRank`。
- **当前接入状态**：`[已可执行]`（`porto` / `chengdu`，后端 `trajcl`，上游源码已随仓库放在 `UniEnv/model_lib/TrajCL`，可用环境变量 `TRAJCL_SOURCE` 改用其他版本，冻结分区 `_splits_v2/{porto,chengdu}_TrajCL.json`，单组外层 40% 整体验证）

---

## 一、原论文模型语义描述

TrajCL（Contrastive Trajectory Learning）是面向**GPS 轨迹相似度计算与高效检索**的自监督对比学习表征模型。它采用双特征自注意力（Dual-Feature Self-Attention）Transformer 架构，同时编码轨迹的**空间几何特征**与**网格结构特征**，并通过专门设计的轨迹对比增强视图（如点掩码、子轨迹截断、空间偏移等）进行自监督对比训练，使几何与语义相近的轨迹在向量空间中距离更近。训练完成后，可将任意 GPS 轨迹编码为定长稠密向量，用于快速 Top-K 相似轨迹检索。

---

## 二、输入数据与数据增强方式

- **输入格式**：连续采样的 GPS 坐标轨迹（经空间网格划分后同时输入空间坐标与结构网格特征，典型数据集为 `Porto`、`Chengdu`）。论文实验数据为 Porto、成都、西安和德国（用户提交轨迹，约 17 万条），预处理保留 20 至 200 个点的轨迹（[论文](https://arxiv.org/abs/2210.05155)）。
- **数据增强（DA）**：**不需要外部增强，增强是模型内置的**。训练时对同一条轨迹生成两个视图，默认视图一为点掩码（`mask`，`traj_mask_ratio` 0.3），视图二为子轨迹裁剪（`subset`，保留比例 `traj_subset_ratio` 0.7）。另有简化（`simplify`，`traj_simp_dist` 100 米）、平移（`shift`，`traj_shift_dist` 200 米）和恒等（`straight`）三种变换可选，见 `utils/traj.py`。接入候选的 `po` 针对其 Transformer 与表征维度，也可以把视图组合与比例当作调参对象，不要再叠加外部轨迹增强。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 最多 20 | [config.py](https://github.com/changyanchuan/TrajCL/blob/HEAD/config.py)、[论文](https://arxiv.org/abs/2210.05155) |
| 早停 | 连续 5 轮损失无改善即停（`trajcl_training_bad_patience`） | config.py、论文 |
| batch size | 128 | config.py |
| 优化器 / 学习率 | Adam，lr 0.001，每 5 轮衰减一半（`gamma` 0.5） | config.py、论文 |
| 对比学习 | MoCo 队列 2048，温度 0.05，投影维度为序列嵌入维度的一半 | config.py |
| 微调（拟合启发式距离） | 30 轮，patience 10，lr 1e-4，weight_decay 1e-4 | config.py |
| 轨迹长度与网格 | 保留 20 到 200 点的轨迹，网格边长 100 米，网格缓冲 500 米 | config.py |
| 硬件 | 32 核 Intel Xeon、NVIDIA Tesla V100、64 GB 内存 | 论文实验节 |
| 训练耗时 | Porto、训练集 10 万条时约 181 秒一轮，18 轮累计约 3275 秒，约 55 分钟 | 论文图 5(a) |

运行：`python train.py --dataset porto`。依赖 PyTorch Geometric 系列包，旧版 PyTorch 下安装容易失败，README 的 FAQ 给了按轮子安装的办法。

---

## 四、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/TrajCL.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 合法枚举 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `trans_attention_head` | `int` | `2` | `[2, 4]` | 双特征注意力头数，必须整除 embedding_dim。总宽度固定时，增加头数可并行建模更多关系，但每头维度变小。减少头数可保留更宽的单头表示，但关系分工可能减少。 |
| `trans_attention_dropout` | `float` | `0.1` | `[0.05, 0.1, 0.15]` | Transformer 注意力 Dropout 率。提高丢弃率可能缓解过拟合，也可能削弱有效信号。降低丢弃率保留更多特征，但可能增加对训练样本的依赖。 |
| `trans_attention_layer` | `int` | `2` | `[1, 2, 3, 4]` | Transformer 编码器层数。增加层数可组合更复杂的特征，但训练更慢，短预算下可能收敛不足。减少层数可降低开销，但可能遗漏高阶关系。 |
| `embedding_dim` | `int` | `128` | `[32, 64, 128, 256]` | 空间与结构特征的联合嵌入维度，也是检索向量宽度。必须能被 trans_attention_head 整除。增大维度可能保留更多轨迹细节，但也增加检索存储、计算和过拟合风险。减小维度可能过滤噪声、降低成本，也可能混淆形状相近的轨迹。 |

官方 `config.py` 的默认值与上表（本地 UniEnv 配置）不同：`trans_attention_head` 为 4、`seq_embedding_dim` 为 256、`trans_attention_dropout` 为 0.1、`trans_attention_layer` 为 2。复现论文数字以官方值为准。

---

## 五、约束条件

1. **硬结构约束**：`embedding_dim % trans_attention_head == 0`。当前候选维度均不能被 3 整除，故搜索枚举保留 2、4。 [TrajCL 实现](https://github.com/changyanchuan/TrajCL/blob/HEAD/model/dual_attention.py#L23-L33)
2. 仅适用于 `gps` 轨迹相似度检索与向量表征任务；PO 属于接入候选。
3. 按检索实验设置选指标并保留其方向。 [TrajCL 论文 §V](https://people.eng.unimelb.edu.au/jianzhongq/papers/ICDE2023_TrajCL.pdf#page=7)
