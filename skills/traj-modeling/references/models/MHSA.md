# 模型卡片：MHSA

**本轮实验**　下一地点预测 · 主指标 `Acc@5` ↑。另报 Recall@5 时单列结果。

**建议分区单位**　GeoLife 按停留点序列分组，Foursquare 按用户 ID 分组，组内按时间先后构造历史和预测目标。

- **任务大类**：轨迹预测（`Trajectory_Prediction`）
- **子任务**：下一地点预测（`Next_Location_Prediction`）
- **数据类别**：GPS 停留点序列（`gps`，默认）与签到轨迹（`checkin`）｜本地可执行数据集：`geolife`（**默认**，北京公开 GPS 停留点）、`foursquare`（NYC 签到，对齐 GETNext 冻结分区）；论文原用数据集：`GeoLife`、`GC`（Green Class，瑞士私有 GNSS 追踪数据），官方仓库 `lbsn` 分支另支持 `Foursquare`、`Gowalla`（`Gowalla` / `Brightkite` 为本地参考）
- **Baseline 角色**：当前开放候选中的下一地点预测**轻量首选**模型（*Transportation Research Part C: Emerging Technologies*, 2023，Vol. 156, 104315）。备选为 [GETNext](GETNext.md)。官方仓库：[mie-lab/location-prediction](https://github.com/mie-lab/location-prediction)，论文 [arXiv:2212.01953](https://arxiv.org/abs/2212.01953)。
- **论文模式与接入候选**：当前 Harness 在 `geolife/Beijing`（默认）与 `foursquare/NewYork` 均已接入 `baseline` 与 `po`；因模型不含全局转移图，`foursquare` 后续可直接扩展 `da` / `joint` 签到增强。
- **评测指标**：`Acc@5`（越高越好，单目标预测等价于 `Recall@5`，并附报 `Acc@1`、`Acc@10`、`MRR`）
- **当前接入状态**：`[已可执行]`（后端 `mhsa`，实现位于 `UniEnv/model_lib/MHSA/model.py`，训练入口 `harness/mhsa_train.py`：`geolife/Beijing` 默认复用 `geolife/TrajGPT` 与冻结分区 `_splits_v2/geolife_TrajGPT.json`，启用停留时长 `duration` 嵌入；`foursquare/NewYork` 共享 `_splits_v2/input_format/foursquare/GETNext` 及 `_splits_v2/foursquare_GETNext.json`，启用 POI 类别嵌入）

---

## 一、原论文模型语义描述

MHSA（Context-aware Multi-Head Self-Attention）是一种面向人类移动下一地点预测的**轻量化上下文感知 Transformer 编码器**。它将历史访问地点 ID、到达时间（半小时槽 + 星期几）、POI 类别与用户身份等模块化上下文特征统一映射到紧凑嵌入空间，加入正弦位置编码后，直接通过少量因果多头自注意力层（`TransformerEncoder`）与残差全连接头预测下一跳地点。相比 GETNext，MHSA **完全去掉了每批全图 GCN 传播和节点注意力矩阵构建**，也无需知识图谱预训练，显存更低、单轮训练显著更快。

---

## 二、输入数据与数据增强方式

- **输入格式**：代码自动识别两种 CSV 表头：
  1. **GeoLife 停留点序列（默认）**：`sequence_id, region_id, x, y, arrival_time, departure_time`，按北京时间（UTC+8）解析到达时间（半小时槽 + 星期）、**停留时长（30 分钟分桶 `duration` 嵌入）**与用户 ID 嵌入，并对超长训练序列按窗口 128 / 步长 8 切片；
  2. **Foursquare 签到序列**：`user_id, session_id, utc_time, poi_id, longitude, latitude, category`，自动启用到达时间、POI 类别与用户 ID 嵌入，关闭停留时长嵌入。
  所有用户、地点/POI 和类别词表严格仅在训练集上拟合，验证/测试集中的未见地点不计入命中，杜绝泄漏。
- **数据增强（DA）**：**默认不需要，也不含内置增强**。由于无全局转移图重建负担，如后续接入签到算子（见[数据增强说明](../da_operators.md)），在 `foursquare` 等不含停留时长的数据集上可直接对训练会话做 `da` / `joint` 试验。

---

## 三、官方训练预算与本地默认值

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 本地正式默认 20，校准 40，预筛 8（官方 YAML 按早停收敛） | [训练预算表](../../specs/training_budgets.json)、[mie-lab/location-prediction](https://github.com/mie-lab/location-prediction) |
| 早停 | `patience=5`（按验证集 `Acc@5` 跟踪最佳轮次） | `harness/mhsa_train.py` |
| batch size | 32（对齐官方 GeoLife 配置） | `UniEnv/etc/model_config/MHSA.json` |
| 优化器 / 学习率 | AdamW，`lr=1e-3`，`weight_decay=1e-6`，`ReduceLROnPlateau(factor=0.5, patience=2)` | `harness/mhsa_train.py` |
| 轻量结构默认 | `base_emb_size=32`、`nhead=8`、`num_encoder_layers=2`、`dim_feedforward=128`（对齐官方 GeoLife 配置） | `UniEnv/etc/model_config/MHSA.json` |

---

## 四、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/MHSA.json` 与 `skills/traj-modeling/specs/catalog.json`。

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `base_emb_size` | `int` | `32` | 地点与上下文融合后的主嵌入宽度，必须能被 `nhead` 整除。加宽可容纳更丰富的地点与时间组合模式，但也增加参数量与稀疏 POI 过拟合风险；缩窄可进一步提速。 |
| `nhead` | `int` | `8` | 多头自注意力头数，必须整除 `base_emb_size`。总宽度固定时，增加头数可并行关注多种时空依赖，但单头维度变窄；减少头数可保留更宽的单头表示。 |
| `num_encoder_layers` | `int` | `2` | Transformer 编码器堆叠层数。增加层数可拟合更高阶序列转移，但会增加计算耗时；减少层数更快且不易在小数据集上过拟合。 |
| `dim_feedforward` | `int` | `128` | 编码器前馈网络（FFN）隐层宽度。加宽提升非线性变换能力，但增加参数与显存；缩窄有利于保持轻量与正则化效果。 |
| `fc_dropout` | `float` | `0.2` | 输出残差全连接层的 Dropout 比例（编码器内部同步按一半比例正则化）。提高丢弃率可缓解过拟合，过高则削弱有效转移信号。 |
| `weight_decay` | `float` | `1e-06` | AdamW 权重衰减系数。加大衰减可抑制高频 POI 记忆和过拟合，过大则压低有效特征梯度。 |
| `lr` | `float` | `0.001` | 初始学习率。步长较大可加速早期收敛，但也可能震荡；较小步长利于精调，但在短预算下可能收敛不足。 |
| `batch_size` | `int` | `32` | 训练批大小。较大批次训练更稳且吞吐更高，但单轮更新次数减少；较小批次更新更频繁，波动可能略大。 |

---

## 五、约束条件

1. `base_emb_size` 必须能被 `nhead` 整除（由 `catalog.json` 的 `divisibility` 与 `MHSABackend` 双重校验）。
2. 所有用户、POI 与类别词表严格仅基于 `train.csv` 构建，严禁混入验证或测试集样本。
3. 评测指标 `Acc@5` 越高越好（`higher_is_better = true`）。
