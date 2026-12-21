# 模型卡片：DeepMove

- **任务大类**：轨迹预测（`Trajectory_Prediction`）
- **子任务**：下一地点预测（`Next_Location_Prediction`）
- **当前实验数据**：Foursquare NewYork 签到轨迹（`foursquare / NewYork`，`checkin`）。
- **可用优化模式**：`baseline` / `da` / `po` / `joint`
- **评测指标**：TrajRSI 使用 Harness 结果键 `Recall@5` 选优，越高越好。辅助指标及套件见 [TrajRSI 实验入口](../../SKILL.md)。
- **当前接入状态**：`[已可执行]`（`specs/catalog.json` + `LibCityTrajectoryBackend`）

---

## 一、原论文模型语义描述

DeepMove 是面向**长且稀疏人类移动轨迹**的下一地点预测注意力循环网络模型。它采用双分支结构：用循环神经网络（RNN/GRU/LSTM）建模当前短期会话中的序列转移模式，同时通过历史注意力模块（Historical Attention）从用户的长周期历史轨迹中提取多尺度周期性规律（如工作日通勤、周末休闲）。在原论文与多组用户对比实验中，DeepMove 对高移动熵、高探索比例的非固定规律用户提升尤为显著，是签到轨迹下一地点预测最稳健的基准模型之一。

---

## 二、输入数据与数据增强方式

- **输入格式**：标准 8 列签到 CSV（`city, user, time, venue_id, utc_time, lon, lat, venue_cat_name`），经 `preprocess.traj_preprocess` 切分为按用户组织的会话序列及 `.geo` 坐标表。
- **数据增强（DA）**：默认使用论文同名的十项训练集算子。五项配置用于历史对照。 [增强算子](../da_operators.md)

---

## 三、可调超参数与含义说明

> 以下 8 个字段直接来自 `specs/catalog.json` 单一真源，由 `harness/profile.py` 编译为硬校验 Schema 并透传参数说明。

| 参数名 | 类型 | 默认值 | 合法范围 / 枚举 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `learning_rate` | `float` | `0.001` | `(0, 1]`（推荐 `0.0001–0.05`） | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `batch_size` | `int` | `32` | `[1, 256]`（常用 `16/32/64/128`） | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `dropout_p` | `float` | `0.5` | `[0, 1)`（推荐 `0.2–0.5`） | Dropout 比例。提高丢弃率可能缓解过拟合，也可能削弱有效信号。降低丢弃率保留更多特征，但可能增加对训练样本的依赖。 |
| `hidden_size` | `int` | `500` | `[1, 1024]` | 循环网络隐层维度，控制序列转移建模容量。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `loc_emb_size` | `int` | `500` | `[1, 1024]` | POI 位置嵌入维度，决定离散地点表征能力。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `tim_emb_size` | `int` | `10` | `[1, 128]` | 时间槽嵌入维度，用于刻画多尺度周期出行规律。较宽表示可容纳多种周期模式，也可能拟合偶然的时间波动。较窄表示可降低开销，但可能丢失细粒度时间差异。 |
| `rnn_type` | `str` | `"LSTM"` | `["LSTM", "GRU"]` | 循环编码器单元类型。LSTM 的独立记忆状态可能有利于保留长程信息，但计算开销较高。GRU 结构较简，可能更快收敛，但对复杂依赖的表达可能受限。 |
| `attn_type` | `str` | `"dot"` | `["dot", "general"]` | 历史注意力打分机制类型。dot 直接比较向量，计算简单但依赖表示空间对齐。general 通过可学习映射调整匹配关系，但引入额外参数和过拟合风险。 |

---

## 四、约束条件

1. `overrides` 仅允许包含上述 8 个白名单参数，禁止传入 `max_epoch`、`optimizer` 等未开放字段。
2. 数值型参数严格校验类型（不允许字符串隐式转换）与 `allow_inf_nan=False`。
3. 每次 PO 提案至少提交一个非空覆盖值。启用单步变更护栏（`max_effective_changes=1`）时，按有效 PO 父配置判定恰好一项变化。

## 上游对照

TrajAgent 表 2 报告了 Foursquare 和 Brightkite 上的 `Acc@5`。比较结果时先核对样本和统计口径。 [TrajAgent 表 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=7)
