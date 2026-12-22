# 模型卡片：GETNext

**本轮实验**　下一地点预测 · 主指标 `Acc@5` ↑。另报 Recall@5 时单列结果。

**建议分区单位**　用户组。按用户 ID 分组，同一用户的窗口归入同组，组内按时间先后构造历史和预测目标。

- **任务大类**：轨迹预测（`Trajectory_Prediction`）
- **子任务**：下一地点预测（`Next_Location_Prediction`）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`、`Brightkite`
- **Baseline 角色**：当前开放候选中的 POI 下一跳预测**首选**模型（SIGIR 2022，OpenAlex 引用 451；历史参考首选 [ROTAN](ROTAN.md) 暂未启用）。官方仓库：[songyangco/GETNext](https://github.com/songyangco/GETNext)，论文 [arXiv:2303.04741](https://arxiv.org/abs/2303.04741)。
- **论文模式与接入候选**：TrajAgent 表 2 在 Foursquare、Brightkite 报告 `baseline` / `da` / `po` / `joint`；当前 Harness 在 `foursquare/NewYork` 已接入 `baseline` 与 `po`（`brightkite` 与签到 `da`/`joint` 为参考待扩展）。
- **评测指标**：`Acc@5`（越高越好，单目标预测等价于 `Recall@5`，并附报 `Acc@1`、`Acc@10`、`MRR`）
- **当前接入状态**：`[已可执行]`（`foursquare/NewYork`，后端 `getnext`，上游源码已随仓库放在 `UniEnv/model_lib/GETNext`，可用环境变量 `GETNEXT_SOURCE` 改用其他版本，隔离数据 `_splits_v2/input_format/foursquare/GETNext`，对齐 TrajAgent `threshold=500 / user_freq>=10 / loc_freq>=10` 仅训练集拟合，冻结分区 `_splits_v2/foursquare_GETNext.json`，60% Inner 280 用户 + 40% 单组 Outer 187 用户）

---

## 一、原论文模型语义描述

GETNext（Graph Enhanced Transformer for Next POI Recommendation）是一种融合**全局轨迹流图（Global Trajectory Flow Graph）**与 **Transformer** 的下一兴趣点推荐模型。它首先在全部用户的历史转移上构建全局 POI 转移图，利用图卷积网络（GCN）学习包含群体共性转移规律的 POI 嵌入；随后在 Transformer 架构中将全局转移特征、用户长期偏好、短期轨迹序列以及时间与类别时空上下文统一融合，预测下一个访问的 POI。当数据中存在明显的群体公共移动走廊和 POI 类别规律时，GETNext 通常显著优于纯局部序列模型。

---

## 二、输入数据与数据增强方式

- **输入格式**：签到轨迹序列（含 `user_id`、`poi_id`、`category`、`timestamp`、`lon/lat`），并需基于训练集构建全局 POI 转移邻接图（注意：构图不得混入验证/测试集边以防泄漏）。
- **数据增强（DA）**：**模型不内置增强，也不强制需要**。TrajAgent 表 2 报告了签到增强带来的收益，所以 `da` / `joint` 是可选实验。接入时先划分训练集，再从训练轨迹构建转移图与增强输入，增强后须重建全局转移图，避免图与训练序列不一致。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 200（论文三个数据集相同；README 示例命令同为 200） | [论文](https://arxiv.org/abs/2303.04741)、[README](https://github.com/songyangco/GETNext/blob/HEAD/README.md) |
| 早停 | 无 patience 参数。学习率用 `ReduceLROnPlateau`（`lr-scheduler-factor` 0.1），按验证集指标跟踪最佳轮次 | [train.py](https://github.com/songyangco/GETNext/blob/HEAD/train.py) |
| batch size | 论文与 `param_parser.py` 默认 20；README 示例为 16 | 论文、param_parser.py |
| 优化器 | Adam，lr 1e-3，weight_decay 5e-4 | 论文 |
| Dropout | GCN 与 Transformer 均为 0.3 | 论文 |
| 硬件 | AMD Ryzen 9 5900X CPU 加 NVIDIA GeForce RTX 3090 | 论文 |
| 训练耗时 | 论文与仓库均未给出。训练时长未核实 | — |
| 依赖 | torch 1.7.1、numpy 1.19.2、pandas 1.1.5 | README |

官方运行顺序：先解压 `dataset/NYC.zip`，运行 `build_graph.py` 构建全局轨迹流图，再运行 `train.py`。

---

## 四、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/GETNext.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 合法范围 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `poi-embed-dim` | `int` | `128` | `[16, 512]` | 全局转移图 GCN 输出的 POI 嵌入维度。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `user-embed-dim` | `int` | `128` | `[16, 512]` | 用户长期通用偏好嵌入维度。增加维度可能区分更细的个人偏好，也更容易记住少量历史记录。减少维度可缓解稀疏用户的过拟合，但可能弱化个体差异。 |
| `time-embed-dim` | `int` | `32` | `[8, 128]` | 时间上下文嵌入维度。较宽表示可容纳多种周期模式，也可能拟合偶然的时间波动。较窄表示可降低开销，但可能丢失细粒度时间差异。 |
| `cat-embed-dim` | `int` | `32` | `[8, 128]` | POI 类别语义嵌入维度。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `batch` | `int` | `20` | `[4, 256]` | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `lr` | `float` | `0.001` | `(0, 0.1]` | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `transformer-dropout` | `float` | `0.3` | `[0, 1)` | Transformer 编码器 Dropout 率。提高丢弃率可能缓解过拟合，也可能削弱有效信号。降低丢弃率保留更多特征，但可能增加对训练样本的依赖。 |
| `weight_decay` | `float` | `0.0005` | `[0, 0.1]` | 权重衰减系数。加大衰减可限制权重增长，也可能压低有效特征的贡献。减小衰减放宽拟合空间，但可能加重过拟合。 |

官方 `param_parser.py` 中还有以下参数，当前不在 PO 白名单内，复现论文时保持默认即可。

| 参数名 | 默认值 | 作用、可能收益与风险 |
|---|---|---|
| `transformer-nhid` | `1024` | Transformer 前馈层宽度 |
| `transformer-nlayers` / `transformer-nhead` | `2` / `2` | Transformer 层数与头数 |
| `gcn-nhid` / `gcn-dropout` | `[32, 64]` / `0.3` | 全局转移图 GCN 隐层与 Dropout |
| `node-attn-nhid` | `128` | 节点注意力隐层维度 |
| `time-units` | `48` | 一天切成 48 个半小时槽 |
| `time-loss-weight` | `10` | 下一次签到时间回归损失的缩放系数 |
| `lr-scheduler-factor` | `0.1` | 学习率衰减系数 |
| `short-traj-thres` | `2` | 过滤过短轨迹的阈值 |

---

## 五、约束条件

1. GETNext 接口需要 POI 类别。Brightkite 原始字段缺少类别，复现论文组合前核实预处理采用的类别来源或填充值。
2. 全局转移图必须在训练集切分后单独构建，严禁使用验证/测试集轨迹构图。
3. 参数名保留连字符格式（如 `poi-embed-dim`、`transformer-dropout`），与原模型 CLI 参数严格对应。
