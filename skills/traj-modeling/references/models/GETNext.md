# 模型卡片：GETNext

**本轮实验**　下一地点预测 · 主指标 `Acc@5` ↑。另报 Recall@5 时单列结果。

**建议分区单位**　用户组。按用户 ID 分组，同一用户的窗口归入同组，组内按时间先后构造历史和预测目标。

- **任务大类**：轨迹预测（`Trajectory_Prediction`）
- **子任务**：下一地点预测（`Next_Location_Prediction`）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`、`Brightkite`
- **Baseline 角色**：POI 下一跳预测的备选模型（SIGIR 2022，OpenAlex 引用 451）。首选为 [ROTAN](ROTAN.md)。官方仓库：[songyangco/GETNext](https://github.com/songyangco/GETNext)，论文 [arXiv:2303.04741](https://arxiv.org/abs/2303.04741)。
- **论文模式与接入候选**：TrajAgent 表 2 在 Foursquare、Brightkite 报告 `baseline` / `da` / `po` / `joint`。
- **评测指标**：`Acc@5`（越高越好）
- **当前接入状态**：参考选型，尚未注册到当前 Harness（原仓库脚本：`UniEnv/base_model/GETNext.sh`、`UniEnv/param_optimize/base_model/GETNext.sh`）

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

| 参数名 | 类型 | 默认值 | 合法范围 | 参数含义与调参指导 |
|---|---|---|---|---|
| `poi-embed-dim` | `int` | `128` | `[16, 512]` | POI 嵌入维度（含 GCN 输出维度），决定地点转移图特征表达力。 |
| `user-embed-dim` | `int` | `128` | `[16, 512]` | 用户嵌入维度，刻画个体长期偏好。 |
| `time-embed-dim` | `int` | `32` | `[8, 128]` | 时间编码嵌入维度，捕捉访问时间周期。 |
| `cat-embed-dim` | `int` | `32` | `[8, 128]` | POI 类别嵌入维度，增强稀疏地点的语义泛化。 |
| `batch` | `int` | `20` | `[4, 256]` | 训练批次大小，控制每次梯度更新样本量与显存占用。 |
| `lr` | `float` | `0.001` | `(0, 0.1]` | 初始学习率，影响 Transformer 收敛稳定性。 |
| `transformer-dropout` | `float` | `0.3` | `[0, 1)` | Transformer 编码器 Dropout 比例，抑制过拟合。 |
| `weight_decay` | `float` | `0.0005` | `[0, 0.1]` | L2 权重衰减系数，约束参数范数防止过拟合。 |

官方 `param_parser.py` 中还有以下参数，当前不在 PO 白名单内，复现论文时保持默认即可。

| 参数名 | 默认值 | 含义 |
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
