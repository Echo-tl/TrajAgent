# 模型卡片：ROTAN

**本轮实验**　下一地点预测 · 主指标 `Acc@5` ↑。另报 Recall@5 时单列结果。

**建议分区单位**　用户组。按用户 ID 分组，同一用户的窗口归入同组，组内按时间先后构造历史和预测目标。

- **任务大类**：轨迹预测（`Trajectory_Prediction`）
- **子任务**：下一地点预测（`Next_Location_Prediction`）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`（官方 NYC、TKY）、`Gowalla`（候选）
- **Baseline 角色**：POI 下一跳预测的**首选**模型（KDD 2024，OpenAlex 引用 68）。备选为 [GETNext](GETNext.md)。
- **论文模式与接入候选**：TrajAgent 论文未报告该模型，`baseline` / `da` / `po` / `joint` 均为接入候选。
- **评测指标**：`Acc@5`（越高越好）。代码另输出 Acc@1/10/20 与 MRR。
- **当前接入状态**：参考选型，尚未注册到当前 Harness。官方仓库：[ruiwenfan/ROTAN](https://github.com/ruiwenfan/ROTAN)。

---

## 一、原论文模型语义描述

ROTAN 先把时间编码成复数空间中的“旋转角度”，不同时段对应不同旋转。模型在全局 POI 转移图和个人历史签到中，分别计算“用户习惯”与“地点热度”随时间的旋转变化，再按目标到达时间把两者旋转对齐后打分，选出最可能的下一个 POI。POI 与时间嵌入由 RotatE 风格的知识图谱预训练得到，再接入 Transformer。它不依赖路网，属于轻量强基线。

---

## 二、输入数据与数据增强方式

- **输入格式**：`NYC_train.csv`、`NYC_val.csv` 这类签到表，含用户、POI、类别、经纬度和时间。可选的预训练 RotatE 嵌入（`entity_embedding.npy`、`relation_embedding.npy`）和 `entities.dict` 由 `KG/` 目录生成或下载。README 只列出 NYC、TKY、CA 三个数据集，未说明 CA 的原始来源。
- **预处理**：`short-traj-thres`（默认 2）丢弃过短轨迹。CA 数据集显存不足时，作者在 `old_train.py` 里把轨迹长度限制在 100 以内。
- **是否需要数据增强**：**不需要**。模型没有内置增强。TrajAgent 的签到增强（`da` / `joint`）可作为接入后的可选实验。若启用，增强只作用于训练会话，并且要先决定 KG 预训练嵌入是否按增强后的序列重建，默认应保持原训练集的嵌入不变，避免验证集信息泄漏。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 60（NYC、TKY、CA 三个脚本一致）。`param_parser.py` 的默认值为 200，被脚本覆盖 | [train_nyc.sh](https://github.com/ruiwenfan/ROTAN/blob/HEAD/train_nyc.sh)、[param_parser.py](https://github.com/ruiwenfan/ROTAN/blob/HEAD/param_parser.py) |
| 早停 | 无 patience 参数。按验证集得分保存最佳轮次（`best_score`） | [old_train.py](https://github.com/ruiwenfan/ROTAN/blob/HEAD/old_train.py) |
| batch / 优化器 | 128 / Adam，weight_decay 8e-4 | train_*.sh |
| 学习率 | 1e-3，前 10 轮 warmup（起点 1e-4），之后余弦衰减（timm `CosineLRScheduler`）。`param_parser.py` 默认 lr 为 2e-2，被脚本覆盖 | train_*.sh、old_train.py |
| 硬件要求 | GPU 显存不低于 24576 MB | [README](https://github.com/ruiwenfan/ROTAN/blob/HEAD/README.md) |
| 训练耗时 | README 与仓库均未给出。论文训练时长未核实 | — |

注意：官方脚本调用的是 `old_train.py`，不是 `train.py`。

---

## 四、可调超参数与含义说明

默认值取自 NYC 训练脚本，其余取自 `param_parser.py`。表中的合法范围是接入时建议的搜索范围，不是论文给出的。

| 参数名 | 类型 | 默认值 | 建议范围 | 含义与调参指导 |
|---|---|---|---|---|
| `poi-embed-dim` | `int` | `128` | `[16, 512]` | POI 嵌入维度。 |
| `user-embed-dim` | `int` | `128` | `[16, 512]` | 用户嵌入维度，刻画长期偏好。 |
| `time-embed-dim` | `int` | `64` | `[8, 128]` | 时间（旋转）嵌入维度。 |
| `cat-embed-dim` | `int` | `128` | `[8, 256]` | POI 类别嵌入维度。 |
| `node-attn-nhid` | `int` | `128` | `[16, 512]` | 节点注意力隐层维度。 |
| `transformer-nhid` | `int` | `1024` | `[128, 2048]` | Transformer 前馈层宽度。 |
| `transformer-nlayers` | `int` | `4` | `[1, 8]` | Transformer 层数。 |
| `transformer-nhead` | `int` | `2` | `[1, 8]` | 注意力头数。 |
| `transformer-dropout` | `float` | `0.3` | `[0, 1)` | Transformer Dropout，抑制过拟合。 |
| `neg-num` | `int` | `80` | `[10, 200]` | 负采样数。NYC 脚本为 80，TKY、CA 为 100，解析器默认 10。 |
| `time-units` | `int` | `96` | `{48, 96}` | 一天的时间槽数。96 对应 15 分钟，解析器默认 48。 |
| `batch` | `int` | `128` | `[4, 256]` | 批大小，受 24 GB 显存限制。 |
| `lr` | `float` | `0.001` | `(0, 0.1]` | 峰值学习率。 |
| `warmup-lr-init` | `float` | `0.0001` | `(0, 0.01]` | warmup 起点学习率。 |
| `weight_decay` | `float` | `0.0008` | `[0, 0.1]` | L2 权重衰减。 |

---

## 五、约束条件

1. 严禁用验证或测试集轨迹构建全局转移图和 KG 预训练嵌入。
2. 需要 POI 类别。Brightkite 和 Gowalla 原始签到表缺少类别，接入前须核实类别来源。
3. 复现 NYC 以外的数据集时，同步使用对应脚本中的 `neg-num` 与预训练嵌入路径。
4. 参数名保留连字符格式，与官方命令行一致。
