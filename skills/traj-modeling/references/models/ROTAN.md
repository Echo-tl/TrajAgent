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

| 参数名 | 类型 | 默认值 | 建议范围 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `poi-embed-dim` | `int` | `128` | `[16, 512]` | POI 嵌入维度。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `user-embed-dim` | `int` | `128` | `[16, 512]` | 用户长期偏好嵌入维度。增加维度可能区分更细的个人偏好，也更容易记住少量历史记录。减少维度可缓解稀疏用户的过拟合，但可能弱化个体差异。 |
| `time-embed-dim` | `int` | `64` | `[8, 128]` | 时间（旋转）嵌入维度。较宽表示可容纳多种周期模式，也可能拟合偶然的时间波动。较窄表示可降低开销，但可能丢失细粒度时间差异。 |
| `cat-embed-dim` | `int` | `128` | `[8, 256]` | POI 类别嵌入维度。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `node-attn-nhid` | `int` | `128` | `[16, 512]` | 节点注意力隐层维度。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `transformer-nhid` | `int` | `1024` | `[128, 2048]` | Transformer 前馈层宽度。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `transformer-nlayers` | `int` | `4` | `[1, 8]` | Transformer 层数。增加层数可组合更复杂的特征，但训练更慢，短预算下可能收敛不足。减少层数可降低开销，但可能遗漏高阶关系。 |
| `transformer-nhead` | `int` | `2` | `[1, 8]` | Transformer 注意力头数。总宽度固定时，增加头数可并行建模更多关系，但每头维度变小。减少头数可保留更宽的单头表示，但关系分工可能减少。 |
| `transformer-dropout` | `float` | `0.3` | `[0, 1)` | Transformer Dropout 比例。提高丢弃率可能缓解过拟合，也可能削弱有效信号。降低丢弃率保留更多特征，但可能增加对训练样本的依赖。 |
| `neg-num` | `int` | `80` | `[10, 200]` | 负采样数量。增加采样可覆盖更多比较对象，但计算量和遇到噪声样本的机会也会增加。减少采样更省资源，但比较信号可能不足。 |
| `time-units` | `int` | `96` | `{48, 96}` | 一天的时间槽数，96 对应 15 分钟。增加时间槽可区分更短的时间段，但每槽样本更少。减少时间槽有利于汇集样本，但可能掩盖短时规律。 |
| `batch` | `int` | `128` | `[4, 256]` | 每步训练批大小，受显存预算限制。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `lr` | `float` | `0.001` | `(0, 0.1]` | 峰值学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `warmup-lr-init` | `float` | `0.0001` | `(0, 0.01]` | warmup 起点学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `weight_decay` | `float` | `0.0008` | `[0, 0.1]` | 权重衰减系数。加大衰减可限制权重增长，也可能压低有效特征的贡献。减小衰减放宽拟合空间，但可能加重过拟合。 |

---

## 五、约束条件

1. 严禁用验证或测试集轨迹构建全局转移图和 KG 预训练嵌入。
2. 需要 POI 类别。Brightkite 和 Gowalla 原始签到表缺少类别，接入前须核实类别来源。
3. 复现 NYC 以外的数据集时，同步使用对应脚本中的 `neg-num` 与预训练嵌入路径。
4. 参数名保留连字符格式，与官方命令行一致。
