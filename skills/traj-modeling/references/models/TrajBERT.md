# 模型卡片：TrajBERT

> [TrajRSI 训练预算](../../specs/training_budgets.json) · Porto、成都校准上限 120，预筛 30，正式 80，早停 10。PO 决策上限分别为 2 和 4。每城训练归档 16,000 条，固定种子 42 留出 1,600 条，校准和正式演化用其中 960 条做内层验证，640 条分四组做外层演化。独立测试归档 4,000 条。以上为历史协议，需另核实输入文件。

**本轮实验**　轨迹恢复 · 主指标 `MAE` ↓。按固定种子 42 从训练归档留出 10% 轨迹做验证。其中 60%（960 条）用于内层早停和参数选择，40%（640 条）均分为四个演化组。原始 4,000 条测试轨迹封存。

**建议分区单位**　轨迹序列组。先划分原始轨迹，再构造缺失点。同一轨迹的掩码版本归入同组，父策略与候选使用相同缺失位置。

- **任务大类**：轨迹恢复（`Trajectory_Recovery`）
- **子任务**：稀疏轨迹恢复（`Trajectory_Recovery`）
- **数据类别**：位置序列，目录按 `gps` 登记｜推荐数据集：仓库现有的 `Porto`、`Chengdu`（Harness 适配版直接运行）｜论文原用数据（仅作参考，仓库未包含）：`T-Drive`、`Geolife`，另有 CDR 基站记录
- **Baseline 角色**：轨迹恢复的**首选**模型（IEEE TMC 2023/2024，OpenAlex 引用 70）。飞书基线表标注为 POI 轨迹恢复。官方模型把轨迹位置离散成词表 token（`vocab_size`、word2vec 初始化嵌入、掩码 token 预测），与 POI 序列同构，作者用 T-Drive、Geolife 和 CDR 基站记录验证。当前 Harness 里的 AugMove 实现则是对 Porto、Chengdu 连续坐标做回归，属于适配版本，目录里按 `gps` 登记，两者口径不同。GPS 自由空间补充模型为 [TERI](TERI.md)。官方仓库：[TrajResearch/TrajBERT](https://github.com/TrajResearch/TrajBERT)。
- **论文模式与接入候选**：TrajAgent 表 1 在 Porto 报告 `baseline` / `po`，表 7 在 Porto、Chengdu 另报告 `joint`。
- **评测指标**：`MAE`（位置恢复误差，**越低越好**）
- **当前接入状态** Porto 和 Chengdu 均支持 `baseline`、`po`。当前 AugMove 实现用连续坐标投影和双向 BERT 回归缺失坐标。仅训练集可见点参与坐标标准化，按缺失点原坐标计算 MAE（度）。

---

## 一、原论文模型语义描述

TrajBERT 是基于 **BERT 双向掩码语言模型范式** 的轨迹恢复框架，专门用于从低采样率、稀疏或存在隐式缺失的观测轨迹中重建高密度完整轨迹。它将离散化/网格化后的轨迹点编码为序列 token，借助多层双向 Transformer 编码器捕捉上下文空间与时间双侧依赖，并引入**跨阶段时间精化（Cross-stage Temporal Refinement）**与**时空感知损失函数**，在多类稀疏 GPS 轨迹恢复任务上显著优于传统插值与单向 RNN 方法。

---

## 二、输入数据与数据增强方式

- **输入格式**：预制 NPZ 中的 traj、attn_mask、miss_mask、miss_label。
- **数据增强（DA）**：**不需要外部增强**。掩码缺失点本身就是训练监督，官方还提供 `remask` 开关（0 不重掩、1 重掩、2 读取预存 pickle）。TrajAgent 表 7 的 JO 属于独立实验配置，复现时核实 GPS 增强与监督标签。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 50（README 三个示例命令均为 50） | [README](https://github.com/TrajResearch/TrajBERT/blob/HEAD/README.md)、[run.py](https://github.com/TrajResearch/TrajBERT/blob/HEAD/run.py) |
| 早停 | `--earlystop` 默认 0（关闭） | run.py |
| batch size | 256 | run.py |
| 学习率 | `run.py` 默认 1e-3，README 示例用 1e-4，学习率调整策略 `lradj=type0` | run.py、README |
| 结构 | `d_model` 512、头数 2、层数 2、序列长度 50、预测长度 5 | run.py |
| 作者示例 | `python run.py --data_type tdrive --remask 0 --d_model 512 --if_posiemb 1 --loss spatial_loss --use_his 1 --is_training 1 --gpu 0 --epoch 50 --lr 1e-4` | README |
| 硬件、训练耗时 | 仓库与 README 未给出。论文训练时长未核实 | — |

本地 AugMove 实现（`UniEnv/model_lib/TrajBERT`）的默认值是 `hidden_size` 128、4 个头、2 层，与作者仓库的 512 维、2 个头不同，复现论文数字时以作者设置为准。

常规策略演进中，Porto 和成都各以 80 轮作为训练上限。逐轮计算验证 MAE，连续 10 轮未刷新最佳值时早停，恢复最佳轮次的权重。诊断和正式策略配对的 Baseline 及调参试验共用这套规则。预筛继续使用独立的短预算。内层完成搜索后，加载已训练权重计算外层分区指标，外层使用这些指标进行诊断和配对。Final Test 套件仅在内层结束后读取测试集并评估选中模型。可用 `cli.py evolve --comparison-max-epochs` 和 `--comparison-patience` 覆盖。80 轮是基于已有校准结果选择的初始上限，仍需结合后续数据核查。

---

## 四、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/TrajBERT.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 合法范围 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `hidden_size` | `int` | `128` | `[32, 512]`（常用 `64/128/256`） | BERT 隐层与位置嵌入维度，必须能被 num_attention_heads 整除。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `num_attention_heads` | `int` | `4` | `[1, 16]`（常用 `2/4/8`） | 多头自注意力头数（需整除 hidden_size）。总宽度固定时，增加头数可并行建模更多关系，但每头维度变小。减少头数可保留更宽的单头表示，但关系分工可能减少。 |
| `num_hidden_layers` | `int` | `2` | `[1, 8]`（常用 `2/3/4`） | Transformer 编码器层数，平衡表达力与泛化性。增加层数可组合更复杂的特征，但训练更慢，短预算下可能收敛不足。减少层数可降低开销，但可能遗漏高阶关系。 |
| `learning_rate` | `float` | `1e-4` | `[1e-5, 1e-3]`（对数尺度调整） | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `batch_size` | `int` | `256` | `{64, 128, 256}` | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `dropout` | `float` | `0.1` | `[0, 0.3]` | 隐层与注意力的 Dropout 比例。提高丢弃率可能缓解过拟合，也可能削弱有效信号。降低丢弃率保留更多特征，但可能增加对训练样本的依赖。 |
| `weight_decay` | `float` | `1e-5` | `[0, 1e-3]` | 权重衰减系数。加大衰减可限制权重增长，也可能压低有效特征的贡献。减小衰减放宽拟合空间，但可能加重过拟合。 |

**固定不开放**：训练 epoch 数由 Harness 统一预算控制，不属于 PO 可调项，保证父策略与候选在相同预算下比较。优化器（Adam）、损失（MSE）、FFN 宽度（4 × `hidden_size`）与最大序列长度（200）为代码写死。官方仓库的 `loss=spatial_loss`、`use_his`、`remask` 在当前 AugMove 适配版中未实现。

---

## 五、约束条件

1. **硬结构约束**：`hidden_size` 必须能被 `num_attention_heads` 整除（`hidden_size % num_attention_heads == 0`），否则 Transformer 多头切分会直接报错。
2. 仅适用于 `gps` 轨迹恢复任务，指标 `MAE` 越低越好（`higher_is_better = false`）。
3. PO 提案应将覆盖值与基础配置合并后校验整除规则。

完整常规演进结束并冻结策略后，使用 `python -m traj_rsi.final --workflow PATH/TO/workflow.json --data-root DATA` 进行独立终测。初始策略和冻结策略在相同训练数据、验证数据及三个终测种子下重新执行参数搜索。终测仅加载各 Case 选出的最佳权重，报告测试指标的均值、标准差及配对收益。Pilot 不允许执行该终测。
