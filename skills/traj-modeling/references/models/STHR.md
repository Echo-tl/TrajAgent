# 模型卡片：STHR

**本轮实验**　出行时间估计 · 主指标 `MAE` ↓。按完整行程 ID 隔离验证与测试，按秒计算误差。

**建议分区单位**　行程轨迹组。按完整行程 ID 分组，路段序列、出发时间与耗时标签随行程一起划分。

- **任务大类**：轨迹预测（`Trajectory_Prediction`）
- **子任务**：出行时间估计（`Travel_Time_Estimation`）
- **数据类别**：GPS 轨迹 + 路网（`gps`）｜推荐数据集：`Porto`、`Chengdu`（均已可执行）
- **Baseline 角色**：当前开放候选中的出行时间估计**轻量首选**模型（*PVLDB* 2023，Vol. 16, No. 3）。备选为 [MulT-TTE](MulT-TTE.md)。官方仓库：[yuanhaitao/STHR_CODE](https://github.com/yuanhaitao/STHR_CODE)。
- **论文模式与接入候选**：当前 Harness 在 `porto/Porto` 与 `chengdu/Chengdu` 已接入 `baseline` 与 `po`（出行时间估计不建议外部轨迹增删改，故仅开放 `baseline` / `po`）。
- **评测指标**：`MAE`（秒，越低越好；另报告 `RMSE`、`MAPE`）
- **当前接入状态**：`[已可执行]`（`porto/Porto`、`chengdu/Chengdu`，后端 `sthr`，纯 PyTorch 无 DGL 依赖实现位于 `UniEnv/model_lib/STHR/model.py`，数据与训练入口为 `harness/sthr_data.py` 与 `harness/sthr_train.py`，与 MulT-TTE 共享同一冻结数据及 `_splits_v2/{porto,chengdu}_MulTTTE.json` 分区清单，确保同口径对比）

---

## 一、原论文模型语义描述

STHR（*Route Travel Time Estimation on a Road Network Revisited: Heterogeneity, Proximity, Periodicity and Dynamicity*）针对路网出行时间估计的四个核心特征，采用**静/动态解耦的轻量编解码结构**：

1. **异质性与邻近性（Link-Connection Graph 局部图注意力）**：基于路网拓扑构建路段连接图（LCG），仅在局部拓扑邻域（最多 4 个相邻路段）做轻量化图注意力聚合，无需全图稠密计算。
2. **动态性（Temporal Dynamic Encoder）**：将出发前过去 12 个 5 分钟时间槽的历史速度分布（5 桶速度直方图，对应官方 `split_scale=0.25`）送入轻量时间自注意力编码器。
3. **周期性与两阶段轻量解码**：融合星期几与 5 分钟时段嵌入，第一阶段预测逐路段耗时（由 `lamb` 控制辅助监督权重），第二阶段用轻量路径级序列注意力汇总并预测总行程时间残差。

相比 [MulT-TTE](MulT-TTE.md)，STHR 去掉了 2 层 GRU + 4 层 8 头 BERT + 3 层 Transformer Decoder 与掩码路段重构任务，隐层维度集中在 16–64，批大小 256，训练显著更轻更快。

---

## 二、输入数据与数据增强方式

- **输入格式**：直接复用 `{porto,chengdu}/MulTTTE/` 目录下的 `train.npy`、`val.npy`、`test.npy` 及 `network-<城市>/<城市>_edges_new_simplify.pkl`、`network-<城市>/<城市>_nodes_new.pkl`。
- **防泄漏速度直方图**：历史 5 分钟路网速度直方图和路段归一化统计量**严格仅从 `train.npy` 行程统计**（5 桶速度边界按训练集分位数自适应拟合，避免空桶；细粒度 5 分钟道路等级分布向该道路等级全局训练先验平滑收缩，兼顾未观测凌晨时段；30 分钟单路段经验分布平滑收缩），复合道路类型解析取主道路类型，严禁使用验证/测试集轨迹。
- **是否需要数据增强**：**不需要，也不建议**。对路径裁剪、删点或重排会破坏路线与真实通行时间标签的对应关系。

---

## 三、官方训练预算与本地默认值

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 官方与本地正式默认 20，校准 30，预筛 8 | [yuanhaitao/STHR_CODE](https://github.com/yuanhaitao/STHR_CODE)、[训练预算表](../../specs/training_budgets.json) |
| 早停 | `patience=5`（按验证集 `MAE` 选最佳权重） | 官方 `early_stop_epoch=5`、`harness/sthr_train.py` |
| batch size | 500（对齐官方 `pipeline.py`，可调范围 64–512） | `UniEnv/etc/model_config/STHR.json` |
| 优化器 / 学习率 | Adam，`lr=0.0004`，`ReduceLROnPlateau(factor=0.5, patience=2)` | `harness/sthr_train.py` |
| 预处理固定参数 | `slot_size=5` 分钟、`pre_slot_num=12` 槽、速度直方图 5 桶（不参与 PO） | `harness/sthr_data.py` |

---

## 四、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/STHR.json` 与 `skills/traj-modeling/specs/catalog.json`。

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `global_num_hidden` | `int` | `64` | 路径级序列注意力与全局解码隐层维度（须为偶数以匹配 2 头注意力）。加宽可提升长路径交互拟合能力，但增加耗时；缩窄更轻量。 |
| `node_feature_dim` | `int` | `16` | 路段节点 ID 嵌入维度。增大可区分更细粒度的路段差异，但稀疏路段易过拟合；减小可压缩显存并提升泛化。 |
| `local_num_hidden` | `int` | `32` | 局部路段连接图（LCG）注意力的隐层宽度。加宽可捕获更复杂的邻域路况传播，缩窄可加快局部图聚合。 |
| `st_hidden_size` | `int` | `32` | 历史速度直方图时间编码器的隐层宽度。加宽增强动态路况表达力，但计算开销相应增加。 |
| `st_total_key_depth` | `int` | `12` | 时间动态注意力 Query/Key 总投影维度（须为偶数）。增大可细化时段相关性打分，过大会增加注意力开销。 |
| `st_total_value_depth` | `int` | `24` | 时间动态注意力 Value 总投影维度（须为偶数）。增大可保留更多动态速度信息，过小会压缩时序特征。 |
| `day_embedding_dim` | `int` | `4` | 星期几周期嵌入维度。适度加宽可区分工作日与周末高峰模式，过大易产生冗余参数。 |
| `time_embedding_dim` | `int` | `2` | 5 分钟时段周期嵌入维度。加宽可区分更细粒度的早晚高峰规律，过大在稀疏时段易过拟合。 |
| `lamb` | `float` | `0.8` | 第一阶段逐路段耗时汇总损失的辅助权重。提高 `lamb` 强化逐路段一致性，过高则可能挤压全局路径残差校正。 |
| `train_batch_size` | `int` | `500` | 训练批大小。较大批次梯度更平滑、单轮更快，但更新步数较少；较小批次步数更多但耗时略增。 |
| `lr` | `float` | `0.0004` | 初始学习率。步长较大可加速前期 MAE 下降，但也可能震荡；较小步长利于后期精调。 |

---

## 五、约束条件

1. `global_num_hidden`、`st_total_key_depth`、`st_total_value_depth` 必须为偶数（匹配 2 头注意力，由 `STHRBackend` 校验）。
2. `slot_size`、`pre_slot_num` 与速度直方图桶数绑定预处理张量维度，固定在数据管道中，不参与 PO 搜索。
3. 评测指标 `MAE` 越低越好（`higher_is_better = false`）。
