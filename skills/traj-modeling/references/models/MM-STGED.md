# 模型卡片：MM-STGED

**本轮实验**　轨迹恢复 · 主指标 `Acc@1` ↑（掩码路段 Top-1 恢复准确率；另附报轨迹级集合 `Recall`、`Precision`、`F1`、`Acc@5` 与中点坐标误差 `MAE` 米）。

**建议分区单位**　行程轨迹组。按完整行程 ID 划分，先切分原始轨迹，再按官方 1/16 稀疏采样步长（`KEEP_STRIDE=16`，`keep_ratio=0.0625`）构造稀疏掩码；父策略与候选使用完全一致的缺失位置。

- **任务大类**：轨迹恢复（`Trajectory_Recovery`）
- **子任务**：路网约束稀疏轨迹恢复（`Trajectory_Recovery`）
- **数据类别**：GPS 轨迹 + 路网（`gps`）｜推荐数据集：`Porto`（默认）、`Chengdu`（均已可执行，与原论文官方数据集一致）
- **Baseline 角色**：当前开放候选中的稀疏轨迹恢复**首选**模型（*IEEE Transactions on Knowledge and Data Engineering (TKDE)*, 2024，Vol. 36, No. 11, pp. 6574–6587）。备选为 [TrajBERT](TrajBERT.md)（自由空间连续回归）与 [TERI](TERI.md)（暂未启用）。官方仓库：[wtl52656/MM-STGED](https://github.com/wtl52656/MM-STGED)，论文 [arXiv:2404.14767](https://arxiv.org/abs/2404.14767)。
- **论文模式与接入候选**：当前 Harness 在 `porto/Porto`（默认）与 `chengdu/Chengdu` 已接入 `baseline` 与 `po`（任务内置稀疏下采样掩码，不建议外部轨迹增强）。
- **评测指标**：`Acc@1`（越高越好；另报轨迹级路段集合 `Recall`、`Precision`、`F1`、`Acc@5`、中点距离误差 `MAE` 米）
- **当前接入状态**：`[已可执行]`（`porto/Porto`、`chengdu/Chengdu`，后端 `mmstged`，纯 PyTorch 实现位于 `UniEnv/model_lib/MM-STGED/model.py`，数据与训练入口为 `harness/mmstged_data.py` 与 `harness/mmstged_train.py`，复用冻结路网归档 `porto/MulTTTE`、`_splits_v2/input_format/chengdu/MulTTTE` 及 `_splits_v2/{porto,chengdu}_MulTTTE.json`）

---

## 一、原论文模型语义描述

MM-STGED（*Micro-Macro Spatial-Temporal Graph-based Encoder-Decoder*）面向路网约束下的稀疏轨迹恢复，把低采样轨迹建模为**微观局部图 + 宏观路况先验**的双视角编解码器：

1. **微观语义图编码器**：在路段连接图（LCG）局部邻域上聚合每条观测路段的道路类型、长度与坐标特征，再经双向多头自注意力建模上下文时空转移。
2. **宏观语义解码器**：结合星期与半小时时段周期嵌入，以及严格从训练集构建的宏观路段转移 Top-K 候选表征（通过可学习的门控残差融入解码隐表示，不再使用未学习的 logit 直接加权），对掩码中间路段进行分类预测，并辅以路段中点坐标回归监督（`coord_loss_weight`）。

默认隐层宽度与正则化对齐官方配置（`hidden_dim=512`、`dropout=0.5`、`top_K=5`），避免低容量默认值造成伪涨分。

---

## 二、输入数据与数据增强方式

- **输入格式**：直接复用 `{porto,chengdu}/MulTTTE/` 的 `train.npy`、`val.npy`、`test.npy` 与 `network-<城市>/<城市>_edges_new_simplify.pkl`、`network-<城市>/<城市>_nodes_new.pkl`。每条路径保留起终点及每第 16 条观测路段（`KEEP_STRIDE=16`，对齐官方 Porto `keep_ratio=0.0625`），中间路段置为 `[MASK]` 作为恢复监督目标，确保跨种子与跨候选的缺失位置完全一致。
- **防泄漏统计**：宏观转移候选表（1–8 跳 Top-K）和静态特征归一化常数**严格仅从 `train.npy` 拟合**，验证/测试集绝不参与构图或统计。
- **是否需要数据增强**：**不需要，也不建议**。稀疏下采样掩码已内置于任务目标，外部裁剪或删点会破坏观测点与恢复真值的对齐。

---

## 三、官方训练预算与本地默认值

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 本地正式默认 30，校准 50，预筛 12（官方默认 20，待按新配置重新校准） | 论文实验设置、[训练预算表](../../specs/training_budgets.json) |
| 早停 | `patience=6`（按验证集 `Acc@1` 选最佳权重） | `harness/mmstged_train.py` |
| 结构 / 正则默认 | `hidden_dim=512`、`dropout=0.5`、`top_K=5`、`batch_size=128` | 官方仓库、`UniEnv/etc/model_config/MM-STGED.json` |
| 优化器 / 学习率 | Adam，`lr=0.001`，`ReduceLROnPlateau(factor=0.5, patience=2)` | `harness/mmstged_train.py` |
| Porto 正式采样 | 正式 20,000 条、预筛 10,000 条（与 STHR / MulT-TTE 对齐） | [训练预算表](../../specs/training_budgets.json) |

---

## 四、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/MM-STGED.json` 与 `skills/traj-modeling/specs/catalog.json`。

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `hidden_dim` | `int` | `512` | 微观图编码器与双向序列编解码主隐层宽度（对齐官方默认 512），必须能被 `num_heads` 整除。加宽可增强复杂路网转移表达力，但增加计算与过拟合风险；缩窄更快且更紧凑。 |
| `num_layers` | `int` | `2` | 双向时空编码层数。增加层数可捕获更长距离的稀疏轨迹插值依赖，但耗时增加；减少层数训练更快且方差更低。 |
| `num_heads` | `int` | `4` | 多头自注意力头数，必须整除 `hidden_dim`。增加头数可并行关注前后文多种空间模式，但单头维度变窄；减少头数保留更宽单头表示。 |
| `top_K` | `int` | `5` | 宏观转移候选邻域聚合数（论文推荐 Porto 约 5、Chengdu 约 10），在解码隐表示中经门控残差融合。增大可覆盖更广候选路段，过大则可能稀释近邻先验。 |
| `coord_loss_weight` | `float` | `0.2` | 路段中点坐标回归辅助损失权重。适度权重有助于拉近空间邻近路段表征，过高可能干扰主路段分类目标。 |
| `dropout` | `float` | `0.5` | 图聚合、注意力与宏观融合的 Dropout 比例（对齐官方默认 0.5）。提高可缓解高维隐层在稀疏路段上的过拟合，过高会削弱恢复精度。 |
| `batch_size` | `int` | `128` | 训练批大小。较大批次梯度更稳、单轮更快，但每轮更新步数减少；较小批次更新更频繁。 |
| `lr` | `float` | `0.001` | 初始学习率。较大步长加速前期收敛，但可能震荡；较小步长利于精调，短预算下可能收敛不足。 |

---

## 五、约束条件

1. `hidden_dim` 必须能被 `num_heads` 整除（由 `catalog.json` 的 `divisibility` 与 `MMSTGEDBackend` 双重校验）。
2. 宏观转移候选与坐标标准化统计量仅由训练集构建，禁止混入验证/测试集轨迹。
3. 主指标 `Acc@1` 越高越好（`higher_is_better = true`）。
