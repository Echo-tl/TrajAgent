# 模型卡片：MobilityGPT

**本轮实验**　轨迹生成 · 主指标 `Acc@5` ↑（路网连通约束下的下一路段自回归生成 Top-5 准确率；另附报 `Acc@1`、`ValidRate` 拓扑连通合法率、`NLL` 与 `Perplexity`）。

**建议分区单位**　行程轨迹组。按完整行程 ID 分组，同一轨迹归入同组，验证与终测严格按完整行程隔离。

- **任务大类**：轨迹生成（`Trajectory_Generation`）
- **子任务**：路网约束可控自回归轨迹生成（`Trajectory_Generation`）
- **数据类别**：GPS 轨迹 + 路网（`gps`）｜推荐数据集：`Porto`（默认，官方论文数据集之一）、`Chengdu`（均已可执行；论文另用 `Beijing`、`SF-Taxi`）
- **Baseline 角色**：当前开放候选中的 GPS 路网轨迹生成**首选**模型（arXiv 2024 / *IEEE Transactions on Intelligent Transportation Systems (T-ITS)*）。备选为 [TrajGPT](TrajGPT.md)（停留点级）与 [VOLUNTEER](VOLUNTEER.md)（签到级，参考待接入）。官方仓库：[ammarhydr/MobilityGPT](https://github.com/ammarhydr/MobilityGPT)，论文 [arXiv:2402.03264](https://arxiv.org/abs/2402.03264)。
- **论文模式与接入候选**：当前 Harness 在 `porto/Porto`（默认）与 `chengdu/Chengdu` 已接入 `baseline` 与 `po`（轨迹生成不建议外部增删改轨迹，仅开放 `baseline` / `po`）。
- **评测指标**：`Acc@5`（越高越好；另报 `Acc@1`、`ValidRate`、`NLL`、`Perplexity`）
- **当前接入状态**：`[已可执行]`（`porto/Porto`、`chengdu/Chengdu`，后端 `mobilitygpt`，纯 PyTorch 轻量自回归 SFT 版实现位于 `UniEnv/model_lib/MobilityGPT/model.py`，数据与训练入口为 `harness/mobilitygpt_data.py` 与 `harness/mobilitygpt_train.py`，复用冻结路网归档 `porto/MulTTTE`、`_splits_v2/input_format/chengdu/MulTTTE` 及 `_splits_v2/{porto,chengdu}_MulTTTE.json`）

---

## 一、原论文模型语义描述

MobilityGPT 采用**极轻量 Decoder-only 因果 Transformer（GPT 架构）**结合**路网连通矩阵（Road Connectivity Matrix, RCM）**进行路网轨迹生成：

- 将每条行程表示为路网路段 ID 序列，并融合出发星期与半小时时段上下文；
- 经多层因果自注意力块（默认仅 `n_embd=64`、`n_head=4`、`n_layer=6`，词表嵌入与输出头共享权重）自回归预测下一跳路段；
- 通过稀疏 RCM 连通邻域先验（`rcm_bias`）强化拓扑可达路段打分，确保生成轨迹沿真实路网连通演进。

本地 PO 接入采用其**阶段 1–2（预训练 + RCM 约束自回归 SFT）**，跳过阶段 3 的 PPO/RLTF 强化学习采样；相比 [TrajGPT](TrajGPT.md) 去掉了高方差 GMM 头和忽略 `--lr` 的 Adafactor，采用标准 AdamW + 确定性交叉熵评测，训练快且同配置种子方差极低。

---

## 二、输入数据与数据增强方式

- **输入格式**：直接复用 `{porto,chengdu}/MulTTTE/` 的 `train.npy`、`val.npy`、`test.npy` 与 `network-<城市>/<城市>_edges_new_simplify.pkl`、`network-<城市>/<城市>_nodes_new.pkl`。
- **防泄漏 RCM 构建**：稀疏路网连通邻域表优先取静态路网拓扑出边（`end_node(u) == start_node(v)`），经验补边**严格仅统计 `train.npy`**，严禁混入验证或测试集转移。
- **是否需要数据增强**：**不需要，也不建议**。生成模型需准确拟合真实出行与路网连通分布，外部轨迹裁剪或替换会扭曲真实分布。

---

## 三、官方训练预算与本地默认值

| 项目 | 值 | 出处 |
|---|---|---|
| 结构默认 | `n_embd=64`、`n_head=4`、`n_layer=6`、`batch_size=64` | 论文 Table I、[ammarhydr/MobilityGPT](https://github.com/ammarhydr/MobilityGPT) |
| epochs / 早停 | 本地正式默认 20，校准 30，预筛 8，`patience=5`（官方按 3,000 steps 训练） | [训练预算表](../../specs/training_budgets.json)、`harness/mobilitygpt_train.py` |
| 优化器 / 学习率 | AdamW，本地从头训练默认 `lr=0.001`、`weight_decay=0.01`（注：官方微调配置用 `1e-5`，PO 允许在 `(0, 0.05]` 内自由调整） | `UniEnv/etc/model_config/MobilityGPT.json` |
| Porto 正式采样 | 正式 20,000 条、预筛 10,000 条（与 STHR / MM-STGED 对齐） | [训练预算表](../../specs/training_budgets.json) |

---

## 四、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/MobilityGPT.json` 与 `skills/traj-modeling/specs/catalog.json`。

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `n_embd` | `int` | `64` | 路段词表嵌入与因果解码器隐层宽度，必须能被 `n_head` 整除。加宽提升长序列表示容量，但也增加参数与耗时；缩窄更轻量。 |
| `n_head` | `int` | `4` | 多头因果自注意力头数，必须整除 `n_embd`。增加头数可并行建模多种路径上下文模式，但每头维度变窄。 |
| `n_layer` | `int` | `6` | 因果 Transformer 解码块层数（官方表 1 默认 6）。适当减层可进一步提速并防止过拟合，增层增强长程路径连贯性。 |
| `dropout` | `float` | `0.1` | 嵌入与注意力层的 Dropout 比例。提高可抑制高频路段死记硬背，过高会损失合法转向精度。 |
| `rcm_bias` | `float` | `2.0` | 路网连通矩阵（RCM）拓扑邻域的先验打分偏置。提高偏置可显著提升生成合法率与收敛稳定性，过大可能弱化上下文条件分支选择。 |
| `weight_decay` | `float` | `0.01` | AdamW 解耦权重衰减系数。加大衰减可缓解稀疏路段过拟合，过大则压低有效表征幅度。 |
| `batch_size` | `int` | `64` | 训练批大小。较大批次吞吐更高且梯度更平滑，较小批次每轮更新步数更多。 |
| `lr` | `float` | `0.001` | AdamW 初始学习率（配套 `ReduceLROnPlateau` 衰减）。较大步长加快前期收敛，较小步长利于精调。 |

---

## 五、约束条件

1. `n_embd` 必须能被 `n_head` 整除（由 `catalog.json` 的 `divisibility` 与 `MobilityGPTBackend` 双重校验）。
2. RCM 经验转移补边严格仅由训练集构建，禁止读取验证/测试集轨迹。
3. 主指标 `Acc@5` 越高越好（`higher_is_better = true`）。
