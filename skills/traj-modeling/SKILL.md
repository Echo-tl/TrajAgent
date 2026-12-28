---

## name: traj-modeling

description: 为 TrajRSI 轨迹预测、恢复、分类、生成、表示和检索选择模型、数据集及优化模式。按当前 Harness 区分可执行与参考组合，生成选型 JSON，核对签到增强、超参数和评测指标。

# TrajRSI 轨迹建模选型与优化 Skill

当前 Skill 开放 14 个可执行模型，共 25 个模型与数据集组合。先检查[目录](specs/catalog.json)的 `skill_enabled`（缺省为 true），再核对 `harness`。禁用条目不推荐、不执行，也不返回为参考候选。用户明确指定时返回 `needs_input` 并说明暂时停用，禁止自动替换。

文档链接均位于 Skill 包内。命令、配置和源码路径从包含 `cli.py` 和 `harness/` 的 TrajRSI 项目根目录解析。单独安装 Skill 时可查阅卡片和生成选型，执行与校验需要项目环境。

本 Skill 采用**两层按需加载**。

1. **选型路由阶段**：查阅下方 **6 大类任务总路由表**与[数据集说明](references/datasets.md)，按用户需求输出结构化选型 JSON，并用 `harness.selection` 对照[机器可读目录](specs/catalog.json)校验。
2. **执行与优化阶段**：选型确定后，**只加载目标模型的单模型详情卡**与[数据增强说明](references/da_operators.md)；具体固定实验批次（如 Joint76 / PO76 / AutoDL PO42）见[当前实验套件与协议](references/experiments.md)。

---

## 一、6 大类任务总路由映射表

> 优化模式：`DA` = 数据增强、`PO` = 参数优化、`PRO` = 提示词优化、`JO` = 联合优化（`joint`，先 DA 后 PO）。  
> 状态说明：`[已可执行]` 表示在[机器可读目录](specs/catalog.json)中已配置 `harness` 路由，由 `harness/profile.py` 直接加载运行；`[参考待接入]` 表示已沉淀官方仓库参数与论文语义，选型输出须用 `reference_only`，待接入对应 Backend 后即可运行。  
> 下表仅列出本轮实验纳入的 9 个首选模型（均已可执行）；暂不参与本轮实验的备选模型已移至下方[备选模型](#备选模型暂不纳入本轮实验)归档，不在总路由表中推荐。

| 任务大类                                    | 子任务（`task`）                          | 数据类别         | 推荐数据集                                            | 候选模型（点击读卡片）                                  | 可用优化模式                              | 主指标（方向）          | 接入状态      |
| --------------------------------------- | ------------------------------------ | ------------ | ------------------------------------------------ | -------------------------------------------- | ----------------------------------- | ---------------- | --------- |
| **1. 轨迹预测** `Trajectory_Prediction`     | 下一地点预测 `Next_Location_Prediction`    | `gps` / `checkin` | `geolife`（默认，已可执行）、`foursquare`（已可执行；论文原用 GeoLife、GC，官方 `lbsn` 分支支持 Foursquare/Gowalla） | [MHSA](references/models/MHSA.md)（轻量快训） | `baseline` / `po`（`foursquare` 可选扩展 `da`/`joint`） | `Acc@5`（↑）       | `[已可执行]`  |
|                                         | 出行时间估计 `Travel_Time_Estimation`      | `gps` + 路网   | `porto`、`chengdu`                                | [STHR](references/models/STHR.md)（轻量快训） | `baseline` / `po`                   | `MAE`（↓）         | `[已可执行]`  |
| **2. 轨迹恢复** `Trajectory_Recovery`       | 稀疏轨迹恢复 `Trajectory_Recovery`         | `gps` + 路网   | `porto`、`chengdu`（与原论文官方数据集一致）             | [MM-STGED](references/models/MM-STGED.md)（低方差快训） | `baseline` / `po`                   | `Acc@1`（↑）       | `[已可执行]`  |
| **3. 轨迹分类** `Trajectory_Classification` | 轨迹用户关联 `Trajectory_User_Linkage`     | `checkin`    | `foursquare`（NYC）、`brightkite`                        | [S2TUL](references/models/S2TUL.md)       | `baseline` / `po`  | `Acc@5`（↑）       | `[已可执行]` |
| **4. 轨迹生成** `Trajectory_Generation`     | 路网轨迹生成 `Trajectory_Generation`       | `gps` + 路网   | `porto`（默认）、`chengdu`（论文另用 Beijing、SF-Taxi）   | [MobilityGPT](references/models/MobilityGPT.md)（低方差快训） | `baseline` / `po`                   | `Acc@1`（↑，路段生成） | `[已可执行]`  |
|                                         | 活动轨迹生成 `Trajectory_Generation`       | `checkin`    | `foursquare`                                     | [VOLUNTEER](references/models/VOLUNTEER.md)  | `baseline` / `po`                   | `JSD`（↓）         | `[已可执行]`  |
| **5. 轨迹表示** `Trajectory_Representation` | 签到轨迹表征 `Trajectory_Representation`   | `checkin`    | `foursquare`、`gowalla`                           | [CACSR](references/models/CACSR.md)          | `baseline` / `da` / `po` / `joint`  | `Acc@5`（↑）       | `[已可执行]`  |
|                                         | GPS 轨迹表征 `Trajectory_Representation` | `gps` + 路段序列 | `porto`、`chengdu`                                | [MMTEC](references/models/MMTEC.md)          | `baseline` / `po`                   | `Acc@1`（↑，目的地预测） | `[已可执行]`  |
| **6. 轨迹检索** `Trajectory_Retrieval`      | 轨迹相似度检索 `Trajectory_Retrieval`       | `gps`        | `porto`、`chengdu`                                | [TrajCL](references/models/TrajCL.md)     | `baseline` / `po`（内置对比增强）           | `Hit@5`（↑）       | `[已可执行]`  |

### 本轮实验清单与分区规则

下表列出本轮 9 个首选模型的分区单位与主指标。裁决主指标以目录为准。

| 代表模型 | 建议分区单位 | 任务类型 | 主指标 |
|---|---|---|---|
| MHSA | 用户组 / 停留点序列组 | 下一地点预测 | Acc@5 ↑ |
| STHR | 行程轨迹组 | 出行时间估计 | MAE ↓ |
| MM-STGED | 行程轨迹组 | 轨迹恢复 | Acc@1 ↑ |
| S2TUL | 保留用户类别的轨迹组 | 轨迹用户关联 | Acc@5 ↑ |
| MobilityGPT、VOLUNTEER | 行程轨迹组 / 活动序列组 | 轨迹生成 | Acc@1 ↑ / JSD ↓ |
| CACSR、MMTEC | 下游任务样本组 | 轨迹表示 | Acc@5 ↑ / Acc@1 ↑ |
| TrajCL | 查询轨迹组 | 轨迹检索 | Hit@5 ↑ |

下一地点预测的卡片沿用目录的 `Acc@5`，可另报 `Recall@5`。轨迹生成按输出类型选指标，MobilityGPT 评估路段生成 `Acc@1`，VOLUNTEER 比较活动分布 `JSD`。同一轮父策略和候选须使用相同指标、方向及评估样本。

### 官方训练预算与数据增强速查

下表取自各模型官方仓库默认值或论文设置，细节、出处和可调参数见各模型卡片。“未核实”表示论文与仓库均未给出。“官方 / 论文数据集”是作者使用的数据，不等于仓库已有数据：仓库目录只含 `foursquare`、`brightkite`、`gowalla`、`beijing`、`porto`、`chengdu`、`tencent`、`earthquake`，其余数据需自备，用目录数据复现的结果不能直接与论文数字比较。

| 模型 | 官方 / 论文数据集 | 官方 epochs | batch / 学习率 | 论文或仓库给出的训练时间与硬件 | 是否需要数据增强 |
|---|---|---|---|---|---|
| MHSA | 论文原用 GeoLife、GC（瑞士私有）；官方仓库 `lbsn` 分支支持 Foursquare NYC、Gowalla | 20（patience 5） | 32 / 1e-3 | 轻量纯自注意力（GeoLife 对齐 32 维 / 8 头 / FFN 128） | 否，`da` 可选扩展 |
| GETNext | NYC、TKY（Foursquare）、Gowalla-CA | 200 | 20 / 1e-3 | 未给时长，RTX 3090 | 否，`da` 可选 |
| STHR | 成都、西安（滴滴路网）、波尔图（PVLDB 2023） | 20，patience 5 | 500 / 1e-3 | 轻量静动态解耦，隐层 16–64 | 否，不建议 |
| MulT-TTE | 成都（DataCastle 竞赛）、波尔图（Kaggle） | 50，patience 10 | 48 / 1e-3 | 未核实 | 否，内置路段掩码 |
| MM-STGED | Porto、Chengdu（IEEE TKDE 2024） | 30，patience 6（官方 20） | 128 / 1e-3 | 微观-宏观路网图编解码，默认 512 维 + 0.5 dropout | 否，内置 1/16 稀疏掩码 |
| TrajBERT | T-Drive、Geolife、CDR 基站记录 | 50 | 256 / 1e-3（README 示例 1e-4） | 未核实 | 否，内置掩码 |
| S2TUL | Foursquare NYC、Brightkite | 200 | 64 / 1e-3 | 随机初始化 | 否，仅 baseline / po |
| MainTUL | Foursquare、Weeplaces | 30，patience 3 | 512 / 1e-3 | 未核实 | 否，内置长期历史增强 |
| MobilityGPT | Porto、Beijing、SF-Taxi（arXiv 2024 / IEEE T-ITS） | 30，patience 6（官方 3k steps） | 64 / 1e-3（官方微调 1e-5） | 极轻量 6 层 64 维因果自回归 | 否，不建议 |
| VOLUNTEER | NYC、TKY（Foursquare）；代码另支持 GeoLife、MME、ISP（运营商数据未公开） | 30 | 1 / 1e-5 | 未核实 | 否，不建议 |
| TrajGPT | GeoLife、MobilitySim（私有仿真数据，旧金山 2,000 个体、30 天） | 最多 2000，patience 50 | 64 / Adafactor 默认 | A100 上约 45 分钟 | 否 |
| CACSR | Gowalla、Foursquare NYC、Foursquare 雅加达（JKT） | 最多 100，patience 10 | 4 / 1e-3 | 未核实 | 否，内置隐空间对抗扰动，`da` 可选 |
| MMTEC | 成都、西安（滴滴出租车行程，取行程数前 2 万名司机） | 预训练 30 | 512 / 0.1 | 约 0.37 分钟每轮 | 否，设计上无需增强 |
| TrajGAT | Porto | 100 | 2 / 1e-3 | 未核实 | 否，依赖距离矩阵 |
| TrajCL | Porto、成都、西安、德国（用户提交轨迹） | 最多 20，patience 5 | 128 / 1e-3 | V100，约 55 分钟（Porto 10 万条） | 否，内置视图增强 |

### 跨模型自演进协议

外层演进统一使用 Evolve Set 和 Held-out Set。前者用于诊断、预筛、配对评估和经验积累，后者封存至策略冻结。根据目录核对任务、指标方向、数据集和后端。仅在具备分区适配和训练后端时运行 `evolve`，参考模型保持 `reference_only`。

| 可执行组合 | Evolve 分区单位 | Held-out | 平均净增益下限 δ | 单案原始退步上限 3δ |
|---|---|---|---|---|
| MHSA · GeoLife（默认）/ Foursquare（NYC）· po | GeoLife 与 TrajGPT 共享冻结停留点序列分区（1,000 内层 + 668 外层）；Foursquare 与 GETNext 共享冻结用户分区（280 内层 + 187 外层） | 封存 test.csv | Acc@5 增加 0.01 | 0.03 |
| GETNext · Foursquare（NYC）· po | 对齐 TrajAgent 规则（前 500 活跃用户 + `loc_freq>=10`），验证集 467 用户按 60%/40% 分为内层 280 用户与 1 组外层 187 用户（3 种子 6 次 3 对） | 封存 test.csv | Acc@5 增加 0.01 | 0.03 |
| S2TUL-R · Foursquare NYC / Brightkite · po | 完整验证轨迹按 60%/40% 固定分组，训练用户标签映射固定 | 封存 test.csv | Acc@5 增加 0.01 | 0.03 |
| TrajCL · Porto/Chengdu · po | 按查询轨迹 ID 将验证集 2,000 查询按 60%/40% 分为内层 1,200 条与 1 组外层 800 条（固定 2,000 候选库，3 种子 6 次 3 对） | 封存 test_{queries,gallery,pairs} | Hit@5 增加 0.01 | 0.03 |
| STHR · Porto/Chengdu · po | 与 MulT-TTE 共享冻结行程分区（60% 内层 + 40% 外层，按完整 `journey_id` 隔离，速度直方图仅从训练集拟合） | 封存 test.npy | MAE 减少 1 秒 | 3 秒 |
| MulT-TTE · Porto · po | 验证轨迹的 40% 分成 4 组，其余 60% 留给内层 | 原始 test.npy | MAE 减少 1 秒 | 3 秒 |
| MM-STGED · Porto/Chengdu · po | 与 STHR / MulT-TTE 共享冻结行程分区（60% 内层 + 40% 外层，1/16 固定稀疏掩码，宏观转移仅训练集拟合） | 封存 test.npy | Acc@1 增加 0.01 | 0.03 |
| TrajBERT · Porto/Chengdu · po | 训练归档中固定留出的 10% 轨迹分成 4 组 | 原始测试归档 | 初始平均基线 MAE 的 1% | 初始平均基线 MAE 的 3% |
| MobilityGPT · Porto/Chengdu · po | 与 STHR / MulT-TTE 共享冻结行程分区（60% 内层 + 40% 外层，纯自回归无 RCM logit 偏置） | 封存 test.npy | Acc@1 增加 0.01 | 0.03 |
| VOLUNTEER · Foursquare（NYC）· po | 独立使用 foursquare/NYC（6512 用户，3907 内层 + 2605 外层），仅用训练集拟合空间网格与用户画像，确定性采样评估分布 JSD | 封存 test.csv | 初始平均基线 JSD 的 1% | 初始平均基线 JSD 的 3% |
| TrajGPT · GeoLife（默认）/Porto · po | 按完整停留点序列分组，将验证序列分为 4 组 | 封存 test.csv | Acc@5 增加 0.01 | 0.03 |
| CACSR · Foursquare（NYC）/ Gowalla · po / joint | Foursquare 与 GETNext 共享冻结用户分区（280 内层 + 187 外层）；Gowalla 按相同 500 活跃用户 train-only 规则冻结（496 训练用户，验证 410 用户按 60%/40% 分为内层 246 + 外层 164）；支持 10 项签到 DA | 封存 test.csv | Acc@5 增加 0.01 | 0.03 |
| MMTEC · Porto/Chengdu · po | 与 STHR / MM-STGED / MobilityGPT 共享冻结行程分区（60% 内层 + 40% 外层），离散诱导注意力 + 连续 Neural CDE 双视角 MEC 自监督预训练 + 分离式在线目的地探针 | 封存 test.npy | Acc@1 增加 0.01 | 0.03 |
| DSTPP · Earthquake · po | 新版保留 30 条内层，剩余 20 条分 4 组 | 原始测试序列 | 初始平均基线 MAE 的 1% | 初始平均基线 MAE 的 3% |

每轮用两个轮换分区各一个种子默认预筛 3 个提案，选 1 个与当前策略配对。正式演进使用四分区各两个种子。接受后复用候选轨迹。

#### 跨轮次轨迹记忆与诊断

`cli.py evolve` 在 `workflow.json` 的 `trajectory_memory` 字段记录 SQLite 索引路径。每条记录对应某个分区和 seed 上的一次完整 Agent 执行，包含策略版本、轮次、验证增益、决策摘要及原始日志路径。初始评估和正式配对双方都入库，候选被拒绝也保留。短训预筛、封存测试、未完成、训练失败或缺失有效分数的执行不参与奖励配对。

- 越大越好的指标取最终验证值减本次执行的基线，越小越好时反过来。增益达到 δ 时奖励为 1，否则为 0。奖励衡量单次执行，候选能否替换父策略仍由 Selector 决定。
- 每轮提案前按当前保留策略的最近一次评估分组。分区内全部成功为 Positive，全部失败为 Negative，成败兼有为 Contrastive。缺少部分有效执行时标为 Incomplete，全部无效的分区跳过。
- Contrastive 直接比较本次成败轨迹。其他分区从相同模型、数据集、实验协议和分区中寻找相反奖励，优先同 seed，再选最近记录。相同输出目录及协议下可跨研究复用，按本次冻结的 δ 重新判断历史增益。找不到时注明证据不足。
- 每轮独立调用一次诊断 LLM，将可检验的假设交给本轮所有提案。查看研究目录中的 `trajectory_diagnosis_round_<轮次>.json` 核对配对、证据和分析状态。调用失败或返回格式错误时将配对证据直接交给 Proposer。拒绝候选的轨迹仅供分析，不自动写入已通过筛选的经验库。

#### Selector 固定单参数门控

从 [catalog.json](specs/catalog.json) 的 `models.<模型>.gate` 读取唯一可调数值 `min_gain`。`unit=abs` 直接使用指标单位，0.01 表示一个百分点（指标取值 0 到 1）。`unit=relative` 将比例乘以首次诊断各 case 基线验证值的绝对值均值。换算后的 δ 在整次演进中固定，记录在 `protocol.json`，也用作经验写回的默认增益下限。

原始增益按指标方向计算。越大越好时取候选最终验证值减父策略最终验证值，越小越好时反过来。基线分差也按相同方向计算。净增益等于原始增益减去基线分差。

以下条件必须全部满足，否则保留父策略。

1. 所有必需配对成功，双方执行预期策略，种子、分区、起始数据与模型配置一致。缺少有效基线直接拒绝，起点分差不单独设限。
2. 平均净增益 ≥ δ，且平均原始增益 ≥ 0。
3. 至少 50% 的 case 净增益严格大于零，正式演进至少 4/8，平局不计。
4. 每个 case 的原始退步 ≤ 3δ。
5. 全轮训练失败总数不增加。非训练工具失败仅记录，节省训练次数不能单独获得通过。

### 备选模型（暂不纳入本轮实验）

以下备选模型暂不参与本轮实验，已从上方 6 大类任务总路由映射表移出；保留卡片与后端注册以兼容历史套件与显式调用。

| 子任务 | 模型 | 数据集 | 接入状态 |
|---|---|---|---|
| 下一地点预测 `Next_Location_Prediction` | [GETNext](references/models/GETNext.md) | `foursquare`（已可执行）、`brightkite`（参考） | `[已可执行]`，`baseline` / `po`，`Acc@5`（↑） |
| 出行时间估计 `Travel_Time_Estimation` | [MulT-TTE](references/models/MulT-TTE.md) | `porto`、`chengdu` | `[已可执行]`，`baseline` / `po`，`MAE`（↓） |
| 稀疏轨迹恢复 `Trajectory_Recovery` | [TrajBERT](references/models/TrajBERT.md) | `porto`、`chengdu` | `[已可执行]`，`baseline` / `po`，`MAE`（↓） |
| 轨迹用户关联 `Trajectory_User_Linkage` | [MainTUL](references/models/MainTUL.md) | `foursquare`、`brightkite` | `[参考待接入]`，`baseline` / `po`，`Acc@5`（↑） |
| 可控轨迹生成 `Trajectory_Generation` | [TrajGPT](references/models/TrajGPT.md) | `geolife`、`porto` | `[已可执行]`，`baseline` / `po`，`Acc@5`（↑） |
| 长轨迹相似度检索 `Trajectory_Retrieval` | [TrajGAT](references/models/TrajGAT.md) | `porto`、`chengdu` | `[参考待接入]`，`baseline` / `po`，`HR@10`（↑） |

### 遗留模型（不在新 Baseline 清单内）

以下保留模型中，DSTPP 有可执行后端，其他条目仅供参考。

| 子任务 | 模型 | 接入状态 |
|---|---|---|
| 时空点过程生成（`earthquake`） | [DSTPP](references/models/DSTPP.md) | `[已可执行]`，`baseline` / `po`，`MAE`（↓） |
| 出行时间估计（`porto`、`chengdu`） | [DeepTTE](references/models/DeepTTE.md) | `[参考待接入]`，`MAE`（↓） |
| 地图匹配（`tencent`） | [GraphMM](references/models/GraphMM.md) | `[参考待接入]`，`Accm`（↑） |
| 轨迹异常检测（`porto`、`chengdu`） | [GM-VSAE](references/models/GMVSAE.md) | `[参考待接入]`，`AUC`（↑） |
| 出行意图预测（`beijing`） | [LIMP](references/models/LIMP.md) | `[参考待接入]`，`Acci`（↑），模式 `baseline` / `pro` |
| 活动轨迹生成（`foursquare`） | [ActSTD](references/models/ActSTD.md) | `[参考待接入]`，`JSD`（↓） |

新清单暂不包含地图匹配、轨迹异常检测和出行意图预测的模型。用户提出这些需求时使用上表的遗留模型，并说明它们不在新 Baseline 清单内。

---

## 二、运行与评测约束

- 逐项检查任务、数据类型、指标和可执行路由。
- **分区与防泄漏**　诊断和策略选择共享 Evolve Set。按上表指定的样本单位隔离 Held-out Set。用户关联任务保留用户类别，检索任务隔离查询轨迹。终测结果禁止进入提案、策略选择或经验写回。DA 仅作用于训练数据。
- **训练数据画像** 使用原始训练会话的访问频率、重复访问率、单次出现的 POI 占比、会话长度、时间间隔和相邻距离提出假设，结合基线及验证反馈选算子和参数。画像不含原始轨迹。
- **模型内置增强不叠加外部增强**：MainTUL（长期历史增强）、TrajCL（点掩码与子轨迹裁剪）、CACSR（隐空间对抗扰动）、MulT-TTE 与 TrajBERT（随机掩码）的增强属于训练目标，优先调其内部比例，不要再叠加外部轨迹增强。
- **参数优化与语义注入**：PO 按[机器可读目录](specs/catalog.json)中的单一真源白名单提交非空合法覆盖值；各参数的物理含义（`description`）会在运行时由 `harness/profile.py` 自动注入 `try_parameters` 工具 Schema 供内层 Optim Agent 参考。启用单步变更策略时，按实际 PO 父配置计算有效差异。
- 对照论文时核对目录与模型卡，未接入的模型仅作参考。
- **官方默认值与本地配置不一致时**：GETNext、CACSR、TrajCL、MainTUL 的本地 UniEnv 配置与官方仓库默认值不同，卡片已逐项标注。复现论文数字以官方仓库为准，运行 Harness 以目录为准。

---

## 三、选型 JSON 契约

需要结构化选型时输出单个 JSON 对象（严格区分三种状态）：

1. `runnable`：命中当前已接入 Harness 的可执行组合（`selection` 对应 Harness `TaskSpec`，`request` 可省略）：

```json
{"status":"runnable","selection":{"task":"Trajectory_Recovery","dataset":"porto","city":"Porto","model":"TrajBERT","mode":"po","metric_name":"MAE","higher_is_better":false}}
```

2. `reference_only`：用户明确要求比较或规划的待接入组合；命中论文实证记录用 `evidence: "paper"`，其余目录候选用 `evidence: "candidate"`，并在 `reason` 写明缺少的接入条件：

```json
{"status":"reference_only","candidate":{"task":"Trajectory_User_Linkage","dataset":"foursquare","model":"S2TUL","mode":"joint","evidence":"paper"},"reason":"当前 S2TUL-R 未接入外部数据增强。"}
```

3. `needs_input`：缺少会改变任务、数据或协议选择的关键信息时使用：

```json
{"status":"needs_input","reason":"请提供要复核的运行目录，以确定使用的用户分区和实验预算。"}
```

---

## 四、校验与执行入口

- 选型读取数据说明。训练时自动加载模型卡，增强阶段另读算子说明。策略和经验按实验协议匹配，仅复用通过门控的内容。
- 只做选型用 `python cli.py select --llm-model MODEL --query "用 TrajBERT 做 Porto 轨迹恢复 PO"`。多轮演化用 `python cli.py evolve --llm-model MODEL --query "用 TrajBERT 做 Porto 轨迹恢复 PO" --data-root DATA --rounds 2`。
- 在项目根目录运行 `python -m harness.selection` 校验目录。追加 `selection.json` 检查选型，追加 `--overrides overrides.json` 同时检查参数。
- 固定套件直接读取预设任务与分区，详见[当前实验套件与协议](references/experiments.md)。

### MulT-TTE 出行时间估计

MulT-TTE 支持 Porto 和成都单次运行，仅 Porto 已接入外层演化。训练批量默认 48。

### 恢复与生成训练

- TrajBERT 用 `Trajectory_Recovery`，选 `porto/Porto` 或 `chengdu/Chengdu`。TrajGPT 用 `Trajectory_Generation`，选 `geolife/Beijing`（默认）或 `porto/Porto`；`chengdu` 有候选数据，尚无可执行路由，只能作为参考候选返回。DSTPP 用 `Trajectory_Generation`，选 `earthquake/Unknown`。斜杠前后分别为 dataset 和 city。
- 支持 baseline 和 po。TrajGPT 最大化 Acc@5，TrajBERT 和 DSTPP 最小化 MAE。
- 使用 `--data-root` 指定 input_format 目录或其上两级的数据根目录。详见[数据集说明](references/datasets.md)。

## 五、训练预算与 Baseline 校准

轨迹策略演化默认逐条检查新增或修改的规则。同一组参数调整方向须有至少 3 个种子支持，且支持多于反对。常规规则须在本轮至少 2 个无记忆 Reference 种子上改变搜索约束，退步或停滞恢复规则可累计历轮 Reference。

每轮保留达标候选，并从通过基础检查、证据或覆盖不足的候选中最多选 1 个参加探索。按整套策略覆盖种子数降序、排除的历史正收益动作数升序、修改的结构化字段数降序、提案顺序排序。参数优先级和搜索方式均计入。查看每轮候选记录中的 `exploration_score` 和 `exploration_rank` 核对排序。

单候选仍与 Reference 做 3 个种子的完整配对搜索。配对完整、平均收益为正且搜索行为改变后，使用 3 个新种子独立复验。长期记忆在竞争和复验中关闭。

在项目根目录运行 `python -m harness.splits --data-root ../data` 检查所有可执行组合；可加 `--model TrajGPT --dataset geolife`。命令只读训练和验证输入，显示目录、内外层数量、模型参数和预算。正式部署连同数据复制 `input_format/_splits_v2`。只给旧版目录时会沿用历史划分，部署后务必先运行此检查。

- 以 [catalog.json](specs/catalog.json) 的启用状态、Harness 路由、参数默认值为准。按模型与数据集读取 [training_budgets.json](specs/training_budgets.json) 中的 `split`，其中 `source` 相对 input_format，`manifest` 相对 _splits_v2。索引与原文件共同决定分区，validation 子目录的实体副本仅供核查。不要改动冻结的索引。
- 数据根可传 data、dataset 或 input_format。检测到 _splits_v2 后，缺失清单或摘要不匹配即报错。单次 baseline、PO 和校准均只读内层验证，外层专供策略演化，正式嵌套验证和 Porto MulT-TTE 进化成功冻结后自动执行四组终测，相同配置复用得分。用 `--no-final-test` 延后终测，试跑和控制组检查不自动终测。新版成都 MulT-TTE 自动定位隔离副本，仅支持单次运行及校准。
- 接入新模型时注册模型卡和后端，逐数据集提供预算、分区清单文件名、相对路径、索引单位、输入角色及 SHA256。新格式还需实现后端的加载、验证和外层评分。先执行 `python -m harness.selection` 和上述数据检查，再开展校准。参考路径清单 model_paths.json 不自动授权执行。

首选实验使用 cohort-v1，保留原分区，只在分区内抽样。签到按训练用户 SHA-256 固定选取 250 人，MHSA GeoLife 48 人，VOLUNTEER 1000 人，终测沿用同一批用户。短训预筛按相同顺序取前四分之一用户（向下取整），默认 62、12、250 人。默认 CRR 完整搜索跳过此预筛。STHR、MM-STGED、MobilityGPT、MMTEC 两城按行程 ID 固定取训练 20000、预筛 5000、终测 2000 条测试行程。TrajCL 两城训练 8000、预筛 2000、终测 1000 条查询并保留完整候选库。验证沿用冻结分区，用户子集仅评估入选用户。备选模型不纳入本轮实验。

[预算表](specs/training_budgets.json)按模型和数据集管理。以下为默认上限，正式比较的 Baseline、Reference、Candidate 共用规则。校准和预筛均不用于最终测试。

| 模型 | 数据集 | 校准 | 预筛 | 正式 | 终测 | Patience | 预筛/正式 PO 决策 | 状态 |
|---|---|---:|---:|---:|---:|---:|---|---|
| MM-STGED | porto、chengdu | 50 | 12 | 30 | 30 | 6 | 2/4 | 待校准 |
| TrajBERT | porto、chengdu | 120 | 30 | 80 | 80 | 10 | 2/4 | 已校准，需复核末轮改善 |
| MobilityGPT | porto、chengdu | 50 | 12 | 30 | 30 | 6 | 2/4 | 待校准 |
| TrajGPT | geolife | 80 | 20 | 50 | 50 | 6 | 2/4 | 时间分区暂用旧预算，待复核 |
| TrajGPT | porto | 50 | 20 | 25 | 25 | 8 | 2/4 | 已校准 |
| MulT-TTE | porto | 60 | 5 | 20 | 50 | 10 | 2/2 | 暂定，Medium 的 30 轮未推广 |
| MulT-TTE | chengdu | 60 | — | 50 | — | 10 | —/2 | 已隔离原始 ID，待校准 |
| DSTPP | earthquake | 100 | 1 | 5 | 5 | 无 | 2/2 | 待校准 |
| MHSA | geolife（默认）、foursquare | 40 | 8 | 20 | 20 | 5 | 2/4 | 待校准 |
| GETNext | foursquare | 50 | 10 | 20 | 20 | 6 | 2/4 | 待校准 |
| STHR | porto、chengdu | 30 | 8 | 20 | 20 | 5 | 2/4 | 待校准 |
| S2TUL | foursquare、brightkite | 200 | 10 | 200 | 200 | 无 | 2/4 | 待校准 |
| TrajCL | porto、chengdu | 30 | 8 | 20 | 20 | 5 | 2/4 | 待校准 |
| VOLUNTEER | foursquare | 40 | 8 | 20 | 20 | 5 | 2/4 | 待校准 |
| CACSR | foursquare、gowalla | 50 | 8 | 20 | 20 | 6 | 2/4 | 待校准 |
| MMTEC | porto、chengdu | 40 | 10 | 25 | 25 | 6 | 2/4 | 待校准 |

1. 单次运行显式指定模型，默认使用正式预算。`--epochs` 和 `--stage-turns` 可覆盖本次设置。历史固定套件与 `--pilot` 独立，不能用来证明收敛。
2. 校准示例为 `python cli.py run --model TrajBERT --dataset porto --mode baseline --budget calibration --data-root DATA --seed 10`。固定数据版本、分区和样本数，分别使用种子 10、11、12。新版 MulT-TTE Porto 默认对齐正式规模 20,000 条。不启用参数搜索或常规早停，默认不限时，只读取训练和验证数据。
3. 使用 `python -m harness.calibrate TrajBERT porto A/split_info.json B/split_info.json C/split_info.json` 回放同一组合的验证曲线。输入位于每次运行的 `artifacts/experiments/<实验编号>/`。先检查是否需延长，再审阅建议，人工更新预算表。工具不会写回或触发训练。
4. 最佳轮次 P90 乘 1.2 向上取整到 5，末尾 10% 仍刷新最佳或曲线不够长则延长复核。回放 Patience 3、5、6、8、10、12、15、20，平均相对损失 ≤0.5%、单例 ≤1% 中取平均耗时轮数最少者。预筛从正式轮数 40% 起步，需另用候选曲线验证排名。校准上限仅为实验计划。
5. 单独运行 `python -m harness.calibrate TrajBERT porto --screen group1.json group2.json`。每个文件为相同分区和种子下至少 3 个不同候选的完整 split_info 对象组成的 JSON 数组。用当前正式上限与早停回放，找出平均 Spearman ≥0.8 且正式第一名进入预筛前二比例 ≥90% 的最短轮数。组数少时只作参考。
