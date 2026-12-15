---

## name: traj-modeling
description: 为 TrajRSI 轨迹预测、恢复、分类、生成、表示和检索选择模型、数据集及优化模式。按当前 Harness 区分可执行与参考组合，生成选型 JSON，核对签到增强、超参数和评测指标。

# TrajRSI 轨迹建模选型与优化 Skill

当前 Baseline 覆盖 6 大类任务的 14 个小模型。其中 MulT-TTE、TrajBERT 和 TrajGPT 已接入 Harness，可直接执行。DeepMove 签到预测和 DSTPP 时空事件生成是早期已接入的模型，不在新清单内，但仍保持可执行。选型以[目录](specs/catalog.json)的 `harness` 字段为准，用户指定的模型或数据不可用时保留其需求，说明接入条件。

文档链接均位于 Skill 包内。命令、配置和源码路径从包含 `cli.py` 和 `harness/` 的 TrajRSI 项目根目录解析。单独安装 Skill 时可查阅卡片和生成选型，执行与校验需要项目环境。

本 Skill 采用**两层按需加载**。

1. **选型路由阶段**：查阅下方 **6 大类任务总路由表**与[数据集说明](references/datasets.md)，按用户需求输出结构化选型 JSON，并用 `harness.selection` 对照[机器可读目录](specs/catalog.json)校验。
2. **执行与优化阶段**：选型确定后，**只加载目标模型的单模型详情卡**与[数据增强说明](references/da_operators.md)；具体固定实验批次（如 Joint76 / PO76 / AutoDL PO42）见[当前实验套件与协议](references/experiments.md)。

---

## 一、6 大类任务总路由映射表

> 优化模式：`DA` = 数据增强、`PO` = 参数优化、`PRO` = 提示词优化、`JO` = 联合优化（`joint`，先 DA 后 PO）。  
> 状态说明：`[已可执行]` 表示在[机器可读目录](specs/catalog.json)中已配置 `harness` 路由，由 `harness/profile.py` 直接加载运行；`[参考待接入]` 表示已沉淀官方仓库参数与论文语义，选型输出须用 `reference_only`，待接入对应 Backend 后即可运行。  
> 角色说明：每个子任务有一个首选模型和一个备选模型，来自飞书 Baseline 清单。

| 任务大类                                    | 子任务（`task`）                          | 数据类别         | 推荐数据集                                            | 候选模型（点击读卡片）                                  | 可用优化模式                              | 主指标（方向）              | 接入状态      |
| --------------------------------------- | ------------------------------------ | ------------ | ------------------------------------------------ | -------------------------------------------- | ----------------------------------- | -------------------- | --------- |
| **1. 轨迹预测** `Trajectory_Prediction`     | 下一地点预测 `Next_Location_Prediction`    | `checkin`    | `foursquare`（参考：`gowalla`）                       | 首选 [ROTAN](references/models/ROTAN.md)       | `baseline` / `da` / `po` / `joint`  | `Acc@5`（↑）           | `[参考待接入]` |
|                                         | 下一地点预测 `Next_Location_Prediction`    | `checkin`    | `foursquare`、`brightkite`                        | 备选 [GETNext](references/models/GETNext.md)   | `baseline` / `da` / `po` / `joint`  | `Acc@5`（↑）           | `[参考待接入]` |
|                                         | 出行时间估计 `Travel_Time_Estimation`      | `gps` + 路段属性 | `porto`、`chengdu`                                | 首选 [HierETA](references/models/HierETA.md)   | `baseline` / `po`                   | `MAE`（↓）             | `[参考待接入]` |
|                                         | 出行时间估计 `Travel_Time_Estimation`      | `gps` + 路网   | `porto`、`chengdu`                                | 备选 [MulT-TTE](references/models/MulT-TTE.md) | `baseline` / `po`                   | `MAE`（↓）             | `[已可执行]`  |
| **2. 轨迹恢复** `Trajectory_Recovery`       | 稀疏轨迹恢复 `Trajectory_Recovery`         | `gps`        | `porto`、`chengdu`（论文原用 T-Drive、Geolife、CDR，见模型卡） | 首选 [TrajBERT](references/models/TrajBERT.md) | `baseline` / `po`（论文表 7 另含 `joint`） | `MAE`（↓）             | `[已可执行]`  |
|                                         | 自由空间轨迹恢复 `Trajectory_Recovery`       | `gps`（网格）    | `porto`、`chengdu`                                | 补充 [TERI](references/models/TERI.md)         | `baseline` / `po`                   | `Recall`（↑）          | `[参考待接入]` |
| **3. 轨迹分类** `Trajectory_Classification` | 轨迹用户关联 `Trajectory_User_Linkage`     | `checkin`    | `foursquare`、`brightkite`                        | 首选 [S2TUL](references/models/S2TUL.md)       | `baseline` / `da` / `po` / `joint`  | `Acc@5`（↑） | `[参考待接入]` |
|                                         | 轨迹用户关联 `Trajectory_User_Linkage`     | `checkin`    | `foursquare`、`brightkite`                        | 备选 [MainTUL](references/models/MainTUL.md)   | `baseline` / `po`（内置长期增强）           | `Acc@5`（↑）           | `[参考待接入]` |
| **4. 轨迹生成** `Trajectory_Generation`     | 活动轨迹生成 `Trajectory_Generation`       | `checkin`    | `foursquare`                                     | [VOLUNTEER](references/models/VOLUNTEER.md)  | `baseline` / `po`                   | `JSD`（↓）             | `[参考待接入]` |
|                                         | 可控轨迹生成 `Trajectory_Generation`       | `gps`        | `geolife`、`porto`（`chengdu` 待接入）           | [TrajGPT](references/models/TrajGPT.md)      | `baseline` / `po`                   | `Acc@5`（↑，区域预测）      | `[已可执行]` |
| **5. 轨迹表示** `Trajectory_Representation` | 签到轨迹表征 `Trajectory_Representation`   | `checkin`    | `foursquare`、`gowalla`                           | [CACSR](references/models/CACSR.md)          | `baseline` / `da` / `po` / `joint`  | `Acc@5`（↑）           | `[参考待接入]` |
|                                         | GPS 轨迹表征 `Trajectory_Representation` | `gps` + 路段序列 | `porto`、`chengdu`                                | [MMTEC](references/models/MMTEC.md)          | `baseline` / `po`                   | `Acc@1`（↑，目的地预测）     | `[参考待接入]` |
| **6. 轨迹检索** `Trajectory_Retrieval`      | 轨迹相似度检索 `Trajectory_Retrieval`       | `gps`        | `porto`、`chengdu`                                | 首选 [TrajCL](references/models/TrajCL.md)     | `baseline` / `po`（内置对比增强）           | `Hit@5`（↑）           | `[参考待接入]` |
|                                         | 长轨迹相似度检索 `Trajectory_Retrieval`      | `gps`        | `porto`、`chengdu`                                | 备选 [TrajGAT](references/models/TrajGAT.md)   | `baseline` / `po`                   | `HR@10`（↑）           | `[参考待接入]` |

### 本轮实验清单与分区规则

本轮确定 7 项任务、14 个模型。下表列出各任务可用的指标，具体裁决主指标见对应卡片。↑ 表示越高越好，↓ 表示越低越好。

| 代表模型 | 建议分区单位 | 任务类型 | 主指标 |
|---|---|---|---|
| ROTAN、GETNext | 用户组 | 下一地点预测 | Recall@5 ↑ / Acc@5 ↑ |
| MulT-TTE、HierETA | 行程轨迹组 | 出行时间估计 | MAE ↓ |
| TrajBERT、TERI | 轨迹序列组 | 轨迹恢复 | MAE ↓ / Recall ↑ |
| S2TUL、MainTUL | 保留用户类别的轨迹组 | 轨迹用户关联 | Acc@5 ↑ |
| VOLUNTEER、TrajGPT | 轨迹或事件序列组 | 轨迹生成 | JSD ↓ / Acc@5 ↑ / MAE ↓ |
| CACSR、MMTEC | 下游任务样本组 | 轨迹表示 | Acc@5 ↑ / Acc@1 ↑ |
| TrajCL、TrajGAT | 查询轨迹组 | 轨迹检索 | Hit@5 ↑ / HR@10 ↑ |

下一地点预测的两张卡片均沿用目录的 `Acc@5`，可另报 `Recall@5`。轨迹生成按输出类型选指标，VOLUNTEER 比较分布，TrajGPT 评估区域预测，时间回归可另报 `MAE`。同一轮父策略和候选须使用相同指标、方向及评估样本。

### 官方训练预算与数据增强速查

下表取自各模型官方仓库默认值或论文设置，细节、出处和可调参数见各模型卡片。“未核实”表示论文与仓库均未给出。“官方 / 论文数据集”是作者使用的数据，不等于仓库已有数据：仓库目录只含 `foursquare`、`brightkite`、`gowalla`、`beijing`、`porto`、`chengdu`、`tencent`、`earthquake`，其余数据需自备，用目录数据复现的结果不能直接与论文数字比较。

| 模型 | 官方 / 论文数据集 | 官方 epochs | batch / 学习率 | 论文或仓库给出的训练时间与硬件 | 是否需要数据增强 |
|---|---|---|---|---|---|
| ROTAN | NYC、TKY（Foursquare）、CA（来源未说明） | 60（脚本） | 128 / 1e-3，warmup 加余弦 | 未核实，显存需不低于 24 GB | 否 |
| GETNext | NYC、TKY（Foursquare）、Gowalla-CA | 200 | 20 / 1e-3 | 未给时长，RTX 3090 | 否，`da` 可选 |
| HierETA | 滴滴脱敏订单（仓库仅 4 个样例文件，不公开全量） | 100 | 32 / 1e-4 | 未核实 | 否，不建议 |
| MulT-TTE | 成都（DataCastle 竞赛）、波尔图（Kaggle） | 50，patience 10 | 48 / 1e-3 | 未核实 | 否，内置路段掩码 |
| TrajBERT | T-Drive、Geolife、CDR 基站记录 | 50 | 256 / 1e-3（README 示例 1e-4） | 未核实 | 否，内置掩码 |
| TERI | T-Drive | 恢复 150，检测 50 | 128 / 3e-4 | 未核实 | 否，内置丢点与对比视图 |
| S2TUL | Foursquare（仓库仅带 NYC）、Brightkite、Gowalla | 200 | 64 / 1e-3 | 未核实 | 否，`da` 可选 |
| MainTUL | Foursquare、Weeplaces | 30，patience 3 | 512 / 1e-3 | 未核实 | 否，内置长期历史增强 |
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
| DeepMove · Foursquare NYC · po/joint | 4 组用户，每组 76 人 | 153 名独立用户 | Recall@5 增加 0.01 | 0.03 |
| MulT-TTE · Porto · po | 验证轨迹的 40% 分成 4 组，其余 60% 留给内层 | 原始 test.npy | MAE 减少 1 秒 | 3 秒 |
| TrajBERT · Porto/Chengdu · po | 训练归档中固定留出的 10% 轨迹分成 4 组 | 原始测试归档 | 初始平均基线 MAE 的 1% | 初始平均基线 MAE 的 3% |
| TrajGPT · GeoLife（默认）/Porto · po | 按完整停留点序列分组，将验证序列分为 4 组 | 封存 test.csv | Acc@5 增加 0.01 | 0.03 |
| DSTPP · Earthquake · po | 按原顺序将验证事件序列分成 4 组 | 原始测试序列 | 初始平均基线 MAE 的 1% | 初始平均基线 MAE 的 3% |

每轮用两个轮换分区各一个种子预筛 5 个提案，选 1 个与当前策略配对。正式演进使用四分区各两个种子。接受后复用候选轨迹。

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

### 遗留模型（不在新 Baseline 清单内）

以下模型保留卡片与目录登记，用户明确指定时仍可选用。`DeepMove`、`DSTPP` 仍是已接入 Harness 的可执行路由。

| 子任务 | 模型 | 接入状态 |
|---|---|---|
| 下一地点预测（`foursquare`） | [DeepMove](references/models/DeepMove.md) | `[已可执行]`，`baseline` / `da` / `po` / `joint`，`Recall@5`（↑） |
| 时空点过程生成（`earthquake`） | [DSTPP](references/models/DSTPP.md) | `[已可执行]`，`baseline` / `po`，`MAE`（↓） |
| 出行时间估计（`porto`、`chengdu`） | [DeepTTE](references/models/DeepTTE.md) | `[参考待接入]`，`MAE`（↓） |
| 地图匹配（`tencent`） | [GraphMM](references/models/GraphMM.md) | `[参考待接入]`，`Accm`（↑） |
| 轨迹异常检测（`porto`、`chengdu`） | [GM-VSAE](references/models/GMVSAE.md) | `[参考待接入]`，`AUC`（↑） |
| 出行意图预测（`beijing`） | [LIMP](references/models/LIMP.md) | `[参考待接入]`，`Acci`（↑），模式 `baseline` / `pro` |
| 活动轨迹生成（`foursquare`） | [ActSTD](references/models/ActSTD.md) | `[参考待接入]`，`JSD`（↓） |

新清单暂不包含地图匹配、轨迹异常检测和出行意图预测的模型。用户提出这些需求时使用上表的遗留模型，并说明它们不在新 Baseline 清单内。

---

## 二、运行与评测约束

- **按数据类别严格匹配**：禁止跨数据类别强配模型（如将 `gps` 数据交给 `DeepMove`）；先核对[数据集说明](references/datasets.md)与目标模型卡片的输入要求。
- **分区与防泄漏**　诊断和策略选择共享 Evolve Set。按上表指定的样本单位隔离 Held-out Set。用户关联任务保留用户类别，检索任务隔离查询轨迹。终测结果禁止进入提案、策略选择或经验写回。DA 仅作用于训练数据。
- **训练数据画像** 使用原始训练会话的访问频率、重复访问率、单次出现的 POI 占比、会话长度、时间间隔和相邻距离提出假设，结合基线及验证反馈选算子和参数。画像不含原始轨迹。
- **DeepMove 联合策略演化** 选型 JSON 保持 `mode=joint`。策略字段 `da_enabled` 默认为真。外层提案可单独切换该字段，内层按已生效的策略运行。关闭时仅运行基线和 PO，PO 预算不变。用 `effective_mode` 核对执行结果。
- **数据增强配置**：`DeepMove / foursquare` 的 `da`、`joint` 默认从十个签到算子中每轮选择一个。复跑历史五项需显式指定旧策略，详见[增强配置](references/da_operators.md)。新清单里的 ROTAN、GETNext、S2TUL、CACSR 接入后可复用签到算子，其余模型不使用签到算子。
- **模型内置增强不叠加外部增强**：MainTUL（长期历史增强）、TrajCL（点掩码与子轨迹裁剪）、TERI（丢点与对比视图）、CACSR（隐空间对抗扰动）、MulT-TTE 与 TrajBERT（随机掩码）的增强属于训练目标，优先调其内部比例，不要再叠加外部轨迹增强。
- **参数优化与语义注入**：PO 按[机器可读目录](specs/catalog.json)中的单一真源白名单提交非空合法覆盖值；各参数的物理含义（`description`）会在运行时由 `harness/profile.py` 自动注入 `try_parameters` 工具 Schema 供内层 Optim Agent 参考。启用单步变更策略时，按实际 PO 父配置计算有效差异。
- **论文对照与新模型接入**：对比上游论文或规划待接入组合时，核对目录的 `reference.paper_routes`、`reference.candidate_datasets` 与对应模型卡片；运行新模型前须先在 Harness 中注册后端与结果键。新增的 ROTAN、HierETA、TERI、MainTUL、VOLUNTEER、MMTEC、TrajGAT 在目录中只有参考信息，没有 `harness` 路由，选型输出只能用 `reference_only`。
- **官方默认值与本地配置不一致时**：GETNext、CACSR、TrajCL、MainTUL 的本地 UniEnv 配置与官方仓库默认值不同，卡片已逐项标注。复现论文数字以官方仓库为准，运行 Harness 以目录为准。

---

## 三、选型 JSON 契约

需要结构化选型时输出单个 JSON 对象（严格区分三种状态）：

1. `runnable`：命中当前已接入 Harness 的可执行组合（`selection` 对应 Harness `TaskSpec`，`request` 可省略）：

```json
{"status":"runnable","selection":{"task":"Next_Location_Prediction","dataset":"foursquare","city":"NewYork","model":"DeepMove","mode":"joint","metric_name":"Recall@5","higher_is_better":true}}
```

2. `reference_only`：用户明确要求比较或规划的待接入组合；命中论文实证记录用 `evidence: "paper"`，其余目录候选用 `evidence: "candidate"`，并在 `reason` 写明缺少的接入条件：

```json
{"status":"reference_only","candidate":{"task":"Trajectory_User_Linkage","dataset":"foursquare","model":"S2TUL","mode":"baseline","evidence":"paper"},"reason":"跨任务扩展需要为 S2TUL 注册 Harness 后端和指标。"}
```

3. `needs_input`：缺少会改变任务、数据或协议选择的关键信息时使用：

```json
{"status":"needs_input","reason":"请提供要复核的运行目录，以确定使用的用户分区和实验预算。"}
```

---

## 四、校验与执行入口

- 用户明确要求多轮策略演化时使用 `python cli.py evolve --llm-model MODEL --query "用纽约 Foursquare 做下一地点预测并联合优化 DA 和 PO" --data-root DATA --gpu-id 0 --pilot --rounds 2`。此命令示例对应 DeepMove、NewYork、joint。MulT-TTE 的 Porto PO 外层演化见[模型卡](references/models/MulT-TTE.md)。pilot 取两个诊断分区和两个选择分区的种子 10，每次训练 1 epoch，每阶段 1 次决策。去掉 pilot 使用 Joint76 原预算。封存终测独立运行。
- 选型读取数据说明。训练时自动加载模型卡，增强阶段另读算子说明。策略和经验按实验协议匹配，仅复用通过门控的内容。
- 只做选型时，运行 `python cli.py select --llm-model MODEL --query "纽约 Foursquare 做下一地点预测，联合优化"`。将 MODEL 换成已配置的模型名。模型会收到本文件、精简的目录路由和请求文本，输出经过本地校验的 JSON。
- 单次实验可运行 `python cli.py run --auto-select --llm-model MODEL --query "纽约 Foursquare 做下一地点预测，联合优化" --formatted-input target_foursquare_NewYork.csv`。仅 `runnable` 可以启动训练。缺信息或仅供参考时返回原因，禁止改用默认组合。
- 已有选型时运行 `python cli.py run --selection selection.json --formatted-input target_foursquare_NewYork.csv`。手动指定参数时，单独的 `--query` 只提供优化上下文。
- 在项目根目录运行 `python -m harness.selection` 校验目录。追加 `selection.json` 检查选型，追加 `--overrides overrides.json` 同时检查参数。
- 固定套件直接读取预设任务与分区，详见[当前实验套件与协议](references/experiments.md)。

### MulT-TTE 出行时间估计

用户指定 MulT-TTE、MulTTTE 或 MulT_TTE 时，读取[模型卡](references/models/MulT-TTE.md)，选型统一返回 `MulT-TTE`。使用 `cli.py run`，支持 Porto 和 Chengdu 的 baseline、po。默认最多训练 50 轮，验证 MAE 连续 10 轮未改善时停止，批量 48。每次训练和整个运行默认均无墙钟上限，用户可显式指定。按城市记录实际每轮耗时。

### 恢复与生成训练

- TrajBERT 用 `Trajectory_Recovery`，选 `porto/Porto` 或 `chengdu/Chengdu`。TrajGPT 用 `Trajectory_Generation`，选 `geolife/Beijing`（默认）或 `porto/Porto`；`chengdu` 尚无数据，只能作为参考候选返回。DSTPP 用 `Trajectory_Generation`，选 `earthquake/Unknown`。斜杠前后分别为 dataset 和 city。
- 两个模型使用 `cli.py run`，支持 `baseline`、`po`，主指标 `MAE`，`higher_is_better=false`。多轮演化使用 `cli.py evolve` 并明确指定 PO。新模型不使用签到算子或签到画像。
- 使用 `--data-root` 指定 input_format 目录或其上两级的数据根目录。详见[数据集说明](references/datasets.md)。
