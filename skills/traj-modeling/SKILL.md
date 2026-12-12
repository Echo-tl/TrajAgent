---
name: traj-modeling
description: 为 TrajRSI 轨迹预测、恢复、分类、生成、表示和检索选择模型、数据集及优化模式。按当前 Harness 区分可执行与参考组合，生成选型 JSON，核对签到增强、超参数和评测指标。
---

# TrajRSI 轨迹建模选型与优化 Skill

当前支持 DeepMove 签到预测、TrajBERT 掩码恢复和 DSTPP 时空事件生成。选型以[目录](specs/catalog.json)的 `harness` 字段为准，用户指定的模型或数据不可用时保留其需求，说明接入条件。

文档链接均位于 Skill 包内。命令、配置和源码路径从包含 `cli.py` 和 `harness/` 的 TrajRSI 项目根目录解析。单独安装 Skill 时可查阅卡片和生成选型，执行与校验需要项目环境。

本 Skill 采用**两层按需加载**。
1. **选型路由阶段**：查阅下方 **6 大类任务总路由表**与[数据集说明](references/datasets.md)，按用户需求输出结构化选型 JSON，并用 `harness.selection` 对照[机器可读目录](specs/catalog.json)校验。
2. **执行与优化阶段**：选型确定后，**只加载目标模型的单模型详情卡**与[数据增强说明](references/da_operators.md)；具体固定实验批次（如 Joint76 / PO76 / AutoDL PO42）见[当前实验套件与协议](references/experiments.md)。

---

## 一、6 大类任务总路由映射表

> 优化模式：`DA` = 数据增强、`PO` = 参数优化、`PRO` = 提示词优化、`JO` = 联合优化（`joint`，先 DA 后 PO）。  
> 状态说明：`[已可执行]` 表示在[机器可读目录](specs/catalog.json)中已配置 `harness` 路由，由 `harness/profile.py` 直接加载运行；`[参考待接入]` 表示已沉淀论文语义与参数规格，选型输出须用 `reference_only`，待接入对应 Backend 后即可运行。

| 任务大类 | 子任务（`task`） | 数据类别 | 推荐数据集 | 候选模型（点击读卡片） | 可用优化模式 | 主指标（方向） | 接入状态 |
|---|---|---|---|---|---|---|---|
| **1. 轨迹预测**<br>`Trajectory_Prediction` | 下一地点预测<br>`Next_Location_Prediction` | `checkin` | `foursquare`（参考：`brightkite`、`gowalla`） | [DeepMove](references/models/DeepMove.md) | `baseline` / `da` / `po` / `joint` | `Recall@5`（↑） | `[已可执行]`（`foursquare`） |
| | 下一地点预测<br>`Next_Location_Prediction` | `checkin` | `foursquare`、`brightkite` | [GETNext](references/models/GETNext.md) | `baseline` / `da` / `po` / `joint` | `Acc@5`（↑） | `[参考待接入]` |
| | 出行时间估计<br>`Travel_Time_Estimation` | `gps` | `porto`、`chengdu` | [DeepTTE](references/models/DeepTTE.md) | `baseline` / `po`（论文表 7 另含 `joint`） | `MAE`（↓） | `[参考待接入]` |
| **2. 轨迹恢复**<br>`Trajectory_Recovery` | 稀疏轨迹恢复<br>`Trajectory_Recovery` | `gps` | `porto`、`chengdu` | [TrajBERT](references/models/TrajBERT.md) | `baseline` / `po`（论文表 7 另含 `joint`） | `MAE`（↓） | `[已可执行]` |
| | 地图匹配<br>`Map_Matching` | `map` | `tencent` | [GraphMM](references/models/GraphMM.md) | `baseline` / `da` / `po` / `joint` | `Accm`（↑） | `[参考待接入]` |
| **3. 轨迹分类**<br>`Trajectory_Classification` | 轨迹用户关联<br>`Trajectory_User_Linkage` | `checkin` | `foursquare`、`brightkite` | [S2TUL](references/models/S2TUL.md) | `baseline` / `da` / `po` / `joint` | `Hit@5` / `Acc@5`（↑） | `[参考待接入]` |
| | 轨迹异常检测<br>`Trajectory_Anomaly_Detection` | `gps` | `porto`、`chengdu` | [GM-VSAE](references/models/GMVSAE.md) | `baseline` / `po`（论文表 7 另含 `joint`） | `AUC`（↑） | `[参考待接入]` |
| | 出行意图预测<br>`Intent_Prediction` | `checkin_annotated` | `beijing` | [LIMP](references/models/LIMP.md) | `baseline` / `pro` | `Acci`（↑） | `[参考待接入]` |
| **4. 轨迹生成**<br>`Trajectory_Generation` | 活动轨迹生成<br>`Trajectory_Generation` | `checkin` | `foursquare` | [ActSTD](references/models/ActSTD.md) | `baseline` / `da` / `po` / `joint` | `JSD`（↓） | `[参考待接入]` |
| | 时空点过程生成<br>`Trajectory_Generation` | `time_series` | `earthquake` | [DSTPP](references/models/DSTPP.md) | `baseline` / `po` | `MAE`（↓） | `[已可执行]` |
| **5. 轨迹表示**<br>`Trajectory_Representation` | 签到轨迹表征<br>`Trajectory_Representation` | `checkin` | `foursquare`、`gowalla` | [CACSR](references/models/CACSR.md) | `baseline` / `da` / `po` / `joint` | `Acc@5`（↑） | `[参考待接入]` |
| **6. 轨迹检索**<br>`Trajectory_Retrieval` | 轨迹相似度检索<br>`Trajectory_Retrieval` | `gps` | `porto`、`chengdu` | [TrajCL](references/models/TrajCL.md) | `baseline` / `po`（内置对比增强） | `Hit@5`（↑） | `[参考待接入]` |

---

## 二、运行与评测约束

- **按数据类别严格匹配**：禁止跨数据类别强配模型（如将 `gps` 数据交给 `DeepMove`）；先核对[数据集说明](references/datasets.md)与目标模型卡片的输入要求。
- **用户群隔离与防泄漏**：诊断、策略选择与封存终测的用户群严格隔离；封存终测结果禁止进入提案、策略选择或经验写回。DA 仅作用于训练会话，验证/测试集保持不变。
- **训练数据画像** 使用原始训练会话的访问频率、重复访问率、单次出现的 POI 占比、会话长度、时间间隔和相邻距离提出假设，结合基线及验证反馈选算子和参数。画像不含原始轨迹。
- **DeepMove 联合策略演化** 选型 JSON 保持 `mode=joint`。策略字段 `da_enabled` 默认为真。外层提案可单独切换该字段，内层按已生效的策略运行。关闭时仅运行基线和 PO，PO 预算不变。用 `effective_mode` 核对执行结果。
- **数据增强配置**：`DeepMove / foursquare` 的 `da`、`joint` 默认从十个签到算子中每轮选择一个。复跑历史五项需显式指定旧策略，详见[增强配置](references/da_operators.md)。
- **参数优化与语义注入**：PO 按[机器可读目录](specs/catalog.json)中的单一真源白名单提交非空合法覆盖值；各参数的物理含义（`description`）会在运行时由 `harness/profile.py` 自动注入 `try_parameters` 工具 Schema 供内层 Optim Agent 参考。启用单步变更策略时，按实际 PO 父配置计算有效差异。
- **论文对照与新模型接入**：对比上游论文或规划待接入组合时，核对目录的 `reference.paper_routes`、`reference.candidate_datasets` 与对应模型卡片；运行新模型前须先在 Harness 中注册后端与结果键。

---

## 三、选型 JSON 契约

需要结构化选型时输出单个 JSON 对象（严格区分三种状态）：

1. **`runnable`**：命中当前已接入 Harness 的可执行组合（`selection` 对应 Harness `TaskSpec`，`request` 可省略）：

```json
{"status":"runnable","selection":{"task":"Next_Location_Prediction","dataset":"foursquare","city":"NewYork","model":"DeepMove","mode":"joint","metric_name":"Recall@5","higher_is_better":true}}
```

2. **`reference_only`**：用户明确要求比较或规划的待接入组合；命中论文实证记录用 `evidence: "paper"`，其余目录候选用 `evidence: "candidate"`，并在 `reason` 写明缺少的接入条件：

```json
{"status":"reference_only","candidate":{"task":"Trajectory_User_Linkage","dataset":"foursquare","model":"S2TUL","mode":"baseline","evidence":"paper"},"reason":"跨任务扩展需要为 S2TUL 注册 Harness 后端和指标。"}
```

3. **`needs_input`**：缺少会改变任务、数据或协议选择的关键信息时使用：

```json
{"status":"needs_input","reason":"请提供要复核的运行目录，以确定使用的用户分区和实验预算。"}
```

---

## 四、校验与执行入口

- 用户明确要求多轮策略演化时使用 `python cli.py evolve --llm-model MODEL --query "用纽约 Foursquare 做下一地点预测并联合优化 DA 和 PO" --data-root DATA --gpu-id 0 --pilot --rounds 2`。仅支持 DeepMove、NewYork、joint。pilot 取两个诊断分区和两个选择分区的种子 10，每次训练 1 epoch，每阶段 1 次决策。去掉 pilot 使用 Joint76 原预算。封存终测独立运行。
- 选型读取数据说明。训练时自动加载模型卡，增强阶段另读算子说明。策略和经验按实验协议匹配，仅复用通过门控的内容。

- 只做选型时，运行 `python cli.py select --llm-model MODEL --query "纽约 Foursquare 做下一地点预测，联合优化"`。将 MODEL 换成已配置的模型名。模型会收到本文件、精简的目录路由和请求文本，输出经过本地校验的 JSON。
- 单次实验可运行 `python cli.py run --auto-select --llm-model MODEL --query "纽约 Foursquare 做下一地点预测，联合优化" --formatted-input target_foursquare_NewYork.csv`。仅 `runnable` 可以启动训练。缺信息或仅供参考时返回原因，禁止改用默认组合。
- 已有选型时运行 `python cli.py run --selection selection.json --formatted-input target_foursquare_NewYork.csv`。手动指定参数时，单独的 `--query` 只提供优化上下文。
- 在项目根目录运行 `python -m harness.selection` 校验目录。追加 `selection.json` 检查选型，追加 `--overrides overrides.json` 同时检查参数。
- 固定套件直接读取预设任务与分区，详见[当前实验套件与协议](references/experiments.md)。

### 恢复与生成训练

- TrajBERT 用 `Trajectory_Recovery`，选 `porto/Porto` 或 `chengdu/Chengdu`。DSTPP 用 `Trajectory_Generation`，选 `earthquake/Unknown`。斜杠前后分别为 dataset 和 city。
- 两个模型使用 `cli.py run`，支持 `baseline`、`po`，主指标 `MAE`，`higher_is_better=false`。仅 DeepMove 支持当前 Joint76 外层演化。新模型不使用签到算子或签到画像。
- 使用 `--data-root` 指定 input_format 目录或其上两级的数据根目录。详见[数据集说明](references/datasets.md)。
