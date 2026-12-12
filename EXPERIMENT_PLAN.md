# TrajRSI 正式实验设计方案（定稿）

> 本文档对齐 TrajAgent（NeurIPS 2025）、ModularRSI 与 RRSI 的实验范式，并结合本项目的代码架构与 RTX 5060 实测标定结果，作为论文第四章（Experiments）的完整实验规划与执行手册。
>
> 配套文档：
> - 能力验收审计报告：[TrajRSI_SELF_EVOLUTION_AUDIT.md](file:///E:/word2024/时空智能体/TrajAgent-main/TrajRSI_SELF_EVOLUTION_AUDIT.md)
> - 全量 36 项框架参数清单：[TrajRSI_PARAMETER_INVENTORY.md](file:///E:/word2024/时空智能体/TrajAgent-main/TrajRSI_PARAMETER_INVENTORY.md)

---

## 整体章节结构

**4.1 实验设置（固定协议与环境） → 4.2 主实验（基线对比与跨任务/跨底座泛化） → 4.3 消融实验（拆模块） → 4.4 参数敏感性分析（调数值） → 4.5 演化轨迹与安全回滚案例分析**

---

## 4.1 实验设置（Experimental Setup）

### 4.1.1 软硬件与推理环境

| 项目                   | 配置详情                                                                                                                                                                                                                                                                                         |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **运行环境**             | WSL2 (`Ubuntu-TrajAgent`) 独立 Conda 环境：`/opt/trajagent-conda/envs/libcity_py310_torch_cu128`（与原 CPU 环境完全隔离）                                                                                                                                                                                   |
| **Python / PyTorch** | Python **3.10.22** + **`torch 2.11.0+cu128`**（原生支持 RTX 5060 Blackwell `sm_120`）                                                                                                                                                                                                              |
| **GPU 硬件**           | `NVIDIA GeForce RTX 5060` (8GB)，通过 `eval_harness/runner.py` 与 `traj_rsi/evolution.py` 的 `--gpu-id 0` 启用，协议记录为 `device: "cuda:0"`                                                                                                                                                             |
| **兼容处理**             | 在新环境 `site-packages` 中内置 `ray.tune.suggest → ray.tune.search` 兼容垫片，未改动仓库 `UniEnv/` 代码                                                                                                                                                                                                        |
| **主实验 LLM**          | `qwen3.5-9b`（`http://10.199.194.130:8001/v1`，`enable_thinking: false`，`llm_tool_mode: "auto"`）                                                                                                                                                                                               |
| **轨迹数据与后端**          | Foursquare NewYork（380,247 条签到、15,785 个用户，`/opt/trajagent-data/bundled-nyc/dataset/input_format/target/target_foursquare_NewYork.csv`）；训练后端为 `libcity_trajectory`（内置 DeepMove 等）                                                                                                             |
| **运行确定性背书**          | 已在 `foursquare-nyc-po-release-selection-v1`（6 案例）上执行同策略连续双跑验证（[comparison.md](file:///E:/word2024/时空智能体/TrajAgent-main/eval_runs/noise_baseline/run2/0c29497eeb424afd8dee3892cc8e86c0/comparison.md)），**6/6 案例的 LLM 决策变化为 `0`，验证与测试全量指标配对差值均为 `+0.0000 ± 0.0000`**，确认配对实验差异完全源自策略变更而非重跑随机噪声。 |

### 4.1.2 双层数据划分协议（防时间泄漏 + 防策略过拟合）

| 划分层次            | 划分方式                                                                                                                                    | 回答的核心问题                                    |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| **单用户内部（时间维度）** | 按时间先后切分为 **`80% / 10% / 10%`**（train / validation / test，沿用 LibCity `TrajectoryDataset.json` 默认设定）                                      | 模型看过该用户早期的签到序列，能否准确预测其后续去向？                |
| **跨阶段隔离（用户维度）** | `diagnosis`（诊断集）、`policy_selection`（策略选择集）、`post_release`（发布后监测集）、`final_test`（封存最终测试集）四套**用户 ID 严格互不相交**（由 `check_suite_roles()` 强制校验） | TrajRSI 在一批用户上选出的优化策略，迁移到从未见过的用户群体上是否依然有效？ |

### 4.1.3 提前确定的固定实验参数（不参与敏感性扫描）

以下参数在主实验启动前一次性定死，确保所有方法在相同数据、相同训练预算和相同统计口径下公平比较：

| 类别              | 参数                | 拍板值                                                                                                                                    | 确定依据（含 RTX 5060 实测标定）                                                                                                                                                                                                            |
| --------------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **统计规模（C1–C4）** | 单案例用户数（C1）        | **`50` 用户 / 案例**                                                                                                                       | RTX 5060 标定实测（[calibration_summary.json](file:///E:/word2024/时空智能体/TrajAgent-main/eval_runs/calibration_rtx5060/calibration_summary.json)）：50 用户对应验证集 199 条、测试集 197 条，单样本分辨率 **`0.0050 < 0.01`**，消除了此前 6 用户（分辨率 `0.034`）导致的验测背离。 |
|                 | 训练轮数 `epochs`（C2） | **`5` epochs**                                                                                                                         | 实测 50 用户下 DeepMove 在 Epoch 2–3 达验证峰值（`Eval Acc = 0.2864`、`Eval Loss = 7.616`），Epoch ≥ 6 进入过拟合；`5 epochs` 完整覆盖收敛区间且 RTX 5060 单次训练仅 ~28 秒。                                                                                         |
|                 | 随机种子数（C3）         | **`3` 个固定种子**（`10, 11, 12`）                                                                                                            | 顶会标准配置，所有指标统一报告 **`Mean ± Std`**。                                                                                                                                                                                                |
|                 | 案例数（C4）           | **选择 / 监测 / 终测各 `6` 案例**（2 独立 50 人用户群 × 3 种子）                                                                                          | 兼顾统计稳健性与总耗时（单套 6 案例在 RTX 5060 上约 10–12 分钟）。                                                                                                                                                                                      |
| **搜索与公平性护栏**    | 主实验探索步数 / 演化轮数    | `stage_turns = 3`，`--rounds = 3`，`--max-consecutive-rejections = 2`                                                                    | 主实验固定搜索预算；`stage_turns` 将在 4.4 节单独做敏感性分析。                                                                                                                                                                                        |
|                 | 预算与超时护栏           | `max_extra_train_calls = 0`，`max_extra_tool_calls = 0`，`timeout_seconds = 300`，`total_seconds = 1800`                                  | 保证同训练预算公平比较，且适应 50 用户 × 5 epochs 不会误超时。                                                                                                                                                                                          |
| **主实验默认门槛**     | Selector 接纳门槛     | `min_mean_validation_gain = 0.01`，`max_case_validation_regression = 0.02`，`max_mean_extra_tokens = 1500`，`max_mean_extra_seconds = 30` | 在 50 用户（分辨率 `0.005`）下，门槛大于单样本分辨率，具备统计辨识力；`min_mean_validation_gain` 将在 4.4 节做离线重放敏感性分析。                                                                                                                                          |
|                 | 发布后监测回滚门槛         | `--rollback-drop = 0.02`（均值），`--rollback-case-drop = 0.05`（单案例熔断）                                                                      | 双门槛防均值掩盖单案例大幅退化；`--rollback-case-drop` 将在 4.4 节做离线重放分析。                                                                                                                                                                          |

> 其余 13 项工程设定（上下文截断 `best[:3]`/`records[-3:]`/`observations[-2:]`/`attempts[-5:]`、诊断内部阈值 `>2` 参数/`≥2` 划分等）保持默认值并列入论文附录超参数表，见 [TrajRSI_PARAMETER_INVENTORY.md](file:///E:/word2024/时空智能体/TrajAgent-main/TrajRSI_PARAMETER_INVENTORY.md)。

### 4.1.4 评价指标体系

1. **任务精度指标（全部报告 `Mean ± Std`）**：
   - **下一地点预测（主实验）**：预先指定 **`Recall@5` ↑** 为唯一主指标，辅报 **`Recall@1` ↑、`MRR@5` ↑、`NDCG@5` ↑**（由 `eval_harness/report.py` 自动汇总）。引用 TrajAgent 原文 `Acc@5` 时，需先对齐预测样本、命中定义与聚合口径。
   - **扩展任务指标参考（对齐 TrajAgent 原论文表 1、表 2、附录 A.2–A.4）**：

| 任务 | 常用数据集 | 代表模型 | 主指标 | 物理含义 |
|---|---|---|---|---|
| **下一地点预测** | Foursquare、Brightkite | RNN、**DeepMove**、GETNext | 原文 `Acc@5` ↑；本项目用 **`Recall@5` ↑** | 真实下一地点是否排进 Top-5 |
| **轨迹用户关联** | Foursquare、Brightkite | MainTUL、DPLink、**S2TUL** | **`Hit@5` ↑**（原文表 1 写 `Acc@5`，表 2/附录写 `Hit@5`，复现统一写 `Hit@5`） | 给定一段轨迹，真实用户是否排进 Top-5 |
| **出行时间估计** | Porto、Chengdu、Tencent | MulT-TTE、**DeepTTE**、DutyTTE | **`MAE` ↓**（辅报 `RMSE` ↓，注明时间单位） | 预测与真实行程时间的平均绝对误差 |
| **轨迹恢复** | Porto、Chengdu | TrajBERT | **`MAE` ↓** | 补全轨迹与真实轨迹的平均误差 |
| **地图匹配** | Tencent | GraphMM | **`Accₘ` ↑** | 正确匹配到路网路段的比率 |
| **出行意图预测** | Beijing | LIMP | **`Accᵢ` ↑** | 出行意图分类准确率 |
| **轨迹异常检测** | Porto、Chengdu | GM-VSAE | **`ROC-AUC` ↑** | 将异常轨迹排在正常轨迹之前的区分度 |
| **轨迹生成** | Earthquake | DSTPP | **`MAE` ↓**（附录另列 `JSD`、`RMSE` ↓） | 分布距离与预测误差 |
| **轨迹表示** | Foursquare | CACSR | **下游任务 `Acc@5` ↑** | 表征向量对下游任务的增益 |

2. **演化效率与系统可靠性指标（自进化论文必报）**：
   - **计算与交互成本**：平均训练次数（`train_attempts`）、单案例耗时（`seconds`）、LLM Token 消耗（`input + output tokens`）、工具提案合法率（`proposal_pass_rate`）。
   - **自进化健康度**：Patch 接纳率（Patch Acceptance Rate）、发布后监测退化率（Regression Rate）、回滚正确触发率。

---

## 4.2 主实验设计（Main Experiments）

### 4.2.1 对比基线（在封存 `final_test` 上同划分、同预算评估）

| 方法组                              | 说明                                                            | 对应实现                   |
| -------------------------------- | ------------------------------------------------------------- | ---------------------- |
| **1. Base Model (Default)**      | 底层轨迹模型默认参数，不经过 LLM 调参                                         | `exp-001` 基线记录         |
| **2. Original TrajAgent (`H0`)** | 原版无约束多参数优化（无策略演化）                                             | `po-unrestricted-v1`   |
| **3. Fixed Patch**               | 人工固定单次规则（如固定只开 `single_change`，不经多轮反馈演化），用于剥离“静态规则红利”与“自迭代红利” | 固定 `--policy` JSON     |
| **4. TrajRSI (Ours)**            | 完整反馈驱动自迭代演化并经 Selector 接纳发布的策略                                | `registry.json` 最终发布策略 |
| *(可选) 5. Optuna*                 | 传统 AutoML 超参搜索基线，对标 TrajAgent 原论文图 4(c)                       | 同训练预算 Optuna 对比        |

### 4.2.2 三阶段推进与跨任务/跨数据类型泛化路线

| 实验阶段 | 任务 / 数据集 / 模型组合 | 主指标与辅指标 | 实验目的与工程前提 |
|---|---|---|---|
| **阶段 1（主实验核心）** | **下一地点预测** + Foursquare NYC + **DeepMove** | 主：**`Recall@5` ↑**<br>辅：`Recall@1`、`MRR@5`、`NDCG@5` | **当前代码已完全就绪**。跑完四组基线在封存 `final_test` 上的严格对比，拿稳核心主表。 |
| **阶段 2（跨任务验证）** | **轨迹用户关联** + Foursquare + **S2TUL** | 主：**`Hit@5` ↑** | 同为签到数据，验证任务与小模型变化后策略演化是否仍有收益。*前提：在 `harness/profiles.json` 中注册 `S2TUL` 及其参数空间。* |
| **阶段 3（跨数据类型验证）** | **出行时间估计** + Porto + **DeepTTE** | 主：**`MAE` ↓**<br>辅：`RMSE` ↓ | 验证从签到排序任务扩展到 GPS 回归任务的能力。*前提：注册 `DeepTTE`，设置 `higher_is_better: false`，并将 Selector 接纳门槛由 Recall@5 的 0.01 改定为 MAE 绝对/相对降幅门槛。* |

### 4.2.3 跨底座 LLM 稳健性与迁移实验（对标 RRSI 表 3–4 & TrajAgent 表 3）

- **主实验底座**：`Qwen3.5-9B`。
- **跨底座零样本策略迁移**：将 `Qwen3.5-9B` 演化并接纳的最终策略直接加载给未参与搜索的更小底座（如本机 Ollama 已部署的 `Qwen3.5-4B` 或 `Qwen2.5-7B`）运行 `final_test`，验证演化出的策略机制是否能跨底座能力水平泛化（成本极低，直接对标 RRSI 表 4）。

### 4.2.4 论文主表格式模板

| 任务 | 数据集 | 任务模型 | 主指标 | Base Model | Original TrajAgent (`H0`) | Fixed Patch | **TrajRSI (Ours)** | Δ Tokens / Δ Time |
|---|---|---|---|---:|---:|---:|---:|---:|
| Next-Loc | Foursquare NYC | DeepMove | `Recall@5` ↑ | Mean ± Std | Mean ± Std | Mean ± Std | **Mean ± Std** | … |
| TUL | Foursquare | S2TUL | `Hit@5` ↑ | Mean ± Std | Mean ± Std | Mean ± Std | **Mean ± Std** | … |
| TTE | Porto | DeepTTE | `MAE` ↓ | Mean ± Std | Mean ± Std | Mean ± Std | **Mean ± Std** | … |

---

## 4.3 消融实验（Ablation Study）

通过“0/1 开关”逐项移除核心模块，用单张消融表验证每个设计的必要性（均已有现成 CLI 开关）：

| 优先级      | 消融变体                                       | 代码实现方式                                                                                        | 要证明的核心结论                                                                                         |
| -------- | ------------------------------------------ | --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| **必做 1** | **`w/o Feedback`**（去历史拒绝反馈）                | `evolution.py --no-feedback`                                                                  | 去掉上一轮拒绝反馈（如 `po_no_change`）后，Proposer 无法自主修正策略，会在无效补丁上重复打转（对标 ModularRSI 6.4 & TrajAgent 2.4.1）。 |
| **必做 2** | **`w/o Proposal Reg.`**（去提案侧正则化）           | 对比完整补丁 vs 仅开 `single_change`（去 `avoid_noop_po`）vs 无限制 `po-unrestricted-v1`                    | 对标 **RRSI 表 2**：不限单参数易多参数混改导致归因失败；仅限单参数不加防空改引导易触发 `po_no_change` 工具失败。                           |
| **必做 3** | **`w/o Selection Gate`**（去选择侧门槛）           | 通过 `--criteria` 将接纳门槛设为极宽松贪心选择（`min_mean_validation_gain=1e-6`，放宽退化与成本上限）                     | 对标 **RRSI 表 2**：无选择约束易放行噪声收益或高开销补丁，导致封存 `final_test` 泛化下降、Token 上涨。                              |
| **推荐 4** | **`w/o Re-diagnosis`**（去每轮动态再诊断）           | `evolution.py --no-refresh-diagnosis`                                                         | 对比“静态初始诊断”与“每轮增量再诊断”，检验新轨迹诊断对多轮演进的贡献。                                                            |
| **推荐 5** | **`w/o Experience` / `w/o Gate`**（经验回写与门控） | 对比三档：关检索 vs `--auto-writeback --writeback-quality helpful unverified`（宽松）vs 仅 `helpful`（严格门控） | 对标 **TrajAgent 表 4 & 记忆污染**：验证经验复用收益，以及门控过滤能否防止低质量经验污染决策。                                        |

> **说明**：`policy_registry`（原子锁）、`check_suite_roles`（数据隔离校验）、`parent_signature`（配对一致性校验）和 `release.py`（发布后回滚）属于工程与安全保障机制，不放入消融表，改在方法章节与 4.5 节展示。

---

## 4.4 参数敏感性分析（Parameter Sensitivity Analysis）

保留完整系统，只变动单个关键数值（多档对比，用折线图/柱状图呈现）：

| 优先级         | 讨论参数                           | 对比档位与实验做法                                          | 回答的问题与注意事项                                                                                                                      |
| ----------- | ------------------------------ | -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| **1. 搜索深度** | **`stage_turns`**              | 在线跑 **`2、3、5`**（固定外层 `--rounds`）                   | 每次评估策略时给 LLM 几次调参机会，验证 Recall@5 收益与训练次数/耗时的权衡及饱和点（对标 TrajAgent 图 4a）。*注意区分：`stage_turns` 是单次评估内的调参轮数，`--rounds` 是外层提出新策略的演化轮数。* |
| **2. 接纳门槛** | **`min_mean_validation_gain`** | 用选择集已有候选评估日志**离线重放 `0.005、0.01、0.02`**（其余接纳条件固定）   | 观察不同门槛下被接纳的策略及对应的留出表现与成本权衡。*严谨性说明：离线重放反映的是**单轮 Selector 判定敏感性**（多轮中第 1 轮结果会改变第 2 轮父策略）。*                                        |
| **3. 回滚熔断** | **`--rollback-case-drop`**     | 用监测集已有日志**离线重放 `0.02、0.05、0.08`**（固定均值回滚门槛 `0.02`） | 单独分析单案例最差退化门槛在“误回滚”与“漏拦截”之间的权衡。*注意区分：回滚阈值回答“多差才该回滚”，而用户规模（如可选对比 `6、30、50` 人，对标 ModularRSI 图 2）回答“数据更多时结论是否更稳”。*                 |

---

## 4.5 演化轨迹与安全发布/回滚案例分析（Evolution Dynamics & Rollback Case Study）

补齐自进化系统“持续性”与“可靠性”的定性+定量证据链：

1. **多轮自主演进案例（`P0 → P1 → P2`）**：追踪同一 `study.json` 与 `patch.json` 链路，展示 Round 1 因 `po_no_change` 被拒 → Round 2 由反馈路由自动生成 `single_change_avoid_noop` 并被接纳 → Round 3 在新父策略上继续演化的完整过程。
2. **发布后监测与回滚案例**：展示新策略写入 `registry.json` 后被独立新进程加载生效的真实轨迹；并在监测集触发单案例或均值退化熔断后，`release.py` 原子恢复至旧策略、后续新进程自动切回旧策略的完整日志证据。
