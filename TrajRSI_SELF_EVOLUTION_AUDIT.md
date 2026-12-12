# TrajRSI 自我迭代优化能力验收审计报告

- **审计对象**：`E:\word2024\时空智能体\TrajAgent-main`（核心模块 `traj_rsi/`、`harness/`、`eval_harness/` 及 `eval_runs/` 真实与模拟实验记录）
- **审计日期**：2026-11-28
- **审计范围与原则**：纯只读静态审计 + 既有单元测试复核（`python -m pytest -v`，27 passed / 12 subtests passed），未修改任何 H0 基线代码、配置、Selector 阈值或实验结果，未启动新的训练任务。严格区分**已实现**、**单元测试已通过**、**真实实验已验证**与**尚未验证**。

---

## 一、总体结论

### 1.1 当前能力等级判定：**初级 L2（受限反馈驱动的策略自动化闭环，尚未达到 L3 持续自我迭代优化）**

| 等级 | 定义 | 当前判定 | 核心判断依据 |
|---|---|---|---|
| **L1：自动化实验与 Patch 执行** | 具备固定协议实验、轨迹诊断、策略 Patch 应用、Selector 判定、原子版本切换与回滚机制 | **已达成（PASS）** | 代码与真实运行已验证完整工程流水线：`diagnosis.py` → `strategy.py` → `evolution.py` → `policy_registry.py` → `release.py`，27 项单元测试全部通过。 |
| **L2：反馈驱动的策略迭代闭环** | 上一轮真实评估反馈能够影响下一轮策略候选，并具备可靠的接纳、拒绝与回滚路径 | **部分达成 / 当前所处等级（PARTIAL）** | 真实实验已证明：① 第 2 轮 `propose()` 读取并引用了第 1 轮拒绝记录，跳过已评估策略；② Selector 在真实实验中分别验证了拒绝路径与接纳路径，新进程能自动加载已发布策略。**但** Proposer 只是硬编码 3 分支规则机，不能按拒绝原因自动推理新策略；经验蒸馏未回写闭环；回滚仅通过人工注入模拟退化报告演练，尚未见自然回归回滚。 |
| **L3：稳定、持续且泛化的自我优化** | 多轮持续进化产生统计学可靠的泛化性能提升，在封存最终测试集、多模型与多数据集上得到验证 | **未达成（FAIL / NOT TESTED）** | ① 封存最终测试集（`final_test`）从未运行；② 唯一被接纳策略在同批选择集测试 Recall@5 均值反降 `-0.0312`，在独立监测集验证 Recall@5 均值反降 `-0.0172`（单案例退化 `-0.1034`）；③ 缺少 Baseline vs Fixed Patch vs TrajRSI 三臂对照；④ 仅限单一模型（DeepMove）、单一数据集（Foursquare NYC）、单轮接纳。 |

### 1.2 已有真实实验支持的结论 vs 尚未被真实实验证实的结论

- **已有真实实验支持**：
  1. 在 `eval_runs/traj_rsi_two_rounds/real` 中，真实 LLM（`qwen3.5-9b`）+ 真实 LibCity（`DeepMove` on `Foursquare/NewYork`）完成了 2 轮策略评估，第 1 轮因新增 `po_no_change` 工具失败被拒，第 2 轮读取了该拒绝记录并切换为 `skip_repeated_po`（随后因验证增益 `0.0000 < 0.01` 被拒，保持原策略 `po-unrestricted-v1`）。
  2. 在 `eval_runs/traj_rsi_release/real` 中，通过人工传入 `--release-candidate` 启用 `single_change_avoid_noop`，在 6 个配对案例（2 个独立用户群 × 3 个随机种子，共 36 次训练）上取得验证 Recall@5 均值 `+0.0228 ± 0.0316` 且无新增失败与超时，被 Selector 接纳并将正式注册表切换为 `po-a0c19a38e80df789a12f`。
  3. 在 `eval_runs/traj_rsi_release/monitoring` 中，新进程自动从注册表读取 `po-a0c19a38e80df789a12f` 并在 4 个独立监测案例上执行单参数约束检查（8 次 PO 提案全部合法）。
  4. 在 `eval_runs/traj_rsi_release/real_release_drill` 中，对复制的注册表注入人工构造的 `-0.10` 退化监测报告后，`release.py` 原子恢复至 `po-unrestricted-v1`，新进程真实运行确认旧策略生效。
- **尚未被真实实验证实**：
  1. **策略迭代带来真实泛化收益**：封存的 `final_test` 套件从未运行；已接纳策略在独立监测集上的验证 Recall@5 均值为 `-0.0172`（反而低于原始策略）。
  2. **按拒绝原因自适应生成新策略**：从第 1 轮 `po_no_change` 失败到提出 `avoid_noop_po=True`，是由人工修改代码并显式传入 `--release-candidate` 完成的，而非系统自主推理或切换。
  3. **多轮连续接纳与持续演进**：尚未出现 `P0 → P1 → P2` 的多轮真实连续进化链。
  4. **经验回写对策略演化的正向闭环**：所有真实策略演化实验均关闭经验检索（`experience_retrieval=false`），离线蒸馏产物 `distilled_experiences.json` 未接回在线系统。
  5. **跨模型、跨数据集、跨任务泛化**：`harness/profiles.json` 中仅配置了 `Next_Location_Prediction` + `foursquare` + `DeepMove`。

---

## 二、五个维度的验收表

### 2.1 总览表

| 维度 | 验收维度名称 | 总体结论 | 能力成熟度区分 | 核心短板摘要 |
|---|---|---|---|---|
| **维度 1** | 反馈闭环完整性 | **PARTIAL** | 工程主链路已实现且真实跑通；经验回写与动态再诊断**未闭合** | `distill.py` 仅输出离线候选；真实演化全程关闭经验检索；多轮复用静态诊断报告 |
| **维度 2** | 反馈驱动的策略迭代 | **PARTIAL** | 历史拒绝读取与防重复已实现并有真实日志；按拒绝原因动态改策略**未实现** | `propose()` 为 3 规则硬编码状态机；`avoid_noop_po` 需人工 CLI 触发；无反馈开关真实消融 |
| **维度 3** | 策略选择可靠性 | **PARTIAL** | 配对评测、独立划分、拒绝/接纳已真实跑通；验测不一致与自然回滚**未解决** | 选择集 6 用户/1 epoch 方差极大（验涨测跌）；监测仅看均值放过 `-0.1034` 单例退化；回滚仅模拟注入演练 |
| **维度 4** | 实际优化效果 | **FAIL** | 已有少量真实对照，但**未证明实际优化收益**且基线与指标缺失 | 缺 Fixed Patch 对照；封存 `final_test` 0 次运行；缺 `Recall@10`/`NDCG@10`；独立监测验证均值 `-0.0172` |
| **维度 5** | 持续性与泛化能力 | **NOT TESTED** | 仅验证了单次发布后新进程生效；多轮持续进化、跨模型/数据集、经验复用**均未验证** | 0 次多轮连续接纳；0 次自然退化回滚；仅 DeepMove + Foursquare NYC；0 次蒸馏经验复用 |

### 2.2 分项明细表

| 维度 | 检查子项 | 状态 | 证据级别（已实现 / 已测 / 真实实验已验证 / 未验证） | 简要说明 |
|---|---|---|---|---|
| 1 | 关联每轮实验、诊断结果与 Patch | **PASS** | 真实实验已验证 | `patch.json`、`decision.json`、`registry.json` 通过 `round_id`、`study_id`、`patch_id`、`diagnostic_id`、`evaluation_id` 完整串联 |
| 1 | 记录候选策略的生成依据 | **PASS** | 真实实验已验证 | `PolicyPatch` 记录 `reason`、`expected_effect`、`diagnostic`、`rule`、`feedback` |
| 1 | 记录候选策略的执行结果与评估指标 | **PASS** | 真实实验已验证 | `report.json`、`comparison.json`、`ledger.jsonl`、`metrics/*.json` 完整落盘 |
| 1 | 记录 Selector 判断依据与拒绝原因 | **PASS** | 真实实验已验证 | `decision.json` 与 `registry.json["decisions"]` 记录 `acceptance_status`、`reasons`、`validation_criteria` 与逐案指标 |
| 1 | 追踪正式生效的策略版本 | **PASS** | 真实实验已验证 | `policy_registry.py` 通过 `commit.lock` 原子读写 `registry.json["current"]` 与 `release` |
| 1 | 失败时恢复之前的策略版本 | **PARTIAL** | 单元测试 + 模拟注入隔离演练已验证；自然退化未验证 | `release.py:assess()` 可原子回滚到 `release["previous"]`，但真实环境中仅用人工注入 `-0.10` 报告演练 |
| 1 | 经验回写闭环 | **FAIL** | 仅实现单 run 内存记录与离线蒸馏，**未回写到策略演化闭环** | `distill.py` 输出 `status: "offline_candidates"`；`evolution.py` 默认 `experience_retrieval=False` 且不读取蒸馏经验 |
| 2 | 下一轮 Proposer 读取上一轮评估结果 | **PASS** | 真实实验已验证 | `evolution.py:prior_feedback()` 读取 `registry.json` 并写入下轮 `patch.json["feedback"]` |
| 2 | 根据拒绝原因改变下一轮候选策略 | **FAIL** | **未真正实现** | `strategy.py:propose()` 仅按固定顺序枚举 `single_change` → `skip_repeated_po`；第 1 轮因 `po_no_change` 被拒后未切向 `avoid_noop_po`，而是切向 `skip_repeated_po`（当时重复数为 0） |
| 2 | 识别并跳过已评估配置 | **PARTIAL** | 单元测试已通过；真实实验未触发命中 | `experiment_tools.py:88-96` 实现了 `po_duplicate` 拦截，但真实第 2 轮中参考/候选重复尝试均为 `0`，未真实触发 |
| 2 | 避免重复生成等价候选策略 | **PASS** | 单元测试 + 真实实验已验证 | `strategy.py:48` 通过 `tried = {item["policy_rule"] ...}` 避免对同一父策略重复生成相同规则 Patch |
| 2 | 关闭历史反馈后的真实消融对比 | **NOT TESTED** | 尚未开展 | 缺少 `evolution.py` 开启 vs 关闭 `prior_feedback` 的真实对照实验（现有 `retrieval-ab` 仅针对单次运行的在线经验检索，且收益为 `0.0000`） |
| 3 | 同条件下配对比较 | **PASS** | 真实实验已验证 | `eval_harness/report.py:compare()` 强制校验 `protocol_sha256`、`llm_identity`、`harness_source`、种子、用户划分及 `parent_signature` |
| 3 | 独立评测机制（cohort 隔离） | **PASS** | 单元测试 + 真实实验已验证 | `strategy.py:check_suite_roles()` 强制校验 diagnosis/selection/final/monitoring 四套用户群完全不相交；`diagnosis.py` 禁止读取 `final_test` |
| 3 | 正确处理验证集与测试集不一致 | **FAIL** | 真实实验暴露明显缺陷 | 选择集验证 `+0.0228` 但测试 `-0.0312`；监测集验证 `-0.0172` 但测试 `+0.0304`。系统在极小样本（6 用户/1 epoch）下仅靠点估计均值做判定，缺乏统计稳定性约束 |
| 3 | 正确拒绝退化/不合格策略 | **PASS** | 真实实验已验证 | `traj_rsi_two_rounds/real` 两轮分别因 `tool failures increased` 与 `mean_validation_gain < 0.01` 被正确拒绝 |
| 3 | 接纳合格策略并生效 | **PASS** | 真实实验已验证 | `traj_rsi_release/real` 通过全部预设门槛被接纳，新进程在 `monitoring` 中自动加载生效 |
| 3 | 策略回归后执行回滚 | **PARTIAL** | 单元测试 + 隔离模拟注入演练已验证；真实自然回归未验证 | `real_release_drill` 验证了原子回滚及新进程恢复旧策略，但触发源为人工构造的 `-0.10` 模拟报告；真实监测中单例 `-0.1034` 未触发回滚 |
| 4 | Baseline / Fixed Patch / TrajRSI 三臂对照 | **FAIL** | 缺失 Fixed Patch 独立对照 | 现有实验仅有 `po-unrestricted-v1`（Baseline）与单个候选策略的两臂配对，未区分固定人工 Patch 与反馈驱动 TrajRSI |
| 4 | 多指标与多随机种子统计（含均值±标准差） | **PARTIAL** | 真实数据有 `Recall@1/5`、`MRR@5`、`NDCG@5`，**缺 `Recall@10`/`NDCG@10`** | 选择集 3 seeds、监测集 2 seeds；`report.json` 仅汇总 `Recall@5` 且未报标准差（本文第四节从原始 `summary.json` 补算了完整均值±标准差） |
| 4 | 封存最终测试集泛化验证 | **NOT TESTED** | **0 次运行** | `foursquare_nyc_po_final_test.json` 与 `foursquare_nyc_po_pilot_final_test.json` 均无任何真实运行记录 |
| 5 | 多轮连续策略迭代（≥2 轮真实演进） | **PARTIAL** | 仅跑过 2 轮且 2 轮全拒；未出现连续接纳演进 | `traj_rsi_two_rounds/real` 两轮均被拒；`traj_rsi_release/real` 仅跑 1 轮 |
| 5 | 新策略在后续实验中持续生效 | **PASS** | 真实实验已验证 | `traj_rsi_release/monitoring` 确认新进程读取 `registry.json` 并执行 `po-a0c19a38e80df789a12f` |
| 5 | 真实策略退化与回滚案例 | **NOT TESTED** | 无真实自然退化回滚案例 | 仅存在模拟注入的隔离演练（`real_release_drill`） |
| 5 | 跨模型 / 跨数据集 / 跨任务验证 | **NOT TESTED** | **0 次实验** | `harness/profiles.json` 仅定义 `Next_Location_Prediction` / `foursquare` / `DeepMove` |
| 5 | 复用历史经验 | **NOT TESTED** | 在策略演化中 **0 次启用** | `traj_rsi_two_rounds` 与 `traj_rsi_release` 全部 `experience_retrieval=false`；`retrieval-ab` 显示开启在线检索后验证/测试增益均为 `0.0000` |

---

## 三、证据索引

### 3.1 核心代码与关键函数

| 模块文件 | 关键函数 / 类与行号 | 审计发现 |
|---|---|---|
| `traj_rsi/strategy.py` | `AcceptanceCriteria` (L11-17), `PolicyPatch` (L20-32), `propose()` (L35-83), `check_suite_roles()` (L86-105), `select()` (L123-198) | `propose()` 仅硬编码 3 条规则：`single_change_avoid_noop`（需显式 `avoid_noop=True`）、`single_change`、`skip_repeated_po`；不解析 `feedback["reasons"]`。`select()` 以 `include_test=False` 配对比较验证分、训练/工具失败与成本。 |
| `traj_rsi/evolution.py` | `commit_decision()` (L19-38), `evaluate_round()` (L41-86), `prior_feedback()` (L89-111), `cycle()` (L114-164), `main()` (L167-198) | 实现预算控制、多轮循环、历史反馈读取与原子提交。`--experience-retrieval` 默认 `False` (L183)；`--release-candidate` 为人工布尔开关 (L178-179)；循环中始终复用同一个静态 `--diagnosis-report` (L120, L140)。 |
| `traj_rsi/release.py` | `assess()` (L15-54) | 读取注册表 `release` 与配对监测报告，仅按均值下降 `gain <= -monitor["max_mean_validation_drop"]` (L38) 触发原子回滚，无单案例退化上限。 |
| `traj_rsi/diagnosis.py` | `RULES` (L14-39), `extract_run()` (L46-131), `identify_patterns()` (L159-189) | 仅支持 4 类预设规则诊断；强制拒绝 `final_test` 数据 (L50-51, L197-198)。 |
| `traj_rsi/distill.py` | `retrieval_quality()` (L30-62), `distill()` (L65-120), `main()` (L143-167) | 离线蒸馏仅生成 `status: "offline_candidates"` (L160)，无任何代码将其写回 `ExperienceMemory` 或供 `evolution.py` 消费。 |
| `harness/policy_registry.py` | `INITIAL_POLICY` (L8), `active_policy()` (L15-17), `published_policy()` (L20-24), `registry_transaction()` (L27-43) | 使用排他锁 `commit.lock` 实现注册表原子读写，供新进程加载正式策略。 |
| `harness/experiment_tools.py` | `try_parameters()` (L69-97) | 运行时强制执行 `max_effective_changes`（产生 `po_no_change`/`po_change_limit`）与 `skip_repeated_po`（产生 `po_duplicate`）。 |
| `harness/context.py` | `build_context()` (L7-63) | 当 `policy.avoid_noop_po=True` 时，向 LLM 注入 `po_parent_configuration`、`po_previous_overrides` 及防空改提示 (L45-58)。 |
| `harness/loop.py` & `harness/experience.py` | `UnifiedAgentLoop._step()` (L55-131), `ExperienceMemory` (L73-171) | 单次 run 内维护 `experience_memory.json` 并追踪引用与反馈，但未与 `traj_rsi/evolution.py` 形成跨轮演化联动。 |
| `harness/profiles.json` | 全文 (L1-32) | 仅配置了 1 个任务（`Next_Location_Prediction`）、1 个数据集（`foursquare`）、1 个模型（`DeepMove`）。 |
| `eval_harness/runner.py` & `eval_harness/report.py` | `evaluate_suite()` (L66-134), `compare()` (L171-229) | 强制校验 `protocol_sha256`、`harness_source`、`llm_identity`、数据哈希与 H0 锁；但 `aggregate()` 与 `compare()` 仅输出 `Recall@5` 均值，未汇总 `Recall@1/10`、`NDCG@5/10`、`MRR` 及标准差。 |

### 3.2 单元测试验证结果

- 执行命令：`python -m pytest -v`（于 `E:\word2024\时空智能体\TrajAgent-main`）
- 执行结果：**`27 passed, 12 subtests passed in 6.49s`**
- 相关测试文件：
  - `tests/test_strategy_evolution.py`（5 项）：验证拒绝保留父策略、合格候选发布、重复配置拦截（`po_duplicate`）、单参数守卫（`po_change_limit`）、选择集与最终测试集用户隔离、两轮反馈读取与预算控制（均为 `mock` 后端）。
  - `tests/test_policy_release.py`（1 项）：验证发布与回滚跨进程生效（`mock` 后端）。
  - `tests/test_experience_distillation.py`（2 项）、`tests/test_trajectory_diagnosis.py`（4 项）、`tests/test_eval_harness.py`（4 项）、`tests/test_harness.py`（11 项）。

### 3.3 真实实验目录与关键日志证据

| 实验目录 | 性质 | 关键日志文件与字段 | 核心观察 |
|---|---|---|---|
| `eval_runs/traj_rsi_two_rounds/real` | 真实 2 轮策略迭代（2 cases，6 用户/case，1 epoch） | `registry.json` (L1-177)、`studies/ba9fae2f6d0f4af281246f8537c828f1/study.json` (L1-147)、Round 1 `rounds/1504e884.../patch.json` (L1-66)、Round 2 `rounds/a1cbc8d9.../patch.json` (L1-80) | Round 1 (`single_change`) 验证增益 `+0.0179`，因 `nyc-pilot-1` 出现 `candidate_tool_failures: {"po_no_change": 1}` 被拒。Round 2 读取该拒绝记录（`patch.json:65-79` `feedback` 字段），但切到 `skip_repeated_po`（此时 `active_repeated_trials: 0`），验证增益 `+0.0000` 被拒，以 `stop_reason: "consecutive_rejections"` 结束。 |
| `eval_runs/traj_rsi_release/real` | 真实 1 轮发布候选评估（6 cases：2 cohorts × 3 seeds，6 用户/case，1 epoch） | `registry.json` (L1-172)、`rounds/bc59478a.../patch.json` (L1-68)、`rounds/bc59478a.../comparison.md` (L1-46)、`eval_runs/traj_rsi_release/验证报告.md` (L1-23) | `rule: "single_change_avoid_noop"`（`feedback: null`），验证 Recall@5 均值 `+0.0228 ± 0.0316`、无新增失败，Selector 接纳并发布 `po-a0c19a38e80df789a12f`。**但同批测试 Recall@5 均值下降 `-0.0312 ± 0.0382`**（见下节统计）。 |
| `eval_runs/traj_rsi_release/monitoring` | 真实发布后独立监测（4 cases：2 cohorts × 2 seeds，6 用户/case，1 epoch） | `comparison.md` (L1-36)、`decision.json`、`real/registry.json` (L157-171) | 新进程自动加载 `po-a0c19a38e80df789a12f`，8 次 PO 提案全部为单参数。但验证 Recall@5 均值反降 **`-0.0172 ± 0.0613`**（`nyc-release-monitoring-1-seed-13` 退化 `-0.1034`），因均值未达 `-0.02` 门槛而被 `retained`。 |
| `eval_runs/traj_rsi_release/real_release_drill` | 隔离回滚演练（模拟退化注入 + 真实回滚后复跑） | `decision.json` (L1-13)、`registry.json` (L1-147)、`restored_run/c5cd957e.../report.json` | `active_evaluation_id: "...-controlled-regression"`，`mean_validation_gain: -0.1` 触发 `status: "rolled_back"`；新进程真实运行 1 案例（3 次训练），确认恢复 `po-unrestricted-v1`。 |
| `eval_runs/retrieval-ab-20261124T063556` | 真实在线经验检索开关 A/B（2 cases，12 用户/case，joint 模式） | `7284fb0e.../comparison.md` (L1-10) | 开启经验检索改变了 1~2 步决策，但两案例验证与测试 Recall@5 变化均为 **`+0.0000`**，单案例多消耗 `+802 ~ +837` tokens。 |
| `eval_runs/optim_distillation/h0_ab` | 离线经验蒸馏产物 | `distilled_experiences.json` (L1-853) | 明确标注 `"status": "offline_candidates"` (L3)，未接入后续任何真实实验。 |

---

## 四、真实实验量化指标汇总（维度 4 证据）

从 `eval_runs/` 全部真实配对实验的 `report.json` 与 `summary.json` 精确汇总如下（原始 `metrics/exp-*.json` 中仅包含 `Recall@1`、`Recall@5`、`F1@5`、`MRR@5`、`MAP@5`、`NDCG@5`、`mean_dist`、`max_dist`，**无 `Recall@10` 与 `NDCG@10`**）：

| 实验阶段（均为 `real` 后端、`DeepMove`、`Foursquare NYC`、`qwen3.5-9b`、`1 epoch`） | 案例数（Seeds） | 对照臂 | Val Recall@5（均值±标准差） | Test Recall@5（均值±标准差） | Test Recall@1 | Test MRR@5 | Test NDCG@5 | 总训练次数（均值） | 总 Tokens（均值） | 总耗时 s（均值） | 配对 ΔVal / ΔTest Recall@5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Two-Rounds R1** (`single_change`，被拒) | 2 (seeds 6,7) | Ref (`po-unrestricted-v1`) | `0.5107 ± 0.0859` | `0.3453 ± 0.2973` | `0.2767 ± 0.2766` | `0.3110 ± 0.2869` | `0.3200 ± 0.2896` | 6 (3.00) | 9,557 (4,778.5) | 133.3 (66.6) | ΔVal `+0.0179 ± 0.0253` |
| | | Cand (`po-96c64b...`) | `0.5286 ± 0.1111` | `0.3592 ± 0.3169` | `0.2767 ± 0.2766` | `0.3179 ± 0.2968` | `0.3288 ± 0.3020` | 5 (2.50) | 8,971 (4,485.5) | 95.3 (47.7) | ΔTest `+0.0139 ± 0.0196` |
| **Two-Rounds R2** (`skip_repeated_po`，被拒) | 2 (seeds 6,7) | Ref (`po-unrestricted-v1`) | `0.5107 ± 0.0859` | `0.3453 ± 0.2973` | `0.2767 ± 0.2766` | `0.3110 ± 0.2869` | `0.3200 ± 0.2896` | 6 (3.00) | 9,557 (4,778.5) | 130.5 (65.2) | ΔVal `+0.0000 ± 0.0000` |
| | | Cand (`po-5d1889...`) | `0.5107 ± 0.0859` | `0.3453 ± 0.2973` | `0.2767 ± 0.2766` | `0.3110 ± 0.2869` | `0.3200 ± 0.2896` | 6 (3.00) | 9,661 (4,830.5) | 131.2 (65.6) | ΔTest `+0.0000 ± 0.0000` |
| **Release Selection** (`single_change_avoid_noop`，**被接纳**) | 6 (2 cohorts × seeds 10,11,12) | Ref (`po-unrestricted-v1`) | `0.2782 ± 0.0681` | `0.2531 ± 0.0461` | `0.1848 ± 0.0492` | `0.2119 ± 0.0283` | `0.2223 ± 0.0284` | 18 (3.00) | 29,182 (4,863.7) | 454.6 (75.8) | ΔVal **`+0.0228 ± 0.0316`** |
| | | Cand (`po-a0c19a...`) | `0.3010 ± 0.0525` | `0.2220 ± 0.0655` | `0.1519 ± 0.0682` | `0.1756 ± 0.0596` | `0.1870 ± 0.0588` | 18 (3.00) | 28,425 (4,737.5) | 334.2 (55.7) | ΔTest **`-0.0312 ± 0.0382`** |
| **Post-Release Monitoring**（独立新划分，**保留**） | 4 (2 cohorts × seeds 13,14) | Stable (`po-unrestricted-v1`) | `0.2599 ± 0.1051` | `0.0990 ± 0.0302` | `0.0435 ± 0.0326` | `0.0650 ± 0.0263` | `0.0736 ± 0.0246` | 12 (3.00) | 19,454 (4,863.5) | 313.4 (78.3) | ΔVal **`-0.0172 ± 0.0613`** |
| | | Active (`po-a0c19a...`) | `0.2427 ± 0.1259` | `0.1294 ± 0.0484` | `0.0370 ± 0.0248` | `0.0737 ± 0.0304` | `0.0876 ± 0.0340` | 12 (3.00) | 18,953 (4,738.2) | 247.1 (61.8) | ΔTest **`+0.0304 ± 0.0450`** |

- **Patch Acceptance Rate（真实已完成有效轮次）**：`1 / 3 = 33.3%`（`traj_rsi_two_rounds/real` 2 轮全拒，`traj_rsi_release/real` 1 轮接纳；另 `1cf77afa` 因评测未完成被拒，计入则 `1 / 4 = 25.0%`）。
- **Regression Rate（按独立监测集案例统计）**：`2 / 4 = 50.0%` 的案例出现验证集退化（`-0.1034` 与 `-0.0169`）；按选择集同批测试集统计，`3 / 6 = 50.0%` 的案例出现测试集退化（`-0.0870`、`-0.0667`、`-0.0333`）。
- **明确标记为证据不足**：在 6 用户、1 epoch 的极高噪声设定下，所有 Δ 的标准差均大于均值本身，无法得出“策略迭代带来了稳定性能增益”的结论。

---

## 五、当前缺陷清单（按 P0 / P1 / P2 排序）

### P0（阻断“真正自我迭代优化”认定的致命缺陷）

1. **Proposer 为硬编码 3 规则状态机，未真正基于拒绝原因驱动策略改进**（影响：**维度 2、维度 5**）
   - 位置：`traj_rsi/strategy.py:35-83`、`traj_rsi/evolution.py:140-141`。
   - 事实：第 1 轮因 `po_no_change: 1` 被拒后，第 2 轮没有针对 `po_no_change` 生成防空改策略，而是机械切换至 `skip_repeated_po`（当时重复数为 0）；后来成功被接纳的 `single_change_avoid_noop` 实际是人工新增代码分支并手动传入 `--release-candidate` 触发的，不是系统自主迭代的结果。
2. **封存最终测试集从未执行，且已有真实数据呈“验测背离 + 高方差”，无法证明实际优化收益**（影响：**维度 3、维度 4**）
   - 位置：`eval_harness/foursquare_nyc_po_final_test.json`、`eval_runs/traj_rsi_release/real`、`eval_runs/traj_rsi_release/monitoring`。
   - 事实：选择集验证 `+0.0228` 但测试 `-0.0312`；监测集验证 `-0.0172`（标准差 `0.0613`，单例 `-0.1034`）但测试 `+0.0304`。每案例 6 用户、1 epoch 的预算导致评测信号被随机噪声淹没。
3. **缺少 Baseline vs Fixed Patch vs TrajRSI 三臂严格对照，无法分离“人工规则红利”与“自迭代红利”**（影响：**维度 4**）
   - 事实：当前唯一被接纳的策略（单参数 + 防空改提示）本质上是一次人工指定的 Fixed Patch（`feedback: null`），尚未证明多轮反馈驱动的 TrajRSI 优于固定单次规则修改。

### P1（显著削弱闭环完整性、选择可靠性与持续进化能力的重要缺陷）

4. **经验回写与策略演化完全割裂**（影响：**维度 1、维度 5**）
   - 位置：`traj_rsi/distill.py:159-162`、`traj_rsi/evolution.py:183`。
   - 事实：离线蒸馏产物停留在 `offline_candidates`，没有自动写回在线经验库的机制；策略演化全程默认关闭经验检索，且每轮结束后不重新运行诊断，全程复用同一个静态 `--diagnosis-report`。
5. **发布后监测回滚缺少单案例熔断，且缺乏真实自然退化回滚验证**（影响：**维度 3、维度 5**）
   - 位置：`traj_rsi/release.py:38`、`eval_runs/traj_rsi_release/real_release_drill/decision.json`。
   - 事实：监测集出现单案例 `-0.1034` 严重退化仍被放行（仅看均值 `<= -0.02`）；回滚仅通过人工注入 `-0.10` 模拟报告演练，未在真实自然退化中验证。
6. **缺少多轮连续接纳（`P0 → P1 → P2`）与历史反馈开关消融实验**（影响：**维度 2、维度 5**）
   - 事实：目前没有任何一条实验记录展示“被接纳的新策略作为父策略继续产出并接纳下一代策略”，也没有关闭 `prior_feedback` 的对照日志。

### P2（指标完备性与泛化边界的局限）

7. **评测指标与报告统计不完整**（影响：**维度 4**）
   - 位置：`eval_harness/report.py:131-146`、LibCity 指标输出。
   - 事实：缺失 `Recall@10` 与 `NDCG@10`；`report.json` 与 `comparison.md` 仅展示 `Recall@5` 均值，未报告 `Recall@1`、`MRR`、`NDCG` 与标准差。
8. **单一模型、单一数据集、单一任务限制**（影响：**维度 5**）
   - 位置：`harness/profiles.json:1-32`。
   - 事实：仅支持 `DeepMove` + `Foursquare/NewYork` + `Next_Location_Prediction`，未在 `GETNext`、`LSTPM`、`RNN` 或其他城市/数据集（如 Foursquare Tokyo / Gowalla）上验证。

---

## 六、下一阶段最少但足够的实验计划

原则：**优先补齐当前最核心的缺失证据，不重复已有小样本试跑，在启动真实训练前先完成最小必要的机制修补。**

| 优先级 | 实验编号与名称 | 对应验证的缺失能力 | 最小充分设计（控制变量与停止条件） | 预期产出证据 |
|---|---|---|---|---|
| **Step 1（P0）** | **Exp-A：反馈驱动自动切换 + 反馈开关消融** | 维度 2（根据拒绝原因自动改变策略；关闭反馈后行为可观察变化） | 先将 `strategy.py:propose()` 升级为根据 `feedback["reasons"]` / `tool_failures` 自动路由（例如检测到 `po_no_change` 自动生成 `single_change_avoid_noop`，检测到 `active_repeated_trials > 0` 才生成 `skip_repeated_po`，并支持 `--use-feedback / --no-feedback` 开关）。在同套 selection suite 上跑 2 组 2-round 真实实验（开启反馈 vs 关闭反馈）。 | 两份 `study.json` + `patch.json` 证据链，证明开启反馈时系统无需人工 `--release-candidate` 即可在 Round 2 自动针对 `po_no_change` 修正策略，而关闭反馈时行为发生可观察退化/重复。 |
| **Step 2（P0）** | **Exp-B：三臂严格对照 + 封存最终测试集评测** | 维度 3（验测一致性）、维度 4（实际优化效果） | 将单案例规模提升至更有统计辨识度的预算（如每案例 ≥24~30 用户、≥3~5 epochs、3 个随机种子，并补齐 `Recall@1/5/10`、`NDCG@5/10`、`MRR` 与均值±标准差）。在完全隔离的 `final_test` 上做一次且仅一次三臂评测：**Baseline (`po-unrestricted-v1`) vs Fixed Patch (`single_change` 固定规则) vs TrajRSI（反馈驱动演化出的最终策略）**。 | 完整三臂指标对比表（含均值±标准差、Token/耗时/训练次数、Patch 接纳率与退化率），首次给出无数据泄漏的真实泛化结论。 |
| **Step 3（P1）** | **Exp-C：多轮连续演进与真实退化回滚验证** | 维度 1（动态再诊断与经验回写）、维度 3/5（连续演进与真实回滚） | 在 `release.py` 增加单案例最大退化熔断（如 `max_case_validation_drop`）；在 `evolution.py` 每轮结束后自动增量更新诊断报告。执行 3 轮连续真实演化，观察能否出现 `P0 → P1 → P2` 演进；并在发布后独立监测中验证真实退化（或真实高噪声退化策略）自动触发回滚。 | 连续多代 `registry.json` 版本链与真实监测触发的 `rolled_back` 记录。 |
| **Step 4（P2）** | **Exp-D：跨模型或跨城市泛化验证** | 维度 5（泛化能力） | 在 `harness/profiles.json` 中新增 1 个轨迹预测模型（如 `LSTPM` 或 `RNN`，`UniEnv/base_model/` 已有脚本）或 1 个新城市数据集，复用同一套 TrajRSI 演化闭环跑 1 组配对选择 + 独立测试。 | 证明 TrajRSI 的诊断→提案→选择闭环不依赖于 `DeepMove + Foursquare NYC` 单点特化。 |

---

## 七、最终回答

**当前 TrajRSI 是否已经实现真正的自我迭代优化？如果没有，距离这一目标还缺少哪些关键证据？**

**结论：尚未实现真正的自我迭代优化。** 当前系统已经完成了扎实的工程底座（固定协议配对评测、轨迹诊断、原子策略注册表、跨进程发布与隔离回滚演练），处于**初级 L2（受限规则下的自动化策略评估与发布闭环）**，但距离真正的自我迭代优化（L3）还缺少以下 **5 项关键证据**：

1. **拒绝原因驱动的自主策略修正证据**：需要证明系统能够自动解析上一轮拒绝原因（如 `po_no_change`）并自主生成针对性下一代策略，且与“关闭历史反馈”相比产生可观察差异，而不是靠硬编码顺序枚举或人工传入 `--release-candidate`。
2. **封存最终测试集上的真实泛化收益证据**：目前 `final_test` 为 0 次运行，而已接纳策略在同批测试集和独立监测验证集上均出现均值下降；需要在更充分的数据与训练预算下（多用户、多 epoch、多种子）证明验证集提升能够稳定转化为最终测试集提升。
3. **Baseline vs Fixed Patch vs TrajRSI 的三臂对照证据**：需要证明多轮反馈驱动的 TrajRSI 确实优于单次人工固定规则修改（Fixed Patch），并补齐 `Recall@1/5/10`、`NDCG@5/10`、`MRR` 的均值±标准差及成本指标。
4. **多轮连续演进与经验回写闭环证据**：需要至少一条 `P0 → P1 → P2` 的多代真实演进链，并打通离线/在线经验回写，验证历史经验对后续迭代的实际贡献（而非始终关闭经验检索）。
5. **真实自然退化回滚与跨模型/跨数据集泛化证据**：需要摆脱人工注入模拟报告的回滚演练，在真实监测中验证含单案例熔断的自动回滚，并在至少一个其他模型或数据集上复现闭环有效性。
