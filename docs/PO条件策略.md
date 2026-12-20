# PO 条件策略与验证

[初始策略](po_neutral.json)由 INITIAL_POLICY 导出。[组合示例](po_conditional.json)用于查看完整结构，包含多轮修改量，不作为初始策略或单轮补丁。旧 JSON 缺省字段按中性设置读取。三个 PO 基础检查固定开启。

## 从轨迹到决策

每轮先用工作记忆判断进展。指标方向已统一，刷新历史最优为 improving，低于本次父配置为 regressing，其余为 non_improving。首次为 initial，只有一次机会时按首次处理。stagnating 指连续两次成功训练都没刷新最优。工具错误单独处理，重复或空改可触发 repeat。四轮预算按决策次数计算，拒绝提案仍消耗一次决策。

优先级依次为工具错误、已触发的恢复、显式末轮动作、普通阶段动作。回退只改变下一次试验的父配置，不复训相同配置。未触发恢复的退化沿用 non_improving 的动作，但有独立的 regressing 上限。

| 字段 | 作用 |
|---|---|
| search_strategy | initial 支持 explore、experience_guided、conservative。improving 支持 continue_direction、local_refine、explore。non_improving 支持 adjust_direction、switch_parameter、local_refine。final 支持 exploit_best、verify_best、explore。均可用 llm_decide 保持中性 |
| failure_recovery | trigger_after 取 1 至 3，需小于决策次数。action 取 revert_best、reduce_step 或 switch_parameter。关闭时用 null 和 llm_decide |
| max_effective_changes | 兼容 null 或整数 1 至 5。对象允许 default、initial、improving、non_improving、regressing、final。空值继承 default。显式 final 上限优先，恢复时按进展状态，工具错误按 default |
| retrieval_triggers | 仅控制门控长期经验。可选 initial、improving、non_improving、regressing、stagnating、repeat。不会绕过检索总开关、作用域或质量门控 |
| experience_selection_mode | legacy 保留原顺序。similarity_first 比较经验修改前的参数与当前父配置。reliability_first 优先无反例、分区覆盖多、种子多的经验。experience_top_k 最多 5 条 |

local_refine、continue_direction、exploit_best、verify_best、revert_best、reduce_step 使用当前验证最优父配置，其他动作沿用 po_parent_mode。实际改动上限和去重由训练工具执行。探索方向、步幅和参数选择通过动作说明、system_guidance 和 tool_description_hint 引导 LLM，仍需查账本核对。experience_guided 只引导使用已注入的经验，首轮检索需要在 retrieval_triggers 中包含 initial。

## 外层修改示例

```json
{
  "diagnostic_id": null,
  "rationale": "刷新最优后，多参数联动导致后续收益难以归因。",
  "expected_effect": "在下一次改善后单独验证一个变化，降低回退幅度。",
  "changes": {
    "search_strategy.improving": "local_refine",
    "max_effective_changes": {"improving": 1}
  }
}
```

支持点路径和嵌套对象，未改字段保留。数组整体计一次，按实际变化的叶子字段审核。整数上限转对象时保留为 default。替换为整数或 null 将清除各状态上限。无匹配经验不能提议修改触发条件，排序需要至少两条匹配经验。

## 如何确认实际生效

1. 查看外层候选审核记录和 policy_diff，检查哪些叶子被接受或重试。
2. 在 trace.jsonl 的 policy_context 中查 signals、resolved、parent_id、selected_ids 和 ranking_ids。ranking_ids 是审计用的候选顺序，只有 selected_ids 对应实际注入的蒸馏经验。
3. 查看 po_proposal_check 的有效修改与上限，在 ledger.jsonl 中确认实际父配置、训练参数及收益。
4. 查看 decision.json 中的 policy_activation。正式配对在候选所经历的状态上对比原策略和新策略。新规则若没有改变动作、上限或注入经验，不能凭得分波动发布。触发次数不表示性能提升，仍须通过原有验证收益和可靠性检查。


## 参数搜索优先级

parameter_priority 是可演化的 PO 软性策略。初始六个列表均为空，内层 Agent 自主选择参数。每个状态可配置有序类别列表，空列表继承 default，default 为空时没有偏好。末轮优先使用 final，恢复时优先使用当前收益状态，工具错误时使用 default。类别范围包括 optimization、training、regularization、capacity、architecture、model_specific。实际类别和参数名来自模型目录，仅包括可调参数，外层提案会检查模型是否支持对应类别。

例如修改 improving 为 ["optimization", "regularization"]，在刷新历史最优之后优先研究优化器和正则化参数。程序将排序与可用参数映射传给内层 LLM，仍允许有依据地选择其他类别。已有参数合法性、修改数量和预算约束继续执行。

policy_context 记录实际优先级和模型类别映射。parameter_priority_feedback 记录成功训练的有效参数类别、首选类别是否使用及验证值。policy_activation 记录优先级提示实际变化次数和已评估动作采用首选类别的次数，最终发布仍由配对收益与可靠性门控决定。
