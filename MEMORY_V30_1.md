# TrajRSI-Memory V30.1

在本目录沿用项目现有的模型端点与凭据。把 YOUR_MODEL 换成部署名。默认使用 CPU，GPU 可加 `--gpu-id 0`。每次启动独立建库。

```powershell
python cli.py evolve --model MHSA --dataset geolife --data-root ../data --llm-model YOUR_MODEL --rounds 3
python cli.py evolve --model S2TUL --dataset foursquare --data-root ../data --llm-model YOUR_MODEL --rounds 3
python cli.py evolve --model STHR --dataset porto --data-root ../data --llm-model YOUR_MODEL --rounds 3
```

加 `--pilot --rounds 1` 可用短预算检查执行，不开放测试集。正式实验默认冻结后立即运行三组终测。加 `--no-final-test` 可延后，再用同一端点运行
`python -m traj_rsi.final --workflow <运行目录>/workflow.json --data-root ../data`。

## 每轮如何更新

1. 第 0 轮只做初始搜索与蒸馏。正式初始种子为 10、11、12。第 1 轮起加载上一轮的演化记忆，搜索种子从 1000 起每轮递增 3。历史搜索都保存在 trajectories.sqlite3。增量蒸馏组和演化组共享这批历史。
2. 蒸馏合并相同动作的证据并生成方向与汇总经验。常规门控看独立种子、方向一致性及噪声。单种子、矛盾或信号弱的记录进入独立待验证库，不向内层 Agent 注入。后续新增搜索可以使经验自然达到 B 级。
3. 程序从冲突修正、局部升级、跨配置扩展和原配置复现中轮流展示最多 12 条精确经验，输入预算不足时减少展示数量。外层 LLM 与内层使用同一端点，通过 submit_memory_edits 提出 0～6 条申请，引用证据并写明目标、理由和预期。12 和 6 是控制输入长度与输出规模的工程默认值，分别由 memory_proposer.py 的 MAX_CARDS 和 MAX_REQUESTS 定义。无候选跳过，解析失败或端点异常最多再请求一次，仍失败则跳过主动复核。
4. Selector 校验引用、反例、操作与目标的一致性、配置合法性，按记忆和实际动作去重。每轮复核 0～3 条，冲突修正、C 升 B、B 跨配置升 A 各优先一个名额。空缺按 LLM 原排序从剩余合格申请中补充，包括原配置复现。不强制凑满。同一条件下已有正负相反证据时保留待验证。上限由 memory_selector.py 的 MAX_PROBES 定义，三项预算均写入 protocol.json。
5. 每条在三个新种子上分别训练父配置和指定动作后的配置，使用诊断集外层得分。新种子从 3000 起每轮递增 3。正向统一表示改进，MAE 取父分减子分。同种子同配置复用。升档要求三次全胜，平均增益大于同配置噪声估计与配对标准差较大者除以 √3。这是工程门槛，不能单独证明统计显著性。
6. promote_local 可把单种子 C 复核为局部 B。replicate 复验局部经验。extend_scope 只对 B 开放，需有充分本地证据，在另一个已观察的合法父配置上保持编辑字段的起点和终点不变。通过后只授权原配置和新配置。review_conflict 复查原配置，split_scope 复查已扩展区域，冲突时收缩范围。来源稳定反转则停用。修改记录跨轮保留，过期或未通过验证的申请不会自动升 A。
7. 验证实验单独保存，不回填普通搜索轨迹。下一轮用新快照检索，用实际引用、采纳和收益方向更新记忆。没有改变证据的同一复核目标不会重复消耗预算。

## 结果与解释

运行目录为 `eval_runs/workflows/memory-v30.1/<id>`。

| 文件 | 检查内容 |
| --- | --- |
| round-NN/pending.json | C 类原始条目与未通过门控的原因，禁止在线加载 |
| round-NN/proposals.json | 模型看到的诊断信息、模型申请、预筛理由、最终计划和种子 |
| round-NN/llm_calls.jsonl | 外层模型工具调用与 token 数，仅发生请求时生成 |
| round-NN/selection.json | 逐种子得分、提议裁决、实际等级与已验证配置范围 |
| round-NN/budget.json | 实际搜索及复核训练次数 |
| round-NN/distilled.json、evolved.json | 常规蒸馏和递归演化的在线快照 |
| final/plan.json、comparison.json | 三组独立运行、逐种子注入和配对差值 |

A 组为项目内固定 PO 基线，保留任务内实验历史，关闭跨轮记忆。B 组只读取常规增量蒸馏。C 组读取演化快照。这里的实验 C 组与待验证的 C 级经验含义不同。三组均独立终测。C−B 衡量共享搜索历史条件下，额外复核与记忆修正合起来的效果。发现某个动作可靠，不能推断检索它一定能改善搜索。

默认 3 个种子、每种子基线加 4 步搜索。初始 15 次，每轮 15 次搜索加最多 18 次复核，终测 45 次。单模型三轮计划 105～159 次。三条申请共享同一父配置且子配置互异时仅需 12 次复核。无效动作、提前停止或失败重试会改变实耗。复用同一外层划分只能检查种子稳定性和有限的配置迁移，不能据此推断跨数据集泛化。

运行核心检查可用 `python -m pytest -q tests/test_memory_v30.py tests/test_memory_v301.py`。
