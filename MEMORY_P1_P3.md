# Memory-RSI P1–P3 实验指南

代码保留 V30.10 的输出路径、封存协议和无开关行为。每个新实验用独立目录。代码或开关变更后不能续跑旧目录。所有实验先比较验证曲线，冻结方案后再进行封存终测。

## 分阶段运行

在仓库根目录设置已有的 OpenAI 兼容服务凭据与地址。下例使用 PowerShell。请按实际服务设置模型名和数据根目录。外层不单独指定模型时沿用内层。

~~~powershell
$common = @("evolve", "--model", "MHSA", "--dataset", "geolife", "--data-root", "../data", "--llm-model", "INNER_MODEL", "--rounds", "3", "--search-turns", "8", "--eval-search-turns", "8", "--final-search-turns", "8", "--no-final-test")
$p1 = @("--cognition", "--reflection", "--outer-llm-model", "OUTER_MODEL")
python cli.py @common
python cli.py @common @p1
python cli.py @common @p1 --active-planning
python cli.py @common @p1 --active-planning --training-algorithms
~~~

这四条命令分别启动对照、P1、P2 和 P3，各自独立计费。为了隔离机制贡献，可固定内外层使用相同模型，并分别只开 cognition、reflection。去掉 --no-final-test 会在冻结后启动封存评测。默认短预算仍保留，8 步需显式指定。

## P1 认知与反思

- R0 的训练共用。每轮完成门控后，仅 C 从诊断证据和上一轮摘要生成 round-XX/cognition.json。规则最多 8 条，证据不足时可更少。模型不能直接改写原始分数和证据等级。
- 每条规则有适用条件、建议、重新考虑条件和证据 ID。avoid 要求每份支撑证据至少 3 个种子且均值非正，仍可被当前观察推翻。统计门槛与文本含义不能完全等同，需检查语义是否忠于实验。
- lifecycle 按证据 ID 重叠追踪新增、修订、保留、停用。增强与减弱表示所引 A 级证据条数变化，不能解释为独立显著性检验。
- C 的自主 PO 决策在同一次工具调用中填写观测、瓶颈、暂缓维度、下一假设、预期收益和引用规则。按上一轮诊断优先排序规则，和原始经验共享 token 上限。trace.jsonl 的 reflection_outcome 记录相对实际父配置的有向收益及预测误差。仅 C 诊断检索后的引用反馈进入下一次摘要。引用相关性不能证明因果。
- 规划和摘要可用独立的 --outer-llm-model，共用 endpoint。共享起点、常规搜索和评测仍用 --llm-model。

## P2 主动实验

--active-planning 在有额外训练预算的轮次生效。planning_hints.json 的 agenda 包含未覆盖维度、未联合尝试的维度对、前轮认知与问题。两个参数在一个配置里同时出现不能证明其交互。
首对实验使用当前 C 搜索中缓存覆盖最多的一个种子，首个候选须在当前缓存之外。独立确认使用 3 个新种子，预算不足时不启动新确认对。是否发起复核由规划器决定。已有的完整配对四格实验才会进入交互检验。对复用和暂停提示中的相同正反比较做拦截。B 和 C 按实际训练启动次数配平，不保证墙钟耗时或 LLM 成本相同。

## P3 训练动作

--training-algorithms 为所有组打开同一搜索空间和模型对应的简短实验建议。保持原配置即走原训练方式。

|模型|优化器|调度|主损失|可选动作|
|---|---|---|---|---|
|MHSA|AdamW / Adam|Plateau / Constant / Cosine / Step|CE / 标签平滑 / Focal|按验证检查点调度，支持固定更新数|
|CACSR|Adam / AdamW|同 MHSA|同 MHSA|可另加 --mode joint|
|GETNext|Adam / AdamW|同 MHSA|同 MHSA|固定或动态辅助损失权重|
|S2TUL|Adam / AdamW|Constant / Cosine / Step|同 MHSA|保持完整图更新|
|TrajBERT|Adam / AdamW|Constant / Cosine / Step|MSE / Huber / MAE|只改变训练回归目标|

CACSR 示例。增强与超参作为同一次候选配置联合搜索，仍使用 PO 的配对、缓存和计费流程，不额外增加独立 DA 阶段。da_operator 可选择 none、Ti-mask、Ti-crop、Ti-reorder、Ti-insert_random、Ti-replace_random，使用算子默认强度。每次从原始训练数据生成，词表来自未增强训练集，验证和测试保持不变。

~~~powershell
python cli.py evolve --model CACSR --dataset gowalla --data-root ../data --llm-model INNER_MODEL --mode joint --training-algorithms --cognition --reflection --active-planning --search-turns 8 --eval-search-turns 8 --final-search-turns 8 --no-final-test
~~~

## 跨数据集冻结验证

先用正式非 pilot 配置在源域完成演化，可不打开终测。指定含 workflow.json 的源工作目录，目标使用同一模型和同一训练动作设置。示例适用于开启了 --training-algorithms 的 TrajBERT Porto 源域。S2TUL 可在 foursquare 和 brightkite 间对调。

~~~powershell
python cli.py evolve --model TrajBERT --dataset chengdu --data-root ../data --llm-model INNER_MODEL --training-algorithms --transfer-from "SOURCE_WORKFLOW_DIR" --eval-search-turns 8
~~~

迁移运行读取冻结的 B、C 及 C 的反思设置。A 不读取经验。B 和 C 的源域经验都以未验证建议呈现，目标域不更新源记忆，不打开封存测试集。初始默认配置已在目标域验证，因此这是冻结记忆辅助的目标域搜索，不属于完全无反馈的零样本推荐。

查看 frozen_eval/curve.json。efficiency.inner_best_at_k 的第 0 项是初始成绩，第 1 至 K 项是内层验证历史最优均值，提前停止后沿用最佳值。mean_best 不含初始值。主比较还需看外层验证 paired_gains、跨种子波动和训练成本。未达到预设目标时保留负结果。只应在方案固定后查看封存测试分数。

## 证据追踪与学习率记录

- P1 的 cognition.json 中，feedback 按规则 ID 分开记录精确命中 exact_matches、泛化命中 generalized_matches 和未匹配引用 unmatched_citations。mean_parent_gain 仍只统计完全一致的父配置和改动。generalized_mean_gain 单独统计相同参数集合、数值方向一致或类别切换一致的非精确动作。额外修改参数、反向操作、避坑引用均不自动计功。泛化命中不提升原始证据等级。
- P2 开启 --active-planning 后，planning_hints.json 是规划前的证据，interaction_coverage.json 是本轮完成后的覆盖情况。joint_only 只表示同时改过两个参数。complete_four_cells 表示至少一个种子有完整四格，replicated_pairs 要求同协议、同划分、同四个配置至少 3 个独立种子。tested_pairs 还需有正式交互检验记录，significant_pairs 进一步要求超过原有检验阈值。具体配置组合按 factorial_designs 的 id 和 seeds 核对，不能把轴对的结论推广到所有取值。
- P3 开启 --training-algorithms 时，每次训练的 split_info.json 中 lr_usage 记录优化器实际更新数、学习率切换次数、首末值和按更新位置记录的变更历史。最后一个 batch 之后未使用的新学习率不计入。外层规划读取 recent_lr_usage 和各候选按种子的 lr_usage，摘要通过 lr_changes_by_seed 对齐父子配置。旧记录缺失时按未知处理。
