# TrajRSI-Memory V30.2 运行与验收

在 TrajRSI-Memory 目录使用原有数据目录、模型端点和凭据，把 YOUR_MODEL 换成实际部署名。默认使用 CPU，可加 `--gpu-id 0`，显存紧张时使用 `--parallel 1`。

```powershell
python cli.py evolve --model MHSA --dataset geolife --data-root ../data --llm-model YOUR_MODEL --rounds 3
python cli.py evolve --model S2TUL --dataset foursquare --data-root ../data --llm-model YOUR_MODEL --rounds 3
python cli.py evolve --model STHR --dataset porto --data-root ../data --llm-model YOUR_MODEL --rounds 3
```

用 `--pilot --rounds 1` 做短流程检查，预试不打开测试集。正式运行默认自动终测。可用 `--no-final-test` 延后，再用原端点执行 `python -m traj_rsi.final --workflow <运行目录>/workflow.json --data-root ../data`。

## LLM 输入与预算

- **内层 Agent** 看到本轮实验历史和当前任务状态。开启跨轮检索时，从上轮在线快照中按当前父配置、训练状态和已试动作检索 A/B 级蒸馏经验，按 4096 Token 的记忆注入预算附加摘要。待验证 C 级记忆不能直接注入。探索分支首步执行指定动作，后续恢复普通调参。
- **探索首步生成** 接收默认配置、已试过的首步和本轮首步的内层验证收益。每个新分支产生一个不同的首步，在该轮所有种子上执行。若模型重复提议或给出无效输出，先重试，再尝试目录允许且未用过的单参数动作。若没有可用动作，记录并跳过。首步计入四步预算。
- **外层 Proposer** 看到程序整理的候选经验诊断摘要，来自累计轨迹重新蒸馏的精确动作、使用反馈和上一轮裁决。摘要包含父配置、实际改动、代表证据及反例、收益、等级、允许申请的操作和复核目标。每条最多附 6 个观测样例。它不读取整份轨迹日志或全部记忆 JSON，也不调用旧策略诊断器。诊断后仍有资格申请的 C 级经验可见。
- 取消候选条数上限。按本地估算的输入 Token 预算和上下文窗口控制实际展示，预留工具定义、重试指令和输出空间。装得下时包含全部合格摘要，超出时按冲突修正、局部升级、跨配置扩展、原配置复现轮流选取，各类内优先近期证据。缺少动作目标、未通过合法性检查或同一证据已复核的记录不会重复提交。
- 默认参数为 `--proposer-input-target 48000 --inner-max-tokens 4096 --proposer-max-tokens 8192`。与内层记忆注入预算分开计算。模型窗口较小时请设置 `--context-window` 与实际部署一致。
- 搜索、探索首步、Proposer 和三组终测请求启用思考。官方 DeepSeek 端点使用 thinking.type=enabled，兼容服务默认发送 chat_template_kwargs.enable_thinking=true。服务使用其他接口时，可通过 `--llm-extra-body` 指定 thinking 或 reasoning_effort。端点须支持相应参数，客户端发出请求不等于服务端实际启用了推理。

## 一轮如何执行

1. 初始化用 10、11、12 三个种子，自主搜索后再探索两个不同首步。其后各轮搜索种子从 1000 开始，每轮加 3，加载上一轮 C 组快照，先自主搜索再探索一个新首步。每个种子的不同分支共享同一基线，已训练的相同配置在同种子内可复用。各轮分开缓存。
2. 搜索和探索全部进入诊断轨迹库。B 和 C 组使用同一批搜索轨迹。相同种子的多个分支不能充当多个独立种子。B 只使用常规蒸馏门控，C 额外使用反馈和定向复核。新出现的自然证据和复核裁决单独记录。
3. Proposer 至多申请 6 条，Selector 按真实证据、操作合法性和动作去重预筛。冲突纠正、C 升 B、B 跨配置升 A 各优先一条，空缺互补，不强制凑满。接口失败或无有效申请时不启动复核。
4. 复核种子从 3000 开始，每轮加 3。同一动作在同一新种子下比较父子配置，仅用诊断集外层分数。提高类指标算子分减父分，MAE 算父分减子分。升档需三次均为正，平均增益大于 max(同配置噪声估计, 配对增益样本标准差) / √3。没有噪声估计时只用配对标准差。
5. 本地复现最多支持 B。升 A 还需本地可靠证据、合法的不同父配置及无未解决冲突。跨配置时保持被修改参数的起点和终点不变。只在已验证的配置范围内使用，遇到新冲突可降级或停用。复核结果不写回普通搜索轨迹。
6. 终测三组用固定内层优化器、相同预算和独立搜索。A 关闭跨轮记忆，B 读取常规蒸馏快照，C 读取递归演化快照。无额外探索分支。C−B 反映共享历史条件下记忆修正与验证的联合收益。

## 训练次数与结果目录

| 阶段 | 默认计划训练次数 |
| --- | ---: |
| 初始化 | 3 × (1 + 3 × 4) = 39 |
| 每轮搜索 | 3 × (1 + 2 × 4) = 27 |
| 每轮复核 | 0～18，最多 3 条 × 3 个种子 × 2 个配置 |
| 独立终测 | 3 组 × 3 个种子 × (1 + 4) = 45 |
| 单模型三轮含初始化及终测 | 165～219 |

相同配置复用、提前停止、无效动作或缺少合格申请会减少调用，失败重试可能增加调用。LLM 请求不计入训练次数。详见 `eval_runs/workflows/memory-v30.2/<id>`。

| 文件 | 验收内容 |
| --- | --- |
| protocol.json | 搜索与终测套件、思考设置和预算 |
| round-NN/branches.json | 首步差异、LLM 或回退来源、复用及实际训练数 |
| round-NN/budget.json | 各分支、复核与当轮总训练次数 |
| round-NN/proposals.json | reflection 中的 eligible、shown、omitted、estimated_input、cards 及预筛计划 |
| round-NN/selection.json | 各种子父子配对分数、提议裁决、记忆等级与验证范围 |
| round-NN/pending.json | 不可在线检索的 C 级记录 |
| round-NN/distilled.json、evolved.json | 常规蒸馏与递归演化的在线快照 |
| final/plan.json、comparison.json | 三组实际注入与配对差值 |
 
运行核心测试可执行 `python -m pytest -q tests/test_memory_v30.py tests/test_memory_v301.py`。
