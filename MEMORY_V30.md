# TrajRSI-Memory V30 运行与验收

在新目录运行。配置与原项目相同的模型服务环境变量和数据根目录。每次启动使用独立目录和空的跨轮记忆库，固定内层 PO，保留当前搜索的实验历史。服务会接收调参上下文和记忆摘要。

```powershell
python cli.py evolve --model MHSA --dataset geolife --data-root ../data --llm-model YOUR_MODEL --rounds 3
python cli.py evolve --model S2TUL --dataset foursquare --data-root ../data --llm-model YOUR_MODEL --rounds 3
python cli.py evolve --model STHR --dataset porto --data-root ../data --llm-model YOUR_MODEL --rounds 3
```

可加 `--gpu-id 0`，并用 `--parallel 1` 限制并行。先跑通时可加 `--pilot --rounds 1`。正式运行默认自动终测。加 `--no-final-test` 可延后，之后用原端点运行
`python -m traj_rsi.final --workflow <运行目录>/workflow.json --data-root ../data`。
测试集只可在冻结后打开一次。旧策略候选、竞争、复验不进入两个 V30 运行入口。旧模块保留供历史回归测试。

## 逐轮流程

1. 第 0 轮只采集一次初始搜索。正式种子为 10、11、12。第 1 轮起用上一轮 C 快照搜索，种子从 1000 开始，每轮递增 3。搜索轨迹写入 trajectories.sqlite3。
2. 从同一批累计搜索证据蒸馏具体动作、方向经验和跨配置经验。B 只执行常规证据门控，不读取定向验证结果。C 额外跟踪引用、实际动作命中、收益方向冲突和跨配置表现。每轮优先处理冲突和可跨配置检验的动作，重复动作只占一个名额，最多两条。没有合适候选可以跳过。
3. 确定性 Proposer 只对可执行的精确动作申请复现、扩展范围或复核。保持被改字段的原值和目标值不变，在历史中寻找其余字段不同的合法配置。跨配置比较在同一新起点分别训练原配置和调整后配置。找不到时只做原配置复现。
4. Selector 从 3000 起每轮分配三个独立新种子。在诊断集上计算配对外层验证增益，MAE 按下降计正。相同配置与种子只训练一次。验证与搜索使用同一数据划分，不能据此宣称跨数据集泛化。
5. 只有原配置通过门控且有至少两个独立证据、新配置三次全胜、平均收益超过噪声与配对波动门槛、无未解决冲突，才可升 A。门槛为同配置噪声估计和配对收益样本标准差的较大者除以 √3，属于工程判据。A 仅在通过验证的配置上使用。仅原配置有效留 B，跨配置冲突收缩到原配置。同一来源收益方向反转或证据不足时停用，保留 C 级记录。方向和汇总经验不单独升 A。下一轮读取更新结果。
6. 定向实验检验动作的可复现性。记忆对搜索的净贡献需用终测的 C−B 配对差值判断。A 组为当前项目固定 PO 基线，关闭跨轮检索，未单独复现原论文。B、C 分别加载蒸馏和演化快照，三组独立跑相同终测种子。共享轨迹由 C 产生，不能替代三组独立在线演化实验。

## 训练预算与检查点

默认 4 步搜索加 1 次基线。每模型初始 15 次，普通轮次 15 次搜索加 0、6、9 或 12 次定向训练，终测 45 次。三轮合计 105～141 次。提前停止、无效动作和训练重试可能改变实耗。

输出位于 `eval_runs/workflows/memory-v30/<id>`。

- `round-NN/proposals.json` 记录候选、原配置、验证父子配置及新种子。
- `round-NN/selection.json` 记录配对分数、记忆使用反馈、升降级理由和作用范围。
- `round-NN/budget.json` 记录实际训练调用。每条定向验证只执行一次配置训练，无 LLM 调参。
- `distilled_memory.json` 与 `frozen_memory.json` 为 B、C 冻结快照。
- `final/plan.json` 记录实际注入数。若 B、C 的注入为零，需检查检索覆盖率。`final/comparison.json` 汇报 B−A、C−A 和 C−B，正值统一表示改善。
- 核心测试可执行 `python -m pytest -q tests/test_memory_v30.py`。
