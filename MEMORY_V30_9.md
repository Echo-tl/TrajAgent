# TrajRSI-Memory V30.9 逐轮评测

基线为 trajrsi-memory-v30.5 的 14870cb，保留 1231 实验包 local_changes.patch 的候选排序、普通验证选位与内层接口 100 秒超时设置。默认训练轮数、早停与外层验证名额未改；新进化新增噪声内持平投票与可配置的终测轮数。

## 直接评测已有的 R0 到 R3

从仓库根目录运行。以下路径对应仓库和 rsi_records_pack、data 并列的目录结构。可将 --reuse-rounds 换成解压后的 MHSA 或 MHSA/rounds 路径。需要每轮的 suite.json、budget.json、distilled.json、evolved.json，无需旧权重、SQLite 或旧终测。

```bash
python cli.py evolve --reuse-rounds ../rsi_records_pack/1231 --check-rounds --data-root ../data
python cli.py evolve --reuse-rounds ../rsi_records_pack/1231 --data-root ../data --gpu-id 0 --parallel 1
```

第一条命令离线校验轮次、两个记忆库的格式和训练协议、数据指纹及分区。省略 --data-root 且未配置 AUGMOVE_DATA_ROOT 时仅检查快照。第二条需要事先按 README 配置 TRAJAGENT_LLM_BASE_URL 和接口凭证。使用快照记录的 deepseek-flash 和推理预算。仅使用可信来源的快照。CPU 运行请去掉 --gpu-id 0。

复用模式只做逐轮验证。程序不会调用外层提案、重新蒸馏、修改源记忆或执行终测。中断后使用同一命令加 --resume 指向日志中 Replay 打印的目录。不要将 --resume 指向 1231 的旧工作流。恢复时会比对源记忆哈希、评测配置、设备、接口和代码。完整种子在 checkpoint 中复用。

## 从空记忆开始进化

```bash
python cli.py evolve --model MHSA --dataset geolife --data-root ../data --llm-model deepseek-flash --rounds 3 --evolve-search-turns 4 --eval-search-turns 1 --final-search-turns 4 --gpu-id 0
```

- R0 负责初始采集，随后进化三轮。每轮的记忆写完后，先评测再进入下一轮。每个进化分支默认有四次调参机会，--search-turns 是 --evolve-search-turns 的别名。
- 逐轮冻结评测默认一次调参（--eval-search-turns 1），封闭终测默认四次（--final-search-turns 4），基线另计。终测按内层验证成绩选优，并在 final/comparison.json 中报告 Best@1 至 Best@4。--no-final-test 只跳过最后的封闭终测。省略此参数时，全部进化完成后使用最后的记忆执行一次独立 A/B/C 终测。--pilot 仅作短流程诊断。
- 新进化中断后用相同参数加 --resume 指向 Workflow 打印的目录。逐轮评测独立计费，不计入进化训练调用数。已启动封闭终测的工作流沿用原有保护。

## 评测数据与训练预算

MHSA 使用 train.csv 训练，val.csv 的内层部分负责早停与选参。每轮冻结后用同一批外层验证样本观察变化，评测结果不进入经验库。进化结束后冻结最后一轮记忆，终测按内层验证成绩确定每一步的胜者，使用 test.csv 评分。终测种子为 100、101、102。1231 复用模式仅生成逐轮曲线。

新进化先估计相同配置跨种子的验证噪声。对同一父配置和动作按分区、种子合并，再将绝对平均收益小于等于噪声的观测计为持平。原始收益保留在 validation_gain，均值和标准误使用原始值。缺少正噪声估计时使用原有方向。已冻结的快照沿用归档的证据。

### MHSA 训练预算校准

在仓库根目录运行以下命令。每次选择新的输出目录，可用 --check 先核验数据和配置。

```bash
python -m traj_rsi.mhsa_calibration --suite ../rsi_records_pack/1231/1231_MHSA_v308/MHSA/rounds/round-00/suite.json --data-root ../data --output-dir ../mhsa_budget_run --gpu-id 0
```

使用默认配置、1231 普通记忆与进化记忆各自在三个终测种子中最常推荐的首步配置，配对训练种子 10、11、12。B 加宽至 64、FFN 256、学习率 0.001、批量 16，C 调学习率至 0.002。每次最多 80 个 epoch，继承原早停耐心。在同一条内层验证曲线上截取 20、40、80 个 epoch 内的最佳 Acc@5，提前停止时延用已取得的最佳成绩。results.json 给出每个种子的轮次、更新次数和训练循环耗时。summary.json 汇总三种固定配置的均值与差值。校准使用历史推荐配置，比较的是配置的收敛速度。新进化用 --comparison-max-epochs 指定选定的上限。

## 如何读结果

在 eval_runs/workflows/memory-v30.9 下找到日志打印的运行目录。

- frozen_eval/suite.json 保存评测协议。三个固定新种子为 20000、20001、20002。每组从相同默认配置开始，内层验证在基线和候选中选择胜者，再用外层验证集给胜者打分。单步指一次调参机会，一次可改多个合法参数。
- frozen_eval/curve.json 按轮给出 A 无记忆、B 普通记忆、C 进化记忆的逐种子分数、均值、样本标准差、训练调用数、配对增益和原始报告路径。paired_gains 已统一方向，正值表示前者更好。每轮也有 round-XX/comparison.json。
- A 没有依赖轮次的输入，只运行一次；B/C 各轮在同种子上直接复用 A 验证过的默认基线（PO 试验仍各自独立），避免重复训练基线并消除基线随机抖动。reused_A 为 true 时不要重复累计 A 的成本。四轮共 9 组、27 个种子任务，单步评测正常仅需 3 次基线 + 27 次候选 = 30 次训练（2 步评测为 57 次），不含重试。评测日志不会写入进化轨迹库。
- 新种子仍使用进化阶段的同一外层验证样本。曲线是诊断指标，不能当成未见样本的测试成绩。仅新进化流程可另行生成 final/comparison.json。不要根据诊断分数重复挑选封闭测试结果。
- 旧快照复用测量的是 V30.9 对历史知识的使用效果。要评估新检索对后续知识生产的影响，需从空记忆进化。

## 检索变化

组合验证记录不再自动置顶。在相同匹配条件下，优先比较扣除标准误后的效果幅度乘以可靠性，保留正向建议与警告的交替检索。动作具体程度由 action_specificity 表示。retrieval_match 中的 state_match（exact / parent_matched / verified_parent / cross_state）、parent_diff、evidence_scope（matched / reference_only）描述状态匹配、历史值与当前值差异与证据适用范围；交互未证实的局部回收规则单独记为 interaction_local 模式。旧快照的存储结构保持兼容。
