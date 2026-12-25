# MulT-TTE｜出行时间估计

> [TrajRSI 训练预算](../../specs/training_budgets.json) · Porto 校准上限 60，预筛 5，正式 20，终测 50，早停 10。成都校准上限 60，单次正式 50，早停 10，暂未接入演化。成都原始 train/val/test 各有 85,213 / 11,033 / 10,986 个唯一 ID，训练与验证、训练与测试、验证与测试分别重叠 408 / 183 / 175 个 ID。新版自动选择 _splits_v2 下按原始 ID 隔离的成都副本，训练 94,717 条、验证 11,742 条、测试 11,911 条。历史仅处理训练与验证的副本不足以证明测试独立。

**本轮实验**　出行时间估计 · 主指标 `MAE` ↓。Porto 使用 val.npy 中的四组外层行程，封存 test.npy。

**建议分区单位**　行程轨迹组。按完整行程 ID 分组，路段、行程特征和时长标签随行程一起划分，按秒计算误差。

任务为 `Travel_Time_Estimation`。已匹配路网的轨迹输入模型，联合学习掩码路段预测和行程时间回归。按验证集 MAE 最小化选权重，另报告 RMSE、MAPE。内部随机掩码属于训练目标，无需签到增强。

**Baseline 角色**：GPS 出行时间估计的**备选**模型（IEEE TITS 2024，OpenAlex 引用 18），当前开放候选中的轻量首选为 [STHR](STHR.md)（历史参考 [HierETA](HierETA.md) 暂未启用）。官方仓库：[TXLiao/MulT-TTE](https://github.com/TXLiao/MulT-TTE)。

**是否需要数据增强**：**不需要**。`mask_rate`（默认 0.4）的路段随机掩码是训练目标的一部分，不是外部增强。对路线做裁剪或删点会改变行程时间标签，不建议。

**机制**：同时从空间坐标、路段属性（路长、限速等）和出发时间语义三个平行视角编码路径上的路段，再用序列网络与自注意力汇总整条路径特征，回归总通行时间。训练时附加遮掩路段重构任务以防过拟合。

## 作者实现的训练预算

依据[论文](https://doi.org/10.1109/TITS.2024.3371071)对应的[作者入口](https://github.com/TXLiao/MulT-TTE/blob/main/main.py)、[网络配置](https://github.com/TXLiao/MulT-TTE/blob/main/utils/model_config.json)和[数据配置](https://github.com/TXLiao/MulT-TTE/blob/main/utils/data_config.json)。以下为作者代码默认值。作者 README 只给出命令行用法，没有给出 GPU 型号和训练耗时，论文单次训练时长尚未核实。作者的数据来自成都（DataCastle 竞赛）与波尔图（Kaggle 出租车轨迹），地图匹配使用 FMM。

| 参数 | Porto 与 Chengdu 默认值 | 作用 |
| --- | --- | --- |
| epochs / patience | 50 / 10 | 最多 50 轮，连续 10 轮验证 MAE 未降低时早停 |
| batch_size | 48 | 由各城市配置控制 |
| optim / lr | Adam / 0.001 | 验证损失进入平台期后按 0.2 倍降学习率，调度器 patience 为 2 |
| loss / loss_val | smoothL1 / 300 | 回归损失与平滑阈值 |
| beta / mask_rate | 0.7 / 0.4 | 时间回归权重与路段掩码概率 |
| input_dim / seq_input_dim | 120 / 120 | 拼接特征宽度与 GRU 输入宽度 |
| seq_hidden_dim / seq_layer | 128 / 2 | GRU 隐藏维度和层数 |
| bert_hiden_size / bert_hidden_layers / bert_attention_heads | 64 / 4 / 8 | 保留源代码拼写，前向读取第 4 层，隐藏宽度须能整除注意力头数 |
| decoder_layer / decode_head | 3 / 1 | 解码层数和头数 |

原生脚本无 600 秒截止时间。用每轮实际墙钟耗时估算剩余时间，分别记录两个城市的耗时、最佳轮次、验证 MAE 和停止原因。50 轮是上限，若最后几轮仍在持续下降，需另做延长训练对照。作者代码中 `weight_decay` 参数为 0.00001，新训练的 Adam 实际采用 0，恢复训练才传入该参数。

## 本地运行

从项目根目录执行。当前工作区自动查找项目同级的 `data/dataset/input_format/<城市>/MulTTTE/`，也可用 `--data_path` 指向具体的 `MulTTTE` 文件夹。该目录需要 train.npy、val.npy、test.npy，以及 `network-<城市>/<城市>_edges_new_simplify.pkl` 和 `network-<城市>/<城市>_nodes_new.pkl`。使用可信数据文件。

```bash
python UniEnv/model_lib/MulT-TTE/main.py --dataset porto --identify baseline01 --device cuda:0
python UniEnv/model_lib/MulT-TTE/main.py --dataset chengdu --identify baseline01 --device cuda:0
```

本地入口自动补齐配置键后缀 `_MulT_TTE`。结构参数读取模型目录内的 `utils/model_config.json`，城市参数读取 `utils/data_config.json`。重复实验请换用新的 `--identify`。训练期间只跑训练和验证，结束后加载最佳权重评估测试段。模型目录下 `data/save_models/MulT_TTE_<标识>_<城市>/` 保存 output.txt、best_model.pkl、final_model.pkl、metrics.json 和 result.npy。

## 参数作用与取舍

| 参数名 | 配置默认值 | 作用、可能收益与风险 |
|---|---|---|
| `input_dim` | `120` | 联合特征宽度。当前只允许配置值 120，不参与搜索。 |
| `seq_input_dim` | `120` | GRU 输入宽度。当前只允许配置值 120，不参与搜索。 |
| `seq_hidden_dim` | `128` | GRU 隐层宽度。当前只允许配置值 128，不参与搜索。 |
| `seq_layer` | `2` | GRU 层数。当前只允许配置值 2，不参与搜索。 |
| `bert_hiden_size` | `64` | BERT 隐层宽度。当前只允许配置值 64，不参与搜索。 |
| `decoder_layer` | `3` | 解码器层数。当前只允许配置值 3，不参与搜索。 |
| `decode_head` | `1` | 解码器注意力头数。当前只允许配置值 1，不参与搜索。 |
| `bert_hidden_layers` | `4` | BERT 层数。当前只允许配置值 4，不参与搜索。 |
| `bert_attention_heads` | `8` | BERT 注意力头数。当前只允许配置值 8，不参与搜索。 |
| `batch_size` | `48` | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `patience` | `10` | 早停等待轮数由训练预算控制，当前 PO 不开放。延长等待可能保留较晚出现的改善，但会增加训练成本。缩短等待可节省时间，也可能提前停止。 |
| `lr` | `0.001` | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `beta` | `0.7` | 时间回归权重。提高时间回归权重可使优化更关注行程误差，但会减弱掩码任务的作用。降低权重可能改善共享表示，也可能削弱时间预测。 |
| `mask_rate` | `0.4` | 路段掩码概率。掩码比例较高时模型更依赖上下文，但可见路段可能不足。比例较低时保留更多路线信息，但掩码监督减少。 |
| `loss_val` | `300.0` | 时间回归损失的平滑阈值。提高阈值使更多误差进入平滑区间，可能减弱梯度波动，也可能减慢修正。降低阈值使更多误差进入线性区间，可能加快修正但增加波动。 |

## 统一 Harness

在项目根目录运行。Linux GPU 环境追加 `--gpu-id 0`。下例使用工作区的数据目录。

```bash
python cli.py run --model MulT-TTE --dataset porto --data-root ../data --mode baseline --save-weights
python cli.py run --model MulT-TTE --dataset chengdu --data-root ../data --mode po --stage-turns 2
```

单次训练默认 Porto 20 轮、成都 50 轮，`--epochs` 覆盖上限。按验证 MAE 选择最佳轮次。默认不设置墙钟截止时间，`--timeout` 控制单次训练秒数，`--total-time` 控制整个运行的秒数。小样本联调可加 `--sample-sequences 8 --epochs 1`。

PO 可调整 lr、batch_size、beta、mask_rate 和 loss_val。网络结构沿用作者配置。无底座模型时使用预设提案，指定 `--llm-model` 可使用已配置的模型服务。不支持 DA 和 Joint76。仅 Porto 支持 PO 外层演化。

## Porto 策略演化

在仓库根目录配置底座模型服务后运行。DATA 指向含 dataset/input_format 的数据目录。

```bash
python cli.py evolve --query "用 MulT-TTE 在 Porto 做行程时间估计，仅用 PO 优化 MAE" --llm-model MODEL --data-root DATA --gpu-id 0 --rounds 2 --pilot
```

- 新版独立 baseline、校准和正式比较均默认使用 20,000 条，预筛 10,000 条，终测全量。演化时按路段数量与行程时间的分位数组合分层，固定种子 42 生成嵌套子集，各策略共享样本。对 val.npy 的轨迹 ID 排序后用种子 42 打乱，60% 用于早停、选权重和 PO 参数，其余 40% 默认作为一个完整外层分区，供诊断、初筛和正式配对共用。正式实验的诊断与配对使用种子 10、11、12，初筛使用种子 20、21。Reference 与最多三个候选同场初筛，允许全部候选落选。接受后复用候选执行轨迹。
- MAE 原始增益按父策略减候选计算。平均净增益至少 1 秒，单案例原始退步最多 3 秒。其余条件见 [Selector 固定单参数门控](../../SKILL.md#selector-固定单参数门控)。
- 采样规模见 `eval_harness/porto_po_protocol.json`，可用 `--comparison-max-epochs` 和 `--comparison-patience` 覆盖。正式运行去掉 `--pilot`，两档每次均最多 2 个 PO 决策。只有正式档允许终测。

| 阶段 | pilot 样本 × Epoch 上限 | 正式样本 × Epoch 上限 |
|---|---|---|
| 诊断与配对 | 1024 × 2 | 20000 × 20 |
| 候选预筛 | 512 × 1 | 10000 × 5 |
| 终测 | 禁止 | 全量 × 50 |

诊断关注末轮仍有改善、连续停滞、参数敏感性、跨组不稳定和正向调参方向。单分区经验只在本次研究内供外层提案器作为假设使用。拒绝记录保留策略差异，长期记忆仍须满足独立分区和质量要求。study_memory_round_N.json 记录每轮输入，study_memory_after_N.json 记录轮末快照。建议先核对成本。检查 study.json 的 experience_writeback 和后续 report.json 中 experience_steps 的 injected、links。
- 演化不读 test.npy。确认正式策略冻结后，以下命令让初始和冻结策略使用相同初始记忆分别重新执行 PO，按内层验证选定权重后才评测 test.npy。仅允许创建一次 final 目录，结果在 final/comparison.json，按三个种子汇报 MAE、RMSE、MAPE 的均值和样本标准差，以及配对 MAE 增益，正增益表示改善。该对照不衡量新增记忆的独立贡献。

```bash
python -m traj_rsi.final --workflow PATH/TO/workflow.json --data-root DATA
```

每个实验的 `artifacts/experiments/<实验编号>/split_info.json` 保存实际轮数、最佳轮次、早停状态及逐轮验证指标和耗时。`validation.json` 和 `test.json` 记录 MAE、RMSE 和 MAPE，MAPE 为比例。使用 `--save-weights` 保存最佳轮次权重。
