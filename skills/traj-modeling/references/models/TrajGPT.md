# 模型卡片：TrajGPT

> [TrajRSI 训练预算](../../specs/training_budgets.json) · GeoLife 校准上限 80，预筛 20，正式 50，早停 6。Porto 分别为 50、20、25、8。PO 决策上限为预筛 2、正式 4。旧版 GeoLife 的验证窗口按序列随机切分，同一用户相邻窗口共享历史。本地副本 668 个外层目标中，616 个也出现在同一用户内层窗口的上下文里。该结果不能证明用户或时间独立。新版按预测目标时间排序，前 1,000 条作内层，后 668 条分成 4 组，需重新校准。

**本轮实验**　轨迹生成 · 主指标 `Acc@5` ↑。该指标用于区域预测。若另行评估时间回归，可单列 `MAE` ↓，需先实现对应评测。

**建议分区单位**　轨迹或事件序列组。按原始序列分组，保留事件顺序，同一序列的重叠窗口归入同组。

- **任务大类**：轨迹生成（`Trajectory_Generation`）
- **子任务**：自回归可控轨迹生成，含下一访问预测与轨迹填空（`Trajectory_Generation`）
- **数据类别**：GPS 轨迹（`gps`），先转成停留点序列｜推荐数据集：`GeoLife`（官方主数据集，已接入）、`Porto`、`Chengdu`（接入候选，官方另含私有仿真集 MobilitySim）
- **Baseline 角色**：GPS 可控轨迹生成的**首选**模型（SIGSPATIAL 2024，OpenAlex 引用 44）。POI 方向对应 [VOLUNTEER](VOLUNTEER.md)。
- **论文模式与接入候选**：TrajAgent 论文未报告该模型，Harness 支持 `baseline` / `po` 的下一访问预测。
- **评测指标**：区域预测 `Acc@5`（越高越好）。代码另输出 Top-1/10/20、到达时间与停留时长的 P(within t) 和 NLL。
- **当前接入状态**：默认与主数据集为 **GeoLife**（`cli.py` 不指定数据集时取目录中第一项）。Porto 已有数据，作对照集。Chengdu 在目录中登记，但尚无预处理脚本和数据，暂不可运行。官方仓库：[ktxlh/TrajGPT](https://github.com/ktxlh/TrajGPT)，论文 [arXiv:2411.04381](https://arxiv.org/abs/2411.04381)。

---

## 一、原论文模型语义描述

TrajGPT 把不定长访问轨迹重排成自回归的“序列填空”格式。输入先用 Space2Vec、Time2Vec 编码位置与到达、离开时间，送入 Transformer。生成时按级联方式自回归：先预测区域，再以区域为条件用高斯混合模型（GMM）预测到达出行时间，最后预测停留时长。这样可以做可控生成，无需耗时的扩散去噪。

---

## 二、输入数据与数据增强方式

- **输入格式**：`preprocess.py` 把逐点 GPS 转成“停留点”序列，并划分区域。每次访问含 `x, y, region_id, arrival_time, departure_time`，派生出停留时长和出行时间（超过 4 小时的出行视为无效）。序列长度：下一访问预测 128，填空任务 384。官方预处理耗时约 5 分钟。
- **任务选择**：`--task next_prediction` 或 `--task infilling`，两者分别训练。
- **是否需要数据增强**：**不需要**。仓库没有内置增强，填空任务的缺失段由任务构造产生。外部增强会改变停留与出行分布，不建议。

---

## 三、数据准备与划分

| 数据集 | 角色 | 预处理脚本 | 划分方式 | train / val / test 序列数 |
|---|---|---|---|---|
| GeoLife（`geolife/Beijing`） | 默认、主数据集 | `data_format/prepare_geolife_trajgpt.py` | 每个用户按时间顺序约 8:1:1，96 个用户在三个文件中都出现 | 96 / 1,668 / 1,709 |
| Porto（`porto/Porto`） | 对照集 | `data_format/prepare_porto_trajgpt.py` | 按日期约 8:1:1，序列 ID 为 `{日期}-{出租车}` | 16,167 / 2,340 / 2,437 |
| Chengdu（`chengdu/Chengdu`） | 待接入 | 无 | 无 | 无 |

**GeoLife 的构造**：停留点为 200 米内至少停留 1200 秒、相邻点间隔不超过 86400 秒；区域为 1000 米网格，保留访问次数不少于 20 的区域。训练集每个用户拼成一条序列 `{user}-train`（共 13,329 个停留点）。val 与 test 中每条序列对应一个预测目标，上下文取其前最多 128 个停留点，序列 ID 为 `{user}-val-{idx}`、`{user}-test-{idx}`。该划分是用户内的时间划分，不评估对新用户的泛化。验证与测试中训练未见的目标区域约占 3.7% 与 4.9%，计为未命中。

**Porto 的特点**：约 71.5% 的序列只有一个上下文停留点，baseline 几乎退化成全局热门 Top-5，提升空间小，因此不作主数据集。

**GeoLife 的参照基线**（`Acc@5`）：全局热门 Top-5 为 val 30.3% / test 28.6%，每用户热门 Top-5 为 val 63.8% / test 60.4%。当前 baseline 为 val 约 59%、test 约 55%，用于判断模型是否真正学到了个体规律。

GeoLife 常规策略演进的诊断和配对使用 50 轮上限。完成至少 120 个优化步后，验证 Acc@5 连续 6 轮未刷新早停，恢复验证最优权重。Porto 使用 25 轮上限及 8 轮早停耐心值。可用 `cli.py evolve --comparison-max-epochs` 和 `--comparison-patience` 覆盖。

**训练步数下限**：GeoLife 训练窗口很少（stride 16 时共 509 个，每 epoch 8 步），按 5 个 epoch 训练会严重欠拟合且种子噪声大。未配置自适应早停时会补足 120 个优化步。使用正式预算时，120 步只限制早停生效时机，显式 epoch 上限仍然有效。Porto 每 epoch 约 253 步，不受影响。

---

## 四、在 TrajAgent 中运行

使用官方源码提交 `276fdee9acf37db81fa5330421dd81b8dc2fc282`。默认查找与 TrajAgent 同级的 `TrajGPT-upstream`，也可设置环境变量 `TRAJGPT_SOURCE` 指向官方 checkout。训练需要支持 `torch.optim.Adafactor` 的 PyTorch。

准备 `train.csv`、`val.csv` 和 `test.csv`，放在 `dataset/input_format/geolife/TrajGPT`（Porto 使用 `porto/TrajGPT`）。三个文件使用相同表头。

```csv
sequence_id,region_id,x,y,arrival_time,departure_time
train-001,r01,100,300,1700000000,1700000600
train-001,r02,130,360,1700001200,1700001800
```

每行是一个停留点。坐标使用同一投影的米制坐标，时间使用秒。同一序列至少两条记录，按到达时间排列，各文件使用互斥的序列 ID。区域词表用训练数据构建，测试时遇到训练未见的目标区域计为未命中。每条验证或测试序列以上下文预测最后一个访问区域，按 `Acc@5` 选权重。原始点级 GPS 需要在导出 CSV 前完成停留点识别、投影和区域划分。

```bash
python cli.py run --model TrajGPT --dataset geolife --mode baseline --data-root DATA
```

使用 `--mode po` 执行参数优化。使用 `cli.py evolve` 并在查询中明确指定 TrajGPT、数据集和 PO，演进使用 `train.csv` 进行梯度训练，按新版清单划分内外层（Porto 保留种子 42，GeoLife 按时间），演化部分均分为四组。内层完成搜索后才计算外层指标。Final Test 套件仅在内层结束后读取 `test.csv` 并评估选中模型。当前适配覆盖下一访问预测，填空任务沿用上游入口。

## 五、官方训练预算

| 项目             | 值                                                         | 出处                                                                                                                   |
| -------------- | --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 最大 epochs / 早停 | 2000 / patience 50（代码与 README）。论文附录写 patience 10          | [utils/parser.py](https://github.com/ktxlh/TrajGPT/blob/HEAD/utils/parser.py)、[论文](https://arxiv.org/abs/2411.04381) |
| batch size     | 训练 64、测试 256（代码默认）。论文附录写 128                              | parser.py、论文                                                                                                         |
| 优化器            | `Adafactor()` 默认参数，**命令行** `--lr`**（默认 1e-4）实际未传入优化器**    | [main.py](https://github.com/ktxlh/TrajGPT/blob/HEAD/main.py)                                                        |
| 选优             | 验证损失最低的轮次                                                 | main.py                                                                                                              |
| 硬件             | 论文：AMD EPYC 7V13 CPU 加 NVIDIA A100 80GB。README 建议显存大于 4GB | 论文附录 A、README                                                                                                        |
| 训练耗时           | A100 上约 45 分钟，或在数百轮后触发早停                                  | [README](https://github.com/ktxlh/TrajGPT/blob/HEAD/README.md)                                                       |

---

## 六、可调超参数与含义说明

模型结构参数以官方 `TrajGPT.__init__` 的默认值为起点，Harness 将 PO 配置传入构造函数。

| 参数名 | 类型 | 默认值 | 建议范围 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `num_heads` | `int` | `2` | `[1, 8]` | 注意力头数，必须同时整除 d_embed 的 2、3、4 倍。总宽度固定时，增加头数可并行建模更多关系，但每头维度变小。减少头数可保留更宽的单头表示，但关系分工可能减少。 |
| `num_layers` | `int` | `4` | `[1, 8]` | 因果编码器层数。增加层数可组合更复杂的特征，但训练更慢，短预算下可能收敛不足。减少层数可降低开销，但可能遗漏高阶关系。 |
| `num_gaussians` | `int` | `3` | `[1, 10]` | 到达时间与停留时长 GMM 的分量数。增加分量可表示更多分布模式，但样本不足时估计可能不稳。减少分量可简化拟合，但可能合并不同模式。 |
| `d_feedforward` | `int` | `32` | `[16, 256]` | 解码器前馈层宽度。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `d_embed` | `int` | `32` | `[8, 128]` | 单字段嵌入维度，模型维度为其 4 倍。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `train_batch_size` | `int` | `64` | `[16, 256]` | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `patience` | `int` | `50` | `[5, 100]` | 早停等待轮数由训练预算控制，当前 PO 不开放。延长等待可能保留较晚出现的改善，但会增加训练成本。缩短等待可节省时间，也可能提前停止。 |
| `max_num_epochs` | `int` | `2000` | 预算项 | 训练预算上限。增加轮数可能让慢收敛的配置得到充分训练，也会增加成本和过拟合风险。 |

`lr` 当前无效，若要调学习率，须先修改 `main.py` 让优化器读取它。

---

## 七、约束条件

1. 区域划分与最大停留、出行时间归一化常数只能由训练集得到。
2. README 与论文的早停、批大小不一致，复现时以实际使用的值为准并记录。
3. 区域预测 `Acc@5` 越高越好（`higher_is_better = true`）。

完整常规演进结束并冻结策略后，使用 `python -m traj_rsi.final --workflow PATH/TO/workflow.json --data-root DATA` 进行独立终测。初始策略和冻结策略在相同训练数据、验证数据及三个终测种子下重新执行参数搜索。终测仅加载各 Case 选出的最佳权重，报告测试指标的均值、标准差及配对收益。Pilot 不允许执行该终测。
