# 模型卡片：TrajGPT

**本轮实验**　轨迹生成 · 主指标 `Acc@5` ↑。该指标用于区域预测。若另行评估时间回归，可单列 `MAE` ↓，需先实现对应评测。

**建议分区单位**　轨迹或事件序列组。按原始序列分组，保留事件顺序，同一序列的重叠窗口归入同组。

- **任务大类**：轨迹生成（`Trajectory_Generation`）
- **子任务**：自回归可控轨迹生成，含下一访问预测与轨迹填空（`Trajectory_Generation`）
- **数据类别**：GPS 轨迹（`gps`），先转成停留点序列｜推荐数据集：`Porto`、`Chengdu`（接入候选，官方数据为 GeoLife 与私有仿真集 MobilitySim）
- **Baseline 角色**：GPS 可控轨迹生成的**首选**模型（SIGSPATIAL 2024，OpenAlex 引用 44）。POI 方向对应 [VOLUNTEER](VOLUNTEER.md)。
- **论文模式与接入候选**：TrajAgent 论文未报告该模型，`baseline` / `po` 为接入候选。
- **评测指标**：区域预测 `Acc@5`（越高越好）。代码另输出 Top-1/10/20、到达时间与停留时长的 P(within t) 和 NLL。
- **当前接入状态**：参考选型，尚未注册到当前 Harness。官方仓库：[ktxlh/TrajGPT](https://github.com/ktxlh/TrajGPT)，论文 [arXiv:2411.04381](https://arxiv.org/abs/2411.04381)。

---

## 一、原论文模型语义描述

TrajGPT 把不定长访问轨迹重排成自回归的“序列填空”格式。输入先用 Space2Vec、Time2Vec 编码位置与到达、离开时间，送入 Transformer。生成时按级联方式自回归：先预测区域，再以区域为条件用高斯混合模型（GMM）预测到达出行时间，最后预测停留时长。这样可以做可控生成，无需耗时的扩散去噪。

---

## 二、输入数据与数据增强方式

- **输入格式**：`preprocess.py` 把逐点 GPS 转成“停留点”序列，并划分区域。每次访问含 `x, y, region_id, arrival_time, departure_time`，派生出停留时长和出行时间（超过 4 小时的出行视为无效）。序列长度：下一访问预测 128，填空任务 384。官方预处理耗时约 5 分钟。
- **任务选择**：`--task next_prediction` 或 `--task infilling`，两者分别训练。
- **是否需要数据增强**：**不需要**。仓库没有内置增强，填空任务的缺失段由任务构造产生。外部增强会改变停留与出行分布，不建议。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| 最大 epochs / 早停 | 2000 / patience 50（代码与 README）。论文附录写 patience 10 | [utils/parser.py](https://github.com/ktxlh/TrajGPT/blob/HEAD/utils/parser.py)、[论文](https://arxiv.org/abs/2411.04381) |
| batch size | 训练 64、测试 256（代码默认）。论文附录写 128 | parser.py、论文 |
| 优化器 | `Adafactor()` 默认参数，**命令行 `--lr`（默认 1e-4）实际未传入优化器** | [main.py](https://github.com/ktxlh/TrajGPT/blob/HEAD/main.py) |
| 选优 | 验证损失最低的轮次 | main.py |
| 硬件 | 论文：AMD EPYC 7V13 CPU 加 NVIDIA A100 80GB。README 建议显存大于 4GB | 论文附录 A、README |
| 训练耗时 | A100 上约 45 分钟，或在数百轮后触发早停 | [README](https://github.com/ktxlh/TrajGPT/blob/HEAD/README.md) |

---

## 四、可调超参数与含义说明

模型结构参数是 `modules/model.py` 里 `TrajGPT.__init__` 的默认值，需要通过改代码或封装传入。

| 参数名 | 类型 | 默认值 | 建议范围 | 含义与调参指导 |
|---|---|---|---|---|
| `num_heads` | `int` | `2` | `[1, 8]` | 注意力头数，须整除 `d_model`（`4 × d_embed`）。 |
| `num_layers` | `int` | `4` | `[1, 8]` | 因果编码器层数。 |
| `num_gaussians` | `int` | `3` | `[1, 10]` | 到达时间与停留时长的 GMM 分量数。 |
| `d_feedforward` | `int` | `32` | `[16, 256]` | 解码器前馈宽度。 |
| `d_embed` | `int` | `32` | `[8, 128]` | 单字段嵌入维度，`d_model` 为其 4 倍。 |
| `train_batch_size` | `int` | `64` | `[16, 256]` | 训练批大小。 |
| `patience` | `int` | `50` | `[5, 100]` | 早停耐心轮数。 |
| `max_num_epochs` | `int` | `2000` | 预算项 | 轮数上限。 |

`lr` 当前无效，若要调学习率，须先修改 `main.py` 让优化器读取它。

---

## 五、约束条件

1. 区域划分与最大停留、出行时间归一化常数只能由训练集得到。
2. README 与论文的早停、批大小不一致，复现时以实际使用的值为准并记录。
3. 区域预测 `Acc@5` 越高越好（`higher_is_better = true`）。
