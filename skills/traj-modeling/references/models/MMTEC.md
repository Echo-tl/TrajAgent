# 模型卡片：MMTEC

- **任务大类**：轨迹表示（`Trajectory_Representation`）
- **子任务**：通用轨迹表征预训练（`Trajectory_Representation`）
- **数据类别**：GPS 轨迹（`gps`），官方实现需已匹配路段｜推荐数据集：`Porto`、`Chengdu`（接入候选）
- **Baseline 角色**：GPS 通用轨迹表征的**首选**模型（IEEE TKDE 2023，OpenAlex 引用 54）。POI 方向对应 [CACSR](CACSR.md)。
- **论文模式与接入候选**：TrajAgent 论文未报告该模型，`baseline` / `po` 为接入候选。
- **评测指标**：下游任务指标，本卡片取目的地预测 `Acc@1`（越高越好）。仓库另含轨迹分类、相似轨迹搜索与出行时间估计（MAPE）。
- **当前接入状态**：参考选型，尚未注册到当前 Harness。官方仓库：[Logan-Lin/MMTEC](https://github.com/Logan-Lin/MMTEC)，论文 [arXiv:2207.14539](https://arxiv.org/abs/2207.14539)。

---

## 一、原论文模型语义描述

MMTEC 同时从两个互补视角编码同一条轨迹。

- 离散视角：诱导注意力（Induced Attention）编码器处理离散路段序列，捕捉出行语义。
- 连续视角：连续积分编码器（Neural CDE）处理连续轨迹，捕捉连续时空动态。

两个视角通过最大多视角熵编码损失（MEC）对齐，学出不需要人工数据增强的通用轨迹向量。

---

## 二、输入数据与数据增强方式

- **输入格式**：`data.py` 的轨迹列为 `tod, road, lng, lat, weekday`，并需要 `road_info` 表。离散视角的输入是**路段 ID**（`num_road`），所以官方实现实际依赖地图匹配后的路段序列。飞书基线表标注“否（自由空间/网格）”，若按网格 ID 替代路段 ID，需要自行改写数据层。仓库的 `sample/` 目录带成都示例。
- **预处理**：`python data.py -n <数据集名> -t trip,class,tte -i 0,1,2 --base <缓存目录> --dataset <数据目录>`。
- **是否需要数据增强**：**不需要**。论文的核心卖点是无需人工构造增强视图，两个编码器本身就是对比的两个视角。外部增强会引入不必要的偏差。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| 预训练 epochs | 30（论文）。示例配置同为 30，其中前 10 轮 warmup | [论文](https://arxiv.org/abs/2207.14539)、[config/small_test.json](https://github.com/Logan-Lin/MMTEC/blob/HEAD/config/small_test.json) |
| 下游训练 | 在验证集上早停 | 论文 |
| batch size / 学习率 | 示例配置：512 / 0.1，momentum 0.9，teacher_momentum 0.996，weight_decay 1e-5 | small_test.json |
| 训练速度 | 论文效率对比表：MMTEC 单轮约 0.371 分钟，模型约 1.76 MB，测试集嵌入约 0.51 秒。表中数据集与硬件未在抽取文本中核实 | 论文 |
| 依赖 | `requirements.txt` | [仓库](https://github.com/Logan-Lin/MMTEC) |

`small_test.json` 是官方给的小规模示例配置，用于联调，论文正式实验的完整配置未随仓库提供，复现时请与论文表格核对。

---

## 四、可调超参数与含义说明

下表为示例配置中的取值，结构参数写在 JSON 配置的 `models` 与 `pretrain` 节点。

| 参数名 | 类型 | 默认值 | 建议范围 | 含义与调参指导 |
|---|---|---|---|---|
| `d_model` | `int` | `64` | `[16, 256]` | 诱导注意力编码器维度，须整除 `num_heads`。 |
| `num_heads` | `int` | `8` | `[1, 16]` | 注意力头数。 |
| `anchor_length` | `int` | `8` | `[2, 32]` | 诱导点（anchor）数量。 |
| `hidden_size` | `int` | `128` | `[32, 512]` | 编码器与损失投影隐层。 |
| `output_size` | `int` | `64` | `[16, 256]` | 单个视角输出向量维度。 |
| `n` | `int` | `5` | `[1, 10]` | MEC 损失的展开阶数。 |
| `eps` | `float` | `512` | `(0, 2048]` | MEC 损失中平方误差上界相关系数，与 batch size 共同影响系数。 |
| `batch_size` | `int` | `512` | `[32, 1024]` | 预训练批大小。 |
| `lr` | `float` | `0.1` | `(0, 1]` | 预训练学习率（动量训练）。 |
| `teacher_momentum` | `float` | `0.996` | `[0.9, 1)` | 教师网络动量更新系数。 |
| `num_epoch` | `int` | `30` | 预算项 | 预训练轮数。 |

---

## 五、约束条件

1. 路段表与归一化统计量只能由训练集得到。
2. 示例配置里的参数不等于论文最优值，用于 PO 时要重新验证。
3. 下游指标以目的地预测 `Acc@1` 越高越好；若改选出行时间估计，方向相反。
