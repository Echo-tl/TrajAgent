# 模型卡片：HierETA

**本轮实验**　出行时间估计 · 主指标 `MAE` ↓。

**建议分区单位**　行程轨迹组。按完整行程 ID 分组，路段、行程特征和时长标签随行程一起划分，按秒计算误差。

- **任务大类**：轨迹预测（`Trajectory_Prediction`）
- **子任务**：出行时间估计（`Travel_Time_Estimation`）
- **数据类别**：GPS 轨迹（`gps`），需要带路段属性的路径｜推荐数据集：`Porto`、`Chengdu`（接入候选）
- **Baseline 角色**：GPS 出行时间估计的**首选**模型（KDD 2022，OpenAlex 引用 54）。备选为 [MulT-TTE](MulT-TTE.md)。
- **论文模式与接入候选**：TrajAgent 论文未报告该模型，`baseline` / `po` 为接入候选。
- **评测指标**：`MAE`（秒，越低越好）。代码另输出 MAPE、RMSE。
- **当前接入状态**：参考选型，尚未注册到当前 Harness。官方仓库：[YuejiaoGong/HierETA](https://github.com/YuejiaoGong/HierETA)。

---

## 一、原论文模型语义描述

HierETA 把一条行程拆成“路口序列”和“由小路段组成的道路 Link 序列”两个层级。先用 BiLSTM 加自注意力编码每条 Link 内部的局部特征，再与路口特征拼接做链路级联合编码。解码端用“链路注意力引导路段注意力”的层级解码器预测总通行时间。论文题目为 *Interpreting Trajectories from Multiple Views: A Hierarchical Self-Attention Network for Estimating the Time of Arrival*。

---

## 二、输入数据与数据增强方式

- **输入格式**：每行是一个行程订单，路线由 Link 序列组成，每条 Link 含最多 `segment_num=50` 个路段，每条路线最多 `link_num=31` 条 Link。路段属性（长度、道路等级、车道数、限速等）来自 `data-info/segment_attrs.json`，路线统计量来自 `data-info/data_info.json`。
- **与路网的关系**：模型本身不需要路网图结构，但**依赖已匹配到路段的路线和路段属性**。官方样例是脱敏的滴滴订单数据，仓库只带 4 个样例文件。Porto 和 Chengdu 要用，必须先做地图匹配并补齐路段属性，接入成本不低。
- **是否需要数据增强**：**不需要，也不建议**。目标是整条路线的真实行程时间，对路线做裁剪、删点或重排会改变标签含义，破坏监督信号。仓库没有内置增强。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 100，无早停 | [main.py](https://github.com/YuejiaoGong/HierETA/blob/HEAD/main.py) |
| batch size | 32 | main.py |
| 优化器 / 学习率 | Adam，lr 1e-4，weight_decay 1e-5（写死在代码里），无学习率调度 | main.py |
| 损失 | MAE | main.py |
| 评估与保存 | 每 100 个训练步评估一次并保存检查点，没有按验证集自动选最佳轮次的逻辑 | main.py |
| 硬件、训练耗时 | README 与论文代码均未给出。论文训练时长未核实 | — |
| 依赖 | Python 3.8.5、torch 1.8.0、numpy 1.19.2 | [README](https://github.com/YuejiaoGong/HierETA/blob/HEAD/README.md) |

---

## 四、可调超参数与含义说明

以下是命令行暴露的参数。编码器与解码器的隐层宽度（Link LSTM 192、路口 LSTM 64、路段 BiLSTM 128、解码器 256）在源码中写死，不能通过命令行调整。表中范围是建议搜索范围。

| 参数名 | 类型 | 默认值 | 建议范围 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `lr` | `float` | `0.0001` | `(0, 0.01]` | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `batch_size` | `int` | `32` | `[8, 256]` | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `Lambda` | `float` | `0.4` | `(0, 1)` | 解码器中链路级与路段级预测的加权系数。偏向一个尺度可能改善该尺度的估计，也会降低另一尺度对结果的影响。需分别检查两类误差。 |
| `win_size` | `int` | `3` | `[1, 9]` | 路段自注意力的邻域窗口尺度。扩大窗口可能捕获较远的依赖，也可能引入无关上下文。缩小窗口可聚焦邻近信息，但可能遗漏长程规律。 |
| `epochs` | `int` | `100` | 非 PO 参数 | 训练轮数上限，按预算设置。 |

`segment_num` 与 `link_num` 由数据形状决定，不属于调参项。

---

## 五、约束条件

1. 数据必须含路段属性与 Link 划分，否则无法输入。
2. 按训练集统计量做标准化（`data_info.json`），验证与测试集不得参与统计。
3. 评测指标 `MAE` 越低越好（`higher_is_better = false`）。
