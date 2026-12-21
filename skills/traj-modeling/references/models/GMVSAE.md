# 模型卡片：GM-VSAE

- **任务大类**：轨迹分类（`Trajectory_Classification`）
- **子任务**：轨迹异常检测（`Trajectory_Anomaly_Detection`）
- **数据类别**：GPS 轨迹（`gps`）｜推荐数据集：`Porto`、`Chengdu`
- **论文模式与接入候选**：TrajAgent 表 1 在 Porto 报告 `baseline` / `po`，表 7 在 Porto、Chengdu 另报告 `joint`。
- **评测指标**：TrajAgent 与旧 UniEnv 结果键用 `AUC`。模型论文使用 `PR-AUC`，均越高越好。
- **当前接入状态**：参考选型，尚未注册到当前 Harness（原仓库脚本：`UniEnv/base_model/GMVSAE.sh`）

---

## 一、原论文模型语义描述

GM-VSAE（Gaussian Mixture Variational Sequence AutoEncoder）是面向**在线异常轨迹检测**的深度生成式序列模型。它使用序列变分自编码器结合高斯混合潜在分布（Gaussian Mixture Latent Space），在连续潜在空间中显式刻画相同起终点（OD）之间的多条正常路径模式簇；推理时通过衡量待测轨迹的重构生成概率，识别绕路、偏移等异常路径。相比传统的基于密度聚类（T-DBSCAN）或孤立森林类方法（iBAT），GM-VSAE 在 Porto、Chengdu 等真实出租车 GPS 数据上的异常检测 AUC / PR-AUC 表现稳定且处于高水平。

---

## 二、输入数据与数据增强方式

- **输入格式**：连续采样的车辆 GPS 轨迹序列（经网格化为离散网格/路段 token 序列，按起终点对分组并构造正常/异常测试样本）。
- **数据增强（DA）**：基线和 PO 候选保持原训练轨迹。复现论文表 7 的 JO 时先核实数据配置，随意扰动正常轨迹可能改变异常标签。

---

## 三、可调超参数与含义说明

默认值来自作者的 [run_loop.py 参数定义](https://github.com/liuyiding1993/ICDE2020_GMVSAE/blob/master/run_loop.py#L28-L64)。[潜变量实现](https://github.com/liuyiding1993/ICDE2020_GMVSAE/blob/master/model.py#L46-L59)与 GRU 共用 `rnn_dim`。表中范围为本目录的候选搜索范围。

| 参数名 | 类型 | 默认值 | 搜索范围 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `learning_rate` | `float` | `0.001` | `(0, 0.05]` | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `batch_size` | `int` | `128` | `[16, 512]` | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `hidden_size` | `int` | `256` | `[32, 512]` | 对应 rnn_dim，同步控制编码、解码与高斯潜变量宽度。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `latent_size` | `int` | `256` | 跟随 `hidden_size` | 由 hidden_size 派生，显式提交时必须与其相等，不能独立调整。 |
| `num_clusters` | `int` | `10` | `[2, 30]` | 对应 cluster_num，控制正常路线的高斯混合分量数。增加分量可表示更多分布模式，但样本不足时估计可能不稳。减少分量可简化拟合，但可能合并不同模式。 |

---

## 四、约束条件

1. 仅适用于 `gps` 连续轨迹异常检测任务。
2. 基线和 PO 候选保持评测样本与正常训练分布。
3. 评测指标 `AUC` 越高越好（`higher_is_better = true`）。
