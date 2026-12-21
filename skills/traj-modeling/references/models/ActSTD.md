# 模型卡片：ActSTD

- **任务大类**：轨迹生成（`Trajectory_Generation`）
- **子任务**：活动轨迹生成（`Trajectory_Generation`）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`
- **论文模式与接入候选**：模型论文在 Foursquare 报告原始模型结果。`da` / `po` / `joint` 为待验证接入候选。
- **评测指标**：模型论文按距离、半径、活动间隔、日活动数和活动类别分别报告 `JSD`，越低越好。
- **当前接入状态**：参考选型，尚未注册到当前 Harness（原仓库脚本：`UniEnv/base_model/ActSTD.sh`）

---

## 一、原论文模型语义描述

ActSTD 是基于**生成对抗模仿学习（GAIL）与神经微分方程（Neural ODE / JumpCNF）**的人类活动轨迹生成框架，旨在合成既保持真实统计保真度又具备下游实用价值的人工移动轨迹。其核心创新在于利用神经微分方程连续时间地建模隐含时空动态演化过程，从而有效捕捉不规则采样活动轨迹中复杂的时空转移依赖，克服传统离散时间生成模型在稀疏、不规则签到序列上的随机性与失真问题。

---

## 二、输入数据与数据增强方式

- **输入格式**：签到活动轨迹序列（含用户、时间戳、POI 位置与空间坐标，如 `Foursquare` 或移动运营商活动轨迹）。
- **数据增强（DA）**：旧版 `UniEnv/base_model/ActSTD.sh` 传入 `--use_aug`。当前 Harness 尚无 ActSTD 增强执行入口。

---

## 三、可调超参数与含义说明

默认值参照作者的 [app.py 参数定义](https://github.com/tsinghua-fib-lab/Activity-Trajectory-Generation/blob/main/src/app.py#L59-L135)。目录将通用学习率映射到[预训练](https://github.com/tsinghua-fib-lab/Activity-Trajectory-Generation/blob/main/src/PreTrainer.py#L120)的 `lr`。[GAIL 阶段](https://github.com/tsinghua-fib-lab/Activity-Trajectory-Generation/blob/main/src/Trainer_GAIL.py#L60-L65)另设策略、价值和判别器学习率。表中范围为本目录的候选搜索范围。

| 参数名 | 类型 | 默认值 | 搜索范围 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `hidden_size` | `int` | `32` | `[32, 512]` | 上游 hidden_size，ODE 各层宽度由 hdims 单独配置。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `embedding_size` | `int` | `256` | `[32, 512]` | 旧调参接口的候选字段。上游分别定义活动类型、周和小时维度，没有同名统一开关。 |
| `batch_size` | `int` | `32` | `[8, 256]` | 预训练批大小，对应 pretrain_batch。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `learning_rate` | `float` | `0.001` | `(0, 0.05]` | 预训练基础学习率，对应 lr，GAIL 优化器单独配置。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |

---

## 四、约束条件

1. 适用于 `checkin` 活动轨迹生成；若目标数据为连续时空事件点过程（如 `Earthquake`），应改选 `DSTPP`。
2. 报告 `JSD` 时同时记录对比的分布与统计口径。
3. ODE 求解单轮耗时较高，调参时应关注单次训练时间预算（`timeout_seconds`），避免盲目把 `hidden_size` 调至极大导致超时。
