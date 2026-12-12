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

| 参数名 | 类型 | 默认值 | 搜索范围 | 源码映射和约束 |
|---|---|---|---|---|
| `hidden_size` | `int` | `32` | `[32, 512]` | 对应 `hidden_size`，ODE 各层宽度另由 `hdims` 控制。 |
| `embedding_size` | `int` | `256` | `[32, 512]` | 旧调参提示 `param_optimize/utils/params.py` 的候选值。上游分别定义活动类型、周和小时维度，未提供同名统一开关。 |
| `batch_size` | `int` | `32` | `[8, 256]` | 对应 `pretrain_batch`，仅用于预训练。 |
| `learning_rate` | `float` | `0.001` | `(0, 0.05]` | 对应 `lr`，预训练基础步长。 |

---

## 四、约束条件

1. 适用于 `checkin` 活动轨迹生成；若目标数据为连续时空事件点过程（如 `Earthquake`），应改选 `DSTPP`。
2. 报告 `JSD` 时同时记录对比的分布与统计口径。
3. ODE 求解单轮耗时较高，调参时应关注单次训练时间预算（`timeout_seconds`），避免盲目把 `hidden_size` 调至极大导致超时。
