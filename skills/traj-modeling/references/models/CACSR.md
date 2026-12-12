# 模型卡片：CACSR

- **任务大类**：轨迹表示（`Trajectory_Representation`）
- **子任务**：签到轨迹对比表征（`Trajectory_Representation`）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`、`Gowalla`
- **论文模式与接入候选**：TrajAgent 表 1 在 Foursquare 报告 `baseline` / `da` / `po` / `joint`。Gowalla 为待验证候选。
- **评测指标**：`Acc@5`（下游预测/TUL 表征评测准确率，越高越好）
- **当前接入状态**：参考选型，尚未注册到当前 Harness（原仓库脚本：`UniEnv/base_model/CACSR.sh`、`UniEnv/param_optimize/base_model/CACSR.sh`）

---

## 一、原论文模型语义描述

CACSR（Contrastive Pre-training for Check-in Sequence Representation）是面向**签到轨迹序列的对比预训练表征学习模型**。它使用多层双向 LSTM（Bi-LSTM）融合位置、时间与用户特征编码签到轨迹，并通过对比学习构造上下文感知的正负样本对，使学到的轨迹向量同时保留细粒度时空转移语义与用户移动偏好。所生成的通用轨迹表征可直接赋能下游下一地点预测（CACSR-LP）与轨迹用户关联（CACSR-TUL），在 TrajAgent 表 1 中通过 DA + PO 联合优化取得了 `+12%` 的性能提升。

---

## 二、输入数据与数据增强方式

- **输入格式**：包含用户 ID、POI ID、时间戳及经纬度的签到序列（`Foursquare`、`Gowalla`）。
- **数据增强（DA）**：TrajAgent 表 1 报告 Foursquare 的训练增强结果。当前 Harness 尚无 CACSR 增强执行入口。

---

## 三、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/CACSR.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 合法范围 | 参数含义与调参指导 |
|---|---|---|---|---|
| `loc_emb_size` | `int` | `256` | `[32, 512]` | 位置（POI）特征嵌入维度，影响离散地点空间语义表征能力。 |
| `tim_emb_size` | `int` | `256` | `[32, 512]` | 时间特征嵌入维度，影响周期性时间上下文编码能力。 |
| `user_emb_size` | `int` | `256` | `[32, 512]` | 用户特征嵌入维度，刻画个体长期出行偏好。 |
| `num_layers` | `int` | `3` | `[1, 6]` | Bi-LSTM 序列编码器的堆叠层数；层数增加可提取更高阶序列特征，但也增加训练耗时与过拟合风险。 |
| `hidden_size` | `int` | `256` | `[32, 512]` | Bi-LSTM 隐层与最终轨迹表征维度；数据量较小时可适当下调至 `128` 防止过拟合。 |

---

## 四、约束条件

1. 适用于 `checkin` 签到轨迹通用表征学习；若目标是 GPS 连续轨迹相似度检索表征，应选用 `TrajCL`。
2. 对比学习预训练与下游评测均须严格在训练集内部执行增强，避免验证/测试集泄漏。
3. 评测指标 `Acc@5` 越高越好（`higher_is_better = true`）。
