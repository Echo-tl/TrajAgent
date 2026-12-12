# 模型卡片：S2TUL

- **任务大类**：轨迹分类（`Trajectory_Classification`）
- **子任务**：轨迹用户关联（`Trajectory_User_Linkage`, TUL）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`、`Brightkite`
- **论文模式与接入候选**：TrajAgent 表 2 在 Foursquare、Brightkite 报告 `baseline` / `da` / `po` / `joint`。
- **评测指标**：TrajAgent 表 2 为 `Hit@5`，表 1 与旧 UniEnv 结果键为 `Acc@5`，均越高越好。
- **当前接入状态**：参考选型，尚未注册到当前 Harness（原仓库脚本：`UniEnv/base_model/S2TUL.sh`、`UniEnv/param_optimize/base_model/S2TUL.sh`）

---

## 一、原论文模型语义描述

S2TUL（Semi-Supervised Trajectory-User Linking）是面向匿名签到轨迹用户身份识别的**半监督图学习框架**。它同时在轨迹内部序列和轨迹间关系两个层次建模：一方面编码单条轨迹的时空访问模式，另一方面基于重复访问性、空间邻近性（`spatio`）与时空邻近性（`temporal`）构建轨迹级关系图（Trajectory-level Graph），融合双层表示预测匿名轨迹所属用户；并引入贪心轨迹-用户重关联策略以满足时间跨度不重叠约束。在 TrajAgent 表 1/表 2 中，S2TUL 在 `Foursquare` 与 `Brightkite` 上通过 DA + PO 联合优化取得了显著增益（最高 `+35.57%`）。

---

## 二、输入数据与数据增强方式

- **输入格式**：带用户身份标签（含少量未标注轨迹）的签到 POI 序列数据（`Foursquare`、`Brightkite`）。
- **数据增强（DA）**：TrajAgent 表 2 报告训练集签到增强结果。当前 Harness 尚无 S2TUL 增强执行入口。

---

## 三、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/S2TUL.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 合法枚举 | 参数含义与调参指导 |
|---|---|---|---|---|
| `temporal` | `int` | `5` | `[3, 4, 5, 6]` | 时间邻近构图阈值；两条轨迹时间差低于此阈值视为时间近邻。 |
| `spatio` | `int` | `500` | `[300, 400, 500, 600]` | 空间邻近构图阈值；两地点出行距离低于此阈值视为空间近邻。 |
| `hidden_size` | `int` | `32` | `[8, 16, 32, 64, 128]` | 序列与图编码器隐层维度；过小欠拟合，过大在小用户集上易过拟合。 |
| `lr` | `float` | `0.001` | `[0.0001, 0.001, 0.01]` | 优化器学习率，控制收敛速度与稳定性。 |
| `batch_size` | `int` | `64` | `[16, 32, 64, 128]` | 每次迭代的训练样本数。 |
| `dropout` | `float` | `0.1` | `[0.001, 0.01, 0.1, 0.15]` | Dropout 比例，用于正则化防止过拟合。 |

---

## 四、约束条件

1. 仅适用于签到轨迹（`checkin`）的轨迹用户关联（TUL）任务。
2. 调整 `spatio` / `temporal` 会改变轨迹关系图稠密度：阈值过大可能导致图过稠密引入噪声边，过小则图过稀疏失去半监督传播效果。
3. 评测指标 `Hit@5` / `Acc@5` 越高越好（`higher_is_better = true`）。
