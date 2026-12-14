# 模型卡片：TERI

**本轮实验**　轨迹恢复 · 主指标 `Recall` ↑。

**建议分区单位**　轨迹序列组。先划分原始轨迹，再构造缺失点。同一轨迹的掩码版本归入同组，父策略与候选使用相同缺失位置。

- **任务大类**：轨迹恢复（`Trajectory_Recovery`）
- **子任务**：自由空间稀疏轨迹恢复（`Trajectory_Recovery`）
- **数据类别**：GPS 轨迹（`gps`），网格化表示｜推荐数据集：`Porto`、`Chengdu`（接入候选，官方数据为 T-Drive）
- **Baseline 角色**：GPS 轨迹恢复的补充模型（VLDB 2023，OpenAlex 引用 37），直接替代需要路网的 RNTrajRec。与 [TrajBERT](TrajBERT.md) 同属轨迹恢复。
- **论文模式与接入候选**：TrajAgent 论文未报告该模型，`baseline` / `po` 为接入候选。
- **评测指标**：`Recall`（越高越好）。代码选优依据为验证集 Recall，另输出 Precision、Recovery、Micro-Precision。
- **当前接入状态**：参考选型，尚未注册到当前 Harness。官方仓库：[yileccc/TERI](https://github.com/yileccc/TERI)。

---

## 一、原论文模型语义描述

TERI 不依赖路网，把恢复拆成“检测缺失点数量 + 插值补全”两个阶段。

- **检测阶段**：用可学习傅里叶特征编码不规则的时间与距离间隔，并用全局转移图增强短序列语义，预测每个已知点之后缺失了多少个点，并插入占位符。
- **恢复阶段**：用同一编码器，结合对比学习把占位符还原成具体位置。

---

## 二、输入数据与数据增强方式

- **输入格式**：位置被离散成网格单元 ID。训练文件 `traj_train.csv` 含完整轨迹，验证与测试文件含稀疏轨迹 `trips_sparse` 与缺失数 `num_labels`。另需全局转移图 `graph_A.csv` 和网格中心表 `grid2center_Beijing.pickle`。官方数据为 T-Drive，数据路径在代码里写死为 `../data/T-drive`。
- **是否需要数据增强**：**不需要外部增强**。训练样本由完整轨迹随机丢点自监督生成（`drop_num=[1,2,3,4]`、`drop_ratio=[0.2,…,0.6]`），对比学习视图由 `data_augmentation.py` 的 Crop、Mask 类产生，均已内置。再叠加外部增强会改变缺失分布，不建议。

---

## 三、官方训练预算

| 项目 | 恢复阶段 | 检测阶段 | 出处 |
|---|---|---|---|
| epochs | 150（预热 10 轮后加入对比损失） | 50 | [recovery_stage/train.py](https://github.com/yileccc/TERI/blob/HEAD/recovery_stage/train.py)、[detection_stage/train.py](https://github.com/yileccc/TERI/blob/HEAD/detection_stage/train.py) |
| batch size | 代码默认 4，README 命令用 128 | 128 | [README](https://github.com/yileccc/TERI/blob/HEAD/README.md) |
| 优化器 / lr | Adam / 3e-4 | 同左 | train.py |
| 早停 | 无 patience。验证集 Recall 刷新最佳时保存权重 | 同左 | train.py |
| 硬件、训练耗时 | 未公开。论文训练时长未核实 | — | — |

README 示例命令：`python train.py --batch_size=128 --num_epochs=150`。仓库提供两阶段已训练好的权重，可直接评估。

---

## 四、可调超参数与含义说明

| 参数名 | 类型 | 默认值 | 建议范围 | 含义与调参指导 |
|---|---|---|---|---|
| `hidden_size` | `int` | `128` | `[32, 512]` | 编码器隐层、傅里叶特征与时间编码维度。必须能被 `num_heads` 整除。 |
| `num_heads` | `int` | `4` | `[1, 16]` | 多头注意力头数。 |
| `num_layers` | `int` | `4` | `[1, 8]` | 编码器与解码器层数。 |
| `dropout` | `float` | `0.1` | `[0, 1)` | Dropout 比例。 |
| `lr` | `float` | `0.0003` | `(0, 0.01]` | Adam 学习率。 |
| `batch_size` | `int` | `128` | `[4, 256]` | 批大小。代码默认 4，README 示例 128，这里取 README 值。 |
| `cl_weight` | `float` | `0.2` | `[0, 1]` | 对比损失权重。 |
| `ce_weight` | `float` | `1.0` | `(0, 5]` | 位置恢复交叉熵权重。 |
| `temperature` | `float` | `0.3` | `(0, 1]` | 对比损失温度。 |
| `warm_up_epochs` | `int` | `10` | `[0, 50]` | 仅用交叉熵预热的轮数。 |

---

## 五、约束条件

1. 转移图、网格划分必须只由训练集构建。
2. 官方评测基于网格单元 ID 的集合重合度，与 TrajBERT 的坐标 MAE 口径不同，跨模型比较前要统一指标。
3. 评测指标 `Recall` 越高越好（`higher_is_better = true`）。
