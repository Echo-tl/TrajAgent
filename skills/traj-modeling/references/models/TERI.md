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

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `hidden_size` | `int` | `128` | 编码器隐层、傅里叶特征与时间编码维度，必须能被 num_heads 整除。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `num_heads` | `int` | `4` | 多头注意力头数，需整除 hidden_size。总宽度固定时，增加头数可并行建模更多关系，但每头维度变小。减少头数可保留更宽的单头表示，但关系分工可能减少。 |
| `num_layers` | `int` | `4` | 编码器与解码器层数。增加层数可组合更复杂的特征，但训练更慢，短预算下可能收敛不足。减少层数可降低开销，但可能遗漏高阶关系。 |
| `dropout` | `float` | `0.1` | Dropout 比例。提高丢弃率可能缓解过拟合，也可能削弱有效信号。降低丢弃率保留更多特征，但可能增加对训练样本的依赖。 |
| `lr` | `float` | `0.0003` | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `batch_size` | `int` | `128` | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `cl_weight` | `float` | `0.2` | 对比损失权重。提高权重可强化该目标的训练信号，但可能挤压其他目标。降低权重可缓解目标冲突，但该项监督可能不足。 |
| `ce_weight` | `float` | `1.0` | 位置恢复交叉熵权重。提高权重可强化该目标的训练信号，但可能挤压其他目标。降低权重可缓解目标冲突，但该项监督可能不足。 |
| `temperature` | `float` | `0.3` | 对比损失温度。较低温度突出高分项，但可能放大错误匹配。较高温度使权重更平缓，但可能削弱关键差异。 |
| `warm_up_epochs` | `int` | `10` | 仅用交叉熵预热的轮数。延长预热可能稳定初始分类，但会减少联合训练时间。缩短预热可更早利用对比信号，但初始表示可能不稳定。 |

---

## 五、约束条件

1. 转移图、网格划分必须只由训练集构建。
2. 官方评测基于网格单元 ID 的集合重合度，与 TrajBERT 的坐标 MAE 口径不同，跨模型比较前要统一指标。
3. 评测指标 `Recall` 越高越好（`higher_is_better = true`）。
