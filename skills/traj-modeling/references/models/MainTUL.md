# 模型卡片：MainTUL

**本轮实验**　轨迹用户关联 · 主指标 `Acc@5` ↑。

**建议分区单位**　保留用户类别的轨迹组。在每个用户类别内划分完整轨迹，评估用户须在训练集中有样本。固定用户标签映射，避免同一轨迹的片段跨组。

- **任务大类**：轨迹分类（`Trajectory_Classification`）
- **子任务**：轨迹用户关联（`Trajectory_User_Linkage`, TUL）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`、`Brightkite`（接入候选，官方数据为 Foursquare 与 Weeplaces）
- **Baseline 角色**：POI 轨迹用户关联的备选模型（IJCAI 2022，OpenAlex 引用 59）。首选为 [S2TUL](S2TUL.md)。
- **论文模式与接入候选**：TrajAgent 论文未单独报告该模型，`baseline` / `po` 为接入候选。模型已内置长期历史增强，不再叠加外部 `da`。
- **评测指标**：`Acc@5`（越高越好）。代码另输出 Acc@1。
- **当前接入状态**：参考选型，尚未注册到当前 Harness。仓库已有旧脚本 `UniEnv/base_model/MainTUL.sh`。官方仓库：[Onedean/MainTUL](https://github.com/Onedean/MainTUL)。

---

## 一、原论文模型语义描述

签到轨迹通常很短、很稀疏。MainTUL 用两条支路缓解这一问题：

- RNN 支路编码当前短轨迹的局部跳转。
- 时间感知 Transformer 支路编码增强后的长期历史轨迹。

两条支路在训练时互相蒸馏，对齐表征，因此在只有稀疏短轨迹时也能识别归属用户。

---

## 二、输入数据与数据增强方式

- **输入格式**：CSV，列为 `user, traj, time, category`，其中 `traj`、`time`、`category` 是列表字符串。`preprocess.py` 对每个用户按时间顺序取前 80% 作训练、后 20% 作测试，并从训练集再留 20% 作验证。
- **数据**：仓库提供预处理好的完整版与采样小样本版（`foursquare_mini` 等）。
- **是否需要数据增强**：**不需要额外增强，且不建议叠加**。模型已内置“长期历史增强”：`long_term_num`（默认 8）指定向前拼接多少天的历史轨迹作为长期输入。再对训练序列做外部增强会改变这条长期历史，建议保持关闭，仅调 `long_term_num`。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 30 | [project/main.py](https://github.com/Onedean/MainTUL/blob/HEAD/project/main.py) |
| 早停 | 有，patience 为 3，按验证损失 | main.py、论文 |
| batch size | 512 | main.py |
| 优化器 / 学习率 | Adam，lr 1e-3；`StepLR` 每 5 轮乘 0.9 | main.py |
| 数据划分 | 每用户前 80% 训练、后 20% 测试，训练集内再取 20% 验证 | [论文](https://arxiv.org/abs/2205.03773)、preprocess.py |
| 论文设置 | 嵌入维度 512，蒸馏权重 λ=10，时间间隔 τ=24 小时 | 论文实验节 |
| 硬件、训练耗时 | README 与论文均未给出。训练时长未核实 | — |
| 依赖 | Python 3.9、torch 1.10.1 | [README](https://github.com/Onedean/MainTUL/blob/HEAD/README.md) |

---

## 四、可调超参数与含义说明

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `embed_size` | `int` | `512` | 签到嵌入与编码器维度，必须能被 num_heads 整除。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `num_heads` | `int` | `8` | Transformer 注意力头数。总宽度固定时，增加头数可并行建模更多关系，但每头维度变小。减少头数可保留更宽的单头表示，但关系分工可能减少。 |
| `num_layers` | `int` | `3` | Transformer 编码层数。增加层数可组合更复杂的特征，但训练更慢，短预算下可能收敛不足。减少层数可降低开销，但可能遗漏高阶关系。 |
| `lr` | `float` | `0.001` | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `batch_size` | `int` | `512` | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |
| `temperature` | `float` | `10` | 互蒸馏温度。较低温度突出高分项，但可能放大错误匹配。较高温度使权重更平缓，但可能削弱关键差异。 |
| `lambda_parm` | `float` | `10` | 蒸馏损失权重。提高权重可强化该目标的训练信号，但可能挤压其他目标。降低权重可缓解目标冲突，但该项监督可能不足。 |
| `long_term_num` | `int` | `8` | 长期历史增强覆盖的天数。扩大窗口可能捕获较远的依赖，也可能引入无关上下文。缩小窗口可聚焦邻近信息，但可能遗漏长程规律。 |
| `epochs` | `int` | `30` | 训练轮数上限。 |

---

## 五、约束条件

1. 本地 `UniEnv/etc/model_config/MainTUL.json` 使用的默认值（batch 32、embed 32）与官方仓库不同。本卡片采用官方值，接入时以后者为准并核对。
2. 切分必须在用户内部按时间顺序，不得打乱，否则未来签到会泄漏。
3. 评测指标 `Acc@5` 越高越好（`higher_is_better = true`）。
