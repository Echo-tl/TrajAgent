# 模型卡片：TrajGAT

**本轮实验**　轨迹检索 · 主指标 `HR@10` ↑。

**建议分区单位**　查询轨迹组。按查询轨迹 ID 分组。固定候选库、相关性标注和自匹配排除规则，封存终测查询及其标注。

- **任务大类**：轨迹检索（`Trajectory_Retrieval`）
- **子任务**：长轨迹相似度检索（`Trajectory_Retrieval`）
- **数据类别**：GPS 轨迹（`gps`）｜推荐数据集：`Porto`（官方）、`Chengdu`（接入候选）
- **Baseline 角色**：轨迹检索的备选模型（KDD 2022，OpenAlex 引用 145）。飞书基线表标注为 POI 轨迹检索，并给出“最简方案：用 CACSR 表征直接 Top-K 检索”。官方实现使用 Porto GPS 坐标，不是签到数据。首选为 [TrajCL](TrajCL.md)。
- **论文模式与接入候选**：TrajAgent 论文未报告该模型，`baseline` / `po` 为接入候选。
- **评测指标**：`HR@10`（越高越好）。代码另输出 HR@50、R10@50，并以验证集 HR@10 选最佳轮次。
- **当前接入状态**：参考选型，尚未注册到当前 Harness。官方仓库：[HuHaonan-CHN/TrajGAT](https://github.com/HuHaonan-CHN/TrajGAT)。

---

## 一、原论文模型语义描述

TrajGAT 用四叉树按轨迹密度把地图切分成大小不一的层级区域，并与轨迹点连成层级图。图注意力网络只沿图的连边聚合信息，而不是做全局点对点注意力，因此能省显存地捕获长轨迹的长程依赖。最后把轨迹压成向量，使向量距离直接逼近真实轨迹距离（Hausdorff、DTW 等）。

---

## 二、输入数据与数据增强方式

- **输入格式**：`data/trajs_10000.pkl`，是轨迹列表，每条是 `(lon, lat)` 坐标元组列表。另需预先算好的距离矩阵 `data/dis_matrix_10000x10000.pkl`。`utils/build_qtree.py` 负责构建四叉树，`utils/pre_embedding/` 里用 node2vec 预训练节点嵌入。
- **监督信号**：由启发式距离（`dis_type: Hausdorff`）提供，属于“度量监督”，不是自监督对比。
- **是否需要数据增强**：**不需要，也不能随意做**。训练依赖训练集轨迹两两之间的真实距离矩阵，增强出的新轨迹没有对应的距离标签，除非重算整个矩阵。仓库没有内置增强。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 100 | [model_config.yaml](https://github.com/HuHaonan-CHN/TrajGAT/blob/HEAD/model_config.yaml) |
| 数据划分 | 10000 条 Porto 长轨迹：0 到 6000 训练，6000 到 10000 验证 | model_config.yaml |
| batch size | 训练 2、评估 200 | model_config.yaml |
| 优化器 / 学习率 | Adam，`init_lr` 0.001，weight_decay 0。配置里有 `lr_reduce_factor`、`lr_schedule_patience`，但代码中 `scheduler.step` 被注释，实际不生效 | [exp_GraphTransformer.py](https://github.com/HuHaonan-CHN/TrajGAT/blob/HEAD/exp/exp_GraphTransformer.py) |
| 损失 | 加权排序损失，`sample_num` 20，`alpha` 16 | exp_GraphTransformer.py |
| 选优 | 验证集 HR@10 最高的轮次保存权重 | exp_GraphTransformer.py |
| 硬件、训练耗时 | 代码会打印每轮耗时，但 README 与论文代码均未给出具体时长。论文训练时长未核实 | — |

运行：`python main.py --config=model_config.yaml --gpu=0`。

---

## 四、可调超参数与含义说明

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `d_model` | `int` | `32` | 图 Transformer 隐层与输出向量维度，必须能被 num_head 整除。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `num_head` | `int` | `8` | 注意力头数。总宽度固定时，增加头数可并行建模更多关系，但每头维度变小。减少头数可保留更宽的单头表示，但关系分工可能减少。 |
| `num_encoder_layers` | `int` | `3` | 编码层数。增加层数可组合更复杂的特征，但训练更慢，短预算下可能收敛不足。减少层数可降低开销，但可能遗漏高阶关系。 |
| `encoder_dropout` | `float` | `0.01` | 编码器 Dropout 比例。提高丢弃率可能缓解过拟合，也可能削弱有效信号。降低丢弃率保留更多特征，但可能增加对训练样本的依赖。 |
| `d_lap_pos` | `int` | `8` | 拉普拉斯位置编码维度。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `max_nodes` | `int` | `50` | 四叉树叶子节点最大轨迹点数。提高叶节点容量可减少分裂，但空间区分可能变粗。降低容量可细分密集区域，但树结构和查询开销可能增加。 |
| `max_depth` | `int` | `50` | 四叉树最大深度。增加深度可能细分相邻位置，但会增加稀疏节点和存储开销。降低深度使树更紧凑，但可能合并不同区域。 |
| `sample_num` | `int` | `20` | 排序损失每个锚点的采样数。增加采样可覆盖更多比较对象，但计算量和遇到噪声样本的机会也会增加。减少采样更省资源，但比较信号可能不足。 |
| `alpha` | `float` | `16` | 排序损失中距离到相似度的缩放系数。调整尺度可突出特定距离范围内的排序差异，但也可能让其他距离段的相似度过于接近。 |
| `init_lr` | `float` | `0.001` | 初始学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `train_batch_size` | `int` | `2` | 训练批大小。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |

`epoch` 默认 100，属于预算项。

---

## 五、约束条件

1. 四叉树与距离矩阵只能用训练集轨迹构建，验证集距离只在评估时计算。
2. 数据集坐标范围（`x_range`、`y_range`）与标准化统计量（`data_features`）写在配置里，换城市必须重新计算。
3. 评测指标 `HR@10` 越高越好（`higher_is_better = true`）。
