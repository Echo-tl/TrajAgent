# 模型卡片：VOLUNTEER

**本轮实验**　轨迹生成 · 主指标 `JSD` ↓。对真实与生成的活动分布使用相同的分箱和归一化规则。

**建议分区单位**　轨迹或事件序列组。按原始序列分组，保留事件顺序，同一序列的重叠窗口归入同组。

- **任务大类**：轨迹生成（`Trajectory_Generation`）
- **子任务**：人类活动轨迹生成（`Trajectory_Generation`）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`（官方 NYC、TKY）
- **Baseline 角色**：POI 人类活动轨迹生成的**首选**模型（KDD 2023，清华 FIB Lab，OpenAlex 引用 97）。GPS 方向对应 [TrajGPT](TrajGPT.md)。
- **论文模式与接入候选**：TrajAgent 论文未报告该模型，`baseline` / `po` 为接入候选。
- **评测指标**：`JSD`（越低越好）。官方仓库不含评测脚本，论文指标未核实，接入口径建议沿用 JSD。
- **当前接入状态**：已接入当前 Harness（`volunteer` 后端：`UniEnv/model_lib/VOLUNTEER/model.py`、`harness/volunteer_data.py`、`harness/volunteer_train.py`，使用 `foursquare/NYC` 和独立的 `foursquare_VOLUNTEER.json`。保留原 train/val/test，验证用户按种子 42 分成 3907/2605。单次 run 可用 `--sample-users 1000` 固定抽取完整用户历史，evolve 默认固定抽取 1000 名训练用户，可用 --sample-users 修改。终测沿用同一批用户，仅对其封存会话评分。部署时将仓库 _splits_v2 下该清单复制到数据 input_format/_splits_v2 目录）。官方仓库：[tsinghua-fib-lab/VOLUNTEER](https://github.com/tsinghua-fib-lab/VOLUNTEER)。

---

## 一、原论文模型语义描述

VOLUNTEER 采用“用户级 VAE + 轨迹级 VAE”的双层变分架构。

- 上层 User VAE 从群体视角学出用户画像，例如居住地、工作地分布。
- 下层 Trajectory VAE 结合用户特征，用时间点过程（TPP）把每次移动拆成“出行耗时”和“地点停留时长”分别建模采样。

据此可以合成真实连贯的个人活动轨迹。

---

## 二、输入数据与数据增强方式

- **输入格式**：`data_prepare.py` 的 `MYDATA` 按 `--data_type` 读取，支持 `MME`、`ISP`、`GeoLife`、`FourSquare_NYC`、`FourSquare_TKY`。其中 `MME`、`ISP` 为运营商数据，仓库未公开。按用户划分，`trainsize=0.6`，验证占 0.1，其余 0.3 测试。
- **生成方式**：训练后按 `generate_day`（默认 30）天逐日采样，结果保存为 `original.npy`、`stay.npy`、`generated.npy`。
- **是否需要数据增强**：**不需要，也不建议**。生成模型的目标是拟合真实分布，对训练轨迹做裁剪、替换或插入会扭曲停留与出行分布，直接抬高 JSD。仓库没有内置增强。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 30，无早停 | [main.py](https://github.com/tsinghua-fib-lab/VOLUNTEER/blob/HEAD/main.py) |
| batch size | **1**（`batchsize` 默认值，逐用户训练，单轮较慢） | main.py |
| 优化器 / 学习率 | `learning_rate` 1e-5，`L2` 1e-5，`StepLR`（`step_size` 20、`gamma` 0.5） | main.py |
| 随机种子 | 15 | main.py |
| 硬件、训练耗时 | README 仅一行说明，论文训练时长未核实 | — |

---

## 四、可调超参数与含义说明

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `loc_emb_size` | `int` | `256` | 地点嵌入维度。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `tim_emb_size` | `int` | `256` | 时间嵌入维度。较宽表示可容纳多种周期模式，也可能拟合偶然的时间波动。较窄表示可降低开销，但可能丢失细粒度时间差异。 |
| `usr_emb_size` | `int` | `128` | 用户嵌入维度。增加维度可能区分更细的个人偏好，也更容易记住少量历史记录。减少维度可缓解稀疏用户的过拟合，但可能弱化个体差异。 |
| `d_model` | `int` | `64` | 内部注意力维度。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `encoder_rnn_hidden_size` | `int` | `512` | 编码 RNN 隐层维度。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `decoder_rnn_hidden_size` | `int` | `512` | 解码 RNN 隐层维度。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `latent_size` | `int` | `512` | VAE 隐变量维度。增大维度可能保留更多潜在因素，也可能编码样本噪声。减小维度加强压缩，但可能损失重建细节。 |
| `dropout` | `float` | `0.35` | Dropout 比例。提高丢弃率可能缓解过拟合，也可能削弱有效信号。降低丢弃率保留更多特征，但可能增加对训练样本的依赖。 |
| `poi_weight` | `float` | `0.1` | POI 相关损失权重。提高权重可强化该目标的训练信号，但可能挤压其他目标。降低权重可缓解目标冲突，但该项监督可能不足。 |
| `learning_rate` | `float` | `0.00015` | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `L2` | `float` | `0.00001` | L2 正则化系数。加大衰减可限制权重增长，也可能压低有效特征的贡献。减小衰减放宽拟合空间，但可能加重过拟合。 |
| `gamma` | `float` | `0.5` | 本地 Harness 每 5 轮将学习率乘以 gamma，第 6 轮首次使用衰减值。实际学习率记录在 split_info.json 的 learning_rates 中。系数较小时学习率衰减较快，可减少后期震荡，但可能过早停滞。系数较大时保留较大步长，但后期精调可能受限。 |
| `batchsize` | `int` | `32` | 每步训练批大小（本地默认 32，官方为 1）。较大批次可降低梯度噪声，但占用更多显存且每轮更新较少。较小批次可增加更新次数，但波动可能更大。 |

注意：本地 `UniEnv/etc/model_config/VOLUNTEER.json` 默认 `batchsize=32`、`learning_rate=0.00015`（官方 `main.py` 为逐用户 `batchsize=1`、`learning_rate=1e-5`），作为较保守的 PO 起点，PO 仍允许在合法范围内搜索。`epoches` 默认由预算表控制，不放入 PO 白名单。

---

## 五、约束条件

1. 官方代码对 `DoubleTensor` 设为默认类型，显存占用较大，接入时注意。
2. `--fourier`、`--poi_ban`、`--poi_emb_ban`、`--pos_emb_ban`、`--feedback_ban` 是消融开关，基线实验保持默认关闭。
3. 官方未提供 Foursquare 以外数据集的预处理脚本，接入前须自备并核对字段。
4. 生成质量指标 `JSD` 越低越好（`higher_is_better = false`）。
