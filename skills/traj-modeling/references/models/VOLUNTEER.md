# 模型卡片：VOLUNTEER

**本轮实验**　轨迹生成 · 主指标 `JSD` ↓。对真实与生成的活动分布使用相同的分箱和归一化规则。

**建议分区单位**　轨迹或事件序列组。按原始序列分组，保留事件顺序，同一序列的重叠窗口归入同组。

- **任务大类**：轨迹生成（`Trajectory_Generation`）
- **子任务**：人类活动轨迹生成（`Trajectory_Generation`）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`（官方 NYC、TKY）
- **Baseline 角色**：POI 人类活动轨迹生成的**首选**模型（KDD 2023，清华 FIB Lab，OpenAlex 引用 97）。GPS 方向对应 [TrajGPT](TrajGPT.md)。
- **论文模式与接入候选**：TrajAgent 论文未报告该模型，`baseline` / `po` 为接入候选。
- **评测指标**：`JSD`（越低越好）。官方仓库不含评测脚本，论文指标未核实，接入口径建议沿用 JSD。
- **当前接入状态**：参考选型，尚未注册到当前 Harness。官方仓库：[tsinghua-fib-lab/VOLUNTEER](https://github.com/tsinghua-fib-lab/VOLUNTEER)。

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

| 参数名 | 类型 | 默认值 | 建议范围 | 含义与调参指导 |
|---|---|---|---|---|
| `loc_emb_size` | `int` | `256` | `[32, 512]` | 地点嵌入维度。 |
| `tim_emb_size` | `int` | `256` | `[32, 512]` | 时间嵌入维度。 |
| `usr_emb_size` | `int` | `128` | `[16, 512]` | 用户嵌入维度。 |
| `d_model` | `int` | `64` | `[16, 256]` | 内部注意力维度。 |
| `encoder_rnn_hidden_size` | `int` | `512` | `[64, 1024]` | 编码 RNN 隐层。 |
| `decoder_rnn_hidden_size` | `int` | `512` | `[64, 1024]` | 解码 RNN 隐层。 |
| `latent_size` | `int` | `512` | `[32, 1024]` | VAE 隐变量维度。 |
| `dropout` | `float` | `0.2` | `[0, 1)` | Dropout 比例。 |
| `poi_weight` | `float` | `0.1` | `[0, 1]` | POI 相关损失权重。 |
| `learning_rate` | `float` | `0.00001` | `(0, 0.01]` | 初始学习率，官方默认偏小。 |
| `L2` | `float` | `0.00001` | `[0, 0.1]` | 权重衰减。 |
| `gamma` | `float` | `0.5` | `(0, 1]` | `StepLR` 衰减系数。 |
| `batchsize` | `int` | `1` | `[1, 64]` | 批大小，官方为 1。 |

`epoches` 默认 30，属于预算项，不放入 PO 白名单。

---

## 五、约束条件

1. 官方代码对 `DoubleTensor` 设为默认类型，显存占用较大，接入时注意。
2. `--fourier`、`--poi_ban`、`--poi_emb_ban`、`--pos_emb_ban`、`--feedback_ban` 是消融开关，基线实验保持默认关闭。
3. 官方未提供 Foursquare 以外数据集的预处理脚本，接入前须自备并核对字段。
4. 生成质量指标 `JSD` 越低越好（`higher_is_better = false`）。
