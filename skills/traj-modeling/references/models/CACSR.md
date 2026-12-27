# 模型卡片：CACSR

**本轮实验**　轨迹表示 · 主指标 `Acc@5` ↑。

**建议分区单位**　下游任务样本组。按下游任务的原始样本分组，同源样本的增强视图随原样本划分。固定下游训练和评估样本。

- **任务大类**：轨迹表示（`Trajectory_Representation`）
- **子任务**：签到轨迹对比表征（`Trajectory_Representation`）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`、`Gowalla`
- **Baseline 角色**：POI 通用轨迹表征的**首选**模型（AAAI 2023，OpenAlex 引用 25）。GPS 方向对应 [MMTEC](MMTEC.md)。官方仓库：[LetianGong/CACSR](https://github.com/LetianGong/CACSR)。
- **论文模式与接入候选**：TrajAgent 表 1 在 Foursquare 报告 `baseline` / `da` / `po` / `joint`。Gowalla 为待验证候选。
- **评测指标**：`Acc@5`（下游预测/TUL 表征评测准确率，越高越好）
- **当前接入状态**：已接入当前 Harness（`cacsr` 后端：`UniEnv/model_lib/CACSR/model.py`、`harness/cacsr_data.py`、`harness/cacsr_train.py`，支持 `foursquare` 与 `gowalla` 及 `baseline`/`da`/`po`/`joint` 四模式）。原仓库脚本：`UniEnv/base_model/CACSR.sh`、`UniEnv/param_optimize/base_model/CACSR.sh`。

---

## 一、原论文模型语义描述

CACSR（Contrastive Pre-training for Check-in Sequence Representation）是面向**签到轨迹序列的对比预训练表征学习模型**。它使用多层双向 LSTM（Bi-LSTM）融合位置、时间与用户特征编码签到轨迹，并通过对比学习构造上下文感知的正负样本对，使学到的轨迹向量同时保留细粒度时空转移语义与用户移动偏好。所生成的通用轨迹表征可直接赋能下游下一地点预测（CACSR-LP）与轨迹用户关联（CACSR-TUL），在 TrajAgent 表 1 中通过 DA + PO 联合优化取得了 `+12%` 的性能提升。

---

## 二、输入数据与数据增强方式

- **输入格式**：包含用户 ID、POI ID、时间戳及经纬度的签到序列（`Foursquare`、`Gowalla`）。
- **数据增强（DA）**：**模型内置隐空间对抗扰动，不强制需要外部增强**。配置项 `adv_eps > 0` 时，在嵌入空间施加高斯噪声与对抗扰动生成对比正/难负样本视图，不手工删改原始轨迹。TrajAgent 表 1 报告了 Foursquare 上外部签到增强的收益，当前 `CACSRBackend` 已原生接入论文 10 项签到 DA 算子（`da` / `joint` 模式），严格仅作用于训练集 CSV 且复用基线原始训练词表（`<MASK_POI>` 独立占位），确保无验证/测试泄漏。
- **官方数据**：Gowalla、Foursquare NYC、Foursquare 雅加达（JKT）。预处理要求历史时间不超过 120 天，过滤少于 10 条记录的用户和少于 10 次访问的地点。

---

## 三、官方训练预算

以下为 NYC 位置预测配置 `config/CACSR_nyc_LP.conf`，其他数据集和 TUL 任务另有配置文件。

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 最多 100 | [config/CACSR_nyc_LP.conf](https://github.com/LetianGong/CACSR/blob/HEAD/config/CACSR_nyc_LP.conf) |
| 早停 | 有，`patience` 为 10 | 同上、[train_CACSR.py](https://github.com/LetianGong/CACSR/blob/HEAD/train_CACSR.py) |
| batch size | 4（`train_batch`、`val_batch`、`test_batch`、`batch_size` 均为 4） | conf |
| 优化器 / 学习率 | Adam（`amsgrad=True`），lr 1e-3，`regularization` 1e-5 | conf、train_CACSR.py |
| 模型默认 | `loc_emb_size` 256、`tim_emb_size` 256、`user_emb_size` 1024、`hidden_size` 512、`num_layers` 3、`dropout_rate_1/2` 0.5、`tau` 4、`self_weight` 0.05、`rnn_type` BiLSTM | conf |
| 硬件、训练耗时 | 未给出。论文训练时长未核实 | — |

注意：本地 `UniEnv/etc/model_config/CACSR.json` 的默认值（`user_emb_size` 256、`hidden_size` 128、`lr` 0.0004、`batch_size` 32）与官方 NYC 配置（1024、512、4）不同。复现论文数字以官方配置为准，下方表格沿用本地配置，以便与 Harness 对齐。

---

## 四、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/CACSR.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `loc_emb_size` | `int` | `256` | 位置特征嵌入维度。加宽可能更容易区分相似对象，但存储开销更高，稀疏样本也更难充分训练。缩窄可减少参数，但可能混淆相近对象。 |
| `tim_emb_size` | `int` | `256` | 时间特征嵌入维度。较宽表示可容纳多种周期模式，也可能拟合偶然的时间波动。较窄表示可降低开销，但可能丢失细粒度时间差异。 |
| `user_emb_size` | `int` | `256` | 用户特征嵌入维度。增加维度可能区分更细的个人偏好，也更容易记住少量历史记录。减少维度可缓解稀疏用户的过拟合，但可能弱化个体差异。 |
| `num_layers` | `int` | `3` | Bi-LSTM 编码器层数。增加层数可组合更复杂的特征，但训练更慢，短预算下可能收敛不足。减少层数可降低开销，但可能遗漏高阶关系。 |
| `hidden_size` | `int` | `128` | 对比学习序列编码器隐层维度。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `dropout_rate` | `float` | `0.5` | Bi-LSTM 输入与输出投影的 Dropout 比例。提高丢弃率可缓解稀疏 POI 过拟合，过高会削弱序列转移信号。 |
| `lr` | `float` | `0.0004` | Adam（amsgrad）初始学习率。步长较大可能加快前期收敛但也易震荡，较小步长利于精调。 |
| `batch_size` | `int` | `32` | 训练批大小（同时决定批内对比负样本规模）。较大批次吞吐更高且对比负样本更丰富，较小批次每轮更新步数更多。 |
| `self_weight` | `float` | `0.05` | 隐空间对比学习损失权重。提高权重强化表征对齐与泛化，过高可能挤压下游下一地点预测监督信号。 |
| `tau` | `float` | `4.0` | 对比学习 InfoNCE 温度系数。较低温度放大难负样本区分度但对噪声更敏感，较高温度使相似度分布更平缓。 |
| `adv_eps` | `float` | `0.5` | 隐空间对抗扰动幅度（设为 0 时仅保留高斯正样本扰动）。适度扰动提升表征鲁棒性，过大可能破坏语义一致性。 |

---

## 五、约束条件

1. 适用于 `checkin` 签到轨迹通用表征学习；若目标是 GPS 连续轨迹相似度检索表征，应选用 `TrajCL`。
2. 对比学习预训练与下游评测均须严格在训练集内部执行增强，避免验证/测试集泄漏。
3. 评测指标 `Acc@5` 越高越好（`higher_is_better = true`）。
