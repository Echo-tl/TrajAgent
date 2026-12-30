# 模型卡片：S2TUL

**本轮实验**　轨迹用户关联 · 主指标 `Acc@5` ↑，按完整轨迹计算真实用户进入前五的比例。

**建议分区单位**　保留用户类别的轨迹组。在每个用户类别内划分完整轨迹，评估用户须在训练集中有样本。固定用户标签映射，避免同一轨迹的片段跨组。

- **任务大类**：轨迹分类（`Trajectory_Classification`）
- **子任务**：轨迹用户关联（`Trajectory_User_Linkage`, TUL）
- **数据类别**：签到轨迹（`checkin`）｜推荐数据集：`Foursquare`、`Brightkite`
- **Baseline 角色**：POI 轨迹用户关联的**首选**模型（WSDM 2023，OpenAlex 引用 37）。备选为 [MainTUL](MainTUL.md)。官方仓库：[LIWEIDENG0830/S2TUL](https://github.com/LIWEIDENG0830/S2TUL)。
- **论文模式与接入候选**：TrajAgent 表 2 在 Foursquare、Brightkite 报告 `baseline` / `da` / `po` / `joint`。
- **评测指标**：TrajAgent 表 2 为 `Hit@5`，表 1 与旧 UniEnv 结果键为 `Acc@5`，均越高越好。
- **当前接入状态**　S2TUL-R 已接入 Harness，支持 Foursquare NYC 和 Brightkite 的 `baseline` / `po`。不需要预训练权重。

---

## 一、原论文模型语义描述

S2TUL（Semi-Supervised Trajectory-User Linking）是面向匿名签到轨迹用户身份识别的**半监督图学习框架**。它同时在轨迹内部序列和轨迹间关系两个层次建模：一方面编码单条轨迹的时空访问模式，另一方面基于重复访问性、空间邻近性（`spatio`）与时空邻近性（`temporal`）构建轨迹级关系图（Trajectory-level Graph），融合双层表示预测匿名轨迹所属用户；并引入贪心轨迹-用户重关联策略以满足时间跨度不重叠约束。在 TrajAgent 表 1/表 2 中，S2TUL 在 `Foursquare` 与 `Brightkite` 上通过 DA + PO 联合优化取得了显著增益（最高 `+35.57%`）。

---

## 二、输入数据与数据增强方式

- **输入格式**：带用户身份标签（含少量未标注轨迹）的签到 POI 序列数据（`Foursquare`、`Brightkite`）。
- **数据增强（DA）**：**模型不内置增强，也不强制需要**。TrajAgent 表 2 报告了训练集签到增强的收益，因此 `da` / `joint` 是可选实验。增强只作用于训练轨迹。轨迹图依赖轨迹间的时空邻近关系，增强后须重建轨迹关系图。当前 Harness 尚无 S2TUL 增强执行入口。

---

## 三、官方训练预算

| 项目 | 值 | 出处 |
|---|---|---|
| epochs | 200 | [config.py](https://github.com/LIWEIDENG0830/S2TUL/blob/HEAD/config.py) |
| 早停 | 无。每轮验证，验证集 Acc@1 刷新最高时保存最佳模型 | [batched_main.py](https://github.com/LIWEIDENG0830/S2TUL/blob/HEAD/batched_main.py) |
| batch size | 64（`batched_main`） | config.py |
| 优化器 / 学习率 | Adam，lr 1e-3，weight_decay 1e-4。注释说明 `batched_main` 应使用更小的学习率 | config.py、batched_main.py |
| 其他 | `hidden_size` 16、`dropout` 0.15、`alpha_t` 0.8、`tau` 1、`gamma` 0.9、`steps` 30、`m` 1（稀疏性实验比例） | config.py |
| 数据 | 仓库只带 Foursquare NYC（108 用户）。其他数据集因文件过大未上传 | [README](https://github.com/LIWEIDENG0830/S2TUL/blob/HEAD/README.md) |
| 硬件、训练耗时 | 未给出。论文训练时长未核实 | — |

不同模型变体对应不同入口脚本：`batched_main.py` 为 S2TUL-R，`batched_main_with_spatioinfo.py` 为 S2TUL-HRS，`batched_main_with_spatiotemporalinfo.py` 为 S2TUL-HRST。作者按数据集设置空间阈值 `spatio`：Foursquare 500、Brightkite 700、Gowalla 1500（单位米）。代码输出 ACC@1/5/10 以及 Macro-F、Macro-P、Macro-R。

---

## 四、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/S2TUL.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 作用、可能收益与风险 |
|---|---|---|---|
| `hidden_size` | `int` | `16` | 轨迹图与序列编码隐层维度。加宽可容纳更多特征，但增加计算量和过拟合风险。缩窄可节省资源，但可能限制复杂模式的表达。 |
| `lr` | `float` | `0.001` | 学习率。步长较大时可能更快降低损失，也可能越过较优解而震荡。较小步长有利于细调，但有限轮数内可能收敛不足。 |
| `batch_size` | `int` | `64` | 分类器分块大小，固定为 64。分块降低显存峰值，每轮累积完整训练图的梯度后更新一次。 |
| `weight_decay` | `float` | `0.0001` | Adam 权重衰减。增大可抑制过拟合，但可能削弱低频用户的信号。 |
| `dropout` | `float` | `0.15` | Dropout 比例。提高丢弃率可能缓解过拟合，也可能削弱有效信号。降低丢弃率保留更多特征，但可能增加对训练样本的依赖。 |

---

## 五、约束条件

1. 仅适用于签到轨迹（`checkin`）的轨迹用户关联（TUL）任务。
2. S2TUL-R 仅使用 POI 访问次数构图，时空变体的 `spatio` 和 `temporal` 不参与调参。
3. 评测指标 `Hit@5` / `Acc@5` 越高越好（`higher_is_better = true`）。

## 六、本地执行协议

基于 [官方 S2TUL-R](https://github.com/LIWEIDENG0830/S2TUL/tree/c933da7acb82fa97e1e8116ad0884ef01ca9e16f) 用 PyTorch 实现两层 GCN。训练仅使用训练图，评分时从训练节点向查询轨迹单向传播，查询之间不连边。全新 POI 没有训练邻居，仍计入评分。采用全图梯度更新，按内层 Acc@1 保存最佳轮次，按 Acc@5 比较配置。该归纳式评估与原论文全图传导和小批次更新协议不同。

输入为 `dataset/input_format/_splits_v2/input_format/{dataset}/S2TUL` 下的 train、val、test CSV。Foursquare 复用 GETNext 筛选数据，Brightkite 按训练集前 500 活跃用户、用户及 POI 频率至少 10、轨迹至少 2 点筛选。按 user_id 和 session_id 组合分组，poi_id 作为访问特征。运行 `python -m harness.s2tul_data --data-root DATA --dataset foursquare` 或替换为 brightkite 来生成冻结清单。只读取测试文件的校验摘要，训练与选参不使用测试内容。

`python cli.py run --data-root DATA --model S2TUL --dataset foursquare --mode po --save-weights`。抽样仅供流程测试，会将评估限制在抽样训练用户中。
