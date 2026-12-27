# TrajRSI 训练集增强

## 何时运行 DA

在 `joint` 下，默认按基线 → DA → PO 运行。若策略指定 `da_enabled=false`，则跳过 DA，不注册增强工具，记录空的 `da_operators`。显式 `da` 模式与关闭增强的策略冲突时会报错。

用 `training_profile` 判断适合试验的操作。例如会话较短时先检查裁剪后的有效长度，重复访问率高时关注替换是否破坏用户偏好。重复访问率按同一用户此前已访问过该 POI 的签到次数占总签到次数计算。时间和距离只统计训练会话内相邻签到。

外层 LLM 至少需要当前策略在两个不同分区的有效验证反馈才能提议切换。开启时看 DA，关闭时看 PO。同一分区的多个种子只算一个分区。切换与其他参数修改分开评估，按配对验证收益、成本和失败情况决定是否采纳。

## 默认的十个签到算子

DeepMove / Foursquare NewYork 的 `da` 和 `joint` 默认开放下列十种操作。CLI 和评测套件均在 `da_operators` 中记录实际白名单。十项名称来自项目中 `UniEnv/etc/settings.py` 的 `AUG_LIST`，操作按当前 DeepMove 接口适配。

| 算子 | 当前实现 |
|---|---|
| `Ti-crop` | 按相邻时间间隔的离散程度截取一个固定长度的连续子序列 |
| `Ti-insert_unvisited` | 从全局训练池中排除该用户训练历史里的 POI，再随机插入 |
| `Ti-insert_memorybased` | 按训练会话的共现频次选 POI 后插入 |
| `Ti-insert_random` | 从全局训练 POI 池中随机插入 |
| `Ti-replace_unvisited` | 从全局训练池中排除该用户训练历史里的 POI，再随机替换 |
| `Ti-replace_memorybased` | 按训练会话的共现频次选 POI 后替换 |
| `Ti-replace_random` | 从全局训练 POI 池中随机替换 |
| `Ti-mask` | 用独立嵌入 ID 遮蔽训练输入的 POI，保留真实地点作为标签 |
| `Ti-reorder` | 按时间跨度选择窗口并重排 POI，保留各位置原时间戳 |
| `subset-split` | 按丢弃概率生成训练子序列。每个子序列沿用原会话之前的历史，原始会话继续参与训练 |

`length` 为 3–100 的整数，默认 3。`ratio` 范围 0.05–0.5，默认 0.2。`time_sort` 可用 `minimum` 和 `maximum`，默认 `minimum`。三种插入使用相邻时间戳的中点，取整到秒。`subset-split` 以 `ratio` 为逐点丢弃概率，每个会话默认生成 2 个子序列，`subset_split_n_times` 可设为 1–5。随机选择绑定运行种子，增强只作用于训练会话。 参数校验 `harness/schemas.py` · 增强实现 `harness/libcity_data.py`

每次 Harness DA 试验从十项中选一个算子，实验预算决定提案次数。TrajAgent §2.4.2 将十项定义为签到增强的固定候选集，并允许在一次提案里组合算子。 [TrajAgent §2.4.2](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=6)

```json
{"operator":"Ti-insert_random","ratio":0.15,"time_sort":"minimum"}
```

## 历史五算子对照

复跑五算子口径时，传入 `--policy eval_harness/policies/da-legacy5-v1.json`。该白名单包含 `Ti-crop`、`Ti-delete`、`Ti-reorder`、`Ti-replace`、`Ti-insert`。旧 `Ti-delete` 按时间间隔删点并保留最短会话长度，旧 `Ti-insert` 沿用插入位置前一点的时间戳。

## 其他模型参考

### 路网增强和其他模型边界

- TrajAgent 论文的几何感知流程先对轨迹降采样，再在路网约束下注入定位扰动，校验时间一致性后与训练数据合并。GraphMM / Tencent 的论文表 1 有 DA 和 JO 结果。当前 Harness 尚无这个后端与算子族。 [TrajAgent §2.4.2 与表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=6)
- CACSR 已原生接入上述 10 项签到 DA 算子（`harness/cacsr_data.py:augment_checkin_csv` 与 `CACSRBackend.augment`），支持 `da` / `joint` 模式；增强仅作用于 `train.csv` 并固定原始训练词表（含独立 `<MASK_POI>` 占位），同时内置隐空间对抗扰动（`adv_eps`）。GETNext、S2TUL 的论文签到增强仍属参考组合。ActSTD 的旧脚本有增强开关，其当前目录模式是接入候选。为 GETNext 构建转移图时，先切分再用训练数据构图。
- VOLUNTEER（活动轨迹生成）与 MMTEC（双视角自监督表征）均不建议且未开放外部 DA：VOLUNTEER 需忠实拟合真实活动分布，外部增删改会直接扭曲分布并抬高 JSD；MMTEC 以离散路段序列与连续轨迹流形天然双视角替代人工增强。
- DeepTTE、TrajBERT、GM-VSAE 的目录默认提供基线和 PO 候选。TrajAgent 表 7 还报告了 GPS 上的 JO 结果。当前签到算子无对应的 GPS 训练入口。TrajBERT 掩码构造属于模型输入与监督。
- TrajCL 使用模型内部对比视图。DSTPP 输入为时空事件序列。LIMP 的 PRO 对提示与示例迭代。三者均无当前 Harness 外部签到增强路由。
