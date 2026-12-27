# TrajRSI 实验数据

## 历史套件 Foursquare NewYork（暂不参与选型）

历史主实验和纯 PO 对照使用 Foursquare NewYork 的格式化签到 CSV。配置新实验时核对[实验套件](experiments.md)的 `data_sha256`、用户分区和种子。复核已有结果时读取该次运行记录的数据口径。

运行前需自备数据，或先按项目 README 的 “Data Format” 一节放置原始 Foursquare 文件，再用项目的数据格式化流程生成。固定套件要求文件的 `data_sha256` 与配置一致。

CLI 可通过 `--formatted-input` 读取现成 CSV。用数据根目录时，纽约数据的默认路径为 `dataset/input_format/target/target_foursquare_NewYork.csv`。

标准字段按顺序为 `city, user, time, venue_id, utc_time, lon, lat, venue_cat_name`。`time` 是 UTC 偏移分钟数，`utc_time` 使用如 `Tue Apr 03 18:00:06 +0000 2012` 的格式，经纬度为有限数值。入口编码和表头别名见项目 `harness/libcity_data.py` 的 `stage_formatted_csv`。

## 按需查阅的数据参考

下表的类别和数据集用于核对输入、追溯数据来源和评估跨任务扩展。TrajRSI 实验的规模从选定套件与报告读取。

### 数据类别

| 类别 | 识别字段 | 选型用途 |
|---|---|---|
| `checkin` | 用户、地点或 POI ID、时间戳。部分版本另有经纬度、地点类别 | 下一地点预测、用户关联、活动轨迹生成、签到序列表征 |
| `checkin_annotated` | 签到字段及人工意图标签。核对标签词表和标注覆盖 | 出行意图识别 |
| `gps` | 时间顺序的经纬度点、轨迹 ID 或车辆 ID。行程时间估计需要可靠耗时标签 | 出行时间估计、稀疏轨迹恢复、异常检测、相似检索 |
| `map` | GPS 观测和路网节点、路段、连通拓扑。监督匹配另需参考路段序列 | 路网匹配 |
| `time_series` | 按时间排序的事件时间和空间位置，可带事件类型或强度 | 时空事件点过程生成 |

### 八个目录数据集

论文子集和原始发布规模使用各自的统计口径。执行前记录实际文件、城市、预处理版本及划分。

| 目录 ID | 类别 | 字段与版本 | 已知规模 |
|---|---|---|---|
| `foursquare` | `checkin` | 用户、POI、UTC 时间和偏移。POI 表可补经纬度及类别。目录城市示例为 `NewYork`、`Tokyo` | TrajAgent 附录所述纽约数据为 227,428 次签到。表 5 实验子集为 463 用户、19,870 个 POI、10,632 条轨迹。 [TrajAgent 附录 A.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=15) |
| `brightkite` | `checkin` | 用户、时间、纬度、经度、地点 ID。原始签到表缺少 POI 类别 | 原始 4,491,143 次签到、58,228 用户。表 5 子集为 272 用户、50,061 个 POI、22,208 条轨迹。 [TrajAgent 表 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=16) |
| `gowalla` | `checkin` | 用户、时间、纬度、经度、地点 ID。原始签到表缺少 POI 类别 | 原始 6,442,890 次签到。随附社交网络的 196,591 是用户节点数。 [Stanford SNAP](https://snap.stanford.edu/data/loc-gowalla.html) |
| `beijing` | `checkin_annotated` | 北京社交签到及部分样本的人工意图标签。选型时核对真实标签文件 | 论文表 5 报告 1,566 用户、5,919 个 POI、744,813 条轨迹记录。人工标签覆盖其中的一个子集。 [TrajAgent 附录 A.1 与表 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=16) |
| `porto` | `gps` | 出租车 ID、行程起始时间和 GPS 坐标序列，采样间隔 15 秒 | 论文表 6 报告 1,710,670 条轨迹，涉及 442 辆出租车。 [TrajAgent 附录 A.1 与表 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=16) |
| `chengdu` | `gps` | 滴滴成都车辆 ID、时间、经纬度，采样间隔 3 秒 | 论文表 6 报告 5,819,383 条轨迹。 [TrajAgent 表 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=16) |
| `tencent` | `map` | 北京东北部路网及车辆 GPS，采样间隔 15 秒。监督匹配需要完整路段参考标签 | 论文描述约 64,000 条轨迹、8,500 个路段与 15,000 条拓扑边。表 6 使用 10,000 条轨迹。 [TrajAgent 附录 A.1 与表 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=16) |
| `earthquake` | `time_series` | 日本地震事件时间、空间位置及源数据震级。旧入口 ID 为 `Earthquake` | DSTPP 原论文窗口化后使用 950/50/50 条训练、验证、测试序列，长度 22–554。 [DSTPP 附录 A](https://fi.ee.tsinghua.edu.cn/~dingjingtao/papers/DSTPP-KDD23.pdf#page=11) |

需要接入 GETNext 时单独核对 Brightkite 的 POI 类别来源及预处理。

TrajBERT 论文另用 CDR（运营商基站记录，位置是离散基站 ID）。该数据未公开，目录暂未登记，需要时单独核对来源与字段。T-Drive 仅作论文参考。GeoLife 已接入 TrajGPT。

## 当前序列后端的输入协议

下列规模是协议或历史记录。使用前在实际数据根目录核验文件与分区。校准只用训练和验证数据，新版常规 run 只评估内层验证集，旧目录的独立常规 run 还会评估测试集。

- `_splits_v2/input_format/foursquare/GETNext/{train,val,test}.csv`（GETNext / MHSA-Foursquare / VOLUNTEER / CACSR-Foursquare 共享）由 `foursquare/NYC` 仅在训练集上按 TrajAgent 规则（`threshold=500` 活跃用户、`user_freq>=10`、`loc_freq>=10`、`min_session_len=2`）筛选生成，包含 500 / 467 / 462 名用户、23,857 / 2,493 / 2,193 条会话与 5,607 个 POI（原始 `foursquare/NYC` 保持不变）。`_splits_v2/foursquare_GETNext.json` 按用户 ID 将验证集 467 名用户划分为 280 名内层用户（60%，1,449 会话）与 1 组外层演进用户（40%，187 名，1,044 会话），词表与图统计仅从 `train.csv` 构建。
- `_splits_v2/input_format/gowalla/CACSR/{train,val,test}.csv`（CACSR-Gowalla）由 `gowalla/global` 仅在训练集上按相同 500 活跃用户规则（`user_freq>=10`、`loc_freq>=10`、`min_session_len=2`）筛选生成，包含 496 / 410 / 378 名用户、30,652 / 2,898 / 2,565 条会话与 6,653 个 POI。`_splits_v2/gowalla_CACSR.json` 按用户 ID 将验证集 410 名用户划分为 246 名内层用户（60%，1,709 会话）与 1 组外层演进用户（40%，164 名，1,189 会话）。
- `{porto,chengdu}/TrajCL/`（TrajCL）各包含 16,000 条训练轨迹（`train.csv`，与 `GPS/standard/train.csv` 摘要一致）及 2,000 条验证/测试奇偶配对检索集（`{val,test}_{queries,gallery}.jsonl` 与 `{val,test}_pairs.csv`）。`_splits_v2/{porto,chengdu}_TrajCL.json` 按查询 ID 将 2,000 条验证查询划分为内层 1,200 条（60%）与 1 组外层 800 条（40%），候选库固定为全部 2,000 条，网格空间与词表仅从训练集拟合。
- `{geolife,porto}/TrajGPT/{train,val,test}.csv` 分别为 96 / 1,668 / 1,709 和 16,167 / 2,340 / 2,437 条序列。按序列 ID 隔离，GeoLife 的重叠窗口风险见 [TrajGPT 模型卡](models/TrajGPT.md)。

- `{porto,chengdu}/MulTTTE/`（MulT-TTE / STHR / MM-STGED / MobilityGPT / MMTEC 共享）使用原始 train.npy、val.npy、test.npy 和城市路网。按训练、验证、测试顺序，Porto 为 93,817、11,837、11,840 条，Chengdu（隔离版 `_splits_v2/input_format/chengdu/MulTTTE`）为 94,717、11,742、11,911 条。MMTEC 同步读取路段序列前缀与路网坐标/长度构成离散与连续双视角，预测最后一段目标路段 `links[-1]`。目录结构和参数见 [MulT-TTE 模型卡](models/MulT-TTE.md)与 [MMTEC 模型卡](models/MMTEC.md)。

- `Earthquake/data_{train,val,test}.pkl` 为 950、50、50 条时空事件序列，按既有边界读取。事件为时间、经度、纬度。
- `{porto,chengdu}/TrajBERT/TrajBERT_{dataset}_{train,test}.npz` 每个城市各有 16,000 条训练序列和 4,000 条测试序列。使用 NumPy default_rng(42) 排列训练行，前 1,600 条作验证，其余 14,400 条训练。新演进套件将验证集按 60% 内层（960 条）和 40% 外层（640 条）切分，外层为四组各 160 条。历史 v1 套件保留原分区。文件不提供用户 ID，无法据此保证按用户隔离。
- `--sample-sequences N` 的作用范围取决于后端。MulT-TTE Porto 校准对齐正式演化时训练抽取 20,000 条，内层验证仍使用固定分区。成都原始归档存在重复和跨集 ID，见 [MulT-TTE 模型卡](models/MulT-TTE.md)。
