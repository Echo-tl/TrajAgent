# 模型卡片：GraphMM

- **任务大类**：轨迹恢复（`Trajectory_Recovery`）
- **子任务**：地图匹配（`Map_Matching`）
- **数据类别**：路网轨迹（`map`）｜推荐数据集：`Tencent`
- **论文模式与接入候选**：TrajAgent 表 1 在 Tencent 报告 `baseline` / `da` / `po` / `joint`。
- **评测指标**：TrajAgent 论文使用 `Accm`，旧 UniEnv 读取 `test_avg_acc`，均越高越好。
- **当前接入状态**：参考选型，尚未注册到当前 Harness（原仓库脚本：`UniEnv/param_optimize/base_model/GraphMM.sh`）

---

## 一、原论文模型语义描述

GraphMM 是基于**图神经网络与序列到序列（Seq2Seq）框架**的深度学习地图匹配模型，用于将稀疏、带定位噪声的车载 GPS 轨迹精确对齐到城市底层路网路段序列。它在路网拓扑图上建模路段连通性与空间转移约束，通过图表示编码路网结构，并在编码-解码过程中结合轨迹空间观测与路网拓扑生成连续合法的路径序列。在直推式（transductive）和归纳式（inductive）设置下，其路径匹配准确率均显著优于传统隐马尔可夫模型（HMM）与纯序列方法。

---

## 二、输入数据与数据增强方式

- **输入格式**：城市路网图（节点、路段边及连通拓扑）+ 车辆 GPS 轨迹及真实匹配路段标签（如 `Tencent` 北京东北部路网数据）。
- **数据增强（DA）**：TrajAgent 的[路网几何感知流程](../da_operators.md#路网增强和其他模型边界)包含降采样、道路约束内的噪声注入及时间一致性校验。TrajAgent 表 1 的 Tencent 实验中，GraphMM 联合优化相对提升 69.91%。 [TrajAgent 论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=7)

---

## 三、可调超参数与含义说明

> 对齐 `UniEnv/etc/model_config/GraphMM.json` 与 `param_optimize/utils/params.py`。

| 参数名 | 类型 | 默认值 | 合法范围 | 参数含义与调参指导 |
|---|---|---|---|---|
| `tf_ratio` | `float` | `0.5` | `[0, 1]`（推荐 `0.2–0.8`） | Teacher Forcing 比例，控制解码训练阶段使用真实前一时刻目标路段作为输入的概率；偏高加快前期收敛，偏低可减少推理阶段曝光偏差（exposure bias）。 |
| `emb_dim` | `int` | `256` | `[32, 512]`（常用 `128/256/512`） | 路段与轨迹特征的嵌入维度，控制空间拓扑与序列特征表达能力。 |
| `lr` | `float` | `0.0001` | `(0, 0.05]`（推荐 `1e-4–1e-3`） | 学习率，控制图匹配网络收敛速度与稳定性。 |
| `batch_size` | `int` | `32` | `[8, 256]`（常用 `16/32/64/128`） | 每步训练批次大小，影响收敛速度与显存占用。 |

---

## 四、约束条件

1. 必须提供配套底层路网拓扑（`data_type = "map"`），不能直接用于无路网的纯签到数据。
2. 几何感知 DA 仅作用于训练集，且不得破坏轨迹时间单调性。
3. 评测指标 `Accm` 越高越好（`higher_is_better = true`）。
