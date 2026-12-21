# 模型卡片：LIMP

- **任务大类**：轨迹分类（`Trajectory_Classification`）
- **子任务**：出行意图预测（`Intent_Prediction`）
- **数据类别**：标注签到轨迹（`checkin_annotated`）｜推荐数据集：`Beijing`
- **论文模式与接入候选**：TrajAgent 表 1 在 Beijing 报告 `baseline` / `pro`。
- **评测指标**：TrajAgent 表 1 用签到意图准确率 `Acci`。旧提示词模块输出按用户分组的准确率，当前 Harness 尚无结果键映射。
- **当前接入状态**：参考选型，尚未注册到当前 Harness（原仓库模块：`UniEnv/model_lib/llm_methods/limp.py`、`prompt_optimize/`）

---

## 一、原论文模型语义描述

LIMP（Large Language Model Enhanced Intent-aware Mobility Prediction）是一种利用**大语言模型常识推理能力**推断用户出行意图的轨迹语义分类方法。不同于需要大量标注样本的传统监督模型，LIMP 将用户的历史签到序列、时间槽、POI 类别及当前上下文结构化为自然语言提示，引导 LLM 结合人类日常作息与城市功能区常识推断当前出行目的（如通勤、餐饮、购物、娱乐等）。在 TrajAgent 框架中，LIMP 通过 **PRO（提示词优化）** 闭环不断筛选高分样本的预测结果与推理链，将其回写为少样本记忆样例注入提示，从而进一步提升意图识别准确率。

---

## 二、输入数据与优化方式

- **输入格式**：带人工出行意图标注的签到轨迹数据（如 `Beijing` 数据集，含时间戳、星期、POI 类别与历史/上下文停留点）。
- **数据增强（DA）**：**不适用**。
- **提示词优化（PRO）**：保存每次推理的原始轨迹、预测标签与推理过程。TrajAgent §2.4.1 选表现最好的 2 条轨迹及其推理链加入提示词。复现时从训练侧或专用优化集选样例，用独立验证集选择提示，逐轮迭代更新高分样例。 [TrajAgent §2.4.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f170d33c836cbebde939fb49c4e7d6e-Paper-Conference.pdf#page=6)

---

## 三、可调参数与含义说明

> 表中列的是本地 LIMP 参数模块的三个采样配置字段。论文中的两条提示记忆样例属于 PRO 流程。 [LIMP 论文](https://arxiv.org/abs/2408.12832)

| 参数名 | 类型 | 默认值 | 合法范围 | 作用、可能收益与风险 |
|---|---|---|---|---|
| `temperature` | `float` | `0.0` | `[0.0, 1.0]` | LLM 响应采样温度。较低温度突出高分项，但可能放大错误匹配。较高温度使权重更平缓，但可能削弱关键差异。 |
| `top_p` | `float` | `1.0` | `[0.0, 1.0]` | 核采样概率阈值。提高阈值可保留更多表达方式，但低概率输出增多。降低阈值可减少随机性，但也可能排除有用候选。 |
| `max_tokens` | `int` | `3000` | `[100, 3000]` | 单次 LLM 响应的最大 Token 数。提高上限可降低长回答被截断的风险，但可能增加成本与延迟。降低上限可控制开销，但可能截断结构化输出。 |

---

## 四、约束条件

1. 仅适用于带语义标签的 `checkin_annotated` 数据集，不可用于无语义/纯坐标 `gps` 数据。
2. 优化模式必须为 `pro` 或 `baseline`，不得启用 `da` 或 `joint`。
3. 评测指标 `Acci` 越高越好（`higher_is_better = true`）。
