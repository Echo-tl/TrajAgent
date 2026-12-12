# 当前实验套件与协议说明

本文件汇总当前仓库中已配置的 TrajRSI 固定实验套件、预算与已归档结果入口。配置新实验或复核历史实验时，以实际套件 JSON、归档 `protocol.json` 与运行报告为准。

---

## 一、固定实验套件速查

| 实验用途 | 套件文件 | 模式与预算 |
|---|---|---|
| 联合优化主实验（Joint76） | 诊断 `eval_harness/foursquare_nyc_joint76_diagnosis.json` · 策略选择 `eval_harness/foursquare_nyc_joint76_selection.json` · 封存终测 `eval_harness/foursquare_nyc_joint76_final.json` · 双跑标定 `eval_harness/foursquare_nyc_joint76_repeatability.json` | `joint`（先 DA 后 PO），5 epochs，每阶段 2 个探索回合。接纳门槛见 `eval_harness/criteria_joint76.json`，静态对照见 `eval_harness/fixed_patch_joint76.json` |
| 纯调参对照与消融（PO76） | 诊断 `eval_harness/foursquare_nyc_po76_diagnosis.json` · 策略选择 `eval_harness/foursquare_nyc_po76_selection.json` · 封存终测 `eval_harness/foursquare_nyc_po76_final.json` | `po`，5 epochs，3 个探索回合 |
| 复核已归档纯 PO 实测（PO42） | AutoDL PO42 实验汇总 `eval_runs/po42_autodl/PO42实验汇总.md` | 以归档配置和真实报告为准；汇总覆盖双跑、诊断与选择集对照，封存终测尚未运行 |
| 签到 DA 复跑 | Joint76 默认开放十项，显式固定可用 `--policy eval_harness/policies/da-paper10-v1.json` | 历史五项用 `--policy eval_harness/policies/da-legacy5-v1.json`。配置或代码变化时使用新的 `--version` |
| 单次基线或 DA 专项 | 使用请求指定的运行配置或 `--selection selection.json` | `baseline` 只训练默认模型，`da` 只在基线上搜索训练集增强 |

---

## 二、用户划分与运行入口

- **用户划分**：Joint76 与 PO76 的诊断、策略选择各为 2 个独立 76 人用户群 × 3 个随机种子；终测为 1 个 153 人封存用户群 × 3 个种子。明确指定 42 人版本时使用对应的 42 人套件或运行归档。
- **单次运行入口**：`cli.py`（`python cli.py run --selection selection.json --formatted-input target_foursquare_NewYork.csv`）。
- **固定套件评测入口**：`eval_harness/runner.py`（`python -m eval_harness.runner`）；正式诊断、策略选择和封存终测均直接从套件读取模型、指标、用户划分、种子和预算。

## Joint76 候选预筛选

统一入口每轮要求 5 个有效 Patch，按实际改动的字段集合去重。每个候选最多重试 2 次，仍不足 5 个则停止，不启动本轮配对训练。依次按诊断支持分区数、是否明确引用诊断、反例更少、改动字段更少和提案先后排序。仅排名第一的候选与父策略配对训练。查看 `round-NN-candidates.json` 核对每次提案、排名与最终验收结果。

## Joint76 策略验收

统一入口 `cli.py evolve` 默认读取 `eval_harness/criteria_joint76_adaptive.json`。用 `--gate fixed` 复现原固定门控。自适应模式仅在策略选择分区用 5 个额外种子执行同策略 A/A 配对，取绝对净差异的经验 90 分位数。边界收益、零噪声下的正收益或训练次数至少节省 20% 且性能持平时，额外用 2 个新种子做一次配对复验。合并初评和复验后再决定是否接纳。两轮 pilot 最多 138 次训练，固定门控最多 30 次。封存终测不参与。
