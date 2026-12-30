# TrajRSI-Memory V30.5

默认演化各分支与终测各组各用 4 次调参机会，基线另计。命令见 README。保留 [V30.4 记忆统计](MEMORY_V30_4.md)。

每个终测种子独立按验证集主指标选出基线至第 K 步的最佳配置，平分时保留最早结果。无效动作消耗机会。提前结束时沿用最后选择，报告标注 carried_forward。搜索结束后，先写 validation_winners.json，再按实验 ID 去重并加载已有权重评分。每个种子最多对 4 个配置做测试集推理。

- final/comparison.json → arms → A、B、C → search_curve → by_seed 和 stats 提供分种子结果、均值及样本标准差。
- Best@K 是验证集胜者的测试集主指标，允许随 K 波动。Best@4 与原终测指标相同。
- AUC 是 Best@1 至 Best@4 的梯形积分，权重依次为 0.5、1、1、0.5。normalized_AUC 为 AUC 除以 3。MHSA、S2TUL 的 Acc@5 越高越好，STHR 的 MAE 越低越好。每个种子先积分，再跨种子汇总。
- 如显式指定 --search-turns，曲线长度使用实际预算。只有一个预算点时省略积分。
- 各组 report.json 的 cases[].search_curve 记录调参步数、实验 ID、测试指标及提前结束标记。
