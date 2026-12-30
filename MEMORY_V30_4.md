# V30.4 终测

运行命令与 [V30.2](MEMORY_V30_2.md) 相同，输出目录使用 memory-v30.4。
跨配置复核通过的 A 级精确动作可在新父配置下作为参考。假设由 Agent 判断，验证范围仍以实际配对配置为准。

final/comparison.json 的 arms 下各组 memory_rates 提供 all（全部）、standard（普通）、verified（已验证 A）、advisory（新配置 A）统计。命中率按实际注入的轮次除以检索事件总数。采纳率按引用且精确执行并获得有效分数的次数除以注入条次。胜率按其中验证收益为正的比例计算。无分母时为 null。胜率反映关联，多个种子按事件合并。
