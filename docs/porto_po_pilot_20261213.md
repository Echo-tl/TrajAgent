# Porto · MulT-TTE · PO 两轮验证

2026-12-13，AutoDL RTX 3090，底座模型 self-hosted/deepseek-v4.1-flash-1017，工具模式 auto，max_tokens 4096。执行 evolve --pilot --rounds 2 --gate fixed，退出码 0。未运行 Final。

远端目录为 `/root/autodl-tmp/trajrsi-3090/porto-rsi.LqoGjP`。日志为 pilot1.log，产物位于 pilot1 下协议目录中的 workflows/1d5434643b994f27a5724519fb0d241b 和 real/studies/be3a4f463dac4d86913961033be0b94a。服务器使用独立代码副本。模型卡的新版预算说明在本次启动后更新，重跑时应保留这一版本差异。

按行程时间和路段数分层，种子 42。诊断使用 1024 条 × 2 epoch，预筛 512 条 × 1 epoch，共用训练种子 10。选择使用 1024 条 × 2 epoch，两个分区各配种子 20 和 21。每次内层验证 7102 条。38 个案例，111 次训练，训练失败 0。两轮各 5 个候选进入预筛。未做 A/A 校准和额外复核。

| 轮次 | 选中候选 | 改动字段 | 父策略 MAE 秒 | 候选 MAE 秒 | 配对平均增益秒 | 结果 |
|---|---|---|---:|---:|---:|---|
| 1 | 3 | max_effective_changes、system_guidance | 640.395 | 842.560 | -202.165 | 拒绝 |
| 2 | 1 | include_previous_overrides、po_parent_mode | 1029.008 | 1314.574 | -285.566 | 拒绝 |

两轮各有 2/4 案例改善，平均退步且单案例退步超过 5 秒。第一轮候选另有 po_change_limit 和 validation_error 各一次。第二轮选中提案的 feedback 引用了第一轮被拒绝的 patch-6817e500a41ea4f140b7。两轮后仍为 po-unrestricted-v1，停止原因 consecutive_rejections。

初始 4 次 PO 均有改善，诊断规则未产出 finding。两轮均审查 4 条经验，每条只获一个诊断分区支持，要求两个，未入库。此次验证了轨迹反馈、预筛、拒绝回退和经验门控，未验证成功发布或新增记忆复用。短训中同一父策略的两轮均值相差约 389 秒，不能据此推断收敛后的效果。

独立全量 baseline 位于服务器同级 multtte-porto-1213/runs/1064c24e709d4dfab3aaa66033191e59，原始完整验证集选权重，测试 MAE 115.46 秒、RMSE 166.56 秒、MAPE 18.33%。其数据协议和训练预算不同，不参与上述配对。
