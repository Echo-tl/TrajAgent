# TrajRSI 选型与迭代训练核查

核查日期为 2026-12-12。范围为当前 DeepMove、Foursquare NewYork、joint、Recall@5 路线。检查使用独立目录，无正式策略发布或封存终测。

## 调用路径

| 入口 | 实际行为 |
|---|---|
| Codex 工作区 | 发现 `traj-modeling`，匹配任务时可读 Skill，发现本身不会启动实验。 |
| [cli.py](../cli.py) 的 `select` 或 `run --auto-select` | [select_from_query](../harness/selection.py) 读取 SKILL.md 和精简路由，调用底座模型一次，校验结构、数据集、城市、指标与运行模式。前者只输出 JSON，后者仅放行 runnable。数据来自已格式化的本地文件。 |
| 普通 `run`、`run --selection` | 使用默认或指定配置、已有选型文件。单独的 `--query` 只是优化上下文。旧版 [plan_agent_run.py](../plan_agent_run.py) 有单独的解析和选型路径。 |
| [HarnessOrchestrator](../harness/orchestrator.py) | 格式检查、预处理、基线、DA、PO、验证集择优。单次运行每阶段默认 1 次决策，可通过 `--stage-turns` 调整。十个算子组成候选集，每次增强提案使用一个。 |
| [内层决策](../harness/loop.py) | 用任务、工作记忆、近期试验、反馈、可选经验与参数工具描述进行下一次决策。默认 PO 从基线与 DA 中验证最好的记录开始。策略可切换为 best_overall 以累积此前有效覆盖。每个试验重新训练。 |
| [外层策略迭代](../traj_rsi/evolution.py) | 需单独提供诊断报告和固定套件。读取注册表，提案、筛选、父策略和候选配对重跑，按验证增益、退化和成本等决定接纳或保留，记录反馈。默认仅一轮，默认 mock，跨轮经验联合演化需开启 `--experience-retrieval --auto-writeback`。 |

## 实测证据

AutoDL 独立目录为 `/root/autodl-tmp/trajrsi-skill-3080-SZ4YBa`，运行目录为 `live/f879fdb517724bf6ba0c90473c6a1bb5`。使用已配置的 DeepSeek V4.1 Flash 1017 接口自动选型一次、决策四次，RTX 3080、12 人、每次 1 epoch、种子 0。原始 CSV 摘要匹配 Joint76，但本次不使用正式分区，仅作链路测试。[运行摘要及决策明细](trajrsi_gpu_summary_20261212.json) 已校验文件哈希。

| 试验 | 动作 | 验证 Recall@5 |
|---|---|---:|
| exp-001 | 基线 | 16.33% |
| exp-002 | subset-split，2 个子序列 | 16.33% |
| exp-003 | Ti-mask，比例 0.2 | 12.24% |
| exp-004 | 基线基础上 hidden_size=128 | 12.24% |
| exp-005 | 基线基础上 dropout_p=0.3 | 16.33% |

全部训练成功。并列时保留先完成的基线。运行后单独调用诊断模块，成功解析四次决策，产物位于远端 `analysis/`。没有在正式用户分区运行真实外层演化。

同步时本地和远端 Harness 源码指纹一致。首次在远端运行时旧的 Ray 导入失败，仅在远端测试副本的 `UniEnv/model_lib/libcity/pipeline/pipeline.py` 使用服务器已有的 `ray.tune.search` 导入替代 `ray.tune.suggest`。兼容后指纹为 `88ea5bd6d291d023babe2185b8fc17595cab055323c9dc3a65c9608a65d521be`。重新从本地部署到相同环境时需要保留这项兼容处理。

- 本地 WSL 使用归档 CSV、6 人、1 epoch 和固定模型回复，真实 CPU 训练完成基线、DA、PO。Windows 默认 Python 缺少 Ray。
- 临时目录中用 Joint76 原始套件完成模拟诊断和两轮策略评估。模型提案和训练分数均为模拟值。每轮 6 个案例 × 2 个策略 × 5 次模拟训练，共 120 次选择阶段训练。第二轮收到一条历史决策。两轮均拒绝，触发连续拒绝停止。诊断已刷新，回写文件生成，新增经验均为 0。没有验证持续提升。
- 本地测试通过 101 项和 17 个子测试。用户群分区校验通过，Joint76 诊断、选择、封存分别覆盖 152、152、153 名用户。

## 应优先处理的问题

1. **P1 终测经验存在导入缺口。** [诊断入口](../traj_rsi/diagnosis.py) 拒绝 final_test。[历史经验导入](../harness/experience.py) 先读经验文件再读状态，未拒绝终测来源。用临时模拟运行标记 final_test 后复现导入 4 条经验。应在读入任何经验之前核对来源，增加拒绝测试。没有证据表明实际实验已经混入终测用户。
2. **P1 单次训练与外层演化需手动衔接。** [诊断命令](../traj_rsi/__main__.py) 支持读取运行目录。外层不自动继承 CLI 的选型、预算和模型，需要显式绑定诊断、选择、封存套件及接纳标准。固定评测应保持预注册任务。建议增加统一入口，在任务、模式、数据指纹、分区和模型匹配后再调度，保留封存终测的独立入口。
3. **P1 诊断证据与套件绑定不足。** [套件检查](../traj_rsi/strategy.py) 校验用户隔离，但未要求首个套件的 purpose 为 diagnosis，也未核对输入报告确实由该套件生成。[提案器](../traj_rsi/proposer.py) 在没有匹配范围的诊断时会退回其他诊断。建议核验报告来源，拒绝跨任务或不匹配的诊断。每轮刷新会使用选择集轨迹，选择集属于参与优化的开发数据，泛化结论只能依靠独立终测。
4. **P2 自动读卡不完整。** 当前选型阶段读取总说明和路由。[内层上下文](../harness/context.py) 使用结构化工具与反馈，未自动读取单模型 Markdown 和增强说明。建议按已选模型、阶段加载必要字段并记录 Skill 版本与选型调用成本。
5. **P2 实验产物与部署。** [训练后端](../harness/libcity_backend.py) 传入 `--saved_model false`，择优得到试验及配置，未自动交付可部署权重。[发布监测](../traj_rsi/release.py) 需要独立监测报告。后续执行要显式指定策略注册表或策略文件。当前代码与 H0 锁不一致，应用新版本标识，保留原锁。

