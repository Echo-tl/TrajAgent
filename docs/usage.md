# Detailed usage reference

Everything beyond the [project overview](../README.md): single runs, fixed-suite evaluation, diagnosis,
policy release, and the original TrajAgent pipeline.

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](../LICENSE)

## Harness for DeepMove on Foursquare

Use Python 3.9 or later with Pydantic 2 and the LibCity training dependencies. From the
project root in WSL2, use the existing TrajAgent Conda interpreter:

```bash
/opt/trajagent-conda/envs/libcity_py39_torch231_cu121/bin/python -B cli.py run \
  --data-root /opt/trajagent-data/bundled-nyc --mode joint --sample-users 12
```

Use `--formatted-input /path/to/target_foursquare_NewYork.csv` to supply the check-in
CSV directly. The supported modes are `baseline`, `da`, `po`, and `joint`. The CLI
defaults to CPU and a local proposal policy. With `openai` installed, use
`--llm-model MODEL` to enable native tool calling with
`TRAJAGENT_LLM_API_KEY` and optional `TRAJAGENT_LLM_BASE_URL`.

Each run writes `summary.json`, `ledger.jsonl`, `trace.jsonl`, and per-trial
configs, metrics, and logs under `runs/<run_id>/`. Trial selection uses validation
Recall@5. Ti-crop changes only training sessions and preserves the held-out splits.
To extend the Harness, register a model and parameter space in
[`skills/traj-modeling/specs/catalog.json`](../skills/traj-modeling/specs/catalog.json). A new training family implements
[`TrainingBackend`](../harness/backend.py) and registers it in `BACKENDS`.

### Select a model from a request

```bash
python cli.py select --llm-model MODEL --query "Next location prediction on Foursquare NewYork with joint optimization"
python cli.py run --auto-select --llm-model MODEL --query "Next location prediction on Foursquare NewYork with joint optimization" --formatted-input target_foursquare_NewYork.csv
```

Replace MODEL with your configured model name. Selection sends the [Skill](../skills/traj-modeling/SKILL.md),
catalog routes and the query to the configured provider. The first command prints validated JSON only.
The second uses the same provider for optimization and runs only a validated `runnable` route.
Use `run --selection selection.json` to reuse saved JSON. Without `--auto-select`, `run --query`
still supplies optimization context. Fixed suites keep their declared tasks.

### Train TrajBERT and DSTPP

The sequence backends use the supplied AugMove model definitions under `UniEnv/model_lib`.
Install PyTorch for your device, NumPy, einops, tqdm and Transformers with BERT support.
The PowerShell examples below use the prepared data and one offline PO trial per model.
Run from the directory containing `cli.py`.

```powershell
$data = "E:/BaiduNetdiskDownload/data3/duyuwei/data/dataset/input_format"
python cli.py run --model DSTPP --dataset earthquake --data-root $data --mode po --epochs 1 --sample-sequences 2 --save-weights
python cli.py run --model TrajBERT --dataset porto --data-root $data --mode po --epochs 1 --sample-sequences 8 --save-weights
python cli.py run --model TrajBERT --dataset chengdu --data-root $data --mode po --epochs 1 --sample-sequences 8 --save-weights
```

Remove `--sample-sequences N` for all prepared sequences. Use `--gpu-id 0` on CUDA,
`--mode baseline` to skip PO, or `--llm-model MODEL` for LLM proposals. The standalone
run command selects on validation MAE and records test metrics separately for each trial.
The study-level Joint76 evolution protocol is still specific to DeepMove.

TrajBERT uses the supplied continuous-coordinate BERT head. It standardizes coordinates
using observed training points and measures errors on missing points in original degrees.
A fixed permutation of the training archive reserves 10% for validation. DSTPP uses the
three Earthquake files independently, training-only normalization, AdamW and a 100-step
conditional diffusion sample per next event. MAE measures event gaps in source time units.
See [the smoke runs](sequence_smoke.json) for example outputs. The sample runs check
execution only and do not estimate model quality.

### Run an end-to-end TrajRSI study

Use a configured OpenAI-compatible endpoint, the formatted NYC data root and a CUDA environment.
The workflow sends model instructions, Skill documents, route metadata and optimization feedback
to the configured model. It reads the training CSV locally.

```bash
python cli.py evolve --llm-model self-hosted/deepseek-v4.1-flash-1017 \
  --query "Joint DA and PO for next-location prediction with DeepMove on Foursquare NewYork" \
  --data-root /path/to/trajagent-data --gpu-id 0 --rounds 2 --pilot
```

Nested studies use 60% of validation for inner search and the full remaining 40%
for diagnosis, screening and paired policy selection. See `evolve_suite.json` for
the shared outer IDs. The final test stays sealed. Joint76 retains its predefined cohorts.
Use `--separate-evolve` to split the outer cohort in half for a separate selection set.
Only use `--shared-evolve` to replay legacy candidate-only screening and budgets.

Each round requests up to three evidence-backed proposals. In complete-search
studies the slots have different tasks: repair one failure, design a whole search strategy, and
test an idea of another kind. A slot that abstains does not close the others. A PROPOSE response cites a
diagnostic finding or failed step and identifies a target behavior. In complete-search
studies each proposal is first replayed on the recorded decisions of the latest ordinary
searches and returned to the proposer when it would change none of them, including when its
rule permits exactly the edits already made there. Whenever
memory has been rewritten, the kept policy first searches three separate seeds with it, so
proposals target what still fails. KEEP_POLICY and
COLLECT_EVIDENCE close the pool. If empty, the former stops the study and the latter
reruns the current policy on diagnosis data, consuming one round. Otherwise the current
policy and all valid proposals run the same diagnosis pilot. Nested pilots use seeds
20 and 21. Only a candidate with positive mean baseline-adjusted gain over the current
policy advances to paired evaluation. Inspect `round-NN-candidates.json` for attempts,
reference scores and `net_vs_reference`. Shared outer studies reuse accepted evaluation
trajectories for diagnosis and experience updates. Separate selection studies rerun
diagnosis after acceptance to keep the selection cohort out of memory.

Formal sequence and MulT-TTE PO studies use up to four decisions per case. Set
`--search-turns` to change this limit. The training budget of a round follows from the
turns and candidates and always covers the independent recheck.
A candidate repeats the reference decisions of the same seed until its policy first changes
the decision context, so their difference measures the policy and not LLM sampling. Only a
candidate that beats the reference in the competition is rechecked on new seeds. It is accepted
when it also gains there on average and its mean gain over all six paired searches exceeds two
standard errors.
Both arms share the limits. Invalid calls and duplicate configurations consume turns
without starting training. Pilot runs, standalone training and legacy replay
keep their original budgets. Training epochs and patience are separate settings.

The inner prompt includes `po_search` with tunable ranges, model constraints, remaining
turns, signed validation gains against the actual parent and previous best, and available
training history. Positive gain means improvement for either metric direction.
The outer proposer can set `search_strategy.regressing`, `search_strategy.tool_error`,
error-specific priorities and change caps, and phase-specific `parent_overrides`.
An action requiring the best configuration takes precedence over the parent override.

Default PO retrieval includes the initial turn. Offline evidence files retain conflicting
and provisional observations across policy versions. Only gated rules enter prompts.
A study can finish with no policy change and still update diagnosis memory.
Use `--no-long-term-memory` for an independent run or `--memory-root` for a separate
checkpoint lineage. Shared-data checkpoints are incompatible with separated cohorts.

The protocol directory under `--output-dir` (default `eval_runs/workflows`) separates
tasks, suites, model settings, endpoint, training source and device. Subsequent
studies with the same protocol reuse its registry and gated experience catalog.
Keep a single writer
per protocol directory. Inspect `workflows/<id>/workflow.json` for the study path,
completion status and per-case checkpoint paths for the retained arm. Use
`--no-save-weights` when disk space is limited. Each checkpoint needs the matching
case's model configuration and preprocessing artifacts. Pilot scores are development
observations only. Freeze a policy before a separate final evaluation.

### Fixed-task Harness evaluation

The NYC Foursquare suite evaluates H0 with Qwen3.5-9B and DeepMove. It defines
two disjoint 12-user cohorts, seeds 0 and 1, and a shared CPU budget of one epoch
and three turns per optimization stage. It checks the input CSV, the exact
chronological train/validation/test partitions, and the POI coordinates before
training. The H0 lock identifies the Harness and trainer source used for this
baseline. Each case selects its configuration by validation Recall@5.

```bash
/opt/trajagent-conda/envs/libcity_py39_torch231_cu121/bin/python -B -m eval_harness.runner run \
  --version H0 --data-root /opt/trajagent-data/bundled-nyc \
  --llm-base-url "$TRAJAGENT_LLM_BASE_URL"
```

Each batch saves `protocol.json` and `report.json` under `eval_runs/<evaluation_id>/`.
Add `--compare-to /path/to/reference/report.json` to generate a paired
`comparison.json` and `comparison.md` automatically. Existing reports can be
compared with `python -m eval_harness.runner compare REFERENCE CANDIDATE`.
Reports from different data, splits, seeds, budgets, or runtime versions are
rejected. Use `run --backend mock` for a local integration check with simulated
metrics, or add `--mock-fault timeout` to exercise error reporting.

### Optimizer memory and trace replay

The optimizer records a common `step_id` for working state, retrieval, the
tool decision, and the result. Validation comparisons use the experiment's
parent. Working Memory snapshots record the task, phase, parent, best result,
past trials, current issue and remaining budget. Model-reported experience
citations are saved separately from the verified state and tool arguments.

`experience_memory.json` stores the run's versioned experience catalog.
An experience has an ID, task and parent conditions, an action, an observed
conclusion, validation status, and run/experiment evidence. Repeats of the
same partition do not corroborate the result. Matching outcomes on distinct
partition fingerprints under the same epoch budget can corroborate it.
Conflicting outcomes are marked mixed.

Retrieval uses the current issue and matches the task, dataset, city, model,
metric, phase and parent augmentation. The trace distinguishes retrieved
entries, injected entries, citations reported by the model, and exact action
matches. An exact repeat adds evidence to that experience. Different actions
preserve the link as an observation. Supply an earlier run with
`cli.py run --experience-run /path/to/run` and optionally set
`--target-validation` to track a score gap. Legacy runs can be imported via
their ledger, and newer runs also carry forward catalog evidence.

```bash
python -m eval_harness.replay /path/to/H0/report.json --output /path/to/replay.jsonl
```

Replay processes cases in report order. Retrieval in later cases can use
earlier cases from the report. On historical traces, tool arguments restored
from the effective ledger are tagged `ledger_effective`. The old records lack
live remaining seconds, so that field is null. Replayed retrieval is a
reconstruction using the current policy.

### Optimizer trajectory diagnosis

```bash
python -m traj_rsi --report /path/to/evaluation/report.json --output-dir /path/to/diagnosis
```

Repeat `--report` for comparable batches, or use `--run` for a single archived
run. The reader joins trace decisions and tool outcomes to ledger experiments
and compares validation results against the same parent. Effective PO
differences come from model configuration snapshots. The output includes
`trajectories.jsonl`, `diagnosis.json`, `diagnosis.md` and
`optimizer_diagnosis.json`. Recurring findings require support from at least
two known partitions within the same scope, protocol and policy. Replaying the
same partition does not increase that coverage.

Pass `cli.py run --diagnosis-report /path/to/optimizer_diagnosis.json` to
surface matching findings as optional context. The current stage, task and
policy model determine which hints are shown. Findings carry evidence
references, observed behavior and a hypothesis. They do not modify training
tools or apply policy patches.

To compare retrieval on and off, run the fixed suite twice with distinct version
labels and the same model endpoint. Use `--no-experience-retrieval` on the
reference and `--experience-retrieval --compare-to /path/to/reference/report.json`
on the candidate. Both retain Working Memory. The fixed-suite runner retrieves
only earlier experiments from the same case. The comparison records changed tool
calls and argument values by stage and turn along with score and budget deltas.

### Data-aware joint optimization

DeepMove uses aggregate statistics of the original training sessions in the inner prompt and the outer policy proposal. The outer proposer needs measured validation results from two distinct partitions under the current policy to propose changing `da_enabled` alone. The default is `true`. A disabled joint run keeps baseline and PO with the original PO turn limit. Check `effective_mode` in the report and `training_profile` in the preprocessing output.

The Selector applies one fixed quality gate. A candidate replaces the parent policy only if all of the following hold:
the pair is valid (same data, configuration, seed and budget; every required case completes; both arms run the expected
policy; baseline scores are present), the mean net gain is at least delta, the mean raw gain is at least zero, at least
half of the cases strictly improve on net gain, no case regresses by more than 3 delta, and the total number of training
failures does not increase. Net gain is the candidate-minus-parent final validation gain minus the difference between
their baseline scores. Only delta is model specific: it is the `gate` entry (`min_gain` and `unit`, either `abs` or
`relative` to the mean initial baseline score) of each model in `skills/traj-modeling/specs/catalog.json`. The
write-back minimum gain follows the same delta. The elapsed time and token differences are still logged in the
Selector decision (`mean_seconds_delta`, `mean_token_delta`) but never decide acceptance.

### TrajRSI experiments

Run both retrieval arms from this checkout with the same endpoint and WSL
environment. The default fixed suite requests Qwen3.5-9B. Keep H0's original
source lock and use a new version label for each arm:

```bash
python -B -m eval_harness.runner run --version memory-9b-off \
  --data-root "$AUGMOVE_DATA_ROOT" --no-experience-retrieval
python -B -m eval_harness.runner run --version memory-9b-on \
  --data-root "$AUGMOVE_DATA_ROOT" --experience-retrieval \
  --comparison-kind retrieval --compare-to /path/to/off/report.json
```

Set `TRAJAGENT_LLM_BASE_URL` for both commands. The strict comparison checks
the requested model, endpoint fingerprint, server-reported identity when
available, source fingerprint, and fixed evaluation protocol. Case reports
link each retrieval or injection to its decision and record attempted and
successful training, tool failures, and Recall@5.

Run two bounded PO policy-evolution rounds with real diagnostic evidence and mock
training:

```bash
python -B -m traj_rsi.evolution \
  --diagnosis-report eval_runs/optim_diagnosis/h0_ab/optimizer_diagnosis.json \
  --rounds 2 --max-train-calls 32 \
  --output-dir eval_runs/traj_rsi_policy
```

Pass `--backend real --data-root "$AUGMOVE_DATA_ROOT"` to use UniEnv and the
configured Qwen endpoint. The cycle uses new, fixed selection cohorts in
`eval_harness/foursquare_nyc_po_policy_selection.json`. It runs PO only, so both
arms start from the same baseline. A candidate that submits zero or more than
one effective parameter change receives tool feedback without starting a
training run. Each permitted round can try a different parameter.

The first candidate limits each training proposal to a single effective
change. The second reads the saved decision and repetition counts, then tries
skipping configurations already evaluated against the same parent. It starts
from the accepted policy, or the retained parent after rejection. Patch files
link the prior round and its validation evidence. The study reserves the
worst-case training attempts for a full pair before each round, records the
remaining budget, and stops at the round limit, insufficient budget, no new
candidate, evaluation failure, or the configured consecutive rejection limit.

Selection runs only decide acceptance. Diagnosis refresh, experience
write-back, and the traces shown to the LLM proposer use the diagnosis suite:
the initial diagnosis traces, plus one diagnosis-suite run of each newly
accepted policy. That run is charged to the training budget and is skipped
when the remaining budget cannot cover it. With the noise-aware gate, each
round's confirmation block uses seeds not used by calibration or earlier rounds.
The proposer receives scoped, gated diagnosis rules in catalog order, including
actions, signed parent-relative gains, support and retrieval quality. The candidate
count is a ceiling. Different interventions may cite the same diagnosis. Valid
proposals still enter screening when other slots fail, with duplicate policies rejected.

Policy proposals have no default field count limit. Set `--max-policy-edits 2` to cap
changed leaves at two in every round. This does not affect inner PO limits.
Targeted proposals must describe one hypothesis, its trigger, opposing evidence,
successful behavior to preserve and risks.

For a smaller CPU pilot, pass
`--selection-suite eval_harness/foursquare_nyc_po_pilot_selection.json` and
`--final-suite eval_harness/foursquare_nyc_po_pilot_final_test.json`.
The pilot selection suite has two six-user cohorts with 476 and 484 training
examples and two PO turns per case. Users were selected by ascending
training-example count from eligible users outside the existing H0, policy
selection, and final-test cohorts. The pilot final configuration retains the
reserved final-test users and matches the pilot budget. Compare pilot arms
within this protocol.

The CLI saves the diagnostic-backed patch, both suites' linked evaluation
reports, all three suite definitions, the comparison, the Selector decision,
and the retained policy. The default gate is the single quality gate described above, with delta read from the
model's `gate` entry in the catalog (0.01, one Recall@5 percentage point, for DeepMove). Mock and real registries are separate.
`eval_harness/foursquare_nyc_po_final_test.json` is disjoint and is never run by
the evolution command. After freezing the decision, the evaluation runner can
load that suite with `--policy /path/to/retained_policy.json` and a new version
label for final reporting.

### Policy release and rollback

Use `python -B -m traj_rsi.evolution --release-candidate` with the diagnosis
report, `--selection-suite eval_harness/foursquare_nyc_po_release_selection.json`,
`--monitoring-suite eval_harness/foursquare_nyc_po_release_monitoring.json`,
`--final-suite eval_harness/foursquare_nyc_po_pilot_final_test.json`, and
`--max-train-calls 36`. The selection suite freezes two new cohorts and
three seeds per cohort. The monitoring suite and the final suite have
disjoint users. `--rollback-drop` sets the monitoring threshold before
candidate evaluation (default: 0.02).

A new `cli.py run` process loads the published version when given
`--policy-registry /path/to/real` or `TRAJRSI_POLICY_REGISTRY`. The fixed
evaluation runner also accepts `--policy-registry` for a new batch. The
registry exposes the prior policy under `release.previous` after a successful
publication. Run that policy and the registry-loaded policy on the frozen
monitoring suite with the same budget and retrieval setting, then assess the
paired reports:

```bash
python -B -m traj_rsi.release --registry /path/to/real \
  --stable-report /path/to/stable/report.json \
  --active-report /path/to/active/report.json
```

The command checks the release identities, monitoring protocol and paired
parent configurations. It records the result in `monitoring_history` and
restores the previous policy when validation declines by at least the
configured threshold. A new process then picks up the restored version.

### Offline experience distillation

Derive offline rules from archived trajectories:

```bash
python -B -m traj_rsi.distill \
  --report eval_runs/9af58afc32b147d3b229b22b7de55923/report.json \
  --report eval_runs/34cb71c23b7141f6a8f02acaf223112c/report.json \
  --output-dir eval_runs/optim_distillation/h0_ab
```

The outputs retain applicable conditions, measured support, contrary outcomes,
and same-parent contrasts. `--retrieval-comparison` can add quality evidence
from a strict real retrieval pair. Quality remains unverified without isolated
exposure and consistent evidence across distinct partitions. Offline candidates
are saved separately from the live experience catalog.

## 🌍 Introduction
Trajectory modeling, which includes research on trajectory data pattern mining
and future prediction, has widespread applications in areas such as life services,
urban transportation, and public administration. Numerous methods have been
proposed to address specific problems within trajectory modeling. However, the
heterogeneity of data and the diversity of trajectory tasks make effective and reliable
trajectory modeling an important yet highly challenging endeavor, even for domain
experts. In this paper, we propose TrajAgent, a agent framework powered by
large language models (LLMs), designed to facilitate robust and efficient trajectory
modeling through automation modeling. This framework leverages and optimizes
diverse specialized models to address various trajectory modeling tasks across
different datasets effectively. In TrajAgent, we first develop UniEnv, an execution
environment with a unified data and model interface, to support the execution
and training of various models. Building on UniEnv, we introduce an agentic
workflow designed for automatic trajectory modeling across various trajectory
tasks and data. Furthermore, we introduce collaborative learning schema between
LLM-based agents and small speciallized models, to enhance the performance
of the whole framework effectively.

![](../assets/framework.jpeg)

## 🚀 Key Features

- **End-to-End Automation**: Data Preprocessing → Model Selection → Data Augmentation → Parameter Optimization → Model Training → Result Analysis
- **LLM-Driven Decision Making**: Intelligent decision mechanism based on Large Language Models for automatic optimal strategy selection
- **Multi-Task Support**: Supports various trajectory modeling tasks including trajectory prediction, user linkage, anomaly detection, and more
- **Multi-Dataset Compatibility**: Compatible with mainstream trajectory datasets such as Foursquare, Gowalla, Brightkite, etc.
- **Modular Design**: Independent and testable modules supporting both standalone and combined usage

## 📋 Supported Tasks
![](../assets/pie_chart.png)


| Specific Task | Supported Models | Dataset Type |
|---------------|------------------|--------------|
| Next Location Prediction | DeepMove, RNN, FPMC, GETNext, LLM-ZS | checkin |
| Travel Time Estimation | DeepTTE, DutyTTE, MulTTTE | gps |
| Trajectory Recovery | TrajBERT | gps |
| Map Matching | DeepMM, GraphMM | map |
| Trajectory User Linkage | DPLink, MainTUL, S2TUL | checkin |
| Trajectory Generation | ActSTD, DSTPP | checkin |
| Trajectory Representation | CACSR | checkin |
| Trajectory Anomaly Detection | GMVSAE | gps |
| Intention Prediction | LIMP | checkin |

## 🛠️ Environment Setup

### 1. Requirements

- Python 3.7+
- CUDA 10.1+ (recommended)
- Multiple conda environments (see environment/ directory)

### 2. Environment Installation

The project includes multiple pre-configured conda environments. Install as needed:

```bash
# View available environments
ls environment/

# Install environments (examples)
conda env create -f environment/libcity_py39_torch231_cu121.txt
conda env create -f environment/STAN_py37_cu101_torch171.txt
# ... other environments
```

### 3. Environment Path Configuration

After installing environments, modify the environment paths in shell scripts:

```bash
# Modify .sh files in base_model/ directory
# Replace BASE_ENV_PATH="your_base_env_path" with actual path
# Example:
BASE_ENV_PATH="/path/to/your/conda/envs"
```

### 4. Environment Variables

```bash
export PYTHONPATH="/path/to/TrajAgent"
export OPENAI_API_KEY="your_openai_key"
export DEEPINFRA_API_KEY="your_deepinfra_key"  # optional
export SiliconFlow_API_KEY="your_siliconflow_key"  # optional
```

## 📁 Project Structure

[中文版项目结构](project_structure_zh.md)

```text
TrajAgent-main/
├── cli.py                      # Harness entry for one trajectory modeling run
├── harness/                    # Runtime for a single run
│   ├── orchestrator.py         # Prepare data and schedule baseline, DA and PO stages
│   ├── loop.py                 # Optimizer decision, tool execution and result feedback
│   ├── context.py              # Build the context for each optimizer decision
│   ├── llm_provider.py         # Local proposal policy and OpenAI-compatible LLM provider
│   ├── memory.py               # Working Memory snapshots and historical run loading
│   ├── experience.py           # Experience retrieval, evidence and catalog updates
│   ├── diagnostic_context.py   # Validate and match trajectory diagnosis hints
│   ├── experiment_tools.py    # Baseline training, augmentation and PO tools
│   ├── tool_base.py            # Tool registration, validation and invocation
│   ├── backend.py              # Training backend interface and registration
│   ├── env_runner.py           # Run external training processes with time limits
│   ├── libcity_backend.py      # Dispatch LibCity training and collect metrics
│   ├── libcity_data.py         # Prepare sessions, fixed splits and training-only augmentation
│   ├── profile.py              # Compile Skill catalog routes and parameter schemas
│   ├── schemas.py              # Run, budget and policy configuration schemas
│   ├── policy_registry.py      # Read and update the active policy registry
│   └── state.py                # Run artifacts, event trace and experiment ledger
├── eval_harness/               # Repeatable evaluation of Harness runs and PO policies
│   ├── runner.py               # Run fixed suites and compare paired experiments
│   ├── suite.py                # Suite definitions, split checks and fingerprints
│   ├── report.py               # Score, decision and cost comparisons
│   ├── replay.py               # Replay Working Memory and retrieval from saved runs
│   ├── mock_env.py             # Simulated backend for integration checks
│   ├── foursquare_nyc.json     # Fixed H0 evaluation suite
│   ├── foursquare_nyc_po*.json # PO suites for diagnosis, selection, monitoring and final tests
│   └── h0.lock.json            # Source fingerprints for the original Harness baseline
├── traj_rsi/                   # Outer PO policy evolution across runs
│   ├── __main__.py             # Entry for trajectory diagnosis from saved logs
│   ├── diagnosis.py            # Join trace and ledger, compare outcomes and identify recurring issues
│   ├── strategy.py             # Rule-based Proposer, policy patches and Selector
│   ├── evolution.py            # Run evolution rounds and record retained policy versions
│   ├── release.py              # Monitor a published policy and roll back on regression
│   ├── distill.py              # Extract candidate experience rules from existing trajectories
│   └── writeback.py            # Gate distilled rules for online retrieval
├── plan_agent_run.py           # Original TrajAgent end-to-end entry
├── nl_input_parser.py          # Natural-language input parsing for the original pipeline
├── *_agent_run.py              # Original stage entry scripts for standalone use
├── task_plan/                  # Original task planning
├── preprocess/                 # Original trajectory preprocessing
├── data_format/                # Data format conversion
├── data_augmentation/          # Augmentation operators and original augmentation agent
├── model_selection/            # Original model selection
├── param_optimize/             # Original hyperparameter optimization
├── prompt_optimize/            # Original prompt optimization
├── data_generate/              # Original data generation
├── result_optimize/            # Original optimization agent and result handling
├── UniEnv/                     # Shared model execution environment
│   ├── base_model/             # Per-model launch scripts
│   ├── model_lib/              # External model implementations when installed
│   └── etc/                    # UniEnv, augmentation and model configuration
├── environment/                # Conda environment specifications
├── tests/                      # Harness, evaluation, diagnosis, memory and RSI tests
├── docs/                       # Harness refactor plan
├── runs/                       # Default output for standalone Harness runs
└── eval_runs/                  # Default output for fixed suites and saved research runs
```

| To understand or run | Start here | Follow the code |
| --- | --- | --- |
| Original TrajAgent pipeline | [`plan_agent_run.py`](../plan_agent_run.py) | `task_plan/` and the stage scripts, then `UniEnv/` |
| A single Harness run | `python cli.py run` | [`orchestrator.py`](../harness/orchestrator.py) → [`loop.py`](../harness/loop.py) → [`experiment_tools.py`](../harness/experiment_tools.py) → [`libcity_backend.py`](../harness/libcity_backend.py) |
| A fixed evaluation or paired comparison | `python -m eval_harness.runner` | [`suite.py`](../eval_harness/suite.py) → [`runner.py`](../eval_harness/runner.py) → [`report.py`](../eval_harness/report.py) |
| Diagnosis and PO policy evolution | `python -m traj_rsi`, then `python -m traj_rsi.evolution` | [`diagnosis.py`](../traj_rsi/diagnosis.py) → [`evolution.py`](../traj_rsi/evolution.py) and [`strategy.py`](../traj_rsi/strategy.py) → fixed evaluation through the Harness |

For a standalone run, open `runs/<run_id>/summary.json` first. Read `trace.jsonl`
for decisions and tool calls, `ledger.jsonl` for training attempts and scores,
and `experience_memory.json` for the run's experience catalog. For a fixed
evaluation, start with the batch's `report.json`. For an RSI study, start with
`study.json`, then follow the round paths to `patch.json` and `decision.json`.
Review `retained_policy.json` for the strategy carried forward. Input datasets
can live outside the checkout and be supplied with `--data-root` or
`--formatted-input`.

## 🚀 Quick Start

### 1. Full Pipeline Execution

```bash
# Basic usage
python plan_agent_run.py \
    --task="Next_Location_Prediction" \
    --source="foursquare" \
    --target="standard" \
    --city="London" \
    --gpu_id=0

# Parameter description
# --task: Task type (see supported tasks list)
# --source: Source dataset name
# --target: Target data format (recommend using standard)
# --city: City name (required for certain datasets)
# --gpu_id: GPU device ID
```

### 1.1 Natural-Language Command Parsing

TrajAgent supports natural-language instructions with a rule-first parser and LLM fallback. The parser first extracts parameters via rules; if required fields are missing, it invokes the LLM to complete them. Set your API key if you want LLM fallback.

```bash
# Optional (enable LLM fallback):
export OPENAI_API_KEY=your_key
# Optional model control (defaults to gpt-4o-mini if not set):
export LLM_MODEL=gpt-4o-mini

# Example: run Next Location Prediction on agentmove (London), GPU 1, 10 epochs, 5 steps
python plan_agent_run.py \
  --query "I'm looking to figure out which points of interest users are likely to visit next in London"
```

Parameter semantics and supported options (also available via `nl_input_parser.explain_all_options()`):
- task: Map_Matching, Trajectory_Generation, Trajectory_Representation, Trajectory_Recovery, Next_Location_Prediction, Trajectory_User_Linkage, Travel_Time_Estimation, Trajectory_Anomaly_Detection
- source: foursquare, gowalla, brightkite, agentmove, Earthquake, tencent, chengdu
- target: foursquare, gowalla, brightkite, agentmove, standard
- city (required when source=agentmove): CapeTown, London, Moscow, Mumbai, Nairobi, NewYork, Paris, SanFrancisco, SaoPaulo, Sydney, Tokyo, Unknown
- other: gpu_id, base_model, trial_num, max_step, max_epoch, memory_length

### 2. Single Module Execution

#### Data Preprocessing
```bash
python traj_preprocess.py \
    --city="London" \
    --dataset="foursquare" \
    --model="DeepMove"
```

#### Data Augmentation + Model Training
```bash
python da_agent_run.py \
    --task="Next_Location_Prediction" \
    --dataset="foursquare" \
    --model="DeepMove" \
    --city="London" \
    --gpu_id=0 \
    --pa_da
```

#### Model Selection + Training
```bash
python fm_agent_run.py \
    --task="Next_Location_Prediction" \
    --dataset="foursquare" \
    --city="London" \
    --gpu_id=0
```

#### Result Analysis
```bash
python op_agent_run.py \
    --task="Next_Location_Prediction" \
    --dataset="foursquare" \
    --city="London"
```

## 📊 Data Preparation

### 1. Data Format

Place raw data in the `data/input_format/` directory:

```
data/input_format/
├── foursquare/
│   ├── source1.csv    # POI data
│   └── source2.csv    # Check-in data
├── gowalla/
│   └── source1.csv
└── ...
```

### 2. Supported Datasets

| Dataset | Type | Description |
|---------|------|-------------|
| foursquare | checkin | Foursquare check-in data |
| gowalla | checkin | Gowalla social network data |
| brightkite | checkin | Brightkite location data |
| agentmove | checkin | Synthetic trajectory data |
| tencent | map | Tencent map data |
| chengdu | gps | Chengdu taxi trajectory data |
| porto | gps | Porto taxi trajectory data |
| earthquake | time_series | Earthquake time series data |

### 3. Evaluation Data for NL Parsing

Evaluation datasets for the natural-language command parsing are generated by the scripts under `evaluate_userQuery/` (e.g., `gen_task_plan.py`, `eval_task_plan.py`). The generated data are stored at:

`/data/evaluate`

Notes:
- `gen_task_plan.py` produces task-plan JSON files (e.g., `task_plan_6.json`).
- Paths are absolute; ensure the target directory exists or has write permission.
- You can customize prompts/data inside `evaluate_userQuery/` before generation.

### 3. City Parameter Description

The city parameter is implemented based on AgentMove (Agentmove: A large language model based agentic framework for zero-shot next location prediction), which divides worldwide Foursquare check-in data by cities. Supported cities include:

**AgentMove City Datasets**:
- `CapeTown` - Cape Town
- `London` - London  
- `Moscow` - Moscow
- `Mumbai` - Mumbai
- `Nairobi` - Nairobi
- `NewYork` - New York
- `Paris` - Paris
- `SanFrancisco` - San Francisco
- `SaoPaulo` - São Paulo
- `Sydney` - Sydney
- `Tokyo` - Tokyo

**Usage Rules**:
- When `data_type` is `agentmove`, you can select the `city` parameter to specify the city dataset for training
- When `data_type` is other types, `city` can be set to `None` or `Unknown`

### 4. Data Download Links

#### Input Data
- **All Datasets**: [Download Link](https://pan.baidu.com/s/1ZGDzF8VsRscy8kiTVCFs_A?pwd=bp5t)
#### Model Library Code
The model library contains implementations of various trajectory modeling algorithms. You can download the complete model library from:

- **Complete Model Library**: [Download Link](https://pan.baidu.com/s/180YorYOals3xCKTVDPX0LQ?pwd=qhij)
- **LibCity**: [GitHub](https://github.com/LibCity/Bigscity-LibCity)

## ⚙️ Configuration

### 1. Data Augmentation Configuration

Modify `UniEnv/etc/da-config.yaml` to configure data augmentation parameters:

```yaml
# Position sampling method
pos_sample_method: ["uniform"]

# Item sampling method
item_sample_method: ["memorybased"]

# Time position
pos: ["time"]

# Operations requiring item sampling
need_item_sampling: ["insert", "replace", "Ti-insert", "Ti-replace"]
```

### 2. Model Configuration

Model configuration files are located in the `UniEnv/etc/model_config/` directory and can be adjusted as needed.

## 🔧 Advanced Usage

### 1. Custom Data Augmentation Strategies

```python
# Configure new augmentation strategies in da-config.yaml
augment_operation: ["Ti-crop", "Ti-insert", "Ti-mask", "Ti-reorder"]
```

### 2. Adding New Models

1. Add model code under `UniEnv/model_lib/`
2. Add execution scripts under `UniEnv/base_model/`
3. Update model configuration in `UniEnv/etc/settings.py`

### 3. Custom LLM Configuration

```python
# Modify data_augmentation/utils/base_llm.py
LLMWrapper(
    temperature=0,
    model_name="llama3-70b",
    max_tokens=6000,
    model_kwargs={"stop": "\n"},
    platform="DeepInfra"
)
```

## 📈 Performance Optimization

### 1. Memory Optimization
- Adjust `memory_length` parameter to control memory length
- Use `max_step` to control reflection rounds

### 2. Training Optimization
- Adjust `max_epoch` based on dataset characteristics
- Use appropriate `batch_size` and `learning_rate`

### 3. Parallel Processing
- Support multi-GPU training
- Data augmentation operations support parallel execution

## 🐛 FAQ

### Q1: Environment path configuration error
**A**: Ensure all `.sh` files have `BASE_ENV_PATH` replaced with the correct conda environment path.

### Q2: Dataset path issues
**A**: Check data path configuration in `UniEnv/etc/settings.py` to ensure it points to the correct data directory.

### Q3: GPU memory insufficient
**A**: Reduce `batch_size` or use smaller models, adjust `gpu_memory_utilization` parameter.

### Q4: LLM API call failures
**A**: Check API key configuration and network connection, ensure sufficient API quota.

## 🌟 Citation

If you find this work helpful, please cite our paper:

```latex
@article{du2024trajagent,
  title={TrajAgent: An LLM-Agent Framework for Trajectory Modeling via Large-and-Small Model Collaboration},
  author={Du, Yuwei and Feng, Jie and Zhao, Jie and Yuan, Jian and Li, Yong},
  journal={arXiv preprint arXiv:2410.20445},
  year={2024}
}
```

## 📞 Contact

For questions, please contact us through:
- Submit an Issue
- Send email to [hiimingwei@gmail.com]

---

**Note**: Please ensure all environment variables and paths are correctly configured before use, and adjust relevant parameters according to specific needs.
