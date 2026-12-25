# TrajRSI: Self-Improving Hyperparameter Search for Trajectory Models

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

TrajRSI extends TrajAgent with two nested loops:

- **Inner loop.** An LLM tunes one trajectory model. Each search has four turns by default: change
  parameters, train, read the inner validation score, decide the next change.
- **Outer loop.** A second LLM role reads those searches and improves how the inner loop decides. It
  produces a **policy** (search rules and guidance), while measured edits are distilled into **memory**.

A policy says how to search. Memory says what specific edits did.

## What changed since V1

V1 is commit `3a1b521`. This version keeps its overall flow: seeded exploration, diagnosis, up to three
proposals, full-search competition, recheck on new seeds, and memory write-back. It changes how each step decides.

| Step | V1 | This version |
|-|-|-|
| Acceptance | The recheck alone decided: a majority of three seeds and a mean gain above one standard error | Positive mean gain on the new seeds, and a mean gain over all six competition and recheck pairs above two standard errors |
| Recheck | The top candidate was always rechecked | Only a candidate that beat the reference is rechecked, and its budget is reserved in advance |
| Paired comparison | Reference and candidate queried the LLM independently on every turn | A candidate repeats the reference decisions until its policy first changes the decision context |
| Tuning parent | Every edit started from the fixed baseline | Edits start from the best configuration so far |
| Rejected tuning calls | An invalid or duplicate edit used up the turn | The error is returned once, and the call can be corrected within the turn |
| Evidence for proposals | Could describe searches made before memory was updated | The kept policy searches three separate seeds whenever memory was rewritten, before diagnosis |
| Proposal check | A rule that changed nothing could still go to training | Proposals are replayed on recorded decisions and returned if they would change none of them |
| Proposer slots | Three slots shared one prompt, and one abstention closed the pool | The slots repair a failure, design a whole strategy and explore. Each may abstain alone |

**Memory**

- Each trial is also compared with every earlier configuration that differs in one parameter. A harmful
  addition no longer looks like a gain because it still beats the baseline.
- An edit that agrees across at least two parent configurations and three seeds becomes a general rule.
- Retrieval is ordered for the best configuration so far and skips edits that were already tried.
- Rounds without a new policy still add evidence.

**Reliability and speed**

- The run waits up to 24 hours for a top-up when the API balance is exhausted (HTTP 402).
- One failed exploration branch no longer ends the study.
- MulT-TTE prepares its inputs in batches.

### Results so far

Sealed test, policy and memory both enabled, mean of three seeds:

| Task | Metric | V1 | Later revision |
|-|-|-|-|
| S2TUL, Foursquare NewYork | Acc@5 | 0.8105 | 0.8170 |
| TrajCL, Porto | Hit@5 | 0.9625 | 0.9687 |

- The later scores come from development revisions between V1 and this commit. The current commit has
  not completed a full study yet.
- The improvement comes from memory. An evolved policy helped TrajCL when memory was off (0.9030 to 0.9448)
  but added nothing on top of memory. The S2TUL run accepted no new policy.
- With three seeds and gains below 0.01, these numbers indicate a direction and do not settle it.

## How a study runs

```mermaid
flowchart TD
    A[Initial searches on 3 seeds, plus 2 exploration branches] --> B{Memory rewritten since the last search?}
    B -- yes --> C[Search 3 separate seeds with the kept policy and new memory]
    B -- no --> D[Diagnose]
    C --> D
    D --> E[Propose: repair, strategy, explore]
    E --> F[Replay on recorded decisions]
    F -- changes nothing --> E
    F -- valid --> G[Competition: full searches on 3 seeds]
    G -- best candidate gains --> H[Recheck on 3 new seeds]
    G -- no gain --> J[Keep the policy]
    H -- passes the gate --> I[Accept the policy]
    H -- fails --> J
    I --> K[Write back memory]
    J --> K
    K -- up to 3 rounds --> B
    K --> L[Freeze policy and memory for the final test]
```

## Quick start

Requires Python 3.9 or later, Pydantic 2, `openai`, and the training dependencies of the selected model.

```bash
export TRAJAGENT_LLM_BASE_URL=https://your-endpoint
export TRAJAGENT_LLM_API_KEY=...
```

Run a study:

```bash
python cli.py evolve --model S2TUL --dataset foursquare --city NewYork --mode po \
  --llm-model MODEL --data-root /path/to/data --gpu-id 0 --output-dir runs/s2tul
```

For TrajCL use `--model TrajCL --dataset porto --city Porto`. `--parallel` sets how many trainings share
the GPU, and `--search-turns` sets the turns per search.

Then run the sealed test on the frozen result. `--ablation` evaluates all four combinations:

```bash
python -m traj_rsi.final --ablation --workflow /path/to/workflow.json --data-root /path/to/data
```

| Arm | Policy | Memory |
|-|-|-|
| A | Initial | Off |
| B | Evolved | Off |
| C | Initial | On |
| D | Evolved | On |

When no new policy was accepted, B reuses A and D reuses C.

A study cannot resume after its process ends. Waiting for an API top-up works only while it is alive.

## Reading the output

| File | Content |
|-|-|
| `workflow.json` | Final status, frozen policy and memory digests |
| `study.json` | Rounds, decisions and remaining training budget |
| `round-NN-candidates.json` | Proposals, rejected attempts, competition and recheck scores |
| `trajectory_diagnosis_round_N.json` | Diagnosis given to the proposer |
| `online_experiences_round_N.json` | Memory after each round |
| `trace.jsonl`, `llm_calls.jsonl` | Every inner decision, and every LLM request and reply |

## Code layout

| Path | Role |
|-|-|
| [`cli.py`](cli.py) | Command line entry |
| [`harness/`](harness) | Inner loop, tools, search rules, memory retrieval, training backends |
| [`traj_rsi/`](traj_rsi) | Diagnosis, proposals, competition, memory write-back, final test |
| [`eval_harness/`](eval_harness) | Fixed suites, case runner, reports |
| [`skills/traj-modeling/`](skills/traj-modeling) | Model catalog and parameter spaces |
| [`UniEnv/`](UniEnv) | Model implementations |
| [`tests/`](tests) | Run with `python -m pytest tests` |

## More documentation

- [Detailed usage reference](docs/usage.md): single runs, other models, evaluation, release and rollback,
  and the original TrajAgent pipeline, data formats and citation
- [Project structure in Chinese](docs/project_structure_zh.md)
