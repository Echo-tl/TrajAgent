import pytest

from harness.policy_registry import INITIAL_POLICY, read_json
from harness.state import write_json
from traj_rsi.policy_guard import quarantine, violations
from traj_rsi.trajectory_memory import behavior_metrics


@pytest.mark.parametrize("changes", [
    {"experience_selection_mode": "similarity_first"},
    {"experience_top_k": 4},
    {"retrieval_triggers": []},
    {"da_enabled": False},
    {"tool_description_hint": "从长期记忆中检索最佳配置"},
    {"system_guidance": "Use stored experiences before each decision."},
])
def test_trajectory_policy_keeps_retrieval_fixed(changes):
    from traj_rsi.policy_evidence import citation_error
    proposal = dict(changes=changes, evidence_ids=["T1.1"], counterexample_ids=[],
                    target_behavior={"falsification": "No improvement after switching."})
    assert citation_error(proposal, {"T1.1"})
    proposal["changes"] = {"search_strategy.regressing": "switch_parameter",
                           "system_guidance": "Explore another category after two failed trials."}
    assert citation_error(proposal, {"T1.1"}) is None


@pytest.mark.parametrize("text", ["learning_rate=1e-3", "try batch size 128", "hidden_size within [64,128]",
                                  "学习率设为0.001", "d_embed 32->96", "dropout: .2"])
def test_quarantine(tmp_path, text):
    old = INITIAL_POLICY.model_copy(update={"system_guidance": text, "skip_repeated_po": True,
                                            "tool_description_hint": "Switch after 2 failed trials."})
    path = tmp_path / "registry.json"
    write_json(path, {"current": old.model_dump(mode="json"), "decisions": []})
    new, blocked = quarantine(tmp_path, old)
    assert set(blocked) == {"system_guidance"}
    assert new.skip_repeated_po and not violations(new)
    assert new.parent_policy_version == old.policy_version
    assert read_json(path)["quarantined_policies"][0]["original"]["system_guidance"] == text


def test_behavior_metrics():
    rows = [dict(id=i, selected_config=str(min(i, 3)), steps=[dict(best_gain=i-2)]) for i in range(1, 5)]
    pairs = [dict(reference=1, candidate=3, same_actions=True), dict(reference=2, candidate=4, same_actions=False)]
    result = behavior_metrics([dict(comparisons=pairs, current=rows)])
    assert result["behavior_change_rate"] == 0.5
    assert result["candidate"]["unique_config_ratio"] == 0.5
    assert result["reference"]["best_improvement_rate"] == 0
    assert result["candidate"]["best_improvement_rate"] == 1
