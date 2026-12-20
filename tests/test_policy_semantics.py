"""Offline contract checks. Only the separate --live command makes API requests."""
import json
from typing import get_args

from harness.conditional_policy import BEST_ACTIONS, GUIDANCE, NEUTRAL
from harness.schemas import FailureRecovery, SearchStrategy
from traj_rsi.policy_semantics import semantics
from traj_rsi.proposer import EVOLVABLE_FIELDS, PROPOSER_SYSTEM_SKILL, policy_body
from traj_rsi.semantic_probe import BLIND, CASES, run_case


def test_catalog_tracks_actual_schema_and_dispatch():
    catalog = semantics()
    defaults = policy_body(NEUTRAL)
    assert set(EVOLVABLE_FIELDS) == set(catalog["fields"])
    assert {k: entry["default"] for k, entry in catalog["fields"].items()} == defaults
    actions = set(get_args(FailureRecovery.model_fields["action"].annotation))
    for key, field in SearchStrategy.model_fields.items():
        allowed = get_args(field.annotation)
        assert catalog["search_strategy"][key]["choices"] == allowed
        actions.update(allowed)
    assert actions == set(catalog["actions"]) == set(GUIDANCE) | {"llm_decide"}
    assert actions == {c[2] for c in CASES}
    for action, row in catalog["actions"].items():
        assert (row["enforced_parent"] == "best_overall") == (action in BEST_ACTIONS)
    assert json.loads(PROPOSER_SYSTEM_SKILL.split("POLICY SEMANTICS\n")[1].split("\n\nFORBIDDEN")[0]) == json.loads(json.dumps(catalog))


def test_probe_separates_validity_and_correctness():
    def different_action(messages, **kwargs):
        assert "target" not in json.loads(messages[1]["content"])
        return json.dumps(dict(changes={"search_strategy.initial": "explore"},
                               rationale="Explore", expected_effect="New information"))
    assert run_case(0, "offline", different_action)["first_correct"]
    wrong = run_case(1, "offline", different_action)
    assert wrong["valid"] and not wrong["correct"]


def test_blind_labels_are_accepted_by_real_patch_validator():
    for i, (_, target, _) in enumerate(BLIND, len(CASES)):
        def answer(messages, **kwargs):
            return json.dumps(dict(changes=target, rationale="Example", expected_effect="Check"))
        assert run_case(i, "offline", answer)["first_correct"]
