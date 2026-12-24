from types import SimpleNamespace as NS

import pytest

from harness.llm_provider import OpenAICompatibleProvider
from harness.token_budget import TokenBudget, outer_usage, request_budget
from traj_rsi import proposer
from traj_rsi.prompt_evidence import link_trials, pack_decisions


def test_role_limits_retry_and_usage(tmp_path, monkeypatch):
    requests = []
    def fake(request, endpoint, timeout, *, waits, thinking):
        requests.append((request, thinking))
        truncated = len(requests) == 1
        message = NS(content="" if truncated else "{}", tool_calls=[])
        choice = NS(message=message, finish_reason="length" if truncated else "stop")
        return NS(choices=[choice], usage=NS(prompt_tokens=400, completion_tokens=100)), 1, None

    monkeypatch.setattr(proposer, "create_with_fallback", fake)
    options = {"max_tokens": 4096, "token_budget": {"inner_max_tokens": 900}, "seed": 7}
    provider = OpenAICompatibleProvider("fake", extra_body=options)
    assert provider.max_tokens == 900 and provider.extra_body == {"seed": 7}
    log = tmp_path / "calls.jsonl"
    for kind, attempt in (("outer_proposer", 1), ("outer_proposer", 2), ("trajectory_diagnosis", 1)):
        result = proposer.call_proposer_llm([{"role": "user", "content": "hello"}], "fake",
            extra_body=options, log=log, context=dict(kind=kind, round=2, attempt=attempt,
                retry_reason="Output truncated" if attempt == 2 else None))
        assert result.startswith("Truncated response") == (len(requests) == 1)
    assert [(r["max_tokens"], t) for r, t in requests] == [(32768, True), (32768, False), (16384, True)]
    assert all(r["extra_body"] == {"seed": 7} for r, _ in requests)
    stats = outer_usage(log)["2"]["outer_proposer"]
    assert stats["calls"] == 2 and stats["truncated"] == stats["retries"] == 1
    assert stats["input_tokens"] == 800 and stats["output_tokens"] == 200
    assert stats["estimated_input_tokens"] > 0


def test_budget_does_not_clip_evidence():
    messages = [{"content": "one two " * 1000}]
    bounds = TokenBudget(context_window=4096, proposer_input_target=100)
    budget = request_budget(messages, bounds, "proposer")
    assert budget["over_target"] and 512 <= budget["requested_output_tokens"] < 4096
    with pytest.raises(RuntimeError, match="No trajectory was clipped"):
        request_budget(messages, TokenBudget(context_window=1024), "proposer")
    assert len(messages[0]["content"]) == 8000


def test_compact_storage_retains_every_step_and_links_only_matching_run():
    rows = [dict(case=f"C{i}", run_id=str(i), decisions=[
        dict(turn=j, stage="po", parent_exp_id="p", reason=f"{i}-{j}", rule_id=None,
             effective_changes=[dict(parameter="size", before=2, after=4)],
             inner_feedback=dict(gain=.5), outer_feedback=dict(gain=-.4), feedback_consistent=False)
        for j in range(1, 5)]) for i in range(24)]
    packed = pack_decisions(dict(trajectory_contrasts=rows))
    recovered = [dict(row, decisions=[dict(zip(packed["decision_columns"], step))
                 for step in row["decisions"]]) for row in packed["trajectory_contrasts"]]
    assert recovered == rows
    evidence = [dict(run_id=i, trials=[dict(stage="po", turn=1)]) for i in ("0", "other")]
    link_trials(evidence, rows)
    assert not evidence[0]["trials"] and evidence[0]["see_case"] == "C0"
    assert evidence[1]["trials"]
