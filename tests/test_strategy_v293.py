"""Evidence from the same freeze must remain distinguishable from prior strategy lessons."""
from types import SimpleNamespace

import pytest

from traj_rsi.frozen_evidence import build_profile, memory_view, validate_memory


def entry(eid, grade="A", direction="positive", parent="p", usage=None, after=2):
    item = dict(experience_id=eid, evidence_grade=grade, direction=direction, source="distilled",
                supporting_seeds=3, mean_support_gain=.1, usage=usage or {},
                action=dict(changes=[dict(parameter=eid.split("-")[0], before=1, after=after)]))
    return SimpleNamespace(experience_id=eid, evidence_grade=grade,
                           conditions=dict(parent_config_sha256=parent),
                           prompt_item=lambda: dict(item))


def profile(entries, prior=None):
    return dict(build_profile(entries, {}, prior, {}, {}, {}), sha256="frozen")


def test_strata_cover_minorities_and_do_not_recommend_negative_examples():
    entries = [entry(f"ordinary{i}") for i in range(30)]
    entries += [entry("gradeB", "B"), entry("warning", direction="negative"),
                entry("unused", usage=dict(applicable_count=3)),
                entry("low", usage=dict(injections=5, cited_matches=2, mean_cited_match_gain=-.1)),
                entry("lr-up"), entry("lr-down", "B", after=0), entry("excluded", "C")]
    p = profile(entries)
    assert p["summary"]["admitted"] == 36
    assert p["summary"]["strata"]["conflict"] == 2
    assert p["summary"]["reliability"]["A"]["paired_win_rate"] is None
    assert p["summary"]["historical_usage"]["matched_fraction"] is None
    assert p["summary"]["grade_changes"] is None
    assert len(p["examples"]) == 36
    tags = {e["experience_id"]: e["strata"] for e in p["examples"]}
    assert "excluded" not in tags
    assert "warning" in tags["warning"] and "reliable" not in tags["warning"]
    assert "unused" in tags["unused"] and "low_return" in tags["low"]
    assert {"uncertain", "conflict", "reliable"} <= {t for row in tags.values() for t in row}
    for stage in ("mutation", "evidence", "innovation", "critic"):
        view = memory_view(p, stage, budget=1200)
        assert 4 < len(view["examples"]) < 36
        assert view["sha256"] == "frozen"
        with pytest.raises(ValueError):
            validate_memory([], view)
        hidden = set(tags) - {item["experience_id"] for item in view["examples"]}
        with pytest.raises(ValueError):
            validate_memory([next(iter(hidden))], view)


def test_small_library_direct_view_and_grade_transitions():
    entries = [entry("lr-up", usage=dict(paired_wins=2, paired_losses=1, paired_ties=1)),
               entry("lr-down", "B", parent="other", after=0), entry("new")]
    p = profile(entries, {"lr-up": "B", "lr-down": "A", "gone": "B"})
    s = p["summary"]
    assert s["conflict_fraction"] == 0
    assert s["grade_changes"] == dict(new_A=1, new_B=0, B_to_A=1, A_to_B=1, removed=1)
    assert s["reliability"]["A"] == dict(paired_count=4, paired_win_rate=.5)
    assert "examples" not in memory_view(p, "plan")
    for stage in ("mutation", "evidence", "innovation", "critic"):
        assert {e["experience_id"] for e in memory_view(p, stage)["examples"]} == {"lr-up", "lr-down", "new"}


def test_empty_library_has_no_fabricated_evidence():
    p = memory_view(profile([]), "evidence")
    assert p["examples"] == [] and p["summary"]["conflict_fraction"] is None
    validate_memory([], p)
    with pytest.raises(ValueError):
        validate_memory(["invented"], p)
