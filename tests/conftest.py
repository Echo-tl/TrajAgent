import pytest


@pytest.fixture
def legacy_catalog(monkeypatch):
    """Exercise the archived Joint76 route without enabling it in production."""
    import cli
    from harness import budgets
    from traj_rsi import workflow
    catalog = cli.load_catalog()
    catalog["models"]["DeepMove"]["skill_enabled"] = True
    monkeypatch.setattr(cli, "load_catalog", lambda: catalog)
    monkeypatch.setattr(workflow, "load_catalog", lambda: catalog)
    plans = budgets.registry()
    plans["DeepMove"] = {"foursquare": budgets.Budget(
        status="pending", calibration_epochs=100, formal_epochs=5, screen_epochs=1,
        final_epochs=5, stage_turns=2, screen_turns=1, patience=None)}
    monkeypatch.setattr(budgets, "registry", lambda: plans)
    return catalog
