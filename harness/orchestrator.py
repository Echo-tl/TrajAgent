from .env_runner import EnvRunner, ExecutionError
from .experiment_tools import install_experiment_tools
from .libcity_backend import LibCityTrajectoryBackend
from .sequence_backend import (
    RecoveryBackend, GenerationBackend, TrajGPTBackend, TravelTimeBackend,
    GETNextBackend, S2TULBackend, TrajCLBackend, MHSABackend, STHRBackend,
    MMSTGEDBackend, MobilityGPTBackend, VOLUNTEERBackend, CACSRBackend, MMTECBackend,
)
from .loop import UnifiedAgentLoop
from .schemas import EmptyArgs, Stage, ToolResult, da_operator_names, effective_mode
from .state import RunState, write_json
from .tool_base import Tool, ToolRegistry


BACKENDS = {
    "travel_time": TravelTimeBackend, "recovery": RecoveryBackend, "generation": GenerationBackend,
    "trajgpt": TrajGPTBackend, "getnext": GETNextBackend, "s2tul": S2TULBackend, "trajcl": TrajCLBackend,
    "mhsa": MHSABackend, "sthr": STHRBackend, "mmstged": MMSTGEDBackend, "mobilitygpt": MobilityGPTBackend,
    "volunteer": VOLUNTEERBackend, "cacsr": CACSRBackend, "mmtec": MMTECBackend,
    "libcity_trajectory": LibCityTrajectoryBackend,
}

OPTIMIZATION_STAGES = {
    "baseline": (),
    "da": (Stage.OPTIMIZE_DA,),
    "po": (Stage.OPTIMIZE_PO,),
    "joint": (Stage.OPTIMIZE_DA, Stage.OPTIMIZE_PO),
}

OPTIMIZATION_POLICIES = {
    Stage.OPTIMIZE_DA: ("try_augmentation", "Explore augmentation of training data."),
    Stage.OPTIMIZE_PO: ("try_parameters", "Explore valid hyperparameters. The data comes from the best prior validation run."),
}


class HarnessOrchestrator:
    def __init__(self, task, config, profile, model_profile, provider):
        self.effective_mode = effective_mode(task.mode, config.policy)
        self.state = RunState(task, config)
        self.profile = profile
        self.runner = EnvRunner(self.state)
        self.registry = ToolRegistry(self.state)
        self.loop = UnifiedAgentLoop(self.state, self.registry, self.runner, provider)
        self.model_profile = model_profile

    def _register_tools(self):
        state = self.state
        backend = BACKENDS[self.profile["backend"]](state, self.runner, self.profile, self.model_profile)
        if Stage.OPTIMIZE_DA in OPTIMIZATION_STAGES[self.effective_mode] and backend.augmentation is None:
            raise ValueError("This backend has no data augmentation tool.")

        def stage_format(_):
            path = backend.format_data()
            return ToolResult(summary="Validated model input.", artifacts={"csv" if path.suffix == ".csv" else "manifest": state.relative(path)})

        def stage_preprocess(_):
            stats, artifacts = backend.preprocess()
            return ToolResult(summary="Prepared training inputs.", data=stats, artifacts=artifacts)

        self.registry.register(Tool("stage_formatted_data", "Validate and stage the formatted dataset.",
                                    EmptyArgs, stage_format))
        self.registry.register(Tool("run_preprocess", "Run the original trajectory preprocessor.",
                                    EmptyArgs, stage_preprocess))
        install_experiment_tools(self.registry, backend, self.model_profile)

    def _invoke_required(self, tool):
        result = self.registry.invoke((tool,), tool, {})
        if not result.ok:
            raise ExecutionError(result.error_type, result.summary)
        return result

    def _run_stage(self, stage, action):
        state = self.state
        state.stage = stage
        state.snapshot()
        if self.runner.remaining() <= 0:
            raise ExecutionError("timeout", "The run exceeded its time budget.")
        state.trace("stage_start")
        action()
        state.trace("stage_end")
        state.snapshot()

    def _report(self):
        state = self.state
        base = next(record for record in state.records if record.stage == Stage.BASELINE)
        best = state.ranked()[0]
        metric = state.task.metric_name
        score = best.validation[metric]
        baseline = base.validation[metric]
        summary = {
            "run_id": state.run_id, "task": state.task.model_dump(mode="json"), "data": state.data["preprocess"],
            **state.policy_links(),
            "metric": metric, "selected_by": "validation",
            "baseline_exp_id": base.exp_id, "baseline_validation": baseline,
            "best_exp_id": best.exp_id, "best_validation": score, "test": best.test,
            "validation_delta": score - baseline,
            "experiment_counts": {status: sum(r.status == status for r in state.records)
                                  for status in ("success", "invalid_params", "train_failed", "timeout")},
        }
        summary["effective_mode"] = self.effective_mode
        summary["da_enabled"] = self.effective_mode in ("joint", "da")
        if Stage.OPTIMIZE_DA in OPTIMIZATION_STAGES[state.task.mode]:
            summary["da_operators"] = list(da_operator_names(state.config.policy))
        if "weights" in best.artifacts:
            summary["best_weights"] = best.artifacts["weights"]
        write_json(state.root / "summary.json", summary)
        state.trace("selection", exp_id=best.exp_id, metric=metric, validation=score)

    def run(self, *, fixed_probe=None):
        state = self.state
        if fixed_probe is not None:
            if state.config.evaluation_purpose != "diagnosis" or self.effective_mode != "po":
                raise ValueError("Fixed probes are restricted to PO diagnosis.")
            state.fixed_probe = fixed_probe

        def plan():
            state.data["mode"] = state.task.mode

        def select_model():
            self._register_tools()
            state.data["model"] = state.task.model

        def format_dataset():
            state.data["formatted"] = self._invoke_required("stage_formatted_data").artifacts

        def preprocess_dataset():
            result = self._invoke_required("run_preprocess")
            state.data["preprocess"] = result.data
            state.data["preprocessed_artifacts"] = result.artifacts

        try:
            self._run_stage(Stage.PLAN, plan)
            self._run_stage(Stage.SELECT_MODEL, select_model)
            self._run_stage(Stage.FORMAT, format_dataset)
            self._run_stage(Stage.PREPROCESS, preprocess_dataset)
            self._run_stage(Stage.BASELINE, lambda: self._invoke_required("train_baseline"))
            if self.effective_mode != state.task.mode:
                state.trace("stage_skipped", skipped_stage="optimize_da", reason="da_enabled=false")
            for stage in (() if fixed_probe is not None else OPTIMIZATION_STAGES[self.effective_mode]):
                tool, instruction = OPTIMIZATION_POLICIES[stage]
                self._run_stage(stage, lambda: self.loop.run((tool, "finish_stage"), instruction))
            self._run_stage(Stage.CRITIC, self._report)
            state.stage = Stage.DONE
        except (Exception, KeyboardInterrupt) as error:
            message = str(error) or type(error).__name__
            state.trace("error", error_type=getattr(error, "kind", type(error).__name__), summary=message[:1800])
            state.stage = Stage.FAILED
            raise
        finally:
            state.snapshot()
        return state.root
