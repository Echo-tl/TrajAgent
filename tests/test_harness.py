import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harness.backend import Augmentation
from harness.env_runner import EnvRunner, ExecutionError
from harness.experience import ExperienceMemory
from harness.llm_provider import (OfflineProvider, OpenAICompatibleProvider, ToolCall,
                                  decode_object_arguments, load_dotenv_file, resolve_api_key)
from harness.memory import Trial
from harness.orchestrator import BACKENDS, HarnessOrchestrator
from harness.schemas import CropArgs, RunConfig, Stage, TaskSpec, ToolResult


PROFILE = {"backend": "fake", "default_augmentation_proposals": [{"length": 3}]}
MODEL = {
    "parameters": {"learning_rate": {"type": "float", "gt": 0, "le": 1}},
    "default_proposals": [{"learning_rate": 0.0005}],
}


class FakeBackend:
    augmentation = Augmentation("Fake crop", CropArgs)

    def __init__(self, state, *_):
        self.state = state
        self.baseline = state.root / "data.json"
        self.training_calls = []
        self.baseline.touch()

    def format_data(self):
        return self.baseline

    def preprocess(self):
        return {"users": 12}, {"sessions": self.state.relative(self.baseline)}

    def augment(self, source, output, action):
        output.write_text("augmented", encoding="utf-8")
        return ToolResult(summary="Cropped", data={"changed_sessions": 3})

    def model_configuration(self, overrides):
        return {"learning_rate": 0.001, **overrides}

    def train(self, exp_id, sessions, overrides):
        path = self.state.root / (exp_id + ".json")
        path.write_text(json.dumps(self.model_configuration(overrides)), encoding="utf-8")
        self.training_calls.append((sessions, overrides))
        augmented = sessions != self.baseline
        score = 0.7 if overrides else 0.6 if augmented else 0.5
        test = 0.1 if augmented else 0.9
        return {"score": score}, {"score": test}, {"sessions": self.state.relative(sessions), "model_config": path.name}


class FeedbackProvider:
    def __init__(self):
        self.contexts = []

    def complete(self, messages, tools, turn, timeout):
        if len(messages) == 2:
            self.contexts.append(json.loads(messages[-1]["content"]))
        if turn == 1:
            return ToolCall("try_parameters", {"overrides": {"learning_rate": -1}})
        return ToolCall("try_parameters", {"overrides": {"learning_rate": 0.0005}})


class HarnessTest(unittest.TestCase):
    def make_harness(self, workspace, mode, provider=None, turns=1, **settings):
        task = TaskSpec(task="task", dataset="dataset", model="model", city="city", mode=mode,
                        metric_name="score", higher_is_better=True)
        config = RunConfig(python=Path(sys.executable), formatted_input=workspace / "input.csv",
                           runs_dir=workspace, stage_turns=turns, timeout_seconds=1, **settings)
        return HarnessOrchestrator(task, config, PROFILE, MODEL, provider or OfflineProvider(PROFILE, MODEL))

    def test_modes_and_validation_only_selection(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(BACKENDS, fake=FakeBackend):
            for mode, count in (("baseline", 1), ("da", 2), ("po", 2), ("joint", 3)):
                with self.subTest(mode=mode):
                    harness = self.make_harness(Path(folder), mode)
                    root = harness.run()
                    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(summary["experiment_counts"]["success"], count)
                    self.assertEqual(summary["best_exp_id"], f"exp-{count:03}")
                    if mode == "joint":
                        da, po = harness.state.records[1:]
                        self.assertEqual(da.artifacts["sessions"], po.artifacts["sessions"])
                        self.assertEqual(po.parent_exp_id, da.exp_id)
                        self.assertEqual(po.augmentation, da.augmentation)
                        self.assertEqual(summary["test"]["score"], 0.1)

    def test_invalid_parameter_reaches_next_turn_without_training(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(BACKENDS, fake=FakeBackend):
            provider = FeedbackProvider()
            harness = self.make_harness(Path(folder), "po", provider, turns=2)
            harness.run()
            self.assertEqual(len(harness.state.records), 2)
            for payload in provider.contexts:
                self.assertEqual(payload["po_parent_configuration"], {"learning_rate": 0.001})
            context = provider.contexts[1]
            self.assertIn("task", context)
            self.assertEqual(context["observations"][0]["error_type"], "validation_error")
            self.assertNotIn("test", context["best"][0])

    def test_opt_in_diagnosis_is_stage_scoped_and_traced(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(BACKENDS, fake=FakeBackend):
            workspace = Path(folder)
            provider = FeedbackProvider()
            provider.model = "qwen"
            diagnostic_path = workspace / "diagnosis.json"
            diagnostic_path.write_text(json.dumps({"schema_version": 1, "findings": [{
                "diagnostic_id": "example", "scope": {"task": "task", "dataset": "dataset", "city": "city",
                "model": "model", "metric": "score", "higher_is_better": True},
                "stage": "optimize_po", "llm_model": "qwen", "module": "po_proposal",
                "observation": "Validation declined.", "hypothesis": "Review the proposal.",
                "suggestion": "Check the parent.", "observation_count": 4, "supporting_partitions": 2,
                "counterexample_count": 0, "evidence": [],
            }]}), encoding="utf-8")
            harness = self.make_harness(workspace, "joint", provider, turns=2, diagnosis_report=diagnostic_path)
            root = harness.run()
            self.assertNotIn("trajectory_diagnostics", provider.contexts[0])
            self.assertEqual(provider.contexts[-1]["trajectory_diagnostics"][0]["diagnostic_id"], "example")
            events = [json.loads(line) for line in (root / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({event["stage"] for event in events if event["event"] == "diagnosis_context"},
                             {"optimize_po"})

    def test_live_working_memory_and_experience_trace(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(BACKENDS, fake=FakeBackend):
            workspace = Path(folder)
            prior = self.make_harness(workspace, "po", evaluation_purpose="diagnosis")
            historical = prior.run()
            provider = FeedbackProvider()
            harness = self.make_harness(workspace, "po", provider, turns=2,
                                        experience_runs=(historical,), target_validation=0.8)
            root = harness.run()
            events = [json.loads(line) for line in (root / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            for turn, context in enumerate(provider.contexts, start=1):
                events_for_step = [event for event in events if event.get("step_id") == f"optimize_po:{turn}"]
                by_name = {event["event"]: event for event in events_for_step}
                self.assertIn("tool_end", by_name)
                memory = context["working_memory"]
                self.assertEqual(memory["turns_remaining"], 3 - turn)
                self.assertAlmostEqual(memory["target_gap"], 0.3)
                retrieved = by_name["experience_retrieval"]
                self.assertEqual(retrieved["injected"], context["retrieved_experience"]["items"])
                trial = retrieved["items"][0]["evidence"][0]["trial"]
                self.assertEqual(trial["run_id"], prior.state.run_id)
                self.assertNotIn("test", trial)
                self.assertEqual(retrieved["trigger"], "stage_entry" if turn == 1 else "tool_error")
            self.assertIsNone(next(event for event in events if event["event"] == "step_result")["exp_id"])
            final_step = [event for event in events if event["event"] == "step_result"][-1]
            self.assertEqual(final_step["exp_id"], "exp-002")
            self.assertEqual(final_step["snapshot"]["best_validation"], 0.7)

    def test_cited_experience_is_linked_to_new_evidence_without_changing_tool_args(self):
        class CitingProvider:
            def complete(self, messages, tools, turn, timeout):
                payload = json.loads(messages[-1]["content"])
                experience = payload["retrieved_experience"]["items"][0]
                return ToolCall("try_parameters", {"overrides": experience["arguments"],
                                                   "experience_ids": [experience["experience_id"], "unknown"]})

        with tempfile.TemporaryDirectory() as folder, patch.dict(BACKENDS, fake=FakeBackend):
            workspace = Path(folder)
            prior = self.make_harness(workspace, "po", evaluation_purpose="diagnosis").run()
            root = self.make_harness(workspace, "po", CitingProvider(), experience_runs=(prior,), evaluation_purpose="diagnosis").run()
            events = [json.loads(line) for line in (root / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            decision = next(event for event in events if event["event"] == "decision")
            feedback = next(event for event in events if event["event"] == "experience_feedback")
            self.assertEqual(decision["arguments"], {"overrides": {"learning_rate": 0.0005}})
            self.assertEqual(decision["snapshot_id"], feedback["snapshot_id"])
            self.assertEqual(len(decision["agent_report"]["cited_experience_ids"]), 1)
            link, = feedback["links"]
            self.assertEqual(link["experience_id"], feedback["learned_experience_id"])
            self.assertTrue(link["agent_cited"] and link["action_matches"])
            self.assertEqual(link["match_type"], "exact")
            ledger = [json.loads(line) for line in (root / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(ledger[-1]["exp_id"], feedback["exp_id"])
            self.assertEqual(ledger[-1]["step_id"], feedback["step_id"])
            catalog = json.loads((root / "experience_memory.json").read_text(encoding="utf-8"))
            self.assertEqual(len(catalog["entries"][0]["evidence"]), 2)
            self.assertEqual(catalog["entries"][0]["validation_status"], "provisional")
            reopened = ExperienceMemory()
            reopened.import_run(root)
            reopened.import_run(prior)
            self.assertEqual(len(next(iter(reopened.entries.values())).evidence), 2)

    def test_experience_status_requires_distinct_partitions_and_preserves_conflict(self):
        task = TaskSpec(task="task", dataset="dataset", model="model", city="city", mode="po",
                        metric_name="score", higher_is_better=True)
        trial = Trial(run_id="first", exp_id="exp-002", stage=Stage.OPTIMIZE_PO, status="success",
                      parent_exp_id="exp-001", arguments={"learning_rate": 0.0005},
                      validation_score=0.7, change_from_parent=0.2)
        memory = ExperienceMemory()
        first_config = {"seed": 1, "epochs": 1, "fixed_partition": {"sha256": "a" * 64}}
        other_config = {**first_config, "fixed_partition": {"sha256": "b" * 64}}
        first = memory.observe(task, trial, first_config)
        self.assertEqual(first.validation_status, "provisional")
        from types import SimpleNamespace
        current = SimpleNamespace(**task.model_dump(), run_id="first", stage=trial.stage,
                                  parent_augmentation=None, problem_type="stage_entry")
        self.assertEqual(memory.retrieve(current), [])
        current.run_id = "other"
        self.assertEqual(memory.retrieve(current), [first])
        repeated = memory.observe(task, trial.model_copy(update={"run_id": "repeat"}), first_config)
        self.assertEqual(repeated.validation_status, "provisional")
        cross_partition = memory.observe(task, trial.model_copy(update={"run_id": "second"}), other_config)
        self.assertEqual(cross_partition.validation_status, "corroborated")
        conflict = memory.observe(task, trial.model_copy(update={"run_id": "third", "validation_score": 0.4,
                                                                 "change_from_parent": -0.1}), other_config)
        self.assertEqual(conflict.validation_status, "mixed")
        self.assertEqual(conflict.experience_id, first.experience_id)

    def test_disabled_retrieval_keeps_working_memory_and_skips_sources(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(BACKENDS, fake=FakeBackend):
            workspace = Path(folder)
            provider = FeedbackProvider()
            harness = self.make_harness(workspace, "po", provider, turns=2,
                                        experience_runs=(workspace / "absent",), experience_retrieval=False)
            root = harness.run()
            self.assertEqual(provider.contexts[1]["working_memory"]["last_error_type"], "validation_error")
            for context in provider.contexts:
                self.assertEqual(context["retrieved_experience"], {"trigger": None, "items": []})
                self.assertNotIn("seconds_remaining", context["working_memory"])
                self.assertNotIn("run_id", context["working_memory"])
            trace = [json.loads(line) for line in (root / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            retrievals = [event for event in trace if event["event"] == "experience_retrieval"]
            self.assertEqual(len(retrievals), 2)
            self.assertTrue(all(not row["enabled"] and not row["items"] for row in retrievals))

    def test_provider_reads_native_and_text_tool_calls(self):
        tools = [{"name": "try_parameters", "description": "", "parameters": {}}]
        messages = [{"role": "system", "content": "policy"}, {"role": "user", "content": "{}"}]

        def reply(content=None, tool_calls=None):
            message = SimpleNamespace(content=content, tool_calls=tool_calls)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                                   usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7))

        native = [SimpleNamespace(function=SimpleNamespace(
            name="try_parameters", arguments='{"overrides": {"learning_rate": 0.0005}}'))]
        cases = (
            ("auto", reply(tool_calls=native), ("try_parameters", "tool_call")),
            ("auto", reply('Sure:\n```json\n{"tool": "try_parameters", "arguments": '
                           '{"overrides": {"dropout_p": 0.3}}}\n```'), ("try_parameters", "text")),
            ("text", reply('{"name": "finish_stage", "parameters": {}}'), ("finish_stage", "text")),
            ("native", reply('{"tool": "finish_stage", "arguments": {}}'), ("", "none")),
            ("auto", reply("I would lower the learning rate."), ("", "none")),
        )
        for mode, response, (name, source) in cases:
            with self.subTest(mode=mode, source=source):
                provider = OpenAICompatibleProvider("fake-model", mode)
                sent = []
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                    create=lambda **request: sent.append(request) or response)))
                module = types.ModuleType("openai")
                module.OpenAI, module.OpenAIError = (lambda **_: client), type("OpenAIError", (Exception,), {})
                with patch.dict(sys.modules, {"openai": module}):
                    call = provider.complete(messages, tools, 1, 30)
                self.assertEqual((call.name, call.source), (name, source))
                self.assertEqual((call.input_tokens, call.output_tokens), (11, 7))
                self.assertEqual("tools" in sent[0], mode != "text")
                self.assertNotEqual(sent[0].get("tool_choice"), "required")
                self.assertEqual("Reply with exactly one JSON object" in sent[0]["messages"][0]["content"],
                                 mode != "native")

    def test_provider_decodes_only_declared_object_arguments(self):
        tools = [{"name": "try_parameters", "parameters": {
            "$defs": {"Overrides": {"type": "object"}},
            "properties": {"overrides": {"$ref": "#/$defs/Overrides"}, "note": {"type": "string"}},
        }}]
        encoded = '{"learning_rate":0.001}'
        self.assertEqual(decode_object_arguments({"overrides": encoded, "note": encoded}, "try_parameters", tools),
                         {"overrides": {"learning_rate": 0.001}, "note": encoded})
        self.assertEqual(decode_object_arguments({"overrides": "[1]"}, "try_parameters", tools), {"overrides": "[1]"})

    def test_missing_tool_call_is_fed_back(self):
        class SilentProvider:
            def complete(self, messages, tools, turn, timeout):
                return ToolCall("", None, source="none")

        with tempfile.TemporaryDirectory() as folder, patch.dict(BACKENDS, fake=FakeBackend):
            harness = self.make_harness(Path(folder), "po", SilentProvider(), turns=2)
            harness.run()
            self.assertEqual(len(harness.state.records), 1)
            trace = (harness.state.root / "trace.jsonl").read_text(encoding="utf-8")
            self.assertIn('"source": "none"', trace)

    def test_runner_enforces_timeout(self):
        with tempfile.TemporaryDirectory() as folder:
            harness = self.make_harness(Path(folder), "baseline")
            runner = EnvRunner(harness.state)
            with self.assertRaises(ExecutionError) as error:
                runner.run(["-c", "import time; time.sleep(10)"], folder, None,
                           Path(folder) / "train.log", train=True)
            self.assertEqual(error.exception.kind, "timeout")

    def test_dotenv_loader_and_nextoken_api_key(self):
        with tempfile.TemporaryDirectory() as folder:
            env_file = Path(folder) / ".env"
            env_file.write_text(
                "# comment\n"
                "TRAJAGENT_LLM_BASE_URL=https://api.nextoken.real-ai.cn/v1\n"
                'export NEX_TOKEN_API_KEY="sk-test-token"\n'
                "EMPTY_KEY=\n",
                encoding="utf-8",
            )
            env = {"EXISTING": "keep"}
            loaded = load_dotenv_file(env_file, environ=env)
            self.assertEqual(loaded["TRAJAGENT_LLM_BASE_URL"], "https://api.nextoken.real-ai.cn/v1")
            self.assertEqual(loaded["NEX_TOKEN_API_KEY"], "sk-test-token")
            self.assertNotIn("EMPTY_KEY", env)
            self.assertEqual(resolve_api_key(env), "sk-test-token")
            env["TRAJAGENT_LLM_API_KEY"] = "sk-override"
            self.assertEqual(resolve_api_key(env), "sk-override")


if __name__ == "__main__":
    unittest.main()
