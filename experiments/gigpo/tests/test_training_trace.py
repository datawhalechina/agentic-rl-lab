"""Audit logs must describe the computed advantages and the actual training batch."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_experiment import (
    FakeEnvironment, FakeSampler, FakeTokenizer, synthetic_dataset, trajectory,
)
from advantages import assign_advantages
from training_trace import build_training_trace
import train


def snapshot(batch, *, update=12, algorithm="gigpo", gamma=0.5,
             step_weight=1.0, anchor_mode="observation"):
    assign_advantages(batch, algorithm=algorithm, gamma=gamma,
                      step_weight=step_weight, anchor_mode=anchor_mode)
    datums = train.build_training_datums(batch, max_sequence_tokens=12000)
    before = copy.deepcopy(batch)
    trace = build_training_trace(
        batch, update=update, algorithm=algorithm, gamma=gamma,
        step_weight=step_weight, anchor_mode=anchor_mode,
        selected_trajectories={(item.group_id, item.group_index) for item in datums},
    )
    assert batch == before, "Tracing must not mutate the rollout"
    return json.loads(json.dumps(trace, ensure_ascii=False, allow_nan=False))


class TraceTests(unittest.TestCase):
    def test_cross_step_repeated_visits_and_game_boundaries(self):
        a = trajectory(["入口", "same", "same"], won=True)
        b = trajectory(["same"], branch=1, invalid=(0,))
        c = trajectory(["same"], group="other-game")
        trace = snapshot([a, b, c])
        anchor = next(item for item in trace["anchors"]
                      if item["observation"] == "same" and item["group_id"] == "game")
        self.assertEqual(anchor["size"], 3)
        self.assertEqual(anchor["distinct_trajectories"], 2)
        self.assertEqual(anchor["members"], [
            {"trajectory_id": "u12:t0", "step": 2, "discounted_return": 0.5},
            {"trajectory_id": "u12:t0", "step": 3, "discounted_return": 1.0},
            {"trajectory_id": "u12:t1", "step": 1, "discounted_return": -0.1},
        ])
        self.assertAlmostEqual(anchor["mean_discounted_return"], 1.4 / 3)
        other = trace["trajectories"][2]["steps"][0]
        self.assertNotEqual(other["anchor_id"], anchor["anchor_id"])
        self.assertEqual(other["anchor_group_size"], 1)
        for tr, saved in zip([a, b, c], trace["trajectories"], strict=True):
            for step, logged in zip(tr.steps, saved["steps"], strict=True):
                self.assertEqual(logged["advantage"], step.advantage)
                self.assertEqual(logged["micro_advantage"], step.micro_advantage)
                self.assertAlmostEqual(logged["micro_advantage"],
                                       logged["discounted_return"] - logged["anchor_mean_return"])
                self.assertAlmostEqual(logged["advantage"],
                                       logged["macro_advantage"] + logged["weighted_micro_advantage"])

    def test_stricter_anchor_uses_normalized_action_set(self):
        batch = [trajectory(["same"], won=True), trajectory(["same"], branch=1),
                 trajectory(["same"], branch=2)]
        batch[0].steps[0].admissible_actions = ("b", "a", "b")
        batch[1].steps[0].admissible_actions = ("a", "b")
        batch[2].steps[0].admissible_actions = ("c",)
        trace = snapshot(batch, anchor_mode="observation_actions")
        self.assertEqual(len(trace["anchors"]), 2)
        self.assertEqual(trace["anchors"][0]["key_admissible_actions"], ["a", "b"])
        self.assertEqual(trace["anchors"][0]["size"], 2)
        self.assertEqual(trace["anchors"][1]["size"], 1)

    def test_selection_zero_signal_and_empty_completion_are_distinct(self):
        a = trajectory(["root", "a"], won=True)
        b = trajectory(["root", "b", "c"], won=True, branch=1)
        zero = trajectory(["zero"], group="zero")
        empty = trajectory(["empty"], group="empty")
        empty.steps[0].completion_tokens = []
        empty.steps[0].logprobs = []
        trace = snapshot([a, b, zero, empty])
        self.assertEqual(trace["selected_trajectory_count"], 2)
        selected, _, skipped, no_tokens = trace["trajectories"]
        self.assertTrue(selected["steps"][0]["has_training_signal"])
        self.assertTrue(selected["steps"][1]["included_in_training"])
        self.assertFalse(selected["steps"][1]["has_training_signal"])
        self.assertEqual(skipped["selection_reason"], "all_advantages_zero")
        self.assertFalse(skipped["steps"][0]["included_in_training"])
        self.assertEqual(no_tokens["selection_reason"], "no_assistant_tokens")
        self.assertFalse(no_tokens["steps"][0]["included_in_training"])

    def test_grpo_and_zero_weight_do_not_report_applied_micro_signal(self):
        for algorithm, weight in [("grpo", 1.0), ("gigpo", 0.0)]:
            with self.subTest(algorithm=algorithm):
                trace = snapshot([
                    trajectory(["root", "a"], won=True),
                    trajectory(["root", "b", "c"], won=True, branch=1),
                ], algorithm=algorithm, step_weight=weight)
                self.assertEqual(trace["selected_trajectory_count"], 0)
                for tr in trace["trajectories"]:
                    for step in tr["steps"]:
                        self.assertEqual(step["weighted_micro_advantage"], 0)
                        self.assertFalse(step["has_training_signal"])
                micro = trace["trajectories"][0]["steps"][0]["micro_advantage"]
                self.assertEqual(micro, 0 if algorithm == "grpo" else 0.125)

    def test_repeated_game_occurrences_and_update_ids_are_separate(self):
        a = trajectory(["same"], group="game", won=True)
        b = trajectory(["same"], group="game", branch=1)
        c = trajectory(["same"], group="game")
        c.group_id = "second-occurrence"
        trace = snapshot([a, b, c])
        # Same game ID and branch 0, but only the first occurrence is selected.
        self.assertTrue(trace["trajectories"][0]["selected_for_training"])
        self.assertFalse(trace["trajectories"][2]["selected_for_training"])
        self.assertEqual(len(trace["anchors"]), 2)
        other_update = snapshot([a, b, c], update=13)
        self.assertNotEqual(trace["anchors"][0]["anchor_id"], other_update["anchors"][0]["anchor_id"])
        self.assertNotEqual(trace["trajectories"][0]["trajectory_id"], other_update["trajectories"][0]["trajectory_id"])

    def test_training_writes_completed_skipped_and_unconfirmed_traces(self):
        raw_invalid_answer = '  原样保留："bad format"\\path\n' + '分析文字 ' * 300 + '\n  '

        class RecordingSampler(FakeSampler):
            async def sample_async(self, **kwargs):
                response = await super().sample_async(**kwargs)
                for sequence in response.sequences:
                    if sequence.text == "bad format":
                        sequence.text = raw_invalid_answer
                        sequence.tokens = self.tokenizer.encode(sequence.text)
                        sequence.logprobs = [-0.3] * len(sequence.tokens)
                return response

        class Future:
            def __init__(self, value=None): self.value = value
            def result(self): return self.value

        class Client:
            def __init__(self, samples_path, fail=False):
                self.fail = fail
                self.samples_path = samples_path
                self.saved_updates_at_backward = []
                self.backward_calls = self.optimizer_calls = 0
            def get_tokenizer(self): return FakeTokenizer()
            def save_weights_and_get_sampling_client(self): return RecordingSampler()
            def forward_backward(self, data, **kwargs):
                saved = json.loads(self.samples_path.read_text())
                self.saved_updates_at_backward.append([item["update"] for item in saved["updates"]])
                self.backward_calls += 1
                return Future(SimpleNamespace(metrics={"loss_mean": 0.1}))
            def optim_step(self, params):
                self.optimizer_calls += 1
                if self.fail and self.optimizer_calls == 2:
                    raise RuntimeError("simulated optimizer failure")
                return Future()
            def save_state(self, name): return Future(SimpleNamespace(path=f"trio://fake/state/{name}"))
            def save_weights_for_sampler(self, name): return Future(SimpleNamespace(path=f"trio://fake/weights/{name}"))

        cases = [("completed", "gigpo", "2", False),
                 ("skipped", "grpo", "1", False),
                 ("prepared", "gigpo", "2", True)]
        for status, algorithm, group_size, fail in cases:
            with self.subTest(status=status), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                synthetic_dataset(root / "data")
                client = Client(root / "run/rollout_samples.json", fail=fail)
                service = SimpleNamespace(create_lora_training_client=lambda **kw: client)
                args = train.parse_args([
                    "--data-root", str(root / "data"), "--output-dir", str(root / "run"),
                    "--algorithm", algorithm, "--max-steps", "2", "--games-per-batch", "1",
                    "--group-size", group_size, "--save-every", "0", "--swanlab-mode", "disabled",
                ])
                with patch("train.trio.ServiceClient", return_value=service), \
                     patch("rollout.ALFWorldGroup", FakeEnvironment), \
                     patch("train.swanlab.init"), patch("train.swanlab.log") as swanlab_log, \
                     patch("train.swanlab.finish"):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "simulated optimizer failure"):
                            train.main(args)
                    else:
                        train.main(args)
                run = json.loads((root / "run/run.json").read_text())
                self.assertEqual(run["training_trace"], {"schema_version": 2, "file": "training_trace.json"})
                self.assertEqual(run["rollout_samples"], {"schema_version": 1, "file": "rollout_samples.json"})
                samples = json.loads((root / "run/rollout_samples.json").read_text())
                self.assertEqual(samples["schema_version"], 1)
                self.assertEqual(samples["type"], "training_rollout_samples")
                self.assertEqual(samples["run_name"], args.run_name)
                self.assertEqual([item["update"] for item in samples["updates"]], [1, 2])
                self.assertEqual(
                    client.saved_updates_at_backward,
                    [] if status == "skipped" else [[1], [1, 2]],
                )
                path = root / "run/training_trace.json"
                log = json.loads(path.read_text())
                self.assertEqual(log["schema_version"], 2)
                self.assertEqual(log["type"], "training_comparison_log")
                self.assertEqual(log["run_name"], args.run_name)
                self.assertFalse((root / "run/traces").exists())
                self.assertEqual(len(log["updates"]), 2)
                for update, trace in enumerate(log["updates"], start=1):
                    sample = samples["updates"][update - 1]
                    self.assertEqual(sample["sampled_after_optimizer_updates"],
                                     0 if status == "skipped" else update - 1)
                    self.assertEqual(len(sample["trajectories"]), int(group_size))
                    for full, audit in zip(sample["trajectories"], trace["trajectories"], strict=True):
                        self.assertEqual(full["trajectory_id"], audit["trajectory_id"])
                        self.assertEqual(full["game_id"], audit["game_id"])
                        self.assertEqual(full["group_id"], audit["group_id"])
                        self.assertEqual(full["game_index"], audit["game_index"])
                        self.assertEqual(full["group_index"], audit["group_index"])
                        self.assertEqual([s["step"] for s in full["steps"]],
                                         [s["step"] for s in audit["steps"]])
                        self.assertEqual(
                            [m["content"] for m in full["messages"] if m["role"] == "assistant"],
                            [s["assistant_text"] for s in full["steps"]],
                        )
                        for step in full["steps"]:
                            self.assertEqual(step["assistant_text"], raw_invalid_answer
                                             if not step["valid_format"] else
                                             '<tool_call>{"name":"alfworld_step","arguments":{"action":"open fridge 1"}}</tool_call>')
                            self.assertTrue(step["observation"])
                            self.assertTrue(step["tool_response"])
                    self.assertEqual(sample["trajectories"][0]["steps"][0]["assistant_text"], raw_invalid_answer)
                    self.assertFalse(sample["trajectories"][0]["steps"][0]["valid_format"])
                    self.assertEqual(trace["update"], update)
                    expected_status = "completed" if fail and update == 1 else status
                    self.assertEqual(trace["training_status"], expected_status)
                    expected_steps = None if expected_status == "prepared" else int(expected_status == "completed")
                    self.assertEqual(trace["optimizer_steps"], expected_steps)
                    self.assertEqual(trace["selected_trajectory_count"], 0 if status == "skipped" else 2)
                    self.assertTrue(all(tr["trajectory_id"].startswith(f"u{update}:")
                                        for tr in trace["trajectories"]))
                metrics = [json.loads(line) for line in (root / "run/metrics.jsonl").read_text().splitlines()]
                self.assertEqual([row["update"] for row in metrics], [1] if fail else [1, 2])
                self.assertTrue(all(row["trace_file"] == "training_trace.json" for row in metrics))
                self.assertTrue(all(row["samples_file"] == "rollout_samples.json" for row in metrics))
                self.assertEqual(swanlab_log.call_count, len(metrics))
                diagnostic_fields = (
                    "matched_nonzero_micro_fraction", "informative_anchor_fraction",
                    "noninitial_nonzero_micro_fraction", "macro_abs_mean", "weighted_micro_abs_mean",
                )
                for row, call in zip(metrics, swanlab_log.call_args_list, strict=True):
                    trace = log["updates"][row["update"] - 1]
                    self.assertEqual(call.kwargs["step"], row["update"] - 1)
                    for field in diagnostic_fields:
                        key = f"gigpo/{field}"
                        self.assertEqual(row[key], trace["advantage_stats"][field])
                        self.assertEqual(row[key], call.args[0][key])
                if fail:
                    self.assertEqual(run["status"], "failed")
                else:
                    self.assertEqual(client.optimizer_calls, 0 if status == "skipped" else 2)


if __name__ == "__main__":
    unittest.main()
