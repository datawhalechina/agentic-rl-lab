"""Checkpoint recovery tests: all cloud calls and environments are replaced."""

from contextlib import ExitStack
import copy
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_experiment import FakeEnvironment, FakeSampler, FakeTokenizer, synthetic_dataset
from analysis import training_budgets
from disk_log import UpdateLog
from experiment import sha256
import train


class Future:
    def __init__(self, value): self.value = value
    def result(self): return self.value


class Client:
    def __init__(self, fail_at=None):
        self.calls = 0
        self.optimizations = 0
        self.fail_at = fail_at

    def get_tokenizer(self): return FakeTokenizer()
    def save_weights_and_get_sampling_client(self):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("synthetic connection failure")
        return FakeSampler()
    def forward_backward(self, data, **kwargs):
        return Future(SimpleNamespace(metrics={"loss_mean": 0.1}))
    def optim_step(self, params):
        self.optimizations += 1
        return Future(None)
    def save_state(self, name):
        return Future(SimpleNamespace(path=f"trio://fake/weights/{name}"))
    def save_weights_for_sampler(self, name):
        return Future(SimpleNamespace(path=f"trio://fake/sampler_weights/{name}"))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        synthetic_dataset(self.root / "data")
        source = self.root / "data/json_2.1.1/train/synthetic"
        for name in ("second", "third", "fourth"):
            shutil.copytree(source, source.with_name(name))
        self.parent_path = self.root / "parent/run.json"
        self.stack = self.enterContext(ExitStack())
        self.stack.enter_context(patch("rollout.ALFWorldGroup", FakeEnvironment))
        self.stack.enter_context(patch("train.swanlab.init"))
        self.log = self.stack.enter_context(patch("train.swanlab.log"))
        self.stack.enter_context(patch("train.swanlab.finish"))
        self.service = SimpleNamespace(
            create_lora_training_client=Mock(return_value=Client(fail_at=4)),
            create_training_client_from_state_with_optimizer=Mock(return_value=Client()),
        )
        self.factory = self.stack.enter_context(patch("train.trio.ServiceClient", return_value=self.service))
        args = train.parse_args([
            "--data-root", str(self.root / "data"), "--output-dir", str(self.parent_path.parent),
            "--run-name", "original", "--max-steps", "5", "--games-per-batch", "1",
            "--group-size", "2", "--save-every", "2", "--swanlab-mode", "disabled",
            "--gamma", "0.8", "--checkpoint-steps", "1",
        ])
        with self.assertRaisesRegex(RuntimeError, "synthetic connection failure"):
            train.main(args)
        self.parent = json.loads(self.parent_path.read_text())
        self.assertEqual(self.parent["completed_updates"], 3)
        self.assertEqual(self.parent["checkpoints"][-1]["update"], 2)
        self.factory.reset_mock()
        self.service.create_lora_training_client.reset_mock()
        self.log.reset_mock()

    def args(self, *extra, selector=("--resume-step", "2")):
        return train.parse_args([
            "--resume-manifest", str(self.parent_path), *selector,
            "--output-dir", str(self.root / "continued"), "--run-name", "continued", *extra,
        ])

    def test_resume_restores_checkpoint_and_continues_game_order_and_counters(self):
        before = {p: sha256(p) for p in self.parent_path.parent.iterdir() if p.is_file()}
        args = self.args()
        self.assertEqual((args.gamma, args.max_steps, args.group_size), (0.8, 5, 2))
        train.main(args)
        self.service.create_lora_training_client.assert_not_called()
        self.service.create_training_client_from_state_with_optimizer.assert_called_once_with(
            path=self.parent["checkpoints"][-1]["state"])
        result = json.loads((args.output_dir / "run.json").read_text())
        self.assertEqual((result["status"], result["completed_updates"], result["optimizer_updates"]),
                         ("completed", 5, 5))
        self.assertEqual(result["resume"]["discarded_completed_updates"], 1)
        self.assertEqual(self.service.create_training_client_from_state_with_optimizer.return_value.optimizations, 3)
        rows = [json.loads(line) for line in (args.output_dir / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([r["update"] for r in rows], [1, 2, 3, 4, 5])
        order = self.parent["game_order"]
        self.assertEqual([r["game_ids"] for r in rows], [[order[i % 4]] for i in range(5)])
        self.assertEqual(rows[0]["trace_file"], str(self.parent_path.with_name("training_trace.json").resolve()))
        for name in ("training_trace.json", "rollout_samples.json"):
            records = json.loads((args.output_dir / name).read_text())["updates"]
            self.assertEqual([r["update"] for r in records], [3, 4, 5])
        samples = json.loads((args.output_dir / "rollout_samples.json").read_text())["updates"]
        self.assertEqual(samples[0]["sampled_after_optimizer_updates"], 2)
        self.assertTrue(samples[0]["trajectories"][0]["trajectory_id"].startswith("u3:"))
        self.assertEqual([call.kwargs["step"] for call in self.log.call_args_list], [2, 3, 4])
        self.assertEqual({p: sha256(p) for p in before}, before)
        budgets = training_budgets({"continued": args.output_dir / "run.json"})
        self.assertEqual(budgets["continued"]["iterations"], 5)
        self.assertEqual(budgets["continued"]["optimizer_updates"], 5)
        self.assertEqual(budgets["continued"]["recovery"][0]["discarded_completed_updates"], 1)

    def test_dry_run_checks_without_creating_output_or_cloud_client(self):
        with patch("builtins.print"):
            train.main(self.args("--dry-run"))
        self.factory.assert_not_called()
        self.assertFalse((self.root / "continued").exists())

    def test_configuration_data_code_and_package_mismatches_fail_before_cloud(self):
        for option, value in (("--gamma", "0.95"), ("--group-size", "8"), ("--algorithm", "grpo")):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "configuration differs"):
                train.main(self.args(option, value))
        for area, key in (("source_sha256", "reward.py"), ("versions", "pytrio")):
            changed = copy.deepcopy(self.parent)
            changed["provenance"][area][key] = "different"
            self.parent_path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "differs"):
                train.main(self.args())
        self.parent_path.write_text(json.dumps(self.parent))
        game = next((self.root / "data/json_2.1.1/train").glob("*/game.tw-pddl"))
        game.write_text('{"solvable":true,"changed":true}')
        with self.assertRaisesRegex(ValueError, "data content"):
            train.main(self.args())
        self.factory.assert_not_called()

    def test_explicit_source_change_records_hashes_and_analysis_annotation(self):
        current_hash = self.parent["provenance"]["source_sha256"]["protocol.py"]
        self.parent["provenance"]["source_sha256"]["protocol.py"] = "old-parser-hash"
        self.parent_path.write_text(json.dumps(self.parent))
        with self.assertRaisesRegex(ValueError, "implementation differs: protocol.py"):
            train.main(self.args())
        self.factory.assert_not_called()
        args = self.args("--resume-allow-source-change", "protocol.py")
        train.main(args)
        result = json.loads((args.output_dir / "run.json").read_text())
        changes = result["resume"]["accepted_source_changes"]
        self.assertEqual(changes, {"protocol.py": {
            "before_sha256": "old-parser-hash", "after_sha256": current_hash,
        }})
        self.assertEqual(json.loads(self.parent_path.read_text())["provenance"]["source_sha256"]["protocol.py"],
                         "old-parser-hash")
        budgets = training_budgets({"continued": args.output_dir / "run.json"})["continued"]
        self.assertTrue(budgets["implementation_changed_during_training"])
        self.assertEqual(budgets["recovery"][0]["accepted_source_changes"], changes)

    def test_source_allowance_does_not_disable_other_preflight_checks(self):
        for area, key in (("source_sha256", "reward.py"), ("versions", "pytrio")):
            changed = copy.deepcopy(self.parent)
            changed["provenance"]["source_sha256"]["protocol.py"] = "old-parser-hash"
            changed["provenance"][area][key] = "different"
            self.parent_path.write_text(json.dumps(changed))
            with self.subTest(area=area), self.assertRaisesRegex(ValueError, "differs"):
                train.main(self.args("--resume-allow-source-change", "protocol.py"))
        self.parent_path.write_text(json.dumps(self.parent))
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            train.main(self.args("--resume-allow-source-change", "protocol.py", "--gamma", "0.2"))
        self.factory.assert_not_called()

    def test_source_allowance_is_not_inherited_and_requires_manifest(self):
        self.parent["config"]["resume_allow_source_change"] = ["protocol.py"]
        self.parent["provenance"]["source_sha256"]["protocol.py"] = "old-parser-hash"
        self.parent_path.write_text(json.dumps(self.parent))
        self.assertEqual(self.args().resume_allow_source_change, [])
        with self.assertRaisesRegex(ValueError, "implementation differs"):
            train.main(self.args())
        with self.assertRaisesRegex(ValueError, "requires resume-manifest"):
            train.parse_args(["--resume-allow-source-change", "protocol.py"])
        self.factory.assert_not_called()

    def test_source_allowance_does_not_accept_missing_fingerprints(self):
        del self.parent["provenance"]["source_sha256"]["protocol.py"]
        self.parent_path.write_text(json.dumps(self.parent))
        with self.assertRaisesRegex(ValueError, "fingerprint missing"):
            train.main(self.args("--resume-allow-source-change", "protocol.py"))
        self.factory.assert_not_called()

    def test_invalid_checkpoint_and_existing_parent_directory_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "No saved checkpoint"):
            train.main(self.args("--resume-step", "3"))
        with self.assertRaisesRegex(ValueError, "new output directory"):
            train.main(self.args("--output-dir", str(self.parent_path.parent)))
        self.parent["checkpoints"][-1]["state"] = self.parent["checkpoints"][-1]["sampler_weights"]
        self.parent_path.write_text(json.dumps(self.parent))
        with self.assertRaisesRegex(ValueError, "Train state"):
            train.main(self.args())
        self.factory.assert_not_called()

    def test_missing_metric_prefix_is_not_silently_reconstructed(self):
        path = self.parent_path.with_name("metrics.jsonl")
        path.write_text(path.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(ValueError, "metric history is incomplete"):
            train.main(self.args())
        self.factory.assert_not_called()

    def test_failed_runs_save_traceback_locally(self):
        self.assertEqual(self.parent["status"], "failed")
        self.assertEqual(self.parent["error"]["type"], "RuntimeError")
        self.assertIn("synthetic connection failure", self.parent_path.with_name("error.log").read_text())

    def test_restore_failure_is_recorded_without_starting_training(self):
        self.service.create_training_client_from_state_with_optimizer.side_effect = RuntimeError("checkpoint unavailable")
        with self.assertRaisesRegex(RuntimeError, "checkpoint unavailable"):
            train.main(self.args())
        output = self.root / "continued"
        run = json.loads((output / "run.json").read_text())
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["completed_updates"], 2)
        self.assertIn("checkpoint unavailable", (output / "error.log").read_text())
        self.log.assert_not_called()

    def test_normal_training_without_resume_starts_from_base(self):
        self.service.create_lora_training_client.return_value = Client()
        args = train.parse_args([
            "--algorithm", "grpo", "--data-root", str(self.root / "data"),
            "--output-dir", str(self.root / "normal"), "--max-steps", "1",
            "--games-per-batch", "1", "--group-size", "2", "--swanlab-mode", "disabled",
        ])
        self.assertIsNone(args.resume_manifest)
        train.main(args)
        self.service.create_lora_training_client.assert_called_once_with(
            base_model=args.base_model, rank=args.lora_rank, seed=args.seed)
        self.service.create_training_client_from_state_with_optimizer.assert_not_called()
        run = json.loads((args.output_dir / "run.json").read_text())
        self.assertNotIn("resume", run)
        self.assertEqual(run["completed_updates"], 1)
        self.assertEqual([c.kwargs["step"] for c in self.log.call_args_list], [0])

    def test_user_can_choose_an_earlier_saved_step_and_new_endpoint(self):
        args = self.args("--resume-step", "1", "--max-steps", "4", "--save-every", "1")
        train.main(args)
        self.service.create_training_client_from_state_with_optimizer.assert_called_once_with(
            path=self.parent["checkpoints"][0]["state"])
        run = json.loads((args.output_dir / "run.json").read_text())
        self.assertEqual((run["resume"]["checkpoint_update"], run["completed_updates"]), (1, 4))
        self.assertEqual([c.kwargs["step"] for c in self.log.call_args_list], [1, 2, 3])
        self.assertEqual({c["update"] for c in run["checkpoints"]}, {1, 2, 3, 4})

    def test_user_can_select_checkpoint_by_exact_train_uri(self):
        state = self.parent["checkpoints"][0]["state"]
        args = self.args("--resume-state", state, "--dry-run", selector=())
        with patch("builtins.print") as printer:
            train.main(args)
        plan = json.loads(printer.call_args.args[0])
        self.assertEqual((plan["resume"]["checkpoint_update"], plan["resume"]["state"]), (1, state))
        self.factory.assert_not_called()
        with self.assertRaisesRegex(ValueError, "No saved checkpoint"):
            train.main(self.args("--resume-state", "trio://different/weights/unknown", selector=()))

    def test_default_selection_uses_latest_saved_checkpoint(self):
        with patch("builtins.print") as printer:
            train.main(self.args("--dry-run", selector=()))
        plan = json.loads(printer.call_args.args[0])
        self.assertEqual(plan["resume"]["checkpoint_update"], 2)
        self.assertEqual(plan["resume"]["optimizer_updates"], 2)

    def test_checkpoint_listing_does_not_load_data_or_start_cloud_client(self):
        args = self.args("--list-checkpoints", "--data-root", "/nonexistent/data", selector=())
        with patch("train.shuffled_games") as load_data, patch("builtins.print") as printer:
            train.main(args)
        load_data.assert_not_called()
        self.factory.assert_not_called()
        self.assertFalse(args.output_dir.exists())
        output = "\n".join(str(c.args[0]) for c in printer.call_args_list)
        for checkpoint in self.parent["checkpoints"]:
            self.assertIn(checkpoint["state"], output)

    def test_conflicting_checkpoint_selectors_and_missing_manifest_are_rejected(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.args("--resume-state", self.parent["checkpoints"][0]["state"])
        for flags in (["--resume-state", "trio://fake/weights/test"], ["--list-checkpoints"]):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "require resume-manifest"):
                train.parse_args(flags)


class ContinuedLogTests(unittest.TestCase):
    def test_new_segment_is_valid_json_and_keeps_global_step_numbers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log.json"
            writer = UpdateLog(path, {}, start_update=100)
            writer.append({"update": 101, "status": "prepared"})
            writer.replace_last({"update": 101, "status": "completed"})
            writer.append({"update": 102})
            self.assertEqual([r["update"] for r in json.loads(path.read_text())["updates"]], [101, 102])
            with self.assertRaises(ValueError):
                writer.append({"update": 104})


if __name__ == "__main__":
    unittest.main()
