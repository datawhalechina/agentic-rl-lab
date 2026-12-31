"""Chunked sampling must preserve the batch; disk logs must not retain history."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import gc
import json
from pathlib import Path
import tempfile
import tracemalloc
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from test_experiment import FakeEnvironment, FakeTokenizer, synthetic_dataset
from analysis import training_budgets
from data import GameExample
from disk_log import UpdateLog
from rollout import RolloutConfig, rollout_batch
import train


class SeededSampler:
    """Request-deterministic outputs independent of cross-game scheduling."""

    def __init__(self, fail_seed=None):
        self.tokenizer = FakeTokenizer()
        self.requests = []
        self.fail_seed = fail_seed

    async def sample_async(self, *, prompt, num_samples, sampling_params, **kwargs):
        seed = sampling_params.seed
        self.requests.append(json.dumps({
            "prompt": prompt.to_ints(), "num_samples": num_samples,
            "params": sampling_params.model_dump(),
        }, sort_keys=True))
        if seed == self.fail_seed:
            raise RuntimeError("simulated sampling failure")
        sequences = []
        for branch in range(num_samples):
            text = ('坏格式\n保留原文' if num_samples > 1 and branch == seed % num_samples
                    else '<tool_call>{"name":"alfworld_step","arguments":{"action":"open fridge 1"}}</tool_call>')
            tokens = self.tokenizer.encode(text)
            sequences.append(SimpleNamespace(
                text=text, tokens=tokens,
                logprobs=[-0.2 - ((seed + branch) % 5) / 100] * len(tokens),
            ))
        return SimpleNamespace(sequences=sequences)


def tracked_environment(*, fail_reset_seed=None):
    tracker = SimpleNamespace(active=0, peak=0, seeds=[], closed=0)

    class Environment(FakeEnvironment):
        def __init__(self, example, group_size, max_steps, **kwargs):
            super().__init__(example, group_size, max_steps, **kwargs)
            self.seed = kwargs["seed"]
            tracker.active += 1
            tracker.peak = max(tracker.peak, tracker.active)
            tracker.seeds.append(self.seed)

        def reset(self):
            if self.seed == fail_reset_seed:
                raise RuntimeError("simulated reset failure")
            return super().reset()

        def close(self):
            if not self.closed:
                tracker.active -= 1
                tracker.closed += 1
            super().close()

    return Environment, tracker


class ChunkedSamplingTests(unittest.TestCase):
    def test_chunking_preserves_requests_trajectories_advantages_and_datums(self):
        # Repeated IDs must remain separate occurrences of a game group.
        examples = [GameExample(f"game-{i % 3}", "train", Path("/fake/game.tw-pddl"),
                                "pick_and_place_simple") for i in range(8)]
        for algorithm in ("grpo", "gigpo"):
            reference = None
            for chunk in (None, 1, 3):
                with self.subTest(algorithm=algorithm, chunk=chunk):
                    sampler = SeededSampler()
                    factory, tracker = tracked_environment()
                    finished = []
                    batch = rollout_batch(
                        sampler, sampler.tokenizer, examples,
                        RolloutConfig(group_size=8, max_steps=3, seed=42,
                                      algorithm=algorithm, games_per_chunk=chunk),
                        environment_factory=factory, progress_callback=finished.append,
                    )
                    self.assertEqual(tracker.peak, chunk or 8)
                    self.assertEqual(tracker.active, 0)
                    self.assertEqual(tracker.closed, 8)
                    self.assertEqual(tracker.seeds, list(range(42, 50)))
                    self.assertEqual(sum(finished), 64)
                    self.assertEqual(len(batch.trajectories), 64)
                    self.assertEqual(batch.advantage_stats.groups, 8)
                    datums = train.build_training_datums(batch.trajectories, max_sequence_tokens=12000)
                    actual = (
                        Counter(sampler.requests), asdict(batch),
                        [item.datum.model_dump() for item in datums],
                    )
                    if reference is None:
                        reference = actual
                    else:
                        self.assertEqual(actual, reference)

    def test_failed_chunk_closes_environments_before_exiting(self):
        examples = [GameExample(str(i), "train", Path("/fake/game.tw-pddl"),
                                "pick_and_place_simple") for i in range(3)]
        for failure in ("sampling", "reset"):
            with self.subTest(failure=failure):
                sampler = SeededSampler(fail_seed=43 if failure == "sampling" else None)
                factory, tracker = tracked_environment(fail_reset_seed=43 if failure == "reset" else None)
                with self.assertRaisesRegex(RuntimeError, f"simulated {failure} failure"):
                    rollout_batch(sampler, sampler.tokenizer, examples,
                                  RolloutConfig(group_size=8, max_steps=3, games_per_chunk=1),
                                  environment_factory=factory)
                self.assertEqual(tracker.seeds, [42, 43])
                self.assertEqual(tracker.peak, 1)
                self.assertEqual(tracker.active, 0)
                self.assertEqual(tracker.closed, 2)

    def test_interrupt_during_chunk_initialization_closes_partial_group(self):
        examples = [GameExample(str(i), "train", Path("/fake/game.tw-pddl"),
                                "pick_and_place_simple") for i in range(3)]
        base, tracker = tracked_environment()

        class InterruptedEnvironment(base):
            def reset(self):
                if self.seed == 43:
                    raise KeyboardInterrupt()
                return super().reset()

        sampler = SeededSampler()
        with self.assertRaises(KeyboardInterrupt):
            rollout_batch(sampler, sampler.tokenizer, examples,
                          RolloutConfig(group_size=8, max_steps=3, games_per_chunk=1),
                          environment_factory=InterruptedEnvironment)
        self.assertEqual(tracker.seeds, [42, 43])
        self.assertEqual(tracker.active, 0)
        self.assertEqual(tracker.closed, 2)

    def test_training_collects_64_before_one_update_and_releases_previous_batch(self):
        test = self
        factory, tracker = tracked_environment()
        previous_batches = []

        def tracked_rollout(*args, **kwargs):
            gc.collect()
            test.assertTrue(all(reference() is None for reference in previous_batches))
            batch = rollout_batch(*args, **kwargs)
            previous_batches.append(weakref.ref(batch))
            return batch

        class Future:
            def __init__(self, value=None): self.value = value
            def result(self): return self.value

        class Client:
            snapshots = backward_calls = optimizer_calls = 0
            def get_tokenizer(self): return FakeTokenizer()
            def save_weights_and_get_sampling_client(self):
                self.snapshots += 1
                test.assertEqual(self.snapshots, self.optimizer_calls + 1)
                return SeededSampler()
            def forward_backward(self, data, **kwargs):
                test.assertEqual(len(data), 64)
                test.assertEqual(tracker.active, 0)
                test.assertEqual(tracker.closed, 8 * (self.optimizer_calls + 1))
                self.backward_calls += 1
                return Future(SimpleNamespace(metrics={"loss_mean": 0.1}))
            def optim_step(self, params):
                self.optimizer_calls += 1
                test.assertEqual(self.backward_calls, self.optimizer_calls)
                return Future()
            def save_state(self, name): return Future(SimpleNamespace(path=f"trio://fake/state/{name}"))
            def save_weights_for_sampler(self, name): return Future(SimpleNamespace(path=f"trio://fake/weights/{name}"))

        for algorithm in ("grpo", "gigpo"):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as folder:
                factory, tracker = tracked_environment()
                previous_batches.clear()
                root = Path(folder)
                synthetic_dataset(root / "data")
                args = train.parse_args([
                    "--algorithm", algorithm, "--data-root", str(root / "data"),
                    "--output-dir", str(root / "run"), "--max-steps", "2",
                    "--save-every", "0", "--swanlab-mode", "disabled",
                ])
                self.assertEqual(args.rollout_games_per_chunk, 1)
                client = Client()
                service = SimpleNamespace(create_lora_training_client=lambda **kw: client)
                with patch("train.trio.ServiceClient", return_value=service), \
                     patch("rollout.ALFWorldGroup", factory), \
                     patch("train.rollout_batch", side_effect=tracked_rollout), \
                     patch("train.swanlab.init"), patch("train.swanlab.log"), patch("train.swanlab.finish"):
                    train.main(args)
                self.assertEqual((client.snapshots, client.backward_calls, client.optimizer_calls), (2, 2, 2))
                self.assertEqual(tracker.peak, 1)
                self.assertTrue(all(reference() is None for reference in previous_batches))
                samples = json.loads((root / "run/rollout_samples.json").read_text())
                traces = json.loads((root / "run/training_trace.json").read_text())
                self.assertEqual([len(row["trajectories"]) for row in samples["updates"]], [64, 64])
                self.assertEqual([row["sampled_after_optimizer_updates"] for row in samples["updates"]], [0, 1])
                self.assertEqual([row["training_status"] for row in traces["updates"]], ["completed", "completed"])
                run_path = root / "run/run.json"
                other = json.loads(run_path.read_text())
                other["config"]["rollout_games_per_chunk"] = 8
                other_path = root / "run/other.json"
                other_path.write_text(json.dumps(other))
                with self.assertRaisesRegex(ValueError, "rollout_games_per_chunk"):
                    training_budgets({"one": run_path, "eight": other_path})


class DiskLogTests(unittest.TestCase):
    def test_json_round_trip_and_replacing_only_last_update(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log.json"
            log = UpdateLog(path, {"schema_version": 2, "run_name": "中文"})
            self.assertEqual(json.loads(path.read_text())["updates"], [])
            log.append({"update": 1, "status": "prepared", "text": '换行\n"引号"\\空白  '})
            first = {"update": 1, "status": "completed", "text": "长文本" * 100}
            log.replace_last(first)
            log.append({"update": 2, "status": "prepared", "text": "很长" * 100})
            second = {"update": 2, "status": "skipped", "text": "短"}
            log.replace_last(second)
            log.append({"update": 3, "status": "completed"})
            saved = json.loads(path.read_text())
            self.assertEqual(saved["run_name"], "中文")
            self.assertEqual(saved["updates"], [first, second, {"update": 3, "status": "completed"}])
            with self.assertRaises(ValueError): log.replace_last(first)
            with self.assertRaises(ValueError): log.append({"update": 5})
            with self.assertRaises(FileExistsError): UpdateLog(path, {})

    def test_failed_serialization_or_publish_preserves_old_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log.json"
            log = UpdateLog(path, {})
            log.append({"update": 1, "status": "prepared"})
            before = path.read_bytes()
            with self.assertRaises(TypeError):
                log.append({"update": 2, "invalid": object()})
            self.assertEqual(path.read_bytes(), before)
            with patch("disk_log.os.replace", side_effect=OSError("simulated disk failure")):
                with self.assertRaises(OSError):
                    log.replace_last({"update": 1, "status": "completed"})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])
            log.replace_last({"update": 1, "status": "completed"})
            log.append({"update": 2})
            self.assertEqual(len(json.loads(path.read_text())["updates"]), 2)

    def test_old_records_are_not_retained_or_loaded_into_memory(self):
        class Record(dict):
            pass

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log.json"
            log = UpdateLog(path, {})
            references = []
            for update in range(1, 21):
                record = Record(update=update, text=str(update) + "x" * (256 * 1024))
                references.append(weakref.ref(record))
                log.append(record)
                del record
            gc.collect()
            self.assertTrue(all(reference() is None for reference in references))
            self.assertGreater(path.stat().st_size, 5 * 1024 * 1024)
            tracemalloc.start()
            try:
                log.append({"update": 21, "text": "last"})
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            # The >5 MiB historical JSON must be copied, not read/parsed whole.
            self.assertLess(peak, 3 * 1024 * 1024)
            saved = json.loads(path.read_text())["updates"]
            self.assertEqual(len(saved), 21)
            self.assertEqual(saved[0]["text"], "1" + "x" * (256 * 1024))


if __name__ == "__main__":
    unittest.main()
