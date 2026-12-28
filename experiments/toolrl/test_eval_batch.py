import asyncio
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import eval as toolrl
from data import ToolExample


class EvalBatchTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.output = root / "results.jsonl"
        self.summary = self.output.with_suffix(".summary.json")
        self.argv = ["eval.py", "--output", str(self.output), "--exclude-file", str(root / "exclude.json")]
        self.enterContext(redirect_stdout(io.StringIO()))

    def sample(self, *options, ids=("a", "b", "c")):
        async def answer(index, example, *args):
            ok = int(index == 0)
            gen = {"reward": ok, "format_reward": 1, "correct_reward": ok, "exact_match": ok, "num_tokens": 1}
            return {"id": example.id, "has_tool_call": True, "generations": [gen]}

        examples = [ToolExample(key, "", "", "", True) for key in ids]
        with (
            patch("sys.argv", self.argv + ["--limit", "2", *options]),
            patch.object(toolrl, "load_examples", return_value=examples),
            patch.object(toolrl, "evaluate_example", answer),
            patch.object(toolrl.trio, "ServiceClient") as service,
        ):
            self.service = service
            service.return_value.create_sampling_client_async = AsyncMock(return_value=service)
            asyncio.run(toolrl.evaluate(toolrl.parse_args()))
        return [json.loads(line) for line in self.output.read_bytes().splitlines()]

    def rebuild(self, rows):
        self.output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with (
            patch("sys.argv", self.argv + ["--summarize-only"]),
            patch.object(toolrl.trio, "ServiceClient", side_effect=AssertionError("unexpected sampling")),
        ):
            asyncio.run(toolrl.evaluate(toolrl.parse_args()))
        return json.loads(self.summary.read_bytes())["all"]

    def test_rejects_missing_duplicate_and_replaced_ids_before_overwriting(self):
        a, b = self.sample()
        previous = self.summary.read_bytes()
        for rows in ([], [a], [a, b, a], [a, a], [a, {**b, "id": "c"}]):
            with self.subTest(ids=[row["id"] for row in rows]):
                with self.assertRaises(ValueError):
                    self.rebuild(rows)
                self.assertEqual(self.summary.read_bytes(), previous)

    def test_limited_batch_is_self_contained_and_order_independent(self):
        a, b = self.sample(ids=("a", "b", "a"))
        self.summary.unlink()
        with self.assertRaises(ValueError):
            self.rebuild([a])
        self.assertFalse(self.summary.exists())
        metrics = self.rebuild([b, a])
        self.assertEqual(metrics["num_examples"], 2)
        self.assertEqual(metrics["exact_match"], 0.5)

    def test_does_not_mix_runs(self):
        a, _ = self.sample()
        for options in ((), ("--seed", "3"), ("--top-p", "0.7"), ("--max-tokens", "42")):
            _, b = self.sample(*options)
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.rebuild([a, b])

    def test_legacy_rows_check_available_counts_and_reject_duplicates(self):
        rows = self.sample()
        for row in rows:
            row.pop("eval_batch", None)
        summary = json.loads(self.summary.read_bytes())
        summary.pop("eval_batch", None)
        self.summary.write_text(json.dumps(summary), encoding="utf-8")
        self.assertEqual(self.rebuild(rows)["exact_match"], 0.5)
        with self.assertRaises(ValueError):
            self.rebuild(rows[:1])
        self.summary.unlink()
        with self.assertRaises(ValueError):
            self.rebuild([rows[0], rows[0]])
        with self.assertWarns(UserWarning):
            self.assertEqual(self.rebuild(rows)["exact_match"], 0.5)

    def test_damaged_batch_metadata_is_not_legacy(self):
        rows = self.sample()
        previous = self.summary.read_bytes()
        for marker in (None, {}, {"run_id": 3}):
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                self.rebuild([{**row, "eval_batch": marker} for row in rows])
        for row in rows:
            row.pop("eval_batch", None)
        with self.assertRaises(ValueError):
            self.rebuild(rows)
        self.assertEqual(self.summary.read_bytes(), previous)

    def test_duplicate_input_does_not_replace_a_saved_run(self):
        self.sample()
        previous = self.output.read_bytes(), self.summary.read_bytes()
        with self.assertRaises(ValueError):
            self.sample(ids=("a", "a"))
        self.service.assert_not_called()
        self.assertEqual((self.output.read_bytes(), self.summary.read_bytes()), previous)
