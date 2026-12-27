import asyncio
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import eval as toolrl
from data import ToolExample


class ToolRLSummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "step20.jsonl"
        self.summary = self.output.with_suffix(".summary.json")
        self.exclude = self.output.with_name("exclude.json")
        self.exclude.write_text('{"excluded": [{"id": "bad"}]}', encoding="utf-8")
        self.argv = ["eval.py", "--output", str(self.output), "--exclude-file", str(self.exclude)]

    def sample(self, n=2):
        answer = "<think>\nok</think>\n<response>ok</response>"
        examples = [ToolExample(key, "", "", answer, False) for key in ("bad", "good")]
        sampler = SimpleNamespace(
            get_tokenizer=lambda: SimpleNamespace(eos_token=None),
            sample_async=AsyncMock(side_effect=[
                SimpleNamespace(sequences=[SimpleNamespace(tokens=[1], text=text)] * n)
                for text in ("invalid", "ok</think>\n<response>ok</response>")
            ]),
        )
        argv = self.argv + [
            "--base-model", "custom", "--model-path", "trio://example/step20",
            "--temperature", "0.8", "--n", "2", "--think-prefill", "--strict-think-newline",
        ]
        with (
            patch("sys.argv", argv),
            patch.object(toolrl, "load_examples", return_value=examples),
            patch.object(toolrl, "build_prompt", return_value=[1]),
            patch.object(toolrl.trio, "ServiceClient") as service,
            redirect_stdout(io.StringIO()),
        ):
            service.return_value.create_sampling_client_async = AsyncMock(return_value=sampler)
            asyncio.run(toolrl.evaluate(toolrl.parse_args()))
        return json.loads(self.summary.read_text(encoding="utf-8"))

    def rebuild(self):
        with (
            patch("sys.argv", self.argv + ["--summarize-only"]),
            patch.object(toolrl.trio, "ServiceClient", side_effect=AssertionError("unexpected sampling")),
            redirect_stdout(io.StringIO()),
        ):
            asyncio.run(toolrl.evaluate(toolrl.parse_args()))
        return json.loads(self.summary.read_text(encoding="utf-8"))

    def test_changed_exclusions_do_not_relabel_a_checkpoint(self):
        first = self.sample()
        raw = self.output.read_bytes()
        self.assertEqual(first["model_path"], "trio://example/step20")
        self.assertEqual(first["n"], 2)
        self.assertEqual(first["clean"]["format_pass_rate"], 1.0)
        self.exclude.write_text('{"excluded": []}', encoding="utf-8")
        self.summary.unlink()
        rebuilt = self.rebuild()
        self.assertEqual(rebuilt, {**first, "excluded_ids": [], "clean": first["all"]})
        self.assertEqual(rebuilt["clean"]["format_pass_rate"], 0.5)
        self.assertEqual(self.output.read_bytes(), raw)

    def test_legacy_rows_use_the_original_summary_or_report_unknown_settings(self):
        first = self.sample()
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row.pop("eval_config", None)
        self.output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.assertEqual(self.rebuild(), first)
        self.summary.unlink()
        unknown = self.rebuild()
        self.assertEqual(unknown["n"], 2)
        self.assertIsNone(unknown["temperature"])
        self.assertIsNone(unknown["think_prefill"])
        self.assertEqual(unknown["all"], first["all"])

    def test_mixed_checkpoints_do_not_replace_the_summary(self):
        self.sample()
        previous = self.summary.read_bytes()
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertIn("eval_config", rows[1])
        rows[1]["eval_config"]["model_path"] = "trio://example/step10"
        self.output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.rebuild()
        self.assertEqual(self.summary.read_bytes(), previous)

    def test_missing_completions_do_not_replace_previous_results(self):
        self.sample()
        previous = self.output.read_bytes(), self.summary.read_bytes()
        with self.assertRaisesRegex(ValueError, "bad"):
            self.sample(n=1)
        self.assertEqual(previous, (self.output.read_bytes(), self.summary.read_bytes()))
