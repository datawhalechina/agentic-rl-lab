import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from data import SearchExample
from eval import main, parse_args
from rollout import rollout_batch


def run_evaluation(output: Path, *, token_budget: int, batch_size: int = 2) -> None:
    examples = [
        SearchExample("nq-7", "2+2", ["4"], "nq"),
        SearchExample("hotpotqa-42", "1+2+3", ["6"], "hotpotqa"),
    ]
    # One token per question byte leaves the second prompt no room at a budget of five.
    sampler = Mock()
    sampler.get_tokenizer.return_value = SimpleNamespace(
        apply_chat_template=lambda messages, **kwargs: list(messages[-1]["content"].encode())
    )
    sampler.sample_async = AsyncMock(
        side_effect=[
            SimpleNamespace(sequences=[SimpleNamespace(tokens=[1], logprobs=[0.0], text=text)])
            for text in ("Answer: 4", "7")
        ]
    )
    argv = [
        "eval.py", "--search-backend", "wikipedia", "--batch-size", str(batch_size),
        "--max-trajectory-tokens", str(token_budget), "--output", str(output),
    ]
    with (
        patch("sys.argv", argv),
        patch("eval.load_examples", return_value=examples),
        patch("eval.EXPECTED_EVAL_SIZE", len(examples)),
        patch("eval.trio.ServiceClient") as service,
    ):
        service.return_value.create_sampling_client.return_value = sampler
        main(parse_args())


def read_records(output: Path) -> list[dict]:
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


class SearchR1EvaluationTests(unittest.TestCase):
    def test_missing_trajectory_keeps_only_complete_batches(self) -> None:
        for batch_size, expected in [(2, []), (1, [("trajectory", "nq-7")])]:
            with self.subTest(batch_size=batch_size), TemporaryDirectory() as directory:
                output = Path(directory) / "eval.jsonl"
                with self.assertRaisesRegex(RuntimeError, r"hotpotqa-42.*1 条轨迹.*实际返回 0 条"):
                    run_evaluation(output, token_budget=5, batch_size=batch_size)
                self.assertEqual(
                    [(row["type"], row.get("id")) for row in read_records(output)], expected
                )

    def test_duplicate_trajectory_cannot_replace_a_missing_question(self) -> None:
        def repeat_first(*args, **kwargs):
            first, _ = rollout_batch(*args, **kwargs)
            return [first, first]

        with TemporaryDirectory() as directory, patch("eval.rollout_batch", repeat_first):
            output = Path(directory) / "eval.jsonl"
            with self.assertRaisesRegex(RuntimeError, r"nq-7.*1 条轨迹.*实际返回 2 条"):
                run_evaluation(output, token_budget=6)
            self.assertEqual(read_records(output), [])

    def test_complete_batch_counts_incorrect_unformatted_answer(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory) / "eval.jsonl"
            run_evaluation(output, token_budget=6)
            first, second, summary = read_records(output)
        self.assertTrue(first["exact_match"])
        self.assertFalse(second["exact_match"])
        self.assertFalse(second["valid_format"])
        self.assertEqual(summary["type"], "summary")
        self.assertEqual(summary["evaluated_examples"], 2)
        self.assertEqual(summary["metrics"]["em/nq"], 1.0)
        self.assertEqual(summary["metrics"]["em/hotpotqa"], 0.0)
        self.assertEqual(summary["metrics"]["em/macro"], 0.5)


if __name__ == "__main__":
    unittest.main()
