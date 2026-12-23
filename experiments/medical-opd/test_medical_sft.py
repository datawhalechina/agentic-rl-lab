import argparse
import importlib.util
import sys
import types
import unittest
from pathlib import Path


def load_medical_sft_module():
    module_path = Path(__file__).resolve().parent / "02-medical-sft.py"
    spec = importlib.util.spec_from_file_location("medical_sft_script", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # 兼容未安装 swanlab 的最小单元测试环境。
    inserted_swanlab = False
    if "swanlab" not in sys.modules:
        try:
            __import__("swanlab")
        except ImportError:
            sys.modules["swanlab"] = types.ModuleType("swanlab")
            inserted_swanlab = True
    try:
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        if inserted_swanlab:
            sys.modules.pop("swanlab", None)
    return module


medical_sft = load_medical_sft_module()


class FakeTokenizer:
    eos_token_id = 999

    def __init__(self, generation_suffix: str) -> None:
        self.generation_suffix = generation_suffix

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            parts.append(self.generation_suffix)
        return "".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return list(text.encode("utf-8"))

    def decode(self, tokens: list[int]) -> str:
        body = [tok for tok in tokens if tok != self.eos_token_id]
        text = bytes(body).decode("utf-8")
        if tokens and tokens[-1] == self.eos_token_id:
            return text + "<|im_end|>"
        return text


class MedicalSftThinkTagTests(unittest.TestCase):
    def _make_args(self) -> argparse.Namespace:
        return argparse.Namespace(
            system_message="你是医疗助手。",
            max_length=4096,
        )

    def test_qwen35_prefilled_think_has_single_open_tag(self) -> None:
        tokenizer = FakeTokenizer("<|im_start|>assistant\n<think>\n")
        example = medical_sft.normalize_row(
            {
                "question": "发热伴咳嗽怎么处理？",
                "complex_cot": "先判断症状持续时间与危险信号。",
                "response": "建议监测体温并及时就医。",
            }
        )
        assert example is not None

        tokenized = medical_sft.tokenize_example(example, tokenizer, self._make_args())
        rendered = tokenizer.decode(tokenized.tokens)

        self.assertEqual(rendered.count("<think>"), 1)
        self.assertEqual(rendered.count("</think>"), 1)
        self.assertIn(
            "<|im_start|>assistant\n<think>\n先判断症状持续时间与危险信号。\n</think>\n\n建议监测体温并及时就医。<|im_end|>",
            rendered,
        )
        # prompt（含模板生成的 <think>\n）权重全为 0，assistant 正文与 EOS 权重全为 1。
        self.assertTrue(all(w == 0.0 for w in tokenized.weights[: tokenized.prompt_len]))
        self.assertTrue(all(w == 1.0 for w in tokenized.weights[tokenized.prompt_len :]))
        self.assertEqual(tokenized.tokens[-1], tokenizer.eos_token_id)

    def test_qwen35_prefilled_think_closes_when_cot_empty(self) -> None:
        tokenizer = FakeTokenizer("<|im_start|>assistant\n<think>\n")
        example = medical_sft.normalize_row(
            {
                "question": "正常体温范围是多少？",
                "complex_cot": "",
                "response": "成人腋温一般为 36.0°C 至 37.0°C。",
            }
        )
        assert example is not None

        tokenized = medical_sft.tokenize_example(example, tokenizer, self._make_args())
        rendered = tokenizer.decode(tokenized.tokens)

        self.assertEqual(rendered.count("<think>"), 1)
        self.assertEqual(rendered.count("</think>"), 1)
        self.assertIn(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n成人腋温一般为 36.0°C 至 37.0°C。<|im_end|>",
            rendered,
        )

    def test_prefilled_think_without_trailing_newline(self) -> None:
        tokenizer = FakeTokenizer("<|im_start|>assistant\n<think>")
        example = medical_sft.normalize_row(
            {
                "question": "问题",
                "complex_cot": "推理",
                "response": "回答",
            }
        )
        assert example is not None

        tokenized = medical_sft.tokenize_example(example, tokenizer, self._make_args())
        rendered = tokenizer.decode(tokenized.tokens)

        self.assertEqual(rendered.count("<think>"), 1)
        self.assertIn("<|im_start|>assistant\n<think>\n推理\n</think>\n\n回答<|im_end|>", rendered)

    def test_non_prefilled_template_wraps_cot_with_think_tags(self) -> None:
        tokenizer = FakeTokenizer("<|im_start|>assistant\n")
        example = medical_sft.normalize_row(
            {
                "question": "问题",
                "complex_cot": "推理",
                "response": "回答",
            }
        )
        assert example is not None

        tokenized = medical_sft.tokenize_example(example, tokenizer, self._make_args())
        rendered = tokenizer.decode(tokenized.tokens)

        self.assertEqual(rendered.count("<think>"), 1)
        self.assertEqual(rendered.count("</think>"), 1)
        self.assertIn("<|im_start|>assistant\n<think>\n推理\n</think>\n\n回答<|im_end|>", rendered)

    def test_non_prefilled_template_without_cot_has_no_think_tags(self) -> None:
        tokenizer = FakeTokenizer("<|im_start|>assistant\n")
        example = medical_sft.normalize_row(
            {
                "question": "问题",
                "complex_cot": "",
                "response": "直接回答",
            }
        )
        assert example is not None

        tokenized = medical_sft.tokenize_example(example, tokenizer, self._make_args())
        rendered = tokenizer.decode(tokenized.tokens)

        self.assertEqual(rendered.count("<think>"), 0)
        self.assertIn("<|im_start|>assistant\n直接回答<|im_end|>", rendered)


if __name__ == "__main__":
    unittest.main()
