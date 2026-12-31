"""Regression cases from real sampled responses; no cloud requests."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import parse_assistant
from rollout import _read_sequence, rollout_batch, RolloutConfig
from data import GameExample
from test_experiment import FakeTokenizer, FakeSampler, FakeEnvironment, original_module

XML = "<tool_call>\n<function=alfworld_step>\n<parameter=action>\nlook\n</parameter>\n</function>\n</tool_call>"
JSON = '<tool_call>{"name":"alfworld_step","arguments":{"action":"look"}}</tool_call>'


class ProtocolBoundaryTests(unittest.TestCase):
    def test_real_xml_with_message_end_extracts_action(self):
        for prefix in ("", "I need to find a pan.\n\n"):
            for action in ("look", "go to stoveburner 1"):
                text = prefix + XML.replace("\nlook\n", "\n" + action + "\n") + "<|im_end|>"
                with self.subTest(prefix=prefix, action=action):
                    parsed = parse_assistant(text)
                    self.assertTrue(parsed.valid_format)
                    self.assertEqual(parsed.action, action)
                    self.assertEqual(parsed.reasoning, prefix.strip())

    def test_json_and_surrounding_whitespace_allow_one_message_end(self):
        for body in (XML, JSON):
            for ending in ("<|im_end|>", "\n<|im_end|>\n "):
                with self.subTest(body=body, ending=ending):
                    self.assertEqual(parse_assistant(body + ending).action, "look")

    def test_extra_content_and_extra_calls_still_rejected(self):
        for ending in ("explanation", "explanation<|im_end|>", "<|im_end|>explanation",
                       "<|im_end|><|im_start|>user", "<|im_end|><|im_end|>",
                       "<|endoftext|>", JSON + "<|im_end|>"):
            with self.subTest(ending=ending):
                self.assertFalse(parse_assistant(XML + ending).valid_format)
        for body in ("look", XML.replace("alfworld_step", "other_tool"),
                     XML.replace("look", "look\ninventory"), XML.replace("look", "")):
            with self.subTest(body=body):
                self.assertFalse(parse_assistant(body + "<|im_end|>").valid_format)

    def test_raw_sampler_tokens_logprobs_and_text_are_preserved(self):
        text = XML + "<|im_end|>"
        tokens, logprobs = [11, 12, 13], [-0.2, -0.3, -0.4]
        generated = _read_sequence(SimpleNamespace(tokens=tokens, logprobs=logprobs, text=text),
                                   FakeTokenizer(), [101])
        self.assertTrue(generated.valid_format)
        self.assertEqual(generated.action, "look")
        self.assertEqual(generated.text, text)
        self.assertEqual(generated.completion_tokens, tokens)
        self.assertEqual(generated.logprobs, logprobs)

    def test_rollout_message_end_reaches_environment_without_false_penalty(self):
        class EndMarkedSampler(FakeSampler):
            async def sample_async(self, **kwargs):
                response = await super().sample_async(**kwargs)
                for sequence in response.sequences:
                    sequence.text += "<|im_end|>"
                    sequence.tokens = self.tokenizer.encode(sequence.text)
                    sequence.logprobs = [-0.3] * len(sequence.tokens)
                return response
        sampler = EndMarkedSampler()
        example = GameExample("train:fake", "train", Path("/fake"), "pick_and_place_simple")
        batch = rollout_batch(sampler, sampler.tokenizer, [example],
                              RolloutConfig(group_size=2, max_steps=3, max_assistant_tokens=2048),
                              environment_factory=FakeEnvironment)
        a, b = batch.trajectories
        self.assertTrue(a.won and b.won)
        self.assertEqual([a.invalid_action_count, b.invalid_action_count], [1, 0])
        self.assertEqual([a.reward, b.reward], [0.9, 1.0])
        self.assertTrue(b.steps[0].assistant_text.endswith("<|im_end|>"))

    def test_parser_without_message_end_matches_original(self):
        original = original_module("protocol")
        for text in (XML, JSON, "Reasoning.\n" + XML, XML + "  ", XML + "trailing",
                     XML + JSON, "look", XML.replace("look", "Look  Around")):
            with self.subTest(text=text):
                old, new = original.parse_assistant(text), parse_assistant(text)
                self.assertEqual((new.valid_format, new.action, new.reasoning),
                                 (old.valid_format, old.action, old.reasoning))


if __name__ == "__main__":
    unittest.main()
