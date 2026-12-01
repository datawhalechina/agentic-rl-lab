"""Spec-o3 的光谱工具、图片上下文与动作 mask 接入 AgentLoop。"""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoImageProcessor
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
)
from local.tool_verl import VerlSampler, model_input_parts
from local.upstream import load_module


@lru_cache(maxsize=1)
def image_processor_for(model_path, revision):
    """加载 PIL 后端的图片处理器，并在 rollout worker 内缓存复用。"""
    return AutoImageProcessor.from_pretrained(model_path, revision=revision, backend="pil")


class SpectrumAgentLoop(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        """执行光谱任务 rollout；填充样本返回零奖励和全零响应掩码。"""
        if kwargs["extra_info"].get("padding", False):
            eos = self.tokenizer.eos_token_id
            return AgentLoopOutput(
                prompt_ids=[eos],
                response_ids=[eos],
                response_mask=[0],
                response_logprobs=[0.0],
                reward_score=0.0,
                num_turns=0,
                metrics=AgentLoopMetrics(),
                extra_fields={
                    "padding": True,
                    "trajectory": {},
                    "min_global_steps": int(kwargs["global_steps"]) - 1,
                    "max_global_steps": int(kwargs["global_steps"]) - 1,
                },
            )
        source = load_module("spec-o3", "train_rl.py")
        protocol = load_module("spec-o3", "protocol.py")
        rollout = load_module("spec-o3", "rollout.py")
        processor = image_processor_for(
            self.config.actor_rollout_ref.model.path,
            self.config.tutorial.model_revision,
        )
        row = kwargs["extra_info"]["example"]
        prompt, _, _ = protocol.encode_messages(
            row["messages"], row["images"], self.tokenizer, processor, generation=True
        )
        initial, _ = model_input_parts(prompt, self.tokenizer)
        values = dict(self.config.tutorial.rollout)
        values["temperature"], values["top_p"] = (
            sampling_params["temperature"],
            sampling_params["top_p"],
        )
        values["seed"] = (
            self.rollout_config.seed
            + int(kwargs["index"]) * (self.rollout_config.n + 1) * values["max_turns"]
        )
        branch = int(kwargs.get("session_id", 0))
        sampler = VerlSampler(
            self.server_manager,
            self.tokenizer,
            seed_offsets=(branch, (branch + 1) * values["max_turns"]),
        )
        with TemporaryDirectory(prefix="spec-o3-verl-") as work:
            trajectory = await rollout.rollout(
                row, sampler, self.tokenizer, processor, Path(work), **values
            )
        ids, images = model_input_parts(trajectory["model_input"], self.tokenizer)
        reward, correct = source.trajectory_reward(
            trajectory, self.config.tutorial.format_penalty
        )
        size = len(initial)
        payload = {
            "correct": correct,
            "format_ok": trajectory["format_ok"],
            "num_turns": len(trajectory["turns"]),
            "action_tokens": int(sum(trajectory["action_mask"])),
            "tool_calls": sum("observation" in turn for turn in trajectory["turns"]),
        }
        return AgentLoopOutput(
            prompt_ids=initial,
            response_ids=ids[size:],
            response_mask=[int(value) for value in trajectory["action_mask"][size:]],
            response_logprobs=trajectory["logprobs"][size:],
            reward_score=reward,
            multi_modal_data={"images": images},
            num_turns=len(trajectory["turns"]),
            metrics=AgentLoopMetrics(),
            extra_fields={
                **sampler.extra_fields,
                "trajectory": payload,
                "epoch": kwargs["extra_info"]["epoch"],
                "epoch_end": kwargs["extra_info"]["epoch_end"],
            },
        )
