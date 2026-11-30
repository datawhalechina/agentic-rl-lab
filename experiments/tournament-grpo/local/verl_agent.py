"""Tournament-GRPO 多轮搜索与浏览；组级比赛在完整候选组到齐后运行。"""

from dataclasses import asdict
from pathlib import Path
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
)
from local.tool_verl import VerlSampler, shared_tool
from local.upstream import load_module


class TournamentAgentLoop(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        """执行单条搜索轨迹，返回零占位奖励供组级裁判替换。"""
        rollout = load_module("tournament-grpo", "rollout.py")
        data = load_module("tournament-grpo", "data.py")
        search = load_module("tournament-grpo", "search.py")
        values = dict(self.config.tutorial.rollout)
        values["group_size"] = 1
        question = int(kwargs["index"]) % self.config.data.train_batch_size
        branch = int(kwargs.get("session_id", 0))
        values["seed"] = self.rollout_config.seed + int(kwargs["index"]) - question
        values["temperature"], values["top_p"] = (
            sampling_params["temperature"],
            sampling_params["top_p"],
        )
        config = rollout.RolloutConfig(**values)
        tools = shared_tool(
            "tournament-grpo",
            self.config,
            lambda: search.ResearchTools.from_env(
                Path(rollout.__file__).parent / ".env"
            ),
            concurrency=config.tool_concurrency,
        )
        example = data.ResearchExample(**kwargs["extra_info"]["example"])
        sampler = VerlSampler(
            self.server_manager,
            self.tokenizer,
            seed_offsets=(question + branch, question * self.rollout_config.n + branch),
        )
        trajectories = await rollout.rollout_batch_async(
            sampler, self.tokenizer, tools, [example], config, lambda count: None
        )
        trajectory = trajectories[0]
        trajectory.question_index, trajectory.group_index = question, branch
        # 先返回完整轨迹；trainer 的组级裁判会在 advantage 之前写入实际比赛奖励。
        return AgentLoopOutput(
            prompt_ids=trajectory.prompt_tokens,
            response_ids=trajectory.response_tokens,
            response_mask=trajectory.response_mask,
            response_logprobs=trajectory.logprobs,
            reward_score=0.0,
            num_turns=trajectory.assistant_turns,
            metrics=AgentLoopMetrics(),
            extra_fields={
                **sampler.extra_fields,
                "trajectory": asdict(trajectory),
                "question_index": question,
                "group_index": branch,
            },
        )
