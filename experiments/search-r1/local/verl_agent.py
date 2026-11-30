"""Search-R1 的工具状态机接入 verl 的 AgentLoop。"""

import asyncio
from dataclasses import asdict
from pathlib import Path
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
)
from local.tool_verl import (
    VerlSampler,
    indexed_rollout,
    raw_stats,
    shared_tool,
    turn_output,
)
from local.upstream import load_module


class SearchAgentLoop(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        """使用采样参数执行一条搜索工具轨迹并返回 AgentLoop 输出。"""
        source = load_module("search-r1", "train.py")
        data = load_module("search-r1", "data.py")
        values = dict(self.config.tutorial.rollout)
        values["group_size"] = 1
        values["seed"] = self.rollout_config.seed
        question = int(kwargs["index"]) % self.config.data.train_batch_size
        branch = int(kwargs.get("session_id", 0))
        values["temperature"], values["top_p"] = (
            sampling_params["temperature"],
            sampling_params["top_p"],
        )
        tools = self.config.tutorial.search
        values["search_concurrency"] = source.resolve_search_concurrency(
            tools.backend, values["search_concurrency"]
        )
        config = source.RolloutConfig(**values)
        search = shared_tool(
            "search-r1",
            self.config,
            lambda: source.create_search_client(
                tools.backend,
                Path(source.__file__).parent / ".env",
                count=tools.count,
                timeout=tools.timeout,
            ),
            concurrency=config.search_concurrency,
        )
        example = data.SearchExample(**kwargs["extra_info"]["example"])
        sampler = VerlSampler(
            self.server_manager,
            self.tokenizer,
            seed_offsets=(question + branch, question * self.rollout_config.n + branch),
            text_fallback=True,
        )
        trajectories = await asyncio.to_thread(
            indexed_rollout(
                source.rollout_batch,
                "consume_assistant",
                question=question,
                branch=branch,
            ),
            sampler,
            self.tokenizer,
            search,
            [example],
            config,
        )
        trajectory = trajectories[0]
        prompt, response, mask, logprobs = turn_output(trajectory)
        return AgentLoopOutput(
            prompt_ids=prompt,
            response_ids=response,
            response_mask=mask,
            response_logprobs=logprobs,
            reward_score=trajectory.reward,
            num_turns=len(trajectory.turns),
            metrics=AgentLoopMetrics(),
            extra_fields={
                **sampler.extra_fields,
                "trajectory": asdict(trajectory),
                "tool_stats": raw_stats(search.stats),
                "tool_stats_scope": search.scope,
                "question_index": question,
                "group_index": branch,
            },
        )
