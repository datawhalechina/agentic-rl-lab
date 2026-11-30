# 原生 verl 的章节训练器：``tutorial_sync`` 的注册与生命周期改写。
#
# 对照 verl：本模块对应 ``verl/trainer/ppo/v1`` 的 ``PPOTrainerSync`` 及其
# ``register_trainer`` 注册点。``PPOTrainerSync`` 的工作管线（取数、rollout、actor
# 更新、保存）原样复用；这里只放本章为了配合章节语义所必需的覆盖。

import atexit
import math

from collections import Counter
from copy import deepcopy
from importlib import import_module

import ray
import swanlab
import torch
import transfer_queue as tq
from omegaconf import open_dict
from tensordict import NonTensorStack, TensorDict
from verl.trainer.ppo.v1 import PPOTrainerSync, register_trainer

from local.verl_logging import chapter_metrics, groups_from_batch
from local.verl_runtime import materialize_non_tensor_field
from local.vllm_compat import require_adapter_sync


def active_loss_mask(advantages, response_mask):
    """返回仅保留非零优势位置的损失掩码，不修改用于后续统计的 response_mask。"""
    if response_mask.is_nested:
        rows = [
            mask * adv.ne(0).to(mask.dtype)
            for adv, mask in zip(
                advantages.unbind(), response_mask.unbind(), strict=True
            )
        ]
        return torch.nested.nested_tensor(
            rows,
            layout=response_mask.layout,
            dtype=response_mask.dtype,
            device=response_mask.device,
        )
    return response_mask * advantages.ne(0).to(response_mask.dtype)


def has_signal(advantages):
    """检查优势是否含非零值；遇到非有限值时报错。"""
    values = advantages.values() if advantages.is_nested else advantages
    if not torch.isfinite(values).all():
        raise ValueError("优势出现非有限值")
    return bool(values.ne(0).any())


def globally_has_signal(advantages):
    """进入反向传播前先让各 rank 就本轮是否跳过达成一致。

    本地没有有效回答的 rank 也要参与对端有信号时的集合通信，否则 FSDP 的
    归约会对不齐。单进程时不初始化进程组，结果就是本地判断。
    """
    local = has_signal(advantages)
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return local
    flag = torch.tensor(int(local), dtype=torch.int32, device=(
        advantages.values().device if advantages.is_nested else advantages.device
    ))
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
    return bool(flag.item())


_registered = False
_exit_hook_installed = False


def shutdown_rollout_engines(timeout: float = 60.0) -> None:
    """在驱动进程退出前显式关掉同机的 vLLM 引擎。

    ``PPOTrainerSync.fit`` 返回时不通知 rollout server 停机，Ray 随后直接
    SIGKILL ``vLLMHttpServer`` actor。``VLLM::EngineCore`` 是它下面的子进程，
    不归 Ray 管，被收养到 PID 1 后继续占着 KV cache。所以在 actor 还活着时，
    从 actor 内部把它关掉。``engine.shutdown()`` 会连带结束所在的 actor，调用
    常常收不到回复；引擎进程与显存是否释放，看退出时的进程表。
    """
    try:
        names = [
            name
            for name in ray.util.list_named_actors()
            if name.startswith("vllm_server_")
        ]
    except Exception as exc:  # 列举 actor 失败时，继续按预设名称查找。
        print(f"[tutorial] list_named_actors 调用失败：{exc}", flush=True)
        names = ["vllm_server_0_0"]
    if not names:
        print("[tutorial] 没有找到 rollout actor", flush=True)
        return
    for name in names:
        try:
            handle = ray.get_actor(name)
        except ValueError:
            print(f"[tutorial] 未找到 {name}，rollout 引擎的进程可能已经退出", flush=True)
            continue
        except Exception as exc:
            print(f"[tutorial] 无法查询 {name}：{exc}", flush=True)
            continue
        try:
            ray.get(
                handle.__ray_call__.remote(lambda server: server.engine.shutdown()),
                timeout=timeout,
            )
            result = "调用已返回"
        except Exception as exc:
            # actor 随引擎退出时，RayActorError 是预期结果。
            result = f"调用没有返回：{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
        try:
            remaining = ray.util.list_named_actors()
        except Exception as exc:
            print(f"[tutorial] {name} 的引擎关闭{result}；无法查询 actor：{exc}", flush=True)
            continue
        if name not in remaining:
            print(f"[tutorial] 已关闭 {name} 中的 rollout 引擎", flush=True)
        else:
            print(f"[tutorial] {name} 的引擎关闭失败：actor 仍存在；{result}", flush=True)


def _shutdown_at_exit() -> None:
    """只在 Ray 已经起来的驱动进程里执行清理。"""
    if ray.is_initialized():
        shutdown_rollout_engines()


def install_exit_shutdown() -> None:
    """在驱动进程挂一次退出钩子，worker 进程不挂。

    Ray 在导入时先注册了自己的 atexit，后注册的先执行，所以这条钩子在
    Ray 拆进程之前运行，彼时 named actor 还在，可以从 actor 内部关引擎。
    worker 进程里 ray 已初始化，由 Ray 回收，不在这里重复处理。
    """
    global _exit_hook_installed
    if _exit_hook_installed or ray.is_initialized():
        return
    _exit_hook_installed = True
    atexit.register(_shutdown_at_exit)


def register_sync_trainer():
    """只注册一次；两个章节模块在同一进程导入时也共用这次注册。"""
    global _registered
    if _registered:
        return

    install_exit_shutdown()

    # 在原生 worker 中注册章内采样。
    import_module("local.single_turn_agent")

    @register_trainer("tutorial_sync")
    class TutorialSync(PPOTrainerSync):
        def __init__(self, config):
            """复制配置，设置同步训练参数并初始化父训练器。"""
            config = deepcopy(config)
            # Qwen3.5 输入输出共享基础权重，merge 会同时改掉输入嵌入。
            require_adapter_sync(config)
            with open_dict(config):
                # yaml 里的 tutorial_sync 用于选中本类；进入框架后走原生 sync 生命周期。
                config.trainer.v1.trainer_mode = "sync"
                rollout = config.actor_rollout_ref.rollout
                if rollout.max_model_len is None:
                    rollout.max_model_len = (
                        config.data.max_prompt_length + config.data.max_response_length
                    )
            super().__init__(config)

        def _init_dataloader(self):
            """初始化逐题游标和训练步数。

            all-data 模式只遍历数据集一遍，并校验尾批回答数能整除物理批大小。
            """
            super()._init_dataloader()
            self._tutorial_prompt_batch_size = self.config.data.train_batch_size
            self._tutorial_dataset_size = len(self.train_dataset)
            if self._tutorial_dataset_size < 1:
                raise ValueError("训练数据为空")
            self.steps_per_epoch = max(
                1,
                math.ceil(
                    self._tutorial_dataset_size / self._tutorial_prompt_batch_size
                ),
            )
            if self.config.get("tutorial_all_data", False):
                actor = self.config.actor_rollout_ref.actor
                world = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
                sequence_parallel = int(actor.get("ulysses_sequence_parallel_size", 1))
                physical_batch = (
                    world // sequence_parallel
                ) * actor.ppo_micro_batch_size_per_gpu
                tail_prompts = (
                    self._tutorial_dataset_size % self._tutorial_prompt_batch_size
                    or self._tutorial_prompt_batch_size
                )
                tail_responses = tail_prompts * self.config.actor_rollout_ref.rollout.n
                if tail_responses % physical_batch:
                    raise ValueError(
                        f"all-data 尾批有 {tail_responses} 条回答，需能整除 DP 卡数 × microbatch={physical_batch}；"
                        "请减少卡数或 microbatch，保留原实验的题数与回答数。"
                    )
            with open_dict(self.config):
                if self.config.trainer.project_name is None:
                    script = self.train_dataset[0]["extra_info"]["source_script"]
                    self.config.trainer.project_name = (
                        "agentic-rl-lab-grpo-tashan"
                        if script == "03-grpo.py"
                        else "agentic-rl-lab-grpo"
                    )
                if self.config.get("tutorial_all_data", False):
                    if self.config.algorithm.adv_estimator != "tutorial_grpo":
                        raise ValueError("all-data 对应原 GRPO 的单遍训练选项")
                    self.total_training_steps = self.steps_per_epoch
                    self.config.trainer.total_training_steps = self.total_training_steps
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = (
                        self.total_training_steps
                    )
                self.config.trainer.total_epochs = max(
                    self.config.trainer.total_epochs,
                    math.ceil(self.total_training_steps / self.steps_per_epoch) + 1,
                )

        def _next_train_batch(self, num_prompts=None):
            """获取训练批次，并为本批题目写入从零开始的组索引。"""
            batch = super()._next_train_batch(num_prompts)
            # 使用本轮题目序号；数据集尾部回绕时仍从本轮第 0 题计算 seed。
            batch["tutorial_group_index"] = NonTensorStack.from_list(
                list(range(len(batch)))
            )
            return batch

        def on_step_end(self):
            """执行父类步骤结束钩子，并在关闭周期保存时保存最终模型。"""
            super().on_step_end()
            # save_every=0 只关闭周期保存，训练结束仍保存最终模型。
            if (
                self.global_steps == self.total_training_steps
                and self.config.trainer.save_freq <= 0
            ):
                self._save_checkpoint()

        def on_step_begin(self):
            """执行父类步骤开始钩子，并按 all-data 剩余题数调整批次。"""
            super().on_step_begin()
            if self.config.get("tutorial_all_data", False):
                consumed = (self.global_steps - 1) * self._tutorial_prompt_batch_size
                prompts = min(
                    self._tutorial_prompt_batch_size,
                    self._tutorial_dataset_size - consumed,
                )
                if prompts < 1:
                    raise RuntimeError("all-data 游标超出本轮数据集")
                with open_dict(self.config):
                    self.config.data.train_batch_size = prompts
                    self.config.actor_rollout_ref.actor.ppo_mini_batch_size = prompts

        def _update_actor(self, batch, metrics):
            """校验回答组完整后更新 actor。

            全局优势均为零时，记录跳过并返回原批次。
            token-mean 模式只将优势非零的回答计入损失分母。
            """
            # 保留原始完整 rollout；GSPO 的退化组仍计入序列分母。
            n = self.config.actor_rollout_ref.rollout.n
            expected = self.config.data.train_batch_size * n
            if len(batch.keys) != expected or any(
                tag.get("is_padding", False) for tag in batch.tags
            ):
                raise ValueError(
                    "需要一个完整的逻辑批；部分填充的批要走单独的处理流程"
                )
            data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["advantages", "response_mask", "uid"],
            )
            counts = Counter(materialize_non_tensor_field(data["uid"], field="uid"))
            if len(counts) != self.config.data.train_batch_size or any(
                count != n for count in counts.values()
            ):
                raise ValueError(
                    "回答组不完整；不要补采，也不要静默改变分母"
                )
            if not globally_has_signal(data["advantages"]):
                metrics["tutorial/skipped_zero_signal"] = 1
                return batch  # 即使损失为零也不调用 Adam 及其调度器。
            actor = self.config.actor_rollout_ref.actor
            if actor.loss_agg_mode == "token-mean":
                # GRPO 只将有效组计入 token 分母，原生 response_mask 保持不变。
                fields = TensorDict(
                    {
                        "loss_mask": active_loss_mask(
                            data["advantages"], data["response_mask"]
                        )
                    },
                    batch_size=len(batch.keys),
                )
                batch = tq.kv_batch_put(
                    keys=batch.keys, partition_id=batch.partition_id, fields=fields
                )
            metrics["tutorial/skipped_zero_signal"] = 0
            rollout = self.config.actor_rollout_ref.rollout
            sampling_temperature = rollout.temperature
            try:
                # v1 把此字段作为 actor logprob 的温度；本地 loss 使用未经温度缩放的模型概率。
                # 采样的 temperature/top-p/top-k 已由 AgentLoop 单独传入 vLLM。
                rollout.temperature = 1.0
                return super()._update_actor(batch, metrics)
            finally:
                rollout.temperature = sampling_temperature

        def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
            """合并章节指标，移除中间统计，并转换 SwanLab 文本指标。"""
            super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
            fields = [
                "uid",
                "prompts",
                "responses",
                "response_mask",
                "rollout_log_probs",
                "advantages",
                "rm_scores",
                "extra_fields",
            ]
            data = tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=fields
            )
            groups = groups_from_batch(data, self.tokenizer)
            chapter = self.config.algorithm.adv_estimator.removeprefix("tutorial_")
            metrics.update(
                chapter_metrics(
                    chapter,
                    groups,
                    metrics,
                    self.config,
                    global_step=global_steps,
                    step_seconds=timing_raw["step"],
                )
            )
            if self.config.get("tutorial_all_data", False):
                metrics["train/data_cursor_consumed"] = min(
                    global_steps * self._tutorial_prompt_batch_size,
                    self._tutorial_dataset_size,
                )
            # 分子已经转换为章内可读指标，通信层的中间统计量到此即可释放。
            for key in list(metrics):
                if key.startswith("actor/tutorial_stats/"):
                    metrics.pop(key)
            if "swanlab" in self.config.trainer.logger:
                for key, value in list(metrics.items()):
                    if isinstance(value, str):
                        metrics[key] = swanlab.Text(value)

    _registered = True
