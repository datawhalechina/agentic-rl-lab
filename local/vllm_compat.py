# 输出层 LoRA 不使用 merge，必须通过独立 adapter 同步。


def require_adapter_sync(config) -> None:
    """保持输出层增量独立，避免共享 head 的合并改变输入嵌入。"""
    if config.actor_rollout_ref.model.get("lora", {}).get("merge", False):
        raise ValueError(
            "输出层 LoRA 使用独立 adapter 同步，请保持 "
            "actor_rollout_ref.model.lora.merge=false；Qwen3.5 的输入、输出基础权重共享，"
            "直接 merge 会同时改变输入嵌入。"
        )
