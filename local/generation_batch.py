"""为本地采样器选择每个生成批次的回答上限。

CUDA 环境采用调用者指定的上限，或按章节默认值与就绪请求数计算。
其他设备每个批次只生成一条回答，显式请求更大的上限会报错。
"""

_CAPACITY = {
    "grpo": 4, "gspo": 8, "dapo": 4, "opsd": 8, "alfworld": 8,
    "agentopsd": 8, "tempo": 4, "general-opd": 4, "medical-opd": 4,
    "search-r1": 4, "retool": 4, "tournament-grpo": 4,
    "vision-grpo": 4, "spec-o3": 2,
}


def add_generation_batch_args(parser):
    """注册本地生成的物理批上限。"""
    parser.add_argument(
        "--generation-physical-batch-size",
        type=int,
        default=None,
        help="每个生成批次最多包含的回答数。省略时使用章节默认值。",
    )


def generation_batch_plan(chapter=None, device="cuda:0", requested=None, logical_ready=None):
    """根据设备、显式容量和就绪请求数返回物理批容量及原因。"""
    if requested is not None and (type(requested) is not int or requested < 1):
        raise ValueError("generation-physical-batch-size 必须为正整数")
    if not str(device).startswith("cuda"):
        if requested not in (None, 1):
            raise ValueError("本地批量生成仅验证 CUDA；CPU 参考路径必须用单条")
        return 1, "non_cuda_reference"
    if requested is not None:
        return requested, (
            "explicit_serial_comparison" if requested == 1 else "explicit_capacity"
        )
    capacity = _CAPACITY.get(chapter, 4)
    if logical_ready is not None:
        if type(logical_ready) is not int or logical_ready < 1:
            raise ValueError("logical_ready 必须为正整数")
        # 默认上限至少为 2；只剩一条就绪请求时，采样器仍可提交单条回答。
        capacity = min(capacity, max(2, logical_ready))
    return capacity, "chapter_capacity_and_logical_ready"


def bind_generation_batch(args, chapter=None, *, logical_ready=None):
    """首次调用时计算并写入生成批容量、原因和请求边界，返回 args。"""
    chapter = chapter or getattr(args, "chapter", None)
    logical = [
        getattr(args, name, None)
        for name in (
            "group_size",
            "batch_size",
            "groups_per_step",
            "tasks_per_update",
            "rollout_concurrency",
            "max_concurrency",
        )
    ]
    logical = [v for v in [*logical, logical_ready] if type(v) is int and v > 0]
    if hasattr(args, "generation_batch_reason"):
        return args
    requested = getattr(args, "generation_physical_batch_size", None)
    size, reason = generation_batch_plan(
        chapter,
        getattr(args, "device", "cuda:0"),
        requested,
        max(logical) if logical else None,
    )
    args.generation_physical_batch_size = size
    args.generation_batch_reason = reason
    args.generation_batch_requested_capacity = requested
    args.generation_logical_ready_bound = max(logical) if logical else None
    return args
