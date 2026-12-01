"""医疗 OPD、C-Eval 续训与按 step 交替的多教师蒸馏，使用 torch 更新学生。

医疗 OPD 使用与 SFT 相同的 medical-o1-reasoning-SFT-zh 数据。
student 只读取 question 并按当前策略采样，SFT teacher 对实际轨迹计算
逐 token logprob，再用 reverse KL advantage 更新 fresh LoRA student。
MedQA-zh 和 C-Eval test 只用于评测，不进入训练。

小成本试跑（准备数据后，从仓库根目录运行）：

SFT_ADAPTER='<本地 SFT adapter 目录>' \
uv run --project local bash experiments/medical-opd/local/run_torch.sh medical \
    --steps 10 \
    --batch-size 2 \
    --group-size 2 \
    --sample-size 100 \
    --max-tokens 2048 \
    --save-every-steps 5 \
    --swanlab-mode disabled \
    --output-dir outputs/medical-opd-torch-smoke

第一轮正式试验：
SFT_ADAPTER='<本地 SFT adapter 目录>' \
uv run --project local bash experiments/medical-opd/local/run_torch.sh medical \
    --steps 300 --batch-size 4 --group-size 4 --sample-size 0 \
    --max-tokens 2048 --learning-rate 4e-5 --save-every-steps 300 \
    --swanlab-mode online

--max-tokens 2048 是 completion 输出预算。

C-Eval OPD 使用原始基座为 Medical OPD student 打分。
训练只使用题目和选项，不使用 answer_idx。加载学生权重后重新创建优化器。

小成本试跑：
STUDENT_STATE='<本地 Medical OPD checkpoint 目录>' \
uv run --project local bash experiments/medical-opd/local/run_torch.sh ceval \
    --steps 10 \
    --batch-size 2 \
    --group-size 2 \
    --sample-size 100 \
    --max-tokens 2048 \
    --learning-rate 5e-6 \
    --save-every-steps 5 \
    --swanlab-mode disabled \
    --output-dir outputs/medical-ceval-torch-smoke

第三阶段正式试验：
STUDENT_STATE='<本地 Medical OPD checkpoint 目录>' \
uv run --project local bash experiments/medical-opd/local/run_torch.sh ceval \
    --steps 300 --batch-size 4 --group-size 4 --sample-size 0 \
    --max-tokens 2048 --learning-rate 5e-6 --save-every-steps 50 \
    --swanlab-mode online

--student-state-path 使用完整 checkpoint 目录，首次更新前保存 source-copy。
--max-tokens 2048 是训练 rollout 的 completion 预算。

多教师 OPD 从基座创建 fresh LoRA student，按 step 交替蒸馏医疗与通用能力。
Medical step 使用 SFT teacher，C-Eval step 使用原始基座 teacher。
默认 1:1 调度，600 step 对应两类任务各 300 step。

小成本试跑：
SFT_ADAPTER='<本地 SFT adapter 目录>' \
uv run --project local bash experiments/medical-opd/local/run_torch.sh multi \
    --steps 10 \
    --batch-size 2 \
    --group-size 2 \
    --medical-sample-size 100 \
    --ceval-sample-size 100 \
    --save-every-steps 10 \
    --swanlab-mode disabled \
    --output-dir outputs/medical-multi-torch-smoke

1:1 正式实验：
SFT_ADAPTER='<本地 SFT adapter 目录>' \
uv run --project local bash experiments/medical-opd/local/run_torch.sh multi \
    --steps 600 --medical-steps-per-cycle 1 --ceval-steps-per-cycle 1 \
    --batch-size 4 --group-size 4 --max-tokens 2048 \
    --learning-rate 1e-5 --save-every-steps 50 --swanlab-mode online

2:1 正式实验：
SFT_ADAPTER='<本地 SFT adapter 目录>' \
uv run --project local bash experiments/medical-opd/local/run_torch.sh multi \
    --steps 600 --medical-steps-per-cycle 2 --ceval-steps-per-cycle 1 \
    --batch-size 4 --group-size 4 --max-tokens 2048 \
    --learning-rate 1e-5 --save-every-steps 60 --swanlab-mode online

两类任务只使用 prompt，不使用参考答案。教师只为学生实际生成的 completion 打分。
两类任务共享同一个学生和 Adam 状态。训练前保存 step000000 checkpoint。
建议将 checkpoint 保存在完整调度周期结束后：1:1 用 2 的倍数，2:1 用 3 的倍数。
"""

import asyncio
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common import (
    arguments,
    checkpoint_log,
    collect,
    experiment_metadata,
    loss_metrics,
    metrics,
    prepare_data,
    sampling_params,
    teachers,
)
from local.distillation_ops import datum_logprobs, objective_terms
from local.sampling import make_torch_sampler
from local.torch_runtime import (
    load_student,
    run_metadata,
    save_local,
    seed_everything,
    snapshot_adapter,
    use_snapshot,
)
from local.tracking import TrainingLogger


async def train(source, args):
    """按阶段选择数据和教师，蒸馏学生模型并保存 checkpoint。"""
    seed_everything(args.seed)
    datasets, schedule, total_steps = prepare_data(source, args)
    model, tokenizer, optimizer, targets = load_student(args)
    sampler = make_torch_sampler(model, tokenizer, args)
    teacher_by_task = teachers(args, model, tokenizer, sampler)
    if args.stage != "multi":
        tokenizer = teacher_by_task[args.stage].get_tokenizer()
        sampler.tokenizer = tokenizer
    params = sampling_params(tokenizer, args)
    config = run_metadata(
        args,
        targets,
        **experiment_metadata(source, args, datasets, schedule, total_steps),
        execution_backend="torch",
    )
    snapshot = None
    task_steps = {"medical": 0, "ceval": 0}
    with TrainingLogger(args, config) as logger:
        if args.stage == "ceval":
            paths = save_local(model, tokenizer, optimizer, args, 0, tag="source-copy")
            logger.log({"save/source_copy_state_path": paths["state"]}, step=0)
        if args.stage == "multi":
            logger.log(
                checkpoint_log(save_local(model, tokenizer, optimizer, args, 0), 0),
                step=0,
            )

        for step in range(total_steps):
            started = time.perf_counter()
            task = schedule[step % len(schedule)]
            if args.stage == "multi":
                rows = source.batch_for_task_step(
                    datasets[task], task_steps[task], args.batch_size
                )
            else:
                rows = source.batch_for_step(
                    datasets[task], step, args.batch_size, args.steps == 0
                )
            if snapshot is None or step % args.sampler_refresh_steps == 0:
                snapshot = snapshot_adapter(model)
            with use_snapshot(model, snapshot):
                rollouts = await collect(
                    source,
                    args,
                    sampler,
                    teacher_by_task[task],
                    tokenizer,
                    rows,
                    params,
                    task,
                )
            datums = [datum for rollout in rollouts for datum in rollout.datums]
            if not datums:
                raise RuntimeError("本轮没有有效 OPD completion")

            # teacher/old logprob 已冻结；仅当前 student 的 logprob 参与求导。
            completion_tokens = sum(
                sum(item.completion_token_counts) for item in rollouts
            )
            denominator = (
                completion_tokens if args.loss_reduction == "token_mean" else 1.0
            )
            optimizer.zero_grad(set_to_none=True)
            objective_sum = 0.0
            for start in range(0, len(datums), args.microbatch_size):
                loss = 0
                for datum in datums[start : start + args.microbatch_size]:
                    logprobs, fields = datum_logprobs(
                        model, datum, args.logprob_chunk_size
                    )
                    loss = (
                        loss
                        + objective_terms(
                            logprobs,
                            fields,
                            loss_fn=args.loss_fn,
                            clip_ratio=args.clip_ratio,
                        ).sum()
                    )
                (loss / denominator).backward()
                objective_sum += float(loss.detach())
            optimizer.step()

            completed = step + 1
            task_steps[task] += 1
            values = metrics(
                args,
                rows,
                rollouts,
                completed,
                time.perf_counter() - started,
                task,
                task_steps,
            )
            values.update(
                loss_metrics(
                    args, task, objective_sum, completion_tokens, backend="torch"
                )
            )
            logger.log(values, step=completed)
            if completed == total_steps or (
                args.save_every_steps > 0 and completed % args.save_every_steps == 0
            ):
                paths = save_local(
                    model,
                    tokenizer,
                    optimizer,
                    args,
                    completed,
                    data_cursor=completed * args.batch_size,
                )
                logger.log(checkpoint_log(paths, completed), step=completed)


if __name__ == "__main__":
    asyncio.run(train(*arguments()))
