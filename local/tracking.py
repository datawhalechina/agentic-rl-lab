# SwanLab 训练记录；step 保留各章的轮次约定，指标同时打印到 stdout。

import json
from pathlib import Path

import swanlab


def add_tracking_args(parser, *, chapter):
    """为解析器添加 SwanLab 选项，并按章节设置默认项目名。"""
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "local", "offline", "disabled"),
        default="online",
    )
    parser.add_argument("--swanlab-project", default=f"agentic-rl-lab-{chapter}")
    parser.add_argument("--swanlab-workspace", default=None)
    parser.add_argument(
        "--run-name", default=None, help="SwanLab 实验名；默认使用输出目录名"
    )
    parser.add_argument(
        "--swanlab-logdir", type=Path, default=None, help="默认写入输出目录下的 swanlog"
    )


def checkpoint_metrics(paths, *, prefix="save/checkpoint"):
    """将状态和采样权重路径转换为指定前缀的指标字典。"""
    return {
        f"{prefix}/state_path": paths["state"],
        f"{prefix}/sampler_weights_path": paths["sampler_weights"],
    }


class TrainingLogger:
    """记录器只写入调用方给定的指标；各章负责定义指标的统计口径。"""

    def __init__(self, args, config):
        """保存运行参数和配置，延迟初始化 SwanLab。"""
        self.args = args
        self.config = config
        self.run = None
        self.swanlab = None

    def __enter__(self):
        """启用记录时初始化 SwanLab，并返回记录器。"""
        if self.args.swanlab_mode != "disabled":
            self.swanlab = swanlab
            self.run = swanlab.init(
                    project=self.args.swanlab_project,
                    workspace=self.args.swanlab_workspace,
                    experiment_name=self.args.run_name or self.args.output_dir.name,
                    mode=self.args.swanlab_mode,
                    config=self.config,
                    tags=list(
                        dict.fromkeys(
                            [
                                *self.config.get(
                                    "tracking_tags", [self.args.chapter.upper()]
                                ),
                                getattr(
                                    self.args,
                                    "backend",
                                    self.config.get("execution_backend", "torch"),
                                ).upper(),
                            ]
                        )
                    ),
                    logdir=str(
                        self.args.swanlab_logdir or self.args.output_dir / "swanlog"
                    ),
                )
        return self

    def log(self, metrics, *, step):
        """向终端打印 JSON 指标，并向已启用的 SwanLab 记录非空指标。"""
        record = {"tutorial/step": step, **metrics}
        print(
            json.dumps({"step": step, **record}, ensure_ascii=False, allow_nan=False),
            flush=True,
        )
        if self.run is not None:
            payload = {
                key: self.swanlab.Text(value) if isinstance(value, str) else value
                for key, value in record.items()
                if value is not None
            }
            self.swanlab.log(payload, step=step)

    def __exit__(self, error_type, error, traceback):
        """结束 SwanLab 运行。用户中断时标记 aborted，其他异常标记 crashed。

        异常继续传播给调用方。
        """
        if self.run is not None:
            if error is None:
                self.run.finish()
            elif isinstance(error, KeyboardInterrupt):
                self.run.finish(state="aborted")
            else:
                self.run.finish(
                    state="crashed", error=f"{type(error).__name__}: {error}"
                )
        return False
