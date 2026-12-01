"""在原生 actor 上增加 SFT → RL 的优化器状态加载入口。"""

from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.engine_workers import ActorRolloutRefWorker


class StageActorWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_stage_checkpoint(self, local_path):
        """恢复 LoRA 与 Adam 状态，同时使用本次 RL 命令的学习率。"""
        engine = self.actor.engine
        # 权重阶段保留动量；学习率、betas、eps 等遵循当前 RL 配置。
        hyperparameters = [
            {key: value for key, value in group.items() if key != "params"}
            for group in engine.optimizer.param_groups
        ]
        manager = engine.checkpoint_manager
        previous_contents = manager.checkpoint_load_contents
        manager.checkpoint_load_contents = ["model", "optimizer"]
        try:
            self.actor.load_checkpoint(local_path, del_local_after_load=False)
        finally:
            manager.checkpoint_load_contents = previous_contents
        for group, current in zip(
            engine.optimizer.param_groups, hyperparameters, strict=True
        ):
            group.update(current)
