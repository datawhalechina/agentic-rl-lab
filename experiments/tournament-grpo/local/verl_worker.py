"""Tournament-GRPO 续训保留 Adam 动量，超参数沿用本次命令。"""

from copy import deepcopy
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.engine_workers import ActorRolloutRefWorker


class TournamentActorWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        """恢复 checkpoint 的优化器状态，同时保留本次运行的超参数和调度状态。"""
        engine = self.actor.engine
        hyperparameters = [
            {key: value for key, value in group.items() if key != "params"}
            for group in engine.optimizer.param_groups
        ]
        # 本章训练脚本没有学习率调度；常数 scheduler 也保持本次运行的基准学习率。
        scheduler_state = deepcopy(engine.lr_scheduler.state_dict())
        super().load_checkpoint(local_path, hdfs_path, del_local_after_load)
        for group, current in zip(
            engine.optimizer.param_groups, hyperparameters, strict=True
        ):
            group.update(current)
        engine.lr_scheduler.load_state_dict(scheduler_state)
