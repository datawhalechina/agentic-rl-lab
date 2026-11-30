# DAPO 章使用 verl 自带的同步训练器，不需要注册本章训练类。
# 本文件只挂驱动进程的退出钩子，让 vLLM 引擎随训练进程一起停止。

from local.verl_trainer import install_exit_shutdown

install_exit_shutdown()
