"""猫抓老鼠 3D（MuJoCo）环境包。"""

import os

# 必须赶在第一次 import numpy 之前生效，所以放在包的最前面：包内模块天然满足
# （导入 snake3d.xxx 会先执行本文件）；根目录的脚本要先 `import snake3d` 再 import numpy。
# 本项目的矩阵乘只有 2×几十维，多线程 BLAS 没有任何收益，却会按 CPU 线程数给每个进程
# 预分配内存：24 线程的机器上实测每个进程 0.75 GB，训练时十几个工作进程一起启动会把内存
# 耗尽（2026-11-24 凌晨因此崩过一次训练）。限成单线程后每个进程约 50 MB，每局还快 4%。
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from .config import HEAD_CAMERA_NAME, PREY_BODY_NAME, CatMouseConfig, observation_dim
from .model import build_mujoco_xml

__all__ = [
    "HEAD_CAMERA_NAME",
    "PREY_BODY_NAME",
    "CatMouseConfig",
    "build_mujoco_xml",
    "observation_dim",
]
