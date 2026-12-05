"""并排打印基因权重：内置本能 vs 训练出来的猫（看它到底改了哪几项）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.config import CatMouseConfig, observation_dim  # noqa: E402
from snake3d.evolve import _instinct_genome, load_genome  # noqa: E402

config = CatMouseConfig()
obs_dim = observation_dim(config)
names = ["头x", "头y", "sin朝向", "cos朝向", "vx", "vy", "鼠dx", "鼠dy", "鼠vx", "鼠vy",
         "上次转向", "上次速度", "前净空(墙)", "前净空(障)", "左净空(墙)", "左净空(障)", "右净空(墙)", "右净空(障)",
         "可见"] + ["横向方位", "纵向方位", "距离/16"]
memory_names = ["可见τ2", "横向τ2", "纵向τ2", "距离τ2", "可见τ5", "横向τ5", "纵向τ5", "距离τ5", "计时器"]
instinct_w, instinct_b = _instinct_genome(obs_dim)
paths = [Path(p) for p in sys.argv[1:]]
genomes = [(p.parent.name, *load_genome(p, config)) for p in paths]
print(f"{'特征':12s} {'本能转向':>8s} {'本能速度':>8s}", "".join(f" | {name[:10]:>10s}转 {name[:10]:>10s}速" for name, _, _ in genomes))
for i in range(instinct_w.shape[1]):
    row = f"{names[i]:12s} {instinct_w[0, i]:8.2f} {instinct_w[1, i]:8.2f}"
    for _, w, _b in genomes:
        if i < w.shape[1]:
            row += f" | {w[0, i]:13.2f} {w[1, i]:15.2f}"
    print(row)
for name, w, _b in genomes:
    if w.shape[1] > obs_dim + 3:
        print(f"--- {name} 的记忆列")
        for j in range(obs_dim + 3, w.shape[1]):
            print(f"  {memory_names[j - obs_dim - 3]:8s} 转向 {w[0, j]:7.2f}  速度 {w[1, j]:7.2f}")
print(f"{'偏置':12s} {instinct_b[0]:8.2f} {instinct_b[1]:8.2f}", "".join(f" | {b[0]:13.2f} {b[1]:15.2f}" for _, _, b in genomes))
