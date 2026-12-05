"""量化 pushout bug 的影响（诊断脚本）：鼠碰到矩形掩体时被弹到「位置 + 世界坐标点」。
把 Shape.pushout 换成返回真实位移的版本，再跑同一组种子的三种策略。
用法：python _scratch/eval_pushout_fix.py --games 300 --workers 12 [--broken]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.config import CatMouseConfig, observation_dim  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import CatPolicy, _instinct_genome, load_genome_policy  # noqa: E402
from snake3d.geometry import Shape  # noqa: E402


def fixed_pushout(self: Shape, point, radius):
    """矩形分支返回真实位移（推出后的点减去原点），圆形分支不变。"""
    if self.kind == "circle":
        dx = point[0] - self.center[0]
        dy = point[1] - self.center[1]
        distance = math.hypot(dx, dy)
        need = radius + self.radius
        if distance >= need:
            return None
        if distance < 1e-9:
            return (need, 0.0)
        scale = (need - distance) / distance
        return (dx * scale, dy * scale)
    qx, qy = self.to_local(point)
    half_x, half_y = self.half
    nearest_x = min(max(qx, -half_x), half_x)
    nearest_y = min(max(qy, -half_y), half_y)
    edge_x = qx - nearest_x
    edge_y = qy - nearest_y
    edge_distance = math.hypot(edge_x, edge_y)
    if edge_distance > 1e-9:
        if edge_distance >= radius:
            return None
        scale = (radius - edge_distance) / edge_distance
        local = (edge_x * scale, edge_y * scale)
    else:
        to_x = half_x - abs(qx)
        to_y = half_y - abs(qy)
        if to_x <= to_y:
            sign = 1.0 if qx >= 0.0 else -1.0
            local = (sign * (half_x + radius) - qx, 0.0)
        else:
            sign = 1.0 if qy >= 0.0 else -1.0
            local = (0.0, sign * (half_y + radius) - qy)
    if self.kind != "box" or abs(self.yaw) < 1e-12:
        return local
    cos_yaw, sin_yaw = math.cos(self.yaw), math.sin(self.yaw)
    return (cos_yaw * local[0] - sin_yaw * local[1], sin_yaw * local[0] + cos_yaw * local[1])


def _init_worker(broken: bool) -> None:
    if not broken:
        Shape.pushout = fixed_pushout


def _one(task):
    kind, seed, genome = task
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    try:
        if kind == "instinct":
            policy = CatPolicy(*_instinct_genome(observation_dim(config)), config)
        elif kind == "patrol_instinct":
            policy = CatPolicy(*_instinct_genome(observation_dim(config)), config, patrol=True)
        else:
            policy = load_genome_policy(genome, config)
        obs, info = env.reset(seed=seed)
        policy.reset()
        vis = 0
        while True:
            obs, _r, terminated, truncated, info = env.step(policy.act(obs))
            if info["phase"] == "hunt":
                vis += int(bool(info["prey_visible"]))
            if terminated or truncated:
                break
        return {"captured": int(info["captures"]) > 0, "visible_steps": vis, "steps": int(info["steps"]), "collisions": int(info["collisions"])}
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--genome", type=Path, default=Path("artifacts/evolution_catmodel_v2/best_genome.npz"))
    parser.add_argument("--broken", action="store_true", help="保留原 pushout（对照）")
    args = parser.parse_args()
    seeds = [args.seed + i for i in range(args.games)]
    targets = [("instinct", "本能", None), ("patrol_instinct", "巡游·本能", None), ("genome", "进化猫·巡游", str(args.genome))]
    tasks = [(k, s, g) for k, _l, g in targets for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.broken,)) as pool:
        results = list(pool.map(_one, tasks))
    label = "原 pushout（bug）" if args.broken else "修正后"
    for i, (_k, name, _g) in enumerate(targets):
        chunk = results[i * len(seeds):(i + 1) * len(seeds)]
        wins = sum(r["captured"] for r in chunk)
        never = sum(1 for r in chunk if r["visible_steps"] == 0)
        print(f"[{label}] {name:10s} 胜率 {wins / len(seeds):.3f}（{wins}/{len(seeds)}） 从未看见 {never / len(seeds):.2f} "
              f"赢局步数 {np.mean([r['steps'] for r in chunk if r['captured']]):.1f} 碰撞 {np.mean([r['collisions'] for r in chunk]):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
