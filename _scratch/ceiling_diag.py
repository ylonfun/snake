"""两个天花板（诊断脚本）：搜索段还剩多少空间？
    omni    可见 = 距离 ≤ 8 m 且视线不被掩体挡（去掉 120° 张角限制）；其余与产品巡游脚本相同
    omni_noblock  可见 = 距离 ≤ 8 m（张角与遮挡都去掉）
    oracle  全知：直接朝鼠追（纯追踪 + 产品让路规则）
用法：python _scratch/ceiling_diag.py --games 300 --workers 12
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scratch"))

from snake3d.config import CatMouseConfig, observation_dim  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import PATROL_SPIN_TURNS, PATROL_TURN, CatPolicy, _instinct_genome  # noqa: E402
from snake3d.geometry import segment_blocked  # noqa: E402
from patrol_v2 import PlanCat  # noqa: E402

TWO_PI = 2.0 * math.pi


class CeilingCat:
    def __init__(self, mode: str, config: CatMouseConfig, env: CatMouseEnv):
        self.mode = mode
        self.config = config
        self.env = env
        self.instinct = CatPolicy(*_instinct_genome(observation_dim(config)), config)
        self.helper = PlanCat("steer 0.4", config)
        self.prev_yaw = None
        self.turn_acc = 0.0
        self.last_turn = PATROL_TURN
        self.last_speed = 1.0
        self.seen = False

    def reset(self) -> None:
        self.instinct.reset()
        self.prev_yaw = None
        self.turn_acc = 0.0
        self.last_turn = PATROL_TURN
        self.last_speed = 1.0
        self.seen = False

    def _omni(self) -> bool:
        head = self.env._head_position()
        prey = self.env._prey_position()
        d = float(np.linalg.norm(prey - head))
        if d > self.config.view_range:
            return False
        if self.mode == "omni_noblock":
            return True
        return not segment_blocked(self.env.obstacles, (float(head[0]), float(head[1])), (float(prey[0]), float(prey[1])))

    def act(self, obs) -> np.ndarray:
        x, y, yaw, visible, front, left, right = PlanCat._decode(obs)
        delta = 0.0 if self.prev_yaw is None else abs(PlanCat._wrap(yaw - self.prev_yaw))
        self.prev_yaw = yaw
        if self.mode == "oracle":
            prey = self.env._prey_position()
            return self._smart_pursue(x, y, yaw, float(prey[0]), float(prey[1]), front, left, right)
        if self.mode == "oracle_naive":
            prey = self.env._prey_position()
            return self.helper._pursue(x, y, yaw, float(prey[0]), float(prey[1]), front, left, right)
        vis = visible or self._omni()
        if vis:
            self.seen = True
            if self.mode == "omni_pursuit":
                prey = self.env._prey_position()
                return self._smart_pursue(x, y, yaw, float(prey[0]), float(prey[1]), front, left, right)
            return self.instinct.act(obs)
        self.turn_acc += delta
        if self.turn_acc < PATROL_SPIN_TURNS * TWO_PI - 0.2:
            return np.array([1.0, 0.0], dtype=np.float32)
        if front < 1.2:
            return np.array([1.0 if left >= right else -1.0, 0.6], dtype=np.float32)
        return np.array([self.last_turn, self.last_speed], dtype=np.float32)

    @staticmethod
    def _smart_pursue(x, y, yaw, tx, ty, front, left, right) -> np.ndarray:
        """纯追踪 + 避障融合：前方净空 < 1 m 时转向加「净空大侧」的分量并减速；贴近鼠（< 1.5 m）全速直冲。"""
        err = PlanCat._wrap(math.atan2(ty - y, tx - x) - yaw)
        turn = float(np.clip(2.0 * err, -1.0, 1.0))
        speed = 1.0
        near = math.hypot(tx - x, ty - y) < 1.5
        if front < 1.0 and not near:
            side = 1.0 if left >= right else -1.0
            turn = float(np.clip(turn + side * (1.0 - front) * 2.0, -1.0, 1.0))
            speed = float(np.clip(front / 1.0, 0.3, 1.0))
        return np.array([turn, speed], dtype=np.float32)


def _one(task):
    mode, seed = task
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    try:
        cat = CeilingCat(mode, config, env)
        obs, info = env.reset(seed=seed)
        cat.reset()
        cat.spawn = env._prey_position().copy()
        hunt = vis_steps = 0
        first_visible = None
        min_d = 99.0
        run = stuck_max = 0
        while True:
            obs, _r, terminated, truncated, info = env.step(cat.act(obs))
            if info["phase"] == "hunt":
                hunt += 1
                v = int(bool(info["prey_visible"]))
                vis_steps += v
                if v and first_visible is None:
                    first_visible = hunt
                min_d = min(min_d, float(info["distance_to_prey"]))
                speed = float(np.hypot((float(obs[4]) - 0.5) * 3.6, (float(obs[5]) - 0.5) * 3.6))
                run = run + 1 if speed < 0.25 else 0
                stuck_max = max(stuck_max, run)
            if terminated or truncated:
                break
        return {"captured": int(info["captures"]) > 0, "visible_steps": vis_steps, "first_visible": first_visible,
                "steps": int(info["steps"]), "collisions": int(info["collisions"]), "min_d": min_d, "stuck_max": stuck_max,
                "spawn": [float(v) for v in cat.spawn], "final_prey": [float(v) for v in env._prey_position()]}
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    seeds = [args.seed + i for i in range(args.games)]
    modes = ["oracle", "oracle_naive", "omni_pursuit"]
    tasks = [(m, s) for m in modes for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, tasks))
    for i, mode in enumerate(modes):
        chunk = results[i * len(seeds):(i + 1) * len(seeds)]
        wins = sum(r["captured"] for r in chunk)
        never = sum(1 for r in chunk if r["visible_steps"] == 0)
        print(f"{mode:14s} 胜率 {wins / len(seeds):.3f}（{wins}/{len(seeds)}） 真实张角下从未看见 {never / len(seeds):.2f} "
              f"赢局步数 {np.mean([r['steps'] for r in chunk if r['captured']]):.1f} 碰撞 {np.mean([r['collisions'] for r in chunk]):.1f}")
        lost = [r for r in chunk if not r["captured"]]
        if lost:
            radii = np.array([math.hypot(*r["spawn"]) for r in lost])
            stuck = sum(1 for r in lost if r["stuck_max"] >= 10)
            close = sum(1 for r in lost if r["min_d"] <= 0.5)
            print(f"     败局 {len(lost)}：出生半径中位 {np.median(radii):.1f}（≥8 m 的 {int((radii >= 8).sum())} 局）；卡住 ≥ 1 s 的 {stuck} 局；曾贴近到 0.5 m 内 {close} 局；"
                  f"最近距离中位 {np.median([r['min_d'] for r in lost]):.2f}")
            print(f"     败局结束时鼠的半径分布：{ {k: v for k, v in sorted(__import__('collections').Counter('>=9' if math.hypot(*r['final_prey']) >= 9 else '7-9' if math.hypot(*r['final_prey']) >= 7 else '4-7' if math.hypot(*r['final_prey']) >= 4 else '<4' for r in lost).items())} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
