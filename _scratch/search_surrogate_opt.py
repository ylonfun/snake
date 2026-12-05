"""用覆盖代理搜路径族（诊断脚本，不改产品代码）。每个候选 0.1 s，随机搜 + 局部加细。

路径族：
    A  spin(θ1) → goto(x1,y1) → spin(θ2) → steer(c) 到结束
    B  spin(θ1) → orbit(cx,cy,R,φ,±) → steer(c) 到结束
    C  spin(θ1) → steer(c1) T 秒 → steer(c2) 到结束
    D  spin(θ1) → goto(x1,y1) → goto(x2,y2) → steer(c) 到结束
目标：代理胜率 − 0.01 × 撞上步数。只保存前 30 名到 JSON。
用法：python _scratch/search_surrogate_opt.py --iters 3000 --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_scratch"))

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from search_surrogate import evaluate, parse, simulate, spawn_grid  # noqa: E402

TWO_PI = 2.0 * math.pi


def sample(rng: random.Random, family: str) -> list[tuple]:
    if family == "A":
        return [
            ("spin", rng.choice([0.5, 0.75, 1.0, 1.25, 1.5]) * TWO_PI * rng.choice([1, 1, 1, -1])),
            ("goto", round(rng.uniform(-5.5, 5.5), 2), round(rng.uniform(-5.5, 5.5), 2)),
            ("spin", rng.choice([0.5, 0.75, 1.0]) * TWO_PI),
            ("steer", round(rng.uniform(0.2, 0.6), 2), 30.0),
        ]
    if family == "B":
        # 稳健族：圆心留在场心附近、半径 1.5–3.5 m（不穿栅栏、不贴墙）
        return [
            ("spin", rng.choice([0.75, 1.0, 1.0, 1.25]) * TWO_PI),
            ("orbit", round(rng.uniform(-2.5, 2.5), 2), round(rng.uniform(-2.5, 2.5), 2), round(rng.uniform(1.5, 3.5), 2),
             round(rng.uniform(0.5 * TWO_PI, 1.5 * TWO_PI), 2), rng.choice([1.0, -1.0])),
            ("steer", round(rng.uniform(0.2, 0.6), 2), 30.0),
        ]
    if family == "C":
        return [
            ("spin", rng.choice([0.75, 1.0, 1.0, 1.25]) * TWO_PI),
            ("steer", round(rng.choice([1.0, -1.0]) * rng.uniform(0.1, 0.9), 2), round(rng.uniform(2.0, 8.0), 1)),
            ("steer", round(rng.choice([1.0, -1.0]) * rng.uniform(0.1, 0.9), 2), 30.0),
        ]
    if family == "D":
        return [
            ("spin", rng.choice([0.75, 1.0, 1.0]) * TWO_PI),
            ("goto", round(rng.uniform(-3.0, 3.0), 2), round(rng.uniform(-3.0, 3.0), 2)),
            ("goto", round(rng.uniform(-3.0, 3.0), 2), round(rng.uniform(-3.0, 3.0), 2)),
            ("steer", round(rng.uniform(0.2, 0.6), 2), 30.0),
        ]
    raise ValueError(family)


def text_of(actions: list[tuple]) -> str:
    return "; ".join(" ".join(str(v) for v in a) for a in actions)


def score(env, points, shapes, actions: list[tuple]) -> tuple[float, dict]:
    pos, yaw, extra = simulate(actions, env)
    r = evaluate(points, shapes, pos, yaw)
    r.update(extra)
    return r["win"] - 0.01 * extra["collisions"], r


def perturb(rng: random.Random, actions: list[tuple]) -> list[tuple]:
    """局部加细：每段动作按各自尺度抖动，不改符号参数（自转方向、绕行方向）。"""
    out = []
    for a in actions:
        kind = a[0]
        if kind == "spin":
            out.append(("spin", float(a[1]) + rng.gauss(0.0, 0.3)))
        elif kind == "goto":
            out.append(("goto", float(a[1]) + rng.gauss(0.0, 0.5), float(a[2]) + rng.gauss(0.0, 0.5)))
        elif kind == "steer":
            out.append(("steer", float(a[1]) + rng.gauss(0.0, 0.08), max(1.0, float(a[2]) + rng.gauss(0.0, 1.0))))
        elif kind == "orbit":
            out.append(("orbit", float(a[1]) + rng.gauss(0.0, 0.4), float(a[2]) + rng.gauss(0.0, 0.4), float(a[3]) + rng.gauss(0.0, 0.3),
                        float(a[4]) + rng.gauss(0.0, 0.6), float(a[5])))
        elif kind == "hold":
            out.append(("hold", max(0.5, float(a[1]) + rng.gauss(0.0, 1.0))))
        else:
            out.append(tuple(a))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--families", default="A,B,C,D")
    parser.add_argument("--margin", action="store_true", help="鲁棒裕度：可见距离收紧到 7.5 m，追击按 d/1.0 + 1.0 s")
    parser.add_argument("--out", type=Path, default=Path("_scratch/search_surrogate_top.json"))
    args = parser.parse_args()
    rng = random.Random(args.seed)
    if args.margin:
        import search_surrogate

        search_surrogate.VIEW = 7.5
        search_surrogate.CHASE_SPEED = 1.0
        search_surrogate.CHASE_OVERHEAD = 1.0
    env = CatMouseEnv(CatMouseConfig(prey_type="mouse", max_episode_steps=240))
    try:
        points = spawn_grid(env)
        shapes = env.obstacles
        families = args.families.split(",")
        # 对照：产品脚本
        ref_s, ref_r = score(env, points, shapes, parse("spin 6.283; steer 0.40 30"))
        print(f"对照 产品 spin_arc40：代理分 {ref_s:.3f}  胜率 {ref_r['win']:.3f} 从未 {ref_r['never']:.2f} 太晚 {ref_r['late']:.2f}")
        best: list[tuple[float, str, dict]] = []
        t0 = time.time()
        for i in range(args.iters):
            if i % 3 == 2 and best:
                base = rng.choice(best[: max(3, len(best) // 3)])[1]
                actions = perturb(rng, parse(base))
            else:
                actions = sample(rng, rng.choice(families))
            s, r = score(env, points, shapes, actions)
            best.append((s, text_of(actions), r))
            best.sort(key=lambda t: -t[0])
            del best[40:]
            if (i + 1) % 500 == 0:
                print(f"[{i + 1}/{args.iters}] 当前最好 {best[0][0]:.3f}  {best[0][1]}  ({time.time() - t0:.0f} s)")
        rows = [{"score": s, "actions": text, **r} for s, text, r in best[:30]]
        for row in rows:
            print(f"{row['score']:.3f}  胜率 {row['win']:.3f} 从未 {row['never']:.2f} 太晚 {row['late']:.2f} 5 s 内 {row['seen_by_5s']:.2f} 让路 {row['avoid_steps']} 撞 {row['collisions']:3d}  {row['actions']}")
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print("写入", args.out)
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
