"""三目标统一评测：不死亡 / 吃到苹果 / 路径尽可能短。

对比四类方案（全部在 menu 口径 SnakeEnv.reset(seed) 下）：
  - DynamicPath      时间扩展 BFS 动态障碍 + 吃完前瞻，无预设回路
  - DynamicPath+WM   同上，但用学到的三头世界模型给等长候选排序（消融）
  - Beam fw0 / fw2   环境克隆束搜索 + flood fill/tail 安全项，fw 为短路径梯度权重
  - Hamilton         固定哈密顿回路（用户明确否定的"一直走那条路"），仅作对照

指标：
  - 均分（吃到多少苹果）
  - 每苹果步数（越短越好）
  - 路径比 = 实际步数 / 该段起点的 BFS 静态最短路（越接近 1 越好）
  - 死因分布与"非满分死亡"局数

用法： .venv\\Scripts\\python.exe eval_three_goals.py --games 3
输出： three_goals_report.json
"""
import argparse
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from settings import DIRECTIONS, COLS, ROWS
from rl_env import SnakeEnv
from dynamic_path_agent import DynamicPathAgent, bfs_to

CELLS = ROWS * COLS


def baseline(head, food, body, rows=ROWS, cols=COLS):
    path = bfs_to(head, food, set(body[:-1]) if len(body) > 1 else set(),
                  rows, cols)
    return (len(path) - 1) if path else rows * cols


def rollout_detailed(make_env, act_fn, seed):
    """跑一局，逐段记录每个苹果的步数与路径比。"""
    env, state = make_env(seed)
    seg_steps, seg_base = 0, baseline(env.body[0], env.food, env.body)
    segments = []
    while True:
        action = act_fn(env, state)
        state, r, done, info = env.step(action)
        seg_steps += 1
        if r > 1.0:                       # 吃到苹果
            segments.append((seg_steps, seg_base))
            seg_steps = 0
            seg_base = baseline(env.body[0], env.food, env.body)
        if done:
            return {
                "score": int(info["score"]),
                "steps": int(info["steps"]),
                "cause": env.death_cause or "step_limit",
                "segments": segments,
            }


def summarize(results, label, elapsed):
    scores = [r["score"] for r in results]
    steps = [r["steps"] for r in results]
    segs = [s for r in results for s in r["segments"]]
    causes = dict(Counter(r["cause"] for r in results))
    deaths = sum(1 for r in results
                 if r["cause"] in ("wall", "self", "hunger"))
    per_apple = (round(float(np.mean([s[0] for s in segs])), 1)
                 if segs else None)
    ratio = (round(float(np.mean([s[0] / max(1, s[1]) for s in segs])), 2)
             if segs else None)
    return {
        "label": label,
        "games": len(results),
        "mean_score": round(float(np.mean(scores)), 1),
        "max_score": int(np.max(scores)),
        "avg_steps": round(float(np.mean(steps))),
        "steps_per_apple": per_apple,
        "path_ratio_vs_bfs": ratio,
        "apple_segments": len(segs),
        "death_games": deaths,
        "causes": causes,
        "elapsed_sec": round(elapsed, 1),
    }


def make_grid_env(seed, growth=0.0):
    env = SnakeEnv(state_mode="grid", deadline_growth=growth)
    return env, env.reset(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--hybrid", action="store_true",
                    help="只评测最短路径偏置的束搜索")
    ap.add_argument("--bias", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_path = args.out or ("hybrid_report.json" if args.hybrid
                            else "three_goals_report.json")

    from cnn_beam_agent import CNNBeamAgent

    agents = []
    if args.hybrid:
        from hybrid_agent import ShortestBiasedBeamAgent
        h = ShortestBiasedBeamAgent(
            bias=args.bias, depth=10, beam=2, space_weight=8.0,
            tail_pen=5.0, food_weight=0.0)
        h.load("cnn_ckpt/best.npz")
        agents.append((f"Hybrid bias{args.bias:g}",
                       lambda e, s, b=h: b.act(s, training=False, env=e),
                       lambda seed: make_grid_env(seed, 1.0)))
    else:
        agents.append(("DynamicPath",
                       lambda e, s, a=DynamicPathAgent(False): a.act(s, e),
                       lambda seed: make_grid_env(seed, 0.0)))
        agents.append(("DynamicPath+WM",
                       lambda e, s, a=DynamicPathAgent(True): a.act(s, e),
                       lambda seed: make_grid_env(seed, 0.0)))
        for fw in (0.0, 2.0):
            beam = CNNBeamAgent(depth=10, beam=2, space_weight=8.0,
                                tail_pen=5.0, food_weight=fw)
            beam.load("cnn_ckpt/best.npz")
            agents.append((f"Beam fw{fw:g}",
                           lambda e, s, b=beam:
                           b.act(s, training=False, env=e),
                           lambda seed: make_grid_env(seed, 1.0)))

    report = []
    print("=" * 78)
    print("三目标评测：不死亡 / 吃苹果 / 最短路径（menu 口径，无预设回路）")
    print("=" * 78)
    for label, act_fn, make_env in agents:
        t0 = time.perf_counter()
        results = [rollout_detailed(make_env, act_fn, seed)
                  for seed in range(args.games)]
        stat = summarize(results, label, time.perf_counter() - t0)
        report.append(stat)
        print(f"  {label:<16s} 均分={stat['mean_score']:5.1f} "
              f"每苹果步数={stat['steps_per_apple']} "
              f"路径比={stat['path_ratio_vs_bfs']} "
              f"死亡局={stat['death_games']}/{stat['games']} "
              f"死因={stat['causes']} 耗时={stat['elapsed_sec']}s")

    # 固定回路对照：来自 benchmark.py 的 30 局复现数据，口径不同，仅作参照
    reference = {
        "label": "Hamilton(固定回路)",
        "note": "用户明确否定的方案；compare 口径 30 局复现 99.0 分 / 1457 步 / 0 死亡",
        "mean_score": 99.0,
        "steps_per_apple": round(1457 / 99, 1),
        "death_games": 0,
    }
    report.append(reference)

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "protocol": "menu: SnakeEnv.reset(seed) seed 0 起；Beam 用 deadline_growth=1.0",
        "metrics": {
            "steps_per_apple": "每个苹果平均走多少步，越小越接近最短路径",
            "path_ratio_vs_bfs": "实际步数 / 该段起点静态 BFS 最短路，越接近 1 越好",
            "death_games": "撞墙/撞身/饿死结束的局数",
        },
        "results": report,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("-" * 78)
    print(f"报告已写入 {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
