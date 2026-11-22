"""统一评测：只加载已训练权重，纯贪心决策，多口径对比。

背景：项目里历史数据来自三套互不相同的评测口径，直接并列会误导。
  - menu    : 菜单 / launcher 的玩法，SnakeEnv.reset(seed)，seed 从 0 开始
  - train   : 训练期评估（train_rl.evaluate / exp_adj），seed 5000 起
  - compare : compare.py 的历史口径，随机初始蛇头 + 全盘随机苹果，seed 从 0 起
本脚本把三种口径都跑一遍，并把结果写成 eval_report.json 供 launcher 的
世界模型界面读取（阶段成绩、最佳局 seed、0 苹果局数）。

用法：
    .venv\\Scripts\\python.exe benchmark.py
    .venv\\Scripts\\python.exe benchmark.py --games 30 --cnn-games 5 --beam

不做任何训练，不写入 checkpoint 目录；只生成 eval_report.json。
"""
import argparse
import json
import os
import platform
import random
import sys
import time
from collections import Counter
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

from settings import COLS, ROWS, DIRECTIONS
from rl_env import SnakeEnv
from dqn_agent import DQNAgent
from train_rl import load_checkpoint

BOARD = [(x, y) for x in range(COLS) for y in range(ROWS)]


def make_env(kind, seed, state_mode="local", deadline_growth=0.0):
    """按指定口径构造初始局面，返回 (env, state)。"""
    env = SnakeEnv(state_mode=state_mode, deadline_growth=deadline_growth)
    if kind in ("menu", "train"):
        return env, env.reset(seed)

    # compare.py 口径：随机蛇头 + 全盘随机苹果，手工装配（不走 reset）
    rnd = random.Random(seed)
    head = rnd.choice(BOARD)
    direction = DIRECTIONS[rnd.randint(0, 3)]
    env.rand = rnd
    env.body, env.direction = [head], direction
    env.steps, env.done = 0, False
    env.steps_since_food = 0
    env.death_cause = None
    free = [p for p in BOARD if p not in set(env.body)]
    env.food = rnd.choice(free)
    env.visit_count[head[1], head[0]] += 1
    env._build_scent()
    return env, env.get_state()


def rollout(env, state, act_fn):
    """跑完整一局，返回得分、步数、死因。"""
    while True:
        action = act_fn(env, state)
        state, _, done, info = env.step(action)
        if done:
            return {
                "score": int(info["score"]),
                "steps": int(info["steps"]),
                "cause": env.death_cause or "step_limit",
            }


def summarize(results):
    scores = [r["score"] for r in results]
    steps = [r["steps"] for r in results]
    return {
        "games": len(results),
        "mean": round(float(np.mean(scores)), 1),
        "max": int(np.max(scores)),
        "avg_steps": round(float(np.mean(steps))),
        "zero_food": sum(1 for s in scores if s == 0),
        "causes": dict(Counter(r["cause"] for r in results)),
    }


def seeds_for(kind, n):
    return list(range(5000, 5000 + n)) if kind == "train" else list(range(n))


def to32(s40):
    """40 维状态去掉每个射线新增的 adj_self，还原成旧 32 维布局。"""
    out = list(s40[:8])
    for g in range(8):
        b = 8 + g * 4
        out += list(s40[b:b + 3])
    return np.asarray(out, np.float32)


def build_dqn_models():
    """三套已训练权重，models[name] = (agent, state_mode, 输入预处理)。"""
    prod = DQNAgent()
    load_checkpoint(prod, "dqn_ckpt/final.npz")
    old = DQNAgent(net_sizes=(32, 64, 64, 4), n_actions=4)
    load_checkpoint(old, "dqn_ckpt_32dim/final.npz")
    full = DQNAgent(state_mode="full")
    load_checkpoint(full, "dqn_ckpt_full/final.npz")
    return {
        "DQN 40维(生产)": (prod, "local", lambda s: s[:40]),
        "DQN 32维(旧)": (old, "local", to32),
        "DQN 300维(全图)": (full, "full", lambda s: s),
    }


def eval_dqn(games):
    models = build_dqn_models()
    report = {}
    for kind in ("menu", "train", "compare"):
        report[kind] = {}
        for name, (agent, mode, prep) in models.items():
            results = []
            for seed in seeds_for(kind, games):
                env, state = make_env(kind, seed, state_mode=mode)
                results.append(rollout(
                    env, state,
                    lambda e, s, a=agent, p=prep: a.act(p(s), training=False)))
            report[kind][name] = summarize(results)
    return report


def eval_cnn(games):
    from cnn_dqn_agent import CNNDQNAgent
    from cnn_safe_agent import CNNMultiSpaceAgent

    ckpt = "cnn_ckpt/best.npz"
    qnet = CNNDQNAgent()
    qnet.load(ckpt)
    multi = CNNMultiSpaceAgent()
    multi.load(ckpt)
    report = {}
    # menu 口径（launcher 默认）：grid、固定饥饿期限
    # train 口径（_scratch/compare_agents.py）：grid、动态期限、seed 5000 起
    act_fns = [
        ("CNN-DQN 单步贪心", lambda e, s, a=qnet: a.act(s, training=False)),
        ("CNN 多步空间规划",
         lambda e, s, a=multi: a.act(s, training=False, env=e)),
    ]
    for kind, growth in (("menu", 0.0), ("train", 1.0)):
        for name, act_fn in act_fns:
            results = []
            for seed in seeds_for(kind, games):
                env, state = make_env(kind, seed, state_mode="grid",
                                     deadline_growth=growth)
                results.append(rollout(env, state, act_fn))
            report[f"{kind}/{name}"] = summarize(results)
    return report


def eval_dreamer(games):
    from dreamer_agent import DreamerAgent

    stages = []
    for stage in range(10):
        path = f"dreamer_ckpt/stage_{stage}.npz"
        if not os.path.exists(path):
            continue
        agent = DreamerAgent(freeze_world=True)
        agent.load_world("world_frozen.npz")   # 与菜单加载顺序一致
        agent.load(path)
        results, best_seed, best_score = [], None, -1
        for seed in seeds_for("menu", games):
            env, state = make_env("menu", seed)
            r = rollout(env, state,
                        lambda e, s, a=agent: a.act(s, training=False))
            results.append(r)
            if r["score"] > best_score:
                best_seed, best_score = seed, r["score"]
        stat = summarize(results)
        stat.update({"stage": stage, "file": path,
                     "train_steps": (stage + 1) * 20000,
                     "best_seed": best_seed, "best_score": best_score})
        stages.append(stat)
    return stages


def eval_beam(games):
    from cnn_beam_agent import CNNBeamAgent
    agent = CNNBeamAgent(depth=10, beam=2, space_weight=8.0, tail_pen=5.0)
    agent.load("cnn_ckpt/best.npz")
    results = []
    for seed in seeds_for("train", games):
        env, state = make_env("train", seed, state_mode="grid",
                              deadline_growth=1.0)
        results.append(rollout(
            env, state,
            lambda e, s: agent.act(s, training=False, env=e)))
    return summarize(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=30, help="DQN 每口径局数")
    ap.add_argument("--cnn-games", type=int, default=5, help="CNN 每组局数")
    ap.add_argument("--dreamer-games", type=int, default=10, help="Dreamer 每阶段局数")
    ap.add_argument("--beam-games", type=int, default=3)
    ap.add_argument("--beam", action="store_true", help="额外评测慢速束搜索")
    ap.add_argument("--out", default="eval_report.json")
    args = ap.parse_args()

    started = time.perf_counter()
    print("=" * 66)
    print("统一评测 · 仅加载训练权重 · 纯贪心 · 不重新训练")
    print("=" * 66)

    print("\n[DQN] 正在评测 3 套权重 × 3 种口径 ...")
    dqn = eval_dqn(args.games)
    for kind, models in dqn.items():
        print(f"  -- 口径 {kind} --")
        for name, s in models.items():
            print(f"  {name:<20s} 均分={s['mean']:5.1f} 最高={s['max']:3d} "
                  f"平均步数={s['avg_steps']:5d} 0苹果局={s['zero_food']:2d}/{s['games']} "
                  f"死因={s['causes']}")

    print("\n[CNN] 正在评测单步 Q 与多步空间规划 ...")
    cnn = eval_cnn(args.cnn_games)
    for name, s in cnn.items():
        print(f"  {name:<28s} 均分={s['mean']:5.1f} 最高={s['max']:3d} "
              f"平均步数={s['avg_steps']:5d} 0苹果局={s['zero_food']:2d}/{s['games']} "
              f"死因={s['causes']}")

    print("\n[Dreamer] 正在逐阶段评测 10 个存档 ...")
    stages = eval_dreamer(args.dreamer_games)
    for s in stages:
        print(f"  阶段 {s['stage']} ({s['train_steps']/10000:.0f}万步) "
              f"均分={s['mean']:5.1f} 最高={s['max']:3d} "
              f"0苹果局={s['zero_food']:2d}/{s['games']} "
              f"最佳局 seed={s['best_seed']} 得分={s['best_score']} "
              f"死因={s['causes']}")

    beam = None
    if args.beam:
        print("\n[Beam] 正在评测离线束搜索（较慢）...")
        beam = eval_beam(args.beam_games)
        print(f"  均分={beam['mean']:.1f} 最高={beam['max']} "
              f"0苹果局={beam['zero_food']}/{beam['games']}")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "policy": "仅加载已训练 checkpoint，training=False 纯贪心，不训练",
        "protocols": {
            "menu": "SnakeEnv.reset(seed)，seed 0 起，食物只在内部格，固定 60 步饥饿期限",
            "train": "同 menu，但 seed 5000 起；CNN/Beam 另用 deadline_growth=1.0",
            "compare": "compare.py 口径：随机初始蛇头 + 全盘随机苹果，seed 0 起",
        },
        "dqn": dqn,
        "cnn": cnn,
        "dreamer_stages": stages,
        "beam": beam,
        "elapsed_sec": round(time.perf_counter() - started, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n" + "-" * 66)
    print(f"报告已写入 {args.out}，总耗时 {report['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
