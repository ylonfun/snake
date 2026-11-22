"""训练三目标世界模型：从真实对局收集 transition，监督三个后果头 + latent 一致性。

标签全部由环境规则解析给出（不需要人工标注）：
  eat   = 本步吃到苹果
  death = 本步撞墙 / 撞身死亡
  dist  = 下一局面蛇头到食物的 BFS 最短距离 / 棋盘格数

数据收集用「70% BFS 贪心 + 30% 随机安全动作」的混合策略，既覆盖长身体局面，
也保证有足够死亡样本。收集时关闭饥饿期限（food_deadline=0），避免随机策略
过早饿死导致数据全是一节身体的短局。

用法：
    .venv\\Scripts\\python.exe train_triple_world.py --samples 20000 --epochs 8
"""
import argparse
import os
import random
import sys
import time
from collections import deque

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from settings import DIRECTIONS, COLS, ROWS
from rl_env import SnakeEnv
from triple_world_model import TripleWorldModel

CELLS = ROWS * COLS
DTYPE = np.float32


def bfs_path(start, goal, blocked, rows=ROWS, cols=COLS):
    """避开 blocked 的最短路径，返回含起终点的格子序列；不可达返回 None。"""
    if start == goal:
        return [start]
    q = deque([start])
    came = {start: None}
    while q:
        cur = q.popleft()
        for dx, dy in DIRECTIONS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in came or not (0 <= nxt[0] < cols and 0 <= nxt[1] < rows):
                continue
            if nxt != goal and nxt in blocked:
                continue
            came[nxt] = cur
            if nxt == goal:
                path = [nxt]
                while came[nxt] is not None:
                    nxt = came[nxt]
                    path.append(nxt)
                return path[::-1]
            q.append(nxt)
    return None


def dist_to_food(head, food, body):
    """归一化 BFS 距离；不可达按 1.0（满格）处理。"""
    path = bfs_path(head, food, set(body[:-1]) if len(body) > 1 else set())
    if path is None:
        return 1.0
    return min(len(path) - 1, CELLS) / CELLS


def legal_actions(env):
    out = []
    hard = set(env.body[:-1])
    hx, hy = env.body[0]
    for a, (dx, dy) in enumerate(DIRECTIONS):
        p = (hx + dx, hy + dy)
        if 0 <= p[0] < env.cols and 0 <= p[1] < env.rows and p not in hard:
            out.append(a)
    return out


def choose_action(env, rng, greedy_prob):
    if rng.random() < greedy_prob:
        path = bfs_path(env.body[0], env.food,
                        set(env.body[:-1]) if len(env.body) > 1 else set())
        if path and len(path) > 1:
            delta = (path[1][0] - path[0][0], path[1][1] - path[0][1])
            if delta in DIRECTIONS:
                return DIRECTIONS.index(delta)
    safe = legal_actions(env)
    return rng.choice(safe) if safe else rng.randrange(len(DIRECTIONS))


def collect(samples, seed, greedy_prob=0.7, max_steps_per_ep=300):
    rng = random.Random(seed)
    env = SnakeEnv(state_mode="grid", food_deadline=0)
    grids, actions, next_grids = [], [], []
    eats, deaths, dists = [], [], []
    episodes = 0
    while len(grids) < samples:
        episodes += 1
        env.reset(rng.randrange(1 << 30))
        for _ in range(max_steps_per_ep):
            if len(grids) >= samples:
                break
            g = env.get_state()
            a = choose_action(env, rng, greedy_prob)
            _, r, done, _ = env.step(a)
            g2 = env.get_state()
            ate = 1.0 if r > 1.0 else 0.0
            died = 1.0 if (done and env.death_cause in ("wall", "self")) else 0.0
            d = dist_to_food(env.body[0], env.food, env.body)
            grids.append(g.reshape(-1))
            actions.append(a)
            next_grids.append(g2.reshape(-1))
            eats.append(ate)
            deaths.append(died)
            dists.append(d)
            if done:
                break
    return (np.asarray(grids, DTYPE), np.asarray(actions, np.int64),
            np.asarray(next_grids, DTYPE), np.asarray(eats, DTYPE),
            np.asarray(deaths, DTYPE), np.asarray(dists, DTYPE)), episodes


def balanced_batches(split, batch_size, rng, y_eat, y_death):
    """类别平衡采样：每个 batch 强制混入吃苹果 / 死亡正样本。

    原始分布里吃苹果约 10%、碰撞死亡约 1.3%，普通随机 batch 会让两个稀有头
    塌缩成"永远预测不发生"（初训 death 召回为 0 就是这个原因）。
    """
    pool = np.arange(split)
    rng.shuffle(pool)
    eat_pos = pool[y_eat[pool] > 0.5]
    death_pos = pool[y_death[pool] > 0.5]
    n_e = max(1, batch_size // 5)
    n_d = max(1, batch_size // 5)
    for i in range(0, split, batch_size):
        base = pool[i:i + batch_size].tolist()
        extra = []
        if len(eat_pos):
            extra += rng.choice(eat_pos, n_e, replace=True).tolist()
        if len(death_pos):
            extra += rng.choice(death_pos, n_d, replace=True).tolist()
        yield np.asarray((extra + base)[:batch_size], np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=40000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", type=float, default=0.7)
    ap.add_argument("--out", default="triple_ckpt/final.npz")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[1/3] 收集 {args.samples} 条 transition ...")
    (g, a, g2, y_eat, y_death, y_dist), episodes = collect(
        args.samples, args.seed, args.greedy)
    print(f"  {episodes} 局，吃苹果样本 {int(y_eat.sum())} "
          f"({y_eat.mean()*100:.1f}%)，碰撞死亡样本 {int(y_death.sum())} "
          f"({y_death.mean()*100:.1f}%)，耗时 {time.perf_counter()-t0:.1f}s")

    n_val = max(1, int(len(g) * 0.2))
    split = len(g) - n_val
    model = TripleWorldModel()
    rng = np.random.default_rng(args.seed)

    print("[2/3] 训练（latent 一致性 + 三个后果头）...")
    for epoch in range(1, args.epochs + 1):
        agg = {}
        n_batch = 0
        for bi in balanced_batches(split, args.batch, rng, y_eat, y_death):
            stats = model.update(g[bi], a[bi], g2[bi],
                                 y_eat[bi], y_death[bi], y_dist[bi])
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + v
            n_batch += 1
        cnt = n_batch
        msg = "  ".join(f"{k}={v/cnt:.4f}" for k, v in agg.items()
                       if not (isinstance(v, float) and np.isnan(v)))
        print(f"  epoch {epoch}/{args.epochs}  {msg}")

    print("[3/3] 留出集验证 ...")
    vg, va = g[split:], a[split:]
    z = model.encode(vg)
    p_e, p_d, d_pred = model.heads(z, va)
    eat_pred = p_e > 0.5
    death_pred = p_d > 0.5
    tp = float(np.sum(eat_pred & (y_eat[split:] > 0.5)))
    recall = tp / max(1, float(np.sum(y_eat[split:] > 0.5)))
    death_recall = (float(np.mean(death_pred[y_death[split:] > 0.5]))
                    if np.any(y_death[split:] > 0.5) else float("nan"))
    print(f"  eat 准确率={np.mean(eat_pred == (y_eat[split:] > 0.5)):.3f} "
          f"召回={recall:.3f} | death 召回={death_recall:.3f} "
          f"误报率={np.mean(death_pred[y_death[split:] < 0.5]):.3f} | "
          f"dist MAE={np.mean(np.abs(d_pred - y_dist[split:])):.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out)
    print(f"模型已保存 {args.out}，总耗时 {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
