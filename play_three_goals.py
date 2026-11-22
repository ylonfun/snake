"""三目标决策可视化：看蛇如何在动态障碍上选最短安全路径。

    .venv\\Scripts\\python.exe play_three_goals.py --agent dynamic --seed 0
    .venv\\Scripts\\python.exe play_three_goals.py --agent beam --seed 3 --fps 20

两种方案都不使用固定回路；每步从当前局面重新规划。
ESC 退出，空格暂停/继续，一局结束后按空格看下一局。
"""
import argparse
import os
import sys
import time

import pygame as pg

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from settings import COLS, ROWS
from rl_env import SnakeEnv
from dynamic_path_agent import DynamicPathAgent
from cnn_beam_agent import CNNBeamAgent

CELL = 40
TOP = 56
W, H = COLS * CELL, ROWS * CELL + TOP
BG = (18, 21, 31)
CELL_A, CELL_B = (26, 31, 45), (30, 36, 52)
GRID = (40, 47, 64)
BODY = (45, 212, 191)
HEAD = (94, 234, 212)
FOOD = (251, 113, 133)
TEXT = (237, 241, 248)
DIM = (158, 170, 190)


def build(agent_name):
    if agent_name == "dynamic":
        ag = DynamicPathAgent(use_learned=False)
        return ag, (lambda e, s, a=ag: a.act(s, e)), 0.0
    beam = CNNBeamAgent(depth=10, beam=2, space_weight=8.0,
                        tail_pen=5.0, food_weight=2.0)
    beam.load("cnn_ckpt/best.npz")
    return beam, (lambda e, s, b=beam: b.act(s, training=False, env=e)), 1.0


def draw(surf, env, label, score, steps, paused):
    surf.fill(BG)
    for y in range(ROWS):
        for x in range(COLS):
            pg.draw.rect(surf, CELL_A if (x + y) % 2 == 0 else CELL_B,
                         (x * CELL, TOP + y * CELL, CELL, CELL))
            pg.draw.rect(surf, GRID,
                         (x * CELL, TOP + y * CELL, CELL, CELL), 1)
    fx, fy = env.food
    pg.draw.circle(surf, FOOD,
                   (fx * CELL + CELL // 2, TOP + fy * CELL + CELL // 2),
                   CELL // 2 - 5)
    for i, (x, y) in enumerate(env.body):
        color = HEAD if i == 0 else BODY
        pg.draw.rect(surf, color,
                     (x * CELL + 3, TOP + y * CELL + 3,
                      CELL - 6, CELL - 6), border_radius=6)
    font = pg.font.SysFont("microsoftyahei,simhei,arial", 17)
    head = font.render(f"{label}  得分 {score}  步数 {steps}", True, TEXT)
    surf.blit(head, (12, 10))
    tip = font.render("ESC 退出 · 空格暂停" if not paused
                      else "已暂停 · 空格继续", True, DIM)
    surf.blit(tip, (12, 32))
    pg.display.flip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=("dynamic", "beam"), default="dynamic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()

    pg.init()
    surf = pg.display.set_mode((W, H))
    pg.display.set_caption(f"三目标贪吃蛇 · {args.agent}")
    clock = pg.time.Clock()
    _, act_fn, growth = build(args.agent)
    label = {"dynamic": "动态障碍最短路", "beam": "动态束搜索"}[args.agent]

    seed, env, state = args.seed, None, None
    running, paused, waiting = True, False, False
    while running:
        if env is None:
            env = SnakeEnv(state_mode="grid", deadline_growth=growth)
            state = env.reset(seed)
            waiting = False
        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False
            elif event.type == pg.KEYDOWN:
                if event.key == pg.K_ESCAPE:
                    running = False
                elif event.key == pg.K_SPACE:
                    if waiting:
                        seed += 1
                        env, state = None, None
                    else:
                        paused = not paused
        if not running or env is None:
            continue
        if not paused and not waiting:
            t0 = time.perf_counter()
            action = act_fn(env, state)
            state, r, done, info = env.step(action)
            decision_ms = (time.perf_counter() - t0) * 1000
            draw(surf, env, label, info["score"], info["steps"], False)
            if done:
                font = pg.font.SysFont("microsoftyahei,simhei,arial", 18)
                cause = env.death_cause or "step_limit"
                msg = (f"本局结束：{info['score']} 分 / {info['steps']} 步 "
                       f"/ {cause} · 空格看下一局")
                bar = font.render(msg, True, (251, 191, 36))
                surf.blit(bar, (12, H - 30))
                pg.display.flip()
                waiting = True
            clock.tick(args.fps)
        else:
            clock.tick(30)
    pg.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
