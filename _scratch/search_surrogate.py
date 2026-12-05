"""搜索路径的离线覆盖代理（诊断脚本，不改产品代码）。

MuJoCo 一局要 0.1 s，300 局要 30 s，筛不动几百个路径变体；这里用几何代理先把路径族筛一遍：
    猫      单车运动学：速度 1.6 m/s、转向 ≤ 1.8 rad/s（原地转时速度 0）
    鼠      静止，出生点在合法区域均匀网格上（不含掩体与巢穴），追捕阶段开始就不动
    看见    视距 8 m、张角 ±60°、视线不被掩体挡（用 env 的真实形状与 segment_blocked）
    抓到    t_catch = t_seen + d / 1.2 + 0.8（按 MuJoCo 赢局「首见 2.3 s、6.9 s 抓到」粗校）
    赢      t_catch ≤ 回合 14.4 s
路径用一串动作描述：
    ("spin", θ)            原地转 θ 弧度（正 = 左转）
    ("goto", x, y)         走到 (x, y)，纯追踪转向
    ("steer", c, T)        等舵 c 转 T 秒（c=0.4 → 半径约 2.2 m）
    ("orbit", cx, cy, R, φ, ω)   绕 (cx, cy) 半径 R 的圆走 φ 弧度（ω 为角速度符号，正 = 逆时针）
    ("hold", T)            保持当前动作 T 秒
    最后一段会自动延长到回合结束。
用法：
    python _scratch/search_surrogate.py                 # 校准：对已知 MuJoCo 结果的变体
    python _scratch/search_surrogate.py --eval "spin 6.28" "steer 0.4 20"
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.geometry import segment_blocked  # noqa: E402

DT = 0.1
HUNT_STEPS = 144
SPEED = 1.6
MAX_TURN = 1.8
VIEW = 8.0
HALF_FOV = math.pi / 3.0
CHASE_SPEED = 1.2
CHASE_OVERHEAD = 0.8


def spawn_grid(env: CatMouseEnv, spacing: float = 0.4) -> np.ndarray:
    limit = env._arena_prey_limit()
    margin = env.config.prey_radius + 0.04
    pts = []
    xs = np.arange(-limit, limit + 1e-9, spacing)
    for x in xs:
        for y in xs:
            point = (float(x), float(y))
            if any(shape.contains_point(point, margin) for shape in env._radar_shapes):
                continue
            if env.nest is not None and env.nest.contains_point(point, margin):
                continue
            pts.append(point)
    return np.array(pts, dtype=np.float64)


class World:
    """猫的运动学 + 与产品相同的让路规则（前净空 < 1.2 m → 朝净空大侧转、速度 0.6）。

    另记一个粗略的「撞上」计数：猫身位置沿前进方向的净空 < 0.3 m 且还在全速走。
    """

    def __init__(self, env: CatMouseEnv):
        self.env = env
        self.offset = float(env.config.head_offset)
        self.collisions = 0
        self.avoid_steps = 0
        self.x = self.y = self.yaw = 0.0

    def _clearance(self, angle: float) -> float:
        head = (self.x + self.offset * math.cos(self.yaw), self.y + self.offset * math.sin(self.yaw))
        wall, obstacle = self.env._ray_clearance(np.array(head), angle)
        return min(wall, obstacle)

    def step(self, v: float, w: float) -> tuple[float, float]:
        if v > 0.2:
            front = self._clearance(self.yaw)
            if front < 1.2:
                left = self._clearance(self.yaw + math.pi / 3.0)
                right = self._clearance(self.yaw - math.pi / 3.0)
                w = MAX_TURN if left >= right else -MAX_TURN
                v = 0.6 * SPEED
                self.avoid_steps += 1
            body_front = self._clearance(self.yaw)
            if body_front < 0.3 - self.offset:
                self.collisions += 1
        self.yaw = (self.yaw + w * DT + math.pi) % (2.0 * math.pi) - math.pi
        self.x += v * math.cos(self.yaw) * DT
        self.y += v * math.sin(self.yaw) * DT
        return self.x, self.y, self.yaw


def simulate(actions: list[tuple], env: CatMouseEnv) -> tuple[np.ndarray, np.ndarray, dict]:
    """按动作序列生成猫的轨迹，返回位置 (T, 2)、朝向 (T,) 与让路/碰撞计数。"""
    world = World(env)
    xs, ys, yaws = [], [], []
    steer = 0.0
    speed = 0.0
    step = 0

    def advance(v: float, w: float) -> None:
        x, y, yaw = world.step(v, w)
        xs.append(x)
        ys.append(y)
        yaws.append(yaw)

    def where() -> tuple[float, float, float]:
        return world.x, world.y, world.yaw

    index = 0
    while step < HUNT_STEPS:
        if index < len(actions):
            act = actions[index]
            kind = act[0]
            if kind == "spin":
                target = float(act[1])
                sign = 1.0 if target >= 0 else -1.0
                turned = 0.0
                while turned < abs(target) - 1e-6 and step < HUNT_STEPS:
                    _x, _y, prev = where()
                    advance(0.0, sign * MAX_TURN)
                    turned += abs((world.yaw - prev + math.pi) % (2.0 * math.pi) - math.pi)
                    step += 1
            elif kind == "goto":
                tx, ty = float(act[1]), float(act[2])
                x, y, yaw = where()
                while math.hypot(tx - x, ty - y) > 0.4 and step < HUNT_STEPS:
                    err = (math.atan2(ty - y, tx - x) - yaw + math.pi) % (2.0 * math.pi) - math.pi
                    advance(SPEED, float(np.clip(2.0 * err, -MAX_TURN, MAX_TURN)))
                    step += 1
                    x, y, yaw = where()
            elif kind == "steer":
                c, T = float(act[1]), float(act[2])
                for _ in range(int(round(T / DT))):
                    if step >= HUNT_STEPS:
                        break
                    advance(SPEED, MAX_TURN * c)
                    step += 1
                steer, speed = c, 1.0
            elif kind == "orbit":
                cx, cy, R, phi, w = (float(v) for v in act[1:6])
                x, y, yaw = where()
                theta0 = math.atan2(y - cy, x - cx)
                px, py = cx + R * math.cos(theta0), cy + R * math.sin(theta0)
                while math.hypot(px - x, py - y) > 0.4 and step < HUNT_STEPS:
                    err = (math.atan2(py - y, px - x) - yaw + math.pi) % (2.0 * math.pi) - math.pi
                    advance(SPEED, float(np.clip(2.0 * err, -MAX_TURN, MAX_TURN)))
                    step += 1
                    x, y, yaw = where()
                theta = theta0
                travelled = 0.0
                while travelled < abs(phi) - 1e-6 and step < HUNT_STEPS:
                    theta += w * (SPEED / R) * DT
                    travelled += (SPEED / R) * DT
                    tx, ty = cx + R * math.cos(theta), cy + R * math.sin(theta)
                    err = (math.atan2(ty - y, tx - x) - yaw + math.pi) % (2.0 * math.pi) - math.pi
                    advance(SPEED, float(np.clip(2.0 * err, -MAX_TURN, MAX_TURN)))
                    step += 1
                    x, y, yaw = where()
            elif kind == "hold":
                for _ in range(int(round(float(act[1]) / DT))):
                    if step >= HUNT_STEPS:
                        break
                    advance(SPEED * speed, MAX_TURN * steer)
                    step += 1
            else:
                raise ValueError(kind)
            index += 1
        else:
            advance(SPEED * speed, MAX_TURN * steer)
            step += 1
    return np.array([xs, ys]).T, np.array(yaws), {"collisions": world.collisions, "avoid_steps": world.avoid_steps}


def evaluate(points: np.ndarray, shapes, pos: np.ndarray, yaw: np.ndarray) -> dict:
    n = len(points)
    seen_at = np.full(n, np.inf)
    seen_d = np.full(n, np.inf)
    for t in range(len(pos)):
        d = np.hypot(points[:, 0] - pos[t, 0], points[:, 1] - pos[t, 1])
        cand = (seen_at == np.inf) & (d <= VIEW)
        if not cand.any():
            continue
        idx = np.nonzero(cand)[0]
        bearing = np.arctan2(points[idx, 1] - pos[t, 1], points[idx, 0] - pos[t, 0]) - yaw[t]
        bearing = (bearing + math.pi) % (2.0 * math.pi) - math.pi
        for j in idx[np.abs(bearing) <= HALF_FOV]:
            if segment_blocked(shapes, (float(pos[t, 0]), float(pos[t, 1])), (float(points[j, 0]), float(points[j, 1]))):
                continue
            seen_at[j] = t
            seen_d[j] = d[j]
    t_catch = seen_at * DT + seen_d / CHASE_SPEED + CHASE_OVERHEAD
    win = t_catch <= HUNT_STEPS * DT
    return {
        "win": float(win.mean()),
        "never": float((seen_at == np.inf).mean()),
        "late": float(((seen_at != np.inf) & ~win).mean()),
        "seen_by_5s": float((seen_at * DT <= 5.0).mean()),
    }


def parse(text: str) -> list[tuple]:
    actions = []
    for token in text.split(";"):
        parts = token.split()
        if not parts:
            continue
        kind = parts[0]
        if kind == "spin":
            actions.append(("spin", float(parts[1]) if len(parts) > 1 else 2 * math.pi))
        elif kind == "goto":
            actions.append(("goto", float(parts[1]), float(parts[2])))
        elif kind == "steer":
            actions.append(("steer", float(parts[1]), float(parts[2]) if len(parts) > 2 else 20.0))
        elif kind == "orbit":
            actions.append(("orbit", *[float(v) for v in parts[1:6]]))
        elif kind == "hold":
            actions.append(("hold", float(parts[1])))
        else:
            raise ValueError(kind)
    return actions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="append", default=[])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    env = CatMouseEnv(CatMouseConfig(prey_type="mouse", max_episode_steps=240))
    try:
        points = spawn_grid(env)
        shapes = env.obstacles
        print(f"出生点 {len(points)} 个（0.4 m 网格），掩体 {len(shapes)} 个")
        variants = {
            "spin（对照 MuJoCo 54.7%）": "spin 6.28; hold 20",
            "spin_x（58.3%）": "spin 6.28; goto 6.5 0; goto -6.5 0; goto 6.5 0",
            "arc35 只大圈（50.7%）": "steer 0.35 30",
            "spin_arc35（68.7%）": "spin 6.28; steer 0.35 20",
            "spin_arc40 产品（69.3%）": "spin 6.28; steer 0.40 20",
            "spin_arc50（59.0%）": "spin 6.28; steer 0.50 20",
            "spin_arc20（54.3%）": "spin 6.28; steer 0.20 20",
            "spin2_arc35（62.3%）": "spin 12.57; steer 0.35 20",
            "quad_spin（47.7%，碰撞多）": "spin 6.28; goto 4 -4; spin 6.28; goto 4 4; spin 6.28; goto -4 4; spin 6.28; goto -4 -4; spin 6.28",
        }
        for text in args.eval:
            variants[f"自定义：{text}"] = text
        results = {}
        for label, text in variants.items():
            t0 = time.time()
            pos, yaw, extra = simulate(parse(text), env)
            r = evaluate(points, shapes, pos, yaw)
            r.update(extra)
            results[label] = r
            print(f"{label:34s} 预测胜率 {r['win']:.3f}  从未看见 {r['never']:.2f}  看见太晚 {r['late']:.2f}  5 s 内看见 {r['seen_by_5s']:.2f}"
                  f"  让路步 {extra['avoid_steps']:3d}  撞上 {extra['collisions']:3d}  ({time.time() - t0:.1f} s)")
        if args.out:
            args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
