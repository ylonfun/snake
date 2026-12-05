"""按「动作序列」执行搜索脚本，在 MuJoCo 里评测（诊断脚本，不改产品代码）。

动作语法与 _scratch/search_surrogate.py 相同：
    spin θ            原地转 θ 弧度（正 = 左转），按累计转角判定
    goto x y          纯追踪走到 (x, y) 0.4 m 内
    nav x y           栅格 A* 规划后沿路点走到 (x, y) 0.5 m 内（snake3d/nav.py，2026-12-04 加）
    steer c           等舵 c（c=0.4 → 半径约 2.2 m），序列走完后一直保持最后一段
    orbit cx cy R φ w 绕 (cx, cy) 半径 R 走 φ 弧度
    hold T            保持上一动作 T 秒
看见鼠时一律走手写本能（CatPolicy 本能基因），与 eval_pursuit「巡游搜索·本能追击」同口径。
让路规则与产品相同：前净空 < 1.2 m → 朝净空大侧转、速度 0.6（goto 额外要求朝向误差 < 0.7）。
用法：python _scratch/patrol_v2.py --games 300 --workers 12 --plan "spin 1.021; goto 0.056 3.552; spin 1.926; steer 0.461"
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

from snake3d.config import CatMouseConfig, observation_dim  # noqa: E402
from snake3d.coevolve import load_mouse_genome  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402
from snake3d.evolve import CatPolicy, _instinct_genome  # noqa: E402
from snake3d.nav import NavMap, PathFollower  # noqa: E402

TWO_PI = 2.0 * math.pi
_NAV_CACHE: dict[tuple[float, float], NavMap] = {}


def nav_map(env: CatMouseEnv, margin: float | None = None) -> NavMap:
    """同一进程内只建一次栅格（按场地半宽 + 膨胀边距缓存）。"""
    key = (float(env.config.arena_half_size), -1.0 if margin is None else float(margin))
    if key not in _NAV_CACHE:
        _NAV_CACHE[key] = NavMap(
            env.obstacles + env.nest_walls, key[0], **({} if margin is None else {"margin": margin})
        )
    return _NAV_CACHE[key]


def parse(text: str) -> list[tuple]:
    actions = []
    for token in text.split(";"):
        parts = token.split()
        if not parts:
            continue
        kind = parts[0]
        if kind == "spin":
            actions.append(("spin", float(parts[1])))
        elif kind == "goto":
            actions.append(("goto", float(parts[1]), float(parts[2])))
        elif kind == "nav":
            actions.append(("nav", float(parts[1]), float(parts[2])))
        elif kind == "steer":
            # steer auto = 等舵随速度缩放（0.4 × 实际速度 / 1.8），让绕圈半径不随速度档变
            actions.append(("steer", float("nan") if parts[1] == "auto" else float(parts[1])))
        elif kind == "orbit":
            actions.append(("orbit", *[float(v) for v in parts[1:6]]))
        elif kind == "hold":
            actions.append(("hold", float(parts[1])))
        else:
            raise ValueError(kind)
    return actions


class PlanCat:
    def __init__(self, plan: str, config: CatMouseConfig, weak_avoid: bool = False, nav: NavMap | None = None):
        self.actions = parse(plan)
        self.weak_avoid = weak_avoid
        self.avoid_side: float | None = None
        self.instinct = CatPolicy(*_instinct_genome(observation_dim(config)), config)
        self.index = 0
        self.prev_yaw: float | None = None
        self.turn_acc = 0.0
        self.phase_turn = 0.0
        self.last_turn = 0.4
        self.last_speed = 1.0
        self.hold_steps = 0
        self.orbit_theta = None
        self.orbit_travelled = 0.0
        self.spin_started = False
        self.follower = PathFollower(nav) if nav is not None else None
        self.max_speed = float(config.max_speed)
        self.nav_active = False
        self.visible_last = False
        self.nav_replans = 0

    def reset(self) -> None:
        self.instinct.reset()
        self.avoid_side = None
        self.index = 0
        self.prev_yaw = None
        self.turn_acc = 0.0
        self.phase_turn = 0.0
        self.last_turn = 0.4
        self.last_speed = 1.0
        self.hold_steps = 0
        self.orbit_theta = None
        self.orbit_travelled = 0.0
        self.spin_started = False
        self.nav_active = False
        self.visible_last = False
        self.nav_replans = 0

    @staticmethod
    def _decode(obs):
        x = (float(obs[0]) - 0.5) * 16.0
        y = (float(obs[1]) - 0.5) * 16.0
        yaw = math.atan2(2.0 * float(obs[2]) - 1.0, 2.0 * float(obs[3]) - 1.0)
        visible = float(obs[18]) >= 0.5
        front = 4.0 * min(float(obs[12]), float(obs[13]))
        left = 4.0 * min(float(obs[14]), float(obs[15]))
        right = 4.0 * min(float(obs[16]), float(obs[17]))
        return x, y, yaw, visible, front, left, right

    @staticmethod
    def _wrap(angle: float) -> float:
        return (angle + math.pi) % TWO_PI - math.pi

    def _avoid(self, front: float, left: float, right: float, need_heading_ok: bool, err: float) -> np.ndarray | None:
        if front < 1.2 and (not need_heading_ok or abs(err) < 0.7):
            if max(left, right) < 1.2:
                return np.array([1.0 if left >= right else -1.0, 0.6], dtype=np.float32)
            return np.array([1.0 if left >= right else -1.0, 0.6], dtype=np.float32)
        return None

    def _nav_plan(self, x: float, y: float) -> None:
        assert self.follower is not None
        act = self.actions[self.index]
        self.follower.plan((x, y), (float(act[1]), float(act[2])))
        self.nav_active = True
        self.nav_replans += 1

    def _pursue(self, x: float, y: float, yaw: float, tx: float, ty: float, front: float, left: float, right: float) -> np.ndarray:
        """走向目标点（2026-12-04 加强版）：
        1. 朝向误差 > 0.7 rad → 原地对准（速度 0），不再带速画大弧撞别的东西；
        2. 前方 < 1.2 m → 进入「让路」状态：朝净空大侧转、速度 0.6，一直保持到前方 > 1.6 m
           （不按朝向误差开关，否则会在障碍边缘来回抖）。
        用 --weak-avoid 可退回旧逻辑（只在朝向误差 < 0.7 时避障），作对照。"""
        err = self._wrap(math.atan2(ty - y, tx - x) - yaw)
        if self.weak_avoid:
            avoid = self._avoid(front, left, right, True, err)
            if avoid is not None:
                return avoid
            return np.array([float(np.clip(2.0 * err, -1.0, 1.0)), 1.0], dtype=np.float32)
        if self.avoid_side is not None:
            if front > 1.6:
                self.avoid_side = None
            else:
                return np.array([self.avoid_side, 0.6], dtype=np.float32)
        if front < 1.2:
            self.avoid_side = 1.0 if left >= right else -1.0
            return np.array([self.avoid_side, 0.6], dtype=np.float32)
        if abs(err) > 0.7:
            return np.array([float(np.clip(2.0 * err, -1.0, 1.0)), 0.0], dtype=np.float32)
        return np.array([float(np.clip(2.0 * err, -1.0, 1.0)), 1.0], dtype=np.float32)

    def act(self, obs) -> np.ndarray:
        x, y, yaw, visible, front, left, right = self._decode(obs)
        delta = 0.0 if self.prev_yaw is None else abs(self._wrap(yaw - self.prev_yaw))
        self.prev_yaw = yaw
        if visible:
            self.visible_last = True
            return self.instinct.act(obs)
        if self.visible_last:
            # 追丢回到搜索：位置已被追击带偏，导航中的路要从当前位置重算
            self.visible_last = False
            if self.nav_active and self.follower is not None:
                self._nav_plan(x, y)
        self.turn_acc += delta
        self.phase_turn += delta
        while self.index < len(self.actions):
            act = self.actions[self.index]
            kind = act[0]
            if kind == "spin":
                target = float(act[1])
                sign = 1.0 if target >= 0.0 else -1.0
                if not self.spin_started:
                    # 进入自转段的第一步：把前面.goto 期间累加的转角清零
                    self.phase_turn = 0.0
                    self.spin_started = True
                if self.phase_turn < abs(target) - 0.02:
                    return np.array([sign, 0.0], dtype=np.float32)
                self.phase_turn = 0.0
                self.spin_started = False
                self.index += 1
                continue
            if kind == "nav":
                if self.follower is None:
                    self.index += 1
                    continue
                tx, ty = float(act[1]), float(act[2])
                if not self.nav_active:
                    self._nav_plan(x, y)
                if math.hypot(tx - x, ty - y) <= 0.5 or not self.follower.active:
                    self.nav_active = False
                    self.index += 1
                    continue
                if self.follower.stall_steps > 25:
                    self._nav_plan(x, y)
                    if not self.follower.active:
                        self.nav_active = False
                        self.index += 1
                        continue
                turn, speed, arrived = self.follower.step(x, y, yaw)
                if arrived:
                    self.nav_active = False
                    self.index += 1
                    continue
                if speed > 0.0 and front < 0.9:
                    return np.array([1.0 if left >= right else -1.0, 0.6], dtype=np.float32)
                return np.array([turn, speed], dtype=np.float32)
            if kind == "goto":
                tx, ty = float(act[1]), float(act[2])
                if math.hypot(tx - x, ty - y) > 0.4:
                    return self._pursue(x, y, yaw, tx, ty, front, left, right)
                self.index += 1
                continue
            if kind == "steer":
                self.last_turn, self.last_speed = float(act[1]), 1.0
                self.index += 1
                break
            if kind == "orbit":
                cx, cy, R, phi, w = (float(v) for v in act[1:6])
                if self.orbit_theta is None:
                    self.orbit_theta = math.atan2(y - cy, x - cx)
                    self.orbit_travelled = 0.0
                    # 先到圆上最近点
                    px, py = cx + R * math.cos(self.orbit_theta), cy + R * math.sin(self.orbit_theta)
                    if math.hypot(px - x, py - y) > 0.4:
                        return self._pursue(x, y, yaw, px, py, front, left, right)
                if self.orbit_travelled < abs(phi) - 1e-6:
                    self.orbit_theta += w * (1.6 / R) * 0.1
                    self.orbit_travelled += (1.6 / R) * 0.1
                    tx, ty = cx + R * math.cos(self.orbit_theta), cy + R * math.sin(self.orbit_theta)
                    return self._pursue(x, y, yaw, tx, ty, front, left, right)
                self.orbit_theta = None
                self.index += 1
                continue
            if kind == "hold":
                if self.hold_steps < int(round(float(act[1]) / 0.1)):
                    self.hold_steps += 1
                    avoid = self._avoid(front, left, right, False, 0.0)
                    return avoid if avoid is not None else np.array([self.last_turn, self.last_speed], dtype=np.float32)
                self.hold_steps = 0
                self.index += 1
                continue
            raise ValueError(kind)
        avoid = self._avoid(front, left, right, False, 0.0)
        if avoid is not None:
            return avoid
        turn = self.last_turn
        if math.isnan(turn):
            speed = math.hypot(float(obs[4] - 0.5), float(obs[5] - 0.5)) * 2.0 * self.max_speed
            turn = float(np.clip(0.4 * speed / 1.8, 0.2, 0.6))
        return np.array([turn, self.last_speed], dtype=np.float32)


def _one(task):
    plan, seed, mouse_path, cat_speed, mouse_speed, weak, nav_margin = task
    config = CatMouseConfig(
        prey_type="mouse",
        max_episode_steps=240,
        **({"max_speed": cat_speed} if cat_speed else {}),
        **({"mouse_flee_speed": mouse_speed} if mouse_speed else {}),
    )
    env = CatMouseEnv(config)
    mouse = load_mouse_genome(mouse_path) if mouse_path else None  # 学习型鼠（可选）
    try:
        cat = PlanCat(plan, config, weak_avoid=weak, nav=nav_map(env, nav_margin))
        obs, info = env.reset(seed=seed)
        cat.reset()
        hunt_steps = visible_steps = 0
        first_visible = None
        while True:
            obs, _r, terminated, truncated, info = env.step(
                cat.act(obs), mouse_action=mouse.act(env) if mouse is not None else None
            )
            if info["phase"] == "hunt":
                hunt_steps += 1
                v = int(bool(info["prey_visible"]))
                visible_steps += v
                if v and first_visible is None:
                    first_visible = hunt_steps
            if terminated or truncated:
                break
        return {
            "captured": int(info["captures"]) > 0,
            "visible_steps": visible_steps,
            "first_visible": first_visible,
            "hunt_steps": hunt_steps,
            "capture_steps": int(info["steps"]),
            "collisions": int(info["collisions"]),
            "nav_replans": int(cat.nav_replans),
        }
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--plan", action="append", required=True)
    parser.add_argument("--names", action="append", default=[])
    parser.add_argument("--mouse-genome", type=Path, default=None,
                        help="可选：用学习型鼠代替脚本鼠")
    parser.add_argument("--cat-speed", type=float, default=None, help="可选：固定猫速（泛化口径）")
    parser.add_argument("--mouse-speed", type=float, default=None, help="可选：固定鼠速（泛化口径）")
    parser.add_argument("--weak-avoid", action="store_true",
                        help="goto 用旧的弱避障（只在朝向误差 < 0.7 时避障），作对照")
    parser.add_argument("--out", type=Path, default=Path("_scratch/patrol_v2.json"))
    parser.add_argument("--nav-margin", type=float, default=None,
                        help="可选：栅格膨胀边距（米），默认 0.45")
    args = parser.parse_args()
    seeds = [args.seed + i for i in range(args.games)]
    mouse_arg = str(args.mouse_genome) if args.mouse_genome else None
    tasks = [
        (plan, seed, mouse_arg, args.cat_speed, args.mouse_speed, args.weak_avoid, args.nav_margin)
        for plan in args.plan
        for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, tasks))
    per = len(seeds)
    summary = []
    for index, plan in enumerate(args.plan):
        chunk = results[index * per:(index + 1) * per]
        wins = sum(r["captured"] for r in chunk)
        never = sum(1 for r in chunk if r["visible_steps"] == 0)
        name = args.names[index] if index < len(args.names) else plan
        row = {
            "name": name,
            "plan": plan,
            "games": per,
            "win_rate": wins / per,
            "wins": wins,
            "never_saw": never / per,
            "first_visible_median_seen": float(np.median([r["first_visible"] for r in chunk if r["first_visible"] is not None])) if any(r["first_visible"] is not None for r in chunk) else None,
            "steps_mean_win": float(np.mean([r["capture_steps"] for r in chunk if r["captured"]])) if wins else None,
            "collisions_mean": float(np.mean([r["collisions"] for r in chunk])),
            "nav_replans_mean": float(np.mean([r["nav_replans"] for r in chunk])),
        }
        summary.append(row)
        print(f"{name[:60]:60s} 胜率 {row['win_rate']:.3f}（{wins}/{per}） 从未看见 {row['never_saw']:.2f} 首见中位 {row['first_visible_median_seen']} "
              f"赢局步数 {row['steps_mean_win'] and round(row['steps_mean_win'], 1)} 碰撞 {row['collisions_mean']:.1f} 重规划 {row['nav_replans_mean']:.2f}")
    out = args.out
    if out.exists():
        try:
            previous = json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = []
        summary = previous + summary
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
