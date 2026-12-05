"""「巡游 + 追击」脚本基线（诊断脚本，不改产品代码）：猫要是会系统地搜，天花板在哪？

只用猫自己的观测（位置、朝向、三向净空、看见鼠时的方位），不用任何上帝视角：
    看见鼠  → 解析追击（和 eval_pursuit 的「解析追击」一样：对准、全速）
    看不见  → 按下面的方式巡游
变体（轨道 = 割草机路径的 y 坐标，x 在 ±6.5 m 之间来回，到头换下一条轨道）：
    center1     只走中线 y = 0（120° 视野 × 8 m 视距的理论扫掠半宽 6.9 m）
    sweep2b     y = ±2 m
    sweep3b     y = −4 / 0 / +4 m
    ring        绕场心转圈（半径 4.5 m）
    <任一>+ls   鼠刚消失时先去「最后看见的位置」，到了再回到巡游
避障：只有在「目标方向被挡」（朝向误差 < 0.7 rad 且前方净空 < 1.2 m）时才朝净空更大的一侧转。
用法：python _scratch/patrol_baseline.py --games 300 --workers 8 --modes center1 sweep2b sweep3b center1+ls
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

from snake3d.config import CatMouseConfig  # noqa: E402
from snake3d.env import CatMouseEnv  # noqa: E402

TRACK_X = 6.5
TRACKS = {
    "center1": (0.0,),
    "sweep2b": (2.0, -2.0),
    "sweep2": (4.0, -4.0),
    "sweep3": (-5.0, 0.0, 5.0),
    "sweep3b": (-4.0, 0.0, 4.0),
}


class PatrolCat:
    def __init__(self, mode: str):
        self.last_seen = mode.endswith("+ls")
        base = mode[:-3] if self.last_seen else mode
        self.mode = base
        self.tracks = TRACKS.get(base, (0.0,))
        self.last_seen_pos: np.ndarray | None = None
        self.last_seen_until = 0
        self.track_index = 0
        self.direction = 1.0
        self.step_count = 0
        self.started = False
        self.prev_yaw: float | None = None
        self.accum_turn = 0.0
        self.phase = 0
        self.waypoints: list[tuple[float, float]] = []
        self.spin_turn = 0.0
        self.spinning = False

    QUAD_SPIN_WAYPOINTS = ((0.0, 0.0), (4.0, -4.0), (4.0, 4.0), (-4.0, 4.0), (-4.0, -4.0))

    def reset(self) -> None:
        self.last_seen_pos = None
        self.last_seen_until = 0
        self.step_count = 0
        self.started = False
        self.track_index = 0
        self.direction = 1.0
        self.prev_yaw = None
        self.accum_turn = 0.0
        self.phase = 0
        self.waypoints = []
        self.spin_turn = 0.0
        self.spinning = False

    @staticmethod
    def _decode(obs):
        x = (float(obs[0]) - 0.5) * 16.0
        y = (float(obs[1]) - 0.5) * 16.0
        yaw = math.atan2(2.0 * float(obs[2]) - 1.0, 2.0 * float(obs[3]) - 1.0)
        visible = float(obs[18]) >= 0.5
        dx, dy = (float(obs[6]) - 0.5) * 32.0, (float(obs[7]) - 0.5) * 32.0
        front = 4.0 * min(float(obs[12]), float(obs[13]))
        left = 4.0 * min(float(obs[14]), float(obs[15]))
        right = 4.0 * min(float(obs[16]), float(obs[17]))
        return x, y, yaw, visible, dx, dy, front, left, right

    def _target(self, x: float, y: float) -> tuple[float, float] | None:
        if self.mode == "quad_spin":
            # 场心转一圈 → 依次去四个象限中心各转一圈（每个象限中心到本象限四角 ≤ 5.7 m < 8 m 视距）
            pts = self.QUAD_SPIN_WAYPOINTS
            if self.phase >= len(pts):
                return None
            tx, ty = pts[self.phase]
            if self.spinning:
                if self.spin_turn >= 2.0 * math.pi - 0.2:
                    self.phase += 1
                    self.spinning = False
                    return self._target(x, y)
                return None
            if math.hypot(tx - x, ty - y) < 0.5:
                self.spinning = True
                self.spin_turn = 0.0
                return None
            return tx, ty
        if self.mode == "ring":
            angle = math.atan2(y, x) + 0.6
            return 4.5 * math.cos(angle), 4.5 * math.sin(angle)
        if self.mode in ("spin_corner", "spin_x"):
            # 先在原地转一整圈（覆盖场心 8 m 半径的圆），再去角落 / 沿出生朝向扫到底
            if self.accum_turn < 2.0 * math.pi - 0.2:
                return None
            if self.phase == 0:
                if self.mode == "spin_corner":
                    cx = 6.5 if x >= 0.0 else -6.5
                    cy = 6.5 if y >= 0.0 else -6.5
                    self.waypoints = [(cx, cy), (-cx, -cy)]
                else:
                    self.waypoints = [(6.5, 0.0), (-6.5, 0.0)]
                self.phase = 1
            while self.waypoints and math.hypot(self.waypoints[0][0] - x, self.waypoints[0][1] - y) < 0.8:
                self.waypoints.pop(0)
            if not self.waypoints:
                return x, y
            return self.waypoints[0]
        if not self.started:
            self.track_index = int(min(range(len(self.tracks)), key=lambda i: abs(self.tracks[i] - y)))
            self.direction = 1.0
            self.started = True
        track_y = self.tracks[self.track_index]
        on_track = abs(y - track_y) <= 0.6
        if on_track and x * self.direction >= TRACK_X:
            self.track_index = (self.track_index + 1) % len(self.tracks)
            self.direction = -self.direction
        tx = float(np.clip(x + self.direction * 2.5, -TRACK_X, TRACK_X))
        if not on_track:
            tx = float(np.clip(x, -TRACK_X, TRACK_X))
        return tx, track_y

    def act(self, obs) -> np.ndarray:
        self.step_count += 1
        x, y, yaw, visible, dx, dy, front, left, right = self._decode(obs)
        delta = 0.0
        if self.prev_yaw is not None:
            delta = abs((yaw - self.prev_yaw + math.pi) % (2.0 * math.pi) - math.pi)
        self.prev_yaw = yaw
        self.accum_turn += delta
        if self.spinning:
            self.spin_turn += delta
        if visible:
            self.last_seen_pos = np.array([x + dx, y + dy])
            self.last_seen_until = self.step_count + 60
            # 解析追击：和 eval_pursuit 的「解析追击」完全一样，不避障
            target_yaw = math.atan2(dy, dx)
            err = (target_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi
            return np.array([float(np.clip(2.0 * err, -1.0, 1.0)), 1.0], dtype=np.float32)
        if self.mode == "spin":
            return np.array([1.0, 0.0], dtype=np.float32)
        if self.mode.startswith("arc"):
            # 等速等舵：转舵 c → 角速度 1.8c，半径 v/(1.8c)。c=0.35 → 半径约 2.5 m
            return np.array([float(self.mode[3:]) / 100.0, 1.0], dtype=np.float32)
        if self.mode.startswith("spiral"):
            # 平滑螺线：转舵从 1 线性降到 0.35（累计转角 2π 处），速度从 0.2 线性升到 1；
            # 这是「累计转角」特征下线性策略能表达的形状（带 a 后缀 = 带避障）
            acc = self.accum_turn
            turn = max(0.35, 1.0 - (0.65 / (2.0 * math.pi)) * acc)
            speed = min(1.0, 0.2 + (0.8 / (2.0 * math.pi)) * acc)
            if self.mode.endswith("a") and front < 1.2:
                return np.array([1.0 if left >= right else -1.0, 0.6], dtype=np.float32)
            return np.array([turn, speed], dtype=np.float32)
        if self.mode.startswith(("spin_arc", "spinH_arc", "spin2_arc")):
            # 先在原地转（spin_ 一整圈 / spinH_ 半圈 / spin2_ 两圈），再改成等舵大圈扫：
            # 转舵 = 数字 / 100（spin_arc35 → 0.35，半径约 2.5 m）；r 后缀 = 反方向；a 后缀 = 带避障
            body = self.mode.replace("spinH_", "", 1).replace("spin2_", "", 1).replace("spin_", "", 1)
            avoid = body.endswith("a")
            body = body.removesuffix("a")
            sign = -1.0 if body.endswith("r") else 1.0
            turn = sign * float(body.removeprefix("arc").removesuffix("r")) / 100.0
            turns_needed = 2.0 if self.mode.startswith("spin2_") else 0.5 if self.mode.startswith("spinH_") else 1.0
            if self.accum_turn < turns_needed * 2.0 * math.pi - 0.2:
                return np.array([sign, 0.0], dtype=np.float32)
            if avoid and front < 1.2:
                return np.array([1.0 if left >= right else -1.0, 0.6], dtype=np.float32)
            return np.array([turn, 1.0], dtype=np.float32)
        if self.mode == "quad_spin" and self._target(x, y) is None:
            return np.array([1.0, 0.0], dtype=np.float32)
        target = None
        if (
            self.last_seen
            and self.last_seen_pos is not None
            and self.step_count < self.last_seen_until
        ):
            tx, ty = self.last_seen_pos
            if math.hypot(tx - x, ty - y) < 0.5:
                self.last_seen_until = 0
            else:
                target = (tx, ty)
        if target is None:
            target = self._target(x, y)
        if target is None:
            return np.array([1.0, 0.0], dtype=np.float32)
        tx, ty = target
        target_yaw = math.atan2(ty - y, tx - x)
        err = (target_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi
        turn = float(np.clip(2.0 * err, -1.0, 1.0))
        speed = 1.0
        # 避障：只有目标方向被挡时才让路
        if front < 1.2 and abs(err) < 0.7:
            turn = 1.0 if left >= right else -1.0
            if max(left, right) < 1.2:
                turn, speed = 1.0, 0.6
        return np.array([turn, speed], dtype=np.float32)


def _one(task):
    mode, seed = task
    config = CatMouseConfig(prey_type="mouse", max_episode_steps=240)
    env = CatMouseEnv(config)
    try:
        cat = PatrolCat(mode)
        obs, info = env.reset(seed=seed)
        cat.reset()
        hunt_steps = visible_steps = 0
        while True:
            obs, _r, terminated, truncated, info = env.step(cat.act(obs))
            if info["phase"] == "hunt":
                hunt_steps += 1
                visible_steps += int(bool(info["prey_visible"]))
            if terminated or truncated:
                break
        captures = int(info["captures"])
        return {
            "seed": seed,
            "captures": captures,
            "first_capture": (list(info["capture_steps"]) or [None])[0],
            "steps": int(info["steps"]),
            "collisions": int(info["collisions"]),
            "visible_ratio": visible_steps / max(1, hunt_steps),
            "outcome": info["outcome"],
        }
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--modes", nargs="+", default=["center1", "sweep2b", "sweep3b", "center1+ls"])
    parser.add_argument("--out", type=Path, default=Path("_scratch/patrol_baseline.json"))
    args = parser.parse_args()
    seeds = [args.seed + i for i in range(args.games)]
    tasks = [(m, s) for m in args.modes for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, tasks))
    summary = {}
    for index, mode in enumerate(args.modes):
        rows = results[index * args.games:(index + 1) * args.games]
        wins = [r for r in rows if r["captures"] > 0]
        rate = len(wins) / args.games
        se = math.sqrt(max(rate * (1 - rate), 1e-9) / args.games)
        firsts = [r["first_capture"] for r in wins]
        summary[mode] = {
            "win_rate": rate,
            "se": se,
            "wins": len(wins),
            "mean_first_capture": float(np.mean(firsts)) if firsts else None,
            "mean_collisions": float(np.mean([r["collisions"] for r in rows])),
            "mean_visible_ratio": float(np.mean([r["visible_ratio"] for r in rows])),
            "never_saw": sum(1 for r in rows if r["visible_ratio"] == 0.0) / args.games,
        }
        s = summary[mode]
        fc = f"{s['mean_first_capture']:.1f}" if s["mean_first_capture"] is not None else "-"
        print(f"{mode:11s} 胜率 {rate:.3f} ±{se:.3f} ({len(wins)}/{args.games})  赢局首捕均步 {fc}  "
              f"可见占比 {s['mean_visible_ratio']:.2f}  从未看见 {s['never_saw']:.2f}  碰撞 {s['mean_collisions']:.1f}")
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
