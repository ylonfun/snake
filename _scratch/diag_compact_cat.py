"""诊断紧凑猫成绩掉一半的原因（2026-12-04）。

对照四种身体/转向增益组合，量三样东西：
  A. 贴墙转向：鼻尖顶墙时还能不能转开（纯物理，不经过策略）；
  B. 贴墙脱离：身体侧面贴墙时能不能转离墙；
  C. 两种手写策略（解析追击 / 内置本能）各跑 N 局的胜率与碰撞。

用法（项目根目录）：
    .venv\\Scripts\\python.exe _scratch\\diag_compact_cat.py --games 60
只读，不改任何产品文件；转向增益通过临时替换 MJCF 字符串实现。
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import snake3d.env as envmod
from snake3d.config import CatMouseConfig
from snake3d.diagnose_stage0 import oracle_action
from snake3d.env import CatMouseEnv
from snake3d.evolve import _instinct_genome, _policy_action

_ORIGINAL_BUILD = envmod.build_mujoco_xml


def _patched_build(kv: float | None):
    def build(config: CatMouseConfig) -> str:
        xml = _ORIGINAL_BUILD(config)
        if kv is None:
            return xml
        xml, count = re.subn(
            r'(name="steer" joint="root_yaw" kv=")[0-9.]+(")', rf"\g<1>{kv}\g<2>", xml
        )
        assert count == 1, "steer actuator not found"
        return xml

    return build


VARIANTS = {
    "cat_kv2": dict(body_model="cat", n_segments=1, kv=2.0),
    "cat_kv20": dict(body_model="cat", n_segments=1, kv=20.0),
    "cat_kv40": dict(body_model="cat", n_segments=1, kv=40.0),
    "chain_kv20": dict(body_model="chain", n_segments=8, kv=None),
}


def make_env(variant: dict) -> CatMouseEnv:
    envmod.build_mujoco_xml = _patched_build(variant["kv"])
    try:
        return CatMouseEnv(
            CatMouseConfig(body_model=variant["body_model"], n_segments=variant["n_segments"])
        )
    finally:
        envmod.build_mujoco_xml = _ORIGINAL_BUILD


def skip_prep(env: CatMouseEnv) -> None:
    for _ in range(env._prep_steps):
        env.step(np.zeros(2))


def wall_turn_test(env: CatMouseEnv) -> dict[str, float]:
    """A：鼻尖顶北墙、朝北，命令「左满舵 + 全速」40 步，看转了多少、离开墙没有。"""
    env.reset(seed=0)
    skip_prep(env)
    radius = env.config.segment_radius
    nose = env.config.segment_length / 2 + radius
    yaw0 = math.pi / 2
    env.data.qpos[env._root_x] = 0.0
    env.data.qpos[env._root_y] = env.config.arena_half_size - nose - 0.005
    env.data.qpos[env._root_yaw] = yaw0
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    touches = 0
    for _ in range(40):
        env.step(np.array([1.0, 1.0]))
        touches += int(env._detect_collision())
    yaw = float(env.data.qpos[env._root_yaw])
    turned = (yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi
    gap = env.config.arena_half_size - float(env.data.qpos[env._root_y]) - nose
    return {"turned_deg": math.degrees(turned), "touch_steps": touches, "nose_gap": gap}


def wall_peel_test(env: CatMouseEnv) -> dict[str, float]:
    """B：身体与北墙平行贴着、朝东，命令「右满舵（离墙）+ 全速」40 步。"""
    env.reset(seed=0)
    skip_prep(env)
    radius = env.config.segment_radius
    env.data.qpos[env._root_x] = 0.0
    env.data.qpos[env._root_y] = env.config.arena_half_size - radius - 0.002
    env.data.qpos[env._root_yaw] = 0.0
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    touches = 0
    for _ in range(40):
        env.step(np.array([-1.0, 1.0]))
        touches += int(env._detect_collision())
    gap = env.config.arena_half_size - float(env.data.qpos[env._root_y]) - radius
    yaw = math.degrees(float(env.data.qpos[env._root_yaw]))
    return {"turned_deg": yaw, "touch_steps": touches, "side_gap": gap}


def free_turn_test(env: CatMouseEnv) -> dict[str, float]:
    """C：空地上从静止「左满舵 + 全速」10 步，量转向速率是否达到 1.8 rad/s。"""
    env.reset(seed=0)
    skip_prep(env)
    env.data.qpos[env._root_x] = 0.0
    env.data.qpos[env._root_y] = 0.0
    env.data.qpos[env._root_yaw] = 0.0
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    rates = []
    for _ in range(10):
        env.step(np.array([1.0, 1.0]))
        rates.append(abs(float(env.data.qvel[env._root_yaw])))
    return {"yaw_rate_max": max(rates), "yaw_rate_last": rates[-1]}


def run_policy(env: CatMouseEnv, kind: str, games: int, seed: int) -> dict[str, float]:
    config = env.config
    if kind == "oracle":
        act = lambda obs: oracle_action(obs, config.n_segments)
    else:
        weights, bias = _instinct_genome(int(env.observation_space.shape[0]))
        act = lambda obs: _policy_action(weights, bias, obs, config)
    wins = collisions = visible = 0
    win_steps: list[int] = []
    for episode in range(games):
        obs, info = env.reset(seed=seed + episode)
        while True:
            obs, _, terminated, truncated, info = env.step(act(obs))
            visible += int(bool(info["prey_visible"]))
            if terminated or truncated:
                break
        if info["captures"] > 0:
            wins += 1
            win_steps.append(int(info["capture_steps"][0]))
        collisions += int(info["collisions"])
    return {
        "win_rate": wins / games,
        "collisions": collisions / games,
        "visible": visible / (games * 240),
        "win_steps": float(np.mean(win_steps)) if win_steps else float("nan"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results: dict[str, dict] = {}
    for name in args.variants.split(","):
        variant = VARIANTS[name]
        env = make_env(variant)
        started = time.perf_counter()
        record = {
            "wall_turn": wall_turn_test(env),
            "wall_peel": wall_peel_test(env),
            "free_turn": free_turn_test(env),
        }
        print(
            f"[{name}] 顶墙转向 {record['wall_turn']['turned_deg']:+.1f}° "
            f"(触墙 {record['wall_turn']['touch_steps']}/40 步) | "
            f"贴墙脱离 转了 {record['wall_turn']['turned_deg']:+.1f}°→"
            f"终态朝向 {record['wall_peel']['turned_deg']:+.1f}°，离墙间隙 {record['wall_peel']['side_gap']:.3f} m "
            f"(触墙 {record['wall_peel']['touch_steps']}/40 步) | "
            f"空地转向峰值 {record['free_turn']['yaw_rate_max']:.2f} rad/s",
            flush=True,
        )
        for kind in ("oracle", "instinct"):
            stats = run_policy(env, kind, args.games, args.seed)
            record[kind] = stats
            print(
                f"    {kind:<8s} {args.games} 局：胜率 {stats['win_rate']:.1%}，"
                f"碰撞 {stats['collisions']:.1f} 次/局，看见老鼠 {stats['visible']:.1%} 时间，"
                f"赢局均步 {stats['win_steps']:.0f}",
                flush=True,
            )
        record["seconds"] = time.perf_counter() - started
        results[name] = record
        env.close()
    if args.out:
        import json
        from pathlib import Path
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
