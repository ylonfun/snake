"""紧凑猫物理修法的对照矩阵（2026-12-04）。

四种缺陷假设各自的修法做成可开关的补丁，组合成若干变体，每个变体一个进程并行跑：
  惯性      inertia=explicit（现状：硬写 0.05）| auto（让 MuJoCo 按胶囊几何算，5 kg）
  转向增益  kv=2（现状）| 20 | 30
  摩擦      friction=1.0（默认）| 0.5
  头部原点  head=0（现状：身体中心）| 0.35（身体前半球中心，等价于旧链式的「头节中心」）
  身体      cat | chain（8 节 × 0.42 m 的旧几何，对照 11-24 的数字）

量三样：A 贴墙转向（纯物理）；B 两种手写策略各 N 局；C 物理失稳（MuJoCo bad-QACC）次数。

用法（项目根目录）：
    .venv\\Scripts\\python.exe _scratch\\diag_cat_fixes.py --games 100
只读，不改任何产品文件。
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import snake3d.env as envmod
from snake3d.config import CatMouseConfig
from snake3d.diagnose_stage0 import oracle_action
from snake3d.env import CatMouseEnv
from snake3d.evolve import _instinct_genome, _policy_action

_ORIGINAL_BUILD = envmod.build_mujoco_xml


def _patched_xml(xml: str, inertia: str, kv: float, friction: float | None) -> str:
    if inertia == "auto":
        xml, count = re.subn(
            r'<inertial pos="0 0 0" mass="5" diaginertia="0\.05 0\.05 0\.05"/>', "", xml
        )
        assert count == 1, "cat inertial not found"
        xml, count = re.subn(
            r'(name="segment_0_geom" type="capsule"[^>]*?)density="50"', r'\g<1>density="128.5"', xml
        )
        assert count == 1, "cat capsule not found"
    xml, count = re.subn(r'(name="steer" joint="root_yaw" kv=")[0-9.]+(")', rf"\g<1>{kv}\g<2>", xml)
    assert count == 1, "steer actuator not found"
    if friction is not None:
        xml, count = re.subn(
            r'(name="segment_0_geom" type="capsule")', rf'\g<1> friction="{friction} 0.005 0.0001"', xml
        )
        assert count == 1, "cat capsule not found"
    return xml


def _patched_env_build(inertia: str, kv: float, friction: float | None):
    def build(config: CatMouseConfig) -> str:
        return _patched_xml(_ORIGINAL_BUILD(config), inertia, kv, friction)

    return build


VARIANTS: dict[str, dict] = {
    "P0_now": dict(inertia="explicit", kv=2.0, friction=None, head=0.0, body="cat"),
    "P1_auto_kv20": dict(inertia="auto", kv=20.0, friction=None, head=0.0, body="cat"),
    "P2_auto_kv30": dict(inertia="auto", kv=30.0, friction=None, head=0.0, body="cat"),
    "P3_auto_kv20_f05": dict(inertia="auto", kv=20.0, friction=0.5, head=0.0, body="cat"),
    "P4_auto_kv20_head": dict(inertia="auto", kv=20.0, friction=None, head=0.35, body="cat"),
    "P5_auto_kv30_head": dict(inertia="auto", kv=30.0, friction=None, head=0.35, body="cat"),
    "P6_auto_kv20_f05_head": dict(inertia="auto", kv=20.0, friction=0.5, head=0.35, body="cat"),
    "REF_chain_old": dict(inertia="explicit", kv=20.0, friction=None, head=0.0, body="chain"),
}


def make_env(variant: dict) -> CatMouseEnv:
    body = variant["body"]
    envmod.build_mujoco_xml = _patched_env_build(variant["inertia"], variant["kv"], variant["friction"])
    try:
        config = (
            CatMouseConfig(body_model="chain", n_segments=8, segment_length=0.42)
            if body == "chain"
            else CatMouseConfig()
        )
        env = CatMouseEnv(config)
    finally:
        envmod.build_mujoco_xml = _ORIGINAL_BUILD
    offset = float(variant["head"])
    if offset:
        root_x, root_y, root_yaw = env._root_x, env._root_y, env._root_yaw

        def head(_env=env, _x=root_x, _y=root_y, _yaw=root_yaw, _o=offset):
            yaw = float(_env.data.qpos[_yaw])
            return np.array(
                [
                    _env.data.qpos[_x] + _o * math.cos(yaw),
                    _env.data.qpos[_y] + _o * math.sin(yaw),
                ],
                dtype=np.float64,
            )

        env._head_position = head  # 实例属性遮蔽类方法：所有 self._head_position() 都走它
    return env


def skip_prep(env: CatMouseEnv) -> None:
    for _ in range(env._prep_steps):
        env.step(np.zeros(2))


def wall_turn_test(env: CatMouseEnv) -> dict[str, float]:
    env.reset(seed=0)
    skip_prep(env)
    radius = env.config.segment_radius
    half = env.config.segment_length / 2
    nose = half + radius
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


def free_turn_test(env: CatMouseEnv) -> dict[str, float]:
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


def _bad_qacc(env: CatMouseEnv) -> int:
    return int(env.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)


def run_variant(task: tuple[str, int, int]) -> tuple[str, dict]:
    name, games, seed = task
    variant = VARIANTS[name]
    env = make_env(variant)
    started = time.perf_counter()
    mass = float(env.model.body_mass[
        int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "segment_0"))
    ])
    inertia = float(env.model.body_inertia[
        int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "segment_0")), 2
    ])
    record = {
        "mass": mass,
        "inertia_zz": inertia,
        "wall_turn": wall_turn_test(env),
        "free_turn": free_turn_test(env),
    }
    for kind in ("oracle", "instinct"):
        stats = run_policy(env, kind, games, seed)
        stats["bad_qacc"] = _bad_qacc(env)
        record[kind] = stats
    record["seconds"] = time.perf_counter() - started
    env.close()
    return name, record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--out", default=str(ROOT / "_scratch" / "diag_cat_fixes.json"))
    args = parser.parse_args()
    names = args.variants.split(",")
    started = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(len(names), 16)) as pool:
        results = dict(pool.map(run_variant, [(n, args.games, args.seed) for n in names]))
    print(f"全部完成，用时 {time.perf_counter() - started:.0f} 秒")
    for name in names:
        r = results[name]
        print(
            f"[{name}] 质量 {r['mass']:.2f} kg、绕 z 惯量 {r['inertia_zz']:.3f} | "
            f"顶墙 4 秒转 {r['wall_turn']['turned_deg']:+.1f}°（触墙 {r['wall_turn']['touch_steps']}/40，"
            f"鼻尖离墙 {r['wall_turn']['nose_gap']:.3f} m）| 空地转向峰值 {r['free_turn']['yaw_rate_max']:.2f} rad/s"
        )
        for kind in ("oracle", "instinct"):
            s = r[kind]
            print(
                f"    {kind:<8s} {args.games} 局：胜率 {s['win_rate']:.1%}，碰撞 {s['collisions']:.1f} 次/局，"
                f"看见老鼠 {s['visible']:.1%} 时间，赢局均步 {s['win_steps']:.0f}，物理失稳 {s['bad_qacc']} 次"
            )
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
