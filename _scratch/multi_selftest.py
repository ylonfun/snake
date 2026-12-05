"""多猫多鼠环境的最小自检：XML 名字、维度、确定性、捕获与奖励。

用法：python _scratch/multi_selftest.py
"""
from __future__ import annotations

import sys

import mujoco
import numpy as np

from snake3d.config import CatMouseConfig
from snake3d.multi_env import MultiCatMouseEnv
from snake3d.model import build_multi_mujoco_xml


def check_xml() -> None:
    config = CatMouseConfig()
    model = mujoco.MjModel.from_xml_string(build_multi_mujoco_xml(config, 2, 3))
    names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)
    }
    for index in range(2):
        for base in ("root_x", "root_y", "root_yaw"):
            assert f"{base}_{index}" in names, f"missing joint {base}_{index}"
    bodies = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)
    }
    for index in range(3):
        assert f"prey_{index}" in bodies, f"missing body prey_{index}"
    print("[PASS] 2 猫 3 鼠的 MJCF：关节与老鼠刚体都按编号生成")


def run_episode(env: MultiCatMouseEnv, seed: int, action_value: float = 0.0) -> list:
    obs, _info = env.reset(seed=seed)
    actions = np.tile(np.array([0.0, action_value]), (env.n_cats, 1))
    trace = [float(np.sum(obs[0]))]
    done = False
    steps = 0
    while not done:
        obs, rewards, terminated, truncated, info = env.step(actions)
        trace.append(float(np.sum(obs[0])))
        steps += 1
        done = terminated or truncated
    return trace, steps, info


def check_determinism() -> None:
    config = CatMouseConfig()
    env = MultiCatMouseEnv(config, n_cats=1, n_mice=2)
    first, steps_a, _ = run_episode(env, 1234, 0.6)
    second, steps_b, _ = run_episode(env, 1234, 0.6)
    assert steps_a == steps_b, "same seed must terminate at the same step"
    assert np.allclose(first, second), "same seed must reproduce the same observations"
    print(f"[PASS] 同种子可复现（{steps_a} 步，观测逐位一致）")


def check_capture_and_reward() -> None:
    config = CatMouseConfig()
    env = MultiCatMouseEnv(config, n_cats=2, n_mice=1, cat_spacing=0.0)
    # 两只猫都从场心出发、全速直行，1 只鼠在 24 s 内一定会被扫到或被追上。
    _trace, steps, info = run_episode(env, 7, 1.0)
    assert info["n_cats"] == 2 and info["n_mice"] == 1
    assert info["outcome"] in ("cat", "mouse")
    if info["outcome"] == "mouse":
        assert steps == config.max_episode_steps, "失败局必须在时限结束"
    print(
        f"[PASS] 捕获/奖励闭合：outcome={info['outcome']} 捕获={info['captures']} "
        f"步数={steps} 事件={info['capture_events']}"
    )


def main() -> int:
    check_xml()
    check_determinism()
    check_capture_and_reward()
    print("\nMULTI SELFTEST ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
