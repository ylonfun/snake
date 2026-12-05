"""一次性验证：真实 MuJoCo 状态克隆 + 短程 MPC 能否优于内置本能。

只回答「下一步值不值得做 MPC」，不接产品线。运行：
  .venv/Scripts/python.exe _scratch/mpc_probe.py
"""

import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from snake3d.config import CatMouseConfig, stage_overrides, observation_dim
from snake3d.env import CatMouseEnv
from snake3d.evolve import _instinct_genome, _policy_action


def snapshot(env):
    size = mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    buf = np.empty(size, dtype=np.float64)
    mujoco.mj_getState(
        env.model, env.data, buf, mujoco.mjtState.mjSTATE_FULLPHYSICS
    )
    mouse = env.mouse
    return {
        "physics": buf,
        "steps": env._steps,
        "captures": env._captures,
        "collision": env._collision,
        "collisions": env._collisions,
        "capture_steps": list(env._capture_steps),
        "last_capture_step": env._last_capture_step,
        "done": env._episode_done,
        "last_action": env._last_action.copy(),
        "prey_velocity": env._prey_velocity.copy(),
        "prey_heading": env._prey_heading,
        "mouse": None
        if mouse is None
        else {
            "position": mouse.position.copy(),
            "velocity": mouse.velocity.copy(),
            "heading": mouse.heading,
            "state": mouse.state,
            "rest_remaining": mouse.rest_remaining,
            "alert_remaining": mouse.alert_remaining,
            "at_nest": mouse.at_nest,
        },
    }


def restore(env, snap):
    mujoco.mj_setState(
        env.model, env.data, snap["physics"], mujoco.mjtState.mjSTATE_FULLPHYSICS
    )
    mujoco.mj_forward(env.model, env.data)
    env._steps = snap["steps"]
    env._captures = snap["captures"]
    env._collision = snap["collision"]
    env._collisions = snap["collisions"]
    env._capture_steps = list(snap["capture_steps"])
    env._last_capture_step = snap["last_capture_step"]
    env._episode_done = snap["done"]
    env._last_action = snap["last_action"].copy()
    env._prey_velocity = snap["prey_velocity"].copy()
    env._prey_heading = snap["prey_heading"]
    if env.mouse is not None and snap["mouse"] is not None:
        mouse, data = env.mouse, snap["mouse"]
        mouse.position = data["position"].copy()
        mouse.velocity = data["velocity"].copy()
        mouse.heading = data["heading"]
        mouse.state = data["state"]
        mouse.rest_remaining = data["rest_remaining"]
        mouse.alert_remaining = data["alert_remaining"]
        mouse.at_nest = data["at_nest"]


def mpc_action(env, horizon=5, turns=(-1.0, -0.5, 0.0, 0.5, 1.0), speeds=(0.7, 1.0)):
    base = snapshot(env)
    best = None
    for turn in turns:
        for speed in speeds:
            restore(env, base)
            score = 0.0
            for _ in range(horizon):
                _, _, terminated, truncated, info = env.step([turn, speed])
                score -= float(info["distance_to_prey"])
                if info["collision"]:
                    score -= 3.0
                if terminated or truncated:
                    break
            if best is None or score > best[0]:
                best = (score, turn, speed)
    restore(env, base)
    return np.asarray([best[1], best[2]], dtype=np.float32)


def run(policy, games, seed):
    config = CatMouseConfig(
        **stage_overrides("full"), prey_type="mouse", max_episode_steps=400
    )
    env = CatMouseEnv(config)
    weights, bias = _instinct_genome(observation_dim(config))
    first, captures, collisions = [], [], []
    try:
        for index in range(games):
            observation, info = env.reset(seed=seed + index)
            while True:
                if policy == "mpc":
                    action = mpc_action(env)
                else:
                    action = _policy_action(weights, bias, observation, config)
                observation, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            steps = list(info["capture_steps"])
            first.append(steps[0] if steps else int(info["steps"]))
            captures.append(int(info["captures"]))
            collisions.append(int(info["collisions"]))
    finally:
        env.close()
    return np.mean(first), np.mean(captures), np.mean(collisions)


if __name__ == "__main__":
    for name, games in (("instinct", 10), ("mpc", 5)):
        mean_first, mean_caps, mean_cols = run(name, games, 2000)
        print(
            f"{name}: games={games} first={mean_first:.1f} "
            f"captures={mean_caps:.2f} collisions={mean_cols:.1f}"
        )
