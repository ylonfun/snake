from __future__ import annotations

import math

import mujoco

from .config import PREY_BODY_NAME
from .env import Snake3DEnv


def _finite_float(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("snapshot values must be finite")
    return result


def _vector(values, size: int = 3) -> list[float]:
    return [_finite_float(values[index]) for index in range(size)]


def _body_id(env: Snake3DEnv, name: str) -> int:
    body_id = int(
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
    )
    if body_id < 0:
        raise ValueError(f"unknown body: {name}")
    return body_id


def _body_transform(env: Snake3DEnv, name: str) -> tuple[list[float], list[float]]:
    body_id = _body_id(env, name)
    return _vector(env.data.xpos[body_id]), _vector(env.data.xquat[body_id], 4)


def scene_snapshot(
    env: Snake3DEnv,
    *,
    info: dict,
    reward: float = 0.0,
    terminated: bool = False,
    truncated: bool = False,
) -> dict:
    config = env.config
    snake = []
    for index in range(config.n_segments):
        name = f"segment_{index}"
        position, quaternion = _body_transform(env, name)
        snake.append(
            {
                "name": name,
                "position": position,
                "quaternion": quaternion,
            }
        )

    prey_position, _ = _body_transform(env, PREY_BODY_NAME)
    prey_kind = info.get("prey_type", config.prey_type)
    prey_state = info.get("prey_state") if prey_kind == "mouse" else None
    nest = None
    if prey_kind == "mouse":
        nest = {
            "position": [
                _finite_float(config.mouse_nest_center[0]),
                _finite_float(config.mouse_nest_center[1]),
                0.0,
            ],
            "radius": _finite_float(config.mouse_nest_radius),
        }

    obstacles = []
    for geom_id in range(env.model.ngeom):
        name = mujoco.mj_id2name(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
        )
        if name is None or not name.startswith(("wall_", "obstacle_")):
            continue

        geom_type = env.model.geom_type[geom_id]
        size = env.model.geom_size[geom_id]
        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            kind = "box"
            serialized_size = _vector(size)
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            kind = "cylinder"
            serialized_size = [
                _finite_float(size[0]),
                _finite_float(size[1]),
                0.0,
            ]
        else:
            continue

        obstacles.append(
            {
                "name": str(name),
                "type": kind,
                "position": _vector(env.data.geom_xpos[geom_id]),
                "size": serialized_size,
                "quaternion": _vector(env.data.geom_xquat[geom_id], 4),
            }
        )

    return {
        "type": "state",
        "reward": _finite_float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "config": {
            "n_segments": int(config.n_segments),
            "arena_half_size": _finite_float(config.arena_half_size),
            "segment_length": _finite_float(config.segment_length),
            "segment_radius": _finite_float(config.segment_radius),
        },
        "snake": snake,
        "prey": {
            "position": prey_position,
            "radius": _finite_float(config.prey_radius),
            "kind": prey_kind,
            "state": prey_state,
            "nest": nest,
        },
        "obstacles": obstacles,
        "info": info,
    }