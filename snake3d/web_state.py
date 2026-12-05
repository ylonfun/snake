from __future__ import annotations

import math

import mujoco

from .config import PREY_BODY_NAME
from .env import CatMouseEnv


def _finite_float(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("snapshot values must be finite")
    return result


def _vector(values, size: int = 3) -> list[float]:
    return [_finite_float(values[index]) for index in range(size)]


def _body_id(env: CatMouseEnv, name: str) -> int:
    body_id = int(
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
    )
    if body_id < 0:
        raise ValueError(f"unknown body: {name}")
    return body_id


def _body_transform(env: CatMouseEnv, name: str) -> tuple[list[float], list[float]]:
    body_id = _body_id(env, name)
    return _vector(env.data.xpos[body_id]), _vector(env.data.xquat[body_id], 4)


def scene_snapshot(
    env: CatMouseEnv,
    *,
    info: dict,
    reward: float = 0.0,
    terminated: bool = False,
    truncated: bool = False,
) -> dict:
    config = env.config
    cat = []
    for index in range(config.n_segments):
        name = f"segment_{index}"
        position, quaternion = _body_transform(env, name)
        cat.append(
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
            "shape": str(config.nest_shape),
            "radius": _finite_float(config.mouse_nest_radius),
            "half_size": [
                _finite_float(config.mouse_nest_half_size[0]),
                _finite_float(config.mouse_nest_half_size[1]),
                0.0,
            ],
            "wall_height": _finite_float(config.nest_wall_height),
            "wall_thickness": _finite_float(config.nest_wall_thickness),
        }

    obstacles = []
    for geom_id in range(env.model.ngeom):
        name = mujoco.mj_id2name(
            env.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
        )
        # nest_wall_ = 巢穴围墙：只挡猫不挡鼠，前端用另一种颜色画出来。
        if name is None or not name.startswith(
            ("wall_", "obstacle_", "nest_wall_")
        ):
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
            "body_model": str(config.body_model),
            "n_segments": int(config.n_segments),
            "arena_half_size": _finite_float(config.arena_half_size),
            "segment_length": _finite_float(config.segment_length),
            "segment_radius": _finite_float(config.segment_radius),
            "dt": _finite_float(config.dt),
            # 回合规则：前端据此显示阶段、倒计时、速度和猫的扇形视野。
            "episode_step_limit": int(info.get("episode_step_limit", config.max_episode_steps)),
            "prep_steps": int(
                info.get("prep_steps", round(config.max_episode_steps * config.prep_fraction))
            ),
            "fov_deg": _finite_float(config.fov_deg),
            "view_range": _finite_float(config.view_range),
            "cat_speed": _finite_float(info.get("cat_speed", config.max_speed)),
            "mouse_speed": _finite_float(info.get("mouse_speed", config.mouse_flee_speed)),
            "nest_max_stay": _finite_float(config.nest_max_stay),
            "nest_min_outside": _finite_float(config.nest_min_outside),
            # 鼠的对称视角：前端据此画鼠的视野扇形（正后方留一个缺口 = 盲区）。
            "mouse_fov_deg": _finite_float(config.mouse_fov_deg),
            "mouse_view_range": _finite_float(config.mouse_view_range),
        },
        # 猫头的朝向（弧度，世界系）：画扇形视野用，免得前端从四元数里反推。
        "head_yaw": _finite_float(env.data.qpos[env._root_yaw]),
        # 猫头位置（世界系）：扇形视野与第一人称相机的原点，和捕获/视野判定同源
        # （紧凑猫的根节点在身体正中，直接画在 cat[0] 会比真实视野靠后半个身长）。
        "head": _vector(
            [*env._head_position(), _body_transform(env, "segment_0")[0][2]]
        ),
        "cat": cat,
        "prey": {
            "position": prey_position,
            "radius": _finite_float(config.prey_radius),
            "kind": prey_kind,
            "state": prey_state,
            # 鼠的视角朝向（弧度，世界系）和「此刻看得见猫」：画鼠的视野扇形用。
            "heading": _finite_float(env._prey_view_heading),
            "sees_cat": bool(info.get("mouse_sees_cat")),
            "nest": nest,
        },
        "obstacles": obstacles,
        "info": info,
    }
