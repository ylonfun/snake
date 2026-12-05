"""3D 线（猫抓老鼠）自检：配置、回合规则、视角、巢穴门控、地图连通性、命名、训练入口。

与 2D 线的 ``selftest.py`` 相互独立：那一支测的是网格贪吃蛇，这里测的是 MuJoCo 场景。
全程无头、不训练、不改任何权重，一分钟内跑完；退出码 0 = 全部通过。

    .venv\\Scripts\\python.exe -m snake3d.selftest            # 在项目根目录执行
    .venv\\Scripts\\python.exe -m snake3d.selftest --only map # 只跑某一组

它回答的是「这一轮改动有没有把已经立住的规则改坏」，所以改过 env / model / config
之后都应当跑一遍。物理对局类检查（穿门、撞巢穴围墙）用的是确定性的摆位脚本，
不依赖策略，结果可复现。
"""

from __future__ import annotations

import argparse
from collections import deque
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import mujoco
import numpy as np

from snake3d.coevolve import (
    LinearMouse,
    _build_parser as _coevolve_parser,
    _mouse_instinct_genome,
    _play,
    load_mouse_genome,
    mouse_feature_dim,
    mouse_features,
)
from snake3d.config import CatMouseConfig, observation_dim
from snake3d.env import CatMouseEnv
from snake3d.evolve import (
    CAT_BODY_REVISION,
    DEFAULT_SEARCH_PLAN,
    FEATURE_VERSION,
    CatPolicy,
    _atomic_savez,
    _build_parser as _evolve_parser,
    _instinct_genome,
    _random_genome,
    body_revision,
    genome_search_plan,
    genome_uses_patrol,
    load_genome,
    parse_search_plan,
    resolve_speed_ranges,
)
from snake3d.geometry import Shape
from snake3d.model import GAP_WIDTHS, map_gaps
from snake3d.nav import NavMap, PathFollower

ROOT = Path(__file__).resolve().parent.parent
PREP_STEPS = 96  # 默认规则下准备阶段的步数（240 × 40%）
GRID_CELL = 0.05  # 连通性栅格的边长（米）：比最窄的通道小一个数量级
# 命名残留：包名 snake3d 保留；Snake3DEnv 这类类名、「蛇」字都算残留。
# 写成两段拼接，免得本文件自己被自己的规则扫出来。
_NAME_RESIDUE = re.compile("sn" + r"ake(?!3d(?![a-z]))|" + "\u86c7", re.IGNORECASE)

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not condition:
        failures.append(name)


# ---------------------------------------------------------------- 摆位工具

def place_cat(env: CatMouseEnv, head_x: float, head_y: float, yaw: float) -> None:
    """把猫头放到指定位置与朝向（调用方保证身体不进墙）。

    位置参数是「猫头」（捕获/视野/雷达的原点）。紧凑猫的根节点在身体正中，
    所以根节点 = 猫头沿朝向后退 head_offset；链式 head_offset = 0，位置不变。
    """
    offset = env.config.head_offset
    env.data.qpos[env._root_x] = head_x - offset * math.cos(yaw)
    env.data.qpos[env._root_y] = head_y - offset * math.sin(yaw)
    env.data.qpos[env._root_yaw] = yaw
    env.data.qvel[env._root_vx] = 0.0
    env.data.qvel[env._root_vy] = 0.0
    for joint_id in env._body_joint_ids:
        env.data.qpos[env.model.jnt_qposadr[joint_id]] = 0.0
        env.data.qvel[env.model.jnt_dofadr[joint_id]] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env._head_path.clear()
    env._head_path.append(env._head_position())


def place_mouse(env: CatMouseEnv, x: float, y: float) -> None:
    env._set_prey_position(np.array([x, y], dtype=np.float64))


def drive_to(env: CatMouseEnv, target: np.ndarray, steps: int) -> None:
    """最简单的追逐控制器：朝目标转向、全速前进。"""
    for _ in range(steps):
        head = env._head_position()
        yaw = float(env.data.qpos[env._root_yaw])
        desired = math.atan2(target[1] - head[1], target[0] - head[0])
        diff = (desired - yaw + math.pi) % (2 * math.pi) - math.pi
        env.step(np.array([np.clip(diff / 0.3, -1.0, 1.0), 1.0], dtype=np.float64))


def skip_prep(env: CatMouseEnv) -> None:
    for _ in range(env._prep_steps):
        env.step(np.zeros(2))


def expect_value_error(name: str, factory) -> None:
    try:
        factory()
    except ValueError:
        check(name, True)
    except Exception as exc:  # noqa: BLE001 - 自检要把任何意外异常都报出来
        check(name, False, f"抛的是 {type(exc).__name__}: {exc}")
    else:
        check(name, False, "没有报错")


# ---------------------------------------------------------------- 连通性

def _blocked(shapes: list[Shape], x: np.ndarray, y: np.ndarray, margin: float) -> np.ndarray:
    """栅格点上「半径 margin 的圆是否碰到任一形状」（向量化，一张图几毫秒）。"""
    mask = np.zeros(x.shape, dtype=bool)
    for shape in shapes:
        dx = x - shape.center[0]
        dy = y - shape.center[1]
        if shape.kind == "circle":
            mask |= dx * dx + dy * dy <= (shape.radius + margin) ** 2
            continue
        if abs(shape.yaw) > 1e-12:
            cos_yaw, sin_yaw = math.cos(shape.yaw), math.sin(shape.yaw)
            qx = cos_yaw * dx + sin_yaw * dy
            qy = -sin_yaw * dx + cos_yaw * dy
        else:
            qx, qy = dx, dy
        ax = np.abs(qx) - shape.half[0]
        ay = np.abs(qy) - shape.half[1]
        outside = np.hypot(np.maximum(ax, 0.0), np.maximum(ay, 0.0))
        inside = np.minimum(np.maximum(ax, ay), 0.0)
        mask |= (outside + inside) <= margin
    return mask


def _components(free: np.ndarray) -> np.ndarray:
    """四邻域连通分量标号：0 = 不可通行，1, 2, … = 分量号（队列洪泛，不依赖 scipy）。"""
    height, width = free.shape
    labels = np.zeros((height, width), dtype=np.int32)
    next_label = 0
    rows, cols = np.nonzero(free)
    for row, col in zip(rows.tolist(), cols.tolist()):
        if labels[row, col] != 0:
            continue
        next_label += 1
        labels[row, col] = next_label
        queue = deque(((row, col),))
        while queue:
            current_row, current_col = queue.popleft()
            for next_row, next_col in (
                (current_row - 1, current_col), (current_row + 1, current_col),
                (current_row, current_col - 1), (current_row, current_col + 1),
            ):
                if (0 <= next_row < height and 0 <= next_col < width
                        and free[next_row, next_col] and labels[next_row, next_col] == 0):
                    labels[next_row, next_col] = next_label
                    queue.append((next_row, next_col))
    return labels


def connectivity(env: CatMouseEnv, agent: str) -> dict[str, object]:
    """把 `agent` 的身体截面按半径膨胀后做栅格洪泛，返回各连通分量的规模。

    猫：地形障碍 + 巢穴围墙 + 外墙都是障碍。鼠：只有地形障碍与外墙（围墙对它透明）。
    """
    config = env.config
    radius = config.segment_radius if agent == "cat" else config.prey_radius
    shapes = env.obstacles + (env.nest_walls if agent == "cat" else [])
    limit = config.arena_half_size - radius
    count = int(math.floor(2.0 * limit / GRID_CELL))
    coords = -limit + (np.arange(count, dtype=np.float64) + 0.5) * GRID_CELL
    x, y = np.meshgrid(coords, coords)
    free = ~_blocked(shapes, x, y, 0.01)
    labels = _components(free)
    sizes = np.bincount(labels.ravel())
    nest_mask = np.zeros_like(free)
    if env.nest is not None:
        qx = x - env.nest.center[0]
        qy = y - env.nest.center[1]
        if env.nest.kind == "circle":
            nest_mask = qx * qx + qy * qy <= env.nest.radius ** 2
        else:
            nest_mask = (np.abs(qx) <= env.nest.half[0]) & (np.abs(qy) <= env.nest.half[1])
    main = int(np.argmax(sizes[1:])) + 1 if sizes.size > 1 else 0
    open_free = free & ~nest_mask
    result: dict[str, object] = {
        "free_cells": int(free.sum()),
        "components": sorted((int(size) for size in sizes[1:]), reverse=True),
        "main": main,
        "open_cells": int(open_free.sum()),
        "open_in_main": int((labels[open_free] == main).sum()),
        "nest_free": int((free & nest_mask).sum()),
        "nest_in_main": int((labels[free & nest_mask] == main).sum()),
    }
    if env.nest is not None:
        center_x, center_y = env.nest.center
        row = min(count - 1, max(0, int(math.floor((center_y + limit) / GRID_CELL))))
        col = min(count - 1, max(0, int(math.floor((center_x + limit) / GRID_CELL))))
        result["nest_center_free"] = bool(free[row, col])
        result["nest_center_label"] = int(labels[row, col])
    return result


def gap_width(env: CatMouseEnv, gap: tuple[str, float, float]) -> float | None:
    """沿墙的走向量通道的净宽：从通道中心向两侧走 1 mm 步长，直到撞进障碍。"""
    _, center_x, center_y = gap

    def blocked(x: float, y: float) -> bool:
        point = (x, y)
        return any(shape.contains_point(point) for shape in env.obstacles)

    def extent(axis: int, sign: float) -> float:
        offset = 0.0
        while offset < 2.0:
            offset += 0.001
            point = [center_x, center_y]
            point[axis] += sign * offset
            if blocked(point[0], point[1]):
                return offset
        return offset

    for axis in range(2):
        left, right = extent(axis, -1.0), extent(axis, 1.0)
        if left <= 1.0 and right <= 1.0:
            return left + right
    return None


# ---------------------------------------------------------------- 各组检查

def test_config() -> None:
    config = CatMouseConfig()
    check("默认是单体紧凑猫：1 节、观测 = 2×节数 + 17 = 19",
          config.body_model == "cat" and config.n_segments == 1
          and observation_dim(config) == 19, f"{observation_dim(config)}")
    check("紧凑猫默认节长 0.70 m，猫头在根节点前半个身长（0.35 m）",
          config.segment_length == 0.70 and abs(config.head_offset - 0.35) < 1e-12,
          f"节长 {config.segment_length}，head_offset {config.head_offset}")
    chain = CatMouseConfig(body_model="chain", n_segments=8)
    check("chain 兼容模式回到旧几何：8 节 × 0.42 m、观测 33、猫头偏移 0",
          chain.segment_length == 0.42 and observation_dim(chain) == 33
          and chain.head_offset == 0.0,
          f"节长 {chain.segment_length}，观测 {observation_dim(chain)}")
    check("显式给节长时不被默认值覆盖", CatMouseConfig(segment_length=0.6).segment_length == 0.6)
    check("回合规则：240 步、准备阶段 40%、二值奖励 ±1",
          config.max_episode_steps == 240 and config.prep_fraction == 0.4
          and config.win_reward == 1.0 and config.progress_shaping == 0.0)
    check("猫比鼠快：1.8 m/s 对 0.7 m/s", config.max_speed > config.mouse_flee_speed,
          f"cat={config.max_speed} mouse={config.mouse_flee_speed}")
    check("扇形视角：猫 120°/8 m，鼠 270°/6 m",
          config.fov_deg == 120.0 and config.view_range == 8.0
          and config.mouse_fov_deg == 270.0 and config.mouse_view_range == 6.0)
    check("离巢计时器：巢内 5 秒、巢外 5 秒",
          config.nest_max_stay == 5.0 and config.nest_min_outside == 5.0)

    expect_value_error("配置拒绝「猫不比鼠快」(max_speed=0.7)",
                       lambda: CatMouseConfig(max_speed=0.7))
    expect_value_error("配置拒绝「猫速度区间整体低于鼠速」(0.5, 0.6)",
                       lambda: CatMouseConfig(cat_speed_range=(0.5, 0.6)))
    expect_value_error("配置拒绝两个速度区间相交 (猫 0.65–1.0，鼠 0.6–0.7)",
                       lambda: CatMouseConfig(cat_speed_range=(0.65, 1.0),
                                              mouse_speed_range=(0.6, 0.7)))
    expect_value_error("配置拒绝超过 max_speed 的猫速度区间 (2.0, 2.5)",
                       lambda: CatMouseConfig(cat_speed_range=(2.0, 2.5)))

    # 域随机化：每一局都重新采样，且每一局猫都比鼠快。
    randomized = CatMouseConfig(cat_speed_range=(1.5, 1.8), mouse_speed_range=(0.5, 0.7))
    env = CatMouseEnv(randomized)
    cat_speeds, mouse_speeds = set(), set()
    faster_every_episode = True
    for seed in range(12):
        _, info = env.reset(seed=seed)
        cat_speeds.add(round(info["cat_speed"], 3))
        mouse_speeds.add(round(info["mouse_speed"], 3))
        faster_every_episode = faster_every_episode and info["cat_speed"] > info["mouse_speed"]
    check("速度域随机化：每局重新采样", len(cat_speeds) >= 3 and len(mouse_speeds) >= 3,
          f"猫速 {len(cat_speeds)} 种，鼠速 {len(mouse_speeds)} 种")
    check("速度域随机化：每一局猫都比鼠快", faster_every_episode)


def test_round_rules() -> None:
    env = CatMouseEnv(CatMouseConfig())
    observation, info = env.reset(seed=0)
    check("观测形状 = (19,)", observation.shape == (19,), str(observation.shape))
    check("reset 后处于准备阶段", info["phase"] == "prep", info["phase"])

    # 准备阶段：猫被冻结，老鼠照常活动。
    head_before = env._head_position().copy()
    mouse_before = env._prey_position().copy()
    for _ in range(PREP_STEPS):
        env.step(np.array([1.0, 1.0]))
    frozen = float(np.linalg.norm(env._head_position() - head_before))
    mouse_moved = float(np.linalg.norm(env._prey_position() - mouse_before))
    check("准备阶段猫被冻结", frozen < 1e-6, f"位移 {frozen:.2e} m")
    check("准备阶段老鼠可以移动", mouse_moved > 0.5, f"位移 {mouse_moved:.2f} m")

    # 随机策略跑完一局：回合应在 240 步内结束，奖励只在追捕阶段给且只有一次 ±1。
    rng = np.random.default_rng(1)
    rewards, phases, visibles = [], [], []
    observation, info = env.reset(seed=0)
    done, steps = False, 0
    while not done:
        observation, reward, terminated, truncated, info = env.step(
            rng.uniform(-1, 1, 2)
        )
        rewards.append(reward)
        phases.append(info["phase"])
        visibles.append(info["prey_visible"])
        done = terminated or truncated
        steps += 1
    check("回合在 240 步内结束", steps == 240 and not truncated, f"steps={steps}")
    check("准备阶段 96 步且奖励为 0",
          phases[:PREP_STEPS] == ["prep"] * PREP_STEPS
          and all(value == 0.0 for value in rewards[:PREP_STEPS]),
          f"prep={phases.count('prep')}")
    check("追捕阶段只有 0 与一次 ±1（二值稀疏）",
          sorted(set(rewards[PREP_STEPS:])) in ([-1.0, 0.0], [0.0, 1.0])
          and abs(sum(rewards)) == 1.0,
          f"sum={sum(rewards)}")
    check("胜负已判定", info["outcome"] in ("cat", "mouse"), str(info["outcome"]))
    check("视角确实会看不见老鼠", 0 < sum(visibles) < len(visibles),
          f"visible {sum(visibles)}/{len(visibles)}")


def test_view() -> None:
    env = CatMouseEnv(CatMouseConfig())
    env.reset(seed=11)

    def cat_sees(head: tuple[float, float], yaw: float, mouse: tuple[float, float]) -> bool:
        place_cat(env, head[0], head[1], yaw)
        place_mouse(env, mouse[0], mouse[1])
        return env._prey_visible_from(np.array(head), yaw)

    def at_bearing(origin: tuple[float, float], distance: float, degrees: float) -> tuple[float, float]:
        return (origin[0] + distance * math.cos(math.radians(degrees)),
                origin[1] + distance * math.sin(math.radians(degrees)))

    open_spot = (-4.0, 0.0)  # 一片没有遮挡的开阔地，身后 3.4 m 也在场地内
    check("猫：正前方 2 m 看得见", cat_sees(open_spot, 0.0, at_bearing(open_spot, 2.0, 0)))
    check("猫：正后方 2 m 看不见", not cat_sees(open_spot, 0.0, at_bearing(open_spot, 2.0, 180)))
    check("猫：偏 50° 在 120° 张角内看得见",
          cat_sees(open_spot, 0.0, at_bearing(open_spot, 2.0, 50)))
    check("猫：偏 70° 超出 120° 张角看不见",
          not cat_sees(open_spot, 0.0, at_bearing(open_spot, 2.0, 70)))
    check("猫：视距 7.9 m 看得见",
          cat_sees(open_spot, 0.0, at_bearing(open_spot, 7.9, 0)))
    check("猫：超出视距 8 m 看不见",
          not cat_sees(open_spot, 0.0, at_bearing(open_spot, 8.1, 0)))
    check("猫：掩体后面的老鼠看不见",
          not cat_sees((-1.2, -1.5), math.pi / 2, (-1.2, 1.1)))
    check("猫：掩体前面的老鼠看得见",
          cat_sees((-1.2, -1.5), math.pi / 2, (-1.2, 0.3)))
    check("猫：巢穴围墙只挡移动、不挡视线",
          cat_sees((6.0, -3.0), -math.pi / 2, (6.0, -6.0)))

    def mouse_sees(mouse: tuple[float, float], heading: float,
                   head: tuple[float, float]) -> bool:
        place_cat(env, head[0], head[1], 0.0)
        return env._cat_visible_from(np.array(mouse), heading)

    check("鼠：前方 2 m 看得见猫", mouse_sees(open_spot, 0.0, at_bearing(open_spot, 2.0, 0)))
    check("鼠：正后方 2 m 是盲区",
          not mouse_sees(open_spot, 0.0, at_bearing(open_spot, 2.0, 180)))
    check("鼠：侧面 90° 看得见（270° 近全景）",
          mouse_sees(open_spot, 0.0, at_bearing(open_spot, 2.0, 90)))
    check("鼠：另一侧 −90° 也看得见",
          mouse_sees(open_spot, 0.0, at_bearing(open_spot, 2.0, -90)))
    check("鼠：后方偏侧 150° 仍是盲区",
          not mouse_sees(open_spot, 0.0, at_bearing(open_spot, 2.0, 150)))
    check("鼠：超出视距 6 m 看不见",
          not mouse_sees(open_spot, 0.0, at_bearing(open_spot, 6.1, 0)))
    check("鼠：掩体后面的猫看不见",
          not mouse_sees((-1.2, -1.5), math.pi / 2, (-1.2, 1.1)))

    # 行为层面：脚本鼠看不见猫就不警觉；看见了才警觉、先掉头、再背对着猫跑。
    rng = np.random.default_rng(3)
    env.mouse.reset((2.5, 0.5), 0.0)
    for _ in range(6):
        env.mouse.step(0.1, np.array([1.0, 0.5]), rng, cat_visible=False)
    check("脚本鼠：猫在盲区时不警觉", env.mouse.state.value == "wander", env.mouse.state.value)
    env.mouse.reset((2.5, 0.5), 0.0)  # 面朝 +x，而猫在正前方 1.5 m
    pivoted = False
    for _ in range(10):
        env.mouse.step(0.1, np.array([4.0, 0.5]), rng, cat_visible=True)
        # 只数「逃跑状态下原地不动」的步子——警觉反应那 0.2 秒本来就不动，不算数。
        pivoted = pivoted or (env.mouse.state.value == "flee"
                              and float(np.linalg.norm(env.mouse.velocity)) == 0.0)
    check("脚本鼠：面对猫时先原地掉头，不朝猫的方向跑",
          env.mouse.state.value == "flee" and pivoted
          and float(env.mouse.velocity[0]) <= 0.0,
          f"state={env.mouse.state.value} v={np.round(env.mouse.velocity, 2)}")
    for _ in range(12):
        env.mouse.step(0.1, np.array([4.0, 0.5]), rng, cat_visible=True)
    fleeing = env.mouse.velocity
    check("脚本鼠：掉头后背对着猫全速跑",
          env.mouse.state.value == "flee" and fleeing[0] < -0.5 * env.config.mouse_flee_speed,
          f"v=({fleeing[0]:.2f}, {fleeing[1]:.2f})")


def test_nest() -> None:
    config = CatMouseConfig()
    env = CatMouseEnv(config)
    nest_center = np.asarray(config.mouse_nest_center, dtype=np.float64)

    # 巢内待满 T_in → 强制离巢 → 冷却期内进不去 → 冷却结束可以再进。
    env.reset(seed=2)
    place_mouse(env, nest_center[0], nest_center[1])
    env.mouse.observe_motion(nest_center, np.zeros(2))
    expelled_step, stay_max = None, 0.0
    for step in range(80):
        _, _, _, _, info = env.step(np.zeros(2), mouse_action=np.zeros(2))
        stay_max = max(stay_max, info["nest_stay_time"])
        if info["prey_in_nest"] is False and step > 0:
            expelled_step = step
            break
    check("巢内待满 5 秒后开始被往外赶",
          expelled_step is not None and 50 <= expelled_step <= 75,
          f"expelled at step {expelled_step}, stay_max={stay_max:.2f}")
    distance_after = float(np.linalg.norm(env._prey_position() - nest_center))
    check("被赶出后已在巢外", distance_after > config.mouse_nest_radius,
          f"dist={distance_after:.3f}")
    check("离巢后进入冷却期", info["nest_cooldown_remaining"] > 0.0,
          f"cooldown={info['nest_cooldown_remaining']:.2f}")

    def rush_to_nest() -> dict:
        to_center = nest_center - env._prey_position()
        velocity = (to_center / max(np.linalg.norm(to_center), 1e-9)
                    * config.mouse_flee_speed)
        _, _, _, _, info = env.step(np.zeros(2), mouse_action=velocity)
        return info

    min_distance = 99.0
    for _ in range(30):
        rush_to_nest()
        min_distance = min(min_distance,
                           float(np.linalg.norm(env._prey_position() - nest_center)))
    check("冷却期内冲不进巢", min_distance >= config.mouse_nest_radius - 1e-3,
          f"min_dist={min_distance:.3f}")
    for _ in range(25):
        info = rush_to_nest()
    check("冷却结束后能再进巢", bool(info["prey_in_nest"]),
          f"dist={np.linalg.norm(env._prey_position() - nest_center):.3f}")

    # 单向屏障：猫从巢北 3 m 外正对巢心全速冲，绝不能进入巢穴。
    env.reset(seed=3)
    place_cat(env, nest_center[0], nest_center[1] + 3.0, -math.pi / 2)
    skip_prep(env)
    closest = 99.0
    for _ in range(120):
        drive_to(env, nest_center, 1)
        closest = min(closest, float(np.linalg.norm(env._head_position() - nest_center)))
    expected = config.mouse_nest_radius + config.nest_wall_thickness + config.segment_radius
    check("猫被巢穴围墙挡在外面", expected - 0.03 <= closest <= expected + 0.25,
          f"closest={closest:.3f}, 理论最小={expected:.3f}")


def test_map() -> None:
    config = CatMouseConfig()
    env = CatMouseEnv(config)
    gaps = map_gaps(config)
    check("地图登记了 3 处通道（2 条鼠道 + 1 个猫门）", len(gaps) == 3, str(gaps))
    for kind, x, y in gaps:
        label = "鼠道" if kind == "mouse" else "猫门"
        where = f"({x:g}, {y:g})"
        width = gap_width(env, (kind, x, y))
        designed = GAP_WIDTHS[kind]
        check(f"{label} {where} 实测净宽与设计一致",
              width is not None and abs(width - designed) <= 0.003,
              f"实测 {'未量到' if width is None else f'{width:.3f} m'}，设计 {designed} m")
        if kind == "mouse":
            check(f"鼠道 {where} 老鼠钻得过、猫钻不进",
                  width is not None and 2 * config.prey_radius + 0.03 <= width
                  < 2 * config.segment_radius,
                  f"鼠直径 {2 * config.prey_radius:.2f} m < 缝宽 < 猫身宽 "
                  f"{2 * config.segment_radius:.2f} m")
        else:
            check(f"猫门 {where} 比猫身宽至少多 30 cm",
                  width is not None and width >= 2 * config.segment_radius + 0.3,
                  f"猫身宽 {2 * config.segment_radius:.2f} m")

    for shape in ("circle", "box"):
        shaped = CatMouseEnv(CatMouseConfig(nest_shape=shape))
        cat = connectivity(shaped, "cat")
        mouse = connectivity(shaped, "mouse")
        check(f"[{shape} 巢] 猫可达全部开阔区",
              cat["open_in_main"] == cat["open_cells"],
              f"{cat['open_in_main']}/{cat['open_cells']} 格，"
              f"分量规模 {cat['components'][:4]}")
        check(f"[{shape} 巢] 猫进不去巢穴",
              cat["nest_free"] > 0 and cat["nest_in_main"] == 0,
              f"巢内 {cat['nest_free']} 格可站立，其中与外界连通 {cat['nest_in_main']} 格")
        check(f"[{shape} 巢] 老鼠能从任意方向进出巢穴（全图连通）",
              mouse["open_in_main"] + mouse["nest_in_main"] == mouse["free_cells"]
              and mouse["nest_center_free"] and mouse["nest_center_label"] == mouse["main"],
              f"自由格 {mouse['free_cells']}，分量规模 {mouse['components'][:4]}，"
              f"巢心可站立={mouse['nest_center_free']}")

    # 物理实测：猫能穿猫门、穿不过鼠道。
    def gap_trial(gap_x: float, gap_y: float) -> float:
        env.reset(seed=5)
        place_cat(env, gap_x, gap_y + 0.6, -math.pi / 2)
        skip_prep(env)
        for _ in range(110):
            env.step(np.array([0.0, 1.0]))
        return float(env._head_position()[1])

    gate_y = gap_trial(0.0, 3.0)
    hole_y = gap_trial(-3.99, 3.0)
    check("猫能穿过 80 cm 猫门", gate_y < 3.0 - 0.6, f"head_y={gate_y:.3f}")
    check("猫穿不过 22 cm 鼠道", hole_y > 3.0 + 0.1, f"head_y={hole_y:.3f}")

    # 物理实测：老鼠能钻过鼠道。
    env.reset(seed=6)
    place_mouse(env, -3.99, 2.4)
    env.mouse.reset((-3.99, 2.4), math.pi / 2)
    north = np.array([0.0, config.mouse_flee_speed])
    for _ in range(20):
        env.step(np.zeros(2), mouse_action=north)
    check("老鼠能钻过鼠道", env._prey_position()[1] > 3.0,
          f"mouse_y={env._prey_position()[1]:.3f}")


def test_naming() -> None:
    files = sorted(
        path
        for path in list((ROOT / "snake3d").glob("*.py"))
        + list((ROOT / "snake3d" / "web").glob("*"))
        + list((ROOT / "snake3d").glob("*.bat")) + [ROOT / "demo_pursuit.py"]
        if path.is_file()
    )
    residues: list[str] = []
    scanned = 0
    for path in files:
        if path.name == Path(__file__).name:
            continue  # 本文件必然写着被查的词，不查自己
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            residues.append(f"{path.relative_to(ROOT)}（读不出来）")
            continue
        scanned += 1
        for number, line in enumerate(text.splitlines(), start=1):
            if _NAME_RESIDUE.search(line):
                residues.append(f"{path.relative_to(ROOT)}:{number}")
    check("产品代码里没有「蛇」的命名残留（包名 snake3d 除外）", not residues,
          "; ".join(residues[:6]) if residues else f"扫描 {scanned} 个文件")


def test_physics() -> None:
    """紧凑猫的动力学：质量/惯量按几何算，转向环既够劲又不过冲，猫头原点在头部。

    背景（2026-12-04 诊断）：11-25 把猫的惯量硬写成 0.05，kv=20 的转向环数值发散，
    于是 kv 被降到 2——顶墙时 3.6 N·m 顶不过约 34 N·m 的摩擦力矩，4 秒只转 25°。
    """
    config = CatMouseConfig()
    env = CatMouseEnv(config)
    segment = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "segment_0"))
    mass = float(env.model.body_mass[segment])
    inertia = float(np.max(env.model.body_inertia[segment]))  # 绕竖直轴的是最大的主惯量
    check("猫的质量 5 kg、绕竖直轴的转动惯量按胶囊几何算（≥ 0.2 kg·m²）",
          abs(mass - 5.0) < 0.05 and inertia >= 0.2,
          f"质量 {mass:.2f} kg，最大主惯量 {inertia:.3f}")

    # 猫头 = 根节点沿朝向前移 head_offset（捕获/视野/雷达的共同原点）。
    env.reset(seed=0)
    place_cat(env, 1.0, -2.0, 0.7)
    head = env._head_position()
    root = np.array([env.data.qpos[env._root_x], env.data.qpos[env._root_y]])
    offset = head - root
    check("猫头在根节点前方 head_offset 处（沿朝向）",
          abs(float(np.linalg.norm(offset)) - config.head_offset) < 1e-9
          and abs(math.atan2(float(offset[1]), float(offset[0])) - 0.7) < 1e-9,
          f"|偏移|={np.linalg.norm(offset):.3f} m")

    skip_prep(env)
    place_mouse(env, config.mouse_nest_center[0], config.mouse_nest_center[1])  # 进巢，不会被抓到
    # 空地原地转向：速度环要在 1 个环境步内跟到 1.8 rad/s，且不来回过冲。
    place_cat(env, 0.0, 0.0, 0.0)
    rates = []
    for _ in range(10):
        env.step(np.array([1.0, 0.0]))
        rates.append(abs(float(env.data.qvel[env._root_yaw])))
    check("空地原地转向：跟到 1.8 rad/s 且不过冲（kv 与惯量匹配）",
          1.6 <= max(rates) <= 1.95 and 1.6 <= rates[-1] <= 1.95,
          f"峰值 {max(rates):.2f} rad/s，第 10 步 {rates[-1]:.2f} rad/s")

    # 顶墙转向：鼻尖顶着北墙，命令「左满舵 + 全速」。看两件事：
    #   1 秒内转过的角度（顶着墙也转得动），以及 4 秒内是否脱离。
    # （脱墙之后猫还在满舵转圈，4 秒转 400 多度，不能拿总转角当指标。）
    radius = config.segment_radius
    nose = config.segment_length / 2 + radius
    place_cat(env, 0.0, config.arena_half_size - nose - 0.005, math.pi / 2)
    yaw0 = math.pi / 2
    touches = 0
    first_second = 0.0
    for step in range(40):
        env.step(np.array([1.0, 1.0]))
        touches += int(env._detect_collision())
        if step == 9:
            yaw = float(env.data.qpos[env._root_yaw])
            first_second = abs((yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi)
    gap = config.arena_half_size - float(env.data.qpos[env._root_y]) - nose
    check("鼻尖顶墙时第 1 秒就能转开（≥ 40°，旧物理只有十几度）",
          math.degrees(first_second) >= 40.0, f"第 1 秒转了 {math.degrees(first_second):.0f}°")
    check("鼻尖顶墙时 4 秒内脱离（触墙步数少、鼻尖离墙 > 0.3 m）",
          touches <= 12 and gap > 0.3,
          f"触墙 {touches}/40 步，鼻尖离墙 {gap:.2f} m")
    bad = int(env.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
    check("上述物理测试里没有数值失稳（bad QACC）", bad == 0, f"{bad} 次")


def test_training_entries() -> None:
    config = CatMouseConfig()
    env = CatMouseEnv(config)
    observation, _ = env.reset(seed=4)
    obs_dim = observation_dim(config)

    weights, bias = _instinct_genome(obs_dim)
    check("内置追捕本能的参数形状正确",
          weights.shape == (2, obs_dim + 3) and bias.shape == (2,)
          and bool(np.all(np.isfinite(weights))) and bool(np.all(np.isfinite(bias))),
          f"weights {weights.shape} bias {bias.shape}")
    action = CatPolicy(weights, bias, config).act(observation)
    check("猫策略输出落在动作范围内",
          action.shape == (2,) and -1.0 <= action[0] <= 1.0 and 0.0 <= action[1] <= 1.0,
          f"action={np.round(action, 3)}")

    memory_weights, memory_bias = _instinct_genome(obs_dim, memory=True)
    memory_policy = CatPolicy(memory_weights, memory_bias, config)
    check("带记忆的基因特征数 = 观测 + 3 + 9，记忆从 0 开始",
          memory_weights.shape == (2, obs_dim + 12) and memory_policy.memory_dim == 9
          and float(np.max(np.abs(memory_policy.state))) == 0.0,
          f"weights {memory_weights.shape} memory_dim {memory_policy.memory_dim}")
    first = memory_policy.act(observation)
    second = memory_policy.act(observation)
    memory_policy.reset()
    again = memory_policy.act(observation)
    check("记忆策略有状态：同样的观测连给两次动作不同，reset 后回到第一次",
          not np.allclose(first, second) and np.allclose(first, again),
          f"first={np.round(first, 3)} second={np.round(second, 3)}")
    blind = observation.copy()  # 看不见鼠的观测：鼠位置/速度给 0（归一化 0.5），可见标志 0
    blind[6:10] = 0.5
    blind[-1] = 0.0
    for _ in range(40):  # 4 秒看不见：计时器应该往上爬
        memory_policy.act(blind)
    timer = float(memory_policy.state[-1])
    check("计时器记忆：持续看不见时上升、数值在 (0, 1) 内",
          0.15 < timer < 0.75, f"timer={timer:.3f}")
    memory_policy.act(observation)  # 看见了：计时器回落一点
    check("计时器记忆：看见鼠时回落",
          float(memory_policy.state[-1]) < timer, f"timer={float(memory_policy.state[-1]):.3f}")
    try:
        CatPolicy(np.zeros((2, obs_dim + 5)), np.zeros(2), config)
        rejected = False
    except ValueError:
        rejected = True
    check("特征数既不像无记忆也不像带记忆的基因要报错", rejected)

    # 巡游搜索：看不见鼠时先原地转（转舵 1、速度 0），累计转满一圈后改成等舵全速（auto：按速度缩放，
    # 满速 1.8 时就是 0.4）；前方净空不足时朝净空大的一侧让路；看见鼠时仍走基因；reset 后重新从原地转开始。
    patrol = CatPolicy(weights, bias, config, patrol=True)
    plain = CatPolicy(weights, bias, config)
    blind[12:18] = 1.0
    yaw = 0.0
    actions = []
    for _ in range(54):  # 每步转 1.8 rad/s × 0.1 s = 0.18 rad，第 34 步前后累计转满一圈
        yaw += 1.8 * config.dt
        blind[2], blind[3] = 0.5 * (math.sin(yaw) + 1.0), 0.5 * (math.cos(yaw) + 1.0)
        blind[4], blind[5] = 0.5 + 0.5 * math.sin(yaw), 0.5 + 0.5 * math.cos(yaw)  # 满速 1.8 沿朝向
        actions.append(patrol.act(blind))
    check("巡游搜索：看不见鼠的头两秒原地满舵转（速度 0）",
          all(np.allclose(a, [1.0, 0.0]) for a in actions[:20]), f"{np.round(actions[19], 3)}")
    check("巡游搜索：转满一圈后等舵全速（auto 在满速 1.8 时 = 0.4）",
          all(np.allclose(a, [0.4, 1.0]) for a in actions[34:]), f"{np.round(actions[34], 3)}")
    slow = blind.copy()
    slow[4], slow[5] = 0.5, 0.5 + 0.5 * 1.4 / 1.8  # 速度档 1.4 m/s
    check("巡游搜索：速度档低时 auto 等舵同比缩小（半径不变）",
          np.allclose(patrol.act(slow), [round(0.4 * 1.4 / 1.8, 6), 1.0]), f"{np.round(patrol.act(slow), 3)}")
    blocked = blind.copy()
    blocked[12], blocked[13] = 0.1, 0.1  # 前方净空 0.4 m；左侧净空 1（=4 m）比右侧 0.1 大
    blocked[14], blocked[15], blocked[16], blocked[17] = 1.0, 1.0, 0.1, 0.1
    check("巡游搜索：前方被挡时朝净空大的一侧让路",
          np.allclose(patrol.act(blocked), [1.0, 0.6]), f"{np.round(patrol.act(blocked), 3)}")
    seen = observation.copy()
    seen[-1] = 1.0
    check("巡游搜索：看见鼠时走基因，和普通策略动作一致",
          np.allclose(patrol.act(seen), plain.act(seen)),
          f"{np.round(patrol.act(seen), 3)} vs {np.round(plain.act(seen), 3)}")
    patrol.reset()
    check("巡游搜索：reset 后回到原地转",
          np.allclose(patrol.act(blind), [1.0, 0.0]), f"{np.round(patrol.act(blind), 3)}")

    # 搜索计划（2026-12-04）：巡游就是默认计划；nav 段沿栅格 A* 的路点走，不认识的指令直接拒绝。
    check("搜索计划：默认计划 = 原来的巡游（spin 6.283; steer auto）",
          patrol.search is not None and patrol.search.text == DEFAULT_SEARCH_PLAN)
    try:
        parse_search_plan("spin 6.283; goto 0 -5")
        rejected = False
    except ValueError:
        rejected = True
    check("搜索计划：不认识 / 参数个数不对的指令被拒绝", rejected)
    nav_map = NavMap(env.obstacles + env.nest_walls, config.arena_half_size)
    down = nav_map.astar((0.35, 0.0), (0.0, -5.0))
    pocket = nav_map.astar((-5.5, -2.0), (0.0, -5.0))
    check("栅格导航：场心到 (0,−5) 直线可达，竖墙后的口袋绕过墙端出去、每段都在空闲格上",
          len(down) == 2 and len(pocket) >= 3
          and not any(-2.5 < x < -1.5 and -4.0 < y < -1.0 for x, y in pocket)
          and all(nav_map.segment_free(a, b) for a, b in zip(pocket, pocket[1:])),
          f"down {[(round(x, 1), round(y, 1)) for x, y in down]} pocket {[(round(x, 1), round(y, 1)) for x, y in pocket]}")
    follower = PathFollower(nav_map)
    follower.plan((0.35, 0.0), (0.0, -5.0))
    first = follower.step(0.35, 0.0, 0.0)  # 朝 +x，路点在正后方 → 满舵原地对准
    second = follower.step(0.35, 0.0, -math.pi / 2)  # 朝 −y 对准了 → 带速走
    third = follower.step(0.12, -4.9, -math.pi / 2)  # 到点
    check("路径跟随：朝向误差大就原地对准，误差小就带速走，到点报到达",
          first[0] < 0.0 and first[1] == 0.0 and not first[2]
          and second[1] > 0.0 and not second[2] and third[2],
          f"{first} {second} {third}")
    plan_policy = CatPolicy(weights, bias, config, patrol=True, plan="spin 6.283; nav 0 -5; spin 6.283; steer 0.4")
    plan_blind = blind.copy()
    plan_blind[0], plan_blind[1] = 0.5 + 0.35 / 16.0, 0.5  # 场心，朝 +x；转满一圈后进入 nav
    yaw = 0.0
    for _ in range(34):
        yaw += 1.8 * config.dt
        plan_blind[2], plan_blind[3] = 0.5 * (math.sin(yaw) + 1.0), 0.5 * (math.cos(yaw) + 1.0)
        plan_policy.act(plan_blind)
    plan_blind[2], plan_blind[3] = 0.5 * (math.sin(yaw + 0.18) + 1.0), 0.5 * (math.cos(yaw + 0.18) + 1.0)
    nav_action = plan_policy.act(plan_blind)
    check("搜索计划：自转结束后进入 nav 段，先原地对准（速度 0）",
          plan_policy.search.index == 1 and plan_policy.search.nav_active and nav_action[1] == 0.0,
          f"index={plan_policy.search.index} action={np.round(nav_action, 3)}")

    # 条件段（2026-12-04 第 44 节）：navif / navlast 只用「追捕阶段见没见过鼠」这一个信息
    cond_policy = CatPolicy(weights, bias, config, patrol=True,
                            plan="spin 6.283; navif 0 -5; spin 6.283; steer auto")
    cond_policy.search.seen_hunt = True
    cond_policy.search.index = 1
    skipped = cond_policy.act(plan_blind)
    check("条件块 navif：追捕阶段见过鼠（哪怕现在看不见）就整块跳过，直接落到最后一段巡游",
          cond_policy.search.index == 4 and not cond_policy.search.nav_active and skipped[1] == 1.0,
          f"index={cond_policy.search.index} action={np.round(skipped, 3)}")
    cond_policy.reset()
    cond_policy.search.index = 1
    kept = cond_policy.act(plan_blind)
    check("条件块 navif：没见过鼠时和 nav 一样去 (0, −5)",
          cond_policy.search.index == 1 and cond_policy.search.nav_active
          and cond_policy.search.nav_target == (0.0, -5.0) and kept[1] == 0.0,
          f"index={cond_policy.search.index} target={cond_policy.search.nav_target}")
    cond_policy.search.seen_hunt = True  # 导航途中看见过鼠、又追丢了
    after = cond_policy.act(plan_blind)
    check("条件块 navif：块里走到一半才见过鼠，追丢后不再走剩下的段",
          cond_policy.search.index == 4 and not cond_policy.search.nav_active and after[1] == 1.0,
          f"index={cond_policy.search.index} action={np.round(after, 3)}")
    sighting = np.full(obs_dim, 0.5, dtype=np.float32)
    sighting[0], sighting[1] = 0.5 + 1.0 / 16.0, 0.5 + 2.0 / 16.0  # 猫头在 (1, 2)
    sighting[6], sighting[7] = 0.5 - 3.0 / 32.0, 0.5 + 1.0 / 32.0  # 鼠相对位移 (−3, 1)
    sighting[-1] = 1.0
    cond_policy.reset()
    cond_policy.search.clock = cond_policy.search.prep_steps  # 这一步手里的观测还属于准备阶段
    cond_policy.act(sighting)
    prep_seen = cond_policy.search.seen_hunt
    cond_policy.act(sighting)
    check("目击记录：准备阶段看见不算，追捕阶段第一次看见就记下鼠的绝对位置",
          not prep_seen and cond_policy.search.seen_hunt
          and np.allclose(cond_policy.search.last_seen, (-2.0, 3.0), atol=1e-4),
          f"prep={prep_seen} last_seen={cond_policy.search.last_seen}")
    # 计划标记 prep（2026-12-05）：准备阶段的目击只记位置、不算「见过鼠」
    prep_plan = CatPolicy(weights, bias, config, patrol=True,
                          plan="prep; spin 6.283; navlast; navif 0 -5; spin 6.283; steer auto")
    check("计划标记 prep：解析成 6 段（prep 只是标记、不产生动作），count_prep 打开",
          prep_plan.search.count_prep and len(prep_plan.search.actions) == 6,
          f"count_prep={prep_plan.search.count_prep} steps={len(prep_plan.search.actions)}")
    prep_plan.search.clock = prep_plan.search.prep_steps  # 这一步手里的观测还属于准备阶段
    prep_plan.act(sighting)
    prep_seen = prep_plan.search.seen_hunt
    check("计划标记 prep：准备阶段目击记下位置，但不算「见过鼠」（条件块照搜）",
          not prep_seen and np.allclose(prep_plan.search.last_seen, (-2.0, 3.0), atol=1e-4),
          f"seen={prep_seen} last_seen={prep_plan.search.last_seen}")
    prep_plan.search.index = 2  # 推进到 navlast
    prep_plan.act(plan_blind)
    check("计划标记 prep + navlast：开场目击点成为第一个导航目标",
          prep_plan.search.nav_active and prep_plan.search.nav_target == (-2.0, 3.0),
          f"active={prep_plan.search.nav_active} target={prep_plan.search.nav_target}")
    # 计划循环（2026-12-05）：``||`` 分隔多套计划，按局交替（混合策略的稳健版）
    cycle_policy = CatPolicy(
        weights, bias, config, patrol=True,
        plan="spin 6.283; steer auto || spin 6.283; navif 0 -5; spin 6.283; steer auto",
    )
    check("计划循环：|| 分隔两套计划，初始是第一套",
          cycle_policy.plan_cycle and len(cycle_policy.plan_texts) == 2
          and cycle_policy.search.text == "spin 6.283; steer auto",
          f"cycle={cycle_policy.plan_cycle} text={cycle_policy.search.text}")
    cycle_policy.reset()
    second_text = cycle_policy.search.text
    cycle_policy.reset()
    check("计划循环：每局 reset 换下一套，两局一轮换回",
          second_text == "spin 6.283; navif 0 -5; spin 6.283; steer auto"
          and cycle_policy.search.text == "spin 6.283; steer auto",
          f"second={second_text} third={cycle_policy.search.text}")

    last_policy = CatPolicy(weights, bias, config, patrol=True, plan="spin 6.283; navlast; steer auto")
    last_policy.search.index = 1
    last_policy.act(plan_blind)
    check("条件段 navlast：没见过鼠就跳过（直接落到末尾的 steer 段）",
          last_policy.search.index == 3 and not last_policy.search.nav_active,
          f"index={last_policy.search.index}")
    last_policy.reset()
    last_policy.search.index = 1
    last_policy.search.last_seen = (0.0, -5.0)
    last_policy.act(plan_blind)
    check("条件段 navlast：见过鼠就去最后目击点",
          last_policy.search.index == 1 and last_policy.search.nav_active
          and last_policy.search.nav_target == (0.0, -5.0),
          f"index={last_policy.search.index} target={last_policy.search.nav_target}")

    check("学习型鼠的观测维度 = 21", mouse_feature_dim() == 21, str(mouse_feature_dim()))
    features = mouse_features(env)
    check("学习型鼠的观测有限且已归一化",
          features.shape == (mouse_feature_dim(),) and bool(np.all(np.isfinite(features)))
          and float(np.max(np.abs(features))) <= 1.0 + 1e-9,
          f"max|feature|={float(np.max(np.abs(features))):.3f}")
    mouse_weights, mouse_bias = _mouse_instinct_genome()
    mouse = LinearMouse(mouse_weights, mouse_bias)
    command = mouse.act(env)
    check("学习型鼠的输出不超过逃跑速度",
          command.shape == (2,) and float(np.linalg.norm(command))
          <= env._mouse_flee_speed + 1e-9,
          f"|v|={float(np.linalg.norm(command)):.3f} m/s")

    with tempfile.TemporaryDirectory() as directory:
        cat_path = Path(directory) / "cat.npz"
        fields = dict(
            weights=weights, bias=bias, feature_version="bearing_v1",
            feature_dim=obs_dim + 3, obs_dim=obs_dim, n_segments=config.n_segments,
            stage="full", prey_type="mouse", generation=0, best_fitness=0.0,
        )
        _atomic_savez(
            cat_path, **fields, body_model="cat", body_revision=CAT_BODY_REVISION,
        )
        loaded = load_genome(cat_path, config)
        check("猫基因存盘后能原样读回",
              np.array_equal(loaded[0], weights) and np.array_equal(loaded[1], bias))
        # 11-25 的紧凑猫基因没有版本标签（转向增益 2 的旧物理），必须拒绝加载。
        _atomic_savez(cat_path, **fields, body_model="cat")
        expect_value_error("紧凑猫基因缺少身体物理版本标签时拒绝加载（旧物理）",
                           lambda: load_genome(cat_path, config))
        _atomic_savez(cat_path, **fields, body_model="cat", body_revision="cat_r1")
        expect_value_error("紧凑猫基因的版本标签对不上时拒绝加载",
                           lambda: load_genome(cat_path, config))
        mouse_path = Path(directory) / "mouse.npz"
        _atomic_savez(
            mouse_path, weights=mouse_weights, bias=mouse_bias,
            feature_version="mouse_world_v1", feature_dim=mouse_feature_dim(),
            generation=0, best_fitness=0.0,
        )
        reloaded = load_mouse_genome(mouse_path)
        check("鼠基因存盘后能原样读回",
              np.array_equal(reloaded.weights, mouse_weights)
              and np.array_equal(reloaded.bias, mouse_bias))

    result = _play(env, (weights, bias), (mouse_weights, mouse_bias), seed=8)
    check("共进化的一局（本能猫对本能鼠）能正常跑完",
          all(key in result for key in ("cat_fitness", "mouse_fitness", "captures",
                                        "steps", "survived"))
          and math.isfinite(result["cat_fitness"])
          and math.isfinite(result["mouse_fitness"])
          and 1 <= result["steps"] <= config.max_episode_steps,
          f"steps={result['steps']} 捕获={result['captures']}")
    check("随机基因与本能基因参数维度一致",
          _random_genome(np.random.default_rng(0), obs_dim + 3)[0].shape == weights.shape)

    # 训练入口默认做速度域随机化（R2）：不给速度参数时区间取默认值；
    # --fixed-speed 或只点名一个 --cat-speed 时按固定速度训练。
    cases = (
        ([], (1.4, 1.8), (0.5, 0.7)),
        (["--fixed-speed"], None, None),
        (["--cat-speed", "2.0"], None, None),
        (["--cat-speed", "2.0", "--cat-speed-range", "1.6", "2.0"], (1.6, 2.0), (0.5, 0.7)),
    )
    mismatched = []
    for parser in (_evolve_parser(), _coevolve_parser()):
        for argv, cat_range, mouse_range in cases:
            args = parser.parse_args(argv)
            resolve_speed_ranges(args)
            cat = None if args.cat_speed_range is None else tuple(args.cat_speed_range)
            mouse = None if args.mouse_speed_range is None else tuple(args.mouse_speed_range)
            if (cat, mouse) != (cat_range, mouse_range):
                mismatched.append(f"{argv} → {cat}/{mouse}")
    check("训练入口默认做速度域随机化，--fixed-speed / --cat-speed 可关",
          not mismatched, "; ".join(mismatched[:3]) or "两种训练入口 × 4 组参数")
    # 2026-12-04：共进化的猫默认 CMA-ES + 巡游搜索（与只训猫一致），并且基因文件带 search 字段，
    # 否则 load_genome_policy 会把它当纯基因策略加载、丢掉巡游。
    coevolve_defaults = _coevolve_parser().parse_args([])
    save_dir = ROOT / "_scratch" / "selftest_coevolve_defaults"
    save_dir.mkdir(parents=True, exist_ok=True)
    sample = save_dir / "cat_best_genome.npz"
    _atomic_savez(
        sample,
        weights=np.zeros((2, obs_dim + 3)), bias=np.zeros(2),
        feature_version=FEATURE_VERSION, feature_dim=obs_dim + 3, obs_dim=obs_dim,
        n_segments=config.n_segments, body_model=config.body_model,
        body_revision=body_revision(config), search=coevolve_defaults.search,
        search_plan="spin 6.283; nav 0 -5; spin 6.283; steer 0.4",
    )
    check("共进化默认 CMA-ES + 巡游，猫基因带 search 字段且能被识别为巡游，search_plan 能读回",
          coevolve_defaults.optimizer == "cma" and coevolve_defaults.search == "patrol"
          and coevolve_defaults.cat_plan is None
          and genome_uses_patrol(sample)
          and genome_search_plan(sample) == "spin 6.283; nav 0 -5; spin 6.283; steer 0.4",
          f"optimizer={coevolve_defaults.optimizer} search={coevolve_defaults.search} "
          f"plan={genome_search_plan(sample)}")
    randomized = CatMouseConfig(
        cat_speed_range=(1.4, 1.8), mouse_speed_range=(0.5, 0.7), max_episode_steps=240
    )
    speeds = set()
    for seed in range(12):
        randomized_env = CatMouseEnv(randomized)
        try:
            randomized_env.reset(seed=seed)
            speeds.add(
                (round(randomized_env._cat_speed, 3), round(randomized_env._mouse_flee_speed, 3))
            )
        finally:
            randomized_env.close()
    check("每局的速度确实在区间内变化，且猫始终比鼠快",
          len(speeds) > 1
          and all(1.4 - 1e-9 <= cat <= 1.8 + 1e-9 for cat, _ in speeds)
          and all(0.5 - 1e-9 <= mouse <= 0.7 + 1e-9 for _, mouse in speeds)
          and all(cat > mouse for cat, mouse in speeds),
          f"12 局出现 {len(speeds)} 种速度组合")


GROUPS = {
    "config": ("一、配置与速度校验", test_config),
    "round": ("二、回合规则", test_round_rules),
    "view": ("三、扇形视角", test_view),
    "nest": ("四、巢穴：猫禁入 + 离巢计时", test_nest),
    "map": ("五、地图：通道宽度与连通性", test_map),
    "physics": ("六、紧凑猫动力学", test_physics),
    "naming": ("七、命名残留", test_naming),
    "training": ("八、训练入口的轻量检查", test_training_entries),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="3D 线（猫抓老鼠）自检")
    parser.add_argument("--only", default=None, choices=sorted(GROUPS),
                        help="只跑某一组")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    for key, (title, function) in GROUPS.items():
        if args.only and args.only != key:
            continue
        print(f"\n==== {title} ====", flush=True)
        try:
            function()
        except Exception as exc:  # noqa: BLE001 - 某一组崩了也要把其余组跑完
            check(f"{title}：整组没有抛异常", False, f"{type(exc).__name__}: {exc}")
    elapsed = time.perf_counter() - started
    print("\nFAILED:" if failures else "\nALL PASS", failures or "",
          f"（{elapsed:.1f} 秒）")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
