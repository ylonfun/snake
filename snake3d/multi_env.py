"""多猫多鼠环境（第 48 节起）。

同一份 MuJoCo 场景里放 ``n_cats`` 只猫与 ``n_mice`` 只鼠。与单猫单鼠的
``CatMouseEnv`` 的关系是「同一个物理世界的多人版」：几何、地形、巢穴、
准备阶段、±1 二值奖励、观测布局全部沿用，只把「一只」换成「一队」。

设计约定（每一阶段都靠这四条扩展）：
1. **观测口径不变**：每只猫仍拿到 19 维观测（自己的姿态 + 最近可见鼠的相对位置/速度
   + 上步动作 + 三向净空 + 可见标志），所以现有的 ``CatPolicy`` / 基因 / 搜索计划
   可以原样驱动任意一只猫；
2. **捕获归因**：某只鼠进入任意一只猫的捕获球即被「抓到」，记在抓到它的猫名下；
3. **奖励**：默认「抓到全部才算赢」——所有猫共享 +1，到时限没抓完各 −1；
   ``capture_all=False`` 时退回「抓到任意一只就赢」；
4. **多人合作**留了两个开关：``cat_team_reward``（猫共享同一份奖励，默认 True）与
   ``mouse_alarm``（一只鼠看见猫，全队警觉，默认 False，第二阶段打开）。
"""

from __future__ import annotations

import math

import gymnasium
import mujoco
import numpy as np
from gymnasium import spaces

from .config import HEAD_CAMERA_NAME, CatMouseConfig, observation_dim
from .env import _outward_direction, _project_outside, _remove_inward
from .geometry import Shape, nearest_ray_hit, segment_blocked, yaw_from_quaternion
from .model import build_multi_mujoco_xml
from .prey import ScriptedMouse

_PROBE_RANGE = 4.0
_PROBE_OFFSETS = (0.0, math.pi / 3.0, -math.pi / 3.0)


def _suffix(index: int, count: int) -> str:
    return "" if count == 1 else f"_{index}"


class _Cat:
    """一只猫的关节/执行器索引与上一动作。"""

    def __init__(self, model: mujoco.MjModel, index: int, count: int) -> None:
        suffix = _suffix(index, count)

        def jid(name: str) -> int:
            return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))

        def aid(name: str) -> int:
            return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))

        def gid(name: str) -> int:
            return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))

        self.index = index
        self.joint_x = jid(f"root_x{suffix}")
        self.joint_y = jid(f"root_y{suffix}")
        self.joint_yaw = jid(f"root_yaw{suffix}")
        self.qpos_x = int(model.jnt_qposadr[self.joint_x])
        self.qpos_y = int(model.jnt_qposadr[self.joint_y])
        self.qpos_yaw = int(model.jnt_qposadr[self.joint_yaw])
        self.dof_x = int(model.jnt_dofadr[self.joint_x])
        self.dof_y = int(model.jnt_dofadr[self.joint_y])
        self.act_x = aid(f"drive_x{suffix}")
        self.act_y = aid(f"drive_y{suffix}")
        self.act_steer = aid(f"steer{suffix}")
        self.geom = gid(f"segment_0{suffix}_geom")
        self.last_action = np.zeros(2, dtype=np.float32)


class _Mouse:
    """一只鼠的运动学状态、脚本行为与巢穴计时器。"""

    def __init__(self, model: mujoco.MjModel, index: int, count: int, config: CatMouseConfig) -> None:
        suffix = _suffix(index, count)
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"prey{suffix}"))
        self.index = index
        self.mocap_id = int(model.body_mocapid[body_id])
        self.scripted = ScriptedMouse(config) if config.prey_type == "mouse" else None
        self.heading = 0.0
        self.view_heading = 0.0
        self.velocity = np.zeros(2, dtype=np.float64)
        self.nest_stay = 0.0
        self.nest_outside = float(config.nest_min_outside)
        self.nest_locked = False
        self.expelled = False
        self.in_nest = False
        self.caught = False
        self.capture_step: int | None = None
        self.captured_by: int | None = None
        self.sees_cat = False
        # 鼠队合作（第二阶段）：队友目击后，自己保持「警觉」的剩余时间。
        self.alarm_remaining = 0.0


class MultiCatMouseEnv(gymnasium.Env):
    def __init__(
        self,
        config: CatMouseConfig | None = None,
        n_cats: int = 1,
        n_mice: int = 2,
        capture_all: bool | None = None,
        cat_team_reward: bool = True,
        mouse_alarm: bool = False,
        alarm_radius: float = 6.0,
        mouse_spread: bool = False,
        spread_distance: float = 1.8,
        cat_spacing: float = 1.4,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else CatMouseConfig()
        if self.config.body_model != "cat":
            raise ValueError("MultiCatMouseEnv only supports the compact cat body")
        if n_cats < 1 or n_mice < 1:
            raise ValueError("n_cats and n_mice must be at least 1")
        self.n_cats = int(n_cats)
        self.n_mice = int(n_mice)
        self.capture_all = (self.n_mice > 1) if capture_all is None else bool(capture_all)
        self.cat_team_reward = bool(cat_team_reward)
        self.mouse_alarm = bool(mouse_alarm)
        self.alarm_radius = float(alarm_radius)
        self.mouse_spread = bool(mouse_spread)
        self.spread_distance = float(spread_distance)
        self.cat_spacing = float(cat_spacing)

        xml = build_multi_mujoco_xml(self.config, self.n_cats, self.n_mice)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.model.opt.timestep = self.config.timestep
        self.data = mujoco.MjData(self.model)
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            shape=(2,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(observation_dim(self.config),),
            dtype=np.float32,
        )

        self.cats = [_Cat(self.model, i, self.n_cats) for i in range(self.n_cats)]
        self.mice = [
            _Mouse(self.model, i, self.n_mice, self.config) for i in range(self.n_mice)
        ]
        self._prey_z = float(self.data.mocap_pos[self.mice[0].mocap_id, 2])

        self._cat_geoms = {cat.geom for cat in self.cats}
        self._obstacle_geoms = {
            geom_id
            for geom_id in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "")
            .startswith(("wall_", "obstacle_", "nest_wall_"))
        }
        self.obstacles = self._collect_shapes("obstacle_")
        self.nest_walls = self._collect_shapes("nest_wall_")
        self._radar_shapes = self.obstacles + self.nest_walls
        self.nest = self._build_nest_shape()

        self._steps = 0
        self._prep_steps = 0
        self._phase = "hunt"
        self._outcome: str | None = None
        self._episode_done = False
        self._collisions = 0
        self._collision = False
        self._capture_events: list[dict] = []
        self._cat_speed = float(self.config.max_speed)
        self._mouse_flee_speed = float(self.config.mouse_flee_speed)
        self._last_rewards = np.zeros(self.n_cats, dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)

    # ---------------- 静态几何 ----------------
    def _collect_shapes(self, prefix: str) -> list[Shape]:
        shapes: list[Shape] = []
        for geom_id in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if not name.startswith(prefix):
                continue
            center = (
                float(self.model.geom_pos[geom_id][0]),
                float(self.model.geom_pos[geom_id][1]),
            )
            size = self.model.geom_size[geom_id]
            if self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX:
                shapes.append(
                    Shape.box(
                        center,
                        (float(size[0]), float(size[1])),
                        yaw_from_quaternion(self.model.geom_quat[geom_id]),
                    )
                )
            else:
                shapes.append(Shape.circle(center, float(size[0])))
        return shapes

    def _build_nest_shape(self) -> Shape | None:
        if self.config.prey_type != "mouse":
            return None
        if self.config.nest_shape == "circle":
            return Shape.circle(self.config.mouse_nest_center, self.config.mouse_nest_radius)
        return Shape.box(self.config.mouse_nest_center, self.config.mouse_nest_half_size)

    # ---------------- 猫的运动学 ----------------
    def cat_root(self, index: int) -> np.ndarray:
        cat = self.cats[index]
        return np.array(
            [self.data.qpos[cat.qpos_x], self.data.qpos[cat.qpos_y]], dtype=np.float64
        )

    def cat_yaw(self, index: int) -> float:
        return float(self.data.qpos[self.cats[index].qpos_yaw])

    def cat_head(self, index: int) -> np.ndarray:
        yaw = self.cat_yaw(index)
        return self.cat_root(index) + self.config.head_offset * np.array(
            [math.cos(yaw), math.sin(yaw)], dtype=np.float64
        )

    def cat_velocity(self, index: int) -> np.ndarray:
        cat = self.cats[index]
        return np.array(
            [self.data.qvel[cat.dof_x], self.data.qvel[cat.dof_y]], dtype=np.float64
        )

    def _set_control(self, actuator_id: int, value: float) -> None:
        if self.model.actuator_ctrllimited[actuator_id]:
            lower, upper = self.model.actuator_ctrlrange[actuator_id]
            value = float(np.clip(value, lower, upper))
        self.data.ctrl[actuator_id] = value

    def _apply_action(self, index: int, action: np.ndarray) -> None:
        cat = self.cats[index]
        cat.last_action = action.copy()
        turn, speed = float(action[0]), float(action[1])
        target_speed = speed * self._cat_speed
        yaw = self.cat_yaw(index)
        self._set_control(cat.act_x, target_speed * math.cos(yaw))
        self._set_control(cat.act_y, target_speed * math.sin(yaw))
        self._set_control(cat.act_steer, turn * self.config.max_turn_rate)

    # ---------------- 鼠 ----------------
    def mouse_position(self, index: int) -> np.ndarray:
        return np.array(
            self.data.mocap_pos[self.mice[index].mocap_id, :2], dtype=np.float64
        )

    def _set_mouse_position(self, index: int, position: np.ndarray) -> None:
        mouse = self.mice[index]
        self.data.mocap_pos[mouse.mocap_id, 0] = position[0]
        self.data.mocap_pos[mouse.mocap_id, 1] = position[1]
        self.data.mocap_pos[mouse.mocap_id, 2] = self._prey_z

    def _spawn_valid(self, candidate: np.ndarray, cat_heads: list[np.ndarray], others: list[np.ndarray]) -> bool:
        margin = self.config.prey_radius + 0.04
        if any(float(np.linalg.norm(candidate - head)) < 1.2 for head in cat_heads):
            return False
        if any(float(np.linalg.norm(candidate - other)) < 1.0 for other in others):
            return False
        point = (float(candidate[0]), float(candidate[1]))
        if any(shape.contains_point(point, margin) for shape in self._radar_shapes):
            return False
        if self.nest is not None and self.nest.contains_point(point, margin):
            return False
        return True

    def _relocate_mice(self) -> None:
        limit = max(self.config.arena_half_size - self.config.prey_radius, 0.0)
        cat_heads = [self.cat_head(index) for index in range(self.n_cats)]
        placed: list[np.ndarray] = []
        for mouse in self.mice:
            selected = None
            for _ in range(128):
                candidate = self.np_random.uniform(-limit, limit, size=2)
                if self._spawn_valid(candidate, cat_heads, placed):
                    selected = candidate
                    break
            if selected is None:
                selected = np.array([limit, limit], dtype=np.float64)
            self._set_mouse_position(mouse.index, selected)
            mouse.heading = float(self.np_random.uniform(-math.pi, math.pi))
            mouse.view_heading = mouse.heading
            mouse.velocity[:] = 0.0
            mouse.nest_stay = 0.0
            mouse.nest_outside = float(self.config.nest_min_outside)
            mouse.nest_locked = False
            mouse.in_nest = False
            mouse.caught = False
            mouse.capture_step = None
            mouse.captured_by = None
            mouse.alarm_remaining = 0.0
            if mouse.scripted is not None:
                mouse.scripted.reset(selected, mouse.heading)
            placed.append(selected)

    def _visible_from_cat(self, cat: int, mouse: int) -> bool:
        head = self.cat_head(cat)
        yaw = self.cat_yaw(cat)
        prey = self.mouse_position(mouse)
        delta = prey - head
        distance = float(np.linalg.norm(delta))
        if distance > self.config.view_range:
            return False
        if distance > 1e-9:
            bearing = math.atan2(float(delta[1]), float(delta[0])) - yaw
            bearing = (bearing + math.pi) % (2.0 * math.pi) - math.pi
            if abs(bearing) > self.config.half_fov:
                return False
        return not segment_blocked(
            self.obstacles,
            (float(head[0]), float(head[1])),
            (float(prey[0]), float(prey[1])),
        )

    def _cat_visible_from_mouse(self, mouse_index: int) -> bool:
        mouse = self.mice[mouse_index]
        position = self.mouse_position(mouse_index)
        heading = mouse.heading
        for cat in range(self.n_cats):
            head = self.cat_head(cat)
            delta = head - position
            distance = float(np.linalg.norm(delta))
            if distance > self.config.mouse_view_range:
                continue
            if distance > 1e-9:
                bearing = math.atan2(float(delta[1]), float(delta[0])) - heading
                bearing = (bearing + math.pi) % (2.0 * math.pi) - math.pi
                if abs(bearing) > self.config.half_mouse_fov:
                    continue
            if not segment_blocked(
                self.obstacles,
                (float(position[0]), float(position[1])),
                (float(head[0]), float(head[1])),
            ):
                return True
        return False

    def _bound(self, action: np.ndarray) -> np.ndarray:
        values = np.asarray(action, dtype=np.float64)
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("mouse_action must be a finite array with shape (2,)")
        speed = float(np.linalg.norm(values))
        cap = 1.05 * self._mouse_flee_speed
        return values * (cap / speed) if speed > cap else values.copy()

    def _slide_mouse(self, position: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        radius = self.config.prey_radius
        for shape in self.obstacles:
            push = shape.pushout((float(position[0]), float(position[1])), radius)
            if push is None:
                continue
            position = position + np.asarray(push, dtype=np.float64)
            velocity = _remove_inward(velocity, push)
        limit = max(self.config.arena_half_size - radius, 0.0)
        for axis in range(2):
            if position[axis] < -limit or position[axis] > limit:
                position[axis] = float(np.clip(position[axis], -limit, limit))
                velocity[axis] = 0.0
        return position, velocity

    def _nest_gate(self, mouse: _Mouse, position: np.ndarray, velocity: np.ndarray, chunk: float):
        nest = self.nest
        if nest is None:
            mouse.in_nest = False
            return position, velocity
        inside = nest.contains_point((float(position[0]), float(position[1])), 0.0)
        if inside and mouse.nest_locked and mouse.nest_stay < self.config.nest_max_stay:
            position = _project_outside(position, nest)
            outward = _outward_direction(position, nest)
            into = float(np.dot(velocity, outward))
            if into < 0.0:
                velocity = velocity - outward * into
            mouse.in_nest = False
            mouse.nest_outside += chunk
            if mouse.nest_outside >= self.config.nest_min_outside:
                mouse.nest_locked = False
            return position, velocity
        if inside:
            mouse.nest_stay += chunk
            mouse.nest_outside = 0.0
            mouse.in_nest = True
            if mouse.nest_stay < self.config.nest_max_stay:
                return position, velocity
            outward = _outward_direction(position, nest)
            speed = max(float(np.linalg.norm(velocity)), self._mouse_flee_speed)
            velocity = outward * speed
            position = position + velocity * chunk
            mouse.expelled = True
            mouse.nest_locked = True
            return position, velocity
        mouse.in_nest = False
        mouse.nest_outside += chunk
        mouse.nest_stay = 0.0
        if mouse.nest_locked and mouse.nest_outside >= self.config.nest_min_outside:
            mouse.nest_locked = False
        return position, velocity

    def _advance_mouse(self, mouse: _Mouse, position: np.ndarray, desired: np.ndarray, dt: float):
        mouse.expelled = False
        speed = float(np.linalg.norm(desired))
        substeps = max(1, int(math.ceil(speed * dt / 0.03)))
        chunk = dt / substeps
        current = np.array(position, dtype=np.float64)
        velocity = np.array(desired, dtype=np.float64)
        for _ in range(substeps):
            current = current + velocity * chunk
            current, velocity = self._slide_mouse(current, velocity)
            current, velocity = self._nest_gate(mouse, current, velocity, chunk)
        self._set_mouse_position(mouse.index, current)
        actual = (current - np.asarray(position, dtype=np.float64)) / dt
        return current, actual

    def _update_mouse(self, index: int, dt: float, action: np.ndarray | None) -> None:
        mouse = self.mice[index]
        if mouse.caught:
            return
        position = self.mouse_position(index)
        cat_heads = [self.cat_head(cat) for cat in range(self.n_cats)]
        nearest_cat = min(cat_heads, key=lambda head: float(np.linalg.norm(position - head)))
        if action is not None:
            desired = self._bound(action)
            mouse.sees_cat = self._cat_visible_from_mouse(index)
            mouse.view_heading = float(mouse.heading)
        elif mouse.scripted is not None:
            mouse.sees_cat = self._cat_visible_from_mouse(index)
            if self.mouse_alarm:
                # 第二阶段「鼠队合作」：自己看不见猫、但队友看见 → 借用队友的目击。
                # 不是无条件逃跑：只有猫进入 alarm_radius 才逃，方向取「背离猫的真实位置」，
                # 所以远处队友的目击只会让自己提前换位，不会全场乱跑。
                heard = any(
                    other.sees_cat
                    for other in self.mice
                    if other is not mouse and not other.caught
                )
                mouse.alarm_remaining = (
                    self.config.mouse_threat_memory
                    if heard
                    else max(0.0, mouse.alarm_remaining - dt)
                )
            cat_distance = float(np.linalg.norm(nearest_cat - position))
            alert = mouse.sees_cat
            if (
                not alert
                and self.mouse_alarm
                and mouse.alarm_remaining > 0.0
                and cat_distance <= self.alarm_radius
            ):
                alert = True
            mouse.view_heading = float(mouse.scripted.heading)
            mouse.scripted.step(dt, nearest_cat, self.np_random, cat_visible=alert)
            desired = mouse.scripted.velocity.copy()
            # 分开跑（合作第二件事）：两只鼠挤在一起时，猫抓一只会顺手抓第二只。
            # 漫游时若队友在 spread_distance 内，就朝背离队友的方向走。
            if self.mouse_spread and not alert and mouse.scripted.state.value == "wander":
                for other in self.mice:
                    if other is mouse or other.caught:
                        continue
                    delta = position - self.mouse_position(other.index)
                    span = float(np.linalg.norm(delta))
                    if 1e-6 < span < self.spread_distance:
                        desired = delta / span * self.config.mouse_wander_speed
                        mouse.scripted.heading = math.atan2(
                            float(desired[1]), float(desired[0])
                        )
                        break
        else:
            away = position - nearest_cat
            distance = float(np.linalg.norm(away))
            desired = (
                away / distance * self.config.prey_speed
                if distance < 2.0 and distance > 1e-8
                else np.zeros(2)
            )
        updated, actual = self._advance_mouse(mouse, position, desired, dt)
        mouse.velocity = actual
        if mouse.scripted is not None:
            mouse.scripted.observe_motion(updated, actual)
            mouse.scripted.at_nest = mouse.in_nest
            if mouse.expelled:
                mouse.scripted.on_expelled()
        if float(np.linalg.norm(actual)) > 1e-9:
            mouse.heading = math.atan2(float(actual[1]), float(actual[0]))

    # ---------------- 观测 ----------------
    def _observation(self, index: int) -> np.ndarray:
        arena = self.config.arena_half_size
        head = self.cat_head(index)
        velocity = self.cat_velocity(index)
        yaw = self.cat_yaw(index)
        # 最近的可见鼠（多鼠时取距离最近的那只）
        best: tuple[float, int] | None = None
        for mouse in self.mice:
            if mouse.caught:
                continue
            if not self._visible_from_cat(index, mouse.index):
                continue
            distance = float(np.linalg.norm(self.mouse_position(mouse.index) - head))
            if best is None or distance < best[0]:
                best = (distance, mouse.index)
        visible = best is not None
        if visible:
            prey_delta = self.mouse_position(best[1]) - head
            prey_velocity = self.mice[best[1]].velocity
        else:
            prey_delta = np.zeros(2)
            prey_velocity = np.zeros(2)
        prey_vel_scale = max(self.config.prey_speed, self.config.mouse_flee_speed)
        cat = self.cats[index]
        values: list[float] = [
            self._norm_signed(float(head[0]), arena),
            self._norm_signed(float(head[1]), arena),
            self._norm_signed(math.sin(yaw), 1.0),
            self._norm_signed(math.cos(yaw), 1.0),
            self._norm_signed(float(velocity[0]), self.config.max_speed),
            self._norm_signed(float(velocity[1]), self.config.max_speed),
            self._norm_signed(float(prey_delta[0]), 2.0 * arena),
            self._norm_signed(float(prey_delta[1]), 2.0 * arena),
            self._norm_signed(float(prey_velocity[0]), prey_vel_scale),
            self._norm_signed(float(prey_velocity[1]), prey_vel_scale),
            self._norm_signed(float(cat.last_action[0]), 1.0),
            float(cat.last_action[1]),
        ]
        for offset in _PROBE_OFFSETS:
            wall, obstacle = self._ray_clearance(head, yaw + offset)
            values.append(float(np.clip(wall / _PROBE_RANGE, 0.0, 1.0)))
            values.append(float(np.clip(obstacle / _PROBE_RANGE, 0.0, 1.0)))
        values.append(1.0 if visible else 0.0)
        observation = np.asarray(values, dtype=np.float32)
        observation = np.nan_to_num(observation, nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(observation, 0.0, 1.0).astype(np.float32, copy=False)

    @staticmethod
    def _norm_signed(value: float, scale: float) -> float:
        return float(np.clip(0.5 + 0.5 * value / scale, 0.0, 1.0))

    def _ray_clearance(self, origin: np.ndarray, angle: float) -> tuple[float, float]:
        direction = (math.cos(angle), math.sin(angle))
        limit = max(self.config.arena_half_size - self.config.segment_radius, 1e-6)
        wall = _PROBE_RANGE
        for position, delta in (
            (float(origin[0]), direction[0]),
            (float(origin[1]), direction[1]),
        ):
            if abs(delta) < 1e-9:
                continue
            boundary = limit if delta > 0 else -limit
            t = (boundary - position) / delta
            if 0.0 < t < wall:
                wall = t
        obstacle = nearest_ray_hit(
            self._radar_shapes, (float(origin[0]), float(origin[1])), direction, _PROBE_RANGE
        )
        return wall, obstacle

    def observations(self) -> list[np.ndarray]:
        return [self._observation(index) for index in range(self.n_cats)]

    # ---------------- 生命周期 ----------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        del options
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._steps = 0
        self._episode_done = False
        self._collisions = 0
        self._collision = False
        self._capture_events = []
        self._outcome = None
        self._last_rewards = np.zeros(self.n_cats, dtype=np.float64)
        limit = self.config.max_episode_steps
        self._prep_steps = int(round(limit * self.config.prep_fraction)) if limit > 0 else 0
        self._phase = "prep" if self._prep_steps > 0 else "hunt"
        cat_range = self.config.cat_speed_range
        self._cat_speed = (
            float(self.np_random.uniform(*cat_range)) if cat_range else float(self.config.max_speed)
        )
        mouse_range = self.config.mouse_speed_range
        flee = (
            float(self.np_random.uniform(*mouse_range))
            if mouse_range
            else float(self.config.mouse_flee_speed)
        )
        self._mouse_flee_speed = min(flee, 0.9 * self._cat_speed)
        for mouse in self.mice:
            if mouse.scripted is not None:
                mouse.scripted.speed_scale = self._mouse_flee_speed / self.config.mouse_flee_speed
        # 猫沿场地中线左右分开站，朝向随机但彼此背向。
        spacing = self.cat_spacing
        for index, cat in enumerate(self.cats):
            x = (index - (self.n_cats - 1) / 2.0) * spacing
            yaw = float(self.np_random.uniform(-math.pi, math.pi)) if self.n_cats > 1 else 0.0
            self.data.qpos[cat.qpos_x] = x
            self.data.qpos[cat.qpos_y] = 0.0
            self.data.qpos[cat.qpos_yaw] = yaw
            self.data.qvel[cat.dof_x] = 0.0
            self.data.qvel[cat.dof_y] = 0.0
            cat.last_action = np.zeros(2, dtype=np.float32)
        mujoco.mj_forward(self.model, self.data)
        self._relocate_mice()
        mujoco.mj_forward(self.model, self.data)
        return self.observations(), self._info()

    def step(self, actions, mouse_actions=None):
        if self._episode_done:
            raise RuntimeError("episode is done; call reset() before step()")
        array = np.asarray(actions, dtype=np.float64)
        if array.shape != (self.n_cats, 2) or not np.all(np.isfinite(array)):
            raise ValueError(f"actions must be a finite array with shape ({self.n_cats}, 2)")
        if mouse_actions is not None:
            array_mouse = np.asarray(mouse_actions, dtype=np.float64)
            if array_mouse.shape != (self.n_mice, 2):
                raise ValueError(f"mouse_actions must have shape ({self.n_mice}, 2)")
        else:
            array_mouse = None

        self._steps += 1
        in_prep = self._steps <= self._prep_steps
        self._phase = "prep" if in_prep else "hunt"
        for index in range(self.n_cats):
            action = np.zeros(2, dtype=np.float32) if in_prep else np.clip(
                array[index], self.action_space.low, self.action_space.high
            ).astype(np.float32)
            self._apply_action(index, action)
        for _substep in range(self.config.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._collision = self._detect_collision()
        if self._collision:
            self._collisions += 1

        dt = self.config.timestep * self.config.frame_skip
        for mouse in self.mice:
            action = None if array_mouse is None else array_mouse[mouse.index]
            self._update_mouse(mouse.index, dt, action)

        # 捕获判定：任意一只猫的捕获球罩住任意一只未抓到的鼠，就算抓到，归因给最近的那只猫。
        newly: list[int] = []
        if not in_prep:
            for mouse in self.mice:
                if mouse.caught:
                    continue
                if mouse.in_nest:
                    continue
                position = self.mouse_position(mouse.index)
                for cat in range(self.n_cats):
                    distance = float(np.linalg.norm(position - self.cat_head(cat)))
                    if distance <= self.config.capture_distance:
                        mouse.caught = True
                        mouse.capture_step = self._steps
                        mouse.captured_by = cat
                        self._capture_events.append(
                            {
                                "mouse": mouse.index,
                                "cat": cat,
                                "step": self._steps,
                            }
                        )
                        newly.append(mouse.index)
                        break

        caught_all = all(mouse.caught for mouse in self.mice)
        limit = self.config.max_episode_steps
        timed_out = bool(limit > 0 and self._steps >= limit and not caught_all)
        win = caught_all if self.capture_all else (len(newly) > 0 or caught_all)
        rewards = np.zeros(self.n_cats, dtype=np.float64)
        if not in_prep:
            if win:
                if self.cat_team_reward:
                    # 团队奖励：任何一只抓到（或全队抓完）都给每只猫 +1
                    rewards += self.config.win_reward
                else:
                    for cat in {event["cat"] for event in self._capture_events}:
                        rewards[cat] += self.config.win_reward
            elif timed_out:
                rewards -= self.config.win_reward
        terminated = bool(win or timed_out)
        self._episode_done = terminated
        self._outcome = "cat" if win else ("mouse" if timed_out else None)
        self._last_rewards = rewards
        info = self._info()
        info["newly_captured"] = newly
        return self.observations(), [float(value) for value in rewards], terminated, False, info

    def _detect_collision(self) -> bool:
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in self._cat_geoms and g2 in self._obstacle_geoms) or (
                g2 in self._cat_geoms and g1 in self._obstacle_geoms
            ):
                return True
        return False

    def _info(self) -> dict:
        caught = [mouse.caught for mouse in self.mice]
        return {
            "steps": int(self._steps),
            "phase": self._phase,
            "outcome": self._outcome,
            "captures": int(sum(caught)),
            "caught": caught,
            "capture_events": list(self._capture_events),
            "first_capture_step": (
                self._capture_events[0]["step"] if self._capture_events else None
            ),
            "collisions": int(self._collisions),
            "collision": bool(self._collision),
            "n_cats": self.n_cats,
            "n_mice": self.n_mice,
            "prep_steps": int(self._prep_steps),
            "cat_speed": float(self._cat_speed),
            "mouse_speed": float(self._mouse_flee_speed),
            "mouse_in_nest": [mouse.in_nest for mouse in self.mice],
            "mouse_sees_cat": [mouse.sees_cat for mouse in self.mice],
            "mouse_positions": [self.mouse_position(i).tolist() for i in range(self.n_mice)],
            "cat_positions": [self.cat_head(i).tolist() for i in range(self.n_cats)],
        }

    def close(self) -> None:
        pass
