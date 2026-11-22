from __future__ import annotations

import math
from collections import deque

import gymnasium
import mujoco
import numpy as np
from gymnasium import spaces

from .config import PREY_BODY_NAME, Snake3DConfig, observation_dim
from .model import build_mujoco_xml
from .prey import ScriptedMouse

# 几何探测：前 / 左 / 右三个方向，最大探测距离 4 米。
_PROBE_RANGE = 4.0
_PROBE_OFFSETS = (0.0, math.pi / 3.0, -math.pi / 3.0)


class Snake3DEnv(gymnasium.Env):
    """基于 MuJoCo 的蛇形机器人追捕环境。

    专注三件事：控制多节身体、尽快接近猎物、把猎物吃掉。
    动作只有 [转向, 速度]；没有区域、健康/能量/疲劳，也没有死亡终止。
    观测除本体姿态与猎物信息外，还包含前/左/右三个方向的墙距与障碍净空。
    """

    def __init__(self, config: Snake3DConfig | None = None):
        super().__init__()
        self.config = config if config is not None else Snake3DConfig()
        xml = build_mujoco_xml(self.config)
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

        self._root_x = self._joint_address("root_x", qpos=True)
        self._root_y = self._joint_address("root_y", qpos=True)
        self._root_yaw = self._joint_address("root_yaw", qpos=True)
        self._root_vx = self._joint_address("root_x", qpos=False)
        self._root_vy = self._joint_address("root_y", qpos=False)
        self._body_joint_ids = [
            self._joint_id(f"joint_{index}")
            for index in range(1, self.config.n_segments)
        ]

        self._drive_x = self._actuator_id("drive_x")
        self._drive_y = self._actuator_id("drive_y")
        self._steer = self._actuator_id("steer")
        self._bend_actuators = [
            self._actuator_id(f"bend_{index}")
            for index in range(1, self.config.n_segments)
        ]

        prey_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, PREY_BODY_NAME
        )
        self._prey_mocap_id = int(self.model.body_mocapid[prey_body_id])
        self._prey_z = float(self.data.mocap_pos[self._prey_mocap_id, 2])
        self._snake_geoms = {
            self._geom_id(f"segment_{index}_geom")
            for index in range(self.config.n_segments)
        }
        # 只把墙与静态障碍物视作「撞到东西」；蛇身各节之间的接触是正常运动，
        # 地面、巢穴、猎物也没有碰撞体，不应计入碰撞次数。
        self._obstacle_geoms = {
            geom_id
            for geom_id in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "")
            .startswith(("wall_", "obstacle_"))
        }
        self._obstacle_shapes = self._collect_obstacle_shapes()
        self.mouse = (
            ScriptedMouse(self.config) if self.config.prey_type == "mouse" else None
        )

        self._steps = 0
        self._captures = 0
        self._collision = False
        self._collisions = 0
        self._capture_steps: list[int] = []
        self._last_capture_step = 0
        self._episode_done = False
        self._spawn_randomized = False
        self._last_action = np.zeros(2, dtype=np.float32)
        self._prey_velocity = np.zeros(2, dtype=np.float64)
        self._prey_heading = 0.0
        # 头部轨迹缓存：身体各节按弧长贴在这条轨迹上（见 _spine_targets）。
        # 每物理子步最多记一个点，体长 8×0.42=3.4 m，512 点足够回溯十几米。
        self._head_path: deque[np.ndarray] = deque(maxlen=512)
        mujoco.mj_forward(self.model, self.data)

    def _joint_id(self, name: str) -> int:
        return int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        )

    def _joint_address(self, name: str, *, qpos: bool) -> int:
        joint_id = self._joint_id(name)
        addresses = self.model.jnt_qposadr if qpos else self.model.jnt_dofadr
        return int(addresses[joint_id])

    def _actuator_id(self, name: str) -> int:
        return int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        )

    def _geom_id(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name))

    def _head_position(self) -> np.ndarray:
        return np.array(
            [self.data.qpos[self._root_x], self.data.qpos[self._root_y]],
            dtype=np.float64,
        )

    def _head_velocity(self) -> np.ndarray:
        return np.array(
            [self.data.qvel[self._root_vx], self.data.qvel[self._root_vy]],
            dtype=np.float64,
        )

    def _prey_position(self) -> np.ndarray:
        return np.array(
            self.data.mocap_pos[self._prey_mocap_id, :2], dtype=np.float64
        )

    def _arena_prey_limit(self) -> float:
        return max(self.config.arena_half_size - self.config.prey_radius, 0.0)

    def _set_prey_position(self, position: np.ndarray) -> None:
        self.data.mocap_pos[self._prey_mocap_id, 0] = position[0]
        self.data.mocap_pos[self._prey_mocap_id, 1] = position[1]
        self.data.mocap_pos[self._prey_mocap_id, 2] = self._prey_z

    def _relocate_prey(self) -> None:
        limit = self._arena_prey_limit()
        head = self._head_position()
        clearance = max(1.5 * self.config.capture_distance, 0.5)
        selected: np.ndarray | None = None

        for _ in range(32):
            candidate = self.np_random.uniform(-limit, limit, size=2)
            if np.linalg.norm(candidate - head) >= clearance:
                selected = candidate
                break

        if selected is None:
            corners = (
                np.array([x * limit, y * limit], dtype=np.float64)
                for x, y in ((-1, -1), (-1, 1), (1, -1), (1, 1))
            )
            selected = max(corners, key=lambda point: np.linalg.norm(point - head))

        self._set_prey_position(selected)
        self._prey_velocity.fill(0.0)
        self._prey_heading = float(self.np_random.uniform(-math.pi, math.pi))
        if self.mouse is not None:
            self.mouse.reset(selected, self._prey_heading)

    def _randomize_spawn(self) -> bool:
        """把蛇头随机放到场地内（朝向也随机），身体逐节检查不与墙/障碍重叠。

        仅用于演示；训练与评测默认不启用，保证可复现。
        """
        arena = self.config.arena_half_size
        margin = self.config.segment_radius + 0.06
        length = self.config.segment_length
        span = max(arena - margin - 0.6, 0.1)

        for _ in range(64):
            yaw = float(self.np_random.uniform(-math.pi, math.pi))
            head = self.np_random.uniform(-span, span, size=2)
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
            valid = True
            for index in range(self.config.n_segments):
                offset = -index * length
                point = head + np.array(
                    [cos_yaw * offset, sin_yaw * offset], dtype=np.float64
                )
                if abs(point[0]) > arena - margin or abs(point[1]) > arena - margin:
                    valid = False
                    break
                if any(
                    np.linalg.norm(point - center) < radius + margin + 0.08
                    for center, radius in self._obstacle_shapes
                ):
                    valid = False
                    break
            if not valid:
                continue

            self.data.qpos[self._root_x] = head[0]
            self.data.qpos[self._root_y] = head[1]
            self.data.qpos[self._root_yaw] = yaw
            self.data.qvel[self._root_vx] = 0.0
            self.data.qvel[self._root_vy] = 0.0
            for joint_id in self._body_joint_ids:
                self.data.qpos[self.model.jnt_qposadr[joint_id]] = 0.0
                self.data.qvel[self.model.jnt_dofadr[joint_id]] = 0.0
            mujoco.mj_forward(self.model, self.data)
            return True
        return False

    def _update_prey(self, dt: float) -> bool:
        head = self._head_position()
        prey = self._prey_position()

        if self.mouse is not None:
            self.mouse.step(dt, head, self.np_random)
            self._prey_velocity = self.mouse.velocity.copy()
            self._prey_heading = self.mouse.heading
            updated = self.mouse.position.copy()
            self._set_prey_position(updated)
        else:
            away = prey - head
            distance = float(np.linalg.norm(away))

            if distance < 2.0:
                if distance > 1e-8:
                    direction = away / distance
                else:
                    direction = np.array(
                        [math.cos(self._prey_heading), math.sin(self._prey_heading)]
                    )
                velocity = direction * self.config.prey_speed
            else:
                self._prey_heading += float(self.np_random.uniform(-0.35, 0.35))
                velocity = (
                    np.array(
                        [math.cos(self._prey_heading), math.sin(self._prey_heading)]
                    )
                    * (0.5 * self.config.prey_speed)
                )

            limit = self._arena_prey_limit()
            updated = prey + velocity * dt
            for axis in range(2):
                if updated[axis] < -limit or updated[axis] > limit:
                    velocity[axis] *= -1.0
                    updated[axis] = np.clip(updated[axis], -limit, limit)
            self._prey_heading = math.atan2(velocity[1], velocity[0])
            self._prey_velocity = velocity
            self._set_prey_position(updated)

        captured = bool(
            np.linalg.norm(updated - head) <= self.config.capture_distance
            and (self.mouse is None or not self.mouse.at_nest)
        )
        if captured:
            self._captures += 1
            self._relocate_prey()
        mujoco.mj_forward(self.model, self.data)
        return captured

    def _detect_collision(self) -> bool:
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in self._snake_geoms and g2 in self._obstacle_geoms) or (
                g2 in self._snake_geoms and g1 in self._obstacle_geoms
            ):
                return True
        return False

    def _collect_obstacle_shapes(self) -> list[tuple[np.ndarray, float]]:
        """收集静态障碍的平面圆心与等效半径（不含四面墙）。

        障碍都在 worldbody 下，`model.geom_pos` 即世界坐标；box 用最长边
        半长做外接圆近似，cylinder 用半径。
        """
        shapes: list[tuple[np.ndarray, float]] = []
        for geom_id in sorted(self._obstacle_geoms):
            name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
            ) or ""
            if not name.startswith("obstacle_"):
                continue
            center = np.array(self.model.geom_pos[geom_id][:2], dtype=np.float64)
            size = self.model.geom_size[geom_id]
            if self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX:
                radius = float(max(size[0], size[1]))
            else:
                radius = float(size[0])
            shapes.append((center, radius))
        return shapes

    def _ray_clearance(
        self, origin: np.ndarray, angle: float
    ) -> tuple[float, float]:
        """沿 angle 方向返回 (到墙距离, 到最近障碍净空)，单位米，上限 4 米。

        墙按轴对齐边界解析求交；障碍按圆求交；起点已在障碍内时净空记 0。
        """
        dx, dy = math.cos(angle), math.sin(angle)
        limit = max(self.config.arena_half_size - self.config.segment_radius, 1e-6)
        wall = _PROBE_RANGE
        for position, direction in ((origin[0], dx), (origin[1], dy)):
            if abs(direction) < 1e-9:
                continue
            boundary = limit if direction > 0 else -limit
            t = (boundary - position) / direction
            if 0.0 < t < wall:
                wall = t

        obstacle = _PROBE_RANGE
        for center, radius in self._obstacle_shapes:
            ox, oy = origin[0] - center[0], origin[1] - center[1]
            if ox * ox + oy * oy <= radius * radius:
                obstacle = 0.0
                break
            b = ox * dx + oy * dy
            c = ox * ox + oy * oy - radius * radius
            disc = b * b - c
            if disc < 0.0:
                continue
            t = -b - math.sqrt(disc)
            if 0.0 < t < obstacle:
                obstacle = t
        return wall, obstacle

    def _set_control(self, actuator_id: int, value: float) -> None:
        if self.model.actuator_ctrllimited[actuator_id]:
            lower, upper = self.model.actuator_ctrlrange[actuator_id]
            value = float(np.clip(value, lower, upper))
        self.data.ctrl[actuator_id] = value

    def _apply_action(self, action: np.ndarray) -> None:
        self._last_action = action.copy()

    def _record_head_path(self) -> np.ndarray:
        """把当前头部位置追加到轨迹缓存（子步级别），返回该位置。"""
        head = self._head_position()
        if not self._head_path or float(np.linalg.norm(head - self._head_path[-1])) > 1e-4:
            self._head_path.append(head)
        return head

    def _smoothed_path(self) -> np.ndarray:
        """参考路径低通：窗口滑动平均，端点保持原值。

        Follow-the-Leader 的常见做法是对参考路径做低通/误差最小化，避免关节
        为目标曲率来回抖动、顶到 ±0.8 rad 限位。实测窗口 3 时首次捕获不变、
        碰撞 -28%、均捕获 3.8→4.3；窗口 9 反而变慢（切弯太多）。
        """
        points = np.asarray(self._head_path, dtype=np.float64)
        window = int(self.config.spine_smoothing)
        if window < 3 or len(points) < window:
            return points
        kernel = np.ones(window, dtype=np.float64) / window
        smoothed = points.copy()
        for axis in (0, 1):
            smoothed[:, axis] = np.convolve(points[:, axis], kernel, mode="same")
        edge = window // 2
        smoothed[:edge] = points[:edge]
        smoothed[-edge:] = points[-edge:]
        return smoothed

    def _spine_targets(self, head: np.ndarray) -> list[float]:
        """把身体各节摆到「头部已经走过的轨迹」上，返回各关节目标角。

        这是主动的身体控制（文献里的 Follow-the-Leader：只操控头部，其余各节
        沿头部走过的路径跟随，Choset & Henning 1999）。第 i 节沿弧长落后头部
        i×节长，关节伺服把身体压到这条轨迹上。身体因此跟着头走，而不是像一节
        无动力的链条在光滑地面上被惯性甩来甩去。
        """
        length = self.config.segment_length
        count = self.config.n_segments - 1
        targets = [index * length for index in range(1, count + 1)]
        path = self._smoothed_path()

        # 轨迹不足（刚 reset）时沿最早一段的方向向后直伸，保证初始是直的。
        if len(path) >= 2:
            fallback = path[-1] - path[0]
        else:
            yaw = float(self.data.qpos[self._root_yaw])
            fallback = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
        norm = float(np.linalg.norm(fallback))
        if norm < 1e-9:
            yaw = float(self.data.qpos[self._root_yaw])
            fallback = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
            norm = 1.0
        fallback = fallback / norm

        chain = [head]
        cursor = len(path) - 1
        prev = head
        covered = 0.0
        index = 0
        while index < count:
            if cursor <= 0:
                while index < count:
                    chain.append(prev - fallback * (targets[index] - covered))
                    index += 1
                break
            nxt = path[cursor - 1]
            delta = prev - nxt
            span = float(np.linalg.norm(delta))
            if span <= 1e-12:
                cursor -= 1
                continue
            if covered + span >= targets[index]:
                ratio = (targets[index] - covered) / span
                point = prev - delta * ratio
                chain.append(point)
                prev = point
                covered = targets[index]
                index += 1
            else:
                covered += span
                prev = nxt
                cursor -= 1

        # 关节角 = 相邻节段方向之差；第一节相对头部朝向（局部 -x 为后方）。
        angles: list[float] = []
        for index in range(1, len(chain)):
            link = chain[index] - chain[index - 1]
            direction = math.atan2(float(link[1]), float(link[0]))
            if index == 1:
                reference = float(self.data.qpos[self._root_yaw]) + math.pi
            else:
                previous = chain[index - 1] - chain[index - 2]
                reference = math.atan2(float(previous[1]), float(previous[0]))
            angle = direction - reference
            while angle > math.pi:
                angle -= 2.0 * math.pi
            while angle < -math.pi:
                angle += 2.0 * math.pi
            angles.append(angle)
        return angles

    def _set_physics_controls(self, phase: float) -> None:
        del phase  # 体波已取消：身体由轨迹跟随控制，不再叠加开环正弦摆动
        turn, speed = (float(value) for value in self._last_action)
        target_speed = speed * self.config.max_speed
        target_turn = turn * self.config.max_turn_rate
        yaw = float(self.data.qpos[self._root_yaw])

        self._set_control(self._drive_x, target_speed * math.cos(yaw))
        self._set_control(self._drive_y, target_speed * math.sin(yaw))
        self._set_control(self._steer, target_turn)

        head = self._record_head_path()
        for actuator_id, angle in zip(self._bend_actuators, self._spine_targets(head)):
            self._set_control(actuator_id, angle)

    @staticmethod
    def _normalize_signed(value: float, scale: float) -> float:
        return float(np.clip(0.5 + 0.5 * value / scale, 0.0, 1.0))

    def _normalize_joint_angle(self, joint_id: int, angle: float) -> float:
        if self.model.jnt_limited[joint_id]:
            lower, upper = self.model.jnt_range[joint_id]
            if np.isfinite(lower) and np.isfinite(upper) and upper > lower:
                return float(np.clip((angle - lower) / (upper - lower), 0.0, 1.0))
        return self._normalize_signed(angle, math.pi)

    def _get_observation(self) -> np.ndarray:
        arena = self.config.arena_half_size
        head = self._head_position()
        velocity = self._head_velocity()
        yaw = float(self.data.qpos[self._root_yaw])
        prey_delta = self._prey_position() - head
        # 老鼠逃跑速度大于 apple 的 prey_speed，用较大的尺度避免速度观测饱和。
        prey_vel_scale = (
            max(self.config.prey_speed, self.config.mouse_flee_speed)
            if self.mouse is not None
            else self.config.prey_speed
        )

        values: list[float] = [
            self._normalize_signed(float(head[0]), arena),
            self._normalize_signed(float(head[1]), arena),
            self._normalize_signed(math.sin(yaw), 1.0),
            self._normalize_signed(math.cos(yaw), 1.0),
            self._normalize_signed(float(velocity[0]), self.config.max_speed),
            self._normalize_signed(float(velocity[1]), self.config.max_speed),
        ]
        for joint_id in self._body_joint_ids:
            angle = float(self.data.qpos[self.model.jnt_qposadr[joint_id]])
            angular_velocity = float(self.data.qvel[self.model.jnt_dofadr[joint_id]])
            values.append(self._normalize_joint_angle(joint_id, angle))
            values.append(
                self._normalize_signed(angular_velocity, self.config.max_turn_rate)
            )

        values.extend(
            [
                self._normalize_signed(float(prey_delta[0]), 2.0 * arena),
                self._normalize_signed(float(prey_delta[1]), 2.0 * arena),
                self._normalize_signed(float(self._prey_velocity[0]), prey_vel_scale),
                self._normalize_signed(float(self._prey_velocity[1]), prey_vel_scale),
                self._normalize_signed(float(self._last_action[0]), 1.0),
                float(self._last_action[1]),
            ]
        )

        # 几何净空追加在末尾，不打乱既有索引（evolve / oracle 依赖前段布局）。
        for offset in _PROBE_OFFSETS:
            wall, obstacle = self._ray_clearance(head, yaw + offset)
            values.append(float(np.clip(wall / _PROBE_RANGE, 0.0, 1.0)))
            values.append(float(np.clip(obstacle / _PROBE_RANGE, 0.0, 1.0)))

        observation = np.asarray(values, dtype=np.float32)
        observation = np.nan_to_num(observation, nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(observation, 0.0, 1.0).astype(np.float32, copy=False)

    def _get_info(self) -> dict:
        capture_times = self._capture_steps
        mean_capture_steps = (
            float(sum(capture_times) / len(capture_times)) if capture_times else None
        )
        return {
            "steps": int(self._steps),
            "captures": int(self._captures),
            "capture_steps": list(capture_times),
            "mean_capture_steps": mean_capture_steps,
            "last_capture_steps": capture_times[-1] if capture_times else None,
            "steps_since_capture": int(self._steps - self._last_capture_step),
            "distance_to_prey": float(
                np.linalg.norm(self._prey_position() - self._head_position())
            ),
            "collision": bool(self._collision),
            "collisions": int(self._collisions),
            "spawn_randomized": bool(self._spawn_randomized),
            "prey_type": self.config.prey_type,
            "prey_state": self.mouse.state.value if self.mouse is not None else None,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
        randomize_spawn: bool = False,
    ) -> tuple[np.ndarray, dict]:
        del options
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._steps = 0
        self._captures = 0
        self._collision = False
        self._collisions = 0
        self._capture_steps = []
        self._last_capture_step = 0
        self._episode_done = False
        self._spawn_randomized = False
        self._last_action = np.zeros(2, dtype=np.float32)
        self._prey_velocity = np.zeros(2, dtype=np.float64)
        self._prey_heading = 0.0
        if randomize_spawn:
            self._spawn_randomized = self._randomize_spawn()
        self._relocate_prey()
        mujoco.mj_forward(self.model, self.data)
        self._head_path.clear()
        self._head_path.append(self._head_position())
        return self._get_observation(), self._get_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._episode_done:
            raise RuntimeError("episode is done; call reset() before step()")
        try:
            values = np.asarray(action, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("action must be a finite array with shape (2,)") from exc
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("action must be a finite array with shape (2,)")
        clipped = np.clip(values, self.action_space.low, self.action_space.high)
        self._apply_action(clipped.astype(np.float32))

        previous_distance = float(
            np.linalg.norm(self._prey_position() - self._head_position())
        )

        self._steps += 1
        dt = self.config.timestep * self.config.frame_skip
        for substep in range(self.config.frame_skip):
            phase = (
                (self._steps - 1) * self.config.frame_skip + substep
            ) * self.config.timestep * 6.0
            self._set_physics_controls(phase)
            mujoco.mj_step(self.model, self.data)

        self._collision = self._detect_collision()
        if self._collision:
            self._collisions += 1
        captured = self._update_prey(dt)
        if captured:
            self._capture_steps.append(self._steps - self._last_capture_step)
            self._last_capture_step = self._steps

        # 每步时间成本 + 捕获奖励 + 靠近奖励：唯一目标是用最少步数吃到猎物。
        reward = -0.01 + (10.0 if captured else 0.0)
        if self.config.progress_shaping > 0.0 and not captured:
            new_distance = float(
                np.linalg.norm(self._prey_position() - self._head_position())
            )
            reward += self.config.progress_shaping * (previous_distance - new_distance)

        # 没有死亡终止，也没有时长上限：只有评测/训练脚本显式给窗口时才截断。
        terminated = False
        limit = self.config.max_episode_steps
        truncated = limit > 0 and self._steps >= limit
        self._episode_done = bool(truncated)
        return (
            self._get_observation(),
            float(reward),
            terminated,
            bool(truncated),
            self._get_info(),
        )

    def close(self) -> None:
        pass
