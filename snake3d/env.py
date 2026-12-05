from __future__ import annotations

import math
from collections import deque

import gymnasium
import mujoco
import numpy as np
from gymnasium import spaces

from .config import PREY_BODY_NAME, CatMouseConfig, observation_dim
from .geometry import Shape, nearest_ray_hit, segment_blocked, yaw_from_quaternion
from .model import build_mujoco_xml
from .prey import ScriptedMouse

# 几何探测：前 / 左 / 右三个方向，最大探测距离 4 米。
_PROBE_RANGE = 4.0
_PROBE_OFFSETS = (0.0, math.pi / 3.0, -math.pi / 3.0)


def _remove_inward(velocity: np.ndarray, push: tuple[float, float]) -> np.ndarray:
    """速度在推出方向（墙的外法向）上若有负分量（指向墙里），去掉它。"""
    normal = np.asarray(push, dtype=np.float64)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        return velocity
    normal = normal / norm
    into = float(np.dot(velocity, normal))
    return velocity if into >= 0.0 else velocity - normal * into


def _outward_direction(position: np.ndarray, nest: Shape) -> np.ndarray:
    """巢穴边界上某点的外法向：圆形取径向，方形取最近的一条边。"""
    if nest.kind == "circle":
        offset = position - np.asarray(nest.center, dtype=np.float64)
        norm = float(np.linalg.norm(offset))
        if norm < 1e-9:
            return np.array([1.0, 0.0])
        return offset / norm
    qx, qy = nest.to_local((float(position[0]), float(position[1])))
    if abs(qx) / nest.half[0] >= abs(qy) / nest.half[1]:
        return np.array([1.0 if qx >= 0.0 else -1.0, 0.0])
    return np.array([0.0, 1.0 if qy >= 0.0 else -1.0])


def _project_outside(position: np.ndarray, nest: Shape, epsilon: float = 1e-4) -> np.ndarray:
    """把巢内的点沿外法向挪到边界外一点点。"""
    outward = _outward_direction(position, nest)
    if nest.kind == "circle":
        center = np.asarray(nest.center, dtype=np.float64)
        return center + outward * (nest.radius + epsilon)
    local_x, local_y = nest.to_local((float(position[0]), float(position[1])))
    if outward[0] != 0.0:
        local_x = outward[0] * (nest.half[0] + epsilon)
    else:
        local_y = outward[1] * (nest.half[1] + epsilon)
    return np.asarray(
        nest.to_world((local_x, local_y)), dtype=np.float64
    )


class CatMouseEnv(gymnasium.Env):
    """基于 MuJoCo 的猫抓老鼠回合制对抗环境。

    一局（默认 240 步 = 24 秒）分两段：
      1. 准备阶段（前 40%）：猫被冻结、零奖励，老鼠可以先跑开或回巢；
      2. 追捕阶段：猫在时限内抓到老鼠得 +1 并结束；到时限没抓到得 -1 并结束。
    猫只有 120° 的扇形视野——老鼠在身后或被掩体挡住时，观测里它的位置与速度为 0。
    巢穴是猫进不去的围墙：老鼠可从任意方向进出，但巢内最多待 5 秒，
    被赶出后必须在外面待满 5 秒才能再进。
    动作只有 [转向, 速度]；观测包含本体姿态、（可见时的）老鼠信息、上步动作、
    前/左/右三个方向的墙距与障碍净空，以及「老鼠是否可见」标志位。
    「猫头」是捕获、视野、雷达的共同原点：紧凑猫在身体前半球的中心，
    链式模型在头节中心（``CatMouseConfig.head_offset``）。
    """

    def __init__(self, config: CatMouseConfig | None = None):
        super().__init__()
        self.config = config if config is not None else CatMouseConfig()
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
        self._body_joint_ids = (
            []
            if self.config.body_model == "cat"
            else [
                self._joint_id(f"joint_{index}")
                for index in range(1, self.config.n_segments)
            ]
        )

        self._drive_x = self._actuator_id("drive_x")
        self._drive_y = self._actuator_id("drive_y")
        self._steer = self._actuator_id("steer")
        self._bend_actuators = (
            []
            if self.config.body_model == "cat"
            else [
                self._actuator_id(f"bend_{index}")
                for index in range(1, self.config.n_segments)
            ]
        )

        prey_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, PREY_BODY_NAME
        )
        self._prey_mocap_id = int(self.model.body_mocapid[prey_body_id])
        self._prey_z = float(self.data.mocap_pos[self._prey_mocap_id, 2])
        self._cat_geoms = {
            self._geom_id(f"segment_{index}_geom")
            for index in range(self.config.n_segments)
        }
        # 只把墙、地形障碍与巢穴围墙视作「撞到东西」；猫身各节之间的接触是正常运动，
        # 地面、巢穴地面标记、猎物也没有碰撞体，不应计入碰撞次数。
        self._obstacle_geoms = {
            geom_id
            for geom_id in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "")
            .startswith(("wall_", "obstacle_", "nest_wall_"))
        }
        # 地形障碍：雷达、视线遮挡、鼠的碰撞都用。
        # 巢穴围墙：只进雷达（它是猫的物理障碍），不挡视线，也不挡老鼠——
        # 老鼠对它没有碰撞位，进出巢穴由环境层的计时门控决定。
        self.obstacles = self._collect_shapes("obstacle_")
        self.nest_walls = self._collect_shapes("nest_wall_")
        self._radar_shapes = self.obstacles + self.nest_walls
        self.nest = self._build_nest_shape()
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
        # 此刻用于「鼠视角」判定的朝向：脚本鼠 = 状态机朝向，学习型鼠 = 实际运动方向。
        # 只给演示界面画视野扇形用，不参与动力学。
        self._prey_view_heading = 0.0
        # 回合状态：准备阶段步数、胜负、当前阶段。
        self._prep_steps = 0
        self._outcome: str | None = None
        self._phase = "hunt"
        # 每局采样的速度（域随机化；未配置区间时等于配置默认值）。
        self._cat_speed = float(self.config.max_speed)
        self._mouse_flee_speed = float(self.config.mouse_flee_speed)
        # 巢穴计时器：stay = 连续在巢内的时间；outside = 冷却期内在巢外累计的时间。
        self._nest_stay = 0.0
        self._nest_outside = float(self.config.nest_min_outside)
        self._nest_locked = False  # 被赶出后处于冷却期，禁止再进
        self._expelled = False  # 本步是否刚被强制离巢
        self._prey_in_nest = False
        self._prey_visible = False
        self._mouse_sees_cat = False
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

    def _root_position(self) -> np.ndarray:
        """身体根节点的平面位置（链式 = 头节中心；紧凑猫 = 身体正中）。"""
        return np.array(
            [self.data.qpos[self._root_x], self.data.qpos[self._root_y]],
            dtype=np.float64,
        )

    def _head_position(self) -> np.ndarray:
        """猫头的平面位置：捕获判定、扇形视野、雷达测距都以它为原点。

        等于根节点沿朝向前移 ``config.head_offset``（链式 0，紧凑猫半个身长）。
        """
        yaw = float(self.data.qpos[self._root_yaw])
        offset = self.config.head_offset
        return self._root_position() + offset * np.array(
            [math.cos(yaw), math.sin(yaw)], dtype=np.float64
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

    def _sample_speeds(self) -> None:
        """每局 reset 采样猫与老鼠的速度（域随机化）。

        给了区间就在区间内采样，让策略学会「对速度不敏感」；没给区间时固定为默认值，
        行为与不随机化时完全一致。配置已校验两个区间不相交，这里只做兜底。
        """
        cat_range = self.config.cat_speed_range
        self._cat_speed = (
            float(self.np_random.uniform(*cat_range))
            if cat_range
            else float(self.config.max_speed)
        )
        mouse_range = self.config.mouse_speed_range
        flee = (
            float(self.np_random.uniform(*mouse_range))
            if mouse_range
            else float(self.config.mouse_flee_speed)
        )
        if flee >= self._cat_speed:
            flee = 0.9 * self._cat_speed
        self._mouse_flee_speed = flee
        if self.mouse is not None:
            # 漫游与逃跑速度按同一比例缩放，保持老鼠行为的相对节奏。
            self.mouse.speed_scale = flee / self.config.mouse_flee_speed

    def _prey_spawn_valid(
        self, candidate: np.ndarray, head: np.ndarray, clearance: float
    ) -> bool:
        if float(np.linalg.norm(candidate - head)) < clearance:
            return False
        point = (float(candidate[0]), float(candidate[1]))
        margin = self.config.prey_radius + 0.04
        if any(shape.contains_point(point, margin) for shape in self._radar_shapes):
            return False
        # 老鼠不在巢穴里出生：巢穴是它要主动跑去的地方。
        if self.nest is not None and self.nest.contains_point(point, margin):
            return False
        return True

    def _relocate_prey(self) -> None:
        limit = self._arena_prey_limit()
        head = self._head_position()
        clearance = max(1.5 * self.config.capture_distance, 0.5)
        selected: np.ndarray | None = None

        # 出生点必须合法：不在墙/障碍/巢穴围墙里，也不在巢穴内。
        for _ in range(64):
            candidate = self.np_random.uniform(-limit, limit, size=2)
            if self._prey_spawn_valid(candidate, head, clearance):
                selected = candidate
                break

        if selected is None:
            # 兜底：取离猫最远的合法位置；一个都没有时才退到最远的角。
            corners = [
                np.array([x * limit, y * limit], dtype=np.float64)
                for x, y in ((-1, -1), (-1, 1), (1, -1), (1, 1))
            ]
            valid = [corner for corner in corners if self._prey_spawn_valid(corner, head, 0.0)]
            selected = max(
                valid or corners, key=lambda point: float(np.linalg.norm(point - head))
            )

        self._set_prey_position(selected)
        self._prey_velocity.fill(0.0)
        self._prey_heading = float(self.np_random.uniform(-math.pi, math.pi))
        self._prey_view_heading = self._prey_heading
        if self.mouse is not None:
            self.mouse.reset(selected, self._prey_heading)

    def _randomize_spawn(self) -> bool:
        """把猫头随机放到场地内（朝向也随机），身体逐节检查不与墙/障碍重叠。

        仅用于演示；训练与评测默认不启用，保证可复现。
        """
        arena = self.config.arena_half_size
        margin = self.config.segment_radius + 0.06
        length = float(self.config.segment_length)
        span = max(arena - margin - 0.6, 0.1)

        for _ in range(64):
            yaw = float(self.np_random.uniform(-math.pi, math.pi))
            head = self.np_random.uniform(-span, span, size=2)
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
            # 根节点 = 猫头沿朝向后退 head_offset；每节再往后退整节长。
            root = head - self.config.head_offset * np.array([cos_yaw, sin_yaw])
            valid = True
            for index in range(self.config.n_segments):
                offset = -index * length
                point = root + np.array(
                    [cos_yaw * offset, sin_yaw * offset], dtype=np.float64
                )
                if abs(point[0]) > arena - margin or abs(point[1]) > arena - margin:
                    valid = False
                    break
                # 精确形状判定（带旋转的矩形 / 圆），不再用外接圆近似细长墙体。
                if any(
                    shape.contains_point((float(point[0]), float(point[1])), margin + 0.08)
                    for shape in self._radar_shapes
                ):
                    valid = False
                    break
                # 猫不能出生在巢穴里——那是它进不去的地方。
                if self.nest is not None and self.nest.contains_point(
                    (float(point[0]), float(point[1])), margin
                ):
                    valid = False
                    break
            if not valid:
                continue

            self.data.qpos[self._root_x] = root[0]
            self.data.qpos[self._root_y] = root[1]
            self.data.qpos[self._root_yaw] = yaw
            self.data.qvel[self._root_vx] = 0.0
            self.data.qvel[self._root_vy] = 0.0
            for joint_id in self._body_joint_ids:
                self.data.qpos[self.model.jnt_qposadr[joint_id]] = 0.0
                self.data.qvel[self.model.jnt_dofadr[joint_id]] = 0.0
            mujoco.mj_forward(self.model, self.data)
            return True
        return False

    def _apple_desired_velocity(self, prey: np.ndarray, head: np.ndarray) -> np.ndarray:
        """apple 模式（不会逃的简单目标）的期望速度，仅用于冒烟测试。"""
        away = prey - head
        distance = float(np.linalg.norm(away))
        if distance < 2.0:
            if distance > 1e-8:
                direction = away / distance
            else:
                direction = np.array(
                    [math.cos(self._prey_heading), math.sin(self._prey_heading)]
                )
            return direction * self.config.prey_speed
        self._prey_heading += float(self.np_random.uniform(-0.35, 0.35))
        return (
            np.array([math.cos(self._prey_heading), math.sin(self._prey_heading)])
            * (0.5 * self.config.prey_speed)
        )

    def _bounded_mouse_velocity(self, action: np.ndarray) -> np.ndarray:
        try:
            values = np.asarray(action, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("mouse_action must be a finite array with shape (2,)") from exc
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("mouse_action must be a finite array with shape (2,)")
        speed = float(np.linalg.norm(values))
        cap = 1.05 * self._mouse_flee_speed
        return values * (cap / speed) if speed > cap else values.copy()

    def _update_prey(
        self,
        dt: float,
        mouse_action: np.ndarray | None = None,
        allow_capture: bool = True,
    ) -> bool:
        """推进老鼠一步并判定捕获。

        三种老鼠控制来源共用同一条路径：学习型老鼠提交的期望速度（`mouse_action`）、
        脚本状态机、apple 目标。位置一律由本方法积分（含撞墙滑移与巢穴门控）。
        """
        head = self._head_position()
        prey = self._prey_position()

        if mouse_action is not None:
            desired = self._bounded_mouse_velocity(mouse_action)
            # 学习型鼠的朝向取它的实际运动方向；视角判定与脚本鼠用同一个函数。
            if self.mouse is not None:
                self._mouse_sees_cat = self._cat_visible_from(prey, self._prey_heading)
                self._prey_view_heading = float(self._prey_heading)
        elif self.mouse is not None:
            # 鼠的对称视角：只有看得见猫（或刚才还看得见）才会警觉、逃跑。
            self._mouse_sees_cat = self._cat_visible_from(prey, self.mouse.heading)
            self._prey_view_heading = float(self.mouse.heading)
            self.mouse.step(
                dt, head, self.np_random, cat_visible=self._mouse_sees_cat
            )
            desired = self.mouse.velocity.copy()
        else:
            desired = self._apple_desired_velocity(prey, head)

        updated, actual = self._advance_prey(prey, desired, dt)
        self._prey_velocity = actual
        if self.mouse is not None:
            self.mouse.observe_motion(updated, actual)
            self.mouse.at_nest = self._prey_in_nest
            if self._expelled:
                self.mouse.on_expelled()
        # 朝向 = 实际运动方向（撞墙滑移后可能改变），学习型鼠的视角和观测都以它为准。
        if float(np.linalg.norm(actual)) > 1e-9:
            self._prey_heading = math.atan2(float(actual[1]), float(actual[0]))

        captured = bool(
            allow_capture
            and not self._prey_in_nest
            and float(np.linalg.norm(updated - head)) <= self.config.capture_distance
        )
        if captured:
            self._captures += 1
            if self.config.max_episode_steps == 0:
                # 不限时的旧口径：抓到后换一只继续。
                self._relocate_prey()
        mujoco.mj_forward(self.model, self.data)
        return captured

    def _advance_prey(
        self, position: np.ndarray, desired: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """积分老鼠的位置：分子步推进，每个子步做撞墙滑移与巢穴门控。

        老鼠是 mocap 刚体，物理引擎不会替它挡墙，所以碰撞必须在这一层做。
        每个子步的位移上限 3 cm（巢穴围墙只有 6 cm 厚），防止一步跨过薄墙。
        返回 (新位置, 实际速度)。
        """
        self._expelled = False
        speed = float(np.linalg.norm(desired))
        substeps = max(1, int(math.ceil(speed * dt / 0.03)))
        chunk = dt / substeps
        current = np.array(position, dtype=np.float64)
        velocity = np.array(desired, dtype=np.float64)
        for _ in range(substeps):
            current = current + velocity * chunk
            current, velocity = self._slide_along_obstacles(current, velocity)
            current, velocity = self._nest_gate(current, velocity, chunk)
        self._set_prey_position(current)
        actual = (current - np.asarray(position, dtype=np.float64)) / dt
        return current, actual

    def _slide_along_obstacles(
        self, position: np.ndarray, velocity: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """把老鼠推出地形障碍与外墙，并去掉指向墙内的速度分量（沿墙滑走）。"""
        radius = self.config.prey_radius
        for shape in self.obstacles:
            push = shape.pushout((float(position[0]), float(position[1])), radius)
            if push is None:
                continue
            position = position + np.asarray(push, dtype=np.float64)
            velocity = _remove_inward(velocity, push)
        limit = self._arena_prey_limit()
        for axis in range(2):
            if position[axis] < -limit or position[axis] > limit:
                position[axis] = float(np.clip(position[axis], -limit, limit))
                velocity[axis] = 0.0
        return position, velocity

    def _nest_gate(
        self, position: np.ndarray, velocity: np.ndarray, chunk: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """巢穴计时门控：巢内待满 T_in 强制离巢；离巢后 T_out 内禁止再进。"""
        nest = self.nest
        if nest is None:
            self._prey_in_nest = False
            return position, velocity
        inside = nest.contains_point((float(position[0]), float(position[1])), 0.0)
        if inside and self._nest_locked and self._nest_stay < self.config.nest_max_stay:
            # 冷却期里想钻回巢：停在边界上，去掉指向巢内的速度分量。
            # 注意：这一步仍然算「在巢外」，否则老鼠贴着边界挤，冷却计时会被反复清零。
            position = _project_outside(position, nest)
            outward = _outward_direction(position, nest)
            into = float(np.dot(velocity, outward))
            if into < 0.0:
                velocity = velocity - outward * into
            self._prey_in_nest = False
            self._nest_outside += chunk
            if self._nest_outside >= self.config.nest_min_outside:
                self._nest_locked = False
            return position, velocity
        if inside:
            self._nest_stay += chunk
            self._nest_outside = 0.0
            self._prey_in_nest = True
            if self._nest_stay < self.config.nest_max_stay:
                return position, velocity
            # 强制离巢：沿「从巢心指向老鼠」的方向把老鼠推出去。从哪一侧出来取决于
            # 它自己站在哪，猫无法提前蹲在出口守株待兔。
            outward = _outward_direction(position, nest)
            speed = max(float(np.linalg.norm(velocity)), self._mouse_flee_speed)
            velocity = outward * speed
            position = position + velocity * chunk
            self._expelled = True
            self._nest_locked = True
            return position, velocity

        self._prey_in_nest = False
        self._nest_outside += chunk
        self._nest_stay = 0.0
        if self._nest_locked and self._nest_outside >= self.config.nest_min_outside:
            self._nest_locked = False
        return position, velocity

    def _detect_collision(self) -> bool:
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in self._cat_geoms and g2 in self._obstacle_geoms) or (
                g2 in self._cat_geoms and g1 in self._obstacle_geoms
            ):
                return True
        return False

    def _collect_shapes(self, prefix: str) -> list[Shape]:
        """把 worldbody 下名为 `<prefix>*` 的静态几何体读成精确的平面形状。

        障碍都在 worldbody 下，`model.geom_pos` 即世界坐标；矩形读半边长与绕 z 轴的
        旋转角，圆柱读半径。细长的墙不再被放大成外接圆。
        """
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
        """巢穴的内部区域（不含围墙）：圆形按半径、方形按半边长。"""
        if self.config.prey_type != "mouse":
            return None
        if self.config.nest_shape == "circle":
            return Shape.circle(
                self.config.mouse_nest_center, self.config.mouse_nest_radius
            )
        return Shape.box(self.config.mouse_nest_center, self.config.mouse_nest_half_size)

    def _ray_clearance(
        self, origin: np.ndarray, angle: float
    ) -> tuple[float, float]:
        """沿 angle 方向返回 (到墙距离, 到最近障碍净空)，单位米，上限 4 米。

        墙按轴对齐边界解析求交；地形障碍与巢穴围墙按精确形状求交；
        起点已在障碍内时净空记 0。
        """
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
            self._radar_shapes,
            (float(origin[0]), float(origin[1])),
            direction,
            _PROBE_RANGE,
        )
        return wall, obstacle

    def _prey_visible_from(self, head: np.ndarray, yaw: float) -> bool:
        """老鼠是否在猫的扇形视野内：视距内、张角内、且视线不被地形掩体挡住。

        巢穴围墙只挡移动不挡视线（墙高 60 cm，猫抬头能看见巢里的老鼠）。
        """
        prey = self._prey_position()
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

    def _cat_visible_from(self, mouse: np.ndarray, heading: float) -> bool:
        """鼠能不能看见猫头：视距内、张角内、视线不被地形掩体挡住（与猫同一套机制）。

        鼠的朝向取它当前的运动方向；正后方是盲区，所以猫绕到背后时鼠不会提前逃跑。
        """
        head = self._head_position()
        delta = head - mouse
        distance = float(np.linalg.norm(delta))
        if distance > self.config.mouse_view_range:
            return False
        if distance > 1e-9:
            bearing = math.atan2(float(delta[1]), float(delta[0])) - heading
            bearing = (bearing + math.pi) % (2.0 * math.pi) - math.pi
            if abs(bearing) > self.config.half_mouse_fov:
                return False
        return not segment_blocked(
            self.obstacles,
            (float(mouse[0]), float(mouse[1])),
            (float(head[0]), float(head[1])),
        )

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
        # 每局采样的猫速（未配置域随机化时等于 max_speed）。
        target_speed = speed * self._cat_speed
        target_turn = turn * self.config.max_turn_rate
        yaw = float(self.data.qpos[self._root_yaw])

        self._set_control(self._drive_x, target_speed * math.cos(yaw))
        self._set_control(self._drive_y, target_speed * math.sin(yaw))
        self._set_control(self._steer, target_turn)

        if self.config.body_model == "cat":
            return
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
        # 扇形视角：老鼠不在视野内时，位置与速度一律给 0（归一化后是 0.5）。
        # 不提供「最后已知位置」——那需要一个记忆实体。
        self._prey_visible = self._prey_visible_from(head, yaw)
        prey_delta = (self._prey_position() - head) if self._prey_visible else np.zeros(2)
        prey_velocity = self._prey_velocity if self._prey_visible else np.zeros(2)
        # 速度尺度取配置里的上限（不随每局采样变化），保证观测口径稳定。
        prey_vel_scale = max(self.config.prey_speed, self.config.mouse_flee_speed)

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
                self._normalize_signed(float(prey_velocity[0]), prey_vel_scale),
                self._normalize_signed(float(prey_velocity[1]), prey_vel_scale),
                self._normalize_signed(float(self._last_action[0]), 1.0),
                float(self._last_action[1]),
            ]
        )

        # 几何净空追加在末尾，不打乱既有索引（evolve / oracle 依赖前段布局）。
        for offset in _PROBE_OFFSETS:
            wall, obstacle = self._ray_clearance(head, yaw + offset)
            values.append(float(np.clip(wall / _PROBE_RANGE, 0.0, 1.0)))
            values.append(float(np.clip(obstacle / _PROBE_RANGE, 0.0, 1.0)))

        # 可见标志位追加在最末尾：看见老鼠 = 1，看不见 = 0。
        values.append(1.0 if self._prey_visible else 0.0)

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
            "prey_visible": bool(self._prey_visible),
            "mouse_sees_cat": bool(self._mouse_sees_cat),
            "prey_in_nest": bool(self._prey_in_nest),
            "nest_stay_time": float(self._nest_stay),
            "nest_cooldown_remaining": self._nest_cooldown(),
            "phase": self._phase,
            "outcome": self._outcome,
            "episode_step_limit": int(self.config.max_episode_steps),
            "prep_steps": int(self._prep_steps),
            "cat_speed": float(self._cat_speed),
            "mouse_speed": float(self._mouse_flee_speed),
        }

    def _nest_cooldown(self) -> float:
        return float(
            max(0.0, self.config.nest_min_outside - self._nest_outside)
            if self._nest_locked
            else 0.0
        )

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
        # 此刻用于「鼠视角」判定的朝向：脚本鼠 = 状态机朝向，学习型鼠 = 实际运动方向。
        # 只给演示界面画视野扇形用，不参与动力学。
        self._prey_view_heading = 0.0
        limit = self.config.max_episode_steps
        self._prep_steps = (
            int(round(limit * self.config.prep_fraction)) if limit > 0 else 0
        )
        self._outcome = None
        self._phase = "prep" if self._prep_steps > 0 else "hunt"
        self._sample_speeds()
        # 巢穴计时器归零；outside 先给满，表示开局不受冷却限制。
        self._nest_stay = 0.0
        self._nest_outside = float(self.config.nest_min_outside)
        self._nest_locked = False
        self._expelled = False
        self._prey_in_nest = False
        self._prey_visible = False
        self._mouse_sees_cat = False
        if randomize_spawn:
            self._spawn_randomized = self._randomize_spawn()
        self._relocate_prey()
        mujoco.mj_forward(self.model, self.data)
        self._head_path.clear()
        if self.config.body_model == "chain":
            self._head_path.append(self._head_position())
        return self._get_observation(), self._get_info()

    def step(
        self, action: np.ndarray, mouse_action: np.ndarray | None = None
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """推进一步。

        `mouse_action` 是可选的老鼠期望速度（世界系，米/秒）：给了就用它驱动老鼠
        （供学习型老鼠使用），不给则用内置的脚本状态机。
        """
        if self._episode_done:
            raise RuntimeError("episode is done; call reset() before step()")
        try:
            values = np.asarray(action, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("action must be a finite array with shape (2,)") from exc
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("action must be a finite array with shape (2,)")
        clipped = np.clip(values, self.action_space.low, self.action_space.high)

        previous_distance = float(
            np.linalg.norm(self._prey_position() - self._head_position())
        )

        self._steps += 1
        # 准备阶段：猫被冻结（动作不执行），老鼠可以先跑开；这一段不计奖励。
        in_prep = self._steps <= self._prep_steps
        self._phase = "prep" if in_prep else "hunt"
        self._apply_action(
            np.zeros(2, dtype=np.float32) if in_prep else clipped.astype(np.float32)
        )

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
        captured = self._update_prey(dt, mouse_action, allow_capture=not in_prep)
        if captured:
            self._capture_steps.append(self._steps - self._last_capture_step)
            self._last_capture_step = self._steps

        # 回合制的二值奖励：追捕阶段抓到 +1；到时限还没抓到 -1；准备阶段恒为 0。
        # progress_shaping 默认 0；需要稠密信号时可调回（只在追捕阶段生效）。
        limit = self.config.max_episode_steps
        timed_out = bool(limit > 0 and self._steps >= limit and not captured)
        reward = 0.0
        if not in_prep:
            if captured:
                reward += self.config.win_reward
            elif timed_out:
                reward -= self.config.win_reward
            elif self.config.progress_shaping > 0.0:
                new_distance = float(
                    np.linalg.norm(self._prey_position() - self._head_position())
                )
                reward += self.config.progress_shaping * (
                    previous_distance - new_distance
                )

        # 抓到或到时限都是回合的自然结束（terminated）。只有把 max_episode_steps
        # 设为 0 时才回到旧的不限时口径：一局不会自己结束，也不会被截断。
        terminated = bool(captured or timed_out)
        self._episode_done = terminated
        self._outcome = "cat" if captured else ("mouse" if timed_out else None)
        return (
            self._get_observation(),
            float(reward),
            terminated,
            False,
            self._get_info(),
        )

    def close(self) -> None:
        pass
