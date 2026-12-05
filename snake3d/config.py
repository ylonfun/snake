"""Configuration and shared names for the 3D cat-and-mouse environment.

尺寸一律用「米」存储，注释里同时给出厘米和日常参照物，方便直观判断：

- 猫身宽 24 cm ≈ 篮球直径；
- 老鼠直径 16 cm ≈ 大屏手机长度；
- 鼠道缝宽 22 cm ≈ A4 纸短边（21 cm），老鼠能钻、猫钻不进去；
- 猫门宽 80 cm ≈ 一张课桌的宽度，猫能通过。

角色是「猫抓老鼠」：默认猫是单体紧凑模型，显式 chain 模式保留多节机器人
（Follow-the-Leader 路径跟随）；老鼠是会逃跑的小型运动学刚体，巢穴是猫进不去的
圆形或方形围墙。
"""

from __future__ import annotations

from dataclasses import dataclass
import math


HEAD_CAMERA_NAME = "head_camera"
PREY_BODY_NAME = "prey"

# 场地预设：stage0 = 无障碍的纯追捕训练场；full = 带鼠道与掩体的完整场地。
STAGES: dict[str, dict[str, object]] = {
    "stage0": {"enable_obstacles": False},
    "full": {},
}

# 两种身体模型的默认节长（米）。
DEFAULT_CAT_SEGMENT_LENGTH = 0.70
DEFAULT_CHAIN_SEGMENT_LENGTH = 0.42


def stage_overrides(stage: str) -> dict[str, object]:
    key = stage.lower()
    if key not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {sorted(STAGES)}")
    return dict(STAGES[key])


@dataclass(frozen=True)
class CatMouseConfig:
    """3D 猫抓老鼠环境的全部可调参数（冻结数据类，保证一次实验内不可变）。"""

    # ---------- 猫：默认单体紧凑模型，可显式切换历史链式模型 ----------
    body_model: str = "cat"
    n_segments: int = 1
    arena_half_size: float = 8.0  # 场地 16 m × 16 m（1600 cm 见方）
    timestep: float = 0.02  # 物理子步 0.02 s
    frame_skip: int = 5  # 每个环境步走 5 个子步 → 0.1 s/步
    # 节长（米）。None = 按身体模型取默认：紧凑猫 0.70 m（躯干 70 cm），
    # 链式 0.42 m（2026-11-22 ~ 11-24 的旧几何，保证 chain 兼容模式跑的就是旧身体）。
    # 两种身体共用这一个字段，所以要显式切换链式时不必再手动补节长。
    segment_length: float | None = None
    segment_radius: float = 0.12  # 节半径 12 cm → 猫身宽 24 cm ≈ 篮球直径
    spine_smoothing: int = 3
    max_turn_rate: float = 1.8
    max_speed: float = 1.8  # 猫的速度上限 1.8 m/s
    # 域随机化区间（米/秒）：给定后每局 reset 在区间内采样猫的速度上限，
    # 让策略学会「对速度不敏感」而不是背死某一组速度。None = 固定用 max_speed。
    cat_speed_range: tuple[float, float] | None = None

    # ---------- 回合规则 ----------
    max_episode_steps: int = 240  # 回合长度（步）；0 = 不限时（旧行为）
    prep_fraction: float = 0.4  # 准备阶段占比：猫被冻结、零奖励，老鼠可以先跑开
    win_reward: float = 1.0  # 回合内抓到老鼠 +1；时限到了没抓到 -1
    progress_shaping: float = 0.0  # 靠近老鼠的塑形奖励；回合制默认 0（二值稀疏奖励）

    # ---------- 猎物 / 老鼠 ----------
    prey_radius: float = 0.08  # 老鼠半径 8 cm → 直径 16 cm ≈ 大屏手机长度
    capture_distance: float = 0.22  # 猫头半径 12 + 老鼠半径 8 + 余量 2 = 22 cm
    prey_speed: float = 0.45  # 仅 apple 模式（不会逃的简单目标）
    prey_type: str = "mouse"  # "mouse" 会逃；"apple" 静止目标，仅用于冒烟测试
    # 域随机化区间：老鼠逃跑速度的采样范围，漫游速度按同一比例缩放。
    mouse_speed_range: tuple[float, float] | None = None
    mouse_wander_speed: float = 0.35
    mouse_flee_speed: float = 0.70
    mouse_alert_distance: float = 3.0
    mouse_turn_rate: float = 2.0
    mouse_reaction_time: float = 0.2
    mouse_rest_duration: float = 3.0

    # ---------- 巢穴：猫禁止进入，老鼠可从任意方向进出 ----------
    nest_shape: str = "circle"  # "circle" 圆形 | "box" 方形/长方形
    mouse_nest_center: tuple[float, float] = (6.0, -6.0)
    mouse_nest_radius: float = 0.8  # 圆形巢穴半径 80 cm（内部可用直径 1.6 m）
    mouse_nest_half_size: tuple[float, float] = (1.2, 0.8)  # 方形巢穴的半宽/半高（米）
    nest_wall_thickness: float = 0.06  # 围墙厚 6 cm
    nest_wall_height: float = 0.6  # 围墙高 60 cm，猫跨不过去
    nest_max_stay: float = 5.0  # 巢内最长停留 5 秒，到点强制离巢
    nest_min_outside: float = 5.0  # 离巢后必须在外面待满 5 秒才允许再进

    # ---------- 视角：猫看不见身后和墙后的老鼠 ----------
    fov_deg: float = 120.0  # 水平视野张角（左右各 60°）
    view_range: float = 8.0  # 视距 8 m（场地宽 16 m 的一半）

    # ---------- 鼠的对称视角（同一套机制：张角 + 视距 + 遮挡） ----------
    # 替代原来「3 米内无条件警觉」的全向感知：猫从背后靠近时老鼠不会提前逃跑。
    mouse_fov_deg: float = 270.0  # 比猫宽（啮齿类近全景视觉），但正后方仍是盲区
    mouse_view_range: float = 6.0  # 视距比猫短
    mouse_threat_memory: float = 2.0  # 猫跑出视野后，鼠继续朝原方向逃多久（秒）

    # ---------- 场地与地图 ----------
    enable_obstacles: bool = True
    map_name: str = "catmouse_v1"  # 见 model.MAPS：含鼠道、猫门与掩体

    def __post_init__(self) -> None:
        if self.body_model not in ("cat", "chain"):
            raise ValueError("body_model must be 'cat' or 'chain'")
        if self.body_model == "cat" and self.n_segments != 1:
            raise ValueError("cat body_model requires n_segments == 1")
        if self.body_model == "chain" and self.n_segments < 4:
            raise ValueError("chain body_model requires n_segments >= 4")
        if self.segment_length is None:
            # 冻结数据类：只在构造时把「未指定」解析成该身体模型的默认节长。
            object.__setattr__(
                self,
                "segment_length",
                DEFAULT_CHAIN_SEGMENT_LENGTH if self.body_model == "chain" else DEFAULT_CAT_SEGMENT_LENGTH,
            )
        if self.frame_skip < 1:
            raise ValueError("frame_skip must be at least 1")
        if self.timestep <= 0.0:
            raise ValueError("timestep must be positive")
        if self.prey_type not in ("apple", "mouse"):
            raise ValueError("prey_type must be 'apple' or 'mouse'")
        if self.nest_shape not in ("circle", "box"):
            raise ValueError("nest_shape must be 'circle' or 'box'")
        if self.max_episode_steps < 0:
            raise ValueError("max_episode_steps must be >= 0 (0 means unlimited)")
        if not 0.0 <= self.prep_fraction < 1.0:
            raise ValueError("prep_fraction must lie in [0, 1)")
        if not 0.0 < self.fov_deg <= 360.0:
            raise ValueError("fov_deg must lie in (0, 360]")
        if not 0.0 < self.mouse_fov_deg <= 360.0:
            raise ValueError("mouse_fov_deg must lie in (0, 360]")
        reach_x, reach_y = self.nest_reach
        if (abs(self.mouse_nest_center[0]) + reach_x > self.arena_half_size
                or abs(self.mouse_nest_center[1]) + reach_y > self.arena_half_size):
            raise ValueError("nest (including its wall) must lie inside the arena")
        positive = (
            "arena_half_size", "segment_length", "segment_radius", "max_turn_rate",
            "max_speed", "win_reward", "prey_radius", "capture_distance", "prey_speed",
            "mouse_wander_speed", "mouse_flee_speed", "mouse_alert_distance",
            "mouse_turn_rate", "mouse_reaction_time", "mouse_rest_duration",
            "mouse_nest_radius", "nest_wall_thickness", "nest_wall_height",
            "nest_max_stay", "nest_min_outside", "view_range",
            "mouse_view_range", "mouse_threat_memory",
        )
        for name in positive:
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.mouse_nest_half_size[0] <= 0.0 or self.mouse_nest_half_size[1] <= 0.0:
            raise ValueError("mouse_nest_half_size must be positive")
        self._validate_speed_range(self.cat_speed_range, self.max_speed, "cat_speed_range")
        self._validate_speed_range(
            self.mouse_speed_range, self.mouse_flee_speed, "mouse_speed_range"
        )
        # 猫必须比老鼠快，而且**每一局**都要更快：拿猫速度的下界与鼠速度的上界比。
        # 两个区间都不给时，下界 / 上界就是各自的固定速度；域随机化不可能采样出
        # 「猫比鼠慢」的一局。
        if self.prey_type == "mouse":
            cat_low = self.cat_speed_range[0] if self.cat_speed_range else self.max_speed
            mouse_high = (
                self.mouse_speed_range[1]
                if self.mouse_speed_range
                else self.mouse_flee_speed
            )
            if cat_low <= mouse_high:
                raise ValueError(
                    "the cat must be faster than the mouse in every episode: "
                    "max_speed / cat_speed_range must lie entirely above "
                    "mouse_flee_speed / mouse_speed_range"
                )

    @staticmethod
    def _validate_speed_range(
        interval: tuple[float, float] | None, upper: float, name: str
    ) -> None:
        if interval is None:
            return
        low, high = (float(value) for value in interval)
        if not 0.0 < low <= high <= upper + 1e-9:
            raise ValueError(f"{name} must satisfy 0 < low <= high <= {upper:g}")

    @property
    def dt(self) -> float:
        return self.timestep * self.frame_skip

    @property
    def head_offset(self) -> float:
        """猫头（捕获判定、视野、雷达的原点）到身体根节点的距离（米，沿朝向前方）。

        链式模型的根节点就是头节中心，偏移 0；紧凑猫的根节点在身体正中，
        「头」在前半球的中心 = 半个身长。没有这个偏移时，捕获判定的原点落在
        身体正中，鼻尖已经碰到老鼠（相距 0.22 m）却不算抓到。
        """
        return 0.5 * float(self.segment_length) if self.body_model == "cat" else 0.0

    @property
    def half_fov(self) -> float:
        """视野半张角（弧度）。"""
        return math.radians(self.fov_deg) * 0.5

    @property
    def half_mouse_fov(self) -> float:
        """鼠的视野半张角（弧度）。"""
        return math.radians(self.mouse_fov_deg) * 0.5

    @property
    def nest_reach(self) -> tuple[float, float]:
        """巢穴区域连围墙在外侧占用的半宽/半高（米）。"""
        if self.nest_shape == "circle":
            reach = self.mouse_nest_radius + self.nest_wall_thickness
            return (reach, reach)
        return (
            self.mouse_nest_half_size[0] + self.nest_wall_thickness,
            self.mouse_nest_half_size[1] + self.nest_wall_thickness,
        )


def observation_dim(config: CatMouseConfig) -> int:
    """策略观测的维度：头 6 + 关节 2(n-1) + 猎物 4 + 上步动作 2 + 几何净空 6
    + 猎物可见标志 1。可见标志追加在末尾，不打乱既有索引。"""
    return 2 * config.n_segments + 17
