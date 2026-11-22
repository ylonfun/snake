"""Configuration and shared names for the Snake3D environment."""

from dataclasses import dataclass
import math


HEAD_CAMERA_NAME = "head_camera"
PREY_BODY_NAME = "prey"

STAGES: dict[str, dict[str, bool]] = {
    # stage0 = 无障碍的纯追捕训练场；full = 带静态障碍物的完整场地。
    # 危险区 / 奖励区 / 休息区与生理系统已于 2026-11-22 移除。
    "stage0": {"enable_obstacles": False},
    "full": {},
}


def stage_overrides(stage: str) -> dict[str, bool]:
    try:
        return STAGES[stage].copy()
    except KeyError as exc:
        raise ValueError(f"unknown stage: {stage!r}") from exc


@dataclass(frozen=True)
class Snake3DConfig:
    n_segments: int = 8
    arena_half_size: float = 8.0
    timestep: float = 0.02
    frame_skip: int = 5
    # 0 = 不限时长：环境本身不会因为步数把回合截断（只有评测/训练脚本
    # 为了能算出指标才显式给一个测量窗口）。
    max_episode_steps: int = 0
    segment_length: float = 0.42
    segment_radius: float = 0.12
    # 头部参考轨迹的滑动平均窗口（Follow-the-Leader 里的参考路径低通）。
    # 3 = 三点平均：首次捕获不变、碰撞 -28%；0/1/2 = 不平滑。
    spine_smoothing: int = 3
    max_turn_rate: float = 1.8
    # MuJoCo 速度伺服后头部实际速度约为 max_speed 的 0.75 倍；
    # 必须明显快于老鼠的逃跑速度(0.70)，追捕才是可达的。
    max_speed: float = 1.8
    prey_radius: float = 0.22
    # 蛇头半径 0.12 + 猎物半径 0.22 = 0.34，留一点接触判定余量。
    capture_distance: float = 0.45
    prey_speed: float = 0.45
    enable_obstacles: bool = True
    # 靠近猎物给稠密正信号，配合每步时间惩罚，目标就是「尽快抓到」。
    progress_shaping: float = 0.2
    prey_type: str = "mouse"
    mouse_nest_center: tuple[float, float] = (6.0, -6.0)
    mouse_nest_radius: float = 0.8
    mouse_wander_speed: float = 0.35
    mouse_flee_speed: float = 0.70
    # 原来 4.0 比初始距离还大，老鼠一开局就永久 FLEE，追捕不可达。
    # 收到 3.0：蛇先有接近窗口，进入警戒后老鼠仍会逃、回巢、休息。
    mouse_alert_distance: float = 3.0
    mouse_turn_rate: float = 2.0
    mouse_reaction_time: float = 0.2
    mouse_rest_duration: float = 3.0

    def __post_init__(self) -> None:
        if self.n_segments < 4:
            raise ValueError("n_segments must be at least 4")
        if self.frame_skip < 1:
            raise ValueError("frame_skip must be at least 1")
        if self.prey_type not in ("apple", "mouse"):
            raise ValueError("prey_type must be 'apple' or 'mouse'")

        positive_fields = (
            "arena_half_size",
            "timestep",
            "segment_length",
            "segment_radius",
            "max_turn_rate",
            "max_speed",
            "prey_radius",
            "capture_distance",
            "prey_speed",
            "mouse_nest_radius",
            "mouse_wander_speed",
            "mouse_flee_speed",
            "mouse_alert_distance",
            "mouse_turn_rate",
            "mouse_rest_duration",
        )
        for name in positive_fields:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")

        if not math.isfinite(self.mouse_reaction_time) or self.mouse_reaction_time < 0:
            raise ValueError("mouse_reaction_time must be a finite non-negative number")
        if self.max_episode_steps < 0:
            raise ValueError("max_episode_steps must be non-negative (0 = unlimited)")
        if self.spine_smoothing < 0:
            raise ValueError("spine_smoothing must be non-negative")
        try:
            valid_nest_center = len(self.mouse_nest_center) == 2 and all(
                math.isfinite(value) for value in self.mouse_nest_center
            )
        except (TypeError, ValueError):
            valid_nest_center = False
        if not valid_nest_center:
            raise ValueError("mouse_nest_center must contain two finite numbers")


def observation_dim(config: Snake3DConfig) -> int:
    """头部 6 + 身体关节 2(n-1) + 猎物相对位置/速度 4 + 上一步动作 2
    + 几何净空 6（前/左/右三个方向 × 墙距/障碍净空）。

    移除了 health / energy / fatigue(3)、区域 one-hot(4) 与 rest 动作(1)；
    几何净空是 2026-11-22 新增，用于让策略「看得见」墙与静态障碍。
    """
    return 2 * config.n_segments + 16