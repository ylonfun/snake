"""Reproducible scripted mouse movement for the CatMouse3D environment.

脚本老鼠是一个「固定对手基线」：状态机只决定想往哪走、走多快（期望速度），
**位置积分、撞墙滑移、巢穴计时门控全部由环境统一完成**。
这样它与将来的学习型老鼠共用同一个接口——都只向环境提交期望速度。
"""

from __future__ import annotations

from enum import Enum
import math
from typing import Sequence

import numpy as np

from .config import CatMouseConfig


class MouseState(str, Enum):
    WANDER = "wander"
    ALERT = "alert"
    FLEE = "flee"
    RETURN = "return"
    REST = "rest"


class ScriptedMouse:
    def __init__(self, config: CatMouseConfig):
        if not isinstance(config, CatMouseConfig):
            raise ValueError("config must be a CatMouseConfig")
        if config.prey_type != "mouse":
            raise ValueError("ScriptedMouse requires prey_type='mouse'")
        self.config = config
        # 速度倍率：环境做速度域随机化时每局设置，漫游与逃跑速度同比例缩放。
        self.speed_scale = 1.0
        self.position = np.zeros(2, dtype=np.float64)
        self.velocity = np.zeros(2, dtype=np.float64)
        self.heading = 0.0
        self.state = MouseState.WANDER
        self.rest_remaining = 0.0
        self.alert_remaining = 0.0
        # 「还看得见猫」的记忆余量：猫跑出视野后继续逃这么久（秒）。
        self.flee_remaining = 0.0
        # 是否在巢穴内；由环境在每步积分后写回（环境是位置的权威）。
        self.at_nest = False

    def reset(self, position: Sequence[float], heading: float) -> None:
        try:
            values = np.asarray(position, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("position must be a finite sequence with shape (2,)") from exc
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("position must be a finite sequence with shape (2,)")
        if not math.isfinite(heading):
            raise ValueError("heading must be finite")

        self.position = values.copy()
        self.velocity = np.zeros(2, dtype=np.float64)
        self.heading = float(heading)
        self.state = MouseState.WANDER
        self.rest_remaining = 0.0
        self.alert_remaining = 0.0
        self.flee_remaining = 0.0
        self.at_nest = False

    def _turn_towards(self, target: float, max_turn: float) -> None:
        difference = (target - self.heading + math.pi) % (2.0 * math.pi) - math.pi
        self.heading += float(np.clip(difference, -max_turn, max_turn))
        self.heading = (self.heading + math.pi) % (2.0 * math.pi) - math.pi

    def _move_at_speed(self, speed: float) -> None:
        scale = speed * self.speed_scale
        self.velocity = scale * np.array(
            [math.cos(self.heading), math.sin(self.heading)], dtype=np.float64
        )

    def _enter_rest(self) -> None:
        self.state = MouseState.REST
        self.velocity = np.zeros(2, dtype=np.float64)
        self.rest_remaining = self.config.mouse_rest_duration
        self.alert_remaining = 0.0

    def on_expelled(self) -> None:
        """被巢穴计时器强制赶出后调用：结束休息，恢复漫游。"""
        self.state = MouseState.WANDER
        self.rest_remaining = 0.0
        self.alert_remaining = 0.0
        self.flee_remaining = 0.0

    def observe_motion(self, position: np.ndarray, velocity: np.ndarray) -> None:
        """环境积分完一步后写回实际位置与速度（撞墙滑移后方向可能改变）。"""
        self.position = np.asarray(position, dtype=np.float64).copy()
        speed = float(np.linalg.norm(velocity))
        if speed > 1e-9:
            self.heading = math.atan2(float(velocity[1]), float(velocity[0]))

    def step(
        self,
        dt: float,
        cat_head: np.ndarray,
        rng: np.random.Generator,
        cat_visible: bool = True,
    ) -> None:
        """推进状态机，更新 ``self.velocity``（期望速度，米/秒）。不移动位置。

        `cat_visible`：这一步鼠能不能看见猫（由环境按鼠的扇形视角判定）。
        鼠不是全知的——看不见猫就不会警觉；逃跑中丢了视线，会凭记忆再逃
        `mouse_threat_memory` 秒，然后才转为回巢。
        """
        try:
            dt_value = float(dt)
        except (TypeError, ValueError) as exc:
            raise ValueError("dt must be a finite positive number") from exc
        if not math.isfinite(dt_value) or dt_value <= 0.0:
            raise ValueError("dt must be a finite positive number")
        try:
            head = np.asarray(cat_head, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("cat_head must be a finite array with shape (2,)") from exc
        if head.shape != (2,) or not np.all(np.isfinite(head)):
            raise ValueError("cat_head must be a finite array with shape (2,)")

        if self.state == MouseState.REST:
            self.velocity = np.zeros(2, dtype=np.float64)
            self.rest_remaining = max(0.0, self.rest_remaining - dt_value)
            if self.rest_remaining > 0.0:
                return
            self.state = MouseState.WANDER

        offset = self.position - head
        cat_distance = float(np.linalg.norm(offset))
        max_turn = self.config.mouse_turn_rate * dt_value
        alert_distance = self.config.mouse_alert_distance

        if (
            self.state == MouseState.WANDER
            and cat_visible
            and cat_distance <= alert_distance
        ):
            self.state = MouseState.ALERT
            self.alert_remaining = self.config.mouse_reaction_time
            self.flee_remaining = self.config.mouse_threat_memory

        if self.state == MouseState.ALERT:
            if not cat_visible or cat_distance > alert_distance:
                # 没看住猫：解除警觉，继续做手头的事。
                self.state = MouseState.WANDER
                self.alert_remaining = 0.0
            else:
                self.alert_remaining = max(0.0, self.alert_remaining - dt_value)
                if self.alert_remaining == 0.0:
                    self.state = MouseState.FLEE

        if self.state == MouseState.FLEE:
            if cat_visible:
                # 看得见猫：刷新记忆；猫已经跑远就不再逃了。
                self.flee_remaining = self.config.mouse_threat_memory
                if cat_distance > 1.5 * alert_distance:
                    self.state = MouseState.RETURN
            else:
                # 丢了视线（多半是背对着猫逃）：凭记忆继续逃，超时才作罢。
                self.flee_remaining = max(0.0, self.flee_remaining - dt_value)
                if self.flee_remaining == 0.0:
                    self.state = MouseState.RETURN

        nest = np.asarray(self.config.mouse_nest_center, dtype=np.float64)
        if self.state == MouseState.RETURN and self.at_nest:
            # 是否「到了巢」以环境的几何判定为准（圆形按距离、方形按区间）。
            self._enter_rest()
            return

        if self.state == MouseState.WANDER:
            self.heading += float(rng.uniform(-max_turn, max_turn))
            self._move_at_speed(self.config.mouse_wander_speed)
        elif self.state == MouseState.ALERT:
            self.velocity = np.zeros(2, dtype=np.float64)
        elif self.state == MouseState.FLEE:
            # 看得见猫就背对着它逃；看不见就保持原来的方向继续跑。
            if cat_visible and cat_distance > 1e-8:
                away = math.atan2(offset[1], offset[0])
                self._turn_towards(away, max_turn)
                off_by = abs((away - self.heading + math.pi) % (2.0 * math.pi) - math.pi)
                if off_by > math.pi / 2.0:
                    # 还没掉过头来：先原地转身。否则会一边转一边朝猫的方向跑
                    # （鼠只在看得见猫时才警觉，所以逃跑几乎总是从「面对猫」开始）。
                    self.velocity = np.zeros(2, dtype=np.float64)
                    return
            self._move_at_speed(self.config.mouse_flee_speed)
        elif self.state == MouseState.RETURN:
            to_nest = nest - self.position
            self._turn_towards(math.atan2(to_nest[1], to_nest[0]), max_turn)
            self._move_at_speed(self.config.mouse_wander_speed)
