"""Reproducible scripted mouse movement for the Snake3D environment."""

from __future__ import annotations

from enum import Enum
import math
from typing import Sequence

import numpy as np

from .config import Snake3DConfig


class MouseState(str, Enum):
    WANDER = "wander"
    ALERT = "alert"
    FLEE = "flee"
    RETURN = "return"
    REST = "rest"


class ScriptedMouse:
    def __init__(self, config: Snake3DConfig):
        if not isinstance(config, Snake3DConfig):
            raise ValueError("config must be a Snake3DConfig")
        if config.prey_type != "mouse":
            raise ValueError("ScriptedMouse requires prey_type='mouse'")
        self.config = config
        self.position = np.zeros(2, dtype=np.float64)
        self.velocity = np.zeros(2, dtype=np.float64)
        self.heading = 0.0
        self.state = MouseState.WANDER
        self.rest_remaining = 0.0
        self.alert_remaining = 0.0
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
        self.at_nest = False

    def _turn_towards(self, target: float, max_turn: float) -> None:
        difference = (target - self.heading + math.pi) % (2.0 * math.pi) - math.pi
        self.heading += float(np.clip(difference, -max_turn, max_turn))
        self.heading = (self.heading + math.pi) % (2.0 * math.pi) - math.pi

    def _move_at_speed(self, speed: float) -> None:
        self.velocity = speed * np.array(
            [math.cos(self.heading), math.sin(self.heading)], dtype=np.float64
        )

    def _enter_rest(self) -> None:
        self.state = MouseState.REST
        self.velocity = np.zeros(2, dtype=np.float64)
        self.rest_remaining = self.config.mouse_rest_duration
        self.alert_remaining = 0.0
        self.at_nest = True

    def step(
        self, dt: float, snake_head: np.ndarray, rng: np.random.Generator
    ) -> None:
        try:
            dt_value = float(dt)
        except (TypeError, ValueError) as exc:
            raise ValueError("dt must be a finite positive number") from exc
        if not math.isfinite(dt_value) or dt_value <= 0:
            raise ValueError("dt must be a finite positive number")
        try:
            head = np.asarray(snake_head, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("snake_head must be a finite array with shape (2,)") from exc
        if head.shape != (2,) or not np.all(np.isfinite(head)):
            raise ValueError("snake_head must be a finite array with shape (2,)")

        if self.state == MouseState.REST:
            self.velocity = np.zeros(2, dtype=np.float64)
            self.rest_remaining = max(0.0, self.rest_remaining - dt_value)
            self.at_nest = True
            if self.rest_remaining > 0.0:
                return
            self.state = MouseState.WANDER
            self.at_nest = False

        offset = self.position - head
        snake_distance = float(np.linalg.norm(offset))
        max_turn = self.config.mouse_turn_rate * dt_value

        if (
            self.state == MouseState.WANDER
            and snake_distance <= self.config.mouse_alert_distance
        ):
            self.state = MouseState.ALERT
            self.alert_remaining = self.config.mouse_reaction_time

        if self.state == MouseState.ALERT:
            if snake_distance > self.config.mouse_alert_distance:
                self.state = MouseState.WANDER
                self.alert_remaining = 0.0
            else:
                self.alert_remaining = max(0.0, self.alert_remaining - dt_value)
                if self.alert_remaining == 0.0:
                    self.state = MouseState.FLEE

        if (
            self.state == MouseState.FLEE
            and snake_distance > 1.5 * self.config.mouse_alert_distance
        ):
            self.state = MouseState.RETURN
            self.alert_remaining = 0.0

        nest = np.asarray(self.config.mouse_nest_center, dtype=np.float64)
        if (
            self.state == MouseState.RETURN
            and float(np.linalg.norm(self.position - nest)) <= self.config.mouse_nest_radius
        ):
            self._enter_rest()
            return

        if self.state == MouseState.WANDER:
            self.heading += float(rng.uniform(-max_turn, max_turn))
            self._move_at_speed(self.config.mouse_wander_speed)
        elif self.state == MouseState.ALERT:
            self.velocity = np.zeros(2, dtype=np.float64)
        elif self.state == MouseState.FLEE:
            if snake_distance > 1e-8:
                self._turn_towards(math.atan2(offset[1], offset[0]), max_turn)
            self._move_at_speed(self.config.mouse_flee_speed)
        elif self.state == MouseState.RETURN:
            to_nest = nest - self.position
            self._turn_towards(math.atan2(to_nest[1], to_nest[0]), max_turn)
            self._move_at_speed(self.config.mouse_wander_speed)

        updated = self.position + self.velocity * dt_value
        limit = max(self.config.arena_half_size - self.config.prey_radius, 0.0)
        for axis in range(2):
            if updated[axis] < -limit or updated[axis] > limit:
                updated[axis] = np.clip(updated[axis], -limit, limit)
                self.velocity[axis] *= -1.0
        self.position = updated
        if float(np.linalg.norm(self.velocity)) > 0.0:
            self.heading = math.atan2(self.velocity[1], self.velocity[0])

        if (
            self.state == MouseState.RETURN
            and float(np.linalg.norm(self.position - nest)) <= self.config.mouse_nest_radius
        ):
            self._enter_rest()
        else:
            self.at_nest = self.state == MouseState.REST