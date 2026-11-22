"""Device-independent gesture input contracts and control commands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np


@dataclass
class InteractionCommand:
    kind: Literal["pick", "touch", "poke"]
    origin: tuple[float, float, float]
    direction: tuple[float, float, float]
    confidence: float = 1.0


@dataclass
class ControlCommand:
    turn: float = 0.0
    speed: float = 0.0
    reset: bool = False
    toggle_camera: bool = False
    quit: bool = False
    camera_move: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_rotate: tuple[float, float] = (0.0, 0.0)
    interaction: InteractionCommand | None = None


class FrameSource(Protocol):
    def read(self) -> tuple[bool, np.ndarray]:
        ...


class GestureRecognizer(Protocol):
    def recognize(self, frame: np.ndarray) -> ControlCommand | None:
        ...


class GestureInputAdapter:
    def __init__(
        self,
        frame_source: FrameSource,
        recognizer: GestureRecognizer,
    ) -> None:
        self.frame_source = frame_source
        self.recognizer = recognizer
        self._closed = False

    def poll(self) -> ControlCommand | None:
        if self._closed:
            return None
        ok, frame = self.frame_source.read()
        if not ok:
            return None
        return self.recognizer.recognize(frame)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self.frame_source, "close", None)
        if callable(close):
            close()