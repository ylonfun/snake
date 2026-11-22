from __future__ import annotations

import math

import mujoco

from .config import HEAD_CAMERA_NAME


class CameraController:
    """Manage one free camera and the head-fixed camera defined by the model."""

    FREE = "free"
    HEAD = "head"

    def __init__(self, model: mujoco.MjModel) -> None:
        self.camera = mujoco.MjvCamera()
        self.head_camera_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, HEAD_CAMERA_NAME
        )
        if self.head_camera_id < 0:
            raise ValueError(f"model has no camera named {HEAD_CAMERA_NAME!r}")

        self.mode = self.FREE
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.fixedcamid = -1
        self.camera.distance = 10.0
        self.camera.azimuth = -90.0
        self.camera.elevation = -35.0
        for index, value in enumerate((0.0, 0.0, 0.0)):
            self.camera.lookat[index] = value

    @property
    def is_head_camera(self) -> bool:
        return self.mode == self.HEAD

    def toggle_camera(self) -> str:
        if self.mode == self.FREE:
            self.mode = self.HEAD
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.camera.fixedcamid = self.head_camera_id
        else:
            self.mode = self.FREE
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.camera.fixedcamid = -1
        return self.mode

    def rotate(self, azimuth_delta: float, elevation_delta: float) -> None:
        if self.is_head_camera:
            return
        self.camera.azimuth = (self.camera.azimuth + azimuth_delta) % 360.0
        self.camera.elevation = max(
            -89.0, min(89.0, self.camera.elevation + elevation_delta)
        )

    def move(
        self,
        forward: float = 0.0,
        right: float = 0.0,
        up: float = 0.0,
        *,
        scale: float = 1.0,
    ) -> None:
        if self.is_head_camera:
            return

        azimuth = math.radians(self.camera.azimuth)
        elevation = math.radians(self.camera.elevation)
        cos_elevation = math.cos(elevation)
        forward_vector = (
            -cos_elevation * math.cos(azimuth),
            -cos_elevation * math.sin(azimuth),
            math.sin(elevation),
        )
        right_vector = (-math.sin(azimuth), math.cos(azimuth), 0.0)
        offset = (
            scale
            * (
                forward * forward_vector[0]
                + right * right_vector[0]
            ),
            scale
            * (
                forward * forward_vector[1]
                + right * right_vector[1]
            ),
            scale * (forward * forward_vector[2] + up),
        )
        for index in range(3):
            self.camera.lookat[index] += offset[index]

    def pan(self, horizontal: float, vertical: float) -> None:
        if self.is_head_camera:
            return
        scale = max(self.camera.distance, 1.0) * 0.0015
        self.move(right=-horizontal * scale, up=vertical * scale)

    def zoom(self, amount: float) -> None:
        if self.is_head_camera:
            return
        self.camera.distance = max(
            0.5, min(80.0, self.camera.distance * math.exp(-0.1 * amount))
        )