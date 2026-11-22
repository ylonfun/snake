"""Snake3D MuJoCo environment package."""

from .config import HEAD_CAMERA_NAME, PREY_BODY_NAME, Snake3DConfig, observation_dim
from .model import build_mujoco_xml

__all__ = [
    "HEAD_CAMERA_NAME",
    "PREY_BODY_NAME",
    "Snake3DConfig",
    "build_mujoco_xml",
    "observation_dim",
]