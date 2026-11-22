from __future__ import annotations

import glfw
import mujoco

from .cameras import CameraController
from .controls import ControlCommand
from .env import Snake3DEnv


_DISPLAY_ERROR = (
    "三维演示需要可用的显示服务器、OpenGL 和 GLFW；"
    "请在桌面环境运行并检查显卡驱动。"
)


class Snake3DViewer:
    def __init__(
        self,
        env: Snake3DEnv,
        *,
        width: int = 1280,
        height: int = 720,
        title: str = "Snake3D",
    ) -> None:
        self.env = env
        self._window = None
        self._scene = None
        self._context = None
        self._closed = False
        self._keys: set[int] = set()
        self._mouse_buttons: set[int] = set()
        self._last_cursor: tuple[float, float] | None = None
        self._reset_requested = False
        self._toggle_requested = False
        self._last_move_time = 0.0

        try:
            initialized = glfw.init()
        except Exception as exc:
            raise RuntimeError(_DISPLAY_ERROR) from exc
        if not initialized:
            raise RuntimeError(_DISPLAY_ERROR)

        try:
            self._window = glfw.create_window(width, height, title, None, None)
            if self._window is None:
                raise RuntimeError(_DISPLAY_ERROR)
            glfw.make_context_current(self._window)
            glfw.swap_interval(1)
            self._install_callbacks()

            self._option = mujoco.MjvOption()
            self._scene = mujoco.MjvScene(env.model, maxgeom=1000)
            self._context = mujoco.MjrContext(
                env.model, mujoco.mjtFontScale.mjFONTSCALE_150
            )
            self.camera_controller = CameraController(env.model)
            self._last_move_time = glfw.get_time()
        except Exception:
            self.close()
            raise

    @property
    def should_close(self) -> bool:
        return self._closed or bool(glfw.window_should_close(self._window))

    def _install_callbacks(self) -> None:
        glfw.set_key_callback(self._window, self._on_key)
        glfw.set_cursor_pos_callback(self._window, self._on_cursor)
        glfw.set_mouse_button_callback(self._window, self._on_mouse_button)
        glfw.set_scroll_callback(self._window, self._on_scroll)

    def _on_key(self, _window, key: int, _scancode: int, action: int, _mods: int) -> None:
        if action == glfw.RELEASE:
            self._keys.discard(key)
            return
        if action != glfw.PRESS:
            return

        self._keys.add(key)
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self._window, True)
        elif key == glfw.KEY_TAB:
            self._toggle_requested = True
        elif key == glfw.KEY_R:
            self._reset_requested = True

    def _on_mouse_button(self, _window, button: int, action: int, _mods: int) -> None:
        if action == glfw.PRESS:
            self._mouse_buttons.add(button)
            self._last_cursor = glfw.get_cursor_pos(self._window)
        elif action == glfw.RELEASE:
            self._mouse_buttons.discard(button)
            self._last_cursor = glfw.get_cursor_pos(self._window)

    def _on_cursor(self, _window, x: float, y: float) -> None:
        previous = self._last_cursor
        self._last_cursor = (x, y)
        if previous is None:
            return
        dx = x - previous[0]
        dy = y - previous[1]
        if glfw.MOUSE_BUTTON_LEFT in self._mouse_buttons:
            self.camera_controller.rotate(0.25 * dx, -0.25 * dy)
        elif (
            glfw.MOUSE_BUTTON_RIGHT in self._mouse_buttons
            or glfw.MOUSE_BUTTON_MIDDLE in self._mouse_buttons
        ):
            self.camera_controller.pan(dx, dy)

    def _on_scroll(self, _window, _x_offset: float, y_offset: float) -> None:
        self.camera_controller.zoom(y_offset)

    def _move_free_camera(self) -> None:
        now = glfw.get_time()
        elapsed = min(max(now - self._last_move_time, 0.0), 0.1)
        self._last_move_time = now
        forward = float(glfw.KEY_W in self._keys) - float(glfw.KEY_S in self._keys)
        right = float(glfw.KEY_D in self._keys) - float(glfw.KEY_A in self._keys)
        up = float(glfw.KEY_E in self._keys) - float(glfw.KEY_Q in self._keys)
        self.camera_controller.move(
            forward, right, up, scale=4.0 * elapsed
        )

    def poll_command(self) -> ControlCommand:
        glfw.poll_events()
        self._move_free_camera()
        turn = float(glfw.KEY_LEFT in self._keys) - float(
            glfw.KEY_RIGHT in self._keys
        )
        speed = float(glfw.KEY_UP in self._keys)
        # 空格 = 松开油门停住，不再是「休息」（休息区/生理系统已移除）。
        if glfw.KEY_DOWN in self._keys or glfw.KEY_SPACE in self._keys:
            speed = 0.0
        command = ControlCommand(
            turn=turn,
            speed=speed,
            reset=self._reset_requested,
            toggle_camera=self._toggle_requested,
            quit=self.should_close,
        )
        self._reset_requested = False
        self._toggle_requested = False
        return command

    def toggle_camera(self) -> str:
        return self.camera_controller.toggle_camera()

    def move_camera(
        self, movement: tuple[float, float, float], rotation: tuple[float, float]
    ) -> None:
        self.camera_controller.move(*movement)
        self.camera_controller.rotate(*rotation)

    def render(self) -> None:
        if self.should_close:
            return
        width, height = glfw.get_framebuffer_size(self._window)
        if width == 0 or height == 0:
            return
        mujoco.mjv_updateScene(
            self.env.model,
            self.env.data,
            self._option,
            None,
            self.camera_controller.camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self._scene,
        )
        viewport = mujoco.MjrViewport(0, 0, width, height)
        mujoco.mjr_render(viewport, self._scene, self._context)
        glfw.swap_buffers(self._window)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._scene is not None:
                mujoco.mjv_freeScene(self._scene)
            if self._context is not None:
                mujoco.mjr_freeContext(self._context)
        finally:
            if self._window is not None:
                glfw.destroy_window(self._window)
                self._window = None
            glfw.terminate()