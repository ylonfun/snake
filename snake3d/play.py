from __future__ import annotations

import numpy as np

from .controls import ControlCommand, GestureInputAdapter
from .env import Snake3DEnv
from .interactions import InteractionRouter
from .viewer import Snake3DViewer


def _merge_commands(
    keyboard: ControlCommand, external: ControlCommand
) -> ControlCommand:
    return ControlCommand(
        turn=float(np.clip(keyboard.turn + external.turn, -1.0, 1.0)),
        speed=float(np.clip(max(keyboard.speed, external.speed), 0.0, 1.0)),
        reset=keyboard.reset or external.reset,
        toggle_camera=keyboard.toggle_camera or external.toggle_camera,
        quit=keyboard.quit or external.quit,
        camera_move=tuple(
            local + remote
            for local, remote in zip(keyboard.camera_move, external.camera_move)
        ),
        camera_rotate=tuple(
            local + remote
            for local, remote in zip(keyboard.camera_rotate, external.camera_rotate)
        ),
        interaction=external.interaction or keyboard.interaction,
    )


def run_demo(
    env: Snake3DEnv,
    viewer: Snake3DViewer,
    gesture_input: GestureInputAdapter | None = None,
    interaction_router: InteractionRouter | None = None,
) -> None:
    """Run the GUI loop; callers may inject a gesture adapter without opening a device here."""
    router = interaction_router or InteractionRouter()
    try:
        env.reset()
        while not viewer.should_close:
            command = viewer.poll_command()
            if gesture_input is not None:
                external = gesture_input.poll()
                if external is not None:
                    command = _merge_commands(command, external)

            if command.quit:
                break
            if command.toggle_camera:
                viewer.toggle_camera()
            viewer.move_camera(command.camera_move, command.camera_rotate)
            if command.interaction is not None:
                router.dispatch(command.interaction, env)

            if command.reset:
                env.reset()
            else:
                action = np.asarray(
                    [command.turn, command.speed], dtype=np.float32
                )
                _, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    env.reset()
            viewer.render()
    finally:
        try:
            if gesture_input is not None:
                gesture_input.close()
        finally:
            try:
                viewer.close()
            finally:
                env.close()


def main() -> None:
    env = Snake3DEnv()
    try:
        viewer = Snake3DViewer(env)
    except Exception:
        env.close()
        raise
    run_demo(env, viewer)