"""Deterministic MJCF generation for the Snake3D scene."""

from .config import HEAD_CAMERA_NAME, PREY_BODY_NAME, Snake3DConfig


def build_mujoco_xml(config: Snake3DConfig) -> str:
    if not isinstance(config, Snake3DConfig):
        raise ValueError("config must be a Snake3DConfig")
    config.__post_init__()

    half_length = config.segment_length / 2
    body_height = config.segment_radius + 0.02
    arena = config.arena_half_size
    wall_height = 0.35
    wall_thickness = 0.1
    is_mouse = config.prey_type == "mouse"
    prey_rgba = "0.48 0.27 0.12 1" if is_mouse else "0.95 0.25 0.20 1"

    lines = [
        '<mujoco model="snake3d">',
        '  <compiler angle="radian"/>',
        f'  <option timestep="{config.timestep}" gravity="0 0 -9.81"/>',
        '  <worldbody>',
        f'    <geom name="ground" type="plane" pos="0 0 0" size="{arena} {arena} 0.1" rgba="0.32 0.42 0.28 1"/>',
        f'    <geom name="wall_north" type="box" pos="0 {arena + wall_thickness} {wall_height}" size="{arena + 2 * wall_thickness} {wall_thickness} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
        f'    <geom name="wall_south" type="box" pos="0 {-arena - wall_thickness} {wall_height}" size="{arena + 2 * wall_thickness} {wall_thickness} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
        f'    <geom name="wall_east" type="box" pos="{arena + wall_thickness} 0 {wall_height}" size="{wall_thickness} {arena} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
        f'    <geom name="wall_west" type="box" pos="{-arena - wall_thickness} 0 {wall_height}" size="{wall_thickness} {arena} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
    ]
    if config.enable_obstacles:
        lines.extend(
            [
                '    <geom name="obstacle_0" type="box" pos="1.3 -1.4 0.35" size="0.45 0.8 0.35" rgba="0.42 0.30 0.20 1"/>',
                '    <geom name="obstacle_1" type="cylinder" pos="-1.2 1.1 0.4" size="0.45 0.4" rgba="0.38 0.38 0.42 1"/>',
                '    <geom name="obstacle_2" type="box" pos="3.8 -2.8 0.3" size="0.7 0.4 0.3" rgba="0.42 0.30 0.20 1"/>',
            ]
        )
    if is_mouse:
        lines.append(
            f'    <geom name="mouse_nest" type="cylinder" pos="{config.mouse_nest_center[0]} {config.mouse_nest_center[1]} 0.006" size="{config.mouse_nest_radius} 0.005" contype="0" conaffinity="0" rgba="0.30 0.20 0.12 0.45"/>'
        )
    lines.extend(
        [
            f'    <body name="{PREY_BODY_NAME}" mocap="true" pos="1.5 2.5 {config.prey_radius}">',
            f'      <geom name="prey_geom" type="sphere" size="{config.prey_radius}" contype="0" conaffinity="0" rgba="{prey_rgba}"/>',
            '    </body>',
            f'    <body name="root" pos="0 0 {body_height}">',
            '      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>',
            '      <joint name="root_x" type="slide" axis="1 0 0"/>',
            '      <joint name="root_y" type="slide" axis="0 1 0"/>',
        ]
    )

    for index in range(config.n_segments):
        indent = " " * (6 + 2 * index)
        position = "" if index == 0 else f' pos="{-config.segment_length} 0 0"'
        lines.append(f'{indent}<body name="segment_{index}"{position}>')
        child_indent = indent + "  "
        if index == 0:
            lines.append(f'{child_indent}<joint name="root_yaw" type="hinge" axis="0 0 1"/>')
        else:
            lines.append(
                f'{child_indent}<joint name="joint_{index}" type="hinge" axis="0 0 1" '
                'range="-0.8 0.8" damping="0.5"/>'
            )
        lines.append(
            f'{child_indent}<geom name="segment_{index}_geom" type="capsule" '
            f'fromto="{-half_length} 0 0 {half_length} 0 0" size="{config.segment_radius}" '
            'rgba="0.16 0.62 0.24 1" density="50"/>'
        )
        if index == 0:
            lines.append(
                f'{child_indent}<camera name="{HEAD_CAMERA_NAME}" pos="{half_length * 0.6} 0 '
                f'{config.segment_radius * 0.7}" xyaxes="0 -1 0 0 0 1" fovy="75"/>'
            )

    for index in reversed(range(config.n_segments)):
        lines.append(f'{" " * (6 + 2 * index)}</body>')
    lines.extend(
        [
            '    </body>',
            '  </worldbody>',
            '  <actuator>',
            f'    <velocity name="drive_x" joint="root_x" kv="40" ctrlrange="{-config.max_speed} {config.max_speed}"/>',
            f'    <velocity name="drive_y" joint="root_y" kv="40" ctrlrange="{-config.max_speed} {config.max_speed}"/>',
            # kv=10 时头部顶到障碍就转不动（9 N·m 顶不过接触约束），
            # 会卡死在障碍前；20 能解锁且数值稳定，30 以上会震荡发散。
            f'    <velocity name="steer" joint="root_yaw" kv="20" ctrlrange="{-config.max_turn_rate} {config.max_turn_rate}"/>',
        ]
    )
    for index in range(1, config.n_segments):
        lines.append(
            f'    <position name="bend_{index}" joint="joint_{index}" kp="20" '
            'ctrlrange="-0.8 0.8" forcerange="-10 10"/>'
        )
    lines.extend(['  </actuator>', '</mujoco>'])
    return "\n".join(lines)