"""Deterministic MJCF generation for the CatMouse3D scene.

场景由三部分组成：
1. 场地（地面、四面外墙）与默认单体紧凑猫（或显式历史链式身体）；
2. 地形障碍（`obstacle_*`）：掩体、带猫门与鼠道的墙，数据见 ``MAPS``；
3. 老鼠巢穴：一圈围墙（`nest_wall_*`）加一块地面标记。

巢穴围墙是「单向屏障」：MuJoCo 的碰撞按位掩码过滤，一对几何体相撞的条件是
``(contype_a & conaffinity_b) or (contype_b & conaffinity_a)``。
围墙设 ``contype=2 conaffinity=1``：猫身默认 (1,1) 会与它相撞，老鼠的碰撞位全为 0，
所以猫进不去、老鼠却能从任意方向穿过——不需要给巢穴开固定的门。
"""

from __future__ import annotations

import math

from .config import HEAD_CAMERA_NAME, PREY_BODY_NAME, CatMouseConfig


# 地形障碍数据表（单位米，角度单位度）。每条记录：
#   ("box", x, y, 半宽, 半高, 旋转角)  或  ("circle", x, y, 半径)
#
# catmouse_v1 的尺寸直观对照：
#   - 鼠道缝宽 22 cm（≈ A4 纸短边 21 cm）：老鼠直径 16 cm 能钻，猫身宽 24 cm 钻不进；
#   - 猫门宽 80 cm（≈ 一张课桌宽）：猫能通过；
#   - 墙厚 16 cm、墙高 60 cm：猫跨不过去，只能绕。
MAPS: dict[str, tuple[tuple[float, ...], ...]] = {
    # 2026-11-22 ~ 11-23 的全部历史成绩都在这张图上跑出，保留作对照。
    "legacy": (
        ("box", 1.3, -1.4, 0.45, 0.8, 0.0),
        ("circle", -1.2, 1.1, 0.45),
        ("box", 3.8, -2.8, 0.7, 0.4, 0.0),
    ),
    "catmouse_v1": (
        # ---- 北侧长墙 y = 3.0：把北半场与中半场部分隔开 ----
        # 西段 x ∈ [-6.0, -4.1]
        ("box", -5.05, 3.0, 0.95, 0.08, 0.0),
        # 鼠道 G1：x ∈ [-4.1, -3.88]，缝宽 22 cm
        # 中段 x ∈ [-3.88, -0.4]
        ("box", -2.14, 3.0, 1.74, 0.08, 0.0),
        # 猫门 G2：x ∈ [-0.4, 0.4]，门宽 80 cm
        # 东段 x ∈ [0.4, 2.0]
        ("box", 1.2, 3.0, 0.8, 0.08, 0.0),
        # ---- 西南竖墙 x = -2.0 ----
        # 南段 y ∈ [-7.0, -4.1]
        ("box", -2.0, -5.55, 0.08, 1.45, 0.0),
        # 鼠道 G3：y ∈ [-4.1, -3.88]，缝宽 22 cm
        # 北段 y ∈ [-3.88, -1.0]
        ("box", -2.0, -2.44, 0.08, 1.44, 0.0),
        # ---- 开阔区掩体（遮挡视线，可供绕行周旋）----
        ("circle", -1.2, 1.1, 0.45),
        ("box", 1.3, -1.4, 0.45, 0.8, 0.0),
        ("box", 3.8, -2.8, 0.7, 0.4, 0.0),
    ),
}

OBSTACLE_HEIGHT = 0.6  # 障碍物高度（米）；猫身高仅 14 cm，跨不过去

# 猫的质量与转向执行器增益。两个数要一起看：
#   MuJoCo 的 Euler 积分对「速度环执行器」是显式的，转向环的稳定条件是
#   dt × kv / I_zz < 2。紧凑猫 5 kg、0.94 m 长，按胶囊几何算 I_zz ≈ 0.3 kg·m²，
#   kv=20 → 1.36，稳定且不过冲；kv=30 → 2.0 出头，实测转向峰值冲到 2.47 rad/s。
#   2026-11-25 曾把猫的惯量硬写成 0.05：kv=20 时 dt·kv/I = 6.7，数值发散，
#   于是 kv 被降到 2 换稳定——代价是转向力矩上限只剩 3.6 N·m，而全速顶墙时
#   鼻尖处的摩擦力矩约 34 N·m，猫一贴墙就再也转不开（4 秒只转 25°）。
#   现在 I_zz 按几何算、kv 用 20，转向力矩上限 36 N·m；顶墙 4 秒可转开并脱离。
CAT_MASS_KG = 5.0
STEER_KV = 20


def _capsule_volume(length: float, radius: float) -> float:
    """胶囊体积 = 圆柱 π r² L + 球 (4/3) π r³（L 是圆柱段长度，即节长）。"""
    return math.pi * radius * radius * length + 4.0 * math.pi * radius ** 3 / 3.0

# 墙上留的通道（单位米）：(类型, 中心 x, 中心 y)。
#   mouse = 鼠道，缝宽 22 cm：老鼠直径 16 cm 钻得过，猫身宽 24 cm 钻不进；
#   cat   = 猫门，宽 80 cm：猫也能通过。
# 通道本身就是「墙上没砌砖的缝」，所以不参与物理；这张表只给演示界面标注
# 和地图自检（量缝宽、实测谁能过）用，坐标必须与上面 MAPS 里的缝对齐。
MAP_GAPS: dict[str, tuple[tuple[str, float, float], ...]] = {
    "legacy": (),
    "catmouse_v1": (
        ("mouse", -3.99, 3.0),  # G1：北墙西段与中段之间
        ("cat", 0.0, 3.0),      # G2：北墙中段与东段之间
        ("mouse", -2.0, -3.99),  # G3：西南竖墙的南段与北段之间
    ),
}
GAP_WIDTHS = {"mouse": 0.22, "cat": 0.80}  # 设计缝宽（米）
_OBSTACLE_RGBA = {
    "box": "0.42 0.30 0.20 1",
    "circle": "0.38 0.38 0.42 1",
}
_NEST_WALL_RGBA = "0.52 0.34 0.18 1"


def map_obstacles(config: CatMouseConfig) -> tuple[tuple[float, ...], ...]:
    """返回当前配置启用的地形障碍；stage0（无障碍）返回空元组。"""
    if not config.enable_obstacles:
        return ()
    try:
        return MAPS[config.map_name]
    except KeyError as exc:
        raise ValueError(
            f"unknown map {config.map_name!r}; expected one of {sorted(MAPS)}"
        ) from exc


def map_gaps(config: CatMouseConfig) -> tuple[tuple[str, float, float], ...]:
    """返回当前地图的墙通道；stage0（无障碍）或没有通道的地图返回空元组。"""
    if not config.enable_obstacles:
        return ()
    return MAP_GAPS.get(config.map_name, ())


def nest_wall_boxes(config: CatMouseConfig) -> list[tuple[float, float, float, float, float]]:
    """巢穴围墙的每一段：(中心 x, 中心 y, 半长, 半厚, 旋转角/弧度)。

    围墙砌在巢穴区域的**外侧**，所以巢穴内部的可用面积不被围墙占用。
    圆形用一整圈首尾重叠的短墙逼近，方形用四面墙（角部由长墙补齐）。
    """
    thickness = config.nest_wall_thickness
    center_x, center_y = config.mouse_nest_center
    if config.nest_shape == "circle":
        ring = config.mouse_nest_radius + thickness / 2
        # 每段弦长约 0.4 m：周长 ÷ 0.4 再取偶数，最少 16 段。
        count = max(16, 2 * math.ceil(math.pi * ring / 0.40))
        half_length = math.pi * ring / count * 1.10  # 两端各留 10% 重叠，保证不漏缝
        return [
            (
                center_x + ring * math.cos(2 * math.pi * index / count),
                center_y + ring * math.sin(2 * math.pi * index / count),
                half_length,
                thickness / 2,
                2 * math.pi * index / count + math.pi / 2,
            )
            for index in range(count)
        ]

    half_x, half_y = config.mouse_nest_half_size
    return [
        (center_x, center_y + half_y + thickness / 2, half_x + thickness, thickness / 2, 0.0),
        (center_x, center_y - half_y - thickness / 2, half_x + thickness, thickness / 2, 0.0),
        (center_x + half_x + thickness / 2, center_y, thickness / 2, half_y, 0.0),
        (center_x - half_x - thickness / 2, center_y, thickness / 2, half_y, 0.0),
    ]


def _obstacle_geom(index: int, spec: tuple[float, ...]) -> str:
    kind = spec[0]
    half_height = OBSTACLE_HEIGHT / 2
    if kind == "box":
        _, x, y, half_x, half_y, yaw_deg = spec
        return (
            f'    <geom name="obstacle_{index}" type="box" pos="{x} {y} {half_height}" '
            f'size="{half_x} {half_y} {half_height}" '
            f'euler="0 0 {math.radians(yaw_deg):.6g}" rgba="{_OBSTACLE_RGBA["box"]}"/>'
        )
    _, x, y, radius = spec
    return (
        f'    <geom name="obstacle_{index}" type="cylinder" pos="{x} {y} {half_height}" '
        f'size="{radius} {half_height}" rgba="{_OBSTACLE_RGBA["circle"]}"/>'
    )


def _nest_marker_geom(config: CatMouseConfig) -> str:
    x, y = config.mouse_nest_center
    if config.nest_shape == "circle":
        return (
            f'    <geom name="mouse_nest" type="cylinder" pos="{x} {y} 0.006" '
            f'size="{config.mouse_nest_radius} 0.005" contype="0" conaffinity="0" '
            'rgba="0.30 0.20 0.12 0.45"/>'
        )
    half_x, half_y = config.mouse_nest_half_size
    return (
        f'    <geom name="mouse_nest" type="box" pos="{x} {y} 0.006" '
        f'size="{half_x} {half_y} 0.005" contype="0" conaffinity="0" '
        'rgba="0.30 0.20 0.12 0.45"/>'
    )


def _nest_wall_geoms(config: CatMouseConfig) -> list[str]:
    half_height = config.nest_wall_height / 2
    lines = []
    for index, (x, y, half_length, half_thickness, yaw) in enumerate(
        nest_wall_boxes(config)
    ):
        lines.append(
            f'    <geom name="nest_wall_{index}" type="box" pos="{x:.6g} {y:.6g} {half_height}" '
            f'size="{half_length:.6g} {half_thickness:.6g} {half_height}" '
            f'euler="0 0 {yaw:.6g}" contype="2" conaffinity="1" rgba="{_NEST_WALL_RGBA}"/>'
        )
    return lines


def build_mujoco_xml(config: CatMouseConfig) -> str:
    if not isinstance(config, CatMouseConfig):
        raise ValueError("config must be a CatMouseConfig")
    config.__post_init__()

    half_length = config.segment_length / 2
    # 紧凑猫主体中心高约 18 cm；历史链式模型保持原高度。
    body_height = config.segment_radius + (0.06 if config.body_model == "cat" else 0.02)
    arena = config.arena_half_size
    wall_height = 0.35
    wall_thickness = 0.1
    is_mouse = config.prey_type == "mouse"
    prey_rgba = "0.62 0.62 0.66 1" if is_mouse else "0.95 0.25 0.20 1"
    speed_cap = config.cat_speed_range[1] if config.cat_speed_range else config.max_speed
    # 猫的密度：让主碰撞胶囊正好是 CAT_MASS_KG。不写死数值，节长/半径改了质量也不变。
    body_density = (
        CAT_MASS_KG / _capsule_volume(config.segment_length, config.segment_radius)
        if config.body_model == "cat"
        else 50.0
    )

    lines = [
        '<mujoco model="catmouse3d">',
        '  <compiler angle="radian"/>',
        f'  <option timestep="{config.timestep}" gravity="0 0 -9.81"/>',
        '  <worldbody>',
        f'    <geom name="ground" type="plane" pos="0 0 0" size="{arena} {arena} 0.1" rgba="0.32 0.42 0.28 1"/>',
        f'    <geom name="wall_north" type="box" pos="0 {arena + wall_thickness} {wall_height}" size="{arena + 2 * wall_thickness} {wall_thickness} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
        f'    <geom name="wall_south" type="box" pos="0 {-arena - wall_thickness} {wall_height}" size="{arena + 2 * wall_thickness} {wall_thickness} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
        f'    <geom name="wall_east" type="box" pos="{arena + wall_thickness} 0 {wall_height}" size="{wall_thickness} {arena} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
        f'    <geom name="wall_west" type="box" pos="{-arena - wall_thickness} 0 {wall_height}" size="{wall_thickness} {arena} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
    ]
    for index, spec in enumerate(map_obstacles(config)):
        lines.append(_obstacle_geom(index, spec))
    if is_mouse:
        lines.append(_nest_marker_geom(config))
        lines.extend(_nest_wall_geoms(config))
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
        # 头节颜色略亮，方便在 3D 视图里一眼认出猫头。
        body_rgba = "0.96 0.60 0.20 1" if index == 0 else "0.88 0.50 0.16 1"
        # 猫的惯性不手写，交给 MuJoCo 按胶囊几何算（见模块顶部 STEER_KV 的说明）。
        lines.append(
            f'{child_indent}<geom name="segment_{index}_geom" type="capsule" '
            f'fromto="{-half_length} 0 0 {half_length} 0 0" size="{config.segment_radius}" '
            f'rgba="{body_rgba}" density="{body_density:.6g}"/>'
        )
        if index == 0:
            lines.append(
                f'{child_indent}<camera name="{HEAD_CAMERA_NAME}" pos="{half_length * 0.6} 0 '
                f'{config.segment_radius * 0.7}" xyaxes="0 -1 0 0 0 1" fovy="75"/>'
            )
        if config.body_model == "cat":
            radius = config.segment_radius
            head_x = half_length + radius * 0.55
            leg_x = half_length * 0.55
            leg_y = radius * 0.72
            decorative = 'contype="0" conaffinity="0" density="0"'
            lines.extend(
                [
                    f'{child_indent}<geom name="cat_head" type="ellipsoid" '
                    f'pos="{head_x} 0 {radius * 0.35}" '
                    f'size="{radius * 1.18} {radius * 1.05} {radius * 1.05}" '
                    f'{decorative} rgba="0.96 0.60 0.20 1"/>',
                    f'{child_indent}<geom name="cat_ear_left" type="ellipsoid" '
                    f'pos="{half_length + radius * 0.40} {radius * 0.70} {radius * 1.35}" '
                    f'size="{radius * 0.45} {radius * 0.34} {radius * 0.50}" '
                    f'{decorative} rgba="0.88 0.50 0.16 1"/>',
                    f'{child_indent}<geom name="cat_ear_right" type="ellipsoid" '
                    f'pos="{half_length + radius * 0.40} {-radius * 0.70} {radius * 1.35}" '
                    f'size="{radius * 0.45} {radius * 0.34} {radius * 0.50}" '
                    f'{decorative} rgba="0.88 0.50 0.16 1"/>',
                ]
            )
            for name, x, y in (
                ("cat_leg_fl", leg_x, leg_y),
                ("cat_leg_fr", leg_x, -leg_y),
                ("cat_leg_bl", -leg_x, leg_y),
                ("cat_leg_br", -leg_x, -leg_y),
            ):
                lines.append(
                    f'{child_indent}<geom name="{name}" type="capsule" '
                    f'fromto="{x} {y} {-radius * 0.25} {x} {y} {-radius * 1.05}" '
                    f'size="{radius * 0.25}" {decorative} rgba="0.88 0.50 0.16 1"/>'
                )
            lines.append(
                f'{child_indent}<geom name="cat_tail" type="capsule" '
                f'fromto="{-half_length * 0.85} 0 {radius * 0.15} '
                f'{-half_length * 1.55} 0 {radius * 0.90}" '
                f'size="{radius * 0.28}" {decorative} rgba="0.88 0.50 0.16 1"/>'
            )

    for index in reversed(range(config.n_segments)):
        lines.append(f'{" " * (6 + 2 * index)}</body>')
    lines.extend(
        [
            '    </body>',
            '  </worldbody>',
            '  <actuator>',
            f'    <velocity name="drive_x" joint="root_x" kv="40" ctrlrange="{-speed_cap} {speed_cap}"/>',
            f'    <velocity name="drive_y" joint="root_y" kv="40" ctrlrange="{-speed_cap} {speed_cap}"/>',
            # kv=10 时头部顶到障碍就转不动（9 N·m 顶不过接触约束），
            # 会卡死在障碍前；20 能解锁且数值稳定，30 以上会震荡发散。
            f'    <velocity name="steer" joint="root_yaw" kv="{STEER_KV}" ctrlrange="{-config.max_turn_rate} {config.max_turn_rate}"/>',
        ]
    )
    for index in range(1, config.n_segments):
        lines.append(
            f'    <position name="bend_{index}" joint="joint_{index}" kp="20" '
            'ctrlrange="-0.8 0.8" forcerange="-10 10"/>'
        )
    lines.extend(['  </actuator>', '</mujoco>'])
    return "\n".join(lines)


def _multi_suffix(index: int, count: int) -> str:
    """多智能体编号后缀：只有一个时不留后缀，保证单猫单鼠的名字与旧模型一致。"""
    return "" if count == 1 else f"_{index}"


_PREY_RGBA_MULTI = (
    "0.62 0.62 0.66 1",
    "0.86 0.86 0.92 1",
    "0.52 0.54 0.62 1",
)


def build_multi_mujoco_xml(
    config: CatMouseConfig, n_cats: int = 1, n_mice: int = 1
) -> str:
    """多猫多鼠场景的 MJCF（第 48 节起用）。

    与 ``build_mujoco_xml`` 的区别只有两处：
    1. 老鼠是 ``n_mice`` 个 mocap 刚体（``prey`` 或 ``prey_<i>``）；
    2. 猫是 ``n_cats`` 副独立的紧凑身体（``root`` 或 ``root_<i>``），
       每副都有自己的 slide/hinge 关节与三个执行器，互不共享状态。
    多人版只支持紧凑猫（chain 身体在多人场景里没有意义，也不打算维护两条代码路径）。
    """
    if not isinstance(config, CatMouseConfig):
        raise ValueError("config must be a CatMouseConfig")
    if config.body_model != "cat":
        raise ValueError("multi-agent scene requires body_model == 'cat'")
    if n_cats < 1 or n_mice < 1:
        raise ValueError("n_cats and n_mice must be at least 1")
    config.__post_init__()

    half_length = config.segment_length / 2
    body_height = config.segment_radius + 0.06
    arena = config.arena_half_size
    wall_height = 0.35
    wall_thickness = 0.1
    body_density = CAT_MASS_KG / _capsule_volume(config.segment_length, config.segment_radius)
    speed_cap = config.cat_speed_range[1] if config.cat_speed_range else config.max_speed

    lines = [
        '<mujoco model="catmouse3d-multi">',
        '  <compiler angle="radian"/>',
        f'  <option timestep="{config.timestep}" gravity="0 0 -9.81"/>',
        '  <worldbody>',
        f'    <geom name="ground" type="plane" pos="0 0 0" size="{arena} {arena} 0.1" rgba="0.32 0.42 0.28 1"/>',
        f'    <geom name="wall_north" type="box" pos="0 {arena + wall_thickness} {wall_height}" size="{arena + 2 * wall_thickness} {wall_thickness} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
        f'    <geom name="wall_south" type="box" pos="0 {-arena - wall_thickness} {wall_height}" size="{arena + 2 * wall_thickness} {wall_thickness} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
        f'    <geom name="wall_east" type="box" pos="{arena + wall_thickness} 0 {wall_height}" size="{wall_thickness} {arena} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
        f'    <geom name="wall_west" type="box" pos="{-arena - wall_thickness} 0 {wall_height}" size="{wall_thickness} {arena} {wall_height}" rgba="0.35 0.32 0.28 1"/>',
    ]
    for index, spec in enumerate(map_obstacles(config)):
        lines.append(_obstacle_geom(index, spec))
    if config.prey_type == "mouse":
        lines.append(_nest_marker_geom(config))
        lines.extend(_nest_wall_geoms(config))

    for index in range(n_mice):
        suffix = _multi_suffix(index, n_mice)
        rgba = _PREY_RGBA_MULTI[index % len(_PREY_RGBA_MULTI)]
        lines.extend(
            [
                f'    <body name="prey{suffix}" mocap="true" pos="{1.5 + index:.3f} 2.5 {config.prey_radius}">',
                f'      <geom name="prey_geom{suffix}" type="sphere" size="{config.prey_radius}" '
                f'contype="0" conaffinity="0" rgba="{rgba}"/>',
                '    </body>',
            ]
        )

    radius = config.segment_radius
    head_x = half_length + radius * 0.55
    leg_x = half_length * 0.55
    leg_y = radius * 0.72
    decorative = 'contype="0" conaffinity="0" density="0"'
    for index in range(n_cats):
        suffix = _multi_suffix(index, n_cats)
        # 所有几何件（胶囊、相机、装饰件）都必须挂在 segment_0 里：
        # 装饰件若挂到 root 上，猫转向时耳/腿/尾不会跟着转。
        block = [
            f'      <joint name="root_yaw{suffix}" type="hinge" axis="0 0 1"/>',
            f'      <geom name="segment_0{suffix}_geom" type="capsule" '
            f'fromto="{-half_length} 0 0 {half_length} 0 0" size="{radius}" '
            f'rgba="0.96 0.60 0.20 1" density="{body_density:.6g}"/>',
            f'      <camera name="{HEAD_CAMERA_NAME}{suffix}" pos="{half_length * 0.6} 0 '
            f'{radius * 0.7}" xyaxes="0 -1 0 0 0 1" fovy="75"/>',
            f'      <geom name="cat_head{suffix}" type="ellipsoid" pos="{head_x} 0 {radius * 0.35}" '
            f'size="{radius * 1.18} {radius * 1.05} {radius * 1.05}" '
            f'{decorative} rgba="0.96 0.60 0.20 1"/>',
            f'      <geom name="cat_ear_left{suffix}" type="ellipsoid" '
            f'pos="{half_length + radius * 0.40} {radius * 0.70} {radius * 1.35}" '
            f'size="{radius * 0.45} {radius * 0.34} {radius * 0.50}" '
            f'{decorative} rgba="0.88 0.50 0.16 1"/>',
            f'      <geom name="cat_ear_right{suffix}" type="ellipsoid" '
            f'pos="{half_length + radius * 0.40} {-radius * 0.70} {radius * 1.35}" '
            f'size="{radius * 0.45} {radius * 0.34} {radius * 0.50}" '
            f'{decorative} rgba="0.88 0.50 0.16 1"/>',
        ]
        for name, x, y in (
            ("cat_leg_fl", leg_x, leg_y),
            ("cat_leg_fr", leg_x, -leg_y),
            ("cat_leg_bl", -leg_x, leg_y),
            ("cat_leg_br", -leg_x, -leg_y),
        ):
            block.append(
                f'      <geom name="{name}{suffix}" type="capsule" '
                f'fromto="{x} {y} {-radius * 0.25} {x} {y} {-radius * 1.05}" '
                f'size="{radius * 0.25}" {decorative} rgba="0.88 0.50 0.16 1"/>'
            )
        block.append(
            f'      <geom name="cat_tail{suffix}" type="capsule" '
            f'fromto="{-half_length * 0.85} 0 {radius * 0.15} '
            f'{-half_length * 1.55} 0 {radius * 0.90}" '
            f'size="{radius * 0.28}" {decorative} rgba="0.88 0.50 0.16 1"/>'
        )
        lines.extend(
            [
                f'    <body name="root{suffix}" pos="0 0 {body_height}">',
                '      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>',
                f'      <joint name="root_x{suffix}" type="slide" axis="1 0 0"/>',
                f'      <joint name="root_y{suffix}" type="slide" axis="0 1 0"/>',
                f'      <body name="segment_0{suffix}">',
                *block,
                '      </body>',
                '    </body>',
            ]
        )

    lines.extend(['  </worldbody>', '  <actuator>'])
    for index in range(n_cats):
        suffix = _multi_suffix(index, n_cats)
        lines.extend(
            [
                f'    <velocity name="drive_x{suffix}" joint="root_x{suffix}" kv="40" ctrlrange="{-speed_cap} {speed_cap}"/>',
                f'    <velocity name="drive_y{suffix}" joint="root_y{suffix}" kv="40" ctrlrange="{-speed_cap} {speed_cap}"/>',
                f'    <velocity name="steer{suffix}" joint="root_yaw{suffix}" kv="{STEER_KV}" ctrlrange="{-config.max_turn_rate} {config.max_turn_rate}"/>',
            ]
        )
    lines.extend(['  </actuator>', '</mujoco>'])
    return "\n".join(lines)
