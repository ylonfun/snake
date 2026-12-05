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
