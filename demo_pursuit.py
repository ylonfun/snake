"""俯视实时演示：猫抓老鼠（回合制，MuJoCo 物理）。

打开即自动开局：前 9.6 秒是准备阶段（猫不能动，老鼠先找地方躲），
之后开始追捕；抓到老鼠算猫胜，24 秒到了没抓到算鼠胜，停两秒自动开下一局。

画面上：
  - 橘色粗线是猫（亮的一端是头，身宽 24 cm），灰色小圆是老鼠（直径 16 cm）；
  - 猫头前的扇形是猫的视野（120°、8 米）：青色 = 此刻看得见老鼠，灰蓝 = 看不见；
  - 老鼠身后的小扇形缺口是它的盲区（视野 270°、6 米）：看得见猫时描边变成琥珀色；
  - 浅色圆盘是老鼠巢穴，外圈的深棕短墙只挡猫、不挡鼠；
  - 墙上的缝标了「鼠道 22cm」（只有老鼠钻得过）和「猫门 80cm」（猫也能过）。

用法：
    python demo_pursuit.py                 # 一键菜单里的「俯视演示」等价
    python demo_pursuit.py --policy instinct
    python demo_pursuit.py --seed 42

操作：
    空格 / 点击按钮   开始·暂停
    R                重新开始（同一局，同样的出生位置）
    N                随机生成新一局
    P                切换猫的策略（训练基因 / 内置本能）
    M                切换老鼠（脚本鼠 / 共进化训练出的鼠，训练过才可用）
    F                显示 / 隐藏猫和鼠的视野扇形
    1 / 2 / 3        每帧走 1 / 2 / 3 个物理步（速度）
    ESC              退出
"""

from __future__ import annotations

import argparse
import math
import random
from collections import deque
from pathlib import Path

# 必须排在 numpy / mujoco / pygame 前面：snake3d/__init__.py 会把 BLAS 限成单线程，
# 否则这个演示进程一启动就占 0.75 GB 内存（见那里的注释）。
import snake3d  # noqa: F401
import mujoco
import numpy as np
import pygame as pg

from snake3d.coevolve import LinearMouse, load_mouse_genome
from snake3d.config import CatMouseConfig, observation_dim, stage_overrides
from snake3d.env import CatMouseEnv
from snake3d.evolve import (
    CatPolicy,
    _instinct_genome,
    default_mouse_genome,
    load_genome_policy,
    resolve_default_genome,
)
from snake3d.model import GAP_WIDTHS, map_gaps

WIDTH, HEIGHT = 1120, 820
BOARD = pg.Rect(24, 24, 760, 760)
PANEL = pg.Rect(800, 24, 296, 760)
FPS = 20
ROUND_END_HOLD = 2.5  # 一局结束后胜负画面停留的秒数

BG = (245, 246, 248)
BOARD_BG = (232, 238, 228)
GRID = (214, 222, 210)
WALL = (107, 114, 128)
OBSTACLE = (156, 163, 175)
OBSTACLE_EDGE = (107, 114, 128)
CAT = (240, 138, 29)  # 橘猫，与 MuJoCo 模型同色系
CAT_EDGE = (170, 90, 10)
HEAD = (255, 179, 64)
MOUSE = (128, 138, 146)  # 灰鼠
MOUSE_RING = (96, 106, 114)
NEST = (238, 220, 184)  # 巢穴地面
NEST_WALL = (146, 96, 44)  # 巢穴围墙：只挡猫
PATH = (250, 190, 90)  # 猫头走过的决策路径
BEARING = (239, 68, 68)
TEXT = (27, 32, 40)
MUTED = (95, 107, 122)
LINE = (226, 230, 235)
CARD = (255, 255, 255)
GOOD = (15, 118, 110)
GOOD_BG = (230, 244, 241)
WARN = (180, 83, 9)
LOSE = (190, 56, 48)  # 鼠胜

STATE_CN = {
    "WANDER": "游荡",
    "ALERT": "警觉",
    "FLEE": "逃跑",
    "RETURN": "返巢",
    "REST": "休息",
}
POLICY_NAMES = {
    "instinct": "内置追捕本能（看不见就扫视）",
}


def make_font(size: int, bold: bool = False) -> pg.font.Font:
    return pg.font.SysFont("microsoftyahei,simhei,notosanscjksc,arial", size, bold=bold)


class Demo:
    def __init__(
        self,
        policy: str = "genome",
        seed: int | None = None,
        speed: int = 1,
        genome: Path | None = None,
        mouse: str = "script",
        mouse_genome: Path | None = None,
    ):
        pg.init()
        pg.display.set_caption("猫抓老鼠 3D · 俯视演示")
        self.screen = pg.display.set_mode((WIDTH, HEIGHT))
        self.clock = pg.time.Clock()
        # 半透明图层：视野扇形画在这里再叠到画面上。
        self.overlay = pg.Surface((WIDTH, HEIGHT), pg.SRCALPHA)
        self.font_s = make_font(14)
        self.font_xs = make_font(12)
        self.font_m = make_font(17)
        self.font_b = make_font(21, bold=True)
        self.font_title = make_font(25, bold=True)
        self.font_big = make_font(30, bold=True)

        self.config = CatMouseConfig(**stage_overrides("full"), prey_type="mouse")
        self.env = CatMouseEnv(self.config)
        self.arena = self.config.arena_half_size
        self.scale = BOARD.w / (2.0 * self.arena)
        self.data = self.env.data
        self.dt = self.config.dt

        # 猫的策略：内置本能一定有；训练基因有就加载。对手是脚本鼠，所以只训猫的进化优先。
        self.policy_mode = policy
        self.policy_names = dict(POLICY_NAMES)
        self.policies: dict[str, CatPolicy] = {
            "instinct": CatPolicy(
                *_instinct_genome(observation_dim(self.config)), self.config
            )
        }
        resolved = (genome, None) if genome is not None else resolve_default_genome()
        if resolved is not None:
            try:
                self.policies["genome"] = load_genome_policy(resolved[0], self.config)
                label = "共进化猫" if resolved[0].parent.name.startswith("coevolution") else "进化猫"
                if self.policies["genome"].memory_dim:
                    label += "·记忆"
                if self.policies["genome"].patrol:
                    label += "·巡游搜索"
                self.policy_names["genome"] = f"训练权重 · {label}"
            except Exception as exc:  # 没有权重也要能演示
                print(f"[warn] 训练权重不可用（{exc}），回退到内置本能")
        if self.policy_mode not in self.policies:
            self.policy_mode = "instinct"

        # 老鼠：默认是脚本鼠；共进化训练出鼠基因后可以按 M 换成学习型鼠。
        self.learned_mouse: LinearMouse | None = None
        mouse_path = mouse_genome if mouse_genome is not None else default_mouse_genome()
        if mouse_path is not None and mouse_path.is_file():
            try:
                self.learned_mouse = load_mouse_genome(mouse_path)
            except Exception as exc:
                print(f"[warn] 学习型鼠不可用（{exc}），用脚本鼠")
        self.mouse_mode = (
            "learned" if mouse == "learned" and self.learned_mouse is not None else "script"
        )

        self.body_ids = [
            mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_BODY, f"segment_{index}")
            for index in range(self.config.n_segments)
        ]
        self.gaps = map_gaps(self.config)

        self.seed = seed if seed is not None else random.randrange(1_000_000)
        self.path: deque[np.ndarray] = deque(maxlen=700)
        self.paused = False
        self.speed = max(1, min(3, speed))
        self.show_fov = True
        self.last_action = np.zeros(2, dtype=np.float32)
        self.last_captures = 0
        self.flash_until = 0.0
        self.round_over = False
        self.next_round_at = 0.0
        self.score = {"cat": 0, "mouse": 0}
        self.running = True
        self._reset(self.seed)

        self.btn_toggle = pg.Rect(PANEL.x + 16, 606, PANEL.w - 32, 44)
        self.btn_restart = pg.Rect(PANEL.x + 16, 658, PANEL.w - 32, 44)
        self.btn_new = pg.Rect(PANEL.x + 16, 710, PANEL.w - 32, 44)

    # ---------- 环境 ----------

    def _reset(self, seed: int) -> None:
        self.seed = int(seed)
        self.obs, self.info = self.env.reset(seed=self.seed, randomize_spawn=True)
        for cat_policy in self.policies.values():
            cat_policy.reset()  # 带记忆的猫：新的一局从零开始记
        self.path.clear()
        self.path.append(self.env._head_position().copy())
        self.last_captures = int(self.info["captures"])
        self.flash_until = 0.0
        self.last_action = np.zeros(2, dtype=np.float32)
        self.round_over = False
        self.next_round_at = 0.0

    def _act(self) -> np.ndarray:
        return self.policies[self.policy_mode].act(self.obs)

    def step(self) -> None:
        now = pg.time.get_ticks() / 1000.0
        if self.round_over:
            if now >= self.next_round_at:
                self._reset(random.randrange(1_000_000))
            return
        self.last_action = self._act()
        mouse_action = (
            self.learned_mouse.act(self.env) if self.mouse_mode == "learned" else None
        )
        self.obs, _, terminated, truncated, self.info = self.env.step(
            self.last_action, mouse_action
        )
        self.path.append(self.env._head_position().copy())

        captures = int(self.info["captures"])
        timed = int(self.info.get("episode_step_limit", 0)) > 0
        if captures > self.last_captures:
            self.last_captures = captures
            self.flash_until = now + 1.0
            if not timed:  # 不限时模式：抓到一只记一分，换一只继续
                self.score["cat"] += 1
        if terminated or truncated:
            outcome = self.info.get("outcome")
            if outcome == "cat":
                self.score["cat"] += 1
            elif outcome == "mouse":
                self.score["mouse"] += 1
            self.round_over = True
            self.next_round_at = now + ROUND_END_HOLD

    # ---------- 坐标 ----------

    def to_screen(self, point) -> tuple[int, int]:
        x = BOARD.x + (float(point[0]) + self.arena) * self.scale
        y = BOARD.y + (self.arena - float(point[1])) * self.scale
        return int(round(x)), int(round(y))

    # ---------- 绘制 ----------

    def draw(self) -> None:
        self.screen.fill(BG)
        self.overlay.fill((0, 0, 0, 0))
        self._draw_board()
        self._draw_nest()
        self._draw_obstacles()
        self._draw_nest_walls()
        self._draw_gaps()
        self._draw_mouse_view()
        self._draw_fov()
        self.screen.blit(self.overlay, (0, 0))
        self._draw_path()
        self._draw_prey()
        self._draw_cat()
        self._draw_panel()
        pg.display.flip()

    def _draw_board(self) -> None:
        pg.draw.rect(self.screen, BOARD_BG, BOARD, border_radius=6)
        for metre in range(-8, 9, 2):
            a = self.to_screen((metre, -self.arena))
            b = self.to_screen((metre, self.arena))
            pg.draw.line(self.screen, GRID, a, b, 1)
            a = self.to_screen((-self.arena, metre))
            b = self.to_screen((self.arena, metre))
            pg.draw.line(self.screen, GRID, a, b, 1)
        wall = max(3, int(0.1 * self.scale))
        pg.draw.rect(self.screen, WALL, BOARD, width=wall, border_radius=6)
        # 比例尺：2 米 = 2 格，给观众一个直观的尺度参照。
        start = self.to_screen((-self.arena + 0.5, -self.arena + 0.5))
        end = self.to_screen((-self.arena + 2.5, -self.arena + 0.5))
        pg.draw.line(self.screen, TEXT, start, end, 3)
        pg.draw.line(self.screen, TEXT, (start[0], start[1] - 5), (start[0], start[1] + 5), 2)
        pg.draw.line(self.screen, TEXT, (end[0], end[1] - 5), (end[0], end[1] + 5), 2)
        label = self.font_xs.render("2 米", True, TEXT)
        self.screen.blit(label, (start[0] + 8, start[1] - 20))

    def _draw_nest(self) -> None:
        nest = self.env.nest
        if nest is None:
            return
        if nest.kind == "circle":
            centre = self.to_screen(nest.center)
            pg.draw.circle(self.screen, NEST, centre, int(nest.radius * self.scale))
        else:
            pg.draw.polygon(self.screen, NEST, [self.to_screen(p) for p in nest.corners()])
        label = self.font_xs.render("巢穴 · 猫禁入", True, (150, 112, 50))
        centre = self.to_screen(nest.center)
        self.screen.blit(label, label.get_rect(center=centre))

    def _draw_obstacles(self) -> None:
        for shape in self.env.obstacles:
            if shape.kind == "circle":
                centre = self.to_screen(shape.center)
                radius = int(shape.radius * self.scale)
                pg.draw.circle(self.screen, OBSTACLE, centre, radius)
                pg.draw.circle(self.screen, OBSTACLE_EDGE, centre, radius, 1)
            else:
                points = [self.to_screen(p) for p in shape.corners()]
                pg.draw.polygon(self.screen, OBSTACLE, points)
                pg.draw.polygon(self.screen, OBSTACLE_EDGE, points, 1)

    def _draw_nest_walls(self) -> None:
        # 围墙厚 6 cm，屏幕上不到 3 像素，所以描边加粗到 2 像素才看得清。
        for shape in self.env.nest_walls:
            points = [self.to_screen(p) for p in shape.corners()]
            pg.draw.polygon(self.screen, NEST_WALL, points)
            pg.draw.polygon(self.screen, NEST_WALL, points, 2)

    def _gap_runs_along_y(self, x: float, y: float) -> bool:
        """通道是南北向（穿过东西向的墙）吗？看它左右两侧是否有同高的墙段。"""
        return any(
            shape.kind == "box" and abs(shape.center[1] - y) < 0.3 and abs(shape.center[0] - x) < 2.5
            for shape in self.env.obstacles
        )

    def _draw_gaps(self) -> None:
        for kind, x, y in self.gaps:
            along_y = self._gap_runs_along_y(x, y)
            reach = 0.36
            if along_y:
                a, b = self.to_screen((x, y - reach)), self.to_screen((x, y + reach))
                anchor = self.to_screen((x, y + reach + 0.06))
            else:
                a, b = self.to_screen((x - reach, y)), self.to_screen((x + reach, y))
                anchor = self.to_screen((x + reach + 0.06, y))
            colour = MOUSE_RING if kind == "mouse" else CAT
            self._dashed_line(a, b, colour, 5, 3, 2)
            text = "鼠道 22cm" if kind == "mouse" else "猫门 80cm"
            label = self.font_xs.render(text, True, colour)
            rect = label.get_rect(midbottom=anchor) if along_y else label.get_rect(midleft=anchor)
            rect.clamp_ip(BOARD)
            self.screen.blit(label, rect)

    def _draw_mouse_view(self) -> None:
        """鼠的视野（270°、6 米）：很淡的扇形，正后方留一个缺口 = 盲区。

        此刻看得见猫时描边变成琥珀色——观众能直接看到「猫绕到了背后，鼠没发觉」。
        """
        if not self.show_fov:
            return
        mouse = self.env._prey_position()
        # 环境记下的「视角朝向」：脚本鼠是状态机朝向，学习型鼠是实际运动方向，
        # 和 env 判定「鼠看得见猫」用的是同一个值。
        heading = float(self.env._prey_view_heading)
        half = math.radians(self.config.mouse_fov_deg) / 2.0
        radius = self.config.mouse_view_range * self.scale
        centre = self.to_screen(mouse)
        points = [centre]
        for index in range(41):
            angle = heading - half + 2.0 * half * index / 40
            points.append(
                (
                    centre[0] + math.cos(angle) * radius,
                    centre[1] - math.sin(angle) * radius,
                )
            )
        sees = bool(self.info.get("mouse_sees_cat"))
        fill = (226, 150, 60, 26) if sees else (150, 170, 190, 16)
        edge = (214, 140, 40, 170) if sees else (150, 170, 190, 90)
        self.overlay.set_clip(BOARD)
        pg.draw.polygon(self.overlay, fill, points)
        pg.draw.polygon(self.overlay, edge, points, 1)
        self.overlay.set_clip(None)

    def _draw_fov(self) -> None:
        if not self.show_fov:
            return
        head = self.env._head_position()
        yaw = float(self.data.qpos[self.env._root_yaw])
        half = math.radians(self.config.fov_deg) / 2.0
        radius = self.config.view_range * self.scale
        centre = self.to_screen(head)
        points = [centre]
        for index in range(25):
            angle = yaw - half + 2.0 * half * index / 24
            points.append(
                (
                    centre[0] + math.cos(angle) * radius,
                    centre[1] - math.sin(angle) * radius,
                )
            )
        visible = bool(self.info.get("prey_visible"))
        fill = (46, 196, 160, 64) if visible else (150, 170, 190, 34)
        edge = (46, 196, 160, 170) if visible else (150, 170, 190, 110)
        self.overlay.set_clip(BOARD)
        pg.draw.polygon(self.overlay, fill, points)
        pg.draw.polygon(self.overlay, edge, points, 1)
        self.overlay.set_clip(None)

    def _draw_path(self) -> None:
        points = list(self.path)
        if len(points) < 2:
            return
        total = len(points)
        for index in range(1, total):
            ratio = index / total
            # 越新越深：贴近猫头的一段最清楚，旧轨迹淡出。
            colour = (
                int(250 + (236 - 250) * ratio),
                int(224 + (196 - 224) * ratio),
                int(190 + (150 - 190) * ratio),
            )
            pg.draw.line(
                self.screen,
                colour,
                self.to_screen(points[index - 1]),
                self.to_screen(points[index]),
                2 if ratio > 0.5 else 1,
            )

    def _draw_prey(self) -> None:
        prey = self.env._prey_position()
        centre = self.to_screen(prey)
        radius = max(5, int(self.config.prey_radius * self.scale))
        head = self.env._head_position()
        visible = bool(self.info.get("prey_visible"))

        # 连线：猫看得见 → 红虚线（它此刻的目标）；看不见 → 浅灰虚线（只有观众知道）。
        self._dashed_line(self.to_screen(head), centre, BEARING if visible else (205, 210, 216), 6, 5, 1)

        # 尾巴：朝运动的反方向拖一小段（取环境积分出的实际速度，学习型鼠也适用）。
        velocity = np.asarray(self.env._prey_velocity, dtype=np.float64)
        if float(np.linalg.norm(velocity)) > 1e-3:
            direction = velocity / float(np.linalg.norm(velocity))
            tail = (prey[0] - direction[0] * 0.16, prey[1] - direction[1] * 0.16)
            pg.draw.line(self.screen, MOUSE, self.to_screen(tail), centre, 2)
        pg.draw.circle(self.screen, MOUSE, centre, radius)
        ring = MOUSE_RING if visible else (196, 202, 208)
        pg.draw.circle(self.screen, ring, centre, radius + 3, 1)
        if self.info.get("mouse_sees_cat"):
            # 鼠看得见猫：外圈亮琥珀色（和它视野扇形的描边同色）。
            pg.draw.circle(self.screen, (214, 140, 40), centre, radius + 5, 2)
        if self.info.get("prey_in_nest"):
            pg.draw.circle(self.screen, (214, 160, 60), centre, radius + 6, 2)

    def _draw_cat(self) -> None:
        joints = [self.data.xpos[bid][:2].copy() for bid in self.body_ids]
        screen = [self.to_screen(p) for p in joints]
        body_radius = self.config.segment_radius
        radius = max(5, int(body_radius * self.scale))
        yaw = float(self.data.qpos[self.env._root_yaw])
        if self.config.body_model == "cat":
            origin = joints[0]
            length = max(2.0 * body_radius, self.config.segment_length)
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

            def point(x: float, y: float) -> tuple[int, int]:
                return self.to_screen(
                    (
                        origin[0] + x * cos_yaw - y * sin_yaw,
                        origin[1] + x * sin_yaw + y * cos_yaw,
                    )
                )

            def ellipse(
                x: float,
                y: float,
                width: float,
                height: float,
                colour,
                edge=CAT_EDGE,
            ) -> None:
                points = [
                    point(
                        x + 0.5 * width * math.cos(2.0 * math.pi * index / 32),
                        y + 0.5 * height * math.sin(2.0 * math.pi * index / 32),
                    )
                    for index in range(32)
                ]
                pg.draw.polygon(self.screen, colour, points)
                if edge is not None:
                    pg.draw.polygon(self.screen, edge, points, 1)

            tail = [
                point(-length * 0.38, 0.0),
                point(-length * 0.54, body_radius * 0.18),
                point(-length * 0.67, body_radius * 0.65),
                point(-length * 0.60, body_radius * 1.05),
            ]
            tail_width = max(2, int(body_radius * self.scale * 0.45))
            pg.draw.lines(self.screen, CAT_EDGE, False, tail, tail_width + 2)
            pg.draw.lines(self.screen, CAT, False, tail, tail_width)

            for leg_x in (-length * 0.24, length * 0.24):
                for leg_y in (-body_radius * 0.88, body_radius * 0.88):
                    ellipse(
                        leg_x,
                        leg_y,
                        body_radius * 1.05,
                        body_radius * 0.62,
                        CAT,
                    )

            ellipse(0.0, 0.0, length, 2.0 * body_radius, CAT)
            head_x = length * 0.42
            ellipse(
                head_x,
                0.0,
                body_radius * 1.80,
                body_radius * 1.65,
                HEAD,
            )
            for side in (-1.0, 1.0):
                ear = [
                    point(head_x - body_radius * 0.28, side * body_radius * 0.52),
                    point(head_x + body_radius * 0.25, side * body_radius * 0.52),
                    point(head_x + body_radius * 0.02, side * body_radius * 1.10),
                ]
                pg.draw.polygon(self.screen, HEAD, ear)
                pg.draw.polygon(self.screen, CAT_EDGE, ear, 1)
            ellipse(
                head_x + body_radius * 0.80,
                0.0,
                body_radius * 0.24,
                body_radius * 0.32,
                CAT_EDGE,
                edge=None,
            )
            return

        if len(screen) >= 2:
            pg.draw.lines(self.screen, CAT, False, screen, 2 * radius)
            for point_in_chain in screen[1:]:
                pg.draw.circle(self.screen, CAT, point_in_chain, radius)
        pg.draw.circle(self.screen, HEAD, screen[0], radius)
        pg.draw.circle(self.screen, CAT_EDGE, screen[0], radius + 2, 2)
        tip = (
            screen[0][0] + int(math.cos(yaw) * 1.4 * self.scale),
            screen[0][1] - int(math.sin(yaw) * 1.4 * self.scale),
        )
        pg.draw.line(self.screen, HEAD, screen[0], tip, 3)

    def _dashed_line(self, a, b, colour, dash=6, gap=5, width=1) -> None:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length < 1:
            return
        dx, dy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        travelled = 0.0
        while travelled < length:
            end = min(travelled + dash, length)
            pg.draw.line(
                self.screen,
                colour,
                (a[0] + dx * travelled, a[1] + dy * travelled),
                (a[0] + dx * end, a[1] + dy * end),
                width,
            )
            travelled += dash + gap

    def _result_text(self) -> tuple[str, tuple[int, int, int]]:
        """一局结束时的胜负文案。"""
        steps = int(self.info["steps"])
        prep = int(self.info.get("prep_steps", 0))
        outcome = self.info.get("outcome")
        if outcome == "cat" or (outcome is None and self.info["captures"] > 0):
            return f"猫胜 · 追捕开始后 {steps - prep} 步抓到老鼠", GOOD
        if outcome == "mouse":
            return "鼠胜 · 时间到，猫没抓到", LOSE
        return "本局结束", MUTED

    def _draw_panel(self) -> None:
        pg.draw.rect(self.screen, CARD, PANEL, border_radius=10)
        pg.draw.rect(self.screen, LINE, PANEL, 1, border_radius=10)
        x = PANEL.x + 16
        y = PANEL.y + 14
        self.screen.blit(self.font_title.render("猫抓老鼠 3D", True, TEXT), (x, y))
        self.screen.blit(
            self.font_s.render("MuJoCo 实时物理 · 俯视视图", True, MUTED), (x, y + 32)
        )

        info = self.info
        steps = int(info["steps"])
        limit = int(info.get("episode_step_limit", 0))
        prep = int(info.get("prep_steps", 0))
        distance = float(info["distance_to_prey"])
        collisions = int(info["collisions"])
        state = str(info.get("prey_state") or "—")
        state_cn = STATE_CN.get(state.upper(), state)

        y = PANEL.y + 78
        pg.draw.line(self.screen, LINE, (x, y), (PANEL.right - 16, y), 1)
        y += 12

        self.screen.blit(self.font_s.render("猫的策略（P 切换）", True, MUTED), (x, y))
        self.screen.blit(
            self.font_m.render(self.policy_names[self.policy_mode], True, TEXT), (x, y + 18)
        )
        y += 48

        badge = pg.Rect(x, y, PANEL.w - 32, 36)
        pg.draw.rect(self.screen, (250, 250, 252), badge, border_radius=6)
        self.screen.blit(self.font_s.render("比分  猫 : 鼠", True, MUTED), (x + 10, y + 8))
        score = self.font_b.render(
            f"{self.score['cat']} : {self.score['mouse']}", True, TEXT
        )
        self.screen.blit(score, (PANEL.right - 16 - score.get_width(), y + 4))
        y += 48

        timed = limit > 0
        in_prep = timed and info.get("phase") == "prep"
        learned = self.mouse_mode == "learned"
        if learned:
            state_cn = "学习型鼠"
        else:
            state_cn = STATE_CN.get(state.upper(), state)
            if info.get("prey_in_nest"):
                state_cn += " · 在巢里"
            elif float(info.get("nest_cooldown_remaining") or 0.0) > 0.0:
                state_cn += f" · 离巢冷却 {float(info['nest_cooldown_remaining']):.1f} 秒"
        rows = [
            ("阶段", "准备（猫不能动）" if in_prep else "追捕"),
            ("剩余时间", f"{max(0.0, limit - steps) * self.dt:.1f} 秒" if timed else "不限时"),
            ("本局步数", f"{steps} / {limit}" if timed else str(steps)),
            ("距老鼠（真实）", f"{distance:.2f} m"),
            ("猫看得见老鼠", "看得见" if info.get("prey_visible") else "看不见"),
            ("鼠看得见猫", "看得见" if info.get("mouse_sees_cat") else "看不见"),
            ("老鼠" + ("（M 切换）" if self.learned_mouse is not None else ""), state_cn),
            ("碰撞次数", f"{collisions}"),
            ("转向 / 速度指令", f"{self.last_action[0]:+.2f} / {self.last_action[1]:.2f}"),
        ]
        for label, value in rows:
            self.screen.blit(self.font_s.render(label, True, MUTED), (x, y))
            text = self.font_m.render(value, True, TEXT)
            self.screen.blit(text, (PANEL.right - 16 - text.get_width(), y - 2))
            y += 30
            pg.draw.line(self.screen, (240, 242, 245), (x, y - 6), (PANEL.right - 16, y - 6), 1)

        y += 2
        cat_speed = float(info.get("cat_speed", self.config.max_speed))
        mouse_speed = float(info.get("mouse_speed", self.config.mouse_flee_speed))
        self.screen.blit(
            self.font_xs.render(
                f"速度：猫 {cat_speed:.2f} / 鼠 {mouse_speed:.2f} 米/秒 · "
                f"{'学习型鼠' if learned else '脚本鼠'} · 每帧 {self.speed} 步",
                True, MUTED,
            ),
            (x, y),
        )
        y += 22
        legend = [
            ("青/灰扇形：猫的视野（F 开关）", GOOD),
            ("淡琥珀/灰蓝扇形：鼠的视野，缺口是盲区", (214, 140, 40)),
            ("浅色圆盘 + 深棕短墙：巢穴，只挡猫", NEST_WALL),
            ("浅黄线：猫头走过的路径", (200, 140, 40)),
        ]
        for text, colour in legend:
            self.screen.blit(self.font_xs.render(text, True, colour), (x, y))
            y += 20

        self._button(self.btn_toggle, "继续" if self.paused else "暂停")
        self._button(self.btn_restart, "重新开始（同局）")
        self._button(self.btn_new, "随机生成新一局")

        hint = self.font_s.render(
            "空格 暂停 · R 重开 · N 新局 · P 换猫策略 · M 换老鼠 · F 视野 · ESC 退出",
            True, MUTED,
        )
        self.screen.blit(hint, (BOARD.x, BOARD.bottom + 8))

        now = pg.time.get_ticks() / 1000.0
        if self.paused:
            self._banner("已暂停", MUTED)
        elif self.round_over:
            text, colour = self._result_text()
            self._banner(text, colour)
        elif now < self.flash_until:
            self._banner("抓到老鼠！", GOOD)
        elif in_prep:
            self._banner(f"准备阶段 · 猫不能动 · 剩余 {(prep - steps) * self.dt:.1f} 秒", WARN)
        else:
            self._banner("追捕中…", WARN)

    def _button(self, rect: pg.Rect, label: str) -> None:
        hover = rect.collidepoint(pg.mouse.get_pos())
        pg.draw.rect(self.screen, (240, 253, 250) if hover else (248, 250, 252), rect, border_radius=8)
        pg.draw.rect(self.screen, GOOD if hover else LINE, rect, 1, border_radius=8)
        text = self.font_m.render(label, True, GOOD if hover else TEXT)
        self.screen.blit(text, text.get_rect(center=rect.center))

    def _banner(self, text: str, colour) -> None:
        surface = self.font_big.render(text, True, colour)
        rect = surface.get_rect(center=(BOARD.centerx, BOARD.y + 34))
        pad = pg.Rect(rect.x - 16, rect.y - 8, rect.w + 32, rect.h + 16)
        pg.draw.rect(self.screen, (255, 255, 255), pad, border_radius=10)
        pg.draw.rect(self.screen, colour, pad, 1, border_radius=10)
        self.screen.blit(surface, rect)

    # ---------- 交互 ----------

    def handle(self, event: pg.event.Event) -> None:
        if event.type == pg.QUIT:
            self.running = False
        elif event.type == pg.KEYDOWN:
            if event.key == pg.K_ESCAPE:
                self.running = False
            elif event.key == pg.K_SPACE:
                self.paused = not self.paused
            elif event.key == pg.K_r:
                self._reset(self.seed)
            elif event.key == pg.K_n:
                self._reset(random.randrange(1_000_000))
            elif event.key == pg.K_p:
                modes = [m for m in ("genome", "instinct") if m in self.weights]
                self.policy_mode = modes[(modes.index(self.policy_mode) + 1) % len(modes)]
            elif event.key == pg.K_m and self.learned_mouse is not None:
                self.mouse_mode = "script" if self.mouse_mode == "learned" else "learned"
            elif event.key == pg.K_f:
                self.show_fov = not self.show_fov
            elif event.key in (pg.K_1, pg.K_2, pg.K_3):
                self.speed = event.key - pg.K_0
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            if self.btn_toggle.collidepoint(event.pos):
                self.paused = not self.paused
            elif self.btn_restart.collidepoint(event.pos):
                self._reset(self.seed)
            elif self.btn_new.collidepoint(event.pos):
                self._reset(random.randrange(1_000_000))

    def run(self, max_frames: int | None = None, screenshot: str | None = None) -> int:
        frames = 0
        while self.running:
            for event in pg.event.get():
                self.handle(event)
            if not self.paused:
                for _ in range(self.speed):
                    self.step()
            self.draw()
            frames += 1
            if screenshot and frames == max_frames:
                pg.image.save(self.screen, screenshot)
                print(f"screenshot written to {screenshot}")
            if max_frames is not None and frames >= max_frames:
                break
            if max_frames is None:
                self.clock.tick(FPS)  # 自检截图时不限帧率，尽快跑完
        pg.quit()
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("genome", "instinct"), default="genome")
    parser.add_argument("--genome", type=Path, default=None,
                        help="猫基因文件；不给则自动找共进化猫，其次进化猫")
    parser.add_argument("--mouse", choices=("script", "learned"), default="script",
                        help="script=内置脚本鼠；learned=共进化训练出的鼠")
    parser.add_argument("--mouse-genome", type=Path, default=None,
                        help="鼠基因文件；不给则自动找共进化目录下的鼠基因")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--speed", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--max-frames", type=int, default=None, help="只跑 N 帧（自检用）")
    parser.add_argument("--screenshot", default=None, help="在第 N 帧保存截图（自检用）")
    args = parser.parse_args()
    demo = Demo(
        policy=args.policy, seed=args.seed, speed=args.speed, genome=args.genome,
        mouse=args.mouse, mouse_genome=args.mouse_genome,
    )
    return demo.run(max_frames=args.max_frames, screenshot=args.screenshot)


if __name__ == "__main__":
    raise SystemExit(main())
