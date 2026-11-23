"""俯视实时演示：看训练好的策略在 MuJoCo 追鼠场景里跑。

打开即自动随机开局并开始追捕；窗口右侧显示得分、步数、捕获情况、
距目标距离、老鼠状态与当前动作，地面上画出蛇头走过的决策路径。

用法：
    python demo_pursuit.py                 # 双击「启动追鼠演示.bat」等价
    python demo_pursuit.py --policy instinct
    python demo_pursuit.py --seed 42

操作：
    空格 / 点击按钮   开始·暂停
    R                重新开始（同一局，同样的出生位置）
    N                随机生成新一局
    P                切换策略（训练基因 / 内置本能）
    1 / 2 / 3        每帧走 1 / 2 / 3 个物理步（速度）
    ESC              退出
"""

from __future__ import annotations

import argparse
import math
import random
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import pygame as pg

from snake3d.config import Snake3DConfig, observation_dim, stage_overrides
from snake3d.env import Snake3DEnv
from snake3d.evolve import _instinct_genome, _policy_action, load_genome

ROOT = Path(__file__).resolve().parent
DEFAULT_GENOME = ROOT / "artifacts" / "evolution_mouse_spine" / "best_genome.npz"

WIDTH, HEIGHT = 1120, 820
BOARD = pg.Rect(24, 24, 760, 760)
PANEL = pg.Rect(800, 24, 296, 760)
FPS = 20

BG = (245, 246, 248)
BOARD_BG = (232, 238, 228)
GRID = (214, 222, 210)
WALL = (107, 114, 128)
OBSTACLE = (156, 163, 175)
OBSTACLE_EDGE = (107, 114, 128)
SNAKE = (21, 128, 61)
SNAKE_EDGE = (6, 78, 59)
HEAD = (6, 95, 70)
PREY = (220, 38, 38)
PREY_RING = (248, 113, 113)
NEST = (217, 180, 140)
PATH = (217, 119, 6)
BEARING = (239, 68, 68)
TEXT = (27, 32, 40)
MUTED = (95, 107, 122)
LINE = (226, 230, 235)
CARD = (255, 255, 255)
GOOD = (15, 118, 110)
GOOD_BG = (230, 244, 241)
WARN = (180, 83, 9)

STATE_CN = {
    "WANDER": "游荡",
    "ALERT": "警觉",
    "FLEE": "逃跑",
    "RETURN": "返巢",
    "REST": "休息",
}


def make_font(size: int, bold: bool = False) -> pg.font.Font:
    return pg.font.SysFont("microsoftyahei,simhei,notosanscjksc,arial", size, bold=bold)


class Demo:
    def __init__(self, policy: str = "genome", seed: int | None = None, speed: int = 1):
        pg.init()
        pg.display.set_caption("Snake3D 追鼠演示")
        self.screen = pg.display.set_mode((WIDTH, HEIGHT))
        self.clock = pg.time.Clock()
        self.font_s = make_font(14)
        self.font_m = make_font(17)
        self.font_b = make_font(21, bold=True)
        self.font_title = make_font(25, bold=True)
        self.font_big = make_font(30, bold=True)

        self.config = Snake3DConfig(**stage_overrides("full"), prey_type="mouse")
        self.env = Snake3DEnv(self.config)
        self.arena = self.config.arena_half_size
        self.scale = BOARD.w / (2.0 * self.arena)
        self.model = self.env.model
        self.data = self.env.data

        self.policy_mode = policy
        self.weights: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "instinct": _instinct_genome(observation_dim(self.config))
        }
        try:
            self.weights["genome"] = load_genome(DEFAULT_GENOME, self.config)
        except Exception as exc:  # 没有权重也要能演示
            print(f"[warn] 训练权重不可用（{exc}），回退到内置本能")
            if self.policy_mode == "genome":
                self.policy_mode = "instinct"
        if self.policy_mode not in self.weights:
            self.policy_mode = "instinct"

        self.body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"segment_{index}")
            for index in range(self.config.n_segments)
        ]
        self.obstacles = self._collect_obstacles()

        self.seed = seed if seed is not None else random.randrange(1_000_000)
        self.path: deque[np.ndarray] = deque(maxlen=700)
        self.paused = False
        self.speed = max(1, min(3, speed))
        self.last_action = np.zeros(2, dtype=np.float32)
        self.last_captures = 0
        self.flash_until = 0.0
        self.running = True
        self._reset(self.seed)

        self.btn_toggle = pg.Rect(PANEL.x + 16, 600, PANEL.w - 32, 46)
        self.btn_restart = pg.Rect(PANEL.x + 16, 654, PANEL.w - 32, 46)
        self.btn_new = pg.Rect(PANEL.x + 16, 708, PANEL.w - 32, 46)

    # ---------- 环境 ----------

    def _collect_obstacles(self) -> list[tuple[str, np.ndarray, tuple[float, ...]]]:
        shapes = []
        for gid in self.env._obstacle_geoms:
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith("wall_"):
                continue
            pos = self.data.geom_xpos[gid][:2].copy()
            if self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
                size = tuple(float(v) for v in self.model.geom_size[gid][:2])
                shapes.append(("box", pos, size))
            else:
                shapes.append(("circle", pos, (float(self.model.geom_size[gid][0]),)))
        return shapes

    def _reset(self, seed: int) -> None:
        self.seed = int(seed)
        self.obs, self.info = self.env.reset(seed=self.seed, randomize_spawn=True)
        self.path.clear()
        self.path.append(self.env._head_position().copy())
        self.last_captures = int(self.info["captures"])
        self.flash_until = 0.0
        self.last_action = np.zeros(2, dtype=np.float32)

    def _act(self) -> np.ndarray:
        weights, bias = self.weights[self.policy_mode]
        return _policy_action(weights, bias, self.obs, self.config)

    def step(self) -> None:
        self.last_action = self._act()
        self.obs, _, terminated, truncated, self.info = self.env.step(self.last_action)
        self.path.append(self.env._head_position().copy())
        if int(self.info["captures"]) > self.last_captures:
            self.last_captures = int(self.info["captures"])
            self.flash_until = pg.time.get_ticks() / 1000.0 + 1.0
        if terminated or truncated:
            self._reset(random.randrange(1_000_000))

    # ---------- 坐标 ----------

    def to_screen(self, point) -> tuple[int, int]:
        x = BOARD.x + (float(point[0]) + self.arena) * self.scale
        y = BOARD.y + (self.arena - float(point[1])) * self.scale
        return int(round(x)), int(round(y))

    # ---------- 绘制 ----------

    def draw(self) -> None:
        self.screen.fill(BG)
        self._draw_board()
        self._draw_obstacles()
        self._draw_path()
        self._draw_prey()
        self._draw_snake()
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

        if self.env.mouse is not None:
            centre = self.to_screen(self.config.mouse_nest_center)
            radius = int(self.config.mouse_nest_radius * self.scale)
            pg.draw.circle(self.screen, NEST, centre, radius, 0)
            pg.draw.circle(self.screen, OBSTACLE_EDGE, centre, radius, 1)

    def _draw_obstacles(self) -> None:
        for kind, pos, size in self.obstacles:
            if kind == "box":
                centre = self.to_screen(pos)
                half_w = int(size[0] * self.scale)
                half_h = int(size[1] * self.scale)
                rect = pg.Rect(centre[0] - half_w, centre[1] - half_h, 2 * half_w, 2 * half_h)
                pg.draw.rect(self.screen, OBSTACLE, rect, border_radius=3)
                pg.draw.rect(self.screen, OBSTACLE_EDGE, rect, 1, border_radius=3)
            else:
                centre = self.to_screen(pos)
                pg.draw.circle(self.screen, OBSTACLE, centre, int(size[0] * self.scale))
                pg.draw.circle(self.screen, OBSTACLE_EDGE, centre, int(size[0] * self.scale), 1)

    def _draw_path(self) -> None:
        points = list(self.path)
        if len(points) < 2:
            return
        total = len(points)
        for index in range(1, total):
            ratio = index / total
            # 越新越深：贴近蛇头的一段最清楚，旧轨迹淡出。
            colour = (
                int(250 + (180 - 250) * ratio),
                int(204 + (83 - 204) * ratio),
                int(21 + (9 - 21) * ratio),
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
        pg.draw.circle(self.screen, PREY, centre, radius)
        pg.draw.circle(self.screen, PREY_RING, centre, radius + 3, 1)

        head = self.env._head_position()
        a, b = self.to_screen(head), centre
        self._dashed_line(a, b, BEARING, 6, 5, 1)

    def _draw_snake(self) -> None:
        joints = [self.data.xpos[bid][:2].copy() for bid in self.body_ids]
        screen = [self.to_screen(p) for p in joints]
        width = max(4, int(2 * self.config.segment_radius * self.scale))
        if len(screen) >= 2:
            pg.draw.lines(self.screen, SNAKE, False, screen, width)
        radius = max(4, int(self.config.segment_radius * self.scale))
        for point in screen[1:]:
            pg.draw.circle(self.screen, SNAKE, point, radius)
        pg.draw.circle(self.screen, SNAKE_EDGE, screen[0], radius + 2)
        pg.draw.circle(self.screen, HEAD, screen[0], radius)
        yaw = float(self.data.qpos[self.env._root_yaw])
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

    def _draw_panel(self) -> None:
        pg.draw.rect(self.screen, CARD, PANEL, border_radius=10)
        pg.draw.rect(self.screen, LINE, PANEL, 1, border_radius=10)
        x = PANEL.x + 16
        y = PANEL.y + 14
        self.screen.blit(self.font_title.render("Snake3D 追鼠演示", True, TEXT), (x, y))
        self.screen.blit(
            self.font_s.render("MuJoCo 实时物理 · 俯视视图", True, MUTED), (x, y + 32)
        )

        captures = int(self.info["captures"])
        steps = int(self.info["steps"])
        capture_steps = list(self.info["capture_steps"])
        distance = float(self.info["distance_to_prey"])
        collisions = int(self.info["collisions"])
        state = str(self.info.get("prey_state", "—"))
        state_cn = STATE_CN.get(state.upper(), state)

        y = PANEL.y + 78
        pg.draw.line(self.screen, LINE, (x, y), (PANEL.right - 16, y), 1)
        y += 12

        policy_name = "训练权重 best_genome.npz" if self.policy_mode == "genome" else "内置追食本能"
        self.screen.blit(self.font_s.render("策略", True, MUTED), (x, y))
        self.screen.blit(self.font_m.render(policy_name, True, TEXT), (x, y + 18))
        y += 48

        success = captures > 0
        badge = pg.Rect(x, y, PANEL.w - 32, 34)
        pg.draw.rect(self.screen, GOOD_BG if success else (250, 250, 252), badge, border_radius=6)
        label = f"已捕获 {captures} 只" if success else "追捕中 · 尚未捕获"
        self.screen.blit(
            self.font_m.render(label, True, GOOD if success else WARN), (x + 10, y + 7)
        )
        y += 46

        rows = [
            ("得分（捕获数）", f"{captures}"),
            ("步数", f"{steps}"),
            ("首次捕获", f"{capture_steps[0]} 步" if capture_steps else "—"),
            ("距目标", f"{distance:.2f} m"),
            ("碰撞次数", f"{collisions}"),
            ("老鼠状态", state_cn),
            ("转向 / 速度指令", f"{self.last_action[0]:+.2f} / {self.last_action[1]:.2f}"),
        ]
        for label, value in rows:
            self.screen.blit(self.font_s.render(label, True, MUTED), (x, y))
            text = self.font_m.render(value, True, TEXT)
            self.screen.blit(text, (PANEL.right - 16 - text.get_width(), y - 2))
            y += 30
            pg.draw.line(self.screen, (240, 242, 245), (x, y - 6), (PANEL.right - 16, y - 6), 1)

        y += 4
        self.screen.blit(self.font_s.render("黄线：蛇头走过的决策路径", True, PATH), (x, y))
        self.screen.blit(self.font_s.render("红虚线：当前目标方向", True, BEARING), (x, y + 20))
        self.screen.blit(
            self.font_s.render(f"速度：每帧 {self.speed} 步", True, MUTED), (x, y + 44)
        )

        toggle_label = "继续" if self.paused else "暂停"
        self._button(self.btn_toggle, toggle_label)
        self._button(self.btn_restart, "重新开始（同局）")
        self._button(self.btn_new, "随机生成新一局")

        hint = self.font_s.render("空格 暂停 · R 重开 · N 新局 · P 换策略 · ESC 退出", True, MUTED)
        self.screen.blit(hint, (BOARD.x, BOARD.bottom + 8))

        if self.paused:
            self._banner("已暂停", MUTED)
        elif pg.time.get_ticks() / 1000.0 < self.flash_until:
            self._banner("捕获 +1", GOOD)
        elif success:
            self._banner(f"已捕获 {captures} 只 · 首次 {capture_steps[0]} 步", GOOD)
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
        pg.draw.rect(self.screen, LINE, pad, 1, border_radius=10)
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
            self.clock.tick(FPS)
        pg.quit()
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("genome", "instinct"), default="genome")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--speed", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--max-frames", type=int, default=None, help="只跑 N 帧（自检用）")
    parser.add_argument("--screenshot", default=None, help="在第 N 帧保存截图（自检用）")
    args = parser.parse_args()
    demo = Demo(policy=args.policy, seed=args.seed, speed=args.speed)
    return demo.run(max_frames=args.max_frames, screenshot=args.screenshot)


if __name__ == "__main__":
    raise SystemExit(main())
