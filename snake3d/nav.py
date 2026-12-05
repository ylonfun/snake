"""栅格导航：把掩体和巢穴围墙画进栅格，A* 找路，再把路径变成 (转向, 速度)。

猫看不见鼠时只知道自己的位置和朝向（观测前 4 维），地图是静态的，所以
「从哪里能走到哪里」可以离线算一次。巡游脚本此前只会「朝目标点走 + 让路」，
遇到凹形掩体（竖墙后的口袋）会被钉住；这里先把掩体按安全边距膨胀进栅格，
路径保证与掩体保持距离，跟随器只做「朝下一个路点转、走」。

单位米。栅格边长 0.25 m、膨胀 0.45 m（猫身半宽 0.12 + 原地对准时头扫出的半径 0.35）。
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .config import CatMouseConfig
from .geometry import Shape

CELL = 0.25
MARGIN = 0.45
_NEIGHBOURS = tuple(
    (di, dj, math.hypot(di, dj))
    for di in (-1, 0, 1)
    for dj in (-1, 0, 1)
    if di != 0 or dj != 0
)


class NavMap:
    """静态通行栅格：`free[i, j]` 表示以格心为中心、膨胀 `margin` 后的圆不碰掩体。"""

    def __init__(
        self,
        shapes: list[Shape] | tuple[Shape, ...],
        half_size: float,
        cell: float = CELL,
        margin: float = MARGIN,
    ) -> None:
        self.cell = float(cell)
        self.margin = float(margin)
        self.half = float(half_size)
        self.n = int(round(2.0 * half_size / cell))
        self.free = np.ones((self.n, self.n), dtype=bool)
        xs = -half_size + (np.arange(self.n) + 0.5) * cell
        for i, x in enumerate(xs):
            for j, y in enumerate(xs):
                if abs(x) > half_size - margin or abs(y) > half_size - margin:
                    self.free[i, j] = False
                    continue
                for shape in shapes:
                    if shape.signed_distance((x, y)) <= margin:
                        self.free[i, j] = False
                        break

    @classmethod
    def from_config(cls, config: CatMouseConfig) -> "NavMap":
        """按配置建图（掩体来自环境），建完即关闭环境。"""
        from .env import CatMouseEnv  # 延迟导入：env 依赖 mujoco

        env = CatMouseEnv(config)
        try:
            return cls(env.obstacles + env.nest_walls, config.arena_half_size)
        finally:
            env.close()

    # ---------- 坐标 ----------
    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        i = int(math.floor((x + self.half) / self.cell))
        j = int(math.floor((y + self.half) / self.cell))
        return (
            min(max(i, 0), self.n - 1),
            min(max(j, 0), self.n - 1),
        )

    def center_of(self, i: int, j: int) -> tuple[float, float]:
        return (
            -self.half + (i + 0.5) * self.cell,
            -self.half + (j + 0.5) * self.cell,
        )

    def is_free(self, x: float, y: float) -> bool:
        return bool(self.free[self.cell_of(x, y)])

    def nearest_free(self, x: float, y: float) -> tuple[int, int]:
        """最近的空闲格心（螺旋向外找）；找不到返回原格。"""
        i, j = self.cell_of(x, y)
        if self.free[i, j]:
            return (i, j)
        for radius in range(1, self.n):
            for di in range(-radius, radius + 1):
                for dj in (-radius, radius):
                    for ii, jj in ((i + di, j + dj), (i + dj, j + di)):
                        if 0 <= ii < self.n and 0 <= jj < self.n and self.free[ii, jj]:
                            return (ii, jj)
        return (i, j)

    def segment_free(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        """线段 a→b 上的采样点是否全在空闲格里（步长半个格）。"""
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        count = max(1, int(math.ceil(length / (0.5 * self.cell))))
        for k in range(count + 1):
            t = k / count
            if not self.is_free(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t):
                return False
        return True

    # ---------- 搜索 ----------
    def astar(self, start: tuple[float, float], goal: tuple[float, float]) -> list[tuple[float, float]]:
        """A*（八连通，对角穿角禁止），返回做过去弯的世界坐标路点；不可达返回 []。"""
        si, sj = self.nearest_free(*start)
        gi, gj = self.nearest_free(*goal)
        if not self.free[si, sj] or not self.free[gi, gj]:
            return []
        if (si, sj) == (gi, gj):
            return [self.center_of(si, sj)]
        open_heap: list[tuple[float, int, int]] = [(0.0, si, sj)]
        came: dict[tuple[int, int], tuple[int, int]] = {}
        g_cost = {(si, sj): 0.0}

        def heuristic(i: int, j: int) -> float:
            dx, dy = abs(i - gi), abs(j - gj)
            return (dx + dy) + (math.sqrt(2.0) - 2.0) * min(dx, dy)

        while open_heap:
            _, i, j = heapq.heappop(open_heap)
            if (i, j) == (gi, gj):
                break
            for di, dj, step in _NEIGHBOURS:
                ni, nj = i + di, j + dj
                if not (0 <= ni < self.n and 0 <= nj < self.n) or not self.free[ni, nj]:
                    continue
                if di != 0 and dj != 0 and not (self.free[i + di, j] and self.free[i, j + dj]):
                    continue  # 不从两个格的夹缝里斜穿
                cost = g_cost[(i, j)] + step
                if cost < g_cost.get((ni, nj), math.inf):
                    g_cost[(ni, nj)] = cost
                    came[(ni, nj)] = (i, j)
                    heapq.heappush(open_heap, (cost + self.cell * heuristic(ni, nj), ni, nj))
        if (gi, gj) not in came:
            return []
        cells = [(gi, gj)]
        while cells[-1] != (si, sj):
            cells.append(came[cells[-1]])
        cells.reverse()
        points = [self.center_of(i, j) for i, j in cells]
        return self.smooth(points)

    def smooth(self, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """贪心跳过被视线直连的路点。"""
        if len(points) <= 2:
            return points
        out = [points[0]]
        index = 0
        while index < len(points) - 1:
            best = index + 1
            for probe in range(len(points) - 1, index, -1):
                if self.segment_free(points[index], points[probe]):
                    best = probe
                    break
            out.append(points[best])
            index = best
        return out


class PathFollower:
    """沿路点走：朝向误差大就原地对准，否则带速修正；到达最后一个路点后报「到了」。"""

    def __init__(self, nav: NavMap, arrive_radius: float = 0.35) -> None:
        self.nav = nav
        self.arrive_radius = float(arrive_radius)
        self.waypoints: list[tuple[float, float]] = []
        self.index = 0
        self.stall_steps = 0
        self._best_distance = math.inf

    @property
    def active(self) -> bool:
        return bool(self.waypoints) and self.index < len(self.waypoints)

    def plan(self, start: tuple[float, float], goal: tuple[float, float]) -> bool:
        self.waypoints = self.nav.astar(start, goal)
        self.index = 0
        self.stall_steps = 0
        self._best_distance = math.inf
        return bool(self.waypoints)

    @staticmethod
    def wrap(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def step(self, x: float, y: float, yaw: float) -> tuple[float, float, bool]:
        """返回 (转向 ∈ [-1, 1], 速度 ∈ [0, 1], 是否到达)。"""
        if not self.active:
            return (0.0, 0.0, True)
        wx, wy = self.waypoints[self.index]
        distance = math.hypot(wx - x, wy - y)
        improved = distance < self._best_distance - 1e-3
        self._best_distance = min(self._best_distance, distance)
        self.stall_steps = 0 if improved else self.stall_steps + 1
        if distance <= self.arrive_radius:
            self.index += 1
            self._best_distance = math.inf
            self.stall_steps = 0
            if not self.active:
                return (0.0, 0.0, True)
            wx, wy = self.waypoints[self.index]
        err = self.wrap(math.atan2(wy - y, wx - x) - yaw)
        if abs(err) > 0.6:
            return (float(np.clip(2.0 * err, -1.0, 1.0)), 0.0, False)
        speed = 1.0 if abs(err) < 0.3 else 0.7
        return (float(np.clip(2.5 * err, -1.0, 1.0)), speed, False)
