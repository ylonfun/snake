"""平面几何：二维形状的包含 / 距离 / 射线求交 / 圆推出（纯函数，无第三方依赖）。

环境的雷达净空、视线遮挡、鼠的碰撞与离巢门控，俯视演示的绘制，以及地图自检，
共用这一套精确形状；不再用「外接圆」近似细长墙体（那会让视线和出生点判定失真）。

所有形状都指地面平面（x-y），单位米。box 可以带旋转（`yaw`，绕 z 轴，弧度）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Shape:
    """地面平面上的凸形状：轴对齐或带旋转的矩形（box），或圆（circle）。"""

    kind: str  # "box" | "circle"
    center: tuple[float, float]
    half: tuple[float, float] = (0.0, 0.0)  # box 的半边长
    radius: float = 0.0  # circle 的半径
    yaw: float = 0.0  # box 绕 z 轴的旋转角

    def __post_init__(self) -> None:
        if self.kind not in ("box", "circle"):
            raise ValueError("shape kind must be 'box' or 'circle'")

    @staticmethod
    def box(
        center: tuple[float, float],
        half: tuple[float, float],
        yaw: float = 0.0,
    ) -> "Shape":
        return Shape("box", (float(center[0]), float(center[1])),
                     (float(half[0]), float(half[1])), yaw=float(yaw))

    @staticmethod
    def circle(center: tuple[float, float], radius: float) -> "Shape":
        return Shape("circle", (float(center[0]), float(center[1])), radius=float(radius))

    def to_local(self, point: tuple[float, float] | list[float]) -> tuple[float, float]:
        dx = point[0] - self.center[0]
        dy = point[1] - self.center[1]
        if self.kind != "box" or abs(self.yaw) < 1e-12:
            return (dx, dy)
        cos_yaw, sin_yaw = math.cos(self.yaw), math.sin(self.yaw)
        return (cos_yaw * dx + sin_yaw * dy, -sin_yaw * dx + cos_yaw * dy)

    def to_world(self, point: tuple[float, float]) -> tuple[float, float]:
        if self.kind != "box" or abs(self.yaw) < 1e-12:
            return (self.center[0] + point[0], self.center[1] + point[1])
        cos_yaw, sin_yaw = math.cos(self.yaw), math.sin(self.yaw)
        return (
            self.center[0] + cos_yaw * point[0] - sin_yaw * point[1],
            self.center[1] + sin_yaw * point[0] + cos_yaw * point[1],
        )

    def signed_distance(self, point: tuple[float, float] | list[float]) -> float:
        """点到形状边界的有符号距离：外部为正、内部为负。"""
        if self.kind == "circle":
            return math.hypot(point[0] - self.center[0], point[1] - self.center[1]) - self.radius
        qx, qy = self.to_local(point)
        dx = abs(qx) - self.half[0]
        dy = abs(qy) - self.half[1]
        outside = math.hypot(max(dx, 0.0), max(dy, 0.0))
        inside = min(max(dx, dy), 0.0)
        return outside + inside

    def contains_point(
        self, point: tuple[float, float] | list[float], margin: float = 0.0
    ) -> bool:
        return self.signed_distance(point) <= margin

    def contains_circle(
        self, point: tuple[float, float] | list[float], radius: float
    ) -> bool:
        """圆（圆心 point、半径 radius）与形状是否相交或包含。"""
        return self.signed_distance(point) <= radius

    def ray_hit(
        self,
        origin: tuple[float, float],
        direction: tuple[float, float],
    ) -> float | None:
        """射线与形状的最近交点距离；起点在形状内返回 0.0，不相交返回 None。

        `direction` 必须是单位向量。
        """
        if self.kind == "circle":
            fx = origin[0] - self.center[0]
            fy = origin[1] - self.center[1]
            a = direction[0] * direction[0] + direction[1] * direction[1]
            if a < 1e-12:
                return None
            b = 2.0 * (fx * direction[0] + fy * direction[1])
            c = fx * fx + fy * fy - self.radius * self.radius
            disc = b * b - 4.0 * a * c
            if disc < 0.0:
                return None
            root = math.sqrt(disc)
            near = (-b - root) / (2.0 * a)
            far = (-b + root) / (2.0 * a)
            if far < 0.0:
                return None
            return 0.0 if near <= 0.0 else near

        ox, oy = self.to_local(origin)
        if abs(self.yaw) > 1e-12:
            cos_yaw, sin_yaw = math.cos(self.yaw), math.sin(self.yaw)
            dx = cos_yaw * direction[0] + sin_yaw * direction[1]
            dy = -sin_yaw * direction[0] + cos_yaw * direction[1]
        else:
            dx, dy = direction
        t_min, t_max = -math.inf, math.inf
        for start, delta, bound in ((ox, dx, self.half[0]), (oy, dy, self.half[1])):
            if abs(delta) < 1e-12:
                if abs(start) > bound:
                    return None
                continue
            first = (-bound - start) / delta
            second = (bound - start) / delta
            if first > second:
                first, second = second, first
            t_min = max(t_min, first)
            t_max = min(t_max, second)
            if t_min > t_max:
                return None
        if t_max < 0.0:
            return None
        return 0.0 if t_min <= 0.0 else t_min

    def pushout(
        self, point: tuple[float, float], radius: float
    ) -> tuple[float, float] | None:
        """把圆（圆心 point、半径 radius）推出形状所需的最小位移（世界系）。

        不相交返回 None。用于鼠的运动学碰撞：鼠是 mocap 刚体，物理引擎不会
        替它挡墙，必须在环境层自己推出。
        """
        if self.kind == "circle":
            dx = point[0] - self.center[0]
            dy = point[1] - self.center[1]
            distance = math.hypot(dx, dy)
            need = radius + self.radius
            if distance >= need:
                return None
            if distance < 1e-9:
                return (need, 0.0)
            scale = (need - distance) / distance
            return (dx * scale, dy * scale)

        qx, qy = self.to_local(point)
        half_x, half_y = self.half
        nearest_x = min(max(qx, -half_x), half_x)
        nearest_y = min(max(qy, -half_y), half_y)
        edge_x = qx - nearest_x
        edge_y = qy - nearest_y
        edge_distance = math.hypot(edge_x, edge_y)
        if edge_distance > 1e-9:
            if edge_distance >= radius:
                return None
            scale = (radius - edge_distance) / edge_distance
            local = (edge_x * scale, edge_y * scale)
        else:
            # 圆心在矩形内部：沿最近的一条面推出去，再加圆半径。
            to_x = half_x - abs(qx)
            to_y = half_y - abs(qy)
            if to_x <= to_y:
                sign = 1.0 if qx >= 0.0 else -1.0
                local = (sign * (half_x + radius) - qx, 0.0)
            else:
                sign = 1.0 if qy >= 0.0 else -1.0
                local = (0.0, sign * (half_y + radius) - qy)
        if self.kind != "box" or abs(self.yaw) < 1e-12:
            return local
        cos_yaw, sin_yaw = math.cos(self.yaw), math.sin(self.yaw)
        # 位移只旋转、平移为零（2026-12-04 勘误：此前误把「推出后的世界坐标点」当位移返回，
        # 鼠一碰到矩形掩体就被弹到「位置 + 该点」，见 CHANGES 第 41 节）。
        return (cos_yaw * local[0] - sin_yaw * local[1], sin_yaw * local[0] + cos_yaw * local[1])

    def corners(self) -> list[tuple[float, float]]:
        """矩形的四个顶点（世界系，逆时针），供绘制使用。圆返回空列表。"""
        if self.kind == "circle":
            return []
        half_x, half_y = self.half
        return [
            self.to_world((sx * half_x, sy * half_y))
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]


def segment_blocked(
    shapes: list[Shape] | tuple[Shape, ...],
    start: tuple[float, float],
    end: tuple[float, float],
) -> bool:
    """线段 start→end 是否被任一形状挡住（用于视线遮挡）。"""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return False
    direction = (dx / length, dy / length)
    for shape in shapes:
        hit = shape.ray_hit(start, direction)
        if hit is not None and 0.0 <= hit < length:
            return True
    return False


def nearest_ray_hit(
    shapes: list[Shape] | tuple[Shape, ...],
    origin: tuple[float, float],
    direction: tuple[float, float],
    max_range: float,
) -> float:
    """沿射线返回到最近形状的距离；起点在形状内记 0；没有命中返回 `max_range`。"""
    best = max_range
    for shape in shapes:
        hit = shape.ray_hit(origin, direction)
        if hit is not None and 0.0 <= hit < best:
            best = hit
    return best


def yaw_from_quaternion(quaternion) -> float:
    """从 MuJoCo 四元数 (w, x, y, z) 取绕 z 轴的旋转角。"""
    w, x, y, z = (float(value) for value in quaternion)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
