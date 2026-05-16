from __future__ import annotations

import math
from dataclasses import dataclass

from src.arena.types import Vec2


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def left(self) -> float:
        return self.x

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def top(self) -> float:
        return self.y

    @property
    def bottom(self) -> float:
        return self.y + self.height

    def contains_point(self, point: Vec2) -> bool:
        return self.left <= point.x <= self.right and self.top <= point.y <= self.bottom

    def intersects_circle(self, center: Vec2, radius: float) -> bool:
        closest_x = min(max(center.x, self.left), self.right)
        closest_y = min(max(center.y, self.top), self.bottom)
        dx = center.x - closest_x
        dy = center.y - closest_y
        return dx * dx + dy * dy <= radius * radius


def distance(a: Vec2, b: Vec2) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def segment_point_distance(a: Vec2, b: Vec2, p: Vec2) -> float:
    dx = b.x - a.x
    dy = b.y - a.y
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return distance(a, p)
    t = max(0.0, min(1.0, ((p.x - a.x) * dx + (p.y - a.y) * dy) / length_sq))
    projection = Vec2(a.x + t * dx, a.y + t * dy)
    return distance(projection, p)


def segment_intersects_rect(a: Vec2, b: Vec2, rect: Rect) -> bool:
    if rect.contains_point(a) or rect.contains_point(b):
        return True
    corners = [
        Vec2(rect.left, rect.top),
        Vec2(rect.right, rect.top),
        Vec2(rect.right, rect.bottom),
        Vec2(rect.left, rect.bottom),
    ]
    edges = list(zip(corners, corners[1:] + corners[:1]))
    return any(_segments_intersect(a, b, edge_a, edge_b) for edge_a, edge_b in edges)


def _segments_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool:
    def orient(p: Vec2, q: Vec2, r: Vec2) -> float:
        return (q.y - p.y) * (r.x - q.x) - (q.x - p.x) * (r.y - q.y)

    def on_segment(p: Vec2, q: Vec2, r: Vec2) -> bool:
        return (
            min(p.x, r.x) <= q.x <= max(p.x, r.x)
            and min(p.y, r.y) <= q.y <= max(p.y, r.y)
        )

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    eps = 1e-9

    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    if abs(o1) < eps and on_segment(a, c, b):
        return True
    if abs(o2) < eps and on_segment(a, d, b):
        return True
    if abs(o3) < eps and on_segment(c, a, d):
        return True
    if abs(o4) < eps and on_segment(c, b, d):
        return True
    return False
