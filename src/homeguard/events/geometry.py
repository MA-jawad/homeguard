"""Small 2-D geometry for zones and lines. Coordinates are normalised to the frame (0..1), so a
zone drawn once still fits if the camera's resolution changes."""

from __future__ import annotations

from collections.abc import Sequence

Point = tuple[float, float]


def point_in_polygon(p: Point, polygon: Sequence[Point]) -> bool:
    """Ray casting: shoot a ray to the right of p and count how many polygon edges it crosses.
    An odd count means p is inside. Works for any simple polygon (convex or not)."""
    x, y = p
    inside = False
    n = len(polygon)
    for i in range(n):
        (x1, y1), (x2, y2) = polygon[i], polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):  # this edge spans the ray's height
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def side(a: Point, b: Point, p: Point) -> float:
    """> 0 if p is on the LEFT of the line a->b as seen on screen, < 0 if right, 0 on it.

    It is the 2-D cross product with the sign flipped, because image y grows DOWNWARD: in maths
    axes (y up) a positive cross product means left, on screen it means right."""
    return -((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def crossing(a: Point, b: Point, p0: Point, p1: Point) -> int:
    """Did the movement p0 -> p1 cross the SEGMENT a-b? +1: from right to left (as seen on screen),
    -1: from left to right, 0: no crossing. Both the path and the line must straddle each other: crossing the
    infinite line beyond the segment's ends does not count."""
    s0, s1 = side(a, b, p0), side(a, b, p1)
    if s0 == 0 or s0 * s1 > 0:  # must start strictly on one side and end on the other (or on it)
        return 0
    if s1 == 0:
        return 0  # touching the line is not crossing yet; the next step will decide
    t0, t1 = side(p0, p1, a), side(p0, p1, b)
    if t0 * t1 > 0:  # the segment's ends are on the same side of the path: passed beside it
        return 0
    return 1 if s1 > 0 else -1


def anchor(box: Sequence[float], width: int, height: int) -> Point:
    """The point of a person/vehicle box that touches the ground: bottom centre, normalised.
    Zones are drawn on the ground, so the feet decide whether someone is in the driveway."""
    x1, _, x2, y2 = box
    return ((x1 + x2) / 2 / width, y2 / height)
