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
    return unit_point((x1 + x2) / 2, y2, width, height)


def unit_point(x: float, y: float, width: int, height: int) -> Point:
    """Pixels -> normalised, kept just inside the frame. A person close to the camera has their feet cut off, so
    the box ends ON the bottom edge (y = 1.0), and a zone drawn down to that edge would never contain them (ray
    casting puts points on the edge outside). Found by the recall suite: a real squat at the bottom of a MEVA view."""
    edge = 1.0 - 1e-6
    return (min(max(x / width, 0.0), edge), min(max(y / height, 0.0), edge))


class LineSideTracker:
    """Detect crossings of one line with hysteresis, for many tracks.

    A track's position only counts when its anchor is more than `margin` (normalised) from the
    line; a crossing is a change between two such clear positions whose path passes between the
    line's end points. So a box jittering on the line never counts, and a person who steps onto
    the line and back is not a crossing. Used by both alert rules and line counters.
    """

    def __init__(self, a: Point, b: Point, margin: float = 0.02) -> None:
        self.a, self.b, self.margin = a, b, margin
        self.length = float(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5)
        self.last_clear: dict[object, Point] = {}

    def update(self, key: object, p: Point) -> int:
        """+1: crossed to the LEFT of a->b (as seen on screen), -1: to the right, 0: no crossing."""
        if abs(side(self.a, self.b, p)) / self.length <= self.margin:
            return 0  # inside the band around the line: wait until it is clearly on one side
        previous = self.last_clear.get(key)
        self.last_clear[key] = p
        return 0 if previous is None else crossing(self.a, self.b, previous, p)

    def forget(self, key: object) -> None:
        self.last_clear.pop(key, None)


def inside_vehicle(person_box, vehicle_box) -> bool:
    """Is this person INSIDE the vehicle (a driver or passenger seen through the glass), not standing at it?

    True when the person's box is surrounded by the vehicle's box: at least 90 % of it lies inside, its top is at
    least 10 % of the vehicle's height below the vehicle's top, and its bottom at least 15 % above the vehicle's
    bottom. Someone standing in front of a car has their feet on the ground, at or below the car's bottom edge;
    someone behind it shows their head above the roof. Only a person in a seat has the car all around them.
    Why it matters: skeleton rules measure movement in body heights, and a driver's "body" is a small box that
    moves with the car, so every drive-by looked like fast hands on a vehicle (a false vandalism alert on MEVA).
    Boxes are (x1, y1, x2, y2) in pixels, y growing downward."""
    px1, py1, px2, py2 = (float(v) for v in person_box)
    vx1, vy1, vx2, vy2 = (float(v) for v in vehicle_box)
    area = max((px2 - px1) * (py2 - py1), 1e-6)
    overlap = max(0.0, min(px2, vx2) - max(px1, vx1)) * max(0.0, min(py2, vy2) - max(py1, vy1))
    height = vy2 - vy1
    return overlap / area >= 0.9 and py1 - vy1 >= 0.10 * height and vy2 - py2 >= 0.15 * height

