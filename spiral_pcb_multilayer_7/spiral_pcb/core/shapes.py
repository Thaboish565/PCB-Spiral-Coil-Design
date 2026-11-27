"""
Spiral outlines for the coil shapes used on PCBs.

A spiral is described by a parameter u (radians, counter-clockwise) and an
offset g that grows by one pitch per full turn (g = pitch · u / 2π). At every u
the trace sits on the shape "grown" outward by g from the inner opening, so
neighbouring turns are exactly one pitch apart on every side.

    circle      smooth Archimedean spiral (best Q per area — wireless charging)
    square      four straight sides per turn (most common PCB inductor / RFID)
    rectangle   like square, stretched — NFC / RFID antennas in cards & phones
    octagon     eight sides, 45° corners — compromise between circle and square

Polygon sides are straight lines between corners; corners can be rounded with a
fillet. All coordinates in mm, centred on (0, 0).
"""
import math

import numpy as np

SHAPES = ("circle", "square", "rectangle", "octagon")
SIDES = {"square": 4, "rectangle": 4, "octagon": 8}


class SpiralShape:
    def __init__(self, kind, inner, aspect=1.0):
        """
        kind    one of SHAPES
        inner   inner radius (circle) or inner half-width to the innermost side
                (polygons; for a rectangle this is the SHORT half-side)
        aspect  rectangle only: width / height of the inner opening (≥ 1)
        """
        if kind not in SHAPES:
            raise ValueError(f"Unknown shape '{kind}'")
        self.kind = kind
        self.inner = float(inner)
        self.aspect = max(1.0, float(aspect)) if kind == "rectangle" else 1.0
        self.n_sides = SIDES.get(kind, 0)

    # ── Corners ──────────────────────────────────────────────────────────
    def corner_u(self, m):
        """Parameter u of corner m (corners sit between side mid-points)."""
        return 2 * np.pi * (m + 0.5) / self.n_sides

    def corner_xy(self, m, g):
        """Position of corner m of the shape grown by g."""
        if self.kind == "rectangle":
            sx, sy = [(1, 1), (-1, 1), (-1, -1), (1, -1)][m % 4]
            return (sx * (self.inner * self.aspect + g), sy * (self.inner + g))
        n = self.n_sides
        phi = 2 * np.pi * (m + 0.5) / n
        rad = (self.inner + g) / math.cos(math.pi / n)
        return (rad * math.cos(phi), rad * math.sin(phi))

    # ── Spiral path ──────────────────────────────────────────────────────
    def path(self, u0, u1, g0, g1, points_per_turn=200):
        """
        Spiral from parameter u0 to u1 (u1 > u0) with the offset changing
        linearly from g0 to g1. Returns x, y arrays (mm).
        """
        def g_at(u):
            return g0 + (g1 - g0) * (u - u0) / (u1 - u0)

        if self.kind == "circle":
            n = max(60, int((u1 - u0) / (2 * np.pi) * points_per_turn))
            u = np.linspace(u0, u1, n)
            r = self.inner + g_at(u)
            return r * np.cos(u), r * np.sin(u)

        n = self.n_sides
        step = 2 * np.pi / n
        m_first = math.floor(u0 / step - 0.5) + 1          # first corner after u0
        ms = []
        m = m_first
        while self.corner_u(m) < u1 - 1e-12:
            if self.corner_u(m) > u0 + 1e-12:
                ms.append(m)
            m += 1

        def point(u):
            """Point at u on the straight side between its two corners."""
            ma = math.floor(u / step - 0.5)                # corner before u
            ua, ub = self.corner_u(ma), self.corner_u(ma + 1)
            xa, ya = self.corner_xy(ma, g_at(ua))
            xb, yb = self.corner_xy(ma + 1, g_at(ub))
            f = (u - ua) / (ub - ua)
            return xa + f * (xb - xa), ya + f * (yb - ya)

        pts = [point(u0)]
        pts += [self.corner_xy(m, g_at(self.corner_u(m))) for m in ms]
        pts.append(point(u1))
        xy = np.array(pts)
        return xy[:, 0], xy[:, 1]

    # ── Size measure used for clearances / board outline ─────────────────
    def size_of(self, x, y):
        """'Radius' of points in this shape's own metric: distance from the
        centre to the side of the grown shape that passes through the point
        (circle: plain radius). Equal to inner + g on the spiral."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if self.kind == "circle":
            return np.hypot(x, y)
        if self.kind == "rectangle":
            return np.maximum(np.abs(x) - self.inner * (self.aspect - 1), np.abs(y))
        n = self.n_sides
        out = None
        for k in range(n):
            a = 2 * np.pi * k / n
            p = x * math.cos(a) + y * math.sin(a)
            out = p if out is None else np.maximum(out, p)
        return out

    def outline(self, size):
        """Closed board outline (x, y) of the grown shape with this size."""
        if self.kind == "circle":
            t = np.linspace(0, 2 * np.pi, 361)
            return size * np.cos(t), size * np.sin(t)
        g = size - self.inner
        pts = [self.corner_xy(m, g) for m in range(self.n_sides)]
        pts.append(pts[0])
        xy = np.array(pts)
        return xy[:, 0], xy[:, 1]


def fillet(x, y, radius, arc_points=8, keep_ends=1):
    """
    Round every corner of a polyline with an arc of `radius` (mm). The first and
    last `keep_ends` vertices are left alone. The radius shrinks where a side is
    too short to fit it.
    """
    if radius <= 0 or len(x) < 3:
        return np.asarray(x), np.asarray(y)
    P = np.column_stack([x, y]).astype(float)
    out = [P[:keep_ends]]
    for i in range(keep_ends, len(P) - keep_ends):
        a, b, c = P[i - 1], P[i], P[i + 1]
        v1, v2 = a - b, c - b
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        u1, u2 = v1 / l1, v2 / l2
        cosang = float(np.clip(np.dot(u1, u2), -1, 1))
        ang = math.acos(cosang)                         # interior angle
        if ang > math.pi - 1e-3:                        # straight — nothing to round
            out.append(b[None])
            continue
        t = math.tan(ang / 2)
        d = radius / t                                  # cut-back from corner
        d = min(d, 0.45 * l1, 0.45 * l2)
        r = d * t
        p1, p2 = b + u1 * d, b + u2 * d
        bis = u1 + u2
        bis /= np.linalg.norm(bis)
        centre = b + bis * (r / math.sin(ang / 2))
        a1 = math.atan2(*(p1 - centre)[::-1])
        a2 = math.atan2(*(p2 - centre)[::-1])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        ts = a1 + da * np.linspace(0, 1, arc_points)
        out.append(np.column_stack([centre[0] + r * np.cos(ts),
                                    centre[1] + r * np.sin(ts)]))
    out.append(P[len(P) - keep_ends:])
    Q = np.vstack(out)
    return Q[:, 0], Q[:, 1]


def point_to_polyline(px, py, x, y):
    """Shortest distance from point (px, py) to polyline (x, y)."""
    ax, ay = np.asarray(x[:-1]), np.asarray(y[:-1])
    bx, by = np.asarray(x[1:]), np.asarray(y[1:])
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / np.where(L2 > 0, L2, 1), 0, 1)
    cx, cy = ax + t * dx, ay + t * dy
    if len(ax) == 0:
        return float(np.hypot(px - x[0], py - y[0]))
    return float(np.min(np.hypot(px - cx, py - cy)))
