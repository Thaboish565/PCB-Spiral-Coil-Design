"""
Multi-layer spiral coil geometry — circle, square, rectangle or octagon.

How the layers are joined
-------------------------
SERIES (more inductance): the layers are chained so their fields add up:

    Pad A (inner) → L1 spirals OUT → via (outer) → L2 spirals IN
                  → via (inner) → L3 spirals OUT → ... → Pad B

Every layer turns the same way (counter-clockwise seen from the top), so the
current goes round in the same direction on every layer. If a layer turned the
other way, its field would cancel the others.

PARALLEL (less resistance): every layer is the same outward spiral, stacked
exactly on top of the others. Pad A (centre) and Pad B (outside) are
through-holes that join ALL layers, so the layers share the current: about the
inductance of one layer, resistance divided by the number of layers.

Holes sit inside the opening or outside the coil, joined to the spiral by a
short straight stub. Each one is pushed along its stub direction until it
clears the copper of EVERY layer (a drilled hole goes through the whole
board), then a final check confirms no hole touches copper it isn't meant to
join. In series, each layer sweeps a small extra fraction of a turn
(1 / (layers + 1)) so every via lands at its own angle.

All coordinates are in mm, seen from the TOP of the board (the Gerber
convention for every layer, including the bottom one), centred on (0, 0).
"""
from dataclasses import dataclass, field

import numpy as np

from core.shapes import SpiralShape, SHAPES, fillet, point_to_polyline

# ── Manufacturing defaults (comfortably inside JLCPCB's standard limits) ────
VIA_DRILL = 0.3      # mm
VIA_PAD = 0.6        # mm  (0.15 mm annular ring)
TERM_DRILL = 0.8     # mm  through-hole terminal for a wire / header pin
TERM_PAD = 1.6       # mm
COPPER_GAP = 0.2     # mm  copper-to-copper clearance around vias
EDGE_GAP = 0.5       # mm  copper-to-board-edge clearance
MIN_TRACE = 0.127    # mm  (5 mil) JLCPCB minimum trace / space

SUPPORTED_LAYERS = (1, 2, 4, 6)
CONNECTIONS = ("series", "parallel")
SHAPE_LABELS = {"circle": "Circle", "square": "Square",
                "rectangle": "Rectangle", "octagon": "Octagon"}


def layer_names(n_layers):
    """KiCad-style copper layer names, top to bottom."""
    if n_layers == 1:
        return ["F_Cu"]
    return ["F_Cu"] + [f"In{i}_Cu" for i in range(1, n_layers - 1)] + ["B_Cu"]


@dataclass
class Hole:
    name: str
    x: float
    y: float
    drill: float
    pad: float
    layers: tuple          # copper layer indices this hole has a pad on / joins
    kind: str              # "terminal" or "via"


@dataclass
class CopperLayer:
    index: int             # 0 = top
    name: str              # F_Cu, In1_Cu, ..., B_Cu
    x: np.ndarray          # full path: hole → stub → spiral → stub → hole
    y: np.ndarray
    direction: str         # "outward" or "inward"


@dataclass
class Coil:
    layers: list
    holes: list
    trace_width: float
    spacing: float
    inner_radius: float            # inner radius / inner half-width (mm)
    turns_per_layer: float
    spiral_outer_radius: float     # outer size of the spiral centreline
    board_radius: float            # centre to the furthest point of the outline
    total_length_mm: float
    connection: str = "series"
    shape: str = "circle"
    aspect: float = 1.0
    corner_radius: float = 0.0
    board_w: float = 0.0           # mm
    board_h: float = 0.0
    outline_x: np.ndarray = None   # closed board outline
    outline_y: np.ndarray = None
    inductance_uH: float = 0.0     # quick estimate (JLCPCB defaults, low frequency)
    resistance_ohm: float = 0.0    # DC, at 25 °C
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def n_layers(self):
        return len(self.layers)

    @property
    def ok(self):
        return not self.errors


def _polyline_length(x, y):
    return float(np.sum(np.hypot(np.diff(x), np.diff(y))))


def _place_hole(ex, ey, pad, bodies, trace_width, inward):
    """
    Start at the spiral end (ex, ey) and walk along the line through the centre
    (inward or outward) until a pad of this size clears every layer's spiral.
    Returns (x, y) or None if it can't fit (inward past the centre).
    """
    r = float(np.hypot(ex, ey))
    if r < 1e-9:
        return None
    ux, uy = ex / r, ey / r
    need = pad / 2 + COPPER_GAP + trace_width / 2
    d = r - need if inward else r + need
    step = 0.02
    for _ in range(5000):
        if inward and d < 0:
            return None
        px, py = ux * d, uy * d
        if all(point_to_polyline(px, py, bx, by) >= need - 1e-6 for bx, by in bodies):
            return px, py
        d += -step if inward else step
    return None


def compute_coil(inner_radius, trace_width, spacing, turns, n_layers,
                 connection="series", points_per_turn=200, shape="circle",
                 aspect=1.0, corner_radius=0.0):
    """Builds the coil. Check `coil.errors` before export."""
    errors, warnings = [], []
    if connection not in CONNECTIONS:
        errors.append(f"Unknown connection '{connection}' — use series or parallel.")
        connection = "series"
    if shape not in SHAPES:
        errors.append(f"Unknown shape '{shape}'.")
        shape = "circle"
    if n_layers not in SUPPORTED_LAYERS:
        errors.append(f"{n_layers} layers isn't a standard stackup — "
                      f"use one of {SUPPORTED_LAYERS}.")
        n_layers = max(l for l in SUPPORTED_LAYERS if l <= max(1, n_layers))
    if n_layers == 1:
        connection = "series"
    if trace_width < MIN_TRACE:
        warnings.append(f"Trace {trace_width} mm is below JLCPCB's {MIN_TRACE} mm minimum.")
    if spacing < MIN_TRACE:
        warnings.append(f"Spacing {spacing} mm is below JLCPCB's {MIN_TRACE} mm minimum.")
    if shape == "circle":
        corner_radius = 0.0

    sh = SpiralShape(shape, inner_radius, aspect)
    pitch = trace_width + spacing
    parallel = connection == "parallel"
    frac = 0.0 if (n_layers == 1 or parallel) else 1.0 / (n_layers + 1)
    turns_per_layer = turns + frac
    sweep = 2 * np.pi * turns_per_layer
    g_out = pitch * turns_per_layer

    def body(k):
        """Spiral part of layer k (no stubs) and its direction."""
        if parallel:
            x, y = sh.path(0.0, sweep, 0.0, g_out, points_per_turn)
            return x, y, "outward"
        u0 = k * sweep
        outward = k % 2 == 0
        g0, g1 = (0.0, g_out) if outward else (g_out, 0.0)
        x, y = sh.path(u0, u0 + sweep, g0, g1, points_per_turn)
        return x, y, "outward" if outward else "inward"

    bodies, dirs = [], []
    for k in range(n_layers):
        x, y, d = body(k)
        if corner_radius > 0:
            x, y = fillet(x, y, corner_radius)
        bodies.append((x, y))
        dirs.append(d)

    # ── Holes ──────────────────────────────────────────────────────────────
    # Each hole is tied to an end of a spiral; (layer, which end, inward?)
    if parallel:
        specs = [("Pad A", 0, 0, True, TERM_PAD, TERM_DRILL, tuple(range(n_layers)), "terminal"),
                 ("Pad B", 0, -1, False, TERM_PAD, TERM_DRILL, tuple(range(n_layers)), "terminal")]
    else:
        specs = []
        for k in range(n_layers + 1):
            terminal = k in (0, n_layers)
            joined = tuple(l for l in (k - 1, k) if 0 <= l < n_layers)
            lay, end = (k, 0) if k < n_layers else (k - 1, -1)
            name = ("Pad A" if k == 0 else "Pad B") if terminal else f"Via {k} (L{k}→L{k + 1})"
            specs.append((name, lay, end, k % 2 == 0,
                          TERM_PAD if terminal else VIA_PAD,
                          TERM_DRILL if terminal else VIA_DRILL,
                          joined, "terminal" if terminal else "via"))

    holes = []
    for name, lay, end, inward, pad, drill, joined, kind in specs:
        ex, ey = bodies[lay][0][end], bodies[lay][1][end]
        pos = _place_hole(ex, ey, pad, bodies, trace_width, inward)
        if pos is None:
            need = 2 * (pad + COPPER_GAP + trace_width / 2)
            errors.append(f"No room for {name} inside the coil — make the inner "
                          f"{'radius' if shape == 'circle' else 'half-width'} bigger "
                          f"(at least ~{need / 2 + pad / 2:.2f} mm).")
            pos = (ex * 0.5, ey * 0.5)
        holes.append(Hole(name, float(pos[0]), float(pos[1]), drill, pad, joined, kind))

    # Holes must not overlap each other
    for i in range(len(holes)):
        for j in range(i + 1, len(holes)):
            a, b = holes[i], holes[j]
            d = np.hypot(a.x - b.x, a.y - b.y)
            need = (a.pad + b.pad) / 2 + COPPER_GAP
            if d < need:
                errors.append(f"{a.name} and {b.name} overlap "
                              f"({d:.2f} mm apart, need {need:.2f} mm) — "
                              f"make the inner opening bigger.")

    # ── Copper layers: hole → stub → spiral → stub → hole ─────────────────
    names = layer_names(n_layers)
    layers = []
    for k in range(n_layers):
        bx, by = bodies[k]
        if parallel:
            ha, hb = holes[0], holes[1]
        else:
            ha, hb = holes[k], holes[k + 1]
        x = np.concatenate(([ha.x], bx, [hb.x]))
        y = np.concatenate(([ha.y], by, [hb.y]))
        layers.append(CopperLayer(k, names[k], x, y, dirs[k]))

    # Drilled holes go through every layer: check each against copper on
    # layers it is NOT meant to connect to (including other layers' stubs)
    for h in holes:
        need = h.pad / 2 + COPPER_GAP + trace_width / 2
        for l in layers:
            if l.index in h.layers:
                continue
            d = point_to_polyline(h.x, h.y, l.x, l.y)
            if d < need - 1e-6:
                errors.append(f"{h.name} is {d:.2f} mm from L{l.index + 1}'s trace "
                              f"(needs {need:.2f} mm) — it would short that layer.")

    # ── Board outline (same shape as the coil) ─────────────────────────────
    px = np.concatenate([l.x for l in layers] + [np.array([h.x for h in holes])])
    py = np.concatenate([l.y for l in layers] + [np.array([h.y for h in holes])])
    extra = np.concatenate([np.full(sum(len(l.x) for l in layers), trace_width / 2),
                            np.array([h.pad / 2 for h in holes])])
    if shape == "circle":
        size = float(np.max(np.hypot(px, py) + extra)) + EDGE_GAP
    else:
        # size_of() is a max of side projections: adding the copper's half
        # width keeps the edge at least EDGE_GAP away on every side
        size = float(np.max(sh.size_of(px, py) + extra)) + EDGE_GAP
    ox, oy = sh.outline(size)
    board_w = float(ox.max() - ox.min())
    board_h = float(oy.max() - oy.min())
    board_radius = float(np.max(np.hypot(ox, oy)))

    total = sum(_polyline_length(l.x, l.y) for l in layers)
    coil = Coil(layers, holes, trace_width, spacing, inner_radius,
                float(turns_per_layer), inner_radius + g_out, board_radius, total,
                "parallel" if parallel else "series", shape, sh.aspect,
                corner_radius, board_w, board_h, ox, oy,
                errors=errors, warnings=warnings)

    # Quick L / R with JLCPCB defaults (the Calculations tab has the details)
    try:
        from analysis.calc import calculate, model_from_design, CalcParams
        r = calculate(model_from_design(coil), CalcParams(freq_hz=0.0),
                      with_capacitance=False)
        coil.inductance_uH, coil.resistance_ohm = r.L_low_uH, r.R_dc
    except Exception as e:                                   # never block design
        coil.warnings.append(f"Couldn't estimate L/R: {e}")
    return coil
