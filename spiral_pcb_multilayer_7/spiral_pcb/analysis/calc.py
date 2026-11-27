"""
Electrical calculations for a (multi-layer) spiral coil.

Works from either
  • the Gerber package loaded in the Layer Viewer (what the fab will build), or
  • the coil from the Design tab.

Everything comes from the real trace geometry, not from the design inputs:

Inductance (any shape: circle, square, rectangle, octagon, or whatever is in
the Gerbers)
    Every trace — spiral, corners and stubs — is cut into short straight
    pieces, each following the direction the current flows. The Neumann
    formula  M = μ0/4π ∬ dl·dl' / r  is summed over every pair of pieces
    (exact closed forms for a piece with itself and with its neighbour, Gauss
    quadrature for close pairs, mid-points for distant ones). The trace's
    rectangular cross-section enters through its geometric mean distance.
    Summing per layer gives an n×n layer inductance matrix whose signs follow
    the real current directions, so a backwards layer shows up as a negative
    coupling and a drop in total inductance.

    Series:   Z = sum of every entry of the impedance matrix
    Parallel: Z = 1 / (1ᵀ · Z⁻¹ · 1)       (current splits between layers)
    with Z = diag(R_ac) + jωL.

Resistance
    DC from trace length, width and copper thickness (temperature corrected).
    AC adds skin effect only — proximity effect between turns is NOT modelled,
    so real AC resistance at MHz is higher.

Capacitance / self-resonance
    Parallel-plate overlap between adjacent layers (computed from the actual
    overlap of the traces) plus coplanar turn-to-turn capacitance, each
    weighted by the voltage between the two pieces of copper (voltage assumed
    to rise linearly along the trace). Fringing is ignored, so treat the SRF as
    a rough figure.

Temperature rise
    IPC-2221 trace-heating chart (external-layer curve for every layer). It is
    meant for single straight traces; a tightly wound coil runs hotter because
    neighbouring turns heat each other, so use it as a lower bound.

Units: lengths in mm at the interface, SI internally.
"""
from dataclasses import dataclass, field
import math

import numpy as np

MU0 = 4e-7 * math.pi
EPS0 = 8.8541878128e-12
CU_RHO_20 = 1.72e-8          # Ω·m at 20 °C
CU_ALPHA = 0.00393           # 1/K
OZ_M = 34.8e-6               # 1 oz/ft² copper, m

# Dielectric thickness (mm) between adjacent copper layers for a 1.6 mm board.
# 4-layer is JLCPCB's JLC04161H-7628; the others are typical. Scaled for other
# board thicknesses.
STACKUP_DIELECTRIC_1V6 = {
    1: [],
    2: [1.53],
    4: [0.2104, 1.065, 0.2104],
    6: [0.2, 0.3, 0.45, 0.3, 0.2],
}


# ── Inputs / model ───────────────────────────────────────────────────────────
@dataclass
class CalcParams:
    freq_hz: float = 100e3
    current_a: float = 1.0       # RMS
    temp_c: float = 25.0
    outer_oz: float = 1.0
    inner_oz: float = 0.5
    board_mm: float = 1.6
    er: float = 4.4              # FR-4 (7628 prepreg ≈ 4.4)


@dataclass
class TraceLayer:
    index: int                   # 0 = top
    name: str
    x: np.ndarray                # mm, ordered in the direction current flows
    y: np.ndarray
    width: float                 # mm


@dataclass
class CoilModel:
    source: str
    layers: list                 # TraceLayer, top → bottom
    connection: str              # "series" | "parallel"
    chain_order: list            # layer indices in the order current visits them
    chain_text: str = ""
    problems: list = field(default_factory=list)
    center: tuple = None         # coil axis (mm); None = middle of the copper
    shape: str = None            # circle / square / rectangle / octagon (None = detect)


@dataclass
class LayerResult:
    index: int
    name: str
    sense: int                   # +1 CCW, -1 CW (seen from top, in current direction)
    direction: str               # "outward" | "inward"
    turns: float
    r_min_mm: float
    r_max_mm: float
    length_mm: float
    width_mm: float
    copper_um: float
    z_mm: float
    L_self_uH: float
    R_dc: float
    R_ac: float
    current_a: float
    dT_c: float
    J_a_mm2: float


@dataclass
class CalcResult:
    model: CoilModel
    params: CalcParams
    layers: list
    L_matrix_uH: np.ndarray
    coupling: np.ndarray
    L_uH: float                  # apparent inductance at the operating frequency
                                 # (includes self-capacitance)
    L_low_uH: float              # low-frequency inductance
    R_dc: float
    R_ac: float
    Q: float
    X_ohm: float
    C_pF: float
    C_interlayer_pF: float
    C_intralayer_pF: float
    srf_hz: float
    skin_depth_um: float
    power_w: float
    dT_max_c: float
    L_sheet_uH: float            # current-sheet formula, layer 1 alone (cross-check)
    shape: str                   # shape used for the cross-check / size column
    winding_ok: bool
    sweep_f: np.ndarray
    sweep_R: np.ndarray
    sweep_L: np.ndarray
    sweep_Q: np.ndarray
    notes: list = field(default_factory=list)


# ── Building a model ─────────────────────────────────────────────────────────
def _hole_at(holes, x, y, tol=0.01):
    for i, (hx, hy, _) in enumerate(holes):
        if math.hypot(hx - x, hy - y) < tol:
            return i
    return None


def model_from_package(pkg):
    """Coil model from a Gerber package (viewer.gerber_reader.Package)."""
    layers, edges, problems = [], [], []
    for i, gl in enumerate(pkg.copper):
        if not gl.paths:
            problems.append(f"L{i + 1} has no traces")
            continue
        xs, ys, w = max(gl.paths, key=lambda p: len(p[0]))
        ha = _hole_at(pkg.holes, xs[0], ys[0])
        hb = _hole_at(pkg.holes, xs[-1], ys[-1])
        if ha is None or hb is None:
            problems.append(f"L{i + 1}: trace end doesn't land on a drill hole")
        name = gl.filename
        layers.append(TraceLayer(i, name, np.asarray(xs, float), np.asarray(ys, float), w))
        edges.append((i, ha, hb))

    n = len(layers)
    model = CoilModel(str(pkg.source), layers, "series", list(range(n)), problems=problems)
    if pkg.outline and pkg.outline.paths:           # coil axis = board centre
        ox = np.concatenate([np.asarray(q[0]) for q in pkg.outline.paths])
        oy = np.concatenate([np.asarray(q[1]) for q in pkg.outline.paths])
        model.center = ((ox.min() + ox.max()) / 2, (oy.min() + oy.max()) / 2)
    if not n or problems:
        model.connection = None
        return model

    def flip(i):
        l = layers[i]
        l.x, l.y = l.x[::-1].copy(), l.y[::-1].copy()

    pairs = {frozenset((a, b)) for _, a, b in edges}
    if n > 1 and len(pairs) == 1 and edges[0][1] != edges[0][2]:
        model.connection = "parallel"
        pad_a = edges[0][1]
        for i, a, b in edges:
            if a != pad_a:
                flip(i)
        model.chain_text = "Pad A → " + " ∥ ".join(f"L{i + 1}" for i in range(n)) + " → Pad B"
        return model

    use = {}
    for i, a, b in edges:
        use.setdefault(a, []).append(i)
        use.setdefault(b, []).append(i)
    ends = sorted((h for h, ls in use.items() if len(ls) == 1), key=lambda h: min(use[h]))
    if len(ends) != 2 or any(len(ls) > 2 for ls in use.values()):
        model.connection = None
        model.problems.append("Layers are not joined in one series chain or in parallel")
        return model

    hole, order, parts = ends[0], [], ["Pad A"]
    while True:
        nxt = [e for e in edges if hole in (e[1], e[2]) and e[0] not in order]
        if not nxt:
            break
        i, a, b = nxt[0]
        if a != hole:
            flip(i)
        order.append(i)
        hole = b if a == hole else a
        parts += [f"L{i + 1}", "Pad B" if hole == ends[1] else "via"]
    if len(order) != n:
        model.connection = None
        model.problems.append("Not every layer is in the series path")
        return model
    model.chain_order = order
    model.chain_text = " → ".join(parts)
    return model


def model_from_design(coil):
    """Coil model from core.coil.Coil (paths already run Pad A → Pad B)."""
    layers = [TraceLayer(l.index, l.name, np.asarray(l.x, float), np.asarray(l.y, float),
                         coil.trace_width) for l in coil.layers]
    n = len(layers)
    if coil.connection == "parallel" and n > 1:
        chain = "Pad A → " + " ∥ ".join(f"L{i + 1}" for i in range(n)) + " → Pad B"
    else:
        chain = "Pad A → " + " → via → ".join(f"L{i + 1}" for i in range(n)) + " → Pad B"
    return CoilModel("Design tab", layers,
                     "parallel" if (coil.connection == "parallel" and n > 1) else "series",
                     list(range(n)), chain, list(coil.errors), center=(0.0, 0.0),
                     shape=getattr(coil, "shape", "circle"))


# ── Maths helpers ────────────────────────────────────────────────────────────
def elliptic_ke(m):
    """Complete elliptic integrals K(m), E(m) (parameter m = k²), vectorised AGM."""
    m = np.asarray(m, float)
    a = np.ones_like(m)
    b = np.sqrt(np.clip(1.0 - m, 0.0, None))
    s = m / 2
    p = 0.5
    for _ in range(30):
        a, b, c = (a + b) / 2, np.sqrt(a * b), (a - b) / 2
        p *= 2
        s = s + p * c * c
    K = np.pi / (2 * a)
    return K, K * (1 - s)


def ring_mutual(a, b, d):
    """Mutual inductance (H) of coaxial loops, radii a, b and axial gap d (m)."""
    a, b, d = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float),
                                  np.asarray(d, float))
    m = 4 * a * b / ((a + b) ** 2 + d ** 2)
    k = np.sqrt(m)
    K, E = elliptic_ke(m)
    return MU0 * np.sqrt(a * b) * ((2 / k - k) * K - 2 / k * E)


def ring_self(a, w, t):
    """Self-inductance (H) of a ring of radius a with a w×t rectangular section."""
    gmd = 0.2235 * (w + t)
    return MU0 * a * (np.log(8 * a / gmd) - 2)


def _rho(temp_c):
    return CU_RHO_20 * (1 + CU_ALPHA * (temp_c - 20.0))


def skin_depth(freq_hz, temp_c):
    if freq_hz <= 0:
        return math.inf
    return math.sqrt(_rho(temp_c) / (math.pi * freq_hz * MU0))


def _ac_factor(w, t, delta):
    """R_ac / R_dc for a w×t strip with current confined to one skin depth."""
    if 2 * delta >= min(w, t):
        return 1.0
    eff = w * t - (w - 2 * delta) * (t - 2 * delta)
    return (w * t) / eff


def stackup_z(n, thickness, board_mm):
    """Copper-layer centre heights (m) and the dielectric gaps (m) between them."""
    diel = STACKUP_DIELECTRIC_1V6.get(n)
    if diel is None:                               # any other count: spread evenly
        diel = [1.45 / max(1, n - 1)] * (n - 1)
    cu_mm = sum(thickness) * 1e3
    scale = max(0.05, (board_mm - cu_mm) / max(1e-9, sum(diel))) if diel else 1.0
    gaps = [g * scale * 1e-3 for g in diel]
    z = [0.0]
    for k in range(1, n):
        z.append(z[-1] + thickness[k - 1] / 2 + gaps[k - 1] + thickness[k] / 2)
    return np.array(z), gaps




def _densify(x, y, max_seg):
    """Split a polyline so no piece is longer than max_seg (mm)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    seg = np.hypot(np.diff(x), np.diff(y))
    n = np.maximum(1, np.ceil(seg / max_seg).astype(int))
    xs, ys = [x[:1]], [y[:1]]
    for i, k in enumerate(n):
        t = np.arange(1, k + 1) / k
        xs.append(x[i] + (x[i + 1] - x[i]) * t)
        ys.append(y[i] + (y[i + 1] - y[i]) * t)
    return np.concatenate(xs), np.concatenate(ys)


def _resample(x, y, step):
    """Polyline with pieces of about `step` (mm): merges short pieces on curves,
    splits long straight sides, and always keeps sharp corners exactly."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3:
        return _densify(x, y, step)
    dx, dy = np.diff(x), np.diff(y)
    seg = np.hypot(dx, dy)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    ang = np.arctan2(dy, dx)
    turn = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
    corner = np.concatenate(([True], turn > np.radians(20), [True]))
    bucket = np.floor(s / step)
    keep = corner | np.concatenate(([True], bucket[1:] != bucket[:-1]))
    keep[-1] = True
    return _densify(x[keep], y[keep], step)


# ── Shape detection / size metric ────────────────────────────────────────────
CURRENT_SHEET = {          # Mohan et al. 1999, current-sheet coefficients
    "circle": (1.00, 2.46, 0.00, 0.20),
    "square": (1.27, 2.07, 0.18, 0.13),
    "octagon": (1.07, 2.29, 0.00, 0.19),
}


def _detect_shape(x, y):
    """Circle / square / rectangle / octagon from the trace directions."""
    dx, dy = np.diff(x), np.diff(y)
    L = np.hypot(dx, dy)
    if L.sum() <= 0:
        return "circle"
    phi = np.arctan2(dy, dx)
    r4 = abs((L * np.exp(4j * phi)).sum()) / L.sum()
    r8 = abs((L * np.exp(8j * phi)).sum()) / L.sum()
    if r4 > 0.75:
        wx, wy = np.ptp(x), np.ptp(y)
        return "square" if abs(wx / max(wy, 1e-9) - 1) < 0.05 else "rectangle"
    if r8 > 0.75:
        return "octagon"
    return "circle"


def _size_metric(shape, x, y, rect_c=0.0):
    """Distance from the centre to the side through each point (circle: radius)."""
    if shape == "square":
        return np.maximum(np.abs(x), np.abs(y))
    if shape == "rectangle":
        return np.maximum(np.abs(x) - rect_c, np.abs(y))
    if shape == "octagon":
        s = 1 / math.sqrt(2)
        return np.max(np.abs(np.stack([x, y, (x + y) * s, (x - y) * s])), axis=0)
    return np.hypot(x, y)


# ── Per-layer geometry ───────────────────────────────────────────────────────
class _Geom:
    """Spiral geometry of one layer, relative to the coil centre."""

    def __init__(self, layer, cx, cy):
        xs0 = layer.x - cx
        ys0 = layer.y - cy
        self.length = float(np.hypot(np.diff(xs0), np.diff(ys0)).sum())   # mm, incl. stubs

        # Trim the straight stubs (pad → spiral) at both ends: they point at
        # the centre, so the angle doesn't change along them
        r0 = np.hypot(xs0, ys0)
        th0 = np.unwrap(np.arctan2(ys0, xs0))

        def radial(i, j):
            return abs(r0[j] - r0[i]) > 3 * max(r0[i], r0[j]) * abs(th0[j] - th0[i])
        lo, hi = 0, len(r0) - 1
        while hi - lo > 2 and radial(lo, lo + 1):
            lo += 1
        while hi - lo > 2 and radial(hi - 1, hi):
            hi -= 1
        s_lo = float(np.hypot(np.diff(xs0[:lo + 1]), np.diff(ys0[:lo + 1])).sum())

        # Fine, even sampling of the spiral itself (polygon sides are long)
        x, y = _densify(xs0[lo:hi + 1], ys0[lo:hi + 1], 0.1)
        self.x, self.y = x, y
        seg = np.hypot(np.diff(x), np.diff(y))
        s = s_lo + np.concatenate(([0.0], np.cumsum(seg)))
        r = np.hypot(x, y)
        th = np.unwrap(np.arctan2(y, x))

        sweep = th[-1] - th[0]
        self.sense = 1 if sweep >= 0 else -1                  # +1 = CCW
        tn = np.maximum.accumulate((th - th[0]) * self.sense)
        keep = np.concatenate((np.diff(tn) > 1e-12, [True]))
        keep[0] = True
        tn, r, s = tn[keep], r[keep], s[keep]
        self.tn, self.r, self.s = tn, r, s
        self.th0 = th[0]
        self.turns = float(tn[-1] / (2 * np.pi))
        # Radial thickness factor: a trace crossing a ray at a slant is wider
        # along the ray than across the trace
        drdt = np.gradient(r, tn) if len(r) > 2 else np.zeros_like(r)
        self.stretch = np.sqrt(r ** 2 + drdt ** 2) / np.maximum(r, 1e-9)

        # Length of each full turn (for turn-to-turn capacitance)
        k = np.arange(0, int(self.turns) + 1) * 2 * np.pi
        k = np.append(k, tn[-1]) if tn[-1] - k[-1] > 1e-6 else k
        sb = np.interp(k, tn, s)
        self.turn_len = np.diff(sb)                            # mm
        self.turn_w = np.diff(k) / (2 * np.pi)                 # fraction of a turn
        self.direction = "outward" if r[-1] >= r[0] else "inward"

    def crossings(self, phi):
        """Where the spiral crosses the ray at absolute angle phi: radius (mm),
        distance along the trace (mm), radial stretch factor."""
        rel = ((phi - self.th0) * self.sense) % (2 * np.pi)
        t = rel + 2 * np.pi * np.arange(0, int(self.turns) + 2)
        t = t[t <= self.tn[-1]]
        return (np.interp(t, self.tn, self.r), np.interp(t, self.tn, self.s),
                np.interp(t, self.tn, self.stretch))


# ── Inductance: Neumann formula on straight pieces ───────────────────────────
_GL4_X = np.array([0.0694318442, 0.3300094782, 0.6699905218, 0.9305681558])
_GL4_W = np.array([0.1739274226, 0.3260725774, 0.3260725774, 0.1739274226])
_GL2_X = np.array([0.2113248654, 0.7886751346])
_GL2_W = np.array([0.5, 0.5])
_L_CACHE = {}
MAX_PIECES = 4000


def _F(x, a):
    """Antiderivative used for straight filaments: F'' = 1/sqrt(x² + a²)."""
    return x * np.arcsinh(x / a) - np.sqrt(x * x + a * a)


def inductance_matrix(layers, z, thick):
    """
    n×n partial-inductance matrix (H) between the layers. Each layer's path is
    taken in the direction current flows; layers sit at heights z (m) with
    copper thickness thick (m).
    """
    key = (tuple(hash(l.x.tobytes()) ^ hash(l.y.tobytes()) for l in layers),
           tuple(np.round(z, 9)), tuple(np.round(thick, 9)),
           tuple(l.width for l in layers))
    if key in _L_CACHE:
        return _L_CACHE[key].copy()

    total = sum(float(np.hypot(np.diff(l.x), np.diff(l.y)).sum()) for l in layers)
    max_seg = max(0.25, total / MAX_PIECES)                    # mm

    P0, P1, lay, gmd = [], [], [], []
    for k, l in enumerate(layers):
        x, y = _resample(l.x, l.y, max_seg)
        p = np.column_stack([x * 1e-3, y * 1e-3, np.full(len(x), z[k])])
        good = np.hypot(np.diff(x), np.diff(y)) > 1e-9
        P0.append(p[:-1][good])
        P1.append(p[1:][good])
        lay.append(np.full(good.sum(), k))
        gmd.append(np.full(good.sum(), 0.2235 * (l.width * 1e-3 + thick[k])))
    P0, P1 = np.vstack(P0), np.vstack(P1)
    lay = np.concatenate(lay)
    a = np.concatenate(gmd)
    D = P1 - P0                                   # piece vectors
    ln = np.linalg.norm(D, axis=1)
    U = D / ln[:, None]
    mid = (P0 + P1) / 2
    N, n = len(ln), len(layers)
    onehot = np.zeros((N, n))
    onehot[np.arange(N), lay] = 1.0

    S = np.zeros((n, n))                          # Σ dl·dl'/r, before μ0/4π
    near_i, near_j = [], []
    near_r2 = (3.0 * ln.max()) ** 2
    sq = (mid * mid).sum(1)
    a2 = a * a
    DD = D @ D.T                                  # all dot products at once
    B = 1024
    for s0 in range(0, N, B):
        sl = slice(s0, min(N, s0 + B))
        # |p−q|² = |p|² + |q|² − 2 p·q  (BLAS; close pairs are redone exactly below)
        r2 = sq[sl, None] + sq[None, :] - 2.0 * (mid[sl] @ mid.T)
        np.maximum(r2, 0.0, out=r2)
        near = r2 < near_r2
        r2 += (a2[sl, None] + a2[None, :]) / 2
        K = DD[sl] / np.sqrt(r2)
        ii, jj = np.nonzero(near)
        near_i.append(ii + s0)
        near_j.append(jj)
        K[ii, jj] = 0.0
        S += onehot[sl].T @ (K @ onehot)

    # Close pairs: closed forms for self and neighbours, Gauss for the rest
    ii = np.concatenate(near_i)
    jj = np.concatenate(near_j)
    self_ = ii == jj
    adj = (np.abs(ii - jj) == 1) & (lay[ii] == lay[jj])
    # neighbours only count as touching if they really share an end point
    touch = np.zeros_like(adj)
    if adj.any():
        lo = np.minimum(ii[adj], jj[adj])
        touch[adj] = np.linalg.norm(P1[lo] - P0[lo + 1], axis=1) < 1e-12
    gauss = ~self_ & ~touch

    vals = np.zeros(len(ii))
    # piece with itself: 2·(F(l) − F(0))
    l_ = ln[ii[self_]]
    a_ = a[ii[self_]]
    vals[self_] = 2 * (_F(l_, a_) - _F(0.0, a_))
    # touching neighbours, treated as collinear × cos(angle between them)
    i_, j_ = ii[touch], jj[touch]
    a_ = (a[i_] + a[j_]) / 2
    l1, l2 = ln[i_], ln[j_]
    cosang = (U[i_] * U[j_]).sum(1)
    vals[touch] = cosang * (_F(l1 + l2, a_) - _F(l1, a_) - _F(l2, a_) + _F(0.0, a_))
    # other close pairs: Gauss–Legendre, 4×4 for the closest, 2×2 further out
    dm = np.linalg.norm(mid[ii] - mid[jj], axis=1)
    lmax = ln.max()
    for sel, (gx, gw) in ((gauss & (dm < 1.5 * lmax), (_GL4_X, _GL4_W)),
                          (gauss & (dm >= 1.5 * lmax), (_GL2_X, _GL2_W))):
        i_, j_ = ii[sel], jj[sel]
        if not len(i_):
            continue
        a2_ = ((a[i_] + a[j_]) / 2) ** 2
        acc = np.zeros(len(i_))
        for xa, wa in zip(gx, gw):
            pa = P0[i_] + D[i_] * xa
            for xb, wb in zip(gx, gw):
                d = pa - (P0[j_] + D[j_] * xb)
                acc += wa * wb / np.sqrt(np.einsum("ij,ij->i", d, d) + a2_)
        vals[sel] = np.einsum("ij,ij->i", D[i_], D[j_]) * acc
    np.add.at(S, (lay[ii], lay[jj]), vals)

    S = (S + S.T) / 2
    L = 1e-7 * S                                  # μ0/4π = 1e-7
    _L_CACHE.clear() if len(_L_CACHE) > 16 else None
    _L_CACHE[key] = L
    return L.copy()


# ── Main calculation ─────────────────────────────────────────────────────────
def calculate(model, p, with_capacitance=True):
    if not model.layers or model.connection is None:
        raise ValueError("; ".join(model.problems) or "No usable copper layers")

    n = len(model.layers)
    if model.center is not None:
        cx, cy = model.center
    else:
        allx = np.concatenate([l.x for l in model.layers])
        ally = np.concatenate([l.y for l in model.layers])
        cx = (allx.min() + allx.max()) / 2
        cy = (ally.min() + ally.max()) / 2
    geo = [_Geom(l, cx, cy) for l in model.layers]

    shape = model.shape or _detect_shape(geo[0].x, geo[0].y)
    rect_c = 0.0
    if shape == "rectangle":
        rect_c = float(np.max(np.abs(geo[0].x)) - np.max(np.abs(geo[0].y)))

    thick = [(p.outer_oz if k in (0, n - 1) else p.inner_oz) * OZ_M for k in range(n)]
    z, gaps = stackup_z(n, thick, p.board_mm)
    widths = [l.width * 1e-3 for l in model.layers]
    rho = _rho(p.temp_c)
    notes = []

    # ── Inductance matrix (H), signs follow the real current directions ──
    shifted = [TraceLayer(l.index, l.name, l.x - cx, l.y - cy, l.width) for l in model.layers]
    Lm = inductance_matrix(shifted, z, thick)
    diag = np.sqrt(np.abs(np.diag(Lm)))
    coupling = Lm / np.outer(diag, diag)

    # ── Resistance per layer ──────────────────────────────────────────────
    R_dc_layer = np.array([rho * g.length * 1e-3 / (w * t)
                           for g, w, t in zip(geo, widths, thick)])

    def r_ac_layers(f):
        d = skin_depth(f, p.temp_c)
        return R_dc_layer * np.array([_ac_factor(w, t, d) for w, t in zip(widths, thick)])

    def impedance(f):
        """Total complex impedance and the complex current share of each layer."""
        w = 2 * np.pi * max(f, 1e-3)
        Z = np.diag(r_ac_layers(f)).astype(complex) + 1j * w * Lm
        if model.connection == "series":
            return Z.sum(), np.ones(n, complex)
        Yv = np.linalg.solve(Z, np.ones(n, complex))
        Ytot = Yv.sum()
        return 1 / Ytot, Yv / Ytot

    # ── Capacitance (energy-weighted by voltage between the two coppers) ─
    if model.connection == "series":
        offs, acc = {}, 0.0
        for i in model.chain_order:
            offs[i] = acc
            acc += geo[i].length
        chain_total = acc

        def u_of(k, s):
            return (offs[k] + s) / chain_total
    else:
        def u_of(k, s):
            return s / geo[k].length

    C_inter_eq = 0.0
    C_intra_eq = 0.0
    if with_capacitance:
        nphi = 720
        dphi = 2 * np.pi / nphi
        phis = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
        for k in range(n - 1):
            h = gaps[k]
            hw_k, hw_j = model.layers[k].width / 2, model.layers[k + 1].width / 2
            for phi in phis:
                rk, sk, fk = geo[k].crossings(phi)
                rj, sj, fj = geo[k + 1].crossings(phi)
                if not len(rk) or not len(rj):
                    continue
                hi = np.minimum(rk[:, None] + hw_k * fk[:, None], rj[None, :] + hw_j * fj[None, :])
                lo = np.maximum(rk[:, None] - hw_k * fk[:, None], rj[None, :] - hw_j * fj[None, :])
                ov = np.clip(hi - lo, 0, None)                        # mm
                if not ov.any():
                    continue
                rm = (rk[:, None] + rj[None, :]) / 2
                dA = ov * rm * dphi * 1e-6                            # m²
                du = u_of(k, sk)[:, None] - u_of(k + 1, sj)[None, :]
                C_inter_eq += float((EPS0 * p.er * dA / h * du ** 2).sum())

        chain_len = sum(g.length for g in geo) if model.connection == "series" else None
        for k, g in enumerate(geo):
            if len(g.turn_len) < 2:
                continue
            w = model.layers[k].width
            # pitch from the shape's own size measure (sides, not corners)
            sz = _size_metric(shape, g.x, g.y, rect_c)
            pitch = (sz.max() - sz.min()) / max(g.turns, 1e-9)
            gap = max(pitch - w, 1e-3)
            kk = gap / (gap + 2 * w)
            K1, _ = elliptic_ke(kk ** 2)
            K2, _ = elliptic_ke(1 - kk ** 2)
            outer = k in (0, n - 1)
            eeff = (p.er + 1) / 2 if outer else p.er
            c_per_m = EPS0 * eeff * float(K2 / K1)
            ref = chain_len if chain_len else g.length
            tl = g.turn_len
            wgt = np.minimum(g.turn_w[:-1], g.turn_w[1:])
            lmid = (tl[:-1] / np.maximum(g.turn_w[:-1], 1e-9)
                    + tl[1:] / np.maximum(g.turn_w[1:], 1e-9)) / 2    # full-turn length
            du = lmid / ref                                           # one turn of potential
            C_intra_eq += float((c_per_m * lmid * 1e-3 * wgt * du ** 2).sum())

    C = C_inter_eq + C_intra_eq

    def apparent(f):
        """Terminal impedance including the self-capacitance across the coil."""
        zz, shr = impedance(f)
        w = 2 * np.pi * max(f, 1e-3)
        return zz / (1 + 1j * w * C * zz), shr

    Zf, share = apparent(p.freq_hz)
    omega = 2 * np.pi * max(p.freq_hz, 1e-3)
    L_eff = Zf.imag / omega
    R_ac = Zf.real
    Z0, _ = impedance(0.0)
    R_dc = Z0.real
    L_low = Z0.imag / (2 * np.pi * 1e-3)
    Q = Zf.imag / R_ac if (p.freq_hz > 0 and R_ac > 0) else 0.0
    srf = 1 / (2 * np.pi * math.sqrt(L_low * C)) if C > 0 and L_low > 0 else math.inf

    # ── Currents, heating ─────────────────────────────────────────────────
    I_layer = np.abs(share) * p.current_a
    Rac_layer = r_ac_layers(p.freq_hz)
    power = float((I_layer ** 2 * Rac_layer).sum())
    layer_res = []
    for k, (g, l) in enumerate(zip(geo, model.layers)):
        t = thick[k]
        area_mil2 = (l.width / 0.0254) * (t / 25.4e-6)
        # IPC-2221 external-layer constant for every layer: its internal-layer
        # curve (k = 0.024) is known to be far too pessimistic (IPC-2152).
        kipc = 0.048
        dT = (I_layer[k] / (kipc * area_mil2 ** 0.725)) ** (1 / 0.44) if I_layer[k] > 0 else 0.0
        sz = _size_metric(shape, g.x, g.y, rect_c)
        layer_res.append(LayerResult(
            k, l.name, g.sense, g.direction, g.turns, float(sz.min()), float(sz.max()),
            g.length, l.width, t * 1e6, z[k] * 1e3, Lm[k, k] * 1e6, R_dc_layer[k],
            Rac_layer[k], float(I_layer[k]), float(dT),
            float(I_layer[k] / (l.width * t * 1e3))))

    # ── Cross-check: current-sheet formula (Mohan et al.), layer 1 alone ──
    L_sheet = 0.0
    if shape in CURRENT_SHEET:
        c1, c2, c3, c4 = CURRENT_SHEET[shape]
        g0, w0 = geo[0], model.layers[0].width
        sz = _size_metric(shape, g0.x, g0.y, rect_c)
        d_out = 2 * (sz.max() + w0 / 2) * 1e-3
        d_in = 2 * max(sz.min() - w0 / 2, 1e-6) * 1e-3
        d_avg = (d_out + d_in) / 2
        fill = (d_out - d_in) / (d_out + d_in)
        L_sheet = (MU0 * g0.turns ** 2 * d_avg * c1 / 2
                   * (math.log(c2 / fill) + c3 * fill + c4 * fill ** 2))

    senses = [g.sense for g in geo]
    winding_ok = all(s == senses[0] for s in senses)

    # ── Frequency sweep ───────────────────────────────────────────────────
    sf = np.array([])
    sR, sL, sQ = [], [], []
    if with_capacitance:
        f_hi = 1e8 if not math.isfinite(srf) else srf * 0.97
        f_hi = max(f_hi, 1e3)
        sf = np.logspace(2, math.log10(f_hi), 200)
        for f in sf:
            zz, _ = apparent(f)
            sR.append(zz.real)
            sL.append(zz.imag / (2 * np.pi * f))
            sQ.append(zz.imag / zz.real)

    d_skin = skin_depth(p.freq_hz, p.temp_c)
    if p.freq_hz > 0 and math.isfinite(srf) and p.freq_hz > 0.3 * srf:
        notes.append("Operating frequency is close to the self-resonance — the "
                     "self-capacitance makes the inductance look higher and Q drop."
                     if p.freq_hz < srf else
                     "Operating frequency is ABOVE the self-resonance — the coil "
                     "behaves like a capacitor here.")
    if p.freq_hz >= 1e6:
        notes.append("Above ~1 MHz the proximity effect between turns adds a lot "
                     "of AC resistance that this model doesn't include — measure it.")
    if model.connection == "parallel" and len({round(g.turns, 2) for g in geo}) > 1:
        notes.append("Parallel layers have different turn counts — the current "
                     "will split unevenly and circulate between layers.")

    return CalcResult(
        model, p, layer_res, Lm * 1e6, coupling, L_eff * 1e6, L_low * 1e6,
        R_dc, R_ac, Q, Zf.imag, C * 1e12, C_inter_eq * 1e12, C_intra_eq * 1e12,
        srf, d_skin * 1e6, power, max(l.dT_c for l in layer_res), L_sheet * 1e6,
        shape, winding_ok, sf, np.array(sR), np.array(sL) * 1e6, np.array(sQ), notes)
