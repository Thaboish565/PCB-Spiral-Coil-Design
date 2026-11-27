"""
Reads a Gerber/Excellon package (zip or folder) back from disk and checks it.

This deliberately looks only at the FILES, not at the app's internal geometry,
so what you see in the viewer is what the fab will get.

Supports the subset of RS-274X used here (and by most EDA tools for simple
boards): FS/MO/AD circle apertures, TF attributes, G01/G02/G03/G75, D01/D02/D03.
"""
from dataclasses import dataclass, field
from pathlib import Path
import math
import re
import zipfile

import numpy as np


@dataclass
class GerberLayer:
    filename: str
    function: str = ""                 # e.g. "Copper,L2,Inr"
    paths: list = field(default_factory=list)    # [(xs, ys, width)]
    flashes: list = field(default_factory=list)  # [(x, y, diameter)]

    @property
    def copper_index(self):
        m = re.match(r"Copper,L(\d+)", self.function)
        return int(m.group(1)) if m else None

    @property
    def kind(self):
        f = self.function.lower()
        if f.startswith("copper"):
            return "copper"
        if f.startswith("soldermask"):
            return "mask"
        if f.startswith("profile"):
            return "outline"
        return "other"


@dataclass
class Package:
    source: str
    copper: list = field(default_factory=list)    # sorted top → bottom
    outline: GerberLayer = None
    masks: list = field(default_factory=list)
    holes: list = field(default_factory=list)     # [(x, y, diameter)]
    files: list = field(default_factory=list)


# ── Gerber ───────────────────────────────────────────────────────────────────
_EXT_FUNCTION = {".gtl": "Copper,L1,Top", ".gbl": "Copper,Lbottom,Bot",
                 ".gts": "Soldermask,Top", ".gbs": "Soldermask,Bot",
                 ".gm1": "Profile,NP", ".gko": "Profile,NP"}


def parse_gerber(text, filename=""):
    layer = GerberLayer(filename)
    int_d, dec_d = 4, 6
    scale = 1.0                       # → mm
    apertures, cur_ap = {}, None
    mode = "G01"
    x = y = 0.0
    cur_path = None

    def flush():
        nonlocal cur_path
        if cur_path and len(cur_path[0]) > 1:
            layer.paths.append((np.array(cur_path[0]), np.array(cur_path[1]),
                                cur_path[2]))
        cur_path = None

    def num(s):
        return int(s) / (10 ** dec_d) * scale

    # Split into extended (%...%) and normal (...*) statements
    for ext, normal in re.findall(r"%([^%]*)%|([^%*]+)\*", text):
        if ext:
            for cmd in ext.split("*"):
                cmd = cmd.strip()
                if cmd.startswith("FS"):
                    m = re.search(r"X(\d)(\d)", cmd)
                    int_d, dec_d = int(m.group(1)), int(m.group(2))
                elif cmd.startswith("MO"):
                    scale = 25.4 if "IN" in cmd else 1.0
                elif cmd.startswith("AD"):
                    m = re.match(r"ADD(\d+)([A-Za-z]+),?([\d.]*)", cmd)
                    if m:
                        d = float(m.group(3).split("X")[0]) if m.group(3) else 0.0
                        apertures[int(m.group(1))] = d * scale
                elif cmd.startswith("TF.FileFunction,"):
                    layer.function = cmd[len("TF.FileFunction,"):]
            continue

        st = normal.strip()
        if not st or st.startswith("G04"):
            continue
        for g in re.findall(r"G0?([123]|75|74)", st):
            if g in ("1", "2", "3"):
                mode = "G0" + g
        m = re.fullmatch(r"(?:G\d+)?D(\d+)", st)
        if m and int(m.group(1)) >= 10:
            flush()
            cur_ap = int(m.group(1))
            continue
        if st in ("M02", "M00"):
            break

        coords = dict(re.findall(r"([XYIJ])([+-]?\d+)", st))
        dm = re.search(r"D0?([123])$", st)
        nx = num(coords["X"]) if "X" in coords else x
        ny = num(coords["Y"]) if "Y" in coords else y
        dcode = dm.group(1) if dm else None

        if dcode == "2":
            flush()
        elif dcode == "1":
            w = apertures.get(cur_ap, 0.0)
            if cur_path is None:
                cur_path = ([x], [y], w)
            if mode in ("G02", "G03"):
                cx = x + num(coords.get("I", "0"))
                cy = y + num(coords.get("J", "0"))
                a0 = math.atan2(y - cy, x - cx)
                a1 = math.atan2(ny - cy, nx - cx)
                if mode == "G03" and a1 <= a0:
                    a1 += 2 * math.pi
                if mode == "G02" and a1 >= a0:
                    a1 -= 2 * math.pi
                r = math.hypot(x - cx, y - cy)
                for a in np.linspace(a0, a1, 24)[1:]:
                    cur_path[0].append(cx + r * math.cos(a))
                    cur_path[1].append(cy + r * math.sin(a))
            else:
                cur_path[0].append(nx)
                cur_path[1].append(ny)
        elif dcode == "3":
            flush()
            layer.flashes.append((nx, ny, apertures.get(cur_ap, 0.0)))
        x, y = nx, ny
    flush()

    if not layer.function:
        low = filename.lower()
        layer.function = _EXT_FUNCTION.get(Path(low).suffix, "")
        m = re.search(r"\.g(\d+)$", low) or re.search(r"in(\d+)[._]cu", low)
        if m:
            layer.function = f"Copper,L{int(m.group(1)) + 1},Inr"
        elif "f_cu" in low or "f.cu" in low:
            layer.function = "Copper,L1,Top"
        elif "b_cu" in low or "b.cu" in low:
            layer.function = "Copper,Lbottom,Bot"
        elif "edge" in low:
            layer.function = "Profile,NP"
        elif "f_mask" in low:
            layer.function = "Soldermask,Top"
        elif "b_mask" in low:
            layer.function = "Soldermask,Bot"
    return layer


# ── Excellon ─────────────────────────────────────────────────────────────────
def parse_excellon(text):
    tools, holes, cur = {}, [], None
    scale = 1.0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("INCH"):
            scale = 25.4
        m = re.fullmatch(r"T(\d+)C([\d.]+)", line)
        if m:
            tools[int(m.group(1))] = float(m.group(2)) * scale
            continue
        m = re.fullmatch(r"T(\d+)", line)
        if m:
            cur = int(m.group(1))
            continue
        m = re.fullmatch(r"X([+-]?[\d.]+)Y([+-]?[\d.]+)", line)
        if m and cur:
            holes.append((float(m.group(1)) * scale, float(m.group(2)) * scale,
                          tools.get(cur, 0.0)))
    return holes


# ── Loading ──────────────────────────────────────────────────────────────────
def load_package(path):
    path = Path(path)
    files = {}
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for n in zf.namelist():
                files[Path(n).name] = zf.read(n).decode("utf-8", "replace")
    else:
        for p in path.iterdir():
            if p.is_file():
                files[p.name] = p.read_text(errors="replace")

    pkg = Package(str(path), files=sorted(files))
    for name, text in files.items():
        low = name.lower()
        if low.endswith((".drl", ".xln", ".exc")):
            pkg.holes += parse_excellon(text)
        elif "%FS" in text:
            layer = parse_gerber(text, name)
            if layer.kind == "copper":
                pkg.copper.append(layer)
            elif layer.kind == "mask":
                pkg.masks.append(layer)
            elif layer.kind == "outline":
                pkg.outline = layer

    def order(l):
        i = l.copper_index
        return i if i is not None else 10_000      # "Lbottom" fallback → last
    pkg.copper.sort(key=order)
    return pkg


# ── Verification ─────────────────────────────────────────────────────────────
def _hole_at(pkg, x, y, tol=0.01):
    for i, (hx, hy, _) in enumerate(pkg.holes):
        if math.hypot(hx - x, hy - y) < tol:
            return i
    return None


def _winding(xs, ys):
    """Total signed angle (turns) swept around the origin. + = CCW."""
    a = np.unwrap(np.arctan2(ys, xs))
    return (a[-1] - a[0]) / (2 * math.pi)


def verify(pkg):
    """
    Returns (checks, chain_text). checks = [(ok: bool, message)].
    """
    checks = []
    n = len(pkg.copper)
    names = [l.filename for l in pkg.copper]
    checks.append((n >= 1, f"{n} copper layer file(s) found: " + ", ".join(names)))

    idx = [l.copper_index for l in pkg.copper]
    if n > 1:
        good = idx == list(range(1, n + 1))
        checks.append((good, "Stack order from file attributes: "
                       + " → ".join(f"L{i}" for i in idx) if good else
                       f"Layer numbering is inconsistent: {idx}"))

    # Each layer: one path whose two ends land on drill holes with pads
    edges = []            # (layer_no, hole_a, hole_b, turns)
    for li, layer in enumerate(pkg.copper, start=1):
        if not layer.paths:
            checks.append((False, f"L{li} ({layer.filename}) has no traces"))
            continue
        xs, ys, w = max(layer.paths, key=lambda p: len(p[0]))
        ha = _hole_at(pkg, xs[0], ys[0])
        hb = _hole_at(pkg, xs[-1], ys[-1])
        padded = all(any(math.hypot(fx - pkg.holes[h][0], fy - pkg.holes[h][1]) < 0.01
                         for fx, fy, _ in layer.flashes)
                     for h in (ha, hb) if h is not None)
        turns = _winding(xs, ys)
        if ha is None or hb is None or not padded:
            checks.append((False, f"L{li}: trace end doesn't land on a padded drill hole"))
        edges.append((li, ha, hb, turns))

    # Walk the series chain from a hole used by exactly one layer
    chain_text = ""
    complete = edges and all(e[1] is not None and e[2] is not None for e in edges)
    parallel = (complete and n > 1
                and len({frozenset((e[1], e[2])) for e in edges}) == 1
                and edges[0][1] != edges[0][2])
    if parallel:
        # Every layer runs between the same two holes: layers in PARALLEL.
        pad_a = edges[0][1]
        checks.append((True, f"All {n} layers joined in parallel between Pad A and Pad B"))
        chain_text = "Pad A → " + " ∥ ".join(f"L{e[0]}" for e in edges) + " → Pad B"
        senses = [t if a == pad_a else -t for _, a, _, t in edges]
        same = all(x > 0 for x in senses) or all(x < 0 for x in senses)
        turns_txt = ", ".join(f"L{i + 1}: {abs(x):.2f}" for i, x in enumerate(senses))
        checks.append((same, ("Current turns the same way on every layer — fields add"
                       if same else "A layer winds backwards — its field cancels!")
                       + f"  (turns {turns_txt})"))
        if len({round(abs(x), 2) for x in senses}) > 1:
            checks.append((False, "Parallel layers have different turn counts — "
                           "current will split unevenly"))
    elif complete:
        use = {}
        for li, a, b, _ in edges:
            use.setdefault(a, []).append(li)
            use.setdefault(b, []).append(li)
        ends = sorted((h for h, ls in use.items() if len(ls) == 1),
                      key=lambda h: min(use[h]))      # Pad A = the one on L1
        shared_ok = all(len(ls) <= 2 for ls in use.values())
        if len(ends) == 2 and shared_ok:
            hole, visited, parts = ends[0], [], ["Pad A"]
            while True:
                nxt = [e for e in edges if hole in (e[1], e[2]) and e[0] not in visited]
                if not nxt:
                    break
                li, a, b, _ = nxt[0]
                visited.append(li)
                hole = b if hole == a else a
                parts.append(f"L{li}")
                parts.append("Pad B" if hole == ends[1] else "via")
            series = len(visited) == n
            chain_text = " → ".join(parts)
            checks.append((series, f"All {n} layers joined in one series path"
                           if series else "Not every layer is in the series path"))
        else:
            checks.append((False, "Layers are not joined in a single series chain "
                           "(open circuit or a via joins more than 2 layers)"))

        # Same rotation sense as the current flows along the chain
        senses = []
        hole = ends[0] if len(ends) == 2 else edges[0][1]
        for li, a, b, t in sorted(edges, key=lambda e: e[0]):
            senses.append(t if a == hole else -t)
            hole = b if a == hole else a
        same = all(s > 0 for s in senses) or all(s < 0 for s in senses)
        turns_txt = ", ".join(f"L{i + 1}: {abs(s):.2f}" for i, s in enumerate(senses))
        checks.append((same, ("Current turns the same way on every layer — fields add"
                       if same else "A layer winds backwards — its field cancels!")
                       + f"  (turns {turns_txt})"))

    # All copper inside the outline, with clearance to the edge (any shape)
    if pkg.outline and pkg.outline.paths:
        from matplotlib.path import Path as MplPath
        ox = np.concatenate([np.asarray(p[0], float) for p in pkg.outline.paths])
        oy = np.concatenate([np.asarray(p[1], float) for p in pkg.outline.paths])
        poly = MplPath(np.column_stack([ox, oy]))
        ex0, ey0, ex1, ey1 = ox[:-1], oy[:-1], ox[1:], oy[1:]
        dx, dy = ex1 - ex0, ey1 - ey0
        L2 = np.where(dx * dx + dy * dy > 0, dx * dx + dy * dy, 1)

        def edge_dist(px, py):
            t = np.clip(((px[:, None] - ex0) * dx + (py[:, None] - ey0) * dy) / L2, 0, 1)
            return np.min(np.hypot(px[:, None] - (ex0 + t * dx),
                                   py[:, None] - (ey0 + t * dy)), axis=1)

        gap, outside = np.inf, False
        for layer in pkg.copper:
            for xs, ys, w in layer.paths:
                px, py = np.asarray(xs, float), np.asarray(ys, float)
                outside |= not poly.contains_points(np.column_stack([px, py])).all()
                gap = min(gap, float(np.min(edge_dist(px, py))) - w / 2)
            for fx, fy, d in layer.flashes:
                outside |= not poly.contains_point((fx, fy))
                gap = min(gap, float(edge_dist(np.array([fx]), np.array([fy]))[0]) - d / 2)
        bw, bh = float(np.ptp(ox)), float(np.ptp(oy))
        size = (f"board Ø {bw:.1f} mm" if abs(bw - bh) < 0.01 and len(ox) > 50
                else f"board {bw:.1f} × {bh:.1f} mm")
        if outside:
            checks.append((False, f"Copper outside the board outline ({size})"))
        else:
            checks.append((gap >= 0.3, f"Copper-to-edge clearance {gap:.2f} mm ({size})"))
    else:
        checks.append((False, "No board outline file found"))

    checks.append((len(pkg.holes) > 0, f"{len(pkg.holes)} plated drill hole(s)"))
    return checks, chain_text
