"""
Writes a complete, multi-layer fabrication package for a Coil.

Files (KiCad naming with Protel extensions, which JLCPCB detects automatically):
    spiral-F_Cu.gtl        top copper                 (layer 1)
    spiral-In1_Cu.g1       inner copper 1             (layer 2, 4+ layer boards)
    spiral-In2_Cu.g2       inner copper 2             (layer 3, 4+ layer boards)
    ...
    spiral-B_Cu.gbl        bottom copper              (last layer, 2+ layer boards)
    spiral-F_Mask.gts      top solder mask   (openings on the two terminals)
    spiral-B_Mask.gbs      bottom solder mask
    spiral-Edge_Cuts.gm1   board outline
    spiral.drl             Excellon drill file (vias + terminals, plated)
    spiral_gerbers.zip     all of the above

Every Gerber carries an X2 %TF.FileFunction% attribute (e.g. Copper,L2,Inr),
so viewers and fabs know exactly where each file sits in the stack.
"""
from pathlib import Path
import datetime
import zipfile

GEN = "%TF.GenerationSoftware,SpiralPCB,PrecisionSpiralDesigner,2.0*%"


def _u(mm):
    """mm → Gerber integer units for format 4.6 (1 unit = 1 nm)."""
    return int(round(float(mm) * 1_000_000))


def _header(file_function, polarity="Positive"):
    return [
        GEN,
        f"%TF.CreationDate,{datetime.datetime.now().isoformat(timespec='seconds')}*%",
        f"%TF.FileFunction,{file_function}*%",
        f"%TF.FilePolarity,{polarity}*%",
        "%FSLAX46Y46*%",
        "%MOMM*%",
        "%LPD*%",
    ]


def _write(path, lines):
    Path(path).write_text("\n".join(lines) + "\n")


def copper_file_info(index, n_layers):
    """(file suffix, X2 file function) for copper layer `index` (0 = top)."""
    if index == 0:
        return "F_Cu.gtl", f"Copper,L1,Top"
    if index == n_layers - 1:
        return "B_Cu.gbl", f"Copper,L{n_layers},Bot"
    return f"In{index}_Cu.g{index}", f"Copper,L{index + 1},Inr"


def write_copper(coil, layer, filepath):
    lines = _header(copper_file_info(layer.index, coil.n_layers)[1])
    lines.append(f"%ADD10C,{coil.trace_width:.4f}*%")   # trace
    # One aperture per distinct pad size on this layer
    pads = sorted({h.pad for h in coil.holes if layer.index in h.layers})
    pad_codes = {}
    for i, size in enumerate(pads):
        code = 11 + i
        pad_codes[size] = code
        lines.append(f"%ADD{code}C,{size:.4f}*%")

    # The whole layer is one continuous path: hole → spiral → hole
    lines += ["G01*", "D10*",
              f"X{_u(layer.x[0])}Y{_u(layer.y[0])}D02*"]
    for x, y in zip(layer.x[1:], layer.y[1:]):
        lines.append(f"X{_u(x)}Y{_u(y)}D01*")

    # Flash a pad on every hole this layer connects to
    for h in coil.holes:
        if layer.index in h.layers:
            lines.append(f"D{pad_codes[h.pad]}*")
            lines.append(f"X{_u(h.x)}Y{_u(h.y)}D03*")

    lines.append("M02*")
    _write(filepath, lines)


def write_mask(coil, filepath, side):
    """Solder mask: open only the two terminal pads (vias stay covered)."""
    lines = _header(f"Soldermask,{side}", polarity="Negative")
    terminals = [h for h in coil.holes if h.kind == "terminal"]
    sizes = sorted({h.pad + 0.1 for h in terminals})
    codes = {}
    for i, s in enumerate(sizes):
        codes[s] = 10 + i
        lines.append(f"%ADD{10 + i}C,{s:.4f}*%")
    for h in terminals:
        lines.append(f"D{codes[h.pad + 0.1]}*")
        lines.append(f"X{_u(h.x)}Y{_u(h.y)}D03*")
    lines.append("M02*")
    _write(filepath, lines)


def write_edge_cuts(coil, filepath):
    """Board outline: a true circle (four 90° arcs) for round boards, or the
    closed polygon for square / rectangle / octagon boards."""
    lines = _header("Profile,NP")
    lines += ["%ADD10C,0.0500*%", "D10*"]
    if coil.shape == "circle":
        r = coil.board_radius
        lines += ["G75*", f"X{_u(r)}Y0D02*"]
        sx, sy = r, 0
        for ex, ey in ((0, r), (-r, 0), (0, -r), (r, 0)):
            # I/J = offset from the arc's START point to the centre (0, 0)
            lines.append(f"G03X{_u(ex)}Y{_u(ey)}I{_u(-sx)}J{_u(-sy)}D01*")
            sx, sy = ex, ey
    else:
        xs, ys = coil.outline_x, coil.outline_y
        lines += ["G01*", f"X{_u(xs[0])}Y{_u(ys[0])}D02*"]
        for x, y in zip(xs[1:], ys[1:]):
            lines.append(f"X{_u(x)}Y{_u(y)}D01*")
    lines += ["G01*", "M02*"]
    _write(filepath, lines)


def write_drill(coil, filepath):
    """Excellon drill file with explicit decimal points (no format guessing)."""
    tools = {}
    for h in coil.holes:
        tools.setdefault(h.drill, []).append(h)
    lines = ["M48",
             "; Precision Spiral PCB Designer",
             "; #@! TF.FileFunction,Plated,1,{},PTH".format(coil.n_layers),
             "METRIC"]
    for i, d in enumerate(sorted(tools), start=1):
        lines.append(f"T{i}C{d:.3f}")
    lines += ["%", "G90", "G05"]
    for i, d in enumerate(sorted(tools), start=1):
        lines.append(f"T{i}")
        for h in tools[d]:
            lines.append(f"X{h.x:.4f}Y{h.y:.4f}")
    lines.append("M30")
    _write(filepath, lines)


def export_gerber_package(coil, output_dir, basename="spiral"):
    """
    Writes every file and zips them. Returns
        {"zip": Path, "files": [names], "layers": n_layers}
    """
    if coil.errors:
        raise ValueError("Coil has design errors:\n" + "\n".join(coil.errors))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written = []
    for layer in coil.layers:
        suffix, _ = copper_file_info(layer.index, coil.n_layers)
        p = out / f"{basename}-{suffix}"
        write_copper(coil, layer, p)
        written.append(p)

    for side, suffix in (("Top", "F_Mask.gts"), ("Bot", "B_Mask.gbs")):
        p = out / f"{basename}-{suffix}"
        write_mask(coil, p, side)
        written.append(p)

    p = out / f"{basename}-Edge_Cuts.gm1"
    write_edge_cuts(coil, p)
    written.append(p)

    p = out / f"{basename}.drl"
    write_drill(coil, p)
    written.append(p)

    zip_path = out / f"{basename}_gerbers.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in written:
            zf.write(f, f.name)

    return {"zip": zip_path,
            "files": [f.name for f in written],
            "layers": coil.n_layers}
