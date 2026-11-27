"""
Calculations tab: inductance, resistance, winding direction, Q, self-resonance
and heating for the coil in the Layer Viewer (the Gerbers on disk) or the
Design tab. The maths lives in analysis/calc.py.
"""
import math
import warnings

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QComboBox,
    QDoubleSpinBox, QGroupBox, QScrollArea, QSplitter, QPushButton, QApplication,
)
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT as NavToolbar,
)
from matplotlib.figure import Figure

from analysis.calc import (CalcParams, calculate, model_from_package,
                           model_from_design)
from viewer.layer_viewer import layer_colour, BG

GOOD, WARN, BAD, DIM = "#00cc66", "#F5A623", "#ff5555", "#888888"


# ── Formatting ───────────────────────────────────────────────────────────────
def si(value, unit, digits=3):
    """1.234e-6, 'H' → '1.23 µH'."""
    if value is None or not math.isfinite(value):
        return "—"
    if value == 0:
        return f"0 {unit}"
    prefixes = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"),
                (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")]
    for scale, p in prefixes:
        if abs(value) >= scale * 0.9995:
            v = value / scale
            break
    else:
        scale, p = 1e-12, "p"
        v = value / scale
    decimals = max(0, digits - 1 - int(math.floor(math.log10(abs(v)))))
    return f"{v:.{decimals}f} {p}{unit}"


def _card(label, value, sub="", colour="#ffffff"):
    return (f"<td bgcolor='#25252b' style='padding:8px'>"
            f"<span style='color:#888888; font-size:11px'>{label}</span><br>"
            f"<span style='color:{colour}; font-size:17px'><b>{value}</b></span>"
            + (f"<br><span style='color:#777777; font-size:10px'>{sub}</span>" if sub else "")
            + "</td>")


class CalculationsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pkg = None
        self._pkg_name = ""
        self._coil = None
        self._result = None

        root = QHBoxLayout(self)
        root.setContentsMargins(15, 15, 15, 15)
        root.setSpacing(15)

        # ── Left: inputs ─────────────────────────────────────────────────
        left = QVBoxLayout()

        src_group = QGroupBox()
        sg = QVBoxLayout(src_group)
        sg.addWidget(QLabel("Calculate from"))
        self.source = QComboBox()
        self.source.addItem("Loaded Gerbers (what JLCPCB gets)", "pkg")
        self.source.addItem("Design tab (current settings)", "design")
        self.source.currentIndexChanged.connect(self.recalc)
        sg.addWidget(self.source)
        self.source_label = QLabel("Generate a design or load Gerbers in the Layer Viewer.")
        self.source_label.setWordWrap(True)
        self.source_label.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        sg.addWidget(self.source_label)
        left.addWidget(src_group)

        form_group = QGroupBox()
        form = QFormLayout(form_group)
        form.setSpacing(10)

        self.freq = QDoubleSpinBox()
        self.freq.setRange(0.0, 999999.0)
        self.freq.setDecimals(3)
        self.freq.setValue(100.0)
        self.freq_unit = QComboBox()
        for name, mult in (("Hz", 1.0), ("kHz", 1e3), ("MHz", 1e6)):
            self.freq_unit.addItem(name, mult)
        self.freq_unit.setCurrentIndex(1)
        self.freq_unit.setMinimumWidth(70)
        self.freq_unit.setStyleSheet("min-width: 70px;")
        frow = QHBoxLayout()
        frow.addWidget(self.freq, stretch=1)
        frow.addWidget(self.freq_unit)

        self.current = QDoubleSpinBox()
        self.current.setRange(0.0, 100.0)
        self.current.setDecimals(2)
        self.current.setSingleStep(0.1)
        self.current.setValue(1.0)
        self.current.setSuffix(" A rms")

        self.temp = QDoubleSpinBox()
        self.temp.setRange(-40.0, 150.0)
        self.temp.setValue(25.0)
        self.temp.setSuffix(" °C")

        self.outer_cu = QComboBox()
        for oz in (1.0, 2.0):
            self.outer_cu.addItem(f"{oz:g} oz ({oz * 35:.0f} µm)", oz)
        self.inner_cu = QComboBox()
        for oz in (0.5, 1.0, 2.0):
            self.inner_cu.addItem(f"{oz:g} oz ({oz * 35:.1f} µm)".replace(".0 µm", " µm"), oz)

        self.board = QComboBox()
        for t in (0.8, 1.0, 1.2, 1.6, 2.0):
            self.board.addItem(f"{t:.1f} mm", t)
        self.board.setCurrentIndex(3)

        self.er = QDoubleSpinBox()
        self.er.setRange(1.0, 12.0)
        self.er.setDecimals(2)
        self.er.setSingleStep(0.1)
        self.er.setValue(4.4)

        form.addRow(QLabel("Frequency:"), frow)
        form.addRow(QLabel("Current:"), self.current)
        form.addRow(QLabel("Temperature:"), self.temp)
        form.addRow(QLabel("Outer copper:"), self.outer_cu)
        form.addRow(QLabel("Inner copper:"), self.inner_cu)
        form.addRow(QLabel("Board thickness:"), self.board)
        form.addRow(QLabel("FR-4 εr:"), self.er)
        for w in (self.freq, self.freq_unit, self.current, self.temp, self.outer_cu,
                  self.inner_cu, self.board, self.er):
            w.setMinimumHeight(32)
            sig = getattr(w, "valueChanged", None) or w.currentIndexChanged
            sig.connect(self.recalc)
        left.addWidget(form_group)

        hint = QLabel("JLCPCB defaults: 1 oz outer, 0.5 oz inner, 1.6 mm board. "
                      "Inner copper only matters for 4+ layers.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {DIM}; font-size: 11px;")
        left.addWidget(hint)

        self.copy_btn = QPushButton("Copy results")
        self.copy_btn.setEnabled(False)
        self.copy_btn.clicked.connect(self._copy)
        left.addWidget(self.copy_btn)
        left.addStretch()

        left_w = QWidget()
        left_w.setLayout(left)
        left_scroll = QScrollArea()
        left_scroll.setWidget(left_w)
        left_scroll.setWidgetResizable(True)
        left_scroll.setStyleSheet("QScrollArea { border: none; }")
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setFixedWidth(390)
        root.addWidget(left_scroll)

        # ── Right: results + frequency plot ──────────────────────────────
        self.results = QLabel("—")
        self.results.setTextFormat(Qt.TextFormat.RichText)
        self.results.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.results.setWordWrap(True)
        self.results.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.results.setStyleSheet("font-size: 12px; padding: 4px;")
        res_scroll = QScrollArea()
        res_scroll.setWidgetResizable(True)
        res_scroll.setWidget(self.results)
        res_scroll.setStyleSheet("QScrollArea { border: none; }")

        self.fig = Figure(facecolor=BG, layout="constrained")   # re-fits on resize
        self.canvas = FigureCanvas(self.fig)
        plot_w = QWidget()
        pv = QVBoxLayout(plot_w)
        pv.setContentsMargins(0, 0, 0, 0)
        tb = NavToolbar(self.canvas, plot_w)
        tb.setStyleSheet("background-color: #2a2a30;")
        pv.addWidget(tb)
        pv.addWidget(self.canvas)

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(res_scroll)
        split.addWidget(plot_w)
        split.setChildrenCollapsible(False)
        res_scroll.setMinimumHeight(260)
        plot_w.setMinimumHeight(220)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([620, 380])
        root.addWidget(split, stretch=1)

        self._update_source_items()

    # ── Data in ──────────────────────────────────────────────────────────
    def set_package(self, pkg, name=""):
        self._pkg, self._pkg_name = pkg, name
        self._update_source_items()
        self._select("pkg")

    def set_design(self, coil):
        self._coil = coil
        self._update_source_items()
        self._select("design")

    def _select(self, key):
        i = self.source.findData(key)
        if self.source.currentIndex() == i:
            self.recalc()
        else:
            self.source.setCurrentIndex(i)          # triggers recalc

    def _update_source_items(self):
        model = self.source.model()
        model.item(0).setEnabled(self._pkg is not None)
        model.item(1).setEnabled(self._coil is not None)

    def params(self):
        return CalcParams(
            freq_hz=self.freq.value() * self.freq_unit.currentData(),
            current_a=self.current.value(),
            temp_c=self.temp.value(),
            outer_oz=self.outer_cu.currentData(),
            inner_oz=self.inner_cu.currentData(),
            board_mm=self.board.currentData(),
            er=self.er.value(),
        )

    # ── Calculation ──────────────────────────────────────────────────────
    def recalc(self, *_):
        key = self.source.currentData()
        if key == "pkg" and self._pkg is not None:
            model = model_from_package(self._pkg)
            src = f"Gerbers: {self._pkg_name or 'loaded package'}"
        elif key == "design" and self._coil is not None:
            model = model_from_design(self._coil)
            src = "Design tab (not exported yet)" if self._pkg is None else "Design tab"
        else:
            self._show_message("Nothing to calculate yet — generate a design or "
                               "open Gerbers in the Layer Viewer.", DIM)
            return
        self.source_label.setText(src)
        try:
            with np.errstate(all="ignore"):
                r = calculate(model, self.params())
        except Exception as e:                       # bad geometry etc.
            self._show_message(f"Can't calculate: {e}", BAD)
            return
        self._result = r
        self.copy_btn.setEnabled(True)
        self.results.setText(self._html(r))
        self._plot(r)

    def _show_message(self, text, colour):
        self._result = None
        self.copy_btn.setEnabled(False)
        self.results.setText(f"<p style='color:{colour}; font-size:13px'>{text}</p>")
        self.fig.clear()
        self.canvas.draw()

    # ── Results text ─────────────────────────────────────────────────────
    def _html(self, r):
        p = r.params
        n = len(r.layers)
        f = si(p.freq_hz, "Hz")
        conn = r.model.connection
        shape = (r.shape or "circle")
        h = [f"<p style='font-size:15px; color:#ffffff'><b>{n}-layer {shape} coil, "
             f"layers in {conn}</b></p>",
             f"<p style='color:#aaaaaa; margin-top:0'>{r.model.chain_text}</p>"]

        # Key figures
        srf_col = (BAD if math.isfinite(r.srf_hz) and p.freq_hz > 0.5 * r.srf_hz else
                   WARN if math.isfinite(r.srf_hz) and p.freq_hz > 0.2 * r.srf_hz else "#ffffff")
        dT_col = BAD if r.dT_max_c > 40 else WARN if r.dT_max_c > 20 else "#ffffff"
        cards = [
            _card("Inductance", si(r.L_low_uH * 1e-6, "H"),
                  f"apparent @ {f}: {si(r.L_uH * 1e-6, 'H')}"),
            _card("DC resistance", si(r.R_dc, "Ω"), f"at {p.temp_c:g} °C"),
            _card(f"AC resistance @ {f}", si(r.R_ac, "Ω"),
                  f"skin depth {r.skin_depth_um:.0f} µm" if math.isfinite(r.skin_depth_um)
                  else "DC"),
            _card(f"Q @ {f}", (f"{r.Q:.1f}" if r.Q >= 0 else "above SRF")
                  if p.freq_hz > 0 else "—",
                  f"X = {si(r.X_ohm, 'Ω')}"),
        ]
        cards2 = [
            _card("Self-resonance", si(r.srf_hz, "Hz"), "rough, fringing ignored",
                  srf_col),
            _card("Parasitic C", si(r.C_pF * 1e-12, "F"),
                  f"layers {si(r.C_interlayer_pF * 1e-12, 'F')}, "
                  f"turns {si(r.C_intralayer_pF * 1e-12, 'F')}"),
            _card(f"Loss @ {p.current_a:g} A", si(r.power_w, "W"), "I²·R_ac"),
            _card("Temp rise (hottest layer)", f"{r.dT_max_c:.0f} °C",
                  "IPC-2221, lower bound", dT_col),
        ]
        h.append("<table cellspacing='6' width='100%'><tr>" + "".join(cards) +
                 "</tr><tr>" + "".join(cards2) + "</tr></table>")

        # Winding direction
        if r.winding_ok:
            h.append(f"<p style='color:{GOOD}'>✔ Current goes round the same way on "
                     "every layer — the fields add.</p>")
        else:
            bad = [f"L{l.index + 1}" for l in r.layers if l.sense != r.layers[0].sense]
            h.append(f"<p style='color:{BAD}'>✘ {', '.join(bad)} wind"
                     f"{'s' if len(bad) == 1 else ''} the opposite way to L1 — "
                     "its field cancels the others (negative coupling below).</p>")

        th = "".join(f"<th align='left' style='color:#888888; padding:3px 8px'>{c}</th>"
                     for c in ("Layer", "Current flows", "Spiral", "Turns",
                               "Radius" if shape == "circle" else "Half-size",
                               "Length", "Copper", "Height", "L (alone)", "R dc",
                               f"R @ {f}", "Current", "ΔT"))
        rows = [f"<tr>{th}</tr>"]
        for l in r.layers:
            c = layer_colour(l.index, n)
            rot = "↺ CCW" if l.sense > 0 else "↻ CW"
            rot_col = "#dddddd" if l.sense == r.layers[0].sense else BAD
            cells = [
                f"<b style='color:{c}'>L{l.index + 1}</b>",
                f"<span style='color:{rot_col}'>{rot}</span>",
                l.direction, f"{l.turns:.2f}",
                f"{l.r_min_mm:.2f}–{l.r_max_mm:.2f} mm", f"{l.length_mm:.0f} mm",
                f"{l.width_mm:.2f} mm × {l.copper_um:.0f} µm", f"{l.z_mm:.2f} mm",
                si(l.L_self_uH * 1e-6, "H"), si(l.R_dc, "Ω"), si(l.R_ac, "Ω"),
                si(l.current_a, "A"),
                f"<span style='color:{BAD if l.dT_c > 40 else WARN if l.dT_c > 20 else '#dddddd'}'>"
                f"{l.dT_c:.0f} °C</span>",
            ]
            rows.append("<tr>" + "".join(f"<td style='padding:3px 8px; color:#dddddd'>{x}</td>"
                                         for x in cells) + "</tr>")
        h.append("<p style='color:#ffffff; margin-bottom:2px'><b>Per layer</b> "
                 "<span style='color:#888888'>(direction seen from the top, following "
                 "the current from Pad A)</span></p>")
        h.append("<table cellspacing='0'>" + "".join(rows) + "</table>")

        # Coupling matrix
        if n > 1:
            hdr = "<th></th>" + "".join(
                f"<th style='color:{layer_colour(j, n)}; padding:3px 10px'>L{j + 1}</th>"
                for j in range(n))
            rows = [f"<tr>{hdr}</tr>"]
            for i in range(n):
                cells = [f"<td style='color:{layer_colour(i, n)}; padding:3px 10px'>"
                         f"<b>L{i + 1}</b></td>"]
                for j in range(n):
                    k = r.coupling[i, j]
                    col = BAD if k < 0 else ("#555555" if i == j else "#dddddd")
                    cells.append(f"<td align='right' style='color:{col}; padding:3px 10px'>"
                                 f"{k:+.2f}</td>")
                rows.append("<tr>" + "".join(cells) + "</tr>")
            h.append("<p style='color:#ffffff; margin-bottom:2px'><b>Coupling between "
                     "layers (k)</b> <span style='color:#888888'>+1 = fully adding, "
                     "negative = cancelling</span></p>")
            h.append("<table cellspacing='0'>" + "".join(rows) + "</table>")

        # Cross-check + notes
        notes = list(r.notes)
        sheet = r.L_sheet_uH
        l1 = r.layers[0].L_self_uH
        if sheet > 0:
            diff = 100 * (l1 - sheet) / sheet
            notes.append(f"Cross-check: L1 alone is {si(l1 * 1e-6, 'H')} by the field "
                         f"calculation vs {si(sheet * 1e-6, 'H')} by the published "
                         f"{shape} spiral formula ({diff:+.0f} %; within ~5 % is normal).")
        elif shape == "rectangle":
            notes.append("No standard formula exists for rectangular spirals to cross-check "
                         "against; the field calculation is the same one that matches the "
                         "published formulas for the other shapes within ~5 %.")
        if n > 1:
            gaps = ", ".join(f"{(r.layers[k + 1].z_mm - r.layers[k].z_mm):.2f}"
                             for k in range(n - 1))
            notes.append(f"Layer spacing used (centre to centre): {gaps} mm "
                         f"— JLCPCB {p.board_mm:g} mm stackup, approximate.")
        if conn == "parallel":
            notes.append("Parallel layers aren't perfectly coupled, so the inductance "
                         "is a bit below one layer on its own.")
        notes.append("AC resistance includes skin effect only; proximity effect "
                     "between turns isn't modelled.")
        h.append("<p style='color:#ffffff; margin-bottom:2px'><b>Notes</b></p>")
        h.append("".join(f"<p style='color:{WARN if i < len(r.notes) else '#999999'}; "
                         f"margin:0 0 4px 0'>• {t}</p>" for i, t in enumerate(notes)))
        return "".join(h)

    # ── Plot ─────────────────────────────────────────────────────────────
    def _plot(self, r):
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        ax2 = ax.twinx()
        for a in (ax, ax2):
            a.set_facecolor(BG)
            a.tick_params(colors="#888888", labelsize=8)
            for s in a.spines.values():
                s.set_edgecolor("#2a2a30")
        ax.semilogx(r.sweep_f, r.sweep_Q, color="#4aa3ff", linewidth=1.6, label="Q")
        ax2.semilogx(r.sweep_f, r.sweep_R, color="#f5c542", linewidth=1.6,
                     label="R (ac)")
        ax.set_ylabel("Q", color="#4aa3ff", fontsize=9)
        ax2.set_ylabel("R (Ω)", color="#f5c542", fontsize=9)
        ax.set_xlabel("Frequency (Hz)", color="#888888", fontsize=9)
        ax.grid(True, which="major", color="#2a2a30", linewidth=0.6)
        if r.params.freq_hz > 0:
            ax.axvline(r.params.freq_hz, color="#ffffff", linestyle="--", linewidth=0.9)
            ax.text(r.params.freq_hz, ax.get_ylim()[1], " operating", color="#ffffff",
                    fontsize=8, va="top")
        if math.isfinite(r.srf_hz):
            ax.set_xlim(r.sweep_f[0], r.srf_hz * 1.15)
            ax.axvline(r.srf_hz, color=BAD, linestyle="--", linewidth=0.9)
            ax.text(r.srf_hz, ax.get_ylim()[1] * 0.9, " SRF", color=BAD, fontsize=8,
                    va="top")
        ax.set_title("Q and AC resistance vs frequency, up to self-resonance",
                     color="#aaaaaa", fontsize=9)
        with warnings.catch_warnings():          # harmless while the tab is hidden
            warnings.simplefilter("ignore", UserWarning)
            self.canvas.draw()

    # ── Copy ─────────────────────────────────────────────────────────────
    def _copy(self):
        r = self._result
        if not r:
            return
        p = r.params
        lines = [
            f"{len(r.layers)}-layer {r.shape} spiral coil, layers in {r.model.connection}",
            f"Path: {r.model.chain_text}",
            f"Inductance: {si(r.L_low_uH * 1e-6, 'H')} "
            f"(apparent {si(r.L_uH * 1e-6, 'H')} @ {si(p.freq_hz, 'Hz')})",
            f"R dc: {si(r.R_dc, 'Ω')} @ {p.temp_c:g} °C   R ac: {si(r.R_ac, 'Ω')}",
            f"Q: {r.Q:.1f}   Self-resonance ≈ {si(r.srf_hz, 'Hz')}   "
            f"C ≈ {si(r.C_pF * 1e-12, 'F')}",
            f"Loss @ {p.current_a:g} A rms: {si(r.power_w, 'W')}   "
            f"Max ΔT ≈ {r.dT_max_c:.0f} °C",
            "Winding: " + ("all layers same direction" if r.winding_ok else
                           "LAYER(S) WOUND BACKWARDS"),
        ]
        for l in r.layers:
            lines.append(f"  L{l.index + 1}: {'CCW' if l.sense > 0 else 'CW'}, "
                         f"{l.direction}, {l.turns:.2f} turns, "
                         f"{l.length_mm:.0f} mm, R {si(l.R_dc, 'Ω')}")
        QApplication.clipboard().setText("\n".join(lines))
