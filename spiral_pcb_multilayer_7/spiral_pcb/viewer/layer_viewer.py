"""
Layer Viewer tab: loads an exported zip (or any Gerber folder) back from disk,
lets you switch each copper layer on/off, shows an exploded 3D stack, and
lists the checks that prove the board really is multi-layer and wired in
series or parallel.
"""
from pathlib import Path
import warnings

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QCheckBox,
    QTabWidget, QFileDialog, QGroupBox, QScrollArea,
)
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT as NavToolbar,
)
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from viewer.gerber_reader import load_package, verify

BG = "#111115"
LAYER_COLOURS = ["#e8504a", "#f5c542", "#c46bff", "#4ae8a0", "#ff8c3a", "#4aa3ff"]
BOTTOM_COLOUR = "#4aa3ff"


def _plot3(ax, *args, **kw):
    """3D line clipped to the axes box (so zooming doesn't spill outside)."""
    try:
        return ax.plot(*args, axlim_clip=True, **kw)
    except TypeError:                 # matplotlib older than 3.10
        return ax.plot(*args, **kw)


def layer_colour(i, n):
    return BOTTOM_COLOUR if (i == n - 1 and n > 1) else LAYER_COLOURS[i % len(LAYER_COLOURS)]


def _style(ax, three_d=False):
    ax.set_facecolor(BG)
    if three_d:
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor(BG)
            pane.set_edgecolor("#2a2a30")
        ax.tick_params(colors="#555555", labelsize=7)
        ax.grid(False)
    else:
        ax.tick_params(colors="#555555", labelsize=8)
        for s in ax.spines.values():
            s.set_edgecolor("#2a2a30")
        ax.set_aspect("equal")


class LayerViewerTab(QWidget):
    loaded = pyqtSignal(object, str)      # (Package, file/folder name)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pkg = None
        self.layer_boxes = []

        root = QHBoxLayout(self)
        root.setContentsMargins(15, 15, 15, 15)
        root.setSpacing(15)

        # ── Left: file + layer toggles + checks ──────────────────────────
        left = QVBoxLayout()

        self.source_label = QLabel("Export Gerbers, or open a zip / folder.")
        self.source_label.setWordWrap(True)
        self.source_label.setStyleSheet("color: #888888; font-size: 12px;")
        left.addWidget(self.source_label)

        btns = QHBoxLayout()
        open_zip = QPushButton("Open zip…")
        open_zip.clicked.connect(self._pick_zip)
        open_dir = QPushButton("Open folder…")
        open_dir.clicked.connect(self._pick_dir)
        btns.addWidget(open_zip)
        btns.addWidget(open_dir)
        left.addLayout(btns)

        self.layers_group = QGroupBox("Copper layers")
        self.layers_layout = QVBoxLayout(self.layers_group)
        left.addWidget(self.layers_group)

        extras = QGroupBox()
        ex = QVBoxLayout(extras)
        self.drill_box = QCheckBox("Drill holes / vias")
        self.outline_box = QCheckBox("Board outline")
        for b in (self.drill_box, self.outline_box):
            b.setChecked(True)
            b.stateChanged.connect(self.redraw)
            ex.addWidget(b)
        row = QHBoxLayout()
        all_btn = QPushButton("All layers")
        all_btn.clicked.connect(lambda: self._set_all(True))
        none_btn = QPushButton("No layers")
        none_btn.clicked.connect(lambda: self._set_all(False))
        row.addWidget(all_btn)
        row.addWidget(none_btn)
        ex.addLayout(row)
        left.addWidget(extras)

        checks_title = QLabel("Verification")
        checks_title.setStyleSheet("font-weight: bold; margin-top: 8px;")
        left.addWidget(checks_title)

        self.checks_label = QLabel("—")
        self.checks_label.setWordWrap(True)
        self.checks_label.setTextFormat(Qt.TextFormat.RichText)
        self.checks_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.checks_label.setStyleSheet("font-size: 12px;")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.checks_label)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        left.addWidget(scroll, stretch=1)

        left_w = QWidget()
        left_w.setLayout(left)
        left_w.setFixedWidth(330)
        root.addWidget(left_w)

        # ── Right: top view + exploded 3D ────────────────────────────────
        self.views = QTabWidget()
        self.fig2d = Figure(facecolor=BG)
        self.canvas2d = FigureCanvas(self.fig2d)
        self.fig3d = Figure(facecolor=BG)
        self.canvas3d = FigureCanvas(self.fig3d)

        for title, canvas in (("Top view (stacked)", self.canvas2d),
                              ("3D exploded stack", self.canvas3d)):
            w = QWidget()
            v = QVBoxLayout(w)
            v.setContentsMargins(0, 0, 0, 0)
            tb = NavToolbar(canvas, w)
            tb.setStyleSheet("background-color: #2a2a30;")
            v.addWidget(tb)
            v.addWidget(canvas)
            self.views.addTab(w, title)
        root.addWidget(self.views, stretch=1)

    # ── Loading ──────────────────────────────────────────────────────────
    def _pick_zip(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open Gerber zip", "", "Zip (*.zip)")
        if p:
            self.load(p)

    def _pick_dir(self):
        p = QFileDialog.getExistingDirectory(self, "Open Gerber folder")
        if p:
            self.load(p)

    def load(self, path):
        self.pkg = load_package(path)
        self.source_label.setText(f"Loaded from disk: {Path(path).name}\n"
                                  f"{len(self.pkg.files)} files")
        self.source_label.setStyleSheet("color: #cccccc; font-size: 12px;")
        self._build_layer_boxes()
        self._show_checks()
        self.redraw()
        self.loaded.emit(self.pkg, Path(path).name)

    def _build_layer_boxes(self):
        for b in self.layer_boxes:
            self.layers_layout.removeWidget(b)
            b.deleteLater()
        self.layer_boxes = []
        n = len(self.pkg.copper)
        for i, layer in enumerate(self.pkg.copper):
            c = layer_colour(i, n)
            side = layer.function.split(",")[-1]
            box = QCheckBox(f"L{i + 1}  {layer.filename}   ({side})")
            box.setChecked(True)
            box.setStyleSheet(f"QCheckBox {{ color: {c}; font-weight: bold; }}")
            box.stateChanged.connect(self.redraw)
            self.layers_layout.addWidget(box)
            self.layer_boxes.append(box)

    def _set_all(self, on):
        for b in self.layer_boxes:
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
        self.redraw()

    def _show_checks(self):
        checks, chain = verify(self.pkg)
        rows = []
        for ok, msg in checks:
            colour = "#00cc66" if ok else "#ff5555"
            mark = "✔" if ok else "✘"
            rows.append(f"<p style='color:{colour}; margin:0 0 6px 0'>{mark} {msg}</p>")
        if chain:
            rows.append(f"<p style='color:#aaaaaa; margin-top:8px'><b>Current path:</b><br>{chain}</p>")
        all_ok = all(ok for ok, _ in checks)
        head = ("<p style='color:#00cc66; font-size:14px'><b>PASS — "
                f"{len(self.pkg.copper)}-layer coil</b></p>" if all_ok else
                "<p style='color:#ff5555; font-size:14px'><b>Problems found</b></p>")
        self.checks_label.setText(head + "".join(rows))

    # ── Drawing ──────────────────────────────────────────────────────────
    def redraw(self, *_):
        if not self.pkg:
            return
        self._draw_2d()
        self._draw_3d()

    def _visible(self):
        return [(i, l) for i, (l, b) in enumerate(zip(self.pkg.copper, self.layer_boxes))
                if b.isChecked()]

    def _draw_2d(self):
        fig = self.fig2d
        fig.clear()
        ax = fig.add_subplot(111)
        _style(ax)
        n = len(self.pkg.copper)
        vis = self._visible()
        # Draw bottom layer first so the top layer sits on top, like looking down
        for i, layer in sorted(vis, key=lambda t: -t[0]):
            c = layer_colour(i, n)
            alpha = 0.9 if len(vis) == 1 else 0.6
            for xs, ys, w in layer.paths:
                ax.plot(xs, ys, color=c, linewidth=max(0.6, w * 2.5), alpha=alpha,
                        solid_capstyle="round")
            for fx, fy, d in layer.flashes:
                ax.add_patch(Circle((fx, fy), d / 2, color=c, alpha=alpha))
            # Arrow showing which way the current flows on this layer
            if layer.paths:
                xs, ys, _ = max(layer.paths, key=lambda p: len(p[0]))
                k = len(xs) // 2
                ax.annotate("", xy=(xs[k + 3], ys[k + 3]), xytext=(xs[k], ys[k]),
                            arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2))
        if self.outline_box.isChecked() and self.pkg.outline:
            for xs, ys, _ in self.pkg.outline.paths:
                ax.plot(xs, ys, color="#888888", linewidth=0.8, linestyle="--")
        if self.drill_box.isChecked():
            for hx, hy, d in self.pkg.holes:
                ax.add_patch(Circle((hx, hy), d / 2, color="black", zorder=10))
        names = ", ".join(f"L{i + 1}" for i, _ in vis) or "none"
        ax.set_title(f"Showing: {names}", color="#aaaaaa", fontsize=10)
        ax.set_xlabel("mm", color="#555555", fontsize=9)
        ax.autoscale_view()
        with warnings.catch_warnings():      # canvas may not be sized yet
            warnings.simplefilter("ignore")
            fig.tight_layout()
        self.canvas2d.draw()

    def _draw_3d(self):
        fig = self.fig3d
        fig.clear()
        ax = fig.add_subplot(111, projection="3d")
        _style(ax, three_d=True)
        n = len(self.pkg.copper)
        R = 10.0
        t = np.linspace(0, 2 * np.pi, 120)
        ox, oy = R * np.cos(t), R * np.sin(t)
        if self.pkg.outline and self.pkg.outline.paths:
            ox = np.concatenate([np.asarray(p[0], float) for p in self.pkg.outline.paths])
            oy = np.concatenate([np.asarray(p[1], float) for p in self.pkg.outline.paths])
            R = float(np.max(np.hypot(ox, oy)))
        gap = R * 0.35                     # exaggerated layer spacing
        z_of = lambda i: -i * gap

        vis = dict(self._visible())
        for i, layer in enumerate(self.pkg.copper):
            z = z_of(i)
            c = layer_colour(i, n)
            if self.outline_box.isChecked():
                _plot3(ax, ox, oy, np.full_like(ox, z), color="#444450", linewidth=0.6)
            if i in vis:
                for xs, ys, w in layer.paths:
                    _plot3(ax, xs, ys, np.full_like(xs, z), color=c, linewidth=1.0)
            ax.text(float(ox.max()) * 1.05, 0, z, f"L{i + 1}", color=c, fontsize=9)

        # Holes: copper pad rings where a layer connects, a solid post between
        # the connected layers, and a faint dashed line where the drill only
        # passes through a layer without touching it.
        if self.drill_box.isChecked():
            t = np.linspace(0, 2 * np.pi, 40)
            for hx, hy, d in self.pkg.holes:
                pads = {}
                for i, l in enumerate(self.pkg.copper):
                    for fx, fy, pd in l.flashes:
                        if np.hypot(fx - hx, fy - hy) < 0.01:
                            pads[i] = pd
                if not pads:
                    continue
                lo, hi = min(pads), max(pads)
                if lo > 0:                                   # bare drill above
                    _plot3(ax, [hx, hx], [hy, hy], [z_of(0), z_of(lo)],
                           color="#777780", linewidth=1.0, linestyle=(0, (2, 2)))
                if hi < n - 1:                               # bare drill below
                    _plot3(ax, [hx, hx], [hy, hy], [z_of(hi), z_of(n - 1)],
                           color="#777780", linewidth=1.0, linestyle=(0, (2, 2)))
                if hi > lo:                                  # plated connection
                    _plot3(ax, [hx, hx], [hy, hy], [z_of(lo), z_of(hi)],
                           color="white", linewidth=2.2)
                for i, pd in pads.items():
                    c = layer_colour(i, n) if i in vis else "#777780"
                    r = pd / 2
                    _plot3(ax, hx + r * np.cos(t), hy + r * np.sin(t),
                           np.full_like(t, z_of(i)), color=c, linewidth=2.0)

        ax.set_box_aspect((1, 1, 0.75 if n > 1 else 0.2))
        ax.set_zticks([z_of(i) for i in range(n)])
        ax.set_zticklabels([f"L{i + 1}" for i in range(n)])
        ax.view_init(elev=22, azim=-60)
        ax.set_title("Ring = pad   White = connection   Dashed = drill only",
                     color="#aaaaaa", fontsize=9)
        fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9)
        self.canvas3d.draw()
