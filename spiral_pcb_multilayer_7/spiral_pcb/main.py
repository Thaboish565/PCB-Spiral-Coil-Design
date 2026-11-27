import sys
from pathlib import Path
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QFormLayout, QPushButton, QDoubleSpinBox, QSpinBox, QComboBox,
    QLabel, QGroupBox, QTabWidget, QMessageBox, QScrollArea, QFrame
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

# Matplotlib embedded in Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Circle
import numpy as np

# Our modules
from core.coil import compute_coil, SUPPORTED_LAYERS, SHAPE_LABELS
from export.gerber import export_gerber_package
from viewer.layer_viewer import LayerViewerTab, layer_colour
from viewer.calc_tab import CalculationsTab


# ── SPIRAL CANVAS ────────────────────────────────────────────────────────────
class SpiralCanvas(FigureCanvas):
    """Matplotlib figure embedded inside the Qt window."""

    def __init__(self, parent=None):
        self.fig = Figure(facecolor="#111115")
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self._style_axes()

    def _style_axes(self):
        self.ax.set_facecolor("#111115")
        self.ax.tick_params(colors="#555555")
        self.ax.set_aspect("equal")
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#2a2a30")
        self.ax.set_xlabel("mm", color="#555555", fontsize=9)
        self.ax.set_ylabel("mm", color="#555555", fontsize=9)
        self.fig.tight_layout(pad=1.5)

    def plot_coil(self, coil):
        self.ax.clear()
        self._style_axes()
        n = coil.n_layers
        lw = max(0.8, coil.trace_width * 2.5)

        # Bottom layer first so the top layer is drawn over it
        for layer in reversed(coil.layers):
            self.ax.plot(layer.x, layer.y, color=layer_colour(layer.index, n),
                         linewidth=lw, alpha=0.9 if n == 1 else 0.6,
                         solid_capstyle="round", label=f"L{layer.index + 1} {layer.name}")

        self.ax.plot(coil.outline_x, coil.outline_y, color="#3a3a42",
                     linewidth=0.8, linestyle="--")

        for h in coil.holes:
            colour = "#ffffff" if h.kind == "via" else "#00ff88"
            self.ax.add_patch(Circle(
                (h.x, h.y), h.pad / 2, fill=False, edgecolor=colour, linewidth=1.2, zorder=5))
        self.ax.legend(facecolor="#1e1e24", labelcolor="#aaaaaa", fontsize=8,
                       loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
        self.fig.tight_layout(pad=1.5)
        self.draw()


# ── MAIN WINDOW ──────────────────────────────────────────────────────────────
class SpiralPCBGenerator(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Precision Spiral PCB Designer")
        self.setMinimumSize(1000, 680)
        self.apply_custom_style()

        self._coil = None

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        root_layout = QVBoxLayout(main_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        root_layout.addWidget(self.tabs)

        self.tabs.addTab(self._build_design_tab(), "  Design  ")

        self.viewer_tab = LayerViewerTab()
        self.tabs.addTab(self.viewer_tab, "  Layer Viewer  ")

        self.calc_tab = CalculationsTab()
        self.tabs.addTab(self.calc_tab, "  Calculations  ")
        self.viewer_tab.loaded.connect(self.calc_tab.set_package)

    # ── TAB 1: DESIGN ────────────────────────────────────────────
    def _build_design_tab(self):
        tab = QWidget()
        main_layout = QHBoxLayout(tab)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # LEFT: controls
        left_panel = QVBoxLayout()

        header = QLabel("Spiral Parameters")
        header.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        left_panel.addWidget(header)

        form_group = QGroupBox()
        form_layout = QFormLayout(form_group)
        form_layout.setSpacing(15)

        # Coil shape
        self.shape = QComboBox()
        for key, label in SHAPE_LABELS.items():
            self.shape.addItem(label, key)
        self.shape.currentIndexChanged.connect(self.on_shape_changed)

        self.aspect = QDoubleSpinBox()
        self.aspect.setRange(1.0, 6.0)
        self.aspect.setSingleStep(0.1)
        self.aspect.setValue(2.0)
        self.aspect.setPrefix("× ")
        self.aspect.setToolTip("Width ÷ height of the inner opening (rectangle only)")

        self.corner_radius = QDoubleSpinBox()
        self.corner_radius.setRange(0.0, 5.0)
        self.corner_radius.setSingleStep(0.1)
        self.corner_radius.setValue(0.0)
        self.corner_radius.setSuffix(" mm")
        self.corner_radius.setSpecialValueText("Sharp")
        self.corner_radius.setToolTip("Rounds every corner of the spiral with this radius")

        # Spinboxes
        self.inner_radius = QDoubleSpinBox()
        self.inner_radius.setRange(0.1, 500.0)
        self.inner_radius.setValue(5.0)
        self.inner_radius.setSuffix(" mm")

        # Upper limit for the finished board; the real size comes from
        # inner radius + pitch × turns, plus room for the vias and edge.
        self.outer_radius = QDoubleSpinBox()
        self.outer_radius.setRange(1.0, 1000.0)
        self.outer_radius.setValue(50.0)
        self.outer_radius.setSuffix(" mm")
        self.outer_radius.setToolTip("Largest board dimension you have room for "
                                     "(diameter, or the longest side)")

        self.line_thickness = QDoubleSpinBox()
        self.line_thickness.setRange(0.05, 10.0)
        self.line_thickness.setValue(0.25)
        self.line_thickness.setSingleStep(0.05)
        self.line_thickness.setSuffix(" mm")

        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(0.05, 10.0)
        self.spacing.setValue(0.25)
        self.spacing.setSingleStep(0.05)
        self.spacing.setSuffix(" mm")

        self.turns = QSpinBox()
        self.turns.setRange(1, 100)
        self.turns.setValue(10)

        # Only stackups a fab actually makes
        self.layer_count = QComboBox()
        for n in SUPPORTED_LAYERS:
            self.layer_count.addItem(f"{n} layer{'s' if n > 1 else ''}", n)
        self.layer_count.currentIndexChanged.connect(self.on_layer_changed)

        self.connection = QComboBox()
        self.connection.addItem("Series", "series")
        self.connection.addItem("Parallel", "parallel")
        self.connection.currentIndexChanged.connect(self.on_layer_changed)

        self.inner_label = QLabel("Inner Radius:")
        form_layout.addRow(QLabel("Coil Shape:"),      self.shape)
        form_layout.addRow(QLabel("Width : Height:"),  self.aspect)
        form_layout.addRow(QLabel("Corner Rounding:"), self.corner_radius)
        form_layout.addRow(self.inner_label,           self.inner_radius)
        form_layout.addRow(QLabel("Max Board Size:"),  self.outer_radius)
        form_layout.addRow(QLabel("Trace Thickness:"), self.line_thickness)
        form_layout.addRow(QLabel("Trace Spacing:"),   self.spacing)
        form_layout.addRow(QLabel("Number of Turns:"), self.turns)
        form_layout.addRow(QLabel("Copper Layers:"),   self.layer_count)
        form_layout.addRow(QLabel("Layer Connection:"), self.connection)

        # Fixed row height so the numbers are never clipped
        for box in (self.shape, self.aspect, self.corner_radius,
                    self.inner_radius, self.outer_radius, self.line_thickness,
                    self.spacing, self.turns, self.layer_count, self.connection):
            box.setMinimumHeight(34)

        left_panel.addWidget(form_group)
        self.form_layout = form_layout

        self.shape_hint = QLabel()
        self.shape_hint.setWordWrap(True)
        self.shape_hint.setStyleSheet("color: #8ab4f8; font-size: 11px;")
        left_panel.addWidget(self.shape_hint)

        self.layer_hint = QLabel("Single sided — simplest, cheapest")
        self.layer_hint.setWordWrap(True)
        self.layer_hint.setStyleSheet("color: #00cc66; font-size: 11px;")
        left_panel.addWidget(self.layer_hint)

        self.stats_label = QLabel("Adjust parameters and click Generate.")
        self.stats_label.setWordWrap(True)
        self.stats_label.setStyleSheet("color: #888888; font-size: 12px;")
        left_panel.addWidget(self.stats_label)

        self.generate_btn = QPushButton("Generate Spiral")
        self.generate_btn.setObjectName("GenerateButton")
        self.generate_btn.clicked.connect(self.generate_spiral)

        self.export_btn = QPushButton("Export Gerber Files")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_gerber)

        self.order_btn = QPushButton("🛒  Order on JLCPCB")
        self.order_btn.setObjectName("OrderButton")
        self.order_btn.setEnabled(False)
        self.order_btn.clicked.connect(self.open_jlcpcb)

        left_panel.addWidget(self.generate_btn)
        left_panel.addWidget(self.export_btn)
        left_panel.addWidget(self.order_btn)
        left_panel.addStretch()

        # RIGHT: matplotlib canvas
        right_panel = QVBoxLayout()
        preview_header = QLabel("Visual Preview")
        preview_header.setFont(QFont("Segoe UI", 14, QFont.Weight.Medium))
        right_panel.addWidget(preview_header)

        self.canvas = SpiralCanvas()
        right_panel.addWidget(self.canvas)

        # Scrollable left column: on a short screen it scrolls instead of
        # squashing the input rows together
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_scroll = QScrollArea()
        left_scroll.setWidget(left_widget)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(360)
        main_layout.addWidget(left_scroll, stretch=1)
        main_layout.addLayout(right_panel, stretch=2)

        self.on_shape_changed()
        return tab

    # ── ACTIONS ──────────────────────────────────────────────────
    def generate_spiral(self):
        coil = compute_coil(
            self.inner_radius.value(),
            self.line_thickness.value(),
            self.spacing.value(),
            self.turns.value(),
            self.layer_count.currentData(),
            self.connection.currentData(),
            shape=self.shape.currentData(),
            aspect=self.aspect.value(),
            corner_radius=self.corner_radius.value(),
        )
        self._coil = coil
        self.canvas.plot_coil(coil)
        self.calc_tab.set_design(coil)

        problems = list(coil.errors)
        biggest = max(coil.board_w, coil.board_h)
        if biggest > self.outer_radius.value():
            problems.append(f"Board is {biggest:.2f} mm across — bigger than "
                            f"your max of {self.outer_radius.value():.2f} mm. "
                            f"Reduce turns, pitch or the inner size.")

        series = coil.connection == "series"
        total_turns = coil.turns_per_layer * (coil.n_layers if series else 1)
        lines = [
            f"{'✔' if not problems else '⚠'}  {coil.n_layers}-layer "
            f"{SHAPE_LABELS[coil.shape].lower()} coil, layers in {coil.connection}",
            f"Pitch: {coil.trace_width + coil.spacing:.2f} mm",
            f"Turns per layer: {coil.turns_per_layer:.2f}  "
            f"(effective {total_turns:.1f})",
            f"Inductance ≈ {coil.inductance_uH:.2f} µH   "
            f"DC resistance ≈ {coil.resistance_ohm:.2f} Ω  (details: Calculations tab)",
            (f"Board diameter: {coil.board_w:.2f} mm" if coil.shape == "circle" else
             f"Board size: {coil.board_w:.2f} × {coil.board_h:.2f} mm"),
            f"Trace length: {coil.total_length_mm:.1f} mm "
            f"({coil.total_length_mm / 1000:.3f} m)",
            f"Vias: {sum(h.kind == 'via' for h in coil.holes)}",
        ]
        lines += [f"⚠ {m}" for m in problems + coil.warnings]
        self.stats_label.setText("\n".join(lines))
        colour = "#ff5555" if coil.errors else ("#F5A623" if problems or coil.warnings
                                                 else "#00cc66")
        self.stats_label.setStyleSheet(f"color: {colour}; font-size: 12px;")
        self.export_btn.setEnabled(coil.ok)

    def export_gerber(self):
        from PyQt6.QtWidgets import QFileDialog

        if not self._coil or not self._coil.ok:
            return

        if not self.show_export_instructions():
            return

        output_dir = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if not output_dir:
            return

        try:
            result = export_gerber_package(self._coil, output_dir)
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return

        file_list = "\n".join(f"  • {f}" for f in result["files"])

        self.stats_label.setText(
            f"✔ Exported {result['layers']} layer(s)\n"
            f"{file_list}"
        )
        self.stats_label.setStyleSheet("color: #00cc66; font-size: 11px;")

        # Read the zip back from disk so the viewer shows exactly what JLCPCB gets
        self.viewer_tab.load(str(result["zip"]))
        self.order_btn.setEnabled(True)
        self.tabs.setCurrentIndex(1)

    def show_export_instructions(self):
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton
        from PyQt6.QtGui import QFont
        from PyQt6.QtCore import Qt

        dialog = QDialog(self)
        dialog.setWindowTitle("Export Gerber Files")
        dialog.setFixedSize(460, 400)
        dialog.setStyleSheet("""
            QDialog { background-color: #1e1e24; }
            QLabel { color: #e0e0e0; font-family: 'Segoe UI'; }
            QPushButton {
                border-radius: 5px;
                padding: 10px;
                font-size: 13px;
                font-weight: bold;
                border: none;
            }
            QPushButton#ContinueBtn {
                background-color: #007acc;
                color: white;
                min-width: 120px;
            }
            QPushButton#ContinueBtn:hover { background-color: #0098ff; }
            QPushButton#CancelBtn {
                background-color: #3a3a42;
                color: #cccccc;
                min-width: 90px;
            }
            QPushButton#CancelBtn:hover { background-color: #4a4a55; }
        """)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(30, 25, 30, 25)
        layout.setSpacing(15)

        title_row = QHBoxLayout()
        icon_label = QLabel("📦")
        icon_label.setFont(QFont("Segoe UI", 28))
        icon_label.setFixedWidth(50)
        title_row.addWidget(icon_label)
        title_label = QLabel("Export Gerber Files")
        title_label.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        title_row.addWidget(title_label)
        title_row.addStretch()
        layout.addLayout(title_row)

        line = QLabel()
        line.setFixedHeight(1)
        line.setStyleSheet("background-color: #3a3a42;")
        layout.addWidget(line)

        steps = [
            ("1", "Click Continue to choose a folder where your files will be saved."),
            ("2", "Files generated depend on your layer selection:\n"
                  "   • spiral-F_Cu.gtl        — top copper (L1)\n"
                  "   • spiral-In1_Cu.g1 …     — inner copper (4+ layers)\n"
                  "   • spiral-B_Cu.gbl        — bottom copper (2+ layers)\n"
                  "   • spiral-F/B_Mask        — solder mask\n"
                  "   • spiral-Edge_Cuts.gm1   — board outline\n"
                  "   • spiral.drl             — vias + terminal holes"),
            ("3", "A zip is created and opened in the Layer Viewer so you can "
                  "check every layer before uploading to JLCPCB."),
        ]

        for number, text in steps:
            row = QHBoxLayout()
            row.setSpacing(12)
            badge = QLabel(number)
            badge.setFixedSize(24, 24)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet("""
                background-color: #007acc;
                color: white;
                border-radius: 12px;
                font-size: 11px;
                font-weight: bold;
            """)
            row.addWidget(badge, alignment=Qt.AlignmentFlag.AlignTop)
            step_label = QLabel(text)
            step_label.setWordWrap(True)
            step_label.setStyleSheet("color: #bbbbbb; font-size: 12px;")
            row.addWidget(step_label)
            layout.addLayout(row)

        layout.addStretch()

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("CancelBtn")
        cancel_btn.clicked.connect(dialog.reject)
        continue_btn = QPushButton("Continue →")
        continue_btn.setObjectName("ContinueBtn")
        continue_btn.clicked.connect(dialog.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(continue_btn)
        layout.addLayout(btn_row)

        return dialog.exec() == QDialog.DialogCode.Accepted

    def on_layer_changed(self, _index):
        value = self.layer_count.currentData()
        if self.connection.currentData() == "parallel":
            text = ("Parallel — same inductance as one layer, resistance ÷ "
                    f"{value}; for power / wireless charging" if value > 1 else
                    "Parallel makes no difference on a single layer")
            self.layer_hint.setText(text)
            self.layer_hint.setStyleSheet("color: #00cc66; font-size: 11px;")
            self.export_btn.setEnabled(False)
            self.order_btn.setEnabled(False)
            return
        hints = {
            1: ("Single sided — simplest, cheapest", "#00cc66"),
            2: ("Double sided — about 3–4× the inductance of 1 layer "
                "(layers in series); good for NFC/RFID", "#00cc66"),
            4: ("4 layers — two inner layers; more cost, much more inductance", "#F5A623"),
            6: ("6 layers — expensive; diminishing returns for most coils", "#ff8c3a"),
        }
        text, colour = hints[value]
        self.layer_hint.setText(text)
        self.layer_hint.setStyleSheet(f"color: {colour}; font-size: 11px;")
        self.export_btn.setEnabled(False)          # regenerate before exporting
        self.order_btn.setEnabled(False)

    SHAPE_HINTS = {
        "circle": ("Inner Radius:",
                   "Circle — shortest trace for the area it encloses, so the best Q. "
                   "Wireless charging (Qi) and sensors."),
        "square": ("Inner Half-Width:",
                   "Square — the most common PCB inductor. Fills a square space, so "
                   "~15 % more inductance than a circle the same width, slightly "
                   "lower Q. RFID tags, general PCB inductors."),
        "rectangle": ("Inner Half-Height:",
                      "Rectangle — fits long, narrow spaces. NFC / RFID antennas in "
                      "cards and phones. Inner size is the SHORT half-side; the "
                      "long side is × the Width : Height ratio."),
        "octagon": ("Inner Half-Width:",
                    "Octagon — 45° corners, between circle and square: nearly the "
                    "Q of a circle, easy to draw with straight traces."),
    }

    def on_shape_changed(self, *_):
        shape = self.shape.currentData()
        label, hint = self.SHAPE_HINTS[shape]
        self.inner_label.setText(label)
        self.shape_hint.setText(hint)
        self.form_layout.setRowVisible(self.aspect, shape == "rectangle")
        self.form_layout.setRowVisible(self.corner_radius, shape != "circle")
        self.export_btn.setEnabled(False)          # regenerate before exporting
        self.order_btn.setEnabled(False)

    def open_jlcpcb(self):
        import webbrowser
        webbrowser.open("https://cart.jlcpcb.com/quote")

    # ── STYLE ────────────────────────────────────────────────────
    def apply_custom_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #1e1e24; }
            QTabWidget::pane {
                border: none;
                background-color: #1e1e24;
            }
            QTabBar::tab {
                background-color: #25252b;
                color: #888888;
                padding: 10px 20px;
                border: none;
                font-size: 13px;
            }
            QTabBar::tab:selected {
                background-color: #1e1e24;
                color: #ffffff;
                border-bottom: 2px solid #007acc;
            }
            QTabBar::tab:hover { color: #cccccc; }
            QLabel {
                color: #e0e0e0;
                font-family: 'Segoe UI', Arial;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #3a3a42;
                border-radius: 8px;
                margin-top: 10px;
                padding: 15px;
                background-color: #25252b;
            }
            QDoubleSpinBox, QSpinBox, QComboBox {
                background-color: #32323c;
                color: #ffffff;
                border: 1px solid #444450;
                border-radius: 4px;
                padding: 2px 8px;
                min-height: 30px;
                min-width: 120px;
                font-size: 13px;
            }
            QComboBox QAbstractItemView {
                background-color: #32323c;
                color: #ffffff;
                selection-background-color: #007acc;
            }
            QCheckBox { color: #e0e0e0; font-size: 12px; }
            QScrollArea { background: transparent; }
            QScrollBar:vertical {
                background: #1e1e24; width: 8px; margin: 0;
            }
            QScrollBar::handle:vertical {
                background: #3a3a42; border-radius: 4px; min-height: 30px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {
                border: 1px solid #007acc;
            }
            QPushButton {
                background-color: #3a3a42;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #4a4a55; }
            QPushButton#GenerateButton { background-color: #007acc; }
            QPushButton#GenerateButton:hover { background-color: #0098ff; }
            QPushButton#OrderButton {
                background-color: #f5a623;
                color: #000000;
            }
            QPushButton#OrderButton:hover { background-color: #ffbe4d; }
            QPushButton:disabled {
                background-color: #2a2a30;
                color: #666666;
            }
        """)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SpiralPCBGenerator()
    window.show()
    sys.exit(app.exec())