"""
gui/spectral_correction_panel.py
Spectral Pixel & Intensity Correction — PyQt5 panel.

Mirrors the 8-tab WinForms application (SpectralCorrection_WinForms):
  Tab 0 — Files & Settings  (file browse, parameters, log, Run)
  Tab 1 — Raw Comparison
  Tab 2 — Pixel Offset Outliers
  Tab 3 — Dense Offset Curves
  Tab 4 — Intensity Factor Outliers
  Tab 5 — Dense Factor Curves
  Tab 6 — Corrected Spectra   (CCD/Spark/Line/Curve selector + 3 side-by-side plots)
  Tab 7 — Results & Verification
"""

import sys
import os
from pathlib import Path
from datetime import datetime

import numpy as np

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QTabWidget, QLabel, QPushButton, QLineEdit,
    QGroupBox, QFileDialog, QTextEdit, QProgressBar,
    QDoubleSpinBox, QSpinBox, QFormLayout,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QSizePolicy, QRadioButton, QButtonGroup,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor

try:
    import matplotlib
    matplotlib.use("Qt5Agg")
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavToolbar
    from matplotlib.figure import Figure
    _MPL = True
except ImportError:
    _MPL = False

# ── Algorithm imports ─────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))
from spectral_correction.config import cfg
from spectral_correction.models import CorrectionResult
from spectral_correction.correction_engine import (
    INTENSITY_METHOD_LABELS,
    PIXEL_METHOD_LABELS,
    run_correction,
)
from spectral_correction.verification import compute_metrics, format_summary
from spectral_correction.file_io import save_step_a, save_step_b

# ── Colour palette (mirrors ChartHelper.cs) ───────────────────────────────────
_COL_BLUE   = "#1f77b4"
_COL_ORANGE = "#ff7f0e"
_COL_GREEN  = "#2ca02c"
_COL_RED    = "#d62728"
_COL_GRAY   = "#969696"
_COL_PURPLE = "#9467bd"

_LINE_STYLES = {"Solid": "-", "Dash": "--", "Dot": ":"}
_LINE_TYPES  = ["Point", "Step", "Line", "Spline"]   # radio options


def _make_line_type_group(bar_layout, default="Line"):
    """
    Add 'Line type:' radio buttons to bar_layout.
    Returns QButtonGroup so the caller can query checkedButton().text().
    """
    bar_layout.addSpacing(16)
    bar_layout.addWidget(QLabel("Line type:"))
    grp = QButtonGroup()
    grp.setExclusive(True)
    for name in _LINE_TYPES:
        rb = QRadioButton(name)
        rb.setChecked(name == default)
        grp.addButton(rb)
        bar_layout.addWidget(rb)
    return grp


def _apply_line_type_to_figure(figure, canvas, line_type: str):
    """
    Post-process all Line2D objects in every axes of `figure`
    to match the requested line_type (Point / Step / Line / Spline).
    Scatter collections are left untouched.
    """
    import numpy as np
    for ax in figure.get_axes():
        for line in ax.get_lines():
            xd = np.asarray(line.get_xdata())
            yd = np.asarray(line.get_ydata())
            if len(xd) < 2:
                continue

            if line_type == "Point":
                line.set_drawstyle("default")
                line.set_linestyle("none")
                line.set_marker(".")
                line.set_markersize(2)

            elif line_type == "Step":
                line.set_drawstyle("steps-mid")
                line.set_linestyle("-")
                line.set_marker("none")

            elif line_type == "Line":
                line.set_drawstyle("default")
                line.set_linestyle("-")
                line.set_marker("none")

            elif line_type == "Spline":
                line.set_drawstyle("default")
                line.set_linestyle("-")
                line.set_marker("none")
                # Only interpolate sparse series (spectral 1950-pt data needs none)
                if len(xd) < 300:
                    try:
                        from scipy.interpolate import CubicSpline as _CS
                        order = np.argsort(xd)
                        xs, ys = xd[order], yd[order]
                        x_fine = np.linspace(xs[0], xs[-1], len(xs) * 8)
                        y_fine = _CS(xs, ys)(x_fine)
                        line.set_xdata(x_fine)
                        line.set_ydata(y_fine)
                    except Exception:
                        pass
    canvas.draw()


def _pixel_method_label(r: CorrectionResult) -> str:
    return PIXEL_METHOD_LABELS.get(r.pixel_method, r.pixel_method or "Step A")


def _intensity_method_label(r: CorrectionResult) -> str:
    return INTENSITY_METHOD_LABELS.get(r.intensity_method, r.intensity_method or "Step B")


# ── Background worker ─────────────────────────────────────────────────────────

class _CorrectionWorker(QThread):
    progress     = pyqtSignal(int, str)   # (percent, message)
    result_ready = pyqtSignal(object)     # CorrectionResult
    finished     = pyqtSignal(dict, list, int)  # results, active_ccds, n_sparks
    error        = pyqtSignal(str)

    def __init__(self, ref_path, tgt_path, out_dir, parent=None):
        super().__init__(parent)
        self.ref_path = ref_path
        self.tgt_path = tgt_path
        self.out_dir  = out_dir
        self._cancel  = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            from sdx_reader import read_sdx

            self.progress.emit(2, "Loading Reference SDX…")
            ref_sdx = read_sdx(self.ref_path)
            if ref_sdx is None:
                self.error.emit(f"Cannot read reference file:\n{self.ref_path}")
                return

            self.progress.emit(5, "Loading Target SDX…")
            tgt_sdx = read_sdx(self.tgt_path)
            if tgt_sdx is None:
                self.error.emit(f"Cannot read target file:\n{self.tgt_path}")
                return

            n_ccd    = min(ref_sdx.spark_info.no_of_ccd,
                           tgt_sdx.spark_info.no_of_ccd)
            n_sparks = min(ref_sdx.spark_info.no_of_spectra,
                           tgt_sdx.spark_info.no_of_spectra)

            self.progress.emit(7, f"Loaded: {n_ccd} CCDs × {n_sparks} Sparks")

            # Identify active CCDs
            active_ccds = []
            for c in range(n_ccd):
                rmax = max(ref_sdx.frames[s][c].max() for s in range(n_sparks))
                tmax = max(tgt_sdx.frames[s][c].max() for s in range(n_sparks))
                if rmax > cfg.min_ccd_max_intensity and tmax > cfg.min_ccd_max_intensity:
                    active_ccds.append(c)

            self.progress.emit(
                9, f"Active CCDs: {len(active_ccds)} — "
                   f"[{', '.join(str(c+1) for c in active_ccds)}]")

            os.makedirs(self.out_dir, exist_ok=True)
            results = {}
            total   = max(len(active_ccds) * n_sparks, 1)
            done    = 0

            for c in active_ccds:
                for s in range(n_sparks):
                    if self._cancel:
                        return

                    self.progress.emit(
                        10 + int(done * 75.0 / total),
                        f"Processing CCD {c+1}, Spark {s+1}…")

                    r = run_correction(ref_sdx, tgt_sdx, c, s)
                    results[(c, s)] = r

                    if r.is_ok and r.has_step_a:
                        save_step_a(r, self.out_dir)
                        if r.has_step_b:
                            save_step_b(r, self.out_dir)
                        compute_metrics(r)

                    done += 1
                    msg = f"CCD {c+1}, Spark {s+1}: {r.status}"
                    if r.message:
                        msg += f" — {r.message}"
                    self.progress.emit(10 + int(done * 75.0 / total), msg)
                    self.result_ready.emit(r)

            self.progress.emit(
                100, f"Done — {sum(1 for r in results.values() if r.is_ok)} corrections OK")
            self.finished.emit(results, active_ccds, n_sparks)

        except Exception as ex:
            import traceback
            self.error.emit(traceback.format_exc())


# ── PlotPanel — per-tab CCD/Spark/Line/Curve selectors ───────────────────────

class _PlotPanel(QWidget):
    """
    Matplotlib figure with CCD / Spark selectors and Line-type radio buttons.
    Mirrors PlotPanel.cs from SpectralCorrection_WinForms.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._models  = {}   # dict[(ccd, spark)] -> draw_fn(ax)
        self._loading = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── Selector bar ──────────────────────────────────────────────────────
        bar = QWidget()
        bar.setStyleSheet("background:#ebebf2;")
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(8, 3, 8, 3)
        bar_lay.setSpacing(6)

        bar_lay.addWidget(QLabel("CCD:"))
        self._cmb_ccd = QComboBox(); self._cmb_ccd.setFixedWidth(70)
        bar_lay.addWidget(self._cmb_ccd)

        bar_lay.addSpacing(12)
        bar_lay.addWidget(QLabel("Spark:"))
        self._cmb_spark = QComboBox(); self._cmb_spark.setFixedWidth(70)
        bar_lay.addWidget(self._cmb_spark)

        # Line type radio buttons
        self._lt_group = _make_line_type_group(bar_lay, default="Line")

        self._lbl_status = QLabel("")
        self._lbl_status.setStyleSheet("color:#888; margin-left:12px;")
        bar_lay.addWidget(self._lbl_status)
        bar_lay.addStretch()

        layout.addWidget(bar)

        # ── Plot area ─────────────────────────────────────────────────────────
        if _MPL:
            self.figure  = Figure(tight_layout=True)
            self.canvas  = FigureCanvas(self.figure)
            self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self._toolbar = NavToolbar(self.canvas, self)
            self._toolbar.setStyleSheet("QToolBar{border:none; background:#f0f0f4;}")
            layout.addWidget(self._toolbar)
            layout.addWidget(self.canvas, 1)
        else:
            layout.addWidget(QLabel("matplotlib not installed"), 1)
            self.figure   = None
            self.canvas   = None
            self._toolbar = None

        # Connect signals
        self._cmb_ccd.currentIndexChanged.connect(
            lambda: self._update_plot() if not self._loading else None)
        self._cmb_spark.currentIndexChanged.connect(
            lambda: self._update_plot() if not self._loading else None)
        self._lt_group.buttonClicked.connect(
            lambda: self._apply_style() if not self._loading else None)

    def load(self, models: dict, active_ccds: list, n_sparks: int):
        """
        models: dict[(ccd_idx, spark_idx)] -> draw_fn(ax)
        active_ccds: list of 0-based CCD indices
        n_sparks: total number of sparks
        """
        self._models  = models
        self._loading = True

        self._cmb_ccd.clear()
        for c in active_ccds:
            self._cmb_ccd.addItem(str(c + 1), c)

        self._cmb_spark.clear()
        for s in range(n_sparks):
            self._cmb_spark.addItem(str(s + 1), s)

        self._loading = False

        if self._cmb_ccd.count():
            self._cmb_ccd.setCurrentIndex(0)
        if self._cmb_spark.count():
            self._cmb_spark.setCurrentIndex(0)
        self._update_plot()

    def clear(self):
        self._loading = True
        self._models  = {}
        self._cmb_ccd.clear()
        self._cmb_spark.clear()
        self._loading = False
        if _MPL and self.figure:
            self.figure.clear()
            self.canvas.draw()
        self._lbl_status.setText("")

    def _update_plot(self):
        if not _MPL or not self.figure:
            return
        c = self._cmb_ccd.currentData()
        s = self._cmb_spark.currentData()
        if c is None or s is None:
            self.figure.clear(); self.canvas.draw()
            return

        draw_fn = self._models.get((int(c), int(s)))
        self.figure.clear()
        ax = self.figure.add_subplot(111)

        if draw_fn is None:
            ax.text(0.5, 0.5, "No data for this CCD / Spark combination",
                    ha="center", va="center", transform=ax.transAxes, color="#888")
            self._lbl_status.setText("No data for this CCD / Spark combination")
        else:
            self._lbl_status.setText("")
            try:
                draw_fn(ax)
            except Exception as e:
                ax.text(0.5, 0.5, str(e), ha="center", va="center",
                        transform=ax.transAxes, color="red")

        self.canvas.draw()
        self._apply_style()
        # Reset toolbar navigation stack so "Home" returns to this fresh view
        if self._toolbar:
            self._toolbar.update()

    def _apply_style(self):
        if not _MPL or not self.figure:
            return
        lt = self._lt_group.checkedButton().text() if self._lt_group.checkedButton() else "Line"
        _apply_line_type_to_figure(self.figure, self.canvas, lt)


# ── Chart draw functions (mirror ChartHelper.cs) ─────────────────────────────

def _draw_raw_comparison(ax, r: CorrectionResult):
    ax.plot(r.ref_pixels, r.ref_int,
            color=_COL_BLUE,   lw=0.9, label="Reference")
    ax.plot(r.tgt_pixels, r.tgt_int,
            color=_COL_ORANGE, lw=0.9, label="Target (raw)", alpha=0.85)
    ax.set_title(
        f"CCD {r.ccd_index+1} — Spark {r.spark_index+1}  |  Ref vs Target (Raw)",
        fontsize=9, fontweight="bold")
    ax.set_xlabel("Pixel",     fontsize=8)
    ax.set_ylabel("Intensity", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.18, linestyle=":")


def _draw_offset_outliers(ax, r: CorrectionResult):
    """Mirrors ChartHelper.PixelOffsetOutliers: dense spline + inlier/outlier scatter."""
    if not r.is_ok or r.ref_pos is None or len(r.ref_pos) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    n_in  = int(r.inlier_mask.sum())
    n_out = len(r.offsets) - n_in

    # Dense spline (same as Tab 3)
    ax.plot(r.all_pixels, r.dense_offsets,
            color=_COL_BLUE, lw=1.5, label="Dense spline", zorder=2)

    # Inlier scatter
    ax.scatter(r.ref_pos[r.inlier_mask], r.offsets[r.inlier_mask],
               color=_COL_BLUE, s=28, zorder=3,
               label=f"Inliers ({n_in})")

    # Outlier scatter
    if n_out > 0:
        out = ~r.inlier_mask
        ax.scatter(r.ref_pos[out], r.offsets[out],
                   color=_COL_RED, marker="x", s=60, linewidths=1.5,
                   zorder=4, label=f"Outliers ({n_out})")

    ax.set_title(
        f"CCD {r.ccd_index+1} — Spark {r.spark_index+1}  |  Pixel Offset Outliers"
        f"  [Matched:{len(r.offsets)}  In:{n_in}  Out:{n_out}]",
        fontsize=9, fontweight="bold")
    ax.set_xlabel("Reference Pixel", fontsize=8)
    ax.set_ylabel("Offset (px)",     fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.18, linestyle=":")


def _draw_dense_offset(ax, r: CorrectionResult):
    """Mirrors ChartHelper.DenseOffset."""
    if not r.is_ok or r.dense_offsets is None or len(r.dense_offsets) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    ax.plot(r.all_pixels, r.dense_offsets,
            color=_COL_BLUE, lw=1.5, label="Dense offset")
    ax.scatter(r.ref_pos[r.inlier_mask], r.offsets[r.inlier_mask],
               color=_COL_RED, s=22, zorder=3, label="Inlier pts")
    ax.set_title(
        f"CCD {r.ccd_index+1} — Spark {r.spark_index+1}  |  Dense Pixel Offset",
        fontsize=9, fontweight="bold")
    ax.set_xlabel("Pixel",      fontsize=8)
    ax.set_ylabel("Offset (px)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.18, linestyle=":")


def _draw_int_outliers(ax, r: CorrectionResult):
    """
    Mirrors ChartHelper.IntensityOutliers:
    dense factor spline + ALL matched peaks coloured inlier/outlier + y=1.0 line.
    """
    if not r.has_step_b or r.ref_amps is None or len(r.ref_amps) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    # Raw intensity ratios for ALL matched peaks (clamped)
    tgt_a = r.tgt_amps.copy()
    tgt_a[tgt_a <= 0] = 1e-9
    all_ratios = np.clip(r.ref_amps / tgt_a, cfg.int_factor_min, cfg.int_factor_max)

    n_in  = int(r.inlier_mask.sum())
    n_out = len(r.offsets) - n_in

    # Dense factor spline
    ax.plot(r.all_pixels, r.dense_factors,
            color=_COL_ORANGE, lw=1.5, label="Dense factor", zorder=2)

    # Inlier scatter
    ax.scatter(r.ref_pos[r.inlier_mask], all_ratios[r.inlier_mask],
               color=_COL_ORANGE, s=28, zorder=3,
               label=f"Inliers ({n_in})")

    # Outlier scatter
    if n_out > 0:
        out = ~r.inlier_mask
        ax.scatter(r.ref_pos[out], all_ratios[out],
                   color=_COL_RED, marker="x", s=60, linewidths=1.5,
                   zorder=4, label=f"Outliers ({n_out})")

    # y = 1.0 reference line
    ax.axhline(1.0, color="black", lw=0.8, linestyle="--")

    ax.set_title(
        f"CCD {r.ccd_index+1} — Spark {r.spark_index+1}  |  Intensity Factor Outliers"
        f"  [In:{n_in}  Out:{n_out}]",
        fontsize=9, fontweight="bold")
    ax.set_xlabel("Reference Pixel",           fontsize=8)
    ax.set_ylabel("Intensity Ratio (Ref/Tgt)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.18, linestyle=":")


def _draw_dense_factor(ax, r: CorrectionResult):
    """Mirrors ChartHelper.DenseFactor."""
    if not r.has_step_b or r.dense_factors is None or len(r.dense_factors) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    ax.plot(r.all_pixels, r.dense_factors,
            color=_COL_ORANGE, lw=1.5, label="Dense factor")
    if r.ctrl_px_int is not None and len(r.ctrl_px_int) > 0:
        ax.scatter(r.ctrl_px_int, r.int_factors,
                   color=_COL_RED, s=22, zorder=3, label="Control pts")
    ax.axhline(1.0, color="black", lw=0.8, linestyle="--")
    ax.set_title(
        f"CCD {r.ccd_index+1} — Spark {r.spark_index+1}  |  Dense Intensity Factor",
        fontsize=9, fontweight="bold")
    ax.set_xlabel("Pixel",      fontsize=8)
    ax.set_ylabel("Int. Factor", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.18, linestyle=":")


def _build_corrected_triple_models(r: CorrectionResult):
    """
    Returns (before_fn, stepA_fn, stepB_fn) callables that draw onto an ax.
    Mirrors ChartHelper.CorrectedTriple — all three share same locked Y range.
    """
    # Determine shared Y range (mirrors C# `yMax = Max(RefInt.Max, TgtInt.Max) * 1.15`)
    y_max = max(r.ref_int.max(), r.tgt_int.max()) * 1.15
    prefix = f"CCD {r.ccd_index+1} — Spark {r.spark_index+1}  |  "

    def _before(ax):
        ax.plot(r.ref_pixels, r.ref_int,
                color=_COL_BLUE,   lw=0.9, label="Reference")
        ax.plot(r.tgt_pixels, r.tgt_int,
                color=_COL_ORANGE, lw=0.9, label="Target (raw)")
        ax.set_title(prefix + "Before Correction",   fontsize=8, fontweight="bold")
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Pixel", fontsize=7); ax.set_ylabel("Intensity", fontsize=7)
        ax.legend(fontsize=6); ax.grid(True, alpha=0.18, linestyle=":")

    def _step_a(ax):
        ax.plot(r.ref_pixels, r.ref_int,
                color=_COL_BLUE,  lw=0.9, label="Reference")
        if r.has_step_a:
            ax.plot(r.all_pixels, r.shift_corr,
                    color=_COL_GREEN, lw=0.9, label="Pixel Shifted")
        ax.set_title(prefix + "After Step A (Pixel Shift)", fontsize=8, fontweight="bold")
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Pixel", fontsize=7); ax.set_ylabel("Intensity", fontsize=7)
        ax.legend(fontsize=6); ax.grid(True, alpha=0.18, linestyle=":")

    def _step_b(ax):
        ax.plot(r.ref_pixels, r.ref_int,
                color=_COL_BLUE,   lw=0.9, label="Reference")
        if r.has_step_b:
            ax.plot(r.all_pixels, r.final_corr,
                    color=_COL_PURPLE, lw=0.9, label="Full Corrected")
        ax.set_title(prefix + "After Step A+B (Full)", fontsize=8, fontweight="bold")
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Pixel", fontsize=7); ax.set_ylabel("Intensity", fontsize=7)
        ax.legend(fontsize=6); ax.grid(True, alpha=0.18, linestyle=":")

    return _before, _step_a, _step_b


# ── Results table columns ─────────────────────────────────────────────────────

_RESULT_COLS = [
    "CCD", "Spark", "Ref Peaks", "Tgt Peaks", "Matched",
    "Inliers", "Outliers", "RMS Before", "RMS After", "Improv%",
    "r(Ref,Raw)", "r(Ref,PxC)", "r(Ref,Full)", "Lag After", "Verdict",
]

_VERDICT_COLOR = {
    "PASS": QColor("#dcffdc"),
    "WARN": QColor("#fffacc"),
    "FAIL": QColor("#ffdddc"),
}


# ── Main panel ────────────────────────────────────────────────────────────────

class SpectralCorrectionPanel(QWidget):
    """
    Drop-in QWidget that replicates the entire SpectralCorrection_WinForms UI.
    Add it as a tab in main_window.py.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._results:     dict = {}
        self._active_ccds: list = []
        self._n_sparks:    int  = 0
        self._worker = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._tabs = QTabWidget()
        layout.addWidget(self._tabs)

        # Status strip at bottom
        strip = QWidget()
        strip.setStyleSheet("background:#f5f5f5; border-top:1px solid #ddd;")
        strip_lay = QHBoxLayout(strip)
        strip_lay.setContentsMargins(6, 2, 6, 2)
        self._lbl_status = QLabel(
            "Ready. Load Reference and Target SDX files to begin.")
        self._lbl_status.setStyleSheet("color:#444;")
        self._progress = QProgressBar()
        self._progress.setFixedHeight(6)
        self._progress.setRange(0, 100)
        self._progress.setTextVisible(False)
        strip_lay.addWidget(self._lbl_status, 1)
        strip_lay.addWidget(self._progress)
        layout.addWidget(strip)

        self._build_tabs()

    # ── Tab construction ───────────────────────────────────────────────────────

    def _build_tabs(self):
        self._tabs.addTab(self._build_files_tab(),   "📂 Files & Settings")

        # Tabs 1-5: _PlotPanel with per-tab CCD/Spark/Line/Curve selectors
        self._panel_raw    = _PlotPanel()
        self._panel_pixout = _PlotPanel()
        self._panel_pixden = _PlotPanel()
        self._panel_intout = _PlotPanel()
        self._panel_intden = _PlotPanel()
        self._tabs.addTab(self._panel_raw,    "📊 Raw Comparison")
        self._tabs.addTab(self._panel_pixout, "📍 Pixel Offset Outliers")
        self._tabs.addTab(self._panel_pixden, "〰 Dense Offset Curves")
        self._tabs.addTab(self._panel_intout, "⚖ Intensity Outliers")
        self._tabs.addTab(self._panel_intden, "📈 Dense Factor Curves")

        self._tabs.addTab(self._build_spectra_tab(),  "✅ Corrected Spectra")
        self._tabs.addTab(self._build_results_tab(),  "📋 Results & Verification")

    # ── Files & Settings tab ───────────────────────────────────────────────────

    def _build_files_tab(self) -> QWidget:
        w   = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        # File paths group
        files_grp = QGroupBox("SDX File Paths")
        files_grp.setFont(QFont("Segoe UI", 9))
        fl = QFormLayout(files_grp)
        fl.setSpacing(6)

        self._txt_ref = QLineEdit(); self._txt_ref.setReadOnly(True)
        self._txt_tgt = QLineEdit(); self._txt_tgt.setReadOnly(True)
        self._txt_out = QLineEdit(); self._txt_out.setReadOnly(True)

        def _make_browse_row(label, txt, slot):
            btn = QPushButton("Browse…"); btn.setFixedWidth(80)
            btn.clicked.connect(slot)
            row = QHBoxLayout()
            row.addWidget(txt); row.addWidget(btn)
            fl.addRow(label, row)

        _make_browse_row("Reference SDX:", self._txt_ref, self._browse_ref)
        _make_browse_row("Target SDX:",    self._txt_tgt, self._browse_tgt)
        _make_browse_row("Output folder:", self._txt_out, self._browse_out)
        lay.addWidget(files_grp)

        # Parameters group
        param_grp = QGroupBox("Algorithm Parameters")
        param_grp.setFont(QFont("Segoe UI", 9))
        pflo = QHBoxLayout(param_grp)
        pflo.setSpacing(16)

        param_defs = [
            ("Trim Left",   QSpinBox,       0,   200, 1,    cfg.pixel_trim_left),
            ("Trim Right",  QSpinBox,       0,   200, 1,    cfg.pixel_trim_right),
            ("Min Peaks",   QSpinBox,       2,    20, 1,    cfg.min_peaks_required),
            ("IH Thresh",   QDoubleSpinBox, 1.0, 10.0, 0.1, cfg.ih_threshold),
            ("XCorr Tol",   QSpinBox,       2,    50, 1,    cfg.xcorr_search_tol),
            ("Cluster Gap", QDoubleSpinBox, 0.5, 10.0, 0.5, cfg.cluster_gap),
            ("Int Min",     QDoubleSpinBox, 0.1,  1.0, 0.05, cfg.int_factor_min),
            ("Int Max",     QDoubleSpinBox, 1.0, 10.0, 0.5,  cfg.int_factor_max),
        ]
        self._param_widgets = {}
        for label, cls, lo, hi, step, val in param_defs:
            vbox = QVBoxLayout()
            lbl  = QLabel(label)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("font-size:8pt;")
            if cls is QDoubleSpinBox:
                sp = QDoubleSpinBox()
                sp.setDecimals(2)
                sp.setSingleStep(step)
            else:
                sp = QSpinBox()
                sp.setSingleStep(int(step))
            sp.setMinimum(lo); sp.setMaximum(hi); sp.setValue(val)
            sp.setFixedWidth(72)
            vbox.addWidget(lbl); vbox.addWidget(sp)
            pflo.addLayout(vbox)
            self._param_widgets[label] = sp
        lay.addWidget(param_grp)

        # Log box (dark theme, mirrors C# RichTextBox)
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setFont(QFont("Consolas", 8))
        self._log.setStyleSheet(
            "background:#1e1e1e; color:#c8e6c8; border:none;")
        lay.addWidget(self._log, 1)

        # Run / Cancel buttons
        run_row = QHBoxLayout()
        self._btn_run    = QPushButton("▶  Run Correction")
        self._btn_cancel = QPushButton("■  Cancel")
        self._btn_run.setFixedHeight(32)
        self._btn_cancel.setFixedHeight(32)
        self._btn_run.setStyleSheet(
            "QPushButton{background:#0078d4;color:white;border:none;padding:4px 14px;}"
            "QPushButton:hover{background:#006cbe;}"
            "QPushButton:disabled{background:#ccc;color:#888;}")
        self._btn_cancel.setStyleSheet(
            "QPushButton{background:#c42b1c;color:white;border:none;padding:4px 14px;}"
            "QPushButton:hover{background:#a82318;}"
            "QPushButton:disabled{background:#ccc;color:#888;}")
        self._btn_cancel.setEnabled(False)
        self._btn_run.clicked.connect(self._run)
        self._btn_cancel.clicked.connect(self._cancel)
        run_row.addWidget(self._btn_run)
        run_row.addWidget(self._btn_cancel)
        run_row.addStretch()
        lay.addLayout(run_row)

        return w

    # ── Corrected Spectra tab ──────────────────────────────────────────────────

    def _build_spectra_tab(self) -> QWidget:
        w   = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Selector bar (mirrors C# spectra tab bar)
        bar = QWidget()
        bar.setStyleSheet("background:#ebebf2;")
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(10, 5, 10, 5)
        bar_lay.setSpacing(6)

        bar_lay.addWidget(QLabel("CCD:"))
        self._cmb_ccd   = QComboBox(); self._cmb_ccd.setFixedWidth(70)
        bar_lay.addWidget(self._cmb_ccd)

        bar_lay.addSpacing(14)
        bar_lay.addWidget(QLabel("Spark:"))
        self._cmb_spark = QComboBox(); self._cmb_spark.setFixedWidth(70)
        bar_lay.addWidget(self._cmb_spark)

        # Line type radio buttons (shared helper)
        self._sp_lt_group = _make_line_type_group(bar_lay, default="Line")
        bar_lay.addStretch()

        lay.addWidget(bar)

        # Three side-by-side matplotlib plots (3-panel figure)
        if _MPL:
            self._spectra_fig    = Figure(tight_layout=True)
            self._spectra_canvas = FigureCanvas(self._spectra_fig)
            self._spectra_canvas.setSizePolicy(
                QSizePolicy.Expanding, QSizePolicy.Expanding)
            self._spectra_toolbar = NavToolbar(self._spectra_canvas, w)
            self._spectra_toolbar.setStyleSheet(
                "QToolBar{border:none; background:#f0f0f4;}")
            lay.addWidget(self._spectra_toolbar)
            lay.addWidget(self._spectra_canvas, 1)
        else:
            lay.addWidget(QLabel("matplotlib not installed"), 1)
            self._spectra_fig     = None
            self._spectra_canvas  = None
            self._spectra_toolbar = None

        self._cmb_ccd.currentIndexChanged.connect(self._update_spectra_plot)
        self._cmb_spark.currentIndexChanged.connect(self._update_spectra_plot)
        self._sp_lt_group.buttonClicked.connect(self._apply_spectra_style)
        return w

    # ── Results tab ────────────────────────────────────────────────────────────

    def _build_results_tab(self) -> QWidget:
        w   = QWidget()
        sp  = QSplitter(Qt.Vertical)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(sp)

        self._results_table = QTableWidget()
        self._results_table.setColumnCount(len(_RESULT_COLS))
        self._results_table.setHorizontalHeaderLabels(_RESULT_COLS)
        self._results_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        self._results_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._results_table.setAlternatingRowColors(True)
        self._results_table.verticalHeader().hide()
        self._results_table.setFont(QFont("Segoe UI", 8))
        sp.addWidget(self._results_table)

        self._summary_box = QTextEdit()
        self._summary_box.setReadOnly(True)
        self._summary_box.setFont(QFont("Consolas", 8))
        self._summary_box.setStyleSheet("background:#fcfcff;")
        sp.addWidget(self._summary_box)
        sp.setSizes([380, 220])
        return w

    # ── Browse handlers ────────────────────────────────────────────────────────

    def _browse_ref(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Reference SDX", "",
            "SDX files (*.sdx *.SDX);;All files (*.*)")
        if path:
            self._txt_ref.setText(path)
            if not self._txt_out.text():
                self._txt_out.setText(str(Path(path).parent / "Output"))

    def _browse_tgt(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Target SDX", "",
            "SDX files (*.sdx *.SDX);;All files (*.*)")
        if path:
            self._txt_tgt.setText(path)

    def _browse_out(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Folder", "")
        if folder:
            self._txt_out.setText(folder)

    # ── Run / Cancel ────────────────────────────────────────────────────────────

    def _apply_params(self):
        cfg.pixel_trim_left    = int(self._param_widgets["Trim Left"].value())
        cfg.pixel_trim_right   = int(self._param_widgets["Trim Right"].value())
        cfg.min_peaks_required = int(self._param_widgets["Min Peaks"].value())
        cfg.ih_threshold       = float(self._param_widgets["IH Thresh"].value())
        cfg.xcorr_search_tol   = int(self._param_widgets["XCorr Tol"].value())
        cfg.cluster_gap        = float(self._param_widgets["Cluster Gap"].value())
        cfg.int_factor_min     = float(self._param_widgets["Int Min"].value())
        cfg.int_factor_max     = float(self._param_widgets["Int Max"].value())

    def _run(self):
        ref = self._txt_ref.text().strip()
        tgt = self._txt_tgt.text().strip()
        out = self._txt_out.text().strip()
        if not ref or not tgt:
            self._log_msg("⚠  Please select both Reference and Target SDX files.")
            return
        if not Path(ref).exists() or not Path(tgt).exists():
            self._log_msg("⚠  One or both SDX files could not be found.")
            return

        self._apply_params()
        self._results.clear()
        self._clear_all()
        self._progress.setValue(0)

        self._btn_run.setEnabled(False)
        self._btn_cancel.setEnabled(True)

        self._worker = _CorrectionWorker(
            ref, tgt, out or str(Path(ref).parent / "Output"))
        self._worker.progress.connect(self._on_progress)
        self._worker.result_ready.connect(self._on_result)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _cancel(self):
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._log_msg("⚠  Cancellation requested…")

    # ── Worker slots ──────────────────────────────────────────────────────────

    def _on_progress(self, pct: int, msg: str):
        self._progress.setValue(pct)
        self._lbl_status.setText(msg)
        self._log_msg(msg)

    def _on_result(self, r: CorrectionResult):
        self._results[(r.ccd_index, r.spark_index)] = r
        self._add_table_row(r)

    def _on_finished(self, results: dict, active_ccds: list, n_sparks: int):
        self._results     = results
        self._active_ccds = active_ccds
        self._n_sparks    = n_sparks

        self._btn_run.setEnabled(True)
        self._btn_cancel.setEnabled(False)
        self._lbl_status.setText(
            f"✅ Complete. {sum(1 for r in results.values() if r.is_ok)} corrections OK.")

        self._rebuild_plots()
        self._build_summary()
        self._tabs.setCurrentIndex(7)   # jump to Results tab

    def _on_error(self, msg: str):
        self._btn_run.setEnabled(True)
        self._btn_cancel.setEnabled(False)
        self._log_msg(f"❌  Error:\n{msg}")
        self._lbl_status.setText(f"Error: {msg[:100]}")

    # ── Plot management ────────────────────────────────────────────────────────

    def _clear_all(self):
        for panel in (self._panel_raw, self._panel_pixout, self._panel_pixden,
                      self._panel_intout, self._panel_intden):
            panel.clear()
        self._cmb_ccd.clear()
        self._cmb_spark.clear()
        if _MPL and self._spectra_fig:
            self._spectra_fig.clear()
            self._spectra_canvas.draw()
        self._results_table.setRowCount(0)
        self._summary_box.clear()
        self._log.clear()

    def _rebuild_plots(self):
        """Build per-tab model dicts and load them into each _PlotPanel."""
        raw_models    = {}
        pixout_models = {}
        pixden_models = {}
        intout_models = {}
        intden_models = {}

        for (c, s) in sorted(self._results.keys()):
            r = self._results[(c, s)]
            raw_models[(c, s)] = lambda ax, _r=r: _draw_raw_comparison(ax, _r)
            if r.is_ok:
                pixout_models[(c, s)] = lambda ax, _r=r: _draw_offset_outliers(ax, _r)
                pixden_models[(c, s)] = lambda ax, _r=r: _draw_dense_offset(ax, _r)
                if r.has_step_b:
                    intout_models[(c, s)] = lambda ax, _r=r: _draw_int_outliers(ax, _r)
                    intden_models[(c, s)] = lambda ax, _r=r: _draw_dense_factor(ax, _r)

        self._panel_raw.load(raw_models,    self._active_ccds, self._n_sparks)
        self._panel_pixout.load(pixout_models, self._active_ccds, self._n_sparks)
        self._panel_pixden.load(pixden_models, self._active_ccds, self._n_sparks)
        self._panel_intout.load(intout_models, self._active_ccds, self._n_sparks)
        self._panel_intden.load(intden_models, self._active_ccds, self._n_sparks)

        # Populate Tab-6 CCD/Spark selectors
        self._cmb_ccd.blockSignals(True)
        self._cmb_spark.blockSignals(True)
        self._cmb_ccd.clear()
        self._cmb_spark.clear()
        for c in self._active_ccds:
            self._cmb_ccd.addItem(str(c + 1), c)
        for s in range(self._n_sparks):
            self._cmb_spark.addItem(str(s + 1), s)
        self._cmb_ccd.blockSignals(False)
        self._cmb_spark.blockSignals(False)
        if self._cmb_ccd.count():
            self._cmb_ccd.setCurrentIndex(0)
        if self._cmb_spark.count():
            self._cmb_spark.setCurrentIndex(0)
        self._update_spectra_plot()

    def _update_spectra_plot(self):
        if not _MPL or not self._spectra_fig:
            return
        c = self._cmb_ccd.currentData()
        s = self._cmb_spark.currentData()
        if c is None or s is None:
            return
        r = self._results.get((int(c), int(s)))
        if r is None:
            return

        before_fn, stepa_fn, stepb_fn = _build_corrected_triple_models(r)

        self._spectra_fig.clear()
        ax1, ax2, ax3 = self._spectra_fig.subplots(1, 3)
        before_fn(ax1)
        stepa_fn(ax2)
        stepb_fn(ax3)
        self._spectra_canvas.draw()
        # Reset toolbar navigation stack so "Home" returns to this fresh view
        if self._spectra_toolbar:
            self._spectra_toolbar.update()
        self._apply_spectra_style()

    def _apply_spectra_style(self):
        if not _MPL or not self._spectra_fig:
            return
        lt = self._sp_lt_group.checkedButton().text() \
             if self._sp_lt_group.checkedButton() else "Line"
        _apply_line_type_to_figure(self._spectra_fig, self._spectra_canvas, lt)

    # ── Results table ──────────────────────────────────────────────────────────

    def _add_table_row(self, r: CorrectionResult):
        row = self._results_table.rowCount()
        self._results_table.insertRow(row)

        if r.has_step_a:
            improv = ((1 - r.rms_after / r.rms_before) * 100
                      if r.rms_before > 0 else 0.0)
            vals = [
                str(r.ccd_index + 1),
                str(r.spark_index + 1),
                str(len(r.ref_peaks)),
                str(len(r.tgt_peaks)),
                str(len(r.ref_pos)),
                str(r.n_inliers),
                str(r.n_outliers),
                f"{r.rms_before:.3f}",
                f"{r.rms_after:.3f}",
                f"{improv:.1f}%",
                f"{r.corr_ref_raw:.6f}",
                f"{r.corr_ref_pxc:.6f}",
                f"{r.corr_ref_full:.6f}",
                f"{r.lag_after:+d}",
                r.verdict or r.status,
            ]
        else:
            vals = (
                [str(r.ccd_index + 1), str(r.spark_index + 1)] +
                ["—"] * 12 +
                [f"FAIL — {r.message}"]
            )

        verdict = r.verdict if r.verdict else ("PASS" if r.is_ok else "FAIL")
        color   = _VERDICT_COLOR.get(verdict, _VERDICT_COLOR["FAIL"])
        for ci, val in enumerate(vals):
            item = QTableWidgetItem(val)
            item.setBackground(color)
            item.setTextAlignment(Qt.AlignCenter)
            self._results_table.setItem(row, ci, item)

    def _build_summary(self):
        if not self._results:
            return
        txt = format_summary(self._results, self._active_ccds, self._n_sparks)
        self._summary_box.setPlainText(txt)

    # ── Log ────────────────────────────────────────────────────────────────────

    def _log_msg(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self._log.append(f"[{ts}]  {msg}")


def _draw_offset_outliers(ax, r: CorrectionResult):
    """Dense offset map plus any available peak diagnostics."""
    if not r.is_ok or r.dense_offsets is None or len(r.dense_offsets) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    method_label = _pixel_method_label(r)
    n_in = int(r.inlier_mask.sum()) if len(r.inlier_mask) else 0
    n_out = len(r.offsets) - n_in if len(r.offsets) else 0

    ax.plot(r.all_pixels, r.dense_offsets,
            color=_COL_BLUE, lw=1.5, label=method_label, zorder=2)

    if r.ref_pos is not None and len(r.ref_pos) > 0 and len(r.inlier_mask) == len(r.ref_pos):
        ax.scatter(r.ref_pos[r.inlier_mask], r.offsets[r.inlier_mask],
                   color=_COL_BLUE, s=28, zorder=3,
                   label=f"Inliers ({n_in})")
        if n_out > 0:
            out = ~r.inlier_mask
            ax.scatter(r.ref_pos[out], r.offsets[out],
                       color=_COL_RED, marker="x", s=60, linewidths=1.5,
                       zorder=4, label=f"Outliers ({n_out})")
    elif r.pixel_method == "A2_DTW":
        ax.text(0.02, 0.96,
                "DTW uses a dense warping path,\nso no peak outlier set is required.",
                transform=ax.transAxes, va="top", ha="left",
                fontsize=7, color="#666")

    ax.set_title(
        f"CCD {r.ccd_index+1} â€” Spark {r.spark_index+1}  |  Pixel Offset Diagnostics"
        f" ({method_label})"
        f"  [Matched:{len(r.offsets)}  In:{n_in}  Out:{n_out}]",
        fontsize=9, fontweight="bold")
    ax.set_xlabel("Reference Pixel", fontsize=8)
    ax.set_ylabel("Offset (px)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.18, linestyle=":")


def _draw_dense_offset(ax, r: CorrectionResult):
    """Dense pixel-offset curve for the selected Step A method."""
    if not r.is_ok or r.dense_offsets is None or len(r.dense_offsets) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    method_label = _pixel_method_label(r)
    ax.plot(r.all_pixels, r.dense_offsets,
            color=_COL_BLUE, lw=1.5, label=method_label)
    if r.ref_pos is not None and len(r.ref_pos) > 0 and len(r.inlier_mask) == len(r.ref_pos):
        ax.scatter(r.ref_pos[r.inlier_mask], r.offsets[r.inlier_mask],
                   color=_COL_RED, s=22, zorder=3, label="Peak refs")
    ax.set_title(
        f"CCD {r.ccd_index+1} â€” Spark {r.spark_index+1}  |  Dense Pixel Offset"
        f" ({method_label})",
        fontsize=9, fontweight="bold")
    ax.set_xlabel("Pixel", fontsize=8)
    ax.set_ylabel("Offset (px)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.18, linestyle=":")


def _draw_int_outliers(ax, r: CorrectionResult):
    """Dense factor curve plus method-specific intensity diagnostics."""
    if not r.has_step_b or r.dense_factors is None or len(r.dense_factors) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    method_label = _intensity_method_label(r)
    n_in = int(r.int_diag_inlier_mask.sum()) if len(r.int_diag_inlier_mask) else 0
    n_out = len(r.int_diag_factors) - n_in if len(r.int_diag_factors) else 0

    ax.plot(r.all_pixels, r.dense_factors,
            color=_COL_ORANGE, lw=1.5, label="Dense factor", zorder=2)

    if r.int_diag_pos is not None and len(r.int_diag_pos) > 0 and len(r.int_diag_inlier_mask) == len(r.int_diag_pos):
        ax.scatter(r.int_diag_pos[r.int_diag_inlier_mask], r.int_diag_factors[r.int_diag_inlier_mask],
                   color=_COL_ORANGE, s=28, zorder=3,
                   label=f"Inliers ({n_in})")
        if n_out > 0:
            out = ~r.int_diag_inlier_mask
            ax.scatter(r.int_diag_pos[out], r.int_diag_factors[out],
                       color=_COL_RED, marker="x", s=60, linewidths=1.5,
                       zorder=4, label=f"Outliers ({n_out})")
    elif r.intensity_method == "B2_Envelope":
        ax.text(0.02, 0.96,
                "Envelope mode estimates a smooth factor curve\nwithout discrete control-point outliers.",
                transform=ax.transAxes, va="top", ha="left",
                fontsize=7, color="#666")

    ax.axhline(1.0, color="black", lw=0.8, linestyle="--")
    ax.set_title(
        f"CCD {r.ccd_index+1} â€” Spark {r.spark_index+1}  |  Intensity Diagnostics"
        f" ({method_label})"
        f"  [In:{n_in}  Out:{n_out}]",
        fontsize=9, fontweight="bold")
    ax.set_xlabel("Reference Pixel", fontsize=8)
    ax.set_ylabel("Intensity Factor", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.18, linestyle=":")


def _draw_dense_factor(ax, r: CorrectionResult):
    """Dense intensity-factor curve for the selected Step B method."""
    if not r.has_step_b or r.dense_factors is None or len(r.dense_factors) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        return

    method_label = _intensity_method_label(r)
    ax.plot(r.all_pixels, r.dense_factors,
            color=_COL_ORANGE, lw=1.5, label="Dense factor")
    if r.ctrl_px_int is not None and len(r.ctrl_px_int) > 0:
        ax.scatter(r.ctrl_px_int, r.int_factors,
                   color=_COL_RED, s=22, zorder=3, label="Control pts")
    ax.axhline(1.0, color="black", lw=0.8, linestyle="--")
    ax.set_title(
        f"CCD {r.ccd_index+1} â€” Spark {r.spark_index+1}  |  Dense Intensity Factor"
        f" ({method_label})",
        fontsize=9, fontweight="bold")
    ax.set_xlabel("Pixel", fontsize=8)
    ax.set_ylabel("Int. Factor", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.18, linestyle=":")


def _build_corrected_triple_models(r: CorrectionResult):
    """
    Returns (before_fn, stepA_fn, stepB_fn) callables that draw onto an ax.
    All three share the same Y range.
    """
    y_max = max(r.ref_int.max(), r.tgt_int.max()) * 1.15
    prefix = f"CCD {r.ccd_index+1} â€” Spark {r.spark_index+1}  |  "
    px_label = _pixel_method_label(r)
    int_label = _intensity_method_label(r)

    def _before(ax):
        ax.plot(r.ref_pixels, r.ref_int,
                color=_COL_BLUE, lw=0.9, label="Reference")
        ax.plot(r.tgt_pixels, r.tgt_int,
                color=_COL_ORANGE, lw=0.9, label="Target (raw)")
        ax.set_title(prefix + "Before Correction", fontsize=8, fontweight="bold")
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Pixel", fontsize=7)
        ax.set_ylabel("Intensity", fontsize=7)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.18, linestyle=":")

    def _step_a(ax):
        ax.plot(r.ref_pixels, r.ref_int,
                color=_COL_BLUE, lw=0.9, label="Reference")
        if r.has_step_a:
            ax.plot(r.all_pixels, r.shift_corr,
                    color=_COL_GREEN, lw=0.9, label=px_label)
        ax.set_title(prefix + f"After Step A ({px_label})", fontsize=8, fontweight="bold")
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Pixel", fontsize=7)
        ax.set_ylabel("Intensity", fontsize=7)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.18, linestyle=":")

    def _step_b(ax):
        ax.plot(r.ref_pixels, r.ref_int,
                color=_COL_BLUE, lw=0.9, label="Reference")
        if r.has_step_b:
            ax.plot(r.all_pixels, r.final_corr,
                    color=_COL_PURPLE, lw=0.9, label=int_label)
        ax.set_title(prefix + f"After Step B ({int_label})", fontsize=8, fontweight="bold")
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Pixel", fontsize=7)
        ax.set_ylabel("Intensity", fontsize=7)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.18, linestyle=":")

    return _before, _step_a, _step_b


def _make_labeled_box(label: str, widget, width: int = 92):
    box = QVBoxLayout()
    text = QLabel(label)
    text.setAlignment(Qt.AlignCenter)
    text.setStyleSheet("font-size:8pt;")
    widget.setFixedWidth(width)
    box.addWidget(text)
    box.addWidget(widget)
    return box


def _make_spinbox(lo, hi, step, value):
    spin = QSpinBox()
    spin.setMinimum(lo)
    spin.setMaximum(hi)
    spin.setSingleStep(step)
    spin.setValue(value)
    return spin


def _make_doublespinbox(lo, hi, step, value, decimals=2):
    spin = QDoubleSpinBox()
    spin.setDecimals(decimals)
    spin.setMinimum(lo)
    spin.setMaximum(hi)
    spin.setSingleStep(step)
    spin.setValue(value)
    return spin


def _sc_sync_algorithm_controls(self):
    px_method = self._cmb_pixel_method.currentData()
    int_method = self._cmb_intensity_method.currentData()

    dtw_enabled = px_method == "A2_DTW"
    for key in ("DTW Window", "DTW Tau", "DTW Downsample"):
        self._param_widgets[key].setEnabled(dtw_enabled)

    ycorr_enabled = int_method == "B1_YCorr"
    for key in ("YCorr Region", "YCorr Low", "YCorr High"):
        self._param_widgets[key].setEnabled(ycorr_enabled)


def _sc_build_files_tab(self) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(10, 10, 10, 10)
    lay.setSpacing(8)

    files_grp = QGroupBox("SDX File Paths")
    files_grp.setFont(QFont("Segoe UI", 9))
    fl = QFormLayout(files_grp)
    fl.setSpacing(6)

    self._txt_ref = QLineEdit()
    self._txt_ref.setReadOnly(True)
    self._txt_tgt = QLineEdit()
    self._txt_tgt.setReadOnly(True)
    self._txt_out = QLineEdit()
    self._txt_out.setReadOnly(True)

    def _make_browse_row(label, txt, slot):
        btn = QPushButton("Browseâ€¦")
        btn.setFixedWidth(80)
        btn.clicked.connect(slot)
        row = QHBoxLayout()
        row.addWidget(txt)
        row.addWidget(btn)
        fl.addRow(label, row)

    _make_browse_row("Reference SDX:", self._txt_ref, self._browse_ref)
    _make_browse_row("Target SDX:", self._txt_tgt, self._browse_tgt)
    _make_browse_row("Output folder:", self._txt_out, self._browse_out)
    lay.addWidget(files_grp)

    param_grp = QGroupBox("Algorithm Parameters")
    param_grp.setFont(QFont("Segoe UI", 9))
    param_lay = QVBoxLayout(param_grp)
    param_lay.setSpacing(10)

    row_main = QHBoxLayout()
    row_main.setSpacing(12)
    row_methods = QHBoxLayout()
    row_methods.setSpacing(12)

    self._param_widgets = {}

    self._cmb_pixel_method = QComboBox()
    self._cmb_pixel_method.addItem(PIXEL_METHOD_LABELS["A1_PkSpline"], "A1_PkSpline")
    self._cmb_pixel_method.addItem(PIXEL_METHOD_LABELS["A2_DTW"], "A2_DTW")
    self._cmb_pixel_method.setCurrentIndex(max(self._cmb_pixel_method.findData(cfg.pixel_method), 0))
    row_main.addLayout(_make_labeled_box("Pixel Algo", self._cmb_pixel_method, 180))

    self._cmb_intensity_method = QComboBox()
    self._cmb_intensity_method.addItem(INTENSITY_METHOD_LABELS["B1_YCorr"], "B1_YCorr")
    self._cmb_intensity_method.addItem(INTENSITY_METHOD_LABELS["B2_Envelope"], "B2_Envelope")
    self._cmb_intensity_method.addItem(INTENSITY_METHOD_LABELS["B3_PkSpline"], "B3_PkSpline")
    self._cmb_intensity_method.addItem(INTENSITY_METHOD_LABELS["B4_PxRatio"], "B4_PxRatio")
    self._cmb_intensity_method.setCurrentIndex(max(self._cmb_intensity_method.findData(cfg.intensity_method), 0))
    row_main.addLayout(_make_labeled_box("Intensity Algo", self._cmb_intensity_method, 200))

    general_params = [
        ("Trim Left", _make_spinbox(0, 200, 1, cfg.pixel_trim_left)),
        ("Trim Right", _make_spinbox(0, 200, 1, cfg.pixel_trim_right)),
        ("Min Peaks", _make_spinbox(2, 20, 1, cfg.min_peaks_required)),
        ("IH Thresh", _make_doublespinbox(1.0, 10.0, 0.1, cfg.ih_threshold)),
        ("XCorr Tol", _make_spinbox(2, 50, 1, cfg.xcorr_search_tol)),
        ("Cluster Gap", _make_doublespinbox(0.5, 10.0, 0.5, cfg.cluster_gap)),
        ("Int Min", _make_doublespinbox(0.1, 1.0, 0.05, cfg.int_factor_min)),
        ("Int Max", _make_doublespinbox(1.0, 10.0, 0.5, cfg.int_factor_max)),
    ]
    for label, widget in general_params:
        row_main.addLayout(_make_labeled_box(label, widget))
        self._param_widgets[label] = widget

    method_params = [
        ("DTW Window", _make_spinbox(5, 200, 1, cfg.dtw_window)),
        ("DTW Tau", _make_spinbox(1000, 200000, 1000, cfg.dtw_tau)),
        ("DTW Downsample", _make_spinbox(1, 32, 1, cfg.dtw_downsample)),
        ("YCorr Region", _make_spinbox(10, 400, 5, cfg.ycorr_region_px)),
        ("YCorr Low", _make_doublespinbox(0.1, 1.5, 0.05, cfg.ycorr_low)),
        ("YCorr High", _make_doublespinbox(1.0, 5.0, 0.1, cfg.ycorr_high)),
    ]
    for label, widget in method_params:
        width = 110 if label == "DTW Tau" else 92
        row_methods.addLayout(_make_labeled_box(label, widget, width))
        self._param_widgets[label] = widget

    param_lay.addLayout(row_main)
    param_lay.addLayout(row_methods)
    lay.addWidget(param_grp)

    self._cmb_pixel_method.currentIndexChanged.connect(self._sync_algorithm_controls)
    self._cmb_intensity_method.currentIndexChanged.connect(self._sync_algorithm_controls)
    self._sync_algorithm_controls()

    self._log = QTextEdit()
    self._log.setReadOnly(True)
    self._log.setFont(QFont("Consolas", 8))
    self._log.setStyleSheet(
        "background:#1e1e1e; color:#c8e6c8; border:none;")
    lay.addWidget(self._log, 1)

    run_row = QHBoxLayout()
    self._btn_run = QPushButton("â–¶  Run Correction")
    self._btn_cancel = QPushButton("â–   Cancel")
    self._btn_run.setFixedHeight(32)
    self._btn_cancel.setFixedHeight(32)
    self._btn_run.setStyleSheet(
        "QPushButton{background:#0078d4;color:white;border:none;padding:4px 14px;}"
        "QPushButton:hover{background:#006cbe;}"
        "QPushButton:disabled{background:#ccc;color:#888;}")
    self._btn_cancel.setStyleSheet(
        "QPushButton{background:#c42b1c;color:white;border:none;padding:4px 14px;}"
        "QPushButton:hover{background:#a82318;}"
        "QPushButton:disabled{background:#ccc;color:#888;}")
    self._btn_cancel.setEnabled(False)
    self._btn_run.clicked.connect(self._run)
    self._btn_cancel.clicked.connect(self._cancel)
    run_row.addWidget(self._btn_run)
    run_row.addWidget(self._btn_cancel)
    run_row.addStretch()
    lay.addLayout(run_row)
    return w


def _sc_apply_params(self):
    cfg.pixel_method = self._cmb_pixel_method.currentData()
    cfg.intensity_method = self._cmb_intensity_method.currentData()
    cfg.pixel_trim_left = int(self._param_widgets["Trim Left"].value())
    cfg.pixel_trim_right = int(self._param_widgets["Trim Right"].value())
    cfg.min_peaks_required = int(self._param_widgets["Min Peaks"].value())
    cfg.ih_threshold = float(self._param_widgets["IH Thresh"].value())
    cfg.xcorr_search_tol = int(self._param_widgets["XCorr Tol"].value())
    cfg.cluster_gap = float(self._param_widgets["Cluster Gap"].value())
    cfg.int_factor_min = float(self._param_widgets["Int Min"].value())
    cfg.int_factor_max = float(self._param_widgets["Int Max"].value())
    cfg.dtw_window = int(self._param_widgets["DTW Window"].value())
    cfg.dtw_tau = int(self._param_widgets["DTW Tau"].value())
    cfg.dtw_downsample = int(self._param_widgets["DTW Downsample"].value())
    cfg.ycorr_region_px = int(self._param_widgets["YCorr Region"].value())
    cfg.ycorr_low = float(self._param_widgets["YCorr Low"].value())
    cfg.ycorr_high = float(self._param_widgets["YCorr High"].value())


def _sc_run(self):
    ref = self._txt_ref.text().strip()
    tgt = self._txt_tgt.text().strip()
    out = self._txt_out.text().strip()
    if not ref or not tgt:
        self._log_msg("âš   Please select both Reference and Target SDX files.")
        return
    if not Path(ref).exists() or not Path(tgt).exists():
        self._log_msg("âš   One or both SDX files could not be found.")
        return

    self._apply_params()
    self._log_msg(
        f"Step A: {_pixel_method_label(CorrectionResult(pixel_method=cfg.pixel_method))} | "
        f"Step B: {_intensity_method_label(CorrectionResult(intensity_method=cfg.intensity_method))}"
    )
    self._results.clear()
    self._clear_all()
    self._progress.setValue(0)

    self._btn_run.setEnabled(False)
    self._btn_cancel.setEnabled(True)

    self._worker = _CorrectionWorker(
        ref, tgt, out or str(Path(ref).parent / "Output"))
    self._worker.progress.connect(self._on_progress)
    self._worker.result_ready.connect(self._on_result)
    self._worker.finished.connect(self._on_finished)
    self._worker.error.connect(self._on_error)
    self._worker.start()


SpectralCorrectionPanel._sync_algorithm_controls = _sc_sync_algorithm_controls
SpectralCorrectionPanel._build_files_tab = _sc_build_files_tab
SpectralCorrectionPanel._apply_params = _sc_apply_params
SpectralCorrectionPanel._run = _sc_run
