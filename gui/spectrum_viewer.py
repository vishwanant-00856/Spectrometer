"""
gui/spectrum_viewer.py — Multi-file SDX spectrum viewer with spark-index comparison.

Primary mode — "Compare across samples":
  - Load multiple .SDX files (one per sample / measurement run)
  - Select a spark index → that spark is pulled from EVERY loaded file
  - All those spark-N spectra are plotted together on shared axes
  - RSD[pixel] = std / mean × 100  computed across the N files at that spark index
  - Live cursor shows: pixel, counts (hovered line), inter-sample RSD at that pixel

Secondary mode — "Within file" (single-file view):
  - Focus on one file selected in the list
  - Show all sparks of that file overlaid (or a chosen spark)
  - RSD computed across sparks of that file

Toggle between modes with the "Compare across samples" checkbox.
"""

import numpy as np
from pathlib import Path

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QLabel, QPushButton, QListWidget, QListWidgetItem,
    QFileDialog, QSizePolicy, QCheckBox, QComboBox,
    QAbstractItemView, QDialog, QTreeWidget, QTreeWidgetItem,
    QDialogButtonBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QScrollArea, QFrame, QRadioButton, QButtonGroup,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QCursor, QColor, QFont

try:
    import matplotlib
    matplotlib.use("Qt5Agg")
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavToolbar
    from matplotlib.figure import Figure
    _MPL_OK = True
except ImportError:
    _MPL_OK = False

from sdx_reader import read_sdx, SDXFile
from db.connection import DBConnection
from db.dal import CalibrationDAL

_DAL = CalibrationDAL()
_PIXELS_PER_CCD = 2048


def _argb_to_hex(argb: int) -> str:
    """Convert a .NET ARGB integer (stored in PixelColor) to '#rrggbb' hex string."""
    r = (argb >> 16) & 0xFF
    g = (argb >> 8)  & 0xFF
    b =  argb        & 0xFF
    # Avoid near-white colours that are invisible on a white background
    if r > 220 and g > 220 and b > 220:
        return "#555555"
    return f"#{r:02x}{g:02x}{b:02x}"

_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


# ---------------------------------------------------------------------------
# RSD helpers
# ---------------------------------------------------------------------------

def _rsd_across_files(
    files_dict: dict,
    spark_idx: int,
    ccd_idx: int,
    merged: bool,
) -> np.ndarray:
    """
    Inter-sample RSD: pull spark *spark_idx* from each loaded file,
    then compute pixel-wise std/mean × 100 across files.

    Returns zeros if fewer than 2 files.
    """
    spectra = []
    for _key, (path, sdx) in files_dict.items():
        si   = sdx.spark_info
        cidx = min(ccd_idx, si.no_of_ccd - 1)
        sidx = min(spark_idx, si.no_of_spectra - 1)
        if merged:
            spectra.append(sdx.mean_spectrum_all_ccds(sidx))
        else:
            spectra.append(sdx.mean_spectrum(sidx, cidx))

    if len(spectra) < 2:
        return np.zeros(len(spectra[0])) if spectra else np.zeros(0)

    # Trim to common length (different CCDs might differ by a pixel)
    min_len = min(len(s) for s in spectra)
    stack   = np.stack([s[:min_len] for s in spectra])

    mean = stack.mean(axis=0)
    std  = stack.std(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsd = np.where(mean > 0, (std / mean) * 100.0, 0.0)
    return rsd


def _rsd_within_file(sdx: SDXFile, ccd_idx: int, merged: bool) -> np.ndarray:
    """
    Intra-sample RSD: pixel-wise std/mean × 100 across all sparks of one file.
    Returns zeros if fewer than 2 sparks.
    """
    n = sdx.spark_info.no_of_spectra
    if n < 2:
        sz = (sdx.spark_info.spectral_frame_width if merged
              else sdx.spark_info.effective_frame_width(ccd_idx))
        return np.zeros(sz)

    if merged:
        stack = np.stack([sdx.mean_spectrum_all_ccds(k) for k in range(n)])
    else:
        stack = np.stack([sdx.mean_spectrum(k, ccd_idx) for k in range(n)])

    mean = stack.mean(axis=0)
    std  = stack.std(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsd = np.where(mean > 0, (std / mean) * 100.0, 0.0)
    return rsd


# ---------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------

class SpectrumViewer(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        # {key: (Path, SDXFile)}
        self._files: dict[str, tuple[Path, SDXFile]] = {}
        self._active_key: str = ""
        self._rsd_data: np.ndarray | None = None  # cached RSD for cursor

        # wavelength tagging state
        # _pixel_tags: all tags for the chosen base (full set from DB)
        # _tagged_symbols: which element symbols are currently toggled on
        self._pixel_tags: list = []
        self._tagged_symbols: set = set()
        self._tag_base_id: int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # ── Top control bar ───────────────────────────────────────────
        top = QHBoxLayout()

        btn_open = QPushButton("Add SDX files…")
        btn_open.setToolTip("Select one or more .SDX / .SD files")
        btn_open.clicked.connect(self._open_files)
        top.addWidget(btn_open)

        btn_remove = QPushButton("Remove selected")
        btn_remove.clicked.connect(self._remove_selected)
        top.addWidget(btn_remove)

        btn_clear = QPushButton("Clear all")
        btn_clear.clicked.connect(self._clear_all)
        top.addWidget(btn_clear)

        btn_reset_zoom = QPushButton("Reset zoom")
        btn_reset_zoom.setToolTip("Restore full view (or press R)")
        btn_reset_zoom.clicked.connect(self._reset_zoom)
        top.addWidget(btn_reset_zoom)

        top.addSpacing(16)

        # CCD selector
        top.addWidget(QLabel("CCD:"))
        self.ccd_combo = QComboBox()
        self.ccd_combo.setMinimumWidth(80)
        self.ccd_combo.setToolTip("CCD channel (populated from loaded files)")
        self.ccd_combo.currentIndexChanged.connect(self._on_control_changed)
        top.addWidget(self.ccd_combo)

        top.addSpacing(12)

        # Spark index selector
        top.addWidget(QLabel("Spark:"))
        self.spark_combo = QComboBox()
        self.spark_combo.setMinimumWidth(120)
        self.spark_combo.setToolTip(
            "Choose spark index — that spark is drawn from every loaded file")
        self.spark_combo.currentIndexChanged.connect(self._on_control_changed)
        top.addWidget(self.spark_combo)

        top.addSpacing(16)

        # Options
        self.chk_merged = QCheckBox("Merge all CCDs")
        self.chk_merged.setToolTip(
            "Concatenate all CCD channels into one full-width spectrum")
        self.chk_merged.stateChanged.connect(self._on_control_changed)
        top.addWidget(self.chk_merged)

        top.addSpacing(8)

        self.chk_cross = QCheckBox("Compare across samples")
        self.chk_cross.setChecked(True)
        self.chk_cross.setToolTip(
            "Checked  → same spark from every file overlaid; RSD = inter-sample\n"
            "Unchecked → all sparks within the selected file; RSD = intra-sample")
        self.chk_cross.stateChanged.connect(self._on_cross_toggled)
        top.addWidget(self.chk_cross)

        top.addSpacing(8)

        self.chk_rsd = QCheckBox("Show RSD")
        self.chk_rsd.setChecked(True)
        self.chk_rsd.setToolTip("Show per-pixel RSD (%) subplot and live cursor readout")
        self.chk_rsd.stateChanged.connect(self._on_control_changed)
        top.addWidget(self.chk_rsd)

        top.addSpacing(16)

        btn_tag_elem = QPushButton("Tag Element")
        btn_tag_elem.setToolTip(
            "Select base and elements to overlay wavelength lines on the spectrum")
        btn_tag_elem.clicked.connect(self._open_tag_dialog)
        top.addWidget(btn_tag_elem)

        btn_line_lib = QPushButton("Line Library")
        btn_line_lib.setToolTip("Browse the full element line library from the database")
        btn_line_lib.clicked.connect(self._open_line_library)
        top.addWidget(btn_line_lib)

        btn_base_map = QPushButton("Base Map")
        btn_base_map.setToolTip(
            "View full Base → Element → Wavelength → Pixel hierarchy")
        btn_base_map.clicked.connect(self._open_base_map)
        top.addWidget(btn_base_map)

        btn_peak_prof = QPushButton("Peak Profiles")
        btn_peak_prof.setToolTip(
            "Show zoomed intensity profile for each tagged peak")
        btn_peak_prof.clicked.connect(self._open_peak_profiles)
        top.addWidget(btn_peak_prof)

        top.addStretch()

        # ── Line Type radio buttons ────────────────────────────────────
        top.addWidget(QLabel("Line type:"))
        self._line_type_group = QButtonGroup(self)
        for idx, label in enumerate(("Point", "Step", "Line", "Spline")):
            rb = QRadioButton(label)
            rb.setChecked(label == "Line")
            self._line_type_group.addButton(rb, idx)
            top.addWidget(rb)
        self._line_type_group.buttonClicked.connect(self._on_control_changed)

        layout.addLayout(top)

        # ── Splitter: file list | plot canvas ─────────────────────────
        splitter = QSplitter(Qt.Horizontal)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        ll.addWidget(QLabel("Loaded files:"))
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.currentItemChanged.connect(self._on_file_selected)
        self.file_list.setMinimumWidth(190)
        ll.addWidget(self.file_list)
        splitter.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)

        if _MPL_OK:
            self.figure = Figure(figsize=(11, 6))
            self.canvas = FigureCanvas(self.figure)
            self.canvas.setSizePolicy(
                QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.toolbar = NavToolbar(self.canvas, self)
            rl.addWidget(self.toolbar)
            rl.addWidget(self.canvas)
            self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
            self.canvas.mpl_connect("scroll_event",        self._on_scroll)
            self.canvas.mpl_connect("key_press_event",     self._on_key_press)
            self.canvas.setFocusPolicy(Qt.StrongFocus)
        else:
            rl.addWidget(QLabel(
                "matplotlib not installed — spectrum view unavailable"))
            self.figure = None
            self.canvas = None

        splitter.addWidget(right)
        splitter.setSizes([210, 950])
        layout.addWidget(splitter)

        # ── Status bar ────────────────────────────────────────────────
        self._stats = QLabel("No files loaded")
        self._stats.setStyleSheet("color:#444; font-size:11px;")
        layout.addWidget(self._stats)

        # cursor state
        self._ax_spec    = None
        self._ax_rsd     = None
        self._vline_spec = None
        self._vline_rsd  = None
        self._annot_spec = None

    # ── File management ───────────────────────────────────────────────

    def _open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open SDX files", "",
            "Spectrum files (*.SDX *.sdx *.SD *.sd)")
        if paths:
            self._open_files_from_paths([Path(p) for p in paths])

    def load_file(self, path: Path):
        self._open_files_from_paths([path])

    def _open_files_from_paths(self, paths: list):
        loaded, failed = 0, 0
        for path in paths:
            sdx = read_sdx(path)
            if sdx is None:
                failed += 1
                continue
            key  = path.stem
            base, idx = key, 1
            while key in self._files:
                key = f"{base}_{idx}"; idx += 1
            self._files[key] = (path, sdx)
            item = QListWidgetItem(key)
            item.setData(Qt.UserRole, key)
            item.setToolTip(
                f"{path}\n"
                f"Sparks: {sdx.spark_info.no_of_spectra}  "
                f"CCDs: {sdx.spark_info.no_of_ccd}  "
                f"Pixels/CCD: {sdx.spark_info.spectral_frame_width}")
            self.file_list.addItem(item)
            loaded += 1

        if self.file_list.count() > 0 and not self._active_key:
            self.file_list.setCurrentRow(0)
        else:
            self._populate_ccd_combo()
            self._populate_spark_combo()
            self._refresh()

        msg = f"Loaded {loaded} file(s)"
        if failed:
            msg += f"  |  {failed} failed to parse"
        self._stats.setText(msg)

    def _remove_selected(self):
        for item in self.file_list.selectedItems():
            key = item.data(Qt.UserRole)
            self._files.pop(key, None)
            self.file_list.takeItem(self.file_list.row(item))
        if self.file_list.count() > 0:
            self.file_list.setCurrentRow(0)
        else:
            self._active_key = ""
            self._clear_plot()

    def _clear_all(self):
        self._files.clear()
        self.file_list.clear()
        self._active_key = ""
        self._rsd_data   = None
        self._clear_plot()
        self._stats.setText("No files loaded")

    def _on_file_selected(self, current, _prev):
        if current is None:
            return
        self._active_key = current.data(Qt.UserRole)
        self._populate_ccd_combo()
        self._populate_spark_combo()
        self._refresh()

    # ── CCD / Spark combo population ─────────────────────────────────

    def _populate_ccd_combo(self):
        """
        Fill CCD dropdown from the active file's no_of_ccd.
        Keeps the previously selected CCD index when possible.
        """
        self.ccd_combo.blockSignals(True)
        prev = self.ccd_combo.currentData()
        self.ccd_combo.clear()

        if self._active_key in self._files:
            _, sdx = self._files[self._active_key]
            n_ccd  = sdx.spark_info.no_of_ccd
        elif self._files:
            _, sdx = next(iter(self._files.values()))
            n_ccd  = sdx.spark_info.no_of_ccd
        else:
            self.ccd_combo.blockSignals(False)
            return

        for i in range(n_ccd):
            self.ccd_combo.addItem(f"CCD {i + 1}", i)

        # Restore previous selection
        if prev is not None:
            for j in range(self.ccd_combo.count()):
                if self.ccd_combo.itemData(j) == prev:
                    self.ccd_combo.setCurrentIndex(j)
                    break

        self.ccd_combo.blockSignals(False)

    def _populate_spark_combo(self):
        """
        Cross-sample mode: spark range = min(no_of_spectra) across all files.
        Within-file mode:  spark range = no_of_spectra of the active file.
        Adds 'All Sparks' entry only in within-file mode.
        """
        self.spark_combo.blockSignals(True)
        prev = self.spark_combo.currentData()
        self.spark_combo.clear()

        cross = self.chk_cross.isChecked()

        if cross:
            # Derive common spark count
            if not self._files:
                self.spark_combo.blockSignals(False)
                return
            min_sparks = min(
                sdx.spark_info.no_of_spectra
                for _, sdx in self._files.values()
            )
            for i in range(min_sparks):
                self.spark_combo.addItem(f"Spark {i + 1}", i)
        else:
            # Within-file: use active file's sparks
            if self._active_key not in self._files:
                self.spark_combo.blockSignals(False)
                return
            _, sdx = self._files[self._active_key]
            self.spark_combo.addItem("All Sparks", -1)
            for i in range(sdx.spark_info.no_of_spectra):
                self.spark_combo.addItem(f"Spark {i + 1}", i)

        # Restore previously selected index if possible
        if prev is not None:
            for j in range(self.spark_combo.count()):
                if self.spark_combo.itemData(j) == prev:
                    self.spark_combo.setCurrentIndex(j)
                    break

        self.spark_combo.blockSignals(False)

    # ── Control callbacks ─────────────────────────────────────────────

    def _on_control_changed(self):
        self._refresh()

    def _on_cross_toggled(self):
        self._populate_spark_combo()
        self._refresh()

    # ── Plot dispatcher ───────────────────────────────────────────────

    def _refresh(self):
        if not _MPL_OK or self.figure is None or not self._files:
            return
        if self.chk_cross.isChecked():
            self._plot_cross_sample()
        else:
            self._plot_within_file()

    def _clear_plot(self):
        if _MPL_OK and self.figure is not None:
            self.figure.clear()
            self.canvas.draw()
        self._ax_spec = self._ax_rsd = None
        self._vline_spec = self._vline_rsd = None
        self._annot_spec = None
        self._rsd_data   = None

    # ── Line-type helpers ─────────────────────────────────────────────

    def _line_type(self) -> str:
        """Return the selected line type label: 'Point', 'Step', 'Line', 'Spline'."""
        btn = self._line_type_group.checkedButton()
        return btn.text() if btn else "Line"

    def _plot_series(self, ax, y: np.ndarray, **kw):
        """
        Draw *y* on *ax* using the currently selected line type.
        Extra kwargs (color, linewidth, label, alpha, …) are forwarded.
        For Spline a finer x-grid is used; for Point only markers are drawn.
        """
        x = np.arange(len(y))
        lt = self._line_type()

        if lt == "Point":
            kw.setdefault("linestyle", "none")
            kw.setdefault("marker", ".")
            kw.setdefault("markersize", 1.5)
            kw.pop("linewidth", None)
            ax.plot(x, y, **kw)

        elif lt == "Step":
            kw.setdefault("linewidth", kw.pop("linewidth", 0.9))
            ax.step(x, y, where="mid", **kw)

        elif lt == "Spline":
            try:
                from scipy.interpolate import make_interp_spline
                # Downsample control points for speed (every 4th pixel)
                step   = max(1, len(x) // 512)
                xc     = x[::step]
                yc     = y[::step]
                spline = make_interp_spline(xc, yc, k=3)
                xf     = np.linspace(x[0], x[-1], len(x) * 4)
                ax.plot(xf, spline(xf), **kw)
            except ImportError:
                # scipy not available — fall back to plain line
                ax.plot(x, y, **kw)

        else:  # "Line" (default)
            ax.plot(x, y, **kw)

    # ── Cross-sample plot ─────────────────────────────────────────────
    # Same spark index drawn from every file; RSD = inter-sample pixel noise.

    def _plot_cross_sample(self):
        merged    = self.chk_merged.isChecked()
        show_rsd  = self.chk_rsd.isChecked()
        ccd_idx   = self.ccd_combo.currentData() or 0
        spark_idx = self.spark_combo.currentData()
        if spark_idx is None:
            spark_idx = 0

        keys   = list(self._files.keys())
        colors = [_COLORS[i % len(_COLORS)] for i in range(len(keys))]

        # Gather spectra: Spark spark_idx from each file
        spectra_map = {}   # key → 1D array
        for key in keys:
            _, sdx = self._files[key]
            si   = sdx.spark_info
            cidx = min(ccd_idx, si.no_of_ccd - 1)
            sidx = min(spark_idx, si.no_of_spectra - 1)
            if merged:
                spectra_map[key] = sdx.mean_spectrum_all_ccds(sidx)
            else:
                spectra_map[key] = sdx.mean_spectrum(sidx, cidx)

        # Inter-sample RSD
        self._rsd_data = _rsd_across_files(
            self._files, spark_idx, ccd_idx, merged)

        # Build figure
        self.figure.clear()
        n_files = len(keys)
        has_rsd = show_rsd and n_files >= 2

        if has_rsd:
            gs   = self.figure.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
            ax_s = self.figure.add_subplot(gs[0])
            ax_r = self.figure.add_subplot(gs[1], sharex=ax_s)
        else:
            ax_s = self.figure.add_subplot(111)
            ax_r = None

        for key, color in zip(keys, colors):
            spectrum = spectra_map[key]
            lw = 1.4 if key == self._active_key else 0.9
            self._plot_series(ax_s, spectrum,
                              linewidth=lw, color=color,
                              label=key, alpha=0.85)

        ax_s.set_ylabel("Intensity (counts)")
        ccd_label   = "All CCDs merged" if merged else f"CCD {ccd_idx}"
        spark_label = f"Spark {spark_idx + 1}"
        ax_s.set_title(
            f"Cross-sample comparison  |  {spark_label}  |  {ccd_label}  |  "
            f"{n_files} file(s)",
            fontsize=8)
        ax_s.legend(fontsize=7, loc="upper right",
                    ncol=max(1, n_files // 10))
        ax_s.grid(True, alpha=0.25)

        if has_rsd:
            ax_s.tick_params(labelbottom=False)
        else:
            ax_s.set_xlabel("Global pixel" if merged else "Pixel index")

        if has_rsd and ax_r is not None:
            rsd = self._rsd_data
            ax_r.plot(rsd, linewidth=0.8, color="#e55", alpha=0.85)
            ax_r.fill_between(range(len(rsd)), rsd, alpha=0.15, color="#e55")
            ax_r.set_ylabel("Inter-sample\nRSD (%)", fontsize=8)
            ax_r.set_xlabel("Global pixel" if merged else "Pixel index")
            ax_r.grid(True, alpha=0.25)
            ax_r.yaxis.set_label_position("right")
            ax_r.yaxis.tick_right()

        self._draw_tags(ax_s, ccd_idx, merged)
        self.figure.tight_layout()
        self.canvas.draw()

        self._ax_spec = ax_s
        self._ax_rsd  = ax_r
        self._setup_cursor(ax_s, ax_r)

        rsd = self._rsd_data
        if n_files >= 2 and rsd is not None and len(rsd):
            rsd_info = (f"Inter-sample RSD — mean: {rsd.mean():.2f}%  "
                        f"max: {rsd.max():.2f}%")
        else:
            rsd_info = "RSD: need ≥2 files"
        self._stats.setText(
            f"{n_files} file(s)  |  {spark_label}  |  {ccd_label}  |  {rsd_info}")

    # ── Within-file plot ──────────────────────────────────────────────
    # All sparks of the selected file; RSD = intra-sample spark variation.

    def _plot_within_file(self):
        if not self._active_key or self._active_key not in self._files:
            return

        path, sdx = self._files[self._active_key]
        si        = sdx.spark_info
        merged    = self.chk_merged.isChecked()
        show_rsd  = self.chk_rsd.isChecked()
        ccd_idx   = min(self.ccd_combo.currentData() or 0, si.no_of_ccd - 1)

        spark_sel = self.spark_combo.currentData()   # -1 = all, else index
        if spark_sel is None:
            spark_sel = -1

        n = si.no_of_spectra
        indices = list(range(n)) if spark_sel == -1 else [min(spark_sel, n - 1)]

        spectra = []
        for i in indices:
            if merged:
                spectra.append(sdx.mean_spectrum_all_ccds(i))
            else:
                spectra.append(sdx.mean_spectrum(i, ccd_idx))

        # Intra-sample RSD (always across all sparks of the file)
        self._rsd_data = _rsd_within_file(sdx, ccd_idx, merged)

        self.figure.clear()
        has_rsd = show_rsd and n >= 2

        if has_rsd:
            gs   = self.figure.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
            ax_s = self.figure.add_subplot(gs[0])
            ax_r = self.figure.add_subplot(gs[1], sharex=ax_s)
        else:
            ax_s = self.figure.add_subplot(111)
            ax_r = None

        spark_colors = [_COLORS[i % len(_COLORS)] for i in range(len(indices))]
        for spectrum, color, idx in zip(spectra, spark_colors, indices):
            label = f"Spark {idx + 1}" if len(indices) > 1 else None
            self._plot_series(ax_s, spectrum,
                              linewidth=0.8, color=color, label=label)

        ax_s.set_ylabel("Intensity (counts)")
        ccd_label   = "All CCDs merged" if merged else f"CCD {ccd_idx}"
        spark_label = ("All sparks" if spark_sel == -1
                       else f"Spark {spark_sel + 1}")
        ax_s.set_title(
            f"{path.name}  |  {spark_label}  |  {ccd_label}  |  "
            f"{si.no_of_spectra} sparks  |  "
            f"{si.preburn_voltage:.0f} V  {si.preburn_current:.0f} A  "
            f"{si.preburn_frequency} Hz",
            fontsize=8)
        if len(indices) > 1:
            ax_s.legend(fontsize=7, loc="upper right",
                        ncol=max(1, len(indices) // 8))
        ax_s.grid(True, alpha=0.25)

        if has_rsd:
            ax_s.tick_params(labelbottom=False)
        else:
            ax_s.set_xlabel("Global pixel" if merged else "Pixel index")

        if has_rsd and ax_r is not None:
            rsd = self._rsd_data
            ax_r.plot(rsd, linewidth=0.7, color="#e55", alpha=0.85)
            ax_r.fill_between(range(len(rsd)), rsd, alpha=0.15, color="#e55")
            ax_r.set_ylabel("Intra-sample\nRSD (%)", fontsize=8)
            ax_r.set_xlabel("Global pixel" if merged else "Pixel index")
            ax_r.grid(True, alpha=0.25)
            ax_r.yaxis.set_label_position("right")
            ax_r.yaxis.tick_right()

        self._draw_tags(ax_s, ccd_idx, merged)
        self.figure.tight_layout()
        self.canvas.draw()

        self._ax_spec = ax_s
        self._ax_rsd  = ax_r
        self._setup_cursor(ax_s, ax_r)

        rsd = self._rsd_data
        rsd_info = (f"Intra-sample RSD — mean: {rsd.mean():.2f}%  "
                    f"max: {rsd.max():.2f}%") if n >= 2 else "RSD: need ≥2 sparks"
        self._stats.setText(
            f"{path.name}  |  Sparks: {n}  |  {ccd_label}  |  {rsd_info}")

    # ── Cursor helpers ────────────────────────────────────────────────

    def _setup_cursor(self, ax_s, ax_r):
        """Install vertical crosshair lines and annotation box on fresh axes."""
        self._vline_spec = ax_s.axvline(
            x=0, color="gray", linewidth=0.8, linestyle=":", visible=False)
        self._vline_rsd  = (
            ax_r.axvline(x=0, color="gray", linewidth=0.8,
                         linestyle=":", visible=False)
            if ax_r is not None else None)

        bbox_props = dict(boxstyle="round,pad=0.3",
                          fc="lightyellow", ec="gray", alpha=0.88)
        self._annot_spec = ax_s.annotate(
            "", xy=(0, 0), xytext=(12, 12),
            textcoords="offset points",
            fontsize=8, bbox=bbox_props, visible=False,
            zorder=10)

    # ── Wavelength tag helpers ────────────────────────────────────────

    def _load_tags_for_base(self, base_id: int):
        """Fetch all pixel tags for *base_id* from DB and cache in _pixel_tags."""
        self._pixel_tags = []
        self._tag_base_id = base_id
        try:
            with DBConnection() as conn:
                rows = _DAL.get_pixel_tags_for_base(conn, base_id)
            for r in rows:
                px    = r["PixelLocation"]
                cidx  = px // _PIXELS_PER_CCD
                lpx   = px % _PIXELS_PER_CCD
                color = _argb_to_hex(r["PixelColor"] or 0)
                self._pixel_tags.append({
                    "symbol":     r["EleSymbol"],
                    "wavelength": r["WaveLength"],
                    "pixel_loc":  px,
                    "ccd_idx":    cidx,
                    "local_px":   lpx,
                    "color":      color,
                    "range_min":  r["RangeMin"],
                    "range_max":  r["RangeMax"],
                })
        except Exception:
            pass

    def _open_tag_dialog(self):
        """Open the Tag Element selection dialog."""
        dlg = TagElementDialog(self._tag_base_id, self._tagged_symbols, parent=self)
        if dlg.exec_() == QDialog.Accepted:
            base_id, symbols = dlg.result_base_id, dlg.result_symbols
            # Reload tags if base changed
            if base_id != self._tag_base_id:
                self._load_tags_for_base(base_id)
            self._tagged_symbols = symbols
            self._refresh()

    def _open_line_library(self):
        """Open the Element Line Library browser."""
        dlg = ElementLineLibraryDialog(self._tag_base_id, parent=self)
        dlg.exec_()

    def _open_base_map(self):
        """Open the Base → Element → Wavelength → Pixel mapping dialog."""
        dlg = BaseElementMapDialog(parent=self)
        dlg.exec_()

    def _open_peak_profiles(self):
        """Open the Peak Profile viewer for all currently tagged peaks."""
        if not self._tagged_symbols or not self._pixel_tags:
            return
        active_tags = [t for t in self._pixel_tags
                       if t["symbol"] in self._tagged_symbols]
        if not active_tags:
            return

        merged    = self.chk_merged.isChecked()
        cross     = self.chk_cross.isChecked()
        ccd_idx   = self.ccd_combo.currentData() or 0
        spark_idx = self.spark_combo.currentData()
        if spark_idx is None:
            spark_idx = 0

        dlg = PeakProfileDialog(
            tags        = active_tags,
            files_dict  = self._files,
            ccd_idx     = ccd_idx,
            spark_idx   = spark_idx,
            merged      = merged,
            cross_mode  = cross,
            active_key  = self._active_key,
            parent      = self,
        )
        dlg.exec_()

    @staticmethod
    def _peak_intensity(ax_s, x_pixel: int) -> float | None:
        """
        Return the maximum Y value across all plotted spectrum lines at
        the integer pixel index *x_pixel*.  Ignores short (≤1 pt) artists
        such as the crosshair axvline.
        """
        best = None
        for ln in ax_s.get_lines():
            xd = np.asarray(ln.get_xdata())
            yd = np.asarray(ln.get_ydata())
            if len(yd) < 2:
                continue
            # xdata for a spectrum is just [0, 1, 2, …] so index == pixel
            if 0 <= x_pixel < len(yd):
                v = float(yd[x_pixel])
                if best is None or v > best:
                    best = v
        return best

    def _draw_tags(self, ax_s, ccd_idx: int, merged: bool):
        """
        Overlay element wavelength tags on *ax_s* for the tagged symbols.

        Arrow tip lands exactly on the spectrum peak at the tag pixel.
        Label ('Fe  220.08 nm') sits just above the arrow tail.

        Each tag:
          • Subtle shaded band over RangeMin–RangeMax (integration window)
          • Short upward arrow from peak, arrowhead touching the peak
          • Bold rotated label above the arrow
        """
        if not self._tagged_symbols or not self._pixel_tags:
            return

        ylim   = ax_s.get_ylim()
        y_span = ylim[1] - ylim[0]
        xlim   = ax_s.get_xlim()
        x_span = xlim[1] - xlim[0]

        arrow_len  = y_span * 0.08    # arrow height in data units
        label_gap  = y_span * 0.005   # small gap between arrow tail and label

        for tag in self._pixel_tags:
            if tag["symbol"] not in self._tagged_symbols:
                continue

            if merged:
                x      = tag["pixel_loc"]
                x_rmin = tag["range_min"]
                x_rmax = tag["range_max"]
            else:
                if tag["ccd_idx"] != ccd_idx:
                    continue
                x      = tag["local_px"]
                x_rmin = tag["range_min"] % _PIXELS_PER_CCD
                x_rmax = tag["range_max"] % _PIXELS_PER_CCD

            color = tag["color"]
            sym   = tag["symbol"]
            wl    = tag["wavelength"]

            # ── Integration window ─────────────────────────────────────
            ax_s.axvspan(x_rmin, x_rmax, alpha=0.07, color=color,
                         zorder=1, linewidth=0)

            # ── Anchor arrow tip on actual peak intensity ──────────────
            y_peak = self._peak_intensity(ax_s, x)
            if y_peak is None:
                y_peak = ylim[0]              # fallback to baseline

            y_tip  = y_peak                   # arrowhead sits on the peak
            y_tail = y_peak + arrow_len       # tail above the peak

            ax_s.annotate(
                "",
                xy     =(x, y_tip),
                xytext =(x, y_tail),
                xycoords="data",
                arrowprops=dict(
                    arrowstyle    ="-|>",
                    color         =color,
                    lw            =1.0,
                    mutation_scale=8,
                ),
                zorder=6,
                clip_on=True,
            )

            # ── Label just above the arrow tail ───────────────────────
            label = f"{sym}  {wl:.2f} nm"
            ax_s.text(
                x + x_span * 0.002,
                y_tail + label_gap,
                label,
                fontsize      =6.5,
                color         =color,
                ha            ="left",
                va            ="bottom",
                rotation      =90,
                rotation_mode ="anchor",
                clip_on       =True,
                zorder        =5,
                fontweight    ="bold",
            )

    # ── Zoom helpers ──────────────────────────────────────────────────

    _ZOOM_FACTOR = 0.80   # scroll-in shrinks view to 80 % of current width

    def _on_scroll(self, event):
        """
        Scroll wheel zoom centred on the cursor's X position.
          - Scroll up   → zoom in  (narrow X range)
          - Scroll down → zoom out (widen X range)
        Both spectrum and RSD panels zoom together (shared X axis).
        Y axis is auto-scaled to the data visible in the new X window.
        """
        if self._ax_spec is None:
            return
        if event.inaxes not in (self._ax_spec, self._ax_rsd):
            return

        factor = (self._ZOOM_FACTOR
                  if event.button == "up"
                  else 1.0 / self._ZOOM_FACTOR)

        ax   = self._ax_spec
        xlim = ax.get_xlim()
        cx   = event.xdata if event.xdata is not None else (xlim[0] + xlim[1]) / 2.0

        new_half = (xlim[1] - xlim[0]) * factor / 2.0
        ax.set_xlim(cx - new_half, cx + new_half)

        # Re-scale Y to the data that is now visible
        self._autoscale_y(self._ax_spec)
        if self._ax_rsd is not None:
            self._autoscale_y(self._ax_rsd)

        self.canvas.draw_idle()

    def _on_key_press(self, event):
        """Keyboard shortcuts: R = reset zoom."""
        if event.key in ("r", "R"):
            self._reset_zoom()

    def _reset_zoom(self):
        """Restore full autoscale view on both axes."""
        if self._ax_spec is None:
            return
        self._ax_spec.autoscale(True)
        self._ax_spec.relim()
        self._ax_spec.autoscale_view()
        if self._ax_rsd is not None:
            self._ax_rsd.autoscale(True)
            self._ax_rsd.relim()
            self._ax_rsd.autoscale_view()
        self.canvas.draw_idle()

    def _autoscale_y(self, ax):
        """
        Set Y limits on *ax* to fit only the data that falls inside the
        current X window, with a 5 % margin top and bottom.
        Ignores the invisible crosshair axvline (≤1 point lines).
        """
        xlim = ax.get_xlim()
        x0, x1 = xlim
        ymin, ymax = np.inf, -np.inf

        for ln in ax.get_lines():
            xd = np.asarray(ln.get_xdata())
            yd = np.asarray(ln.get_ydata())
            if len(yd) < 2:          # skip crosshair / single-point artists
                continue
            mask = (xd >= x0) & (xd <= x1)
            if mask.any():
                ymin = min(ymin, float(yd[mask].min()))
                ymax = max(ymax, float(yd[mask].max()))

        # Also consider fill_between patches (RSD fill)
        for coll in ax.collections:
            try:
                for path in coll.get_paths():
                    verts = path.vertices
                    mx = (verts[:, 0] >= x0) & (verts[:, 0] <= x1)
                    if mx.any():
                        ymin = min(ymin, float(verts[mx, 1].min()))
                        ymax = max(ymax, float(verts[mx, 1].max()))
            except Exception:
                pass

        if np.isfinite(ymin) and np.isfinite(ymax) and ymax > ymin:
            margin = (ymax - ymin) * 0.05
            ax.set_ylim(ymin - margin, ymax + margin)
        elif np.isfinite(ymin):          # flat line
            ax.set_ylim(ymin - 1, ymin + 1)

    def _on_mouse_move(self, event):
        if self._ax_spec is None:
            return

        in_spec = event.inaxes is self._ax_spec
        in_rsd  = event.inaxes is self._ax_rsd

        if not (in_spec or in_rsd):
            if self._vline_spec:
                self._vline_spec.set_visible(False)
            if self._vline_rsd:
                self._vline_rsd.set_visible(False)
            if self._annot_spec:
                self._annot_spec.set_visible(False)
            self.canvas.draw_idle()
            return

        if event.xdata is None:
            return
        px = int(round(event.xdata))

        # Find pixel count from first data line on spectrum axes
        n_pixels = None
        for ln in self._ax_spec.get_lines():
            xd = ln.get_xdata()
            if len(xd) > 1:
                n_pixels = len(ln.get_ydata())
                break

        if n_pixels is None or px < 0 or px >= n_pixels:
            return

        # Intensity of hovered / first line at pixel px
        intensity = None
        for ln in self._ax_spec.get_lines():
            yd = ln.get_ydata()
            if len(yd) > px and not ln.get_linestyle().startswith(":"):
                intensity = yd[px]
                break

        # RSD value at pixel px
        rsd_val = None
        if self._rsd_data is not None and px < len(self._rsd_data):
            rsd_val = self._rsd_data[px]

        # Move crosshairs
        if self._vline_spec:
            self._vline_spec.set_xdata([px, px])
            self._vline_spec.set_visible(True)
        if self._vline_rsd:
            self._vline_rsd.set_xdata([px, px])
            self._vline_rsd.set_visible(True)

        # Nearest wavelength tag (tagged elements only, within 5 pixels)
        nearest_tag = None
        if self._pixel_tags and self._tagged_symbols:
            merged  = self.chk_merged.isChecked()
            ccd_idx = self.ccd_combo.currentData() or 0
            best_d  = 6   # pixel threshold
            for tag in self._pixel_tags:
                if tag["symbol"] not in self._tagged_symbols:
                    continue
                tx = tag["pixel_loc"] if merged else (
                    tag["local_px"] if tag["ccd_idx"] == ccd_idx else None)
                if tx is None:
                    continue
                d = abs(tx - px)
                if d < best_d:
                    best_d      = d
                    nearest_tag = tag

        # Update annotation
        if self._annot_spec:
            lines_txt = [f"Pixel : {px}"]
            if intensity is not None:
                lines_txt.append(f"Counts: {intensity:,.1f}")
            if rsd_val is not None:
                lines_txt.append(f"RSD   : {rsd_val:.3f} %")
            if nearest_tag:
                lines_txt.append(
                    f"---\n"
                    f"{nearest_tag['symbol']}  {nearest_tag['wavelength']:.3f} nm")
            self._annot_spec.set_text("\n".join(lines_txt))
            self._annot_spec.xy = (event.xdata, event.ydata)
            xlim     = self._ax_spec.get_xlim()
            offset_x = -130 if px > (xlim[1] - xlim[0]) * 0.8 else 12
            self._annot_spec.xyann = (offset_x, 12)
            self._annot_spec.set_visible(True)

        self.canvas.draw_idle()


# ---------------------------------------------------------------------------
# Tag Element Dialog
# ---------------------------------------------------------------------------

class TagElementDialog(QDialog):
    """
    Matches the MPA 'Tag Element' dialog:
      - 'Select Base Element' dropdown (bases with pixel data)
      - Scrollable checklist of element symbols for that base
      - 'Select All' checkbox
      - OK / Cancel

    After exec_() == Accepted:
      self.result_base_id  → chosen BaseID (int)
      self.result_symbols  → set of selected EleSymbol strings
    """

    def __init__(self, current_base_id, current_symbols: set, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tag Element")
        self.setFixedWidth(300)

        self.result_base_id = current_base_id
        self.result_symbols = set(current_symbols)

        self._base_rows: list = []   # [(BaseID, BaseSymbol), ...]
        self._check_items: list = [] # list of (QCheckBox, symbol)

        layout = QVBoxLayout(self)

        # ── Base selector ──────────────────────────────────────────────
        layout.addWidget(QLabel("Select Base Element"))
        self.base_combo = QComboBox()
        self.base_combo.currentIndexChanged.connect(self._on_base_changed)
        layout.addWidget(self.base_combo)

        # ── Element checklist ──────────────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.StyledPanel)
        scroll.setMinimumHeight(240)

        self._list_widget = QWidget()
        self._list_layout = QVBoxLayout(self._list_widget)
        self._list_layout.setContentsMargins(4, 4, 4, 4)
        self._list_layout.setSpacing(2)
        scroll.setWidget(self._list_widget)
        layout.addWidget(scroll)

        # ── Select All ────────────────────────────────────────────────
        self.chk_all = QCheckBox("Select All")
        self.chk_all.stateChanged.connect(self._on_select_all)
        layout.addWidget(self.chk_all)

        # ── OK / Cancel ────────────────────────────────────────────────
        btns = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._on_ok)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        # Populate base combo
        self._load_bases()

    def _load_bases(self):
        self.base_combo.blockSignals(True)
        self.base_combo.clear()
        try:
            with DBConnection() as conn:
                self._base_rows = _DAL.get_base_list(conn)
        except Exception:
            self._base_rows = []

        sel_idx = 0
        for i, r in enumerate(self._base_rows):
            self.base_combo.addItem(f"{r['BaseSymbol']}  (ID {r['BaseID']})",
                                    r["BaseID"])
            if r["BaseID"] == self.result_base_id:
                sel_idx = i
        self.base_combo.blockSignals(False)
        self.base_combo.setCurrentIndex(sel_idx)
        self._on_base_changed()

    def _on_base_changed(self):
        base_id = self.base_combo.currentData()
        if base_id is None:
            return
        # Clear existing checkboxes
        for chk, _ in self._check_items:
            chk.setParent(None)
        self._check_items.clear()
        self.chk_all.blockSignals(True)
        self.chk_all.setChecked(False)
        self.chk_all.blockSignals(False)

        try:
            with DBConnection() as conn:
                elems = _DAL.get_distinct_elements_for_base(conn, base_id)
        except Exception:
            elems = []

        for r in elems:
            sym   = r["EleSymbol"]
            color = _argb_to_hex(r["PixelColor"] or 0)
            chk   = QCheckBox(sym)
            chk.setChecked(sym in self.result_symbols)
            chk.setStyleSheet(f"QCheckBox {{ color: {color}; font-weight: bold; }}")
            chk.stateChanged.connect(self._on_item_toggled)
            self._list_layout.addWidget(chk)
            self._check_items.append((chk, sym))

        self._list_layout.addStretch()
        self.result_base_id = base_id

    def _on_select_all(self, state):
        checked = state == Qt.Checked
        for chk, _ in self._check_items:
            chk.blockSignals(True)
            chk.setChecked(checked)
            chk.blockSignals(False)

    def _on_item_toggled(self):
        all_checked = all(chk.isChecked() for chk, _ in self._check_items)
        self.chk_all.blockSignals(True)
        self.chk_all.setChecked(all_checked)
        self.chk_all.blockSignals(False)

    def _on_ok(self):
        self.result_symbols = {sym for chk, sym in self._check_items
                               if chk.isChecked()}
        self.result_base_id = self.base_combo.currentData()
        self.accept()


# ---------------------------------------------------------------------------
# Element Line Library Dialog
# ---------------------------------------------------------------------------

class ElementLineLibraryDialog(QDialog):
    """
    Full element line library table — mirrors the MPA 'Element Line Library'
    panel.  Columns: EleSymbol | WaveLength | PixelLocation | PeakFindRange
    Filterable by base via the combo at the top.
    """

    _COLS = ["EleSymbol", "WaveLength", "PixelLocation",
             "RangeMin", "RangeMax", "PeakFindRange"]

    def __init__(self, current_base_id, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Element Line Library")
        self.resize(680, 540)

        layout = QVBoxLayout(self)

        # ── Top bar ────────────────────────────────────────────────────
        top = QHBoxLayout()
        top.addWidget(QLabel("Select Base"))
        self.base_combo = QComboBox()
        self.base_combo.setMinimumWidth(100)
        self.base_combo.currentIndexChanged.connect(self._on_base_changed)
        top.addWidget(self.base_combo)
        top.addStretch()
        layout.addLayout(top)

        # ── Table ──────────────────────────────────────────────────────
        self.table = QTableWidget(0, len(self._COLS))
        self.table.setHorizontalHeaderLabels(self._COLS)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        hdr_font = QFont()
        hdr_font.setBold(True)
        self.table.horizontalHeader().setFont(hdr_font)
        layout.addWidget(self.table)

        # ── Status + close ─────────────────────────────────────────────
        self._lbl_count = QLabel("")
        layout.addWidget(self._lbl_count)

        btns = QDialogButtonBox(QDialogButtonBox.Close)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        # Populate base combo
        self._load_bases(current_base_id)

    def _load_bases(self, select_id):
        self.base_combo.blockSignals(True)
        self.base_combo.clear()
        sel_idx = 0
        try:
            with DBConnection() as conn:
                rows = _DAL.get_base_list(conn)
            for i, r in enumerate(rows):
                self.base_combo.addItem(f"{r['BaseSymbol']}  (ID {r['BaseID']})",
                                        r["BaseID"])
                if r["BaseID"] == select_id:
                    sel_idx = i
        except Exception:
            pass
        self.base_combo.blockSignals(False)
        self.base_combo.setCurrentIndex(sel_idx)
        self._on_base_changed()

    def _on_base_changed(self):
        base_id = self.base_combo.currentData()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        if base_id is None:
            return
        try:
            with DBConnection() as conn:
                rows = _DAL.get_line_library(conn, base_id)
        except Exception:
            rows = []

        for r in rows:
            row_idx = self.table.rowCount()
            self.table.insertRow(row_idx)
            sym   = r["EleSymbol"]
            color = QColor(_argb_to_hex(r["PixelColor"] or 0))
            wl  = f"{r['WaveLength']:.3f}" if r["WaveLength"] is not None else ""
            vals = [sym,
                    wl,
                    str(r["PixelLocation"]) if r["PixelLocation"] is not None else "",
                    str(r["RangeMin"])      if r["RangeMin"]      is not None else "",
                    str(r["RangeMax"])      if r["RangeMax"]      is not None else "",
                    str(r["PeakFindRange"]) if r["PeakFindRange"] is not None else ""]
            for col, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 0:
                    item.setForeground(color)
                    f = item.font(); f.setBold(True); item.setFont(f)
                # Right-align numeric columns
                if col > 0:
                    item.setTextAlignment(
                        Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row_idx, col, item)

        self.table.setSortingEnabled(True)
        self._lbl_count.setText(
            f"{len(rows)} line(s) for base '{self.base_combo.currentText()}'  "
            f"(BaseID {base_id})")


# ---------------------------------------------------------------------------
# Base → Element → Wavelength → Pixel Map Dialog
# ---------------------------------------------------------------------------

class BaseElementMapDialog(QDialog):
    """
    Tree view of the complete mapping:
      Base (Fe, ID 46)
        Al  — Aluminium
          176.390 nm   px 2327   CCD 1  local 279   range 2325–2329
          308.220 nm   px 13588  CCD 7  local 1396  range 13586–13590
        As  — Arsenic
          189.040 nm   px 3439   ...
        ...

    Columns: Element | Wavelength (nm) | Global px | CCD | Local px | Range
    All bases and their elements loaded at open; tree is expandable/collapsible.
    """

    _COLS = ["Element / Line", "Wavelength (nm)", "Global px",
             "CCD", "Local px", "Range min", "Range max"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Base  →  Element  →  Wavelength  →  Pixel  Map")
        self.resize(820, 580)

        layout = QVBoxLayout(self)

        # ── Toolbar ───────────────────────────────────────────────────
        top = QHBoxLayout()

        btn_expand = QPushButton("Expand all")
        btn_expand.clicked.connect(lambda: self.tree.expandAll())
        top.addWidget(btn_expand)

        btn_collapse = QPushButton("Collapse all")
        btn_collapse.clicked.connect(lambda: self.tree.collapseAll())
        top.addWidget(btn_collapse)

        top.addSpacing(20)
        top.addWidget(QLabel("Filter element:"))
        self._filter_edit = QComboBox()
        self._filter_edit.setEditable(True)
        self._filter_edit.setMinimumWidth(100)
        self._filter_edit.setToolTip("Type element symbol to filter")
        self._filter_edit.lineEdit().textChanged.connect(self._apply_filter)
        top.addWidget(self._filter_edit)

        top.addStretch()
        layout.addLayout(top)

        # ── Tree ──────────────────────────────────────────────────────
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(self._COLS)
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setStretchLastSection(True)
        layout.addWidget(self.tree)

        # ── Status bar ────────────────────────────────────────────────
        self._lbl = QLabel("")
        layout.addWidget(self._lbl)

        btns = QDialogButtonBox(QDialogButtonBox.Close)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        self._all_symbols: list[str] = []
        self._build_tree()

    # ── Build ─────────────────────────────────────────────────────────

    def _build_tree(self):
        self.tree.clear()
        rows = []
        try:
            with DBConnection() as conn:
                rows = _DAL.get_base_element_map(conn)
        except Exception:
            pass

        if not rows:
            item = QTreeWidgetItem(self.tree)
            item.setText(0, "No data — setElementPixelInfo is empty")
            item.setForeground(0, QColor("#999"))
            self._lbl.setText("setElementPixelInfo has no rows yet.")
            return

        from collections import defaultdict, OrderedDict

        # Group: base_id → { elem_sym → [row, ...] }
        bases: dict = OrderedDict()
        for r in rows:
            bid  = r["BaseID"]
            sym  = r["EleSymbol"]
            if bid not in bases:
                bases[bid] = {"symbol": r["BaseSymbol"], "elements": OrderedDict()}
            elems = bases[bid]["elements"]
            if sym not in elems:
                elems[sym] = {"color": _argb_to_hex(r["PixelColor"] or 0),
                              "lines": []}
            elems[sym]["lines"].append(r)

        total_lines = 0
        sym_set: set = set()

        bold = QFont(); bold.setBold(True)

        for bid, bdata in bases.items():
            # ── Base node ─────────────────────────────────────────────
            base_node = QTreeWidgetItem(self.tree)
            base_node.setText(0, f"{bdata['symbol']}   (BaseID {bid})")
            base_node.setFont(0, bold)
            for col in range(len(self._COLS)):
                base_node.setBackground(col, QColor("#d8e4f0"))
            base_node.setExpanded(True)

            for sym, edata in bdata["elements"].items():
                sym_set.add(sym)
                color = QColor(edata["color"])

                # ── Element node ──────────────────────────────────────
                elem_node = QTreeWidgetItem(base_node)
                elem_node.setText(0, sym)
                elem_node.setForeground(0, color)
                f2 = QFont(); f2.setBold(True); f2.setPointSize(
                    elem_node.font(0).pointSize() + 1)
                elem_node.setFont(0, f2)
                elem_node.setText(1, f"{len(edata['lines'])} line(s)")
                for col in range(len(self._COLS)):
                    elem_node.setBackground(col, QColor("#f4f8ff"))
                elem_node.setExpanded(True)

                for r in edata["lines"]:
                    px    = r["PixelLocation"]
                    cidx  = px // _PIXELS_PER_CCD
                    lpx   = px % _PIXELS_PER_CCD

                    # ── Wavelength / pixel leaf ────────────────────────
                    line_node = QTreeWidgetItem(elem_node)
                    line_node.setForeground(0, color)
                    line_node.setText(0, f"{r['WaveLength']:.3f}")
                    line_node.setText(1, f"{r['WaveLength']:.3f}")
                    line_node.setText(2, str(px))
                    line_node.setText(3, f"CCD {cidx + 1}")
                    line_node.setText(4, str(lpx))
                    line_node.setText(5, str(r["RangeMin"]))
                    line_node.setText(6, str(r["RangeMax"]))
                    for col in range(1, len(self._COLS)):
                        line_node.setTextAlignment(
                            col, Qt.AlignRight | Qt.AlignVCenter)
                    total_lines += 1

        # Populate filter combo
        self._all_symbols = sorted(sym_set)
        self._filter_edit.blockSignals(True)
        self._filter_edit.clear()
        self._filter_edit.addItem("")          # blank = show all
        for s in self._all_symbols:
            self._filter_edit.addItem(s)
        self._filter_edit.blockSignals(False)

        for i in range(len(self._COLS)):
            self.tree.resizeColumnToContents(i)

        n_bases = len(bases)
        n_elems = len(sym_set)
        self._lbl.setText(
            f"{n_bases} base(s)   {n_elems} element(s)   {total_lines} wavelength lines")

    # ── Filter ────────────────────────────────────────────────────────

    def _apply_filter(self, text: str):
        """Show/hide leaf rows whose element symbol matches the filter text."""
        text = text.strip().upper()
        root = self.tree.invisibleRootItem()

        for bi in range(root.childCount()):          # base nodes
            base_node = root.child(bi)
            base_vis  = False

            for ei in range(base_node.childCount()):  # element nodes
                elem_node = base_node.child(ei)
                sym_match = (not text or
                             elem_node.text(0).upper().startswith(text))
                elem_node.setHidden(not sym_match)
                if sym_match:
                    base_vis = True
                    elem_node.setExpanded(bool(text))

            base_node.setHidden(not base_vis)
            if base_vis:
                base_node.setExpanded(True)


# ---------------------------------------------------------------------------
# Peak Profile Dialog
# ---------------------------------------------------------------------------

class PeakProfileDialog(QDialog):
    """
    Grid of zoomed spectrum profiles — one subplot per tagged peak.

    For each tag the X range is RangeMin..RangeMax (± a small padding).
    All loaded files (cross-sample mode) or all sparks of the active file
    (within-file mode) are overlaid so the peak shape variation is visible.

    Indicators per subplot:
      • Shaded band  → integration window (RangeMin – RangeMax)
      • Dashed line  → nominal peak pixel
      • Solid markers on the peak → per-series maximum within the window
    """

    _N_COLS = 3          # subplots per row
    _PAD_PX = 10         # extra pixels shown outside the integration window

    def __init__(self, tags: list, files_dict: dict,
                 ccd_idx: int, spark_idx: int,
                 merged: bool, cross_mode: bool,
                 active_key: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Peak Profiles")
        self.resize(1150, 780)

        self._tags       = tags
        self._files      = files_dict
        self._ccd_idx    = ccd_idx
        self._spark_idx  = spark_idx
        self._merged     = merged
        self._cross_mode = cross_mode
        self._active_key = active_key

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        # ── Controls bar ──────────────────────────────────────────────
        ctrl = QHBoxLayout()

        # CCD selector — populated from loaded files
        ctrl.addWidget(QLabel("CCD:"))
        self._ccd_combo = QComboBox()
        self._ccd_combo.setMinimumWidth(90)
        self._populate_ccd_combo()
        self._ccd_combo.currentIndexChanged.connect(self._on_ccd_changed)
        ctrl.addWidget(self._ccd_combo)

        ctrl.addSpacing(16)
        ctrl.addWidget(QLabel("Padding (px):"))
        self._pad_spin = QComboBox()
        for v in (5, 10, 20, 40, 80):
            self._pad_spin.addItem(str(v), v)
        self._pad_spin.setCurrentIndex(1)   # default 10
        self._pad_spin.currentIndexChanged.connect(self._rebuild)
        ctrl.addWidget(self._pad_spin)

        ctrl.addSpacing(16)
        ctrl.addWidget(QLabel("Cols:"))
        self._cols_combo = QComboBox()
        for v in (1, 2, 3, 4):
            self._cols_combo.addItem(str(v), v)
        self._cols_combo.setCurrentIndex(2)  # default 3
        self._cols_combo.currentIndexChanged.connect(self._rebuild)
        ctrl.addWidget(self._cols_combo)

        ctrl.addSpacing(16)
        self._chk_mean = QCheckBox("Show mean")
        self._chk_mean.setChecked(True)
        self._chk_mean.stateChanged.connect(self._rebuild)
        ctrl.addWidget(self._chk_mean)

        ctrl.addSpacing(8)
        self._chk_rsd = QCheckBox("Show RSD bar")
        self._chk_rsd.setChecked(True)
        self._chk_rsd.stateChanged.connect(self._rebuild)
        ctrl.addWidget(self._chk_rsd)

        ctrl.addStretch()
        self._lbl_info = QLabel("")
        self._lbl_info.setStyleSheet("color:#555; font-size:11px;")
        ctrl.addWidget(self._lbl_info)
        layout.addLayout(ctrl)

        # ── Scrollable matplotlib canvas ───────────────────────────────
        if _MPL_OK:
            self.figure  = Figure()
            self.canvas  = FigureCanvas(self.figure)
            self.canvas.setSizePolicy(
                QSizePolicy.Expanding, QSizePolicy.Expanding)
            scroll = QScrollArea()
            scroll.setWidget(self.canvas)
            scroll.setWidgetResizable(False)   # canvas sets its own size
            layout.addWidget(scroll)
        else:
            layout.addWidget(QLabel("matplotlib not available"))
            self.figure = self.canvas = None

        btns = QDialogButtonBox(QDialogButtonBox.Close)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        self._rebuild()

    def _populate_ccd_combo(self):
        """Fill CCD dropdown from loaded files; pre-select _ccd_idx."""
        self._ccd_combo.blockSignals(True)
        self._ccd_combo.clear()
        n_ccd = 1
        if self._files:
            _, (__, sdx) = next(iter(self._files.items()))
            n_ccd = sdx.spark_info.no_of_ccd
        for i in range(n_ccd):
            self._ccd_combo.addItem(f"CCD {i + 1}", i)
        idx = min(self._ccd_idx, self._ccd_combo.count() - 1)
        self._ccd_combo.setCurrentIndex(idx)
        self._ccd_combo.blockSignals(False)

    def _on_ccd_changed(self):
        self._ccd_idx = self._ccd_combo.currentData() or 0
        self._rebuild()

    # ── Build / rebuild the figure ────────────────────────────────────

    def _rebuild(self):
        if not _MPL_OK or self.figure is None:
            return

        pad       = self._pad_spin.currentData() or self._PAD_PX
        show_mean = self._chk_mean.isChecked()
        show_rsd  = self._chk_rsd.isChecked()
        n_cols    = self._cols_combo.currentData() or self._N_COLS

        # Show only tags whose pixel lives on the selected CCD
        # (in merged mode all tags are visible regardless)
        if self._merged:
            tags = self._tags
        else:
            tags = [t for t in self._tags if t["ccd_idx"] == self._ccd_idx]

        n = len(tags)
        if n == 0:
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5,
                    f"No tagged peaks on CCD {self._ccd_idx + 1}",
                    ha="center", va="center",
                    transform=ax.transAxes,
                    fontsize=12, color="#888")
            ax.axis("off")
            self.canvas.draw()
            self._lbl_info.setText(
                f"0 peak(s) on CCD {self._ccd_idx + 1}")
            return

        n_cols = min(n_cols, n)
        n_rows = (n + n_cols - 1) // n_cols

        self.figure.clear()
        # Each subplot: 3.6" wide × 3.2" tall for readability
        col_w = 3.6
        row_h = 3.2
        fig_w = n_cols * col_w
        fig_h = max(row_h, n_rows * row_h + 0.4)
        self.figure.set_size_inches(fig_w, fig_h)
        # Make canvas large enough so scroll area shows full resolution
        dpi = int(self.figure.get_dpi())
        self.canvas.resize(int(fig_w * dpi), int(fig_h * dpi))

        # Gather all spectra once
        spectra_list = self._collect_spectra()

        for i, tag in enumerate(tags):
            ax = self.figure.add_subplot(n_rows, n_cols, i + 1)
            self._draw_profile(ax, tag, spectra_list, pad,
                               show_mean, show_rsd)

        self.figure.tight_layout(pad=1.2, h_pad=1.8, w_pad=1.2)
        self.canvas.draw()
        total = len(self._tags)
        ccd_label = "Merged" if self._merged else f"CCD {self._ccd_idx + 1}"
        self._lbl_info.setText(
            f"{n} peak(s) on {ccd_label}"
            + (f"  /  {total} total" if not self._merged and n < total else "")
            + f"   |   "
            f"{'Cross-sample' if self._cross_mode else 'Within-file'} mode")

    # ── Spectrum collection ───────────────────────────────────────────

    def _collect_spectra(self) -> list[tuple[str, np.ndarray]]:
        """
        Returns list of (label, 1D-array) for the current mode:
          - cross_mode: spark_idx from each file
          - within-file: all sparks of the active file (or selected spark)
        """
        result = []
        if self._cross_mode:
            for key, (path, sdx) in self._files.items():
                si   = sdx.spark_info
                cidx = min(self._ccd_idx, si.no_of_ccd - 1)
                sidx = min(self._spark_idx, si.no_of_spectra - 1)
                if self._merged:
                    arr = sdx.mean_spectrum_all_ccds(sidx)
                else:
                    arr = sdx.mean_spectrum(sidx, cidx)
                result.append((key, arr))
        else:
            if self._active_key not in self._files:
                return result
            path, sdx = self._files[self._active_key]
            si        = sdx.spark_info
            cidx      = min(self._ccd_idx, si.no_of_ccd - 1)
            n         = si.no_of_spectra
            indices   = (list(range(n)) if self._spark_idx == -1
                         else [min(self._spark_idx, n - 1)])
            for i in indices:
                if self._merged:
                    arr = sdx.mean_spectrum_all_ccds(i)
                else:
                    arr = sdx.mean_spectrum(i, cidx)
                result.append((f"Spark {i + 1}", arr))
        return result

    # ── Peak boundary detection — state machine ───────────────────────

    @staticmethod
    def _find_peak_boundaries(arr: np.ndarray,
                              full_lo: int, full_hi: int,
                              pk_off: int):
        """
        Find start, end and FWHM of the peak whose apex is at *pk_off*.

        Algorithm — pixel-by-pixel state machine
        -----------------------------------------
        States: IDLE → RISING → FALLING

        IDLE    : curr > prev  → RISING  (mark start, apex = curr pixel)
        RISING  : curr > prev  → update apex (stay RISING)
                  curr == prev → stay RISING
                  curr < prev  → FALLING
        FALLING : curr > prev  → END = prev pixel (valley bottom),
                                  save peak, restart RISING from valley
                  curr <= prev → stay FALLING

        End-of-array while RISING or FALLING → close peak at last pixel.

        All detected peaks are collected; the one whose apex is closest
        to *pk_off* (the argmax inside the DB integration window) is
        selected.  This correctly handles:
          • Simple isolated peaks
          • Peak with satellite uptick after the fall (end = valley before
            the uptick, not the uptick itself)
          • Peak sitting between two taller crests (separate peaks, pick
            the one matching the tagged pixel)

        FWHM uses scipy.signal.peak_widths(rel_height=0.5) when available,
        otherwise falls back to sub-pixel linear interpolation.

        Returns dict with keys:
            peak_px, peak_val, start_px, end_px,
            fwhm_l, fwhm_r, fwhm, half_max, baseline
        or None if the segment is too small or the peak is flat.
        """
        seg = arr[full_lo:full_hi]
        n   = len(seg)
        if n < 5 or not (0 <= pk_off < n):
            return None

        # ── State machine: collect all peaks ──────────────────────────
        peaks     = []          # each entry: [start_off, apex_off, end_off]
        state     = "IDLE"
        start_off = 0
        apex_off  = 0

        for i in range(1, n):
            curr = seg[i]
            prev = seg[i - 1]

            if state == "IDLE":
                if curr > prev:
                    state     = "RISING"
                    start_off = i - 1
                    apex_off  = i

            elif state == "RISING":
                if curr > prev:
                    apex_off = i        # still climbing — update apex
                elif curr < prev:
                    state = "FALLING"
                # curr == prev → stay RISING (plateau on the way up)

            elif state == "FALLING":
                if curr > prev:
                    # prev pixel was the valley bottom → peak END
                    peaks.append([start_off, apex_off, i - 1])
                    # Valley is also the start of the next rising peak
                    state     = "RISING"
                    start_off = i - 1
                    apex_off  = i
                # curr <= prev → stay FALLING

        # Close any peak still open when we reach the right edge
        if state in ("RISING", "FALLING"):
            peaks.append([start_off, apex_off, n - 1])

        if not peaks:
            return None

        # ── Select the peak whose apex is closest to pk_off ───────────
        best    = min(peaks, key=lambda p: abs(p[1] - pk_off))
        s, a, e = best

        pk_val   = float(seg[a])
        baseline = float(min(seg[s], seg[e]))
        net_h    = pk_val - baseline
        if net_h <= 0:
            return None

        start_px = full_lo + s
        end_px   = full_lo + e
        half_max = baseline + net_h * 0.5

        # ── FWHM ──────────────────────────────────────────────────────
        fwhm_l = float(start_px)
        fwhm_r = float(end_px)
        fwhm   = 0.0
        try:
            from scipy.signal import peak_widths
            _, h50, l50, r50 = peak_widths(seg, [a], rel_height=0.5)
            half_max = float(h50[0])
            fwhm_l   = full_lo + float(l50[0])
            fwhm_r   = full_lo + float(r50[0])
            fwhm     = max(0.0, fwhm_r - fwhm_l)
        except Exception:
            # Sub-pixel linear interpolation between peak feet
            for i in range(a, s, -1):
                if 0 < i < n and seg[i - 1] <= half_max <= seg[i]:
                    dy     = seg[i] - seg[i - 1]
                    fwhm_l = full_lo + (i - 1) + (
                        (half_max - seg[i - 1]) / dy if dy else 0.0)
                    break
            for i in range(a, e):
                if i + 1 < n and seg[i] >= half_max >= seg[i + 1]:
                    dy     = seg[i] - seg[i + 1]
                    fwhm_r = full_lo + i + (
                        (seg[i] - half_max) / dy if dy else 0.0)
                    break
            fwhm = max(0.0, fwhm_r - fwhm_l)

        return dict(peak_px  = full_lo + a,
                    peak_val = pk_val,
                    start_px = start_px,
                    end_px   = end_px,
                    fwhm_l   = fwhm_l,
                    fwhm_r   = fwhm_r,
                    fwhm     = fwhm,
                    half_max = half_max,
                    baseline = baseline)

    # ── Single profile subplot ─────────────────────────────────────────

    def _draw_profile(self, ax, tag: dict, spectra_list: list,
                      pad: int, show_mean: bool, show_rsd: bool):
        """Draw the zoomed peak profile for *tag* on *ax*."""

        # Pixel coordinates — caller guarantees tag is on the current CCD
        if self._merged:
            px    = tag["pixel_loc"]
            r_min = tag["range_min"]
            r_max = tag["range_max"]
        else:
            px    = tag["local_px"]
            r_min = tag["range_min"] % _PIXELS_PER_CCD
            r_max = tag["range_max"] % _PIXELS_PER_CCD

        color = tag["color"]
        x0    = max(0, r_min - pad)
        x1    = r_max + pad

        all_y: list[np.ndarray] = []

        # ── Plot each spectrum as a step curve ────────────────────────
        for idx, (label, arr) in enumerate(spectra_list):
            hi = min(x1 + 1, len(arr))
            lo = min(x0, hi)
            xd = np.arange(lo, hi)
            yd = arr[lo:hi]
            if len(xd) == 0:
                continue
            c = _COLORS[idx % len(_COLORS)]
            ax.step(xd, yd, where="mid", linewidth=1.0, color=c,
                    alpha=0.70,
                    label=label if len(spectra_list) <= 8 else None)
            all_y.append((lo, yd))   # keep lo offset with data

            # ▼ marker on each series' peak within integration window
            win_lo = max(lo, r_min)
            win_hi = min(hi, r_max + 1)
            if win_hi > win_lo:
                seg    = arr[win_lo:win_hi]
                pk_off = int(np.argmax(seg))
                pk_x   = win_lo + pk_off
                pk_y   = float(seg[pk_off])
                ax.plot(pk_x, pk_y, "v", color=c,
                        markersize=5, markeredgewidth=0.6,
                        markeredgecolor="white", zorder=5)

        # ── Build aligned mean array ───────────────────────────────────
        mean_arr = None
        if len(all_y) >= 2:
            # All slices should share the same lo=x0; trim to common length
            arrays   = [yd for _, yd in all_y]
            min_len  = min(len(a) for a in arrays)
            mean_arr = np.stack([a[:min_len] for a in arrays]).mean(axis=0)
            if show_mean:
                mean_x = np.arange(x0, x0 + min_len)
                ax.step(mean_x, mean_arr, where="mid",
                        linewidth=1.8, color="#111",
                        linestyle="--", alpha=0.9,
                        label="Mean", zorder=4)
        elif len(all_y) == 1:
            mean_arr = all_y[0][1]

        # ── Peak boundary detection on mean (or single) spectrum ──────
        _peak_title = None
        if mean_arr is not None:
            # Step 1: find peak argmax STRICTLY inside the DB integration
            #         window so a taller neighbouring crest is never chosen.
            int_lo_rel = max(0,              max(x0, r_min)              - x0)
            int_hi_rel = min(len(mean_arr),  min(x0 + len(mean_arr),
                                                 r_max + 1)              - x0)
            if int_hi_rel > int_lo_rel:
                pk_off = int_lo_rel + int(
                    np.argmax(mean_arr[int_lo_rel:int_hi_rel]))
            else:
                pk_off = int(np.argmax(mean_arr))

            # Step 2: boundary search over the FULL padded window
            #         so valley-finding has context outside the band.
            info = self._find_peak_boundaries(
                mean_arr, 0, len(mean_arr), pk_off)

            if info is not None:
                start_px = x0 + info["start_px"]
                end_px   = x0 + info["end_px"]
                peak_px  = x0 + info["peak_px"]
                fwhm_l   = x0 + info["fwhm_l"]
                fwhm_r   = x0 + info["fwhm_r"]
                fwhm     = info["fwhm"]
                half_max = info["half_max"]
                baseline = info["baseline"]

                ylim = ax.get_ylim()
                yspan = ylim[1] - ylim[0]
                gap   = yspan * 0.07

                # ── Baseline reference line ───────────────────────────
                ax.hlines(baseline, x0, x1,
                          colors="#aaa", linewidths=0.7,
                          linestyles="dashed", zorder=2, alpha=0.6)

                # ── Half-max dotted line (FWHM level) ─────────────────
                ax.hlines(half_max, fwhm_l, fwhm_r,
                          colors="#555", linewidths=1.2,
                          linestyles="dotted", zorder=6)

                # ── Start peak — left foot (green) ────────────────────
                ax.axvline(start_px, color="#27ae60",
                           linewidth=1.4, linestyle="-.", zorder=6)
                ax.text(start_px - (x1 - x0) * 0.01,
                        ylim[0] + yspan * 0.92,
                        f"S\n{start_px}",
                        fontsize=7.5, color="#27ae60",
                        va="top", ha="right", zorder=8,
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15",
                                  fc="white", ec="#27ae60",
                                  linewidth=0.7, alpha=0.9))

                # ── End peak — right foot (red) ───────────────────────
                ax.axvline(end_px, color="#c0392b",
                           linewidth=1.4, linestyle="-.", zorder=6)
                ax.text(end_px + (x1 - x0) * 0.01,
                        ylim[0] + yspan * 0.92,
                        f"E\n{end_px}",
                        fontsize=7.5, color="#c0392b",
                        va="top", ha="left", zorder=8,
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15",
                                  fc="white", ec="#c0392b",
                                  linewidth=0.7, alpha=0.9))

                # ── FWHM <-> arrow at half-max level ──────────────────
                arr_y = half_max - gap * 0.5
                ax.annotate(
                    "", xy=(fwhm_r, arr_y), xytext=(fwhm_l, arr_y),
                    arrowprops=dict(arrowstyle="<->", color="#444",
                                   lw=1.2, mutation_scale=9),
                    zorder=7)
                ax.text((fwhm_l + fwhm_r) / 2.0,
                        arr_y - gap * 0.2,
                        f"FWHM  {fwhm:.2f} px",
                        fontsize=8.5, ha="center", va="top",
                        color="#222", fontweight="bold", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.25",
                                  fc="white", ec="#999",
                                  linewidth=0.7, alpha=0.92))

                # ── Peak width annotation (S→E) in title area ─────────
                width_px = end_px - start_px
                _peak_title = (
                    f"{tag['symbol']}  {tag['wavelength']:.3f} nm   (px {px})\n"
                    f"S={start_px}  E={end_px}  W={width_px} px  "
                    f"FWHM={fwhm:.2f} px")
            else:
                _peak_title = None
        else:
            _peak_title = None

        # ── RSD bar (thin strip at plot bottom) ───────────────────────
        if show_rsd and len(all_y) >= 2:
            arrays  = [yd for _, yd in all_y]
            min_len = min(len(a) for a in arrays)
            stack   = np.stack([a[:min_len] for a in arrays])
            mean_v  = stack.mean(axis=0)
            std_v   = stack.std(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                rsd_v = np.where(mean_v > 0, std_v / mean_v * 100, 0.0)
            rsd_x    = np.arange(x0, x0 + min_len)
            ylim     = ax.get_ylim()
            bar_h    = (ylim[1] - ylim[0]) * 0.035
            y_bot    = ylim[0]
            norm_rsd = np.clip(rsd_v / 20.0, 0, 1)
            ax.fill_between(rsd_x, y_bot, y_bot + norm_rsd * bar_h,
                            color="#e55", alpha=0.55,
                            zorder=3, linewidth=0)

        # ── Integration window + nominal peak position ─────────────────
        ax.axvspan(r_min, r_max, alpha=0.10, color=color,
                   zorder=1, linewidth=0)
        ax.axvline(px, color=color, linewidth=1.1,
                   linestyle="--", alpha=0.85, zorder=2)

        # ── Axes formatting ────────────────────────────────────────────
        ax.set_xlim(x0, x1)
        ax.yaxis.get_major_formatter().set_scientific(False)
        ax.yaxis.set_tick_params(labelsize=7)
        ax.xaxis.set_tick_params(labelsize=7)
        ax.set_xlabel("Pixel", fontsize=7)
        ax.set_ylabel("Counts", fontsize=7)
        ax.set_title(
            _peak_title if _peak_title else
            f"{tag['symbol']}  {tag['wavelength']:.3f} nm   (px {px})",
            fontsize=8 if _peak_title else 9,
            color=color, fontweight="bold", pad=3)
        ax.grid(True, alpha=0.25, linewidth=0.5)

        if 1 < len(spectra_list) <= 8:
            ax.legend(fontsize=6, loc="upper right",
                      handlelength=1.2, borderpad=0.4,
                      labelspacing=0.2)
