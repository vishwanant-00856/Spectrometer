"""
gui/curve_panel.py — Calibration curve viewer.

Layout
------
Top:    Base ▸ Matrix  |  Total Lines: N
Table:  Element | λ | Ref λ | Spark | Curve Type | Low Conc | High Conc |
        Eqn Type | Coeff-A | Coeff-B | Coeff-C | Coeff-D | Interference
Bottom: Matplotlib plot (shown when a row is clicked)
"""

import json
import numpy as np

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QComboBox, QLabel, QPushButton, QSizePolicy,
    QFrame, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QColor

try:
    import matplotlib
    matplotlib.use("Qt5Agg")
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    _MPL_OK = True
except ImportError:
    _MPL_OK = False

from db.connection import DBConnection
from db.dal import CalibrationDAL

# ── Table column definitions ────────────────────────────────────────────────
_COLS = [
    ("Element",     60),
    ("λ (nm)",      72),
    ("Ref λ (nm)",  72),
    ("Spark",       48),
    ("Curve Type",  80),
    ("Low Conc",    72),
    ("High Conc",   72),
    ("Low CR",      68),
    ("High CR",     68),
    ("Eqn Type",    72),
    ("Coeff-A",     100),
    ("Coeff-B",     100),
    ("Coeff-C",     100),
    ("Coeff-D",     100),
    ("Interference", 260),
]

_EQN_TYPE = {0: "Default", 1: "Linear", 2: "Quadratic", 3: "Cubic"}
_CURVE_TYPE = {0: "Default", 1: "IR Vs Conc", 2: "IR Vs Conc", 3: "IR Vs CR"}


class CurvePanel(QWidget):

    def __init__(self, dal: CalibrationDAL, parent=None):
        super().__init__(parent)
        self.dal = dal
        self._matrix_id = -1
        self._base_id   = -1
        self._rows_data  = []   # raw row dicts for plot
        self._all_matrices = []
        self._matrix_base_map = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # ── Controls row ──────────────────────────────────────────────────
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)

        ctrl.addWidget(_bold_label("Base:"))
        self._base_combo = QComboBox()
        self._base_combo.setMinimumWidth(80)
        self._base_combo.currentIndexChanged.connect(self._on_base_changed)
        ctrl.addWidget(self._base_combo)

        _sep(ctrl)

        ctrl.addWidget(_bold_label("Matrix:"))
        self._matrix_combo = QComboBox()
        self._matrix_combo.setMinimumWidth(160)
        self._matrix_combo.currentIndexChanged.connect(self._on_matrix_changed)
        ctrl.addWidget(self._matrix_combo)

        ctrl.addSpacing(16)
        self._info_label = QLabel("")
        self._info_label.setStyleSheet("color:#555;")
        ctrl.addWidget(self._info_label)
        ctrl.addStretch()

        layout.addLayout(ctrl)

        # ── Splitter: table on top, plot on bottom ────────────────────────
        splitter = QSplitter(Qt.Vertical)
        splitter.setHandleWidth(5)

        # ── Curve table ───────────────────────────────────────────────────
        self._table = QTableWidget()
        self._table.setColumnCount(len(_COLS))
        self._table.setHorizontalHeaderLabels([c[0] for c in _COLS])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for i, (_, w) in enumerate(_COLS):
            self._table.setColumnWidth(i, w)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.verticalHeader().setDefaultSectionSize(22)
        self._table.verticalHeader().hide()
        self._table.setStyleSheet(
            "QTableWidget { font-size: 11px; }"
            "QHeaderView::section { background:#e8e8e8; font-weight:bold; "
            "  padding:3px; border:1px solid #ccc; }"
        )
        self._table.currentItemChanged.connect(
            lambda cur, _prev: self._on_row_selected(cur.row() if cur else -1))
        splitter.addWidget(self._table)

        # ── Plot canvas ───────────────────────────────────────────────────
        if _MPL_OK:
            self.figure = Figure(figsize=(8, 3), tight_layout=True)
            self.canvas = FigureCanvas(self.figure)
            self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            splitter.addWidget(self.canvas)
        else:
            splitter.addWidget(QLabel("matplotlib not installed"))
            self.figure = None
            self.canvas = None

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        # Build lookup maps then load
        self._build_base_matrix_map()
        self._load_base_combo()

    # ── Public API ────────────────────────────────────────────────────────

    def load_matrix(self, matrix_id: int):
        for mid, mname, m_baseid in self._all_matrices:
            if mid == matrix_id:
                real_base = self._resolve_base_id(m_baseid)
                for i in range(self._base_combo.count()):
                    if self._base_combo.itemData(i) == real_base:
                        if self._base_combo.currentIndex() != i:
                            self._base_combo.setCurrentIndex(i)
                        break
                for i in range(self._matrix_combo.count()):
                    if self._matrix_combo.itemData(i) == matrix_id:
                        self._matrix_combo.setCurrentIndex(i)
                        break
                return

    # ── Base↔Matrix map ───────────────────────────────────────────────────

    def _build_base_matrix_map(self):
        with DBConnection() as conn:
            bases = {b["BaseID"]: b["BaseSymbol"]
                     for b in self.dal.get_base_list(conn)}
            sym_to_id = {sym.upper(): bid for bid, sym in bases.items()}
            matrices = conn.execute(
                "SELECT MatrixId, MatrixName, BaseID FROM setMatrixInfo ORDER BY MatrixName"
            ).fetchall()
            orphan_ids = {m["BaseID"] for m in matrices if m["BaseID"] not in bases}
            hint_map = {}
            for ob in orphan_ids:
                row = conn.execute(
                    "SELECT sm.SampleName FROM calSampleMaster sm "
                    "JOIN setMatrixInfo m ON m.MatrixId = sm.MatrixId "
                    "WHERE m.BaseID = ? LIMIT 1", (ob,)
                ).fetchone()
                if row and row["SampleName"]:
                    up = row["SampleName"].upper()
                    for sym_u, bid in sym_to_id.items():
                        if f"_{sym_u}_" in up:
                            hint_map[ob] = bid
                            break

        self._all_matrices = [(m["MatrixId"], m["MatrixName"], m["BaseID"]) for m in matrices]
        self._matrix_base_map = {}
        for m in matrices:
            orig = m["BaseID"]
            if orig in bases:
                self._matrix_base_map[orig] = orig
            elif orig in hint_map:
                self._matrix_base_map[orig] = hint_map[orig]
            elif orig not in self._matrix_base_map:
                self._matrix_base_map[orig] = next(iter(bases), -1)

    def _resolve_base_id(self, matrix_base_id):
        return self._matrix_base_map.get(matrix_base_id, matrix_base_id)

    # ── Loaders ───────────────────────────────────────────────────────────

    def _load_base_combo(self):
        self._base_combo.blockSignals(True)
        self._base_combo.clear()
        with DBConnection() as conn:
            bases = self.dal.get_base_list(conn)
        for b in bases:
            self._base_combo.addItem(b["BaseSymbol"], b["BaseID"])
        self._base_combo.setCurrentIndex(0)
        self._base_combo.blockSignals(False)
        if self._base_combo.count():
            self._on_base_changed(0)

    def _load_matrix_combo(self, select_matrix_id=-1):
        self._matrix_combo.blockSignals(True)
        self._matrix_combo.clear()
        seen = set()
        target_idx = 0
        idx = 0
        for mid, mname, m_baseid in self._all_matrices:
            if self._resolve_base_id(m_baseid) != self._base_id:
                continue
            if mname in seen:
                continue
            seen.add(mname)
            self._matrix_combo.addItem(mname, mid)
            if mid == select_matrix_id:
                target_idx = idx
            idx += 1
        self._matrix_combo.setCurrentIndex(target_idx)
        self._matrix_combo.blockSignals(False)
        self._on_matrix_changed(target_idx)

    # ── Slots ─────────────────────────────────────────────────────────────

    def _on_base_changed(self, _idx):
        v = self._base_combo.currentData()
        self._base_id = v if v is not None else -1
        self._load_matrix_combo()

    def _on_matrix_changed(self, _idx):
        v = self._matrix_combo.currentData()
        self._matrix_id = v if v is not None else -1
        self._load_curve_table()

    def _on_row_selected(self, row):
        if 0 <= row < len(self._rows_data):
            self._plot_row(self._rows_data[row])

    # ── Table load ────────────────────────────────────────────────────────

    def _load_curve_table(self):
        self._table.setRowCount(0)
        self._rows_data = []
        self._clear_plot()

        if self._matrix_id < 0:
            self._info_label.setText("")
            return

        with DBConnection() as conn:
            rows = conn.execute("""
                SELECT
                    c.CurveID,
                    e.EleSymbol,
                    ep.WaveLength      AS elem_wl,
                    rep.WaveLength     AS ref_wl,
                    c.SparkNo,
                    c.CurveType,
                    c.ConcLow,
                    c.ConcHigh,
                    c.ConcLowCR,
                    c.ConcHighCR,
                    c.EqnType,
                    c.EqnCoef,
                    c.Interference,
                    c.ElementPixelID,
                    c.RefElementPixelID
                FROM  calCurveEquation c
                JOIN  setElementPixelInfo ep  ON ep.ElementPixelID  = c.ElementPixelID
                JOIN  setElementInfo e        ON e.ElementID        = ep.ElementID
                LEFT JOIN setElementPixelInfo rep ON rep.ElementPixelID = c.RefElementPixelID
                WHERE c.MatrixId = ?
                ORDER BY e.EleSymbol, ep.WaveLength
            """, (self._matrix_id,)).fetchall()

        if not rows:
            self._info_label.setText(
                f"  No calibration curves for this matrix yet.")
            return

        self._info_label.setText(
            f"  Base: {self._base_combo.currentText()}  │  "
            f"Matrix: {self._matrix_combo.currentText()}  │  "
            f"Total Lines: {len(rows)}"
        )

        self._table.setRowCount(len(rows))
        alt_colors = [QColor("#ffffff"), QColor("#f5f5f5")]

        for ri, r in enumerate(rows):
            row_dict = dict(r)
            self._rows_data.append(row_dict)

            coef = _parse_coef(r["EqnCoef"])   # list of floats
            # Pad/truncate to 4 coefficients: [A, B, C, D]
            coef4 = (coef + [0.0, 0.0, 0.0, 0.0])[:4]

            elem_wl  = r["elem_wl"]  or 0.0
            ref_wl   = r["ref_wl"]   or 0.0
            curve_ty = _CURVE_TYPE.get(r["CurveType"], str(r["CurveType"]))
            eqn_ty   = _EQN_TYPE.get(r["EqnType"],   str(r["EqnType"]))

            vals = [
                r["EleSymbol"],
                f"{elem_wl:.3f}" if elem_wl else "",
                f"{ref_wl:.3f}"  if ref_wl  else "",
                str(r["SparkNo"]) if r["SparkNo"] is not None else "",
                curve_ty,
                _fmt_conc(r["ConcLow"]),
                _fmt_conc(r["ConcHigh"]),
                _fmt_conc(r["ConcLowCR"]),
                _fmt_conc(r["ConcHighCR"]),
                eqn_ty,
                _fmt_coef(coef4[0]),
                _fmt_coef(coef4[1]),
                _fmt_coef(coef4[2]),
                _fmt_coef(coef4[3]),
                r["Interference"] or "",
            ]

            bg = alt_colors[ri % 2]
            for ci, val in enumerate(vals):
                item = QTableWidgetItem(str(val))
                item.setBackground(bg)
                if ci in (10, 11, 12, 13):          # coefficient columns → right-align
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                elif ci in (1, 2, 5, 6, 7, 8):     # numeric columns → right-align
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self._table.setItem(ri, ci, item)

        # Auto-select first row
        self._table.selectRow(0)

    # ── Plot ──────────────────────────────────────────────────────────────

    def _clear_plot(self):
        if not _MPL_OK or self.figure is None:
            return
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_axis_off()
        self.canvas.draw()

    def _plot_row(self, row: dict):
        if not _MPL_OK or self.figure is None:
            return
        self.figure.clear()
        ax = self.figure.add_subplot(111)

        coef = _parse_coef(row["EqnCoef"])
        if not coef:
            ax.set_axis_off()
            self.canvas.draw()
            return

        curve_id = row.get("CurveID") or -1

        # ── Load data points from calCurveDetails ─────────────────────
        included_pts = []   # (ConcRatio, IR) with SampleSelection=1
        excluded_pts = []   # (ConcRatio, IR) with SampleSelection=0
        if curve_id > 0:
            try:
                with DBConnection() as conn:
                    detail_rows = conn.execute(
                        "SELECT SampleSelection, IR, ConcRatio "
                        "FROM calCurveDetails WHERE CurveID = ?",
                        (curve_id,)
                    ).fetchall()
                for dr in detail_rows:
                    ir_val = dr["IR"]
                    cr_val = dr["ConcRatio"]
                    if ir_val is None or cr_val is None:
                        continue
                    if dr["SampleSelection"] == 1:
                        included_pts.append((cr_val, ir_val))
                    else:
                        excluded_pts.append((cr_val, ir_val))
            except Exception:
                pass

        # ── Determine IR range for curve line ─────────────────────────
        # Polynomial: CR = polyval(coef, IR)
        # We sweep IR from 0 → ir_max and compute CR
        all_ir = [p[1] for p in included_pts + excluded_pts]
        if all_ir:
            ir_max = max(all_ir) * 1.15
        else:
            # Estimate IR range from the highest-order coefficient
            # For linear CR = a*IR + b: IR ≈ ConcHighCR / a
            cr_hi = row.get("ConcHighCR") or row.get("ConcHigh") or 0.0
            a = coef[0] if coef else 0.0
            if cr_hi > 0 and abs(a) > 1e-30:
                ir_max = min(abs(cr_hi / a) * 1.5, 50_000.0)
            else:
                # Fallback: 10× the IR where CR changes sign
                b = coef[-1] if len(coef) >= 2 else 0.0
                ir_max = min(abs(b / a) * 10, 50_000.0) if abs(a) > 1e-30 else 10_000.0
            if ir_max <= 0 or not np.isfinite(ir_max):
                ir_max = 10_000.0

        ir_line = np.linspace(0, ir_max, 500)
        cr_line = np.polyval(coef, ir_line)

        # Keep only physically meaningful range (CR ≥ 0)
        mask = cr_line >= 0
        if mask.sum() > 2:
            ax.plot(cr_line[mask], ir_line[mask],
                    color="#cc1111", linewidth=1.8, zorder=3,
                    label="Calibration curve")

        # ── Plot data points ──────────────────────────────────────────
        if included_pts:
            cr_inc, ir_inc = zip(*included_pts)
            ax.scatter(cr_inc, ir_inc,
                       marker="s", s=40, color="#2a9d2a",
                       zorder=5, label=f"Included ({len(included_pts)})")
        if excluded_pts:
            cr_exc, ir_exc = zip(*excluded_pts)
            ax.scatter(cr_exc, ir_exc,
                       marker="x", s=45, color="#2255cc", linewidths=1.5,
                       zorder=4, label=f"Excluded ({len(excluded_pts)})")

        # ── Labels / formatting ───────────────────────────────────────
        sym    = row["EleSymbol"]
        wl     = row["elem_wl"] or 0
        ref_wl = row["ref_wl"]  or 0
        eqn    = _EQN_TYPE.get(row["EqnType"], "?")
        eq_str = _poly_str(coef)

        ax.text(0.02, 0.97, eq_str,
                transform=ax.transAxes, va="top", ha="left", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                          ec="#ccc", alpha=0.9))

        ax.set_xlabel("Conc Ratio (CR)", fontsize=9)
        ax.set_ylabel("Intensity Ratio (IR)", fontsize=9)
        ax.tick_params(labelsize=8)

        ref_str = f"  ref {ref_wl:.3f}" if ref_wl else ""
        mat  = self._matrix_combo.currentText()
        base = self._base_combo.currentText()
        ax.set_title(
            f"{base} › {mat} › {sym}  {wl:.3f} nm{ref_str}  [{eqn}]",
            fontsize=9, fontweight="bold")

        if included_pts or excluded_pts:
            ax.legend(fontsize=8, loc="lower right")

        ax.grid(True, alpha=0.25, linestyle="--")
        self.canvas.draw()


# ── Helpers ──────────────────────────────────────────────────────────────────

def _parse_coef(coef_str) -> list:
    if not coef_str:
        return []
    try:
        v = json.loads(coef_str)
        return [float(x) for x in v]
    except Exception:
        pass
    try:
        return [float(x.strip()) for x in coef_str.split(',') if x.strip()]
    except Exception:
        return []


def _fmt_conc(v) -> str:
    if v is None:
        return ""
    try:
        f = float(v)
        if f == 0:
            return "0"
        if abs(f) < 1e-4:
            return f"{f:.2e}"
        return f"{f:.4f}"
    except Exception:
        return str(v)


def _fmt_coef(v) -> str:
    try:
        f = float(v)
        if f == 0:
            return "0"
        return f"{f:.4e}"
    except Exception:
        return str(v)


def _poly_str(coef: list) -> str:
    """Return human-readable polynomial string where CR = f(IR)."""
    deg = len(coef) - 1
    terms = []
    for i, c in enumerate(coef):
        p = deg - i
        s = f"{c:+.4g}"
        if p == 0:
            terms.append(s)
        elif p == 1:
            terms.append(f"{s}\u00b7IR")
        elif p == 2:
            terms.append(f"{s}\u00b7IR\u00b2")
        elif p == 3:
            terms.append(f"{s}\u00b7IR\u00b3")
    return "CR = " + "  ".join(terms).lstrip("+").strip()


def _bold_label(text: str) -> QLabel:
    lbl = QLabel(text)
    f = QFont()
    f.setBold(True)
    lbl.setFont(f)
    return lbl


def _sep(layout: QHBoxLayout):
    line = QFrame()
    line.setFrameShape(QFrame.VLine)
    line.setFrameShadow(QFrame.Sunken)
    layout.addWidget(line)
