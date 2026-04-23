"""
gui/crm_mapper.py — CRM Certificate Mapper dialog.

Workflow
--------
1. User picks a folder that contains .SDX / .SD spectral files.
2. Each file name is parsed to extract the *base sample name* by
   stripping the trailing spectrum-counter suffix (e.g. "-1", "-2").

       13X12536_T_Fe_MBH-1.SDX  →  base name: 13X12536_T_Fe_MBH
       13X12536_T_Fe_MBH-12.SDX →  base name: 13X12536_T_Fe_MBH

3. The unique base names are looked up in calSampleMaster (CRM rows,
   SUS='False') case-insensitively.
4. A mapping table shows every unique base name, how many spectral
   files belong to it, which DB sample it matched, and how many
   certified element values the certificate contains.
5. Selecting a row shows the full certificate concentrations in a
   detail table on the right.
"""

import re
from pathlib import Path
from collections import defaultdict

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QHeaderView,
    QSplitter, QDialogButtonBox, QFileDialog, QAbstractItemView,
    QSizePolicy,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from db.connection import DBConnection
from db.dal import CalibrationDAL

_DAL = CalibrationDAL()

# Regex: strip trailing  -N  or  _N  (one or more digits) from stem
_COUNTER_RE = re.compile(r'[-_]\d+$')


def _extract_base(filename: str) -> str:
    """
    '13X12536_T_Fe_MBH-1'  → '13X12536_T_Fe_MBH'
    '13X12536_T_Fe_MBH-12' → '13X12536_T_Fe_MBH'
    '13X12536_T_Fe_MBH'    → '13X12536_T_Fe_MBH'   (no counter)
    """
    stem = Path(filename).stem
    return _COUNTER_RE.sub('', stem)


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------

class CRMMapperDialog(QDialog):
    """
    Map a folder of .SDX files to CRM standard certificates in the DB.

    Left panel  — Mapping table (one row per unique base name):
        Base Name | # Files | CRM Match | Matrix | Base | # Cert. Elements | Status

    Right panel — Certificate detail for the selected base name:
        Element | Name | Certified %
    """

    _MAP_COLS  = ["Base Sample Name", "Files", "CRM Match",
                  "Matrix", "Base", "Cert. Elements", "Status"]
    _CERT_COLS = ["Symbol", "Element Name", "Certified %"]

    # status colours
    _COL_OK  = QColor("#d4edda")   # light green
    _COL_MISS = QColor("#f8d7da")  # light red

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("CRM Certificate Mapper")
        self.resize(1100, 640)

        # Internal data: list of dicts built during scan
        # Keys: base_name, files, crm_rows, cert_rows
        self._rows: list[dict] = []

        self._build_ui()

    # ── UI construction ────────────────────────────────────────────────

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        # ── Folder row ────────────────────────────────────────────────
        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Folder:"))
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText(
            "Folder containing .SDX / .SD spectral files  (sub-folders included)")
        self._path_edit.setMinimumWidth(420)
        folder_row.addWidget(self._path_edit, 1)

        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse)
        folder_row.addWidget(btn_browse)

        btn_scan = QPushButton("Scan")
        btn_scan.setDefault(True)
        btn_scan.clicked.connect(self._scan)
        folder_row.addWidget(btn_scan)
        layout.addLayout(folder_row)

        # ── Main splitter ─────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)

        # Left: mapping table
        left_wrap = _section("Spectral File → CRM Mapping")
        self._map_tbl = _make_table(self._MAP_COLS)
        self._map_tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._map_tbl.setSelectionMode(QAbstractItemView.SingleSelection)
        self._map_tbl.itemSelectionChanged.connect(self._on_row_selected)
        self._map_tbl.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch)
        left_wrap.addWidget(self._map_tbl)
        splitter.addWidget(_wrap(left_wrap))

        # Right: certificate detail
        right_wrap = _section("Certificate Details")
        self._cert_tbl = _make_table(self._CERT_COLS)
        self._cert_tbl.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.Stretch)
        right_wrap.addWidget(self._cert_tbl)
        splitter.addWidget(_wrap(right_wrap))

        splitter.setSizes([680, 380])
        layout.addWidget(splitter, 1)

        # ── Status bar ────────────────────────────────────────────────
        self._lbl_status = QLabel("Select a folder and click Scan.")
        self._lbl_status.setStyleSheet("color:#555; font-size:11px;")
        layout.addWidget(self._lbl_status)

        # ── Buttons ───────────────────────────────────────────────────
        btns = QDialogButtonBox(QDialogButtonBox.Close)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    # ── Slots ──────────────────────────────────────────────────────────

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select folder with SDX files", "")
        if folder:
            self._path_edit.setText(folder)

    def _scan(self):
        folder = self._path_edit.text().strip()
        if not folder:
            self._lbl_status.setText("Please enter or browse a folder path.")
            return
        root = Path(folder)
        if not root.exists():
            self._lbl_status.setText(f"Folder not found: {folder}")
            return

        # ── Collect all SDX/SD files recursively ──────────────────────
        files = sorted(
            p for p in root.rglob("*")
            if p.suffix.lower() in (".sdx", ".sd") and p.is_file()
        )
        if not files:
            self._lbl_status.setText("No .SDX / .SD files found in this folder.")
            self._map_tbl.setRowCount(0)
            self._cert_tbl.setRowCount(0)
            return

        # ── Group files by base name ───────────────────────────────────
        groups: dict[str, list[Path]] = defaultdict(list)
        for f in files:
            groups[_extract_base(f.name)].append(f)

        # ── Look up each base name in the DB ───────────────────────────
        self._rows.clear()
        try:
            with DBConnection() as conn:
                for base_name, file_list in sorted(groups.items()):
                    crm_rows = _DAL.search_crm_by_name(conn, base_name)
                    # Fetch certificate for the first match (usually only one)
                    cert_rows = []
                    if crm_rows:
                        cert_rows = _DAL.get_cert_details(
                            conn, crm_rows[0]["SampleID"])
                    self._rows.append(dict(
                        base_name = base_name,
                        files     = file_list,
                        crm_rows  = [dict(r) for r in crm_rows],
                        cert_rows = [dict(r) for r in cert_rows],
                    ))
        except Exception as exc:
            self._lbl_status.setText(f"DB error: {exc}")
            return

        # ── Populate mapping table ─────────────────────────────────────
        self._populate_map_table()
        self._cert_tbl.setRowCount(0)

        # Summary
        n_matched = sum(1 for r in self._rows if r["crm_rows"])
        n_total   = len(self._rows)
        n_files   = len(files)
        self._lbl_status.setText(
            f"{n_files} file(s)  →  {n_total} unique base name(s)  |  "
            f"{n_matched} matched  /  {n_total - n_matched} not found in DB")

    def _populate_map_table(self):
        tbl = self._map_tbl
        tbl.setSortingEnabled(False)
        tbl.setRowCount(0)

        bold = QFont()
        bold.setBold(True)

        for row_data in self._rows:
            base_name = row_data["base_name"]
            files     = row_data["files"]
            crm_rows  = row_data["crm_rows"]
            cert_rows = row_data["cert_rows"]

            matched = bool(crm_rows)
            bg      = self._COL_OK if matched else self._COL_MISS

            if matched:
                crm_name = crm_rows[0]["SampleName"]
                matrix   = crm_rows[0]["MatrixName"]
                base_sym = crm_rows[0]["BaseSymbol"]
                n_cert   = str(len(cert_rows))
                status   = "✓  Matched"
                # Mark if multiple DB hits exist
                if len(crm_rows) > 1:
                    status = f"✓  {len(crm_rows)} matches"
            else:
                crm_name = "—"
                matrix   = "—"
                base_sym = "—"
                n_cert   = "—"
                status   = "✗  Not found"

            vals = [base_name, str(len(files)),
                    crm_name, matrix, base_sym, n_cert, status]

            ri = tbl.rowCount()
            tbl.insertRow(ri)
            for ci, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setBackground(bg)
                item.setTextAlignment(Qt.AlignCenter)
                if ci == 0:
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                    item.setFont(bold)
                if ci == 6:
                    item.setForeground(
                        QColor("#155724") if matched else QColor("#721c24"))
                    item.setFont(bold)
                tbl.setItem(ri, ci, item)

        tbl.setSortingEnabled(True)
        tbl.resizeColumnsToContents()
        tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    def _on_row_selected(self):
        rows = self._map_tbl.selectedItems()
        if not rows:
            return
        ri = self._map_tbl.currentRow()
        if ri < 0 or ri >= len(self._rows):
            return

        row_data  = self._rows[ri]
        cert_rows = row_data["cert_rows"]
        crm_rows  = row_data["crm_rows"]

        tbl = self._cert_tbl
        tbl.setSortingEnabled(False)
        tbl.setRowCount(0)

        if not cert_rows:
            if not crm_rows:
                tbl.insertRow(0)
                item = QTableWidgetItem("No CRM match found in database")
                item.setForeground(QColor("#999"))
                tbl.setItem(0, 0, item)
            else:
                tbl.insertRow(0)
                item = QTableWidgetItem("CRM matched but certificate is empty")
                item.setForeground(QColor("#888"))
                tbl.setItem(0, 0, item)
            return

        bold = QFont(); bold.setBold(True)
        for cr in cert_rows:
            r = tbl.rowCount()
            tbl.insertRow(r)
            sym_item = QTableWidgetItem(cr["EleSymbol"])
            sym_item.setFont(bold)
            sym_item.setTextAlignment(Qt.AlignCenter)
            tbl.setItem(r, 0, sym_item)

            name_item = QTableWidgetItem(cr["EleName"] or "")
            tbl.setItem(r, 1, name_item)

            conc = cr["Conc"]
            conc_str = f"{conc:.4f}" if conc is not None else "—"
            conc_item = QTableWidgetItem(conc_str)
            conc_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            tbl.setItem(r, 2, conc_item)

        tbl.setSortingEnabled(True)
        tbl.resizeColumnsToContents()
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)

        # Update header to show which CRM this certificate belongs to
        crm_name = crm_rows[0]["SampleName"]
        matrix   = crm_rows[0]["MatrixName"]
        self._cert_tbl.setToolTip(
            f"Certificate for: {crm_name}\nMatrix: {matrix}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_table(cols: list) -> QTableWidget:
    tbl = QTableWidget(0, len(cols))
    tbl.setHorizontalHeaderLabels(cols)
    tbl.setEditTriggers(QTableWidget.NoEditTriggers)
    tbl.setAlternatingRowColors(True)
    hdr = tbl.horizontalHeader()
    for i in range(len(cols)):
        hdr.setSectionResizeMode(i, QHeaderView.ResizeToContents)
    hdr_font = QFont(); hdr_font.setBold(True)
    tbl.horizontalHeader().setFont(hdr_font)
    tbl.verticalHeader().setVisible(False)
    tbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    return tbl


def _section(title: str) -> QVBoxLayout:
    lbl = QLabel(f"<b>{title}</b>")
    layout = QVBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    layout.addWidget(lbl)
    return layout


def _wrap(vbox: QVBoxLayout) -> QWidget:
    w = QWidget()
    w.setLayout(vbox)
    return w
