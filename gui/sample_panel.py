"""
gui/sample_panel.py — Sample list table for a selected matrix.

Shows all CRM and SUS samples from calSampleMaster.
Provides buttons to import samples from file/folder and to remove.
"""

from pathlib import Path

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QTableWidget, QTableWidgetItem,
    QPushButton, QLabel, QFileDialog,
    QHeaderView, QAbstractItemView, QMessageBox,
)
from PyQt5.QtCore import Qt

from db.connection import DBConnection
from db.dal import CalibrationDAL
from scanner import scan_folder, import_records


class SamplePanel(QWidget):

    def __init__(self, dal: CalibrationDAL, parent=None):
        super().__init__(parent)
        self.dal = dal
        self._matrix_id: int = -1

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # Info label
        self._label = QLabel("Select a matrix to view samples.")
        layout.addWidget(self._label)

        # Table
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Sample Name", "Type", "SampleID", "File Path"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.table)

        # Buttons
        btn_row = QHBoxLayout()
        btn_import_folder = QPushButton("Import folder…")
        btn_import_folder.clicked.connect(self._import_folder)
        btn_remove = QPushButton("Remove selected")
        btn_remove.clicked.connect(self._remove_selected)
        btn_row.addWidget(btn_import_folder)
        btn_row.addWidget(btn_remove)
        btn_row.addStretch()
        layout.addLayout(btn_row)

    def load_matrix(self, matrix_id: int):
        self._matrix_id = matrix_id
        self._refresh_table()

    def _refresh_table(self):
        if self._matrix_id < 0:
            return
        with DBConnection() as conn:
            samples = self.dal.get_samples_for_matrix(conn, self._matrix_id)

        self.table.setRowCount(0)
        self._label.setText(
            f"Matrix ID {self._matrix_id} — {len(samples)} sample(s)")

        for s in samples:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(s["SampleName"]))
            type_str = "SUS" if s["SUS"] == "True" else "CRM"
            self.table.setItem(row, 1, QTableWidgetItem(type_str))
            self.table.setItem(row, 2, QTableWidgetItem(str(s["SampleID"])))
            self.table.setItem(row, 3, QTableWidgetItem(""))   # file path not stored in DB

    def _import_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select data folder to import")
        if not folder:
            return
        root = Path(folder)
        records = scan_folder(root)
        if not records:
            QMessageBox.information(self, "Import", "No SDX files found in folder.")
            return
        with DBConnection() as conn:
            result = import_records(records, conn, self.dal)
        self._refresh_table()
        QMessageBox.information(
            self, "Import Done",
            f"Imported {result['samples']} samples from {result['matrices']} matrix(s)."
        )

    def _remove_selected(self):
        rows = set(idx.row() for idx in self.table.selectedIndexes())
        if not rows:
            return
        reply = QMessageBox.question(
            self, "Confirm", f"Remove {len(rows)} sample(s) from the database?",
            QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
        with DBConnection() as conn:
            for row in sorted(rows, reverse=True):
                sid = int(self.table.item(row, 2).text())
                self.dal.delete_cal_data_for_sample(conn, sid)
                self.dal.delete_sample(conn, sid)
        self._refresh_table()
