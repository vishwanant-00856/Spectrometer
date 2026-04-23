"""
gui/main_window.py — Main application window for the MPA Calibration Tool.

Layout:
    ┌──────────────────────────────────────────────────────┐
    │  Menu bar                                            │
    ├──────────────┬───────────────────────────────────────┤
    │              │  [Samples] [Curve] [Spectrum Viewer]  │
    │  Matrix /    │                                       │
    │  Element     │   (tab content)                       │
    │  tree        │                                       │
    │              │                                       │
    ├──────────────┴───────────────────────────────────────┤
    │  Status bar                                          │
    └──────────────────────────────────────────────────────┘
"""

import sys
from pathlib import Path

# Ensure package root is on path when run directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QSplitter,
    QTabWidget, QTreeWidget, QTreeWidgetItem,
    QAction, QFileDialog, QStatusBar, QMessageBox,
    QProgressDialog,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QIcon

from db.connection import DBConnection
from db.dal import CalibrationDAL
from config import CAL_ROOT, TEST_ROOT

from gui.matrix_panel               import MatrixPanel
from gui.sample_panel               import SamplePanel
from gui.curve_panel                import CurvePanel
from gui.spectrum_viewer            import SpectrumViewer
from gui.crm_mapper                 import CRMMapperDialog
from gui.spectral_correction_panel  import SpectralCorrectionPanel


# ---------------------------------------------------------------------------
# Background import worker
# ---------------------------------------------------------------------------

class ImportWorker(QThread):
    """Runs folder scan + DB import off the GUI thread."""
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)

    def __init__(self, root: Path, parent=None):
        super().__init__(parent)
        self.root = root

    def run(self):
        try:
            from scanner import scan_and_import
            dal = CalibrationDAL()
            with DBConnection() as conn:
                result = scan_and_import(self.root, conn, dal, verbose=False)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.dal = CalibrationDAL()
        self.setWindowTitle("MPA Calibration Tool")
        self.resize(1280, 800)
        self._build_ui()
        self._build_menus()
        self._refresh_matrix_tree()

    # ── UI construction ─────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        splitter = QSplitter(Qt.Horizontal)

        # Left: matrix / element tree
        self.matrix_panel = MatrixPanel(self.dal)
        self.matrix_panel.matrix_selected.connect(self._on_matrix_selected)
        splitter.addWidget(self.matrix_panel)
        splitter.setStretchFactor(0, 1)

        # Right: tabbed panels
        self.tabs = QTabWidget()

        self.sample_panel              = SamplePanel(self.dal)
        self.curve_panel               = CurvePanel(self.dal)
        self.spectrum_viewer           = SpectrumViewer()
        self.spectral_correction_panel = SpectralCorrectionPanel()

        self.tabs.addTab(self.sample_panel,              "Samples")
        self.tabs.addTab(self.curve_panel,               "Calibration Curve")
        self.tabs.addTab(self.spectrum_viewer,           "Spectrum Viewer")
        self.tabs.addTab(self.spectral_correction_panel, "Spectral Correction")

        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([280, 1000])

        from PyQt5.QtWidgets import QHBoxLayout
        layout = QHBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready")

    def _build_menus(self):
        menubar = self.menuBar()

        # ── File ────────────────────────────────────────────────────────
        file_menu = menubar.addMenu("&File")

        act_import_cal = QAction("Import CAL DATA folder…", self)
        act_import_cal.triggered.connect(lambda: self._import_folder(CAL_ROOT))
        file_menu.addAction(act_import_cal)

        act_import_test = QAction("Import TEST DATA folder…", self)
        act_import_test.triggered.connect(lambda: self._import_folder(TEST_ROOT))
        file_menu.addAction(act_import_test)

        act_import_custom = QAction("Import custom folder…", self)
        act_import_custom.triggered.connect(self._import_custom_folder)
        file_menu.addAction(act_import_custom)

        file_menu.addSeparator()

        act_crm_map = QAction("CRM Certificate Mapper…", self)
        act_crm_map.triggered.connect(self._open_crm_mapper)
        file_menu.addAction(act_crm_map)

        file_menu.addSeparator()

        act_open_sdx = QAction("Open SDX file…", self)
        act_open_sdx.triggered.connect(self._open_sdx_file)
        file_menu.addAction(act_open_sdx)

        file_menu.addSeparator()

        act_exit = QAction("E&xit", self)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        # ── View ────────────────────────────────────────────────────────
        view_menu = menubar.addMenu("&View")

        act_refresh = QAction("Refresh", self)
        act_refresh.setShortcut("F5")
        act_refresh.triggered.connect(self._refresh_matrix_tree)
        view_menu.addAction(act_refresh)

        # ── Help ────────────────────────────────────────────────────────
        help_menu = menubar.addMenu("&Help")
        act_about = QAction("About", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    # ── Slots ───────────────────────────────────────────────────────────

    def _on_matrix_selected(self, matrix_id: int, matrix_name: str):
        self.status.showMessage(f"Matrix: {matrix_name}  (ID {matrix_id})")
        self.sample_panel.load_matrix(matrix_id)
        self.curve_panel.load_matrix(matrix_id)

    def _refresh_matrix_tree(self):
        self.matrix_panel.refresh()
        self.status.showMessage("Matrix tree refreshed")

    def _import_folder(self, root: Path):
        dlg = QProgressDialog("Scanning folder…", "Cancel", 0, 0, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.show()

        self._worker = ImportWorker(root)
        self._worker.finished.connect(lambda r: self._on_import_done(r, dlg))
        self._worker.error.connect(lambda e: self._on_import_error(e, dlg))
        self._worker.start()

    def _import_custom_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select data root folder", str(CAL_ROOT))
        if folder:
            self._import_folder(Path(folder))

    def _on_import_done(self, result: dict, dlg):
        dlg.close()
        self._refresh_matrix_tree()
        msg = (f"Import complete.\n\n"
               f"Bases: {result['bases']}\n"
               f"Matrices: {result['matrices']}\n"
               f"Samples: {result['samples']}\n"
               f"Total files scanned: {result.get('total_files', '?')}")
        if result.get("errors"):
            msg += f"\n\nErrors ({len(result['errors'])}):\n"
            msg += "\n".join(result["errors"][:10])
        QMessageBox.information(self, "Import Done", msg)
        self.status.showMessage(f"Imported {result['samples']} samples")

    def _on_import_error(self, err: str, dlg):
        dlg.close()
        QMessageBox.critical(self, "Import Error", err)

    def _open_crm_mapper(self):
        dlg = CRMMapperDialog(self)
        dlg.exec_()

    def _open_sdx_file(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open SDX files", str(CAL_ROOT),
            "Spectrum files (*.SDX *.sdx *.SD *.sd)")
        if paths:
            self.tabs.setCurrentWidget(self.spectrum_viewer)
            self.spectrum_viewer._open_files_from_paths(
                [Path(p) for p in paths])

    def _show_about(self):
        QMessageBox.about(
            self, "MPA Calibration Tool",
            "MPA OES Spectrometer Calibration Tool\n\n"
            "Reads .SDX binary spectral files and stores\n"
            "calibration data in MPAAnalystDB.db\n\n"
            "Built with Python / PyQt5 / NumPy / Matplotlib"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run():
    app = QApplication(sys.argv)
    app.setApplicationName("MPA Calibration Tool")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    run()
