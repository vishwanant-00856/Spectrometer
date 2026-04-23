"""
gui/matrix_panel.py — Left-hand tree showing Base → Matrix hierarchy.

Emits matrix_selected(matrix_id, matrix_name) when user clicks a matrix.
"""

from PyQt5.QtWidgets import QWidget, QVBoxLayout, QTreeWidget, QTreeWidgetItem, QLabel
from PyQt5.QtCore import Qt, pyqtSignal

from db.connection import DBConnection
from db.dal import CalibrationDAL


class MatrixPanel(QWidget):
    """Two-level tree: Base → Matrix."""

    matrix_selected = pyqtSignal(int, str)   # (MatrixId, MatrixName)

    def __init__(self, dal: CalibrationDAL, parent=None):
        super().__init__(parent)
        self.dal = dal

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Matrices"))

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self.tree)

        self.refresh()

    def refresh(self):
        self.tree.clear()
        try:
            with DBConnection() as conn:
                bases    = self.dal.get_base_list(conn)
                matrices = self.dal.get_matrix_list(conn)
        except Exception:
            # Tables may not have data yet — just show empty tree
            return

        # Group matrices by BaseID
        base_map: dict[int, QTreeWidgetItem] = {}
        for base in bases:
            item = QTreeWidgetItem([f"{base['BaseSymbol']} Base"])
            item.setData(0, Qt.UserRole, None)
            self.tree.addTopLevelItem(item)
            base_map[base["BaseID"]] = item

        for mat in matrices:
            parent_item = base_map.get(mat["BaseID"])
            if parent_item is None:
                # Create a placeholder parent if base not in setBaseInfo
                parent_item = QTreeWidgetItem([f"Base {mat['BaseID']}"])
                self.tree.addTopLevelItem(parent_item)
                base_map[mat["BaseID"]] = parent_item

            child = QTreeWidgetItem([mat["MatrixName"]])
            child.setData(0, Qt.UserRole, (mat["MatrixId"], mat["MatrixName"]))
            parent_item.addChild(child)

        self.tree.expandAll()

    def _on_item_clicked(self, item: QTreeWidgetItem, _col: int):
        data = item.data(0, Qt.UserRole)
        if data:
            matrix_id, matrix_name = data
            self.matrix_selected.emit(matrix_id, matrix_name)
