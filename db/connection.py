"""
db/connection.py — SQLite connection manager for MPAAnalystDB.

Usage:
    from db.connection import DBConnection

    with DBConnection() as conn:
        rows = conn.execute("SELECT * FROM setElementInfo").fetchall()
"""

import sqlite3
from pathlib import Path
from typing import Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DB_PATH, DB_PASSWORD


class DBConnection:
    """
    Context manager that opens an SQLite connection, sets row_factory,
    commits on clean exit, and always closes the connection.

    Example:
        with DBConnection() as conn:
            conn.execute("INSERT INTO ...")
        # committed and closed automatically
    """

    def __init__(self, path: Optional[Path] = None):
        self._path = str(path or DB_PATH)
        self._conn: Optional[sqlite3.Connection] = None

    def __enter__(self) -> sqlite3.Connection:
        self._conn = sqlite3.connect(self._path)
        self._conn.row_factory = sqlite3.Row          # access columns by name
        # Apply password if DB is encrypted (SQLCipher / SEE)
        if DB_PASSWORD:
            try:
                self._conn.execute(f"PRAGMA key='{DB_PASSWORD}'")
            except Exception:
                pass   # standard sqlite3 ignores unknown PRAGMAs silently
        self._conn.execute("PRAGMA journal_mode=WAL")  # safe concurrent reads
        self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._conn:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
            self._conn.close()
            self._conn = None
        return False   # do not suppress exceptions


def get_connection(path: Optional[Path] = None) -> sqlite3.Connection:
    """
    Return a raw sqlite3.Connection (caller manages commit/close).
    Useful when you need a long-lived connection outside a with-block.
    """
    conn = sqlite3.connect(str(path or DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn
