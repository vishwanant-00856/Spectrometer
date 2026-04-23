"""
mdb_importer.py — Sync reference tables from the production Access DB (.mdb)
into the local SQLite DB.

Tables imported:
  setBaseInfo         — Al / Cu / Fe / Ni bases with correct BaseIDs
  setElementInfo      — element symbols, names, colours (production IDs)
  setElementPixelInfo — wavelength ↔ pixel mapping (1 227 rows)

Run as script:   python mdb_importer.py
Import in code:  from mdb_importer import sync_from_mdb
"""

import sqlite3
from pathlib import Path
from typing import Optional

try:
    import pyodbc
    _PYODBC_OK = True
except ImportError:
    _PYODBC_OK = False

from config import DB_PATH, MDB_PATH, MDB_PASSWORD


# ── Access connection ────────────────────────────────────────────────────────

def _open_mdb(mdb_path: Path) -> Optional["pyodbc.Connection"]:
    if not _PYODBC_OK:
        raise RuntimeError("pyodbc not installed — run:  pip install pyodbc")
    if not mdb_path.exists():
        raise FileNotFoundError(f"Access DB not found: {mdb_path}")
    conn_str = (
        r"Driver={Microsoft Access Driver (*.mdb, *.accdb)};"
        f"Dbq={mdb_path};"
        f"Pwd={MDB_PASSWORD};"
    )
    return pyodbc.connect(conn_str, autocommit=True)


# ── Import logic ─────────────────────────────────────────────────────────────

def sync_from_mdb(
    mdb_path: Path = MDB_PATH,
    sqlite_path: Path = DB_PATH,
    progress_cb=None,           # optional callable(message: str)
) -> dict:
    """
    Read setBaseInfo, setElementInfo, setElementPixelInfo from *mdb_path*
    and upsert into the SQLite DB at *sqlite_path*.

    Returns a dict with counts: {'bases': N, 'elements': N, 'pixel_info': N}
    """

    def log(msg):
        if progress_cb:
            progress_cb(msg)
        else:
            print(msg)

    log(f"Connecting to Access DB: {mdb_path}")
    mdb = _open_mdb(mdb_path)
    cur = mdb.cursor()

    # ── Read from Access ──────────────────────────────────────────────────────

    log("Reading setBaseInfo …")
    bases = cur.execute(
        "SELECT BaseID, BaseSymbol, ShowBase, IsActive FROM setBaseInfo"
    ).fetchall()

    log("Reading setElementInfo …")
    elements = cur.execute(
        "SELECT ElementID, EleSymbol, EleName, PixelColor FROM setElementInfo"
    ).fetchall()

    log("Reading setElementPixelInfo …")
    pixel_info = cur.execute(
        """SELECT ElementPixelID, ElementID, BaseID,
                  WaveLength, PixelLocation,
                  RangeMin, RangeMax,
                  NoiseMin, NoiseMax,
                  EnableProfile, EnableIntensity, PeakFindRange
           FROM setElementPixelInfo"""
    ).fetchall()

    mdb.close()
    log(f"  Read: {len(bases)} bases, {len(elements)} elements, "
        f"{len(pixel_info)} pixel lines")

    # ── Write into SQLite ──────────────────────────────────────────────────────

    log(f"Opening SQLite DB: {sqlite_path}")
    sq = sqlite3.connect(sqlite_path)
    sq.row_factory = sqlite3.Row

    # setBaseInfo
    log("Syncing setBaseInfo …")
    sq.execute("DELETE FROM setBaseInfo")
    sq.executemany(
        "INSERT INTO setBaseInfo (BaseID, BaseSymbol, ShowBase, IsActive) "
        "VALUES (?, ?, ?, ?)",
        [(r[0], r[1], str(r[2]) if r[2] is not None else 'True',
          str(r[3]) if r[3] is not None else 'True') for r in bases]
    )

    # setElementInfo
    log("Syncing setElementInfo …")
    sq.execute("DELETE FROM setElementInfo")
    sq.executemany(
        "INSERT INTO setElementInfo (ElementID, EleSymbol, EleName, PixelColor) "
        "VALUES (?, ?, ?, ?)",
        [(r[0], r[1], r[2] or '', r[3] or 0) for r in elements]
    )

    # setElementPixelInfo
    log("Syncing setElementPixelInfo …")
    sq.execute("DELETE FROM setElementPixelInfo")
    sq.executemany(
        """INSERT INTO setElementPixelInfo
           (ElementPixelID, ElementID, BaseID,
            WaveLength, PixelLocation,
            RangeMin, RangeMax,
            NoiseMin, NoiseMax,
            EnableProfile, EnableIntensity, PeakFindRange)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [(r[0], r[1], r[2],
          r[3], int(r[4]) if r[4] is not None else 0,
          r[5] or 0, r[6] or 0,
          r[7] or 0, r[8] or 0,
          str(r[9]), str(r[10]),
          r[11] or 0) for r in pixel_info]
    )

    sq.commit()
    sq.close()

    counts = {
        'bases':      len(bases),
        'elements':   len(elements),
        'pixel_info': len(pixel_info),
    }
    log(f"Done — {counts}")
    return counts


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sync_from_mdb()
