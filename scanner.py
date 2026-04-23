"""
scanner.py — Walk CAL DATA / TEST DATA folder trees, parse file names,
             and populate MPAAnalystDB with sample records.

Folder structure expected:
    {root}/{Base} Base/{MatrixName}/SUS/MEAN/*.SDX      → SUS samples
    {root}/{Base} Base/{MatrixName}/CRM/*.sdx            → CRM replicates
    {root}/{Base} Base/{MatrixName}/CRM/Dark/            → dark frames
    {root}/{Base} Base/{MatrixName}/CRM/CorrectedDark/   → corrected darks
    {root}/{Base} Base/{MatrixName}/CRM/Mean/            → pre-averaged CRM

File naming patterns handled:
    SUS  : {code}_{BASE}_{SUPPLIER}_SUS.SDX
           {code}_{BASE}_{SUPPLIER}.SDX          (in SUS/MEAN folder)
           bare names like  SS1A.SDX, GR2D.SDX   (fallback by folder)
    CRM  : {code}_{BASE}_{SUPPLIER}-{RepN}.sdx
    Dark : {code}_{BASE}_{SUPPLIER}-{RepN}-Dark{N}.SDX
    CorrD: {code}_{BASE}_{SUPPLIER}-{RepN}-CorrectedDark{N}.SDX
    Mean : {code}_{BASE}_{SUPPLIER}.SDX          (in CRM/Mean folder)
"""

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config import CAL_ROOT, TEST_ROOT, SDX_EXT
from sdx_reader import read_sdx, SDXFile
from db.dal import CalibrationDAL


# ---------------------------------------------------------------------------
# File record
# ---------------------------------------------------------------------------

@dataclass
class FileRecord:
    """All metadata derived from a single SDX file path."""
    path:               Path
    base_symbol:        str        # e.g. "Fe"
    matrix_name:        str        # e.g. "Cr_Ni_Steels"
    sample_code:        str        # e.g. "13X14215_L"
    supplier:           str        # e.g. "MBH", "ARMI", "NIST"
    rep_no:             Optional[int] = None
    dark_index:         Optional[int] = None
    is_sus:             bool = False
    is_dark:            bool = False
    is_corrected_dark:  bool = False
    is_mean:            bool = False   # pre-averaged file in Mean folder

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def is_crm(self) -> bool:
        return not self.is_sus and not self.is_dark and not self.is_corrected_dark


# ---------------------------------------------------------------------------
# Filename parser
# ---------------------------------------------------------------------------

# Supplier aliases found in practice
_SUPPLIER_ALIASES = {
    "ARMI": "ARMI", "IARM": "ARMI",
    "BSC": "BSC",
    "MBH": "MBH",
    "NIST": "NIST",
    "BAS": "BAS",
    "IMZ": "IMZ",
    "MPA": "MPA",
}

# Regex patterns (case-insensitive)
# Group names: code, base, supplier, rep, dark_idx, corr_idx
_RE_DARK      = re.compile(
    r"^(?P<code>.+?)[-_](?P<rep>\d+)-Dark(?P<dark_idx>\d+)$", re.I)
_RE_CORR_DARK = re.compile(
    r"^(?P<code>.+?)[-_](?P<rep>\d+)-CorrectedDark(?P<corr_idx>\d+)$", re.I)
_RE_CRM_REP   = re.compile(
    r"^(?P<code>.+?)[-_](?P<rep>\d+)$", re.I)
_RE_SUS       = re.compile(
    r"^(?P<code>.+?)[_-]SUS$", re.I)
# Standard {code}_{base}_{supplier} — used for Mean / bare SUS
_RE_STANDARD  = re.compile(
    r"^(?P<code>[^_]+(?:_[^_]+)*)_(?P<base>[A-Z][a-z]?)_(?P<supplier>[A-Z]+)$", re.I)


def _normalise_supplier(raw: str) -> str:
    return _SUPPLIER_ALIASES.get(raw.upper(), raw.upper())


def parse_filename(path: Path, base_symbol: str, matrix_name: str) -> FileRecord:
    """
    Derive a FileRecord from an SDX file path.
    Uses folder position as a fallback when the filename alone is ambiguous.
    """
    stem   = path.stem
    parts  = [p.upper() for p in path.parts]
    in_sus = "SUS" in parts
    in_mean = "MEAN" in parts
    in_dark = "DARK" in parts
    in_corr = "CORRECTEDDARK" in parts
    in_crm_mean = "MEAN" in parts and not in_sus

    # ── Dark ────────────────────────────────────────────────────────────
    m = _RE_DARK.match(stem)
    if m or in_dark:
        if m:
            code    = m.group("code")
            rep_no  = int(m.group("rep"))
            d_idx   = int(m.group("dark_idx"))
        else:
            code, rep_no, d_idx = stem, None, None
        return FileRecord(path=path, base_symbol=base_symbol,
                          matrix_name=matrix_name, sample_code=code,
                          supplier="UNKNOWN", rep_no=rep_no,
                          dark_index=d_idx, is_dark=True)

    # ── CorrectedDark ───────────────────────────────────────────────────
    m = _RE_CORR_DARK.match(stem)
    if m or in_corr:
        if m:
            code   = m.group("code")
            rep_no = int(m.group("rep"))
            d_idx  = int(m.group("corr_idx"))
        else:
            code, rep_no, d_idx = stem, None, None
        return FileRecord(path=path, base_symbol=base_symbol,
                          matrix_name=matrix_name, sample_code=code,
                          supplier="UNKNOWN", rep_no=rep_no,
                          dark_index=d_idx, is_corrected_dark=True)

    # ── SUS (explicit _SUS suffix) ──────────────────────────────────────
    m = _RE_SUS.match(stem)
    if m:
        code_part = m.group("code")
        # Try to extract supplier from code_part
        sm = _RE_STANDARD.match(code_part)
        supplier = _normalise_supplier(sm.group("supplier")) if sm else "UNKNOWN"
        return FileRecord(path=path, base_symbol=base_symbol,
                          matrix_name=matrix_name, sample_code=code_part,
                          supplier=supplier, is_sus=True)

    # ── SUS folder fallback (bare names: SS1A, GR2D, IMZ 164 …) ────────
    if in_sus:
        return FileRecord(path=path, base_symbol=base_symbol,
                          matrix_name=matrix_name, sample_code=stem,
                          supplier="UNKNOWN", is_sus=True,
                          is_mean=in_mean)

    # ── CRM replicate {code}-{rep} ──────────────────────────────────────
    m = _RE_CRM_REP.match(stem)
    if m and m.group("rep").isdigit():
        code   = m.group("code")
        rep_no = int(m.group("rep"))
        return FileRecord(path=path, base_symbol=base_symbol,
                          matrix_name=matrix_name, sample_code=code,
                          supplier="UNKNOWN", rep_no=rep_no,
                          is_mean=in_crm_mean)

    # ── Pre-averaged Mean or bare CRM ───────────────────────────────────
    return FileRecord(path=path, base_symbol=base_symbol,
                      matrix_name=matrix_name, sample_code=stem,
                      supplier="UNKNOWN", is_mean=in_mean)


# ---------------------------------------------------------------------------
# Folder scanner
# ---------------------------------------------------------------------------

def scan_folder(root: Path) -> list[FileRecord]:
    """
    Walk the data root, find all .SDX / .SD files, and return FileRecords.

    Expected tree:
        root / {Base} Base / {MatrixName} / ...
    """
    records: list[FileRecord] = []

    for base_dir in sorted(root.iterdir()):
        if not base_dir.is_dir():
            continue
        # Directory name must end with " Base" (e.g. "Fe Base", "Al Base")
        dname = base_dir.name
        if not dname.upper().endswith(" BASE"):
            continue
        base_symbol = dname.split()[0]   # "Fe", "Al", "Cu" …

        for matrix_dir in sorted(base_dir.iterdir()):
            if not matrix_dir.is_dir():
                continue
            matrix_name = matrix_dir.name

            for sdx_path in sorted(matrix_dir.rglob("*")):
                if sdx_path.suffix.upper() not in (".SDX", ".SD"):
                    continue
                rec = parse_filename(sdx_path, base_symbol, matrix_name)
                records.append(rec)

    return records


# ---------------------------------------------------------------------------
# DB import
# ---------------------------------------------------------------------------

def import_records(records: list[FileRecord],
                   conn: sqlite3.Connection,
                   dal: CalibrationDAL,
                   verbose: bool = False) -> dict:
    """
    Persist FileRecords into MPAAnalystDB.

    For each unique (base, matrix):
      - upsert setBaseInfo
      - upsert setMatrixInfo
    For each unique (matrix, sample_code) that is not dark/corrected:
      - upsert calSampleMaster
    For each SUS mean file: attach SparkInfo burn params to setMatrixBurnParameters.

    Returns a summary dict:
        { "bases": int, "matrices": int, "samples": int, "errors": list[str] }
    """
    dal_obj = dal
    bases_seen: dict[str, int]   = {}   # symbol → BaseID
    matrices_seen: dict[tuple, int] = {}  # (base_sym, matrix_name) → MatrixId
    samples_seen:  dict[tuple, int] = {}  # (matrix_id, sample_code, is_sus) → SampleID
    errors: list[str] = []

    def _get_or_create_base(symbol: str) -> int:
        if symbol not in bases_seen:
            bid = dal_obj.upsert_base(conn, symbol, f"{symbol} Base")
            bases_seen[symbol] = bid
        return bases_seen[symbol]

    def _get_or_create_matrix(base_sym: str, mat_name: str) -> int:
        key = (base_sym, mat_name)
        if key not in matrices_seen:
            bid = _get_or_create_base(base_sym)
            mid = dal_obj.upsert_matrix(conn, mat_name, bid)
            matrices_seen[key] = mid
        return matrices_seen[key]

    for rec in records:
        try:
            # Skip dark files for sample registration (no sample row needed)
            if rec.is_dark or rec.is_corrected_dark:
                continue

            mid = _get_or_create_matrix(rec.base_symbol, rec.matrix_name)

            key = (mid, rec.sample_code, rec.is_sus)
            if key not in samples_seen:
                sid = dal_obj.upsert_sample(conn, mid, rec.sample_code, rec.is_sus)
                samples_seen[key] = sid
                if verbose:
                    print(f"  [{'SUS' if rec.is_sus else 'CRM'}] {rec.sample_code}")

            # For SUS mean files: store burn parameters from sparkInfo
            if rec.is_sus and rec.is_mean:
                sdx = read_sdx(rec.path)
                if sdx:
                    si = sdx.spark_info
                    dal_obj.upsert_burn_parameters(
                        conn, mid,
                        PreBurnVoltage=si.preburn_voltage,
                        PreBurnCurrent=si.preburn_current,
                        PreBurnFrequency=si.preburn_frequency,
                        PreBurnInductor=si.preburn_inductor,
                    )

        except Exception as e:
            errors.append(f"{rec.path.name}: {e}")

    return {
        "bases":    len(bases_seen),
        "matrices": len(matrices_seen),
        "samples":  len(samples_seen),
        "errors":   errors,
    }


def scan_and_import(root: Path,
                    conn: sqlite3.Connection,
                    dal: CalibrationDAL,
                    verbose: bool = False) -> dict:
    """Convenience: scan a data root and import all records."""
    records = scan_folder(root)
    result  = import_records(records, conn, dal, verbose=verbose)
    result["total_files"] = len(records)
    return result


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from db.connection import DBConnection

    root = Path(sys.argv[1]) if len(sys.argv) > 1 else CAL_ROOT
    print(f"Scanning: {root}")

    dal = CalibrationDAL()
    with DBConnection() as conn:
        result = scan_and_import(root, conn, dal, verbose=True)

    print(f"\nDone.")
    print(f"  Bases:       {result['bases']}")
    print(f"  Matrices:    {result['matrices']}")
    print(f"  Samples:     {result['samples']}")
    print(f"  Total files: {result['total_files']}")
    if result["errors"]:
        print(f"  Errors ({len(result['errors'])}):")
        for e in result["errors"]:
            print(f"    {e}")
