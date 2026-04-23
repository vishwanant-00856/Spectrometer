"""
main.py — Entry point for the MPA Calibration Tool.

Usage:
    python main.py          → launches the GUI
    python main.py --scan   → scan CAL DATA and import into DB (no GUI)
"""

import sys
from pathlib import Path

# Ensure the package directory is on the path
sys.path.insert(0, str(Path(__file__).parent))


def run_gui():
    from gui.main_window import run
    run()


def run_scan(root: Path = None):
    """Command-line scan + import without opening the GUI."""
    from config import CAL_ROOT
    from scanner import scan_and_import
    from db.connection import DBConnection
    from db.dal import CalibrationDAL

    scan_root = root or CAL_ROOT
    print(f"Scanning: {scan_root}")

    dal = CalibrationDAL()
    with DBConnection() as conn:
        result = scan_and_import(scan_root, conn, dal, verbose=True)

    print(f"\n{'-'*50}")
    print(f"Bases:        {result['bases']}")
    print(f"Matrices:     {result['matrices']}")
    print(f"Samples:      {result['samples']}")
    print(f"Total files:  {result.get('total_files', '?')}")
    if result.get("errors"):
        print(f"Errors ({len(result['errors'])}):")
        for e in result["errors"][:20]:
            print(f"  {e}")


if __name__ == "__main__":
    if "--scan" in sys.argv:
        path = None
        # Optional: python main.py --scan <path>
        idx = sys.argv.index("--scan")
        if idx + 1 < len(sys.argv):
            path = Path(sys.argv[idx + 1])
        run_scan(path)
    else:
        run_gui()
