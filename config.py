"""
config.py — Central configuration for MPA Calibration Tool
Paths, struct format strings, and hardware constants.

Struct sizes verified against real SDX files:
  - CRM file: 264 + (5 × 25 × 136) + (5 × 25 × 1 × 2048 × 8) = 2,065,264 bytes ✓
  - Dark file: 264 + (1 × 25 × 136) + (1 × 25 × 1 × 2048 × 8) = 413,264 bytes ✓
"""

import struct
from pathlib import Path

# ---------------------------------------------------------------------------
# Database credentials
# ---------------------------------------------------------------------------
DB_PASSWORD = "mpasecurity"   # Password to open MPAAnalystDB (if encrypted)

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------
BASE_ROOT = Path("D:/Code/Calibration/MPA FACTORY")
DB_PATH   = BASE_ROOT / "DataBase" / "MPAAnalystDB.db"
CAL_ROOT  = BASE_ROOT / "CAL DATA"
TEST_ROOT = BASE_ROOT / "TEST DATA"

# ---------------------------------------------------------------------------
# Production Access DB (source of truth for element/pixel configuration)
# ---------------------------------------------------------------------------
MDB_PATH = Path(
    r"D:\Metal Power Applications\The Analyst-1 April 2026\DataBase\MPAAnalystDB.mdb"
)
MDB_PASSWORD = "mpasecurity"

# ---------------------------------------------------------------------------
# SDX binary struct formats (little-endian)
#
# sparkInfo (264 bytes):
#   Slave_FrameWidth[25]   25i   100  (array of per-CCD pixel widths)
#   CCDNO                  i     4
#   NoOfCCD                i     4
#   SpectralFrameWidth     i     4
#   CCD_FrameWidth         i     4
#   NoOfSpectra            i     4
#   SparkDateTime          q     8    (.NET DateTime ticks, Int64)
#   PreBurnInductor        i     4
#   PreburnVoltage         f     4
#   PreburnCurrent         f     4
#   PreburnFrequency       i     4
#   Temperature            f     4
#   Optics1Temperature     f     4
#   Optics2Temperature     f     4
#   Optics3Temperature     f     4
#   IsM1008M               b     1
#   IsPortable             b     1
#   Reserved               88s   88
#   [2-byte alignment pad]       2    (to align next float to 4-byte boundary)
#   Total_ARGON_CONSUMPTION f    4
#   Total_PRESSURE          f    4
#   [4-byte tail pad]            4    (align struct to 8-byte boundary for DateTime)
#
# specHeader (136 bytes) per (spectrum, CCD):
#   NoOfFrames             i     4
#   ExposureTime           i     4
#   Inductor               i     4
#   BurnVoltage            f     4
#   BurnCurrent            f     4
#   BurnFrequency          i     4
#   Actuator               b     1
#   [3-byte pad]                 3    (align OffsetValue to 4 bytes)
#   OffsetValue            i     4
#   DarkFrameSubtract      b     1
#   TimeGating             b     1
#   [6-byte pad]                 6    (align Reserved to 8 bytes, or original FalseByte+pad)
#   Reserved               96s   96
#   Total: 136
#
# M1008MSpectraHeader (17 bytes) — only written if IsM1008M or IsPortable:
#   IsScanOneFirst         b     1
#   ScanOneRatio           d     8
#   ScanTwoRatio           d     8
# ---------------------------------------------------------------------------

SPARK_FMT = "<" + "25i" + "iiiii" + "q" + "iffi" + "ffff" + "bb" + "88s" + "2x" + "ff" + "4x"
SPEC_FMT  = "<" + "iiiffi" + "b" + "3x" + "i" + "bb" + "6x" + "96s"
M1008_FMT = "<bdd"

SPARK_SIZE = struct.calcsize(SPARK_FMT)   # 264
SPEC_SIZE  = struct.calcsize(SPEC_FMT)    # 136
M1008_SIZE = struct.calcsize(M1008_FMT)   # 17

# ---------------------------------------------------------------------------
# Hardware constants
# ---------------------------------------------------------------------------
MAX_CCD                    = 25
DEFAULT_PIXELS_PER_CCD     = 2048
SLAVE_TOTAL_SPECTRAL_WIDTH = MAX_CCD * DEFAULT_PIXELS_PER_CCD   # 51,200

# .NET DateTime ticks → Python datetime
# .NET ticks: 100-nanosecond intervals since 0001-01-01 00:00:00
DOTNET_TICKS_PER_SECOND     = 10_000_000
DOTNET_EPOCH_OFFSET_SECONDS = 62_135_596_800  # seconds between 0001-01-01 and 1970-01-01

# ---------------------------------------------------------------------------
# File extensions
# ---------------------------------------------------------------------------
SDX_EXT = ".sdx"
SD_EXT  = ".sd"

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
assert SPARK_SIZE == 264, f"sparkInfo size mismatch: got {SPARK_SIZE}"
assert SPEC_SIZE  == 136, f"specHeader size mismatch: got {SPEC_SIZE}"
assert M1008_SIZE ==  17, f"M1008MSpectraHeader size mismatch: got {M1008_SIZE}"
