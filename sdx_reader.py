"""
sdx_reader.py — Binary parser for MPA OES spectrometer .SDX spectral files.

Ported from C# ProjReadSpectrumFile/Form1.cs.

File layout (SDX format):
    [sparkInfo header — 264 bytes]
    [specHeader × NoOfSpectra × NoOfCCD — each 136 bytes]
    [frame data — double arrays per (spectrum, CCD)]
    [M1008MSpectraHeader × NoOfSpectra — 17 bytes each, only if IsM1008M or IsPortable]
"""

import struct
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from config import (
    SPARK_FMT, SPARK_SIZE,
    SPEC_FMT,  SPEC_SIZE,
    M1008_FMT, M1008_SIZE,
    SLAVE_TOTAL_SPECTRAL_WIDTH,
    MAX_CCD,
    DOTNET_TICKS_PER_SECOND,
    DOTNET_EPOCH_OFFSET_SECONDS,
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SparkInfo:
    """Top-level file header — instrument and acquisition metadata."""
    slave_frame_width: list        # list[int], length 25
    ccd_no:               int = 0
    no_of_ccd:            int = 0
    spectral_frame_width: int = 0
    ccd_frame_width:      int = 0
    no_of_spectra:        int = 0
    spark_datetime:       Optional[datetime] = None
    preburn_inductor:     int   = 0
    preburn_voltage:      float = 0.0
    preburn_current:      float = 0.0
    preburn_frequency:    int   = 0
    temperature:          float = 0.0
    optics1_temp:         float = 0.0
    optics2_temp:         float = 0.0
    optics3_temp:         float = 0.0
    is_m1008m:            bool  = False
    is_portable:          bool  = False
    reserved:             bytes = b""
    total_argon:          float = 0.0
    total_pressure:       float = 0.0

    def effective_frame_width(self, ccd_index: int) -> int:
        """Return pixel width for a given CCD channel."""
        if self.no_of_ccd == MAX_CCD and ccd_index < len(self.slave_frame_width):
            w = self.slave_frame_width[ccd_index]
            return w if w > 0 else self.spectral_frame_width
        return self.spectral_frame_width


@dataclass
class SpecHeader:
    """Per-(spectrum, CCD) acquisition parameters."""
    no_of_frames:       int   = 0
    exposure_time:      int   = 0
    inductor:           int   = 0
    burn_voltage:       float = 0.0
    burn_current:       float = 0.0
    burn_frequency:     int   = 0
    actuator:           bool  = False
    offset_value:       int   = 0
    dark_frame_subtract: bool = False
    time_gating:        bool  = False
    reserved:           bytes = b""


@dataclass
class M1008Header:
    """Dual-detector blend header for M1008M / portable models."""
    is_scan_one_first: bool  = False
    scan_one_ratio:    float = 0.0
    scan_two_ratio:    float = 0.0


@dataclass
class SDXFile:
    """
    Complete parsed content of one .SDX file.

    frames[spectrum_index][ccd_index] → np.ndarray of shape (no_of_frames, pixel_width)
    Each pixel value is a 64-bit IEEE 754 float (counts). NaN replaced with 0.
    """
    file_path:             str
    spark_info:            SparkInfo
    spec_headers:          list          # list[list[SpecHeader]]  [spectrum][ccd]
    frames:                list          # list[list[np.ndarray]]  [spectrum][ccd]
    m1008_headers:         Optional[list] = None   # list[M1008Header] or None
    is_burn_set_available: bool = True
    is_frame_width_compatible: bool = True

    def mean_spectrum(self, spectrum_idx: int, ccd_idx: int) -> np.ndarray:
        """Average all frames for a given (spectrum, CCD) pair."""
        arr = self.frames[spectrum_idx][ccd_idx]  # shape (n_frames, pixels)
        return arr.mean(axis=0)

    def mean_spectrum_all_ccds(self, spectrum_idx: int) -> np.ndarray:
        """Concatenate mean spectra across all CCDs for one spark."""
        parts = [self.mean_spectrum(spectrum_idx, j)
                 for j in range(self.spark_info.no_of_ccd)]
        return np.concatenate(parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ticks_to_datetime(ticks: int) -> Optional[datetime]:
    """Convert .NET DateTime ticks (100-ns intervals from 0001-01-01) to Python datetime."""
    try:
        seconds = ticks / DOTNET_TICKS_PER_SECOND - DOTNET_EPOCH_OFFSET_SECONDS
        return datetime.utcfromtimestamp(seconds)
    except (OSError, OverflowError, ValueError):
        return None


def _parse_spark_info(data: bytes) -> SparkInfo:
    """Unpack a 264-byte sparkInfo blob."""
    fields = struct.unpack(SPARK_FMT, data)
    # fields order: 25×slave_fw, ccdno, no_of_ccd, spec_fw, ccd_fw,
    #               no_of_spectra, datetime_ticks, preburn_inductor,
    #               preburn_voltage, preburn_current, preburn_frequency,
    #               temp, opt1, opt2, opt3, is_m1008m, is_portable,
    #               reserved, total_argon, total_pressure
    slave_fw = list(fields[:25])
    (ccdno, no_of_ccd, spec_fw, ccd_fw, no_of_spectra,
     dt_ticks,
     pb_ind, pb_volt, pb_cur, pb_freq,
     temp, opt1, opt2, opt3,
     is_m1008m, is_portable,
     reserved,
     total_argon, total_pressure) = fields[25:]

    # Resolve zero SpectralFrameWidth
    if spec_fw <= 0:
        spec_fw = sum(slave_fw[:no_of_ccd]) or SLAVE_TOTAL_SPECTRAL_WIDTH

    return SparkInfo(
        slave_frame_width    = slave_fw,
        ccd_no               = ccdno,
        no_of_ccd            = no_of_ccd,
        spectral_frame_width = spec_fw,
        ccd_frame_width      = ccd_fw,
        no_of_spectra        = no_of_spectra,
        spark_datetime       = _ticks_to_datetime(dt_ticks),
        preburn_inductor     = pb_ind,
        preburn_voltage      = pb_volt,
        preburn_current      = pb_cur,
        preburn_frequency    = pb_freq,
        temperature          = temp,
        optics1_temp         = opt1,
        optics2_temp         = opt2,
        optics3_temp         = opt3,
        is_m1008m            = bool(is_m1008m),
        is_portable          = bool(is_portable),
        reserved             = reserved,
        total_argon          = total_argon,
        total_pressure       = total_pressure,
    )


def _parse_spec_header(data: bytes) -> SpecHeader:
    """Unpack a 136-byte specHeader blob."""
    fields = struct.unpack(SPEC_FMT, data)
    (no_of_frames, exposure_time, inductor,
     burn_voltage, burn_current, burn_frequency,
     actuator,
     offset_value,
     dark_frame_subtract, time_gating,
     reserved) = fields
    return SpecHeader(
        no_of_frames        = no_of_frames,
        exposure_time       = exposure_time,
        inductor            = inductor,
        burn_voltage        = burn_voltage,
        burn_current        = burn_current,
        burn_frequency      = burn_frequency,
        actuator            = bool(actuator),
        offset_value        = offset_value,
        dark_frame_subtract = bool(dark_frame_subtract),
        time_gating         = bool(time_gating),
        reserved            = reserved,
    )


def _parse_m1008_header(data: bytes) -> M1008Header:
    """Unpack a 17-byte M1008MSpectraHeader blob."""
    is_first, ratio1, ratio2 = struct.unpack(M1008_FMT, data)
    return M1008Header(
        is_scan_one_first = bool(is_first),
        scan_one_ratio    = ratio1,
        scan_two_ratio    = ratio2,
    )


# ---------------------------------------------------------------------------
# Main reader
# ---------------------------------------------------------------------------

def read_sdx(path) -> Optional[SDXFile]:
    """
    Parse an SDX (or SD) spectral file and return an SDXFile object.
    Returns None if the file cannot be read or is invalid.

    Args:
        path: str or Path — full path to the .SDX / .SD file.
    """
    path = Path(path)
    try:
        if path.suffix.upper() == ".SDX":
            return _read_sdx_new(path)
        else:
            return _read_sd_legacy(path)
    except Exception:
        return None


def _read_sdx_new(path: Path) -> SDXFile:
    """Parse new-format .SDX binary file."""
    with open(path, "rb") as fh:

        # ── 1. sparkInfo header ─────────────────────────────────────────
        spark_data = fh.read(SPARK_SIZE)
        if len(spark_data) < SPARK_SIZE:
            raise ValueError("File too small for sparkInfo header")
        si = _parse_spark_info(spark_data)

        # ── 2. specHeader array [NoOfSpectra × NoOfCCD] ─────────────────
        spec_headers = []
        for _i in range(si.no_of_spectra):
            row = []
            for _j in range(si.no_of_ccd):
                raw = fh.read(SPEC_SIZE)
                row.append(_parse_spec_header(raw))
            spec_headers.append(row)

        # ── 3. Frame data ────────────────────────────────────────────────
        frames = []
        for i in range(si.no_of_spectra):
            ccd_frames = []
            for j in range(si.no_of_ccd):
                n_frames  = spec_headers[i][j].no_of_frames
                fw        = si.effective_frame_width(j)
                frame_buf = np.empty((n_frames, fw), dtype=np.float64)
                for f in range(n_frames):
                    raw = fh.read(fw * 8)
                    arr = np.frombuffer(raw, dtype="<f8").copy()
                    np.nan_to_num(arr, nan=0.0, copy=False)
                    frame_buf[f] = arr
                ccd_frames.append(frame_buf)
            frames.append(ccd_frames)

        # ── 4. M1008M headers (optional tail) ───────────────────────────
        m1008_headers = None
        if si.is_m1008m or si.is_portable:
            m1008_headers = []
            for _i in range(si.no_of_spectra):
                raw = fh.read(M1008_SIZE)
                m1008_headers.append(_parse_m1008_header(raw))

    return SDXFile(
        file_path              = str(path),
        spark_info             = si,
        spec_headers           = spec_headers,
        frames                 = frames,
        m1008_headers          = m1008_headers,
        is_burn_set_available  = True,
        is_frame_width_compatible = (si.spectral_frame_width >= SLAVE_TOTAL_SPECTRAL_WIDTH),
    )


def _read_sd_legacy(path: Path) -> SDXFile:
    """
    Parse old-format .SD binary file.
    Layout: [oldSpecHeader(NoOfCCD, NoOfFrames)] [oldFrameHeader(32s,32s,Int32)] [frames]
    """
    OLD_SPEC_FMT  = "<ii"          # NoOfCCD, NoOfFrames
    OLD_FRAME_FMT = "<32s32si"     # FirstName, LastName, FrameWidth

    with open(path, "rb") as fh:
        spec_raw  = fh.read(struct.calcsize(OLD_SPEC_FMT))
        frame_raw = fh.read(struct.calcsize(OLD_FRAME_FMT))

        no_of_ccd, no_of_frames = struct.unpack(OLD_SPEC_FMT, spec_raw)
        _, _, frame_width       = struct.unpack(OLD_FRAME_FMT, frame_raw)

        if no_of_ccd < 1:
            no_of_ccd = 1
        if frame_width == 7408:
            no_of_ccd = 2   # legacy dual-CCD

        # Read all frames as flat list then reshape
        all_frames = []
        for _ in range(no_of_frames):
            for _j in range(no_of_ccd):
                raw = fh.read(frame_width * 8)
                arr = np.frombuffer(raw, dtype="<f8").copy()
                np.nan_to_num(arr, nan=0.0, copy=False)
                all_frames.append(arr)

    # Build a synthetic SDXFile with single spectrum
    si = SparkInfo(
        slave_frame_width    = [frame_width] + [0] * 24,
        no_of_ccd            = no_of_ccd,
        spectral_frame_width = frame_width * no_of_ccd,
        ccd_frame_width      = frame_width,
        no_of_spectra        = 1,
    )

    spec_headers = [[SpecHeader(no_of_frames=no_of_frames)] * no_of_ccd]

    # Distribute flat frames into [spectrum][ccd] structure
    idx = 0
    frames = []
    ccd_frames = []
    for j in range(no_of_ccd):
        arr_list = []
        for f in range(no_of_frames):
            arr_list.append(all_frames[idx])
            idx += 1
        ccd_frames.append(np.stack(arr_list))
    frames.append(ccd_frames)

    return SDXFile(
        file_path              = str(path),
        spark_info             = si,
        spec_headers           = spec_headers,
        frames                 = frames,
        is_burn_set_available  = False,
        is_frame_width_compatible = (si.spectral_frame_width >= SLAVE_TOTAL_SPECTRAL_WIDTH),
    )


# ---------------------------------------------------------------------------
# Convenience utilities
# ---------------------------------------------------------------------------

def merge_frames(sdx: SDXFile) -> SDXFile:
    """
    Average all frames within each (spectrum, CCD) in-place.
    After merging, no_of_frames = 1 for all spectra/CCDs.
    Returns the same SDXFile (mutated) for convenience.
    """
    for i in range(sdx.spark_info.no_of_spectra):
        for j in range(sdx.spark_info.no_of_ccd):
            arr = sdx.frames[i][j]         # shape (n_frames, pixels)
            sdx.frames[i][j] = arr.mean(axis=0, keepdims=True)
            sdx.spec_headers[i][j].no_of_frames = 1
    return sdx


def get_pixel_intensity(spectrum: np.ndarray,
                        pixel_loc: int,
                        range_min: int,
                        range_max: int) -> float:
    """
    Sum pixel counts in a window around an emission line.

    Args:
        spectrum:  1-D array of pixel counts (one CCD channel).
        pixel_loc: Centre pixel of the emission line.
        range_min: Start offset (relative to pixel_loc, usually negative).
        range_max: End offset (relative to pixel_loc, usually positive).
    Returns:
        Summed intensity in the window (float).
    """
    lo = max(0, pixel_loc + range_min)
    hi = min(len(spectrum), pixel_loc + range_max + 1)
    return float(spectrum[lo:hi].sum())
