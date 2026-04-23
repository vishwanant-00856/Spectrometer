"""
calibration.py — Intensity Ratio (IR) extraction and calibration curve fitting.

Key concepts:
    - Each CCD pixel maps to a wavelength corresponding to one or more element
      emission lines.
    - For each element, a peak window [pixel_loc+range_min, pixel_loc+range_max]
      is summed to get the analyte intensity.
    - The reference element (usually the matrix base, e.g. Fe) gives the
      reference intensity in the same way.
    - IR = analyte_intensity / reference_intensity
    - A calibration curve maps IR → known certified concentration (Conc).
    - During analysis, measured IR is inverted through the curve to get Conc.

Drift correction (SUS / standardisation):
    corrected_ir = measured_ir * (sus_ir_cal / sus_ir_now)
    where sus_ir_cal = IR of the SUS at calibration time
          sus_ir_now = IR of the SUS measured just before analysis

Curve equation types (EqnType):
    1 = Linear:    Conc = a + b*IR
    2 = Quadratic: Conc = a + b*IR + c*IR²
    3 = Cubic:     Conc = a + b*IR + c*IR² + d*IR³
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from sdx_reader import SDXFile, get_pixel_intensity


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PixelInfo:
    """Defines where to measure a single element's emission line on the CCD."""
    element_id:       int
    element_symbol:   str
    element_pixel_id: int
    base_id:          int
    ccd_no:           int        # which CCD (0-based index)
    pixel_loc:        int        # centre pixel on that CCD
    range_min:        int        # start offset (usually negative or 0)
    range_max:        int        # end offset (usually positive)
    noise_min:        int = 0
    noise_max:        int = 0
    wavelength:       float = 0.0


@dataclass
class SampleIR:
    """IR values computed for one CRM / SUS sample across all sparks."""
    sample_id:    int
    sample_name:  str
    spark_irs:    list[float]    # one IR per spark (= one per spectrum in file)
    mean_ir:      float = 0.0
    std_ir:       float = 0.0

    def __post_init__(self):
        if self.spark_irs:
            arr = np.asarray(self.spark_irs, dtype=float)
            self.mean_ir = float(arr.mean())
            self.std_ir  = float(arr.std())


@dataclass
class CurvePoint:
    """One (Conc, IR) point on a calibration curve."""
    sample_id:   int
    sample_name: str
    conc:        float
    ir:          float
    included:    bool = True     # can be excluded (outlier rejection)


@dataclass
class CalibrationCurve:
    """
    Fitted calibration curve for one element in one matrix.
    Converts IR → Concentration.
    """
    element_pixel_id: int
    ref_pixel_id:     int
    eq_type:          int                   # 1=linear, 2=quadratic, 3=cubic
    coefficients:     list[float]           # polyfit coefficients [a, b, ...] highest degree first
    points:           list[CurvePoint] = field(default_factory=list)
    rmse:             float = 0.0
    conc_low:         float = 0.0
    conc_high:        float = 100.0

    def coefficients_json(self) -> str:
        return json.dumps(self.coefficients)

    @staticmethod
    def from_json(coef_json: str, eq_type: int, **kw) -> "CalibrationCurve":
        coef = json.loads(coef_json)
        return CalibrationCurve(coefficients=coef, eq_type=eq_type, **kw)

    def predict_conc(self, ir: float) -> float:
        """Convert measured IR to concentration using the fitted polynomial."""
        return float(np.polyval(self.coefficients, ir))

    def predict_ir(self, conc: float) -> float:
        """Invert the curve: given Conc return expected IR (for display)."""
        # Create a fine grid and interpolate
        ir_grid = np.linspace(0, 1e6, 100_000)
        conc_grid = np.polyval(self.coefficients, ir_grid)
        idx = np.argmin(np.abs(conc_grid - conc))
        return float(ir_grid[idx])


# ---------------------------------------------------------------------------
# Intensity extraction
# ---------------------------------------------------------------------------

def extract_intensity(sdx: SDXFile,
                      pixel_info: PixelInfo,
                      spectrum_idx: int) -> float:
    """
    Extract peak intensity for one element from one spark (spectrum_idx).

    Computes mean spectrum for the relevant CCD channel, then sums the
    pixel window defined by pixel_info.
    """
    ccd_idx = pixel_info.ccd_no
    mean_sp = sdx.mean_spectrum(spectrum_idx, ccd_idx)
    return get_pixel_intensity(mean_sp,
                               pixel_info.pixel_loc,
                               pixel_info.range_min,
                               pixel_info.range_max)


def compute_ir(analyte_intensity: float,
               reference_intensity: float) -> float:
    """IR = analyte / reference.  Returns 0 if reference is zero."""
    if reference_intensity <= 0:
        return 0.0
    return analyte_intensity / reference_intensity


def compute_sample_irs(sdx: SDXFile,
                       analyte_pixel: PixelInfo,
                       ref_pixel: PixelInfo) -> list[float]:
    """
    Compute IR for every spark in the SDX file.

    Returns a list of IR values, one per spectrum (spark).
    """
    irs = []
    for spark_idx in range(sdx.spark_info.no_of_spectra):
        a_int = extract_intensity(sdx, analyte_pixel, spark_idx)
        r_int = extract_intensity(sdx, ref_pixel,     spark_idx)
        irs.append(compute_ir(a_int, r_int))
    return irs


def compute_dark_corrected_intensity(sdx_sample: SDXFile,
                                     sdx_dark:   SDXFile,
                                     pixel_info: PixelInfo,
                                     spectrum_idx: int) -> float:
    """
    Subtract dark background before computing peak intensity.
    dark is subtracted pixel-by-pixel before summing the window.
    """
    ccd_idx    = pixel_info.ccd_no
    sample_sp  = sdx_sample.mean_spectrum(spectrum_idx, ccd_idx)
    dark_sp    = sdx_dark.mean_spectrum(min(spectrum_idx,
                                            sdx_dark.spark_info.no_of_spectra - 1),
                                        ccd_idx)
    corrected  = np.maximum(sample_sp - dark_sp, 0.0)
    return get_pixel_intensity(corrected,
                               pixel_info.pixel_loc,
                               pixel_info.range_min,
                               pixel_info.range_max)


# ---------------------------------------------------------------------------
# SUS / drift correction
# ---------------------------------------------------------------------------

def standardise_ir(measured_ir: float,
                   sus_ir_now:  float,
                   sus_ir_cal:  float) -> float:
    """
    Correct measured IR for instrument drift using a SUS (Standard Unit Sample).

    corrected_ir = measured_ir × (sus_ir_cal / sus_ir_now)
    """
    if sus_ir_now <= 0:
        return measured_ir
    return measured_ir * (sus_ir_cal / sus_ir_now)


# ---------------------------------------------------------------------------
# Curve fitting
# ---------------------------------------------------------------------------

def fit_calibration_curve(curve_points: list[CurvePoint],
                           eq_type: int = 1) -> CalibrationCurve:
    """
    Fit a polynomial calibration curve to (IR, Conc) pairs.

    np.polyfit convention: coefficients[0] × IR^deg + ... + coefficients[-1]
    (highest degree first — use np.polyval to evaluate)

    Args:
        curve_points: list of CurvePoint (only included=True points used)
        eq_type:      1=linear, 2=quadratic, 3=cubic
    Returns:
        CalibrationCurve with fitted coefficients and RMSE.
    """
    active = [p for p in curve_points if p.included]
    if len(active) < 2:
        raise ValueError("Need at least 2 calibration points to fit a curve.")

    degree = eq_type   # eq_type 1→deg 1, 2→deg 2, 3→deg 3
    ir_vals   = np.asarray([p.ir   for p in active], dtype=float)
    conc_vals = np.asarray([p.conc for p in active], dtype=float)

    # Fit: Conc = f(IR)
    coef = np.polyfit(ir_vals, conc_vals, deg=degree)

    # Compute RMSE
    predicted = np.polyval(coef, ir_vals)
    rmse = float(np.sqrt(np.mean((predicted - conc_vals) ** 2)))

    return CalibrationCurve(
        element_pixel_id = active[0].sample_id if active else 0,   # placeholder
        ref_pixel_id     = 0,
        eq_type          = eq_type,
        coefficients     = coef.tolist(),
        points           = curve_points,
        rmse             = rmse,
        conc_low         = float(conc_vals.min()),
        conc_high        = float(conc_vals.max()),
    )


def exclude_outliers(curve_points: list[CurvePoint],
                     sigma_threshold: float = 3.0,
                     eq_type: int = 1) -> list[CurvePoint]:
    """
    Iteratively exclude points whose residuals exceed sigma_threshold × RMSE.
    Returns the same list with `included` flags updated.
    """
    points = [p for p in curve_points]   # shallow copy
    for p in points:
        p.included = True

    for _ in range(5):   # max 5 iterations
        active = [p for p in points if p.included]
        if len(active) < 3:
            break
        ir   = np.asarray([p.ir   for p in active])
        conc = np.asarray([p.conc for p in active])
        coef = np.polyfit(ir, conc, deg=eq_type)
        pred = np.polyval(coef, ir)
        resid = np.abs(pred - conc)
        threshold = sigma_threshold * resid.std()
        excluded_any = False
        for p, r in zip(active, resid):
            if r > threshold:
                p.included = False
                excluded_any = True
        if not excluded_any:
            break

    return points


# ---------------------------------------------------------------------------
# Analysis (apply calibration to an unknown sample)
# ---------------------------------------------------------------------------

def analyse_sample(sdx: SDXFile,
                   analyte_pixel: PixelInfo,
                   ref_pixel:     PixelInfo,
                   curve:         CalibrationCurve,
                   sus_ir_cal:    float = 0.0,
                   sus_ir_now:    float = 0.0) -> dict:
    """
    Compute concentration of one element in each spark of an SDX file.

    Returns a dict with:
        spark_concs: list[float]   — concentration per spark
        mean_conc:   float
        std_conc:    float
        mean_ir:     float
    """
    spark_irs   = compute_sample_irs(sdx, analyte_pixel, ref_pixel)

    # Apply drift correction if SUS data available
    if sus_ir_cal > 0 and sus_ir_now > 0:
        spark_irs = [standardise_ir(ir, sus_ir_now, sus_ir_cal) for ir in spark_irs]

    spark_concs = [curve.predict_conc(ir) for ir in spark_irs]
    arr = np.asarray(spark_concs)

    return {
        "spark_irs":   spark_irs,
        "spark_concs": spark_concs,
        "mean_conc":   float(arr.mean()),
        "std_conc":    float(arr.std()),
        "mean_ir":     float(np.mean(spark_irs)),
    }


# ---------------------------------------------------------------------------
# Persistence helpers (convert DB rows to domain objects)
# ---------------------------------------------------------------------------

def pixel_info_from_row(row) -> PixelInfo:
    """Build a PixelInfo from a setElementPixelInfo DB row."""
    return PixelInfo(
        element_id        = row["ElementID"],
        element_symbol    = "",           # join from setElementInfo if needed
        element_pixel_id  = row["ElementPixelID"],
        base_id           = row["BaseID"],
        ccd_no            = row["CCDNo"],
        pixel_loc         = row["PixelLocation"],
        range_min         = row["RangeMin"],
        range_max         = row["RangeMax"],
        noise_min         = row.get("NoiseMin", 0) or 0,
        noise_max         = row.get("NoiseMax", 0) or 0,
        wavelength        = row.get("Wavelength", 0.0) or 0.0,
    )


def curve_from_db(row, points: list[CurvePoint]) -> CalibrationCurve:
    """Build a CalibrationCurve from a calCurveEquation DB row."""
    coef = json.loads(row["EqnCoef"])
    return CalibrationCurve(
        element_pixel_id = row["ElementPixelID"],
        ref_pixel_id     = row["RefPixelID"],
        eq_type          = row["EqnType"],
        coefficients     = coef,
        points           = points,
        rmse             = row.get("RMSE", 0.0) or 0.0,
        conc_low         = row.get("ConcLow", 0.0) or 0.0,
        conc_high        = row.get("ConcHigh", 100.0) or 100.0,
    )
