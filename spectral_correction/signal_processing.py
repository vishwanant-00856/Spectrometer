"""
spectral_correction/signal_processing.py
Savitzky-Golay filter, cross-correlation, cubic spline, statistics.
Mirrors SignalProcessing.cs exactly.
"""
import numpy as np
from scipy.interpolate import CubicSpline as _SciCubic
from scipy.signal import savgol_filter

from .config import cfg


# ── Savitzky-Golay smoothing ─────────────────────────────────────────────────

def savitzky_golay(data: np.ndarray,
                   half_win: int = -1,
                   poly: int = -1) -> np.ndarray:
    """
    Savitzky-Golay smoothing using scipy (mirrors boundary-clamp in C# version).
    half_win=-1 → use cfg.smooth_half_win, poly=-1 → use cfg.smooth_poly.
    """
    if half_win < 0: half_win = cfg.smooth_half_win
    if poly    < 0: poly     = cfg.smooth_poly
    window = 2 * half_win + 1
    if len(data) < window:
        return data.copy()
    return savgol_filter(data, window_length=window,
                         polyorder=poly, mode="nearest")


# ── Cubic spline ─────────────────────────────────────────────────────────────

class CubicSplineInterp:
    """
    Not-a-knot cubic spline (matches scipy CubicSpline default).
    Extrapolates beyond knot range.
    """
    def __init__(self, x: np.ndarray, y: np.ndarray):
        order = np.argsort(x)
        self._cs = _SciCubic(x[order], y[order], bc_type="not-a-knot",
                             extrapolate=True)

    def evaluate(self, xi: float) -> float:
        return float(self._cs(xi))

    def evaluate_many(self, xs: np.ndarray) -> np.ndarray:
        return self._cs(xs).astype(float)

    def find_max_position(self, xlo: float, xhi: float,
                          grid_points: int = 2000) -> float:
        """Sub-pixel maximum via dense grid evaluation."""
        xs = np.linspace(xlo, xhi, grid_points)
        ys = self._cs(xs)
        return float(xs[np.argmax(ys)])


# ── Cross-correlation ─────────────────────────────────────────────────────────

def cross_correlate(ref: np.ndarray, tgt: np.ndarray):
    """
    Full normalised cross-correlation.
    Returns (xcorr, lags) where lags are the physical offsets
    matching the C# sign convention:
        peak at lag=L means ref[i] ≈ tgt[i+L] → tgt_pos − ref_pos = +L

    NOTE: np.correlate(ref, tgt) computes Σ ref[n]*tgt[n−lag], so the
    numpy lag at the peak equals −(physical offset). We negate the lags
    array here so callers always see the correct physical sign.
    """
    n = len(ref)
    r_norm = (ref - ref.mean()) / (ref.std() + 1e-10)
    t_norm = (tgt - tgt.mean()) / (tgt.std() + 1e-10)
    xc   = np.correlate(r_norm, t_norm, mode="full")
    # Negate: numpy lag L → physical offset −L; we want physical offset
    lags = -np.arange(-(n - 1), n)
    return xc, lags


def estimate_global_offset(ref_int: np.ndarray, tgt_int: np.ndarray,
                            max_lag: int = -1):
    """
    Find the global pixel offset (tgt_pos − ref_pos) via cross-correlation.
    Returns (offset: int, quality: float).
    """
    if max_lag < 0: max_lag = cfg.max_xcorr_lag
    xc, lags = cross_correlate(ref_int, tgt_int)
    window   = np.abs(lags) <= max_lag
    best_idx = np.argmax(np.where(window, xc, -np.inf))
    return int(lags[best_idx]), float(xc[best_idx] / len(ref_int))


# ── Statistics helpers ────────────────────────────────────────────────────────

def pearson(a: np.ndarray, b: np.ndarray) -> float:
    n   = min(len(a), len(b))
    a, b = a[:n], b[:n]
    am, bm = a.mean(), b.mean()
    num = ((a - am) * (b - bm)).sum()
    den = np.sqrt(((a - am) ** 2).sum() * ((b - bm) ** 2).sum())
    return float(num / den) if den > 0 else 0.0


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a ** 2)))
