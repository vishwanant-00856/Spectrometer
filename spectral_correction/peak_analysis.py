"""
spectral_correction/peak_analysis.py
Peak detection, xcorr-guided matching, 3-stage outlier rejection.
Mirrors PeakAnalysis.cs exactly.
"""
import numpy as np
from scipy.stats import t as _t_dist

from .config import cfg
from .models import Peak, PeakMatch
from .signal_processing import (savitzky_golay, CubicSplineInterp,
                                  estimate_global_offset)


# ── Peak detection ────────────────────────────────────────────────────────────

def detect_peaks(pixels: np.ndarray, intensities: np.ndarray) -> list:
    """
    Detect peaks: SG-smooth → local-max search → sub-pixel cubic refinement.
    Returns list[Peak] sorted by position.
    """
    smoothed  = savitzky_golay(intensities)
    spec_max  = smoothed.max() if len(smoothed) else 0.0
    thresh    = max(cfg.min_abs_intensity,
                    cfg.min_rel_peak_height * spec_max)
    left_lim  = pixels[0]  + cfg.ignore_edge_left
    right_lim = pixels[-1] - cfg.ignore_edge_right
    n = len(smoothed)

    peak_idxs = []
    for i in range(n):
        if pixels[i] < left_lim or pixels[i] > right_lim:
            continue
        if smoothed[i] < thresh:
            continue
        lo = max(0, i - cfg.peak_search_win)
        hi = min(n - 1, i + cfg.peak_search_win)
        if smoothed[i] >= smoothed[lo:hi + 1].max():
            peak_idxs.append(i)

    results = []
    for idx in peak_idxs:
        lo  = max(0, idx - cfg.sub_pix_win)
        hi  = min(n - 1, idx + cfg.sub_pix_win)
        cnt = hi - lo + 1
        if cnt >= 4:
            try:
                wp = pixels[lo:hi + 1]
                wi = smoothed[lo:hi + 1]
                cs  = CubicSplineInterp(wp, wi)
                pos = cs.find_max_position(float(wp[0]), float(wp[-1]))
            except Exception:
                pos = float(pixels[idx])
        else:
            pos = float(pixels[idx])
        results.append(Peak(pos, float(smoothed[idx])))

    results.sort(key=lambda p: p.position)
    return results


# ── Peak matching ─────────────────────────────────────────────────────────────

def match_peaks(ref_peaks: list, tgt_peaks: list,
                ref_int: np.ndarray = None, tgt_int: np.ndarray = None,
                max_dist: int = -1, search_tol: int = -1) -> list:
    """
    Cross-correlation guided peak matching.
    Returns list[PeakMatch].
    """
    if max_dist   < 0: max_dist   = cfg.max_match_distance
    if search_tol < 0: search_tol = cfg.xcorr_search_tol

    # Guided match via global xcorr offset
    if ref_int is not None and tgt_int is not None:
        global_off, _ = estimate_global_offset(ref_int, tgt_int)
        guided = _greedy_match(ref_peaks, tgt_peaks, search_tol,
                               use_expected=True, global_offset=global_off)
        if len(guided) >= cfg.min_peaks_required:
            return guided

    # Fallback: nearest-neighbour
    return _greedy_match(ref_peaks, tgt_peaks, max_dist,
                         use_expected=False, global_offset=0)


def _greedy_match(ref_peaks: list, tgt_peaks: list,
                  tolerance: int, use_expected: bool,
                  global_offset: int) -> list:
    available = list(range(len(tgt_peaks)))
    matched   = []
    for rp in ref_peaks:
        expected = rp.position + global_offset if use_expected else rp.position
        best_idx  = -1
        best_dist = tolerance + 1.0
        for j in available:
            d = abs(tgt_peaks[j].position - expected)
            if d < best_dist:
                best_dist = d
                best_idx  = j
        if best_idx >= 0 and best_dist <= tolerance:
            tp = tgt_peaks[best_idx]
            matched.append(PeakMatch(rp.position, rp.amplitude,
                                     tp.position, tp.amplitude))
            available.remove(best_idx)
    return matched


# ── Outlier rejection ─────────────────────────────────────────────────────────

def reject_outliers(ref_positions: np.ndarray,
                    offsets: np.ndarray) -> np.ndarray:
    """3-stage pipeline: Iglewicz-Hoaglin → Grubbs → Cluster. Returns bool mask."""
    mask = _iglewicz_hoaglin(offsets)
    mask &= _grubbs_test(offsets)
    mask  = _cluster_elimination(ref_positions, offsets, mask)
    return mask


def _iglewicz_hoaglin(values: np.ndarray,
                      threshold: float = None) -> np.ndarray:
    """MAD-based modified Z-score (inlier = True)."""
    if threshold is None: threshold = cfg.ih_threshold
    med   = np.median(values)
    mad   = np.median(np.abs(values - med))
    if mad == 0:
        return np.ones(len(values), dtype=bool)
    z = 0.6745 * np.abs(values - med) / mad
    return z <= threshold


def _grubbs_test(values: np.ndarray, alpha: float = None) -> np.ndarray:
    """Iterative Grubbs test (inlier = True)."""
    if alpha is None: alpha = cfg.grubbs_alpha
    mask = np.ones(len(values), dtype=bool)
    while True:
        inlier_vals = values[mask]
        n = inlier_vals.sum() if inlier_vals.dtype == bool else len(inlier_vals)
        n = int(mask.sum())
        if n < 3:
            break
        mean = inlier_vals.mean()
        std  = inlier_vals.std(ddof=1)
        if std == 0:
            break
        g_all    = np.where(mask, np.abs(values - mean) / std, -np.inf)
        max_idx  = int(np.argmax(g_all))
        max_g    = float(g_all[max_idx])
        # Critical value (Grubbs)
        t_crit = float(_t_dist.ppf(1.0 - alpha / (2 * n), n - 2))
        g_crit = ((n - 1) / np.sqrt(n)) * np.sqrt(
            t_crit ** 2 / (n - 2 + t_crit ** 2))
        if max_g > g_crit:
            mask[max_idx] = False
        else:
            break
    return mask


def _cluster_elimination(ref_pos: np.ndarray, offsets: np.ndarray,
                          mask: np.ndarray, gap: float = None) -> np.ndarray:
    """
    Remove inliers isolated from the main offset cluster.
    Consecutive inliers sorted by ref_pos are 'connected' if |offset diff| < gap.
    """
    if gap is None: gap = cfg.cluster_gap
    result    = mask.copy()
    inlier_idx = np.where(mask)[0]
    if len(inlier_idx) < 2:
        return result

    order      = inlier_idx[np.argsort(ref_pos[inlier_idx])]
    off_sorted = offsets[order]
    n          = len(order)

    connected = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if abs(off_sorted[i + 1] - off_sorted[i]) < gap:
            connected[i]     = True
            connected[i + 1] = True

    for j in range(n):
        if not connected[j]:
            result[order[j]] = False

    return result
