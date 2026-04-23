"""
spectral_correction/correction_engine.py
Selectable Step A (pixel) + Step B (intensity) correction pipeline.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.stats import t as _t_dist

from .config import cfg
from .models import CorrectionResult
from .signal_processing import (
    CubicSplineInterp,
    estimate_global_offset,
    savitzky_golay,
)
from .peak_analysis import detect_peaks, match_peaks, reject_outliers


PIXEL_METHOD_LABELS = {
    "A1_PkSpline": "A1 - Peak Spline",
    "A2_DTW": "A2 - DTW",
}

INTENSITY_METHOD_LABELS = {
    "B1_YCorr": "B1 - Y Correction",
    "B2_Envelope": "B2 - Sensitivity Envelope",
    "B3_PkSpline": "B3 - Peak PCHIP Spline",
    "B4_PxRatio": "B4 - Pixel-wise Ratio",
}


def extract_spectrum(sdx_file, ccd_index: int, spark_index: int,
                     trim_left: int = -1, trim_right: int = -1):
    """
    Extract trimmed intensity array + 1-indexed pixel array for one (CCD, Spark).
    Uses the existing sdx_reader.SDXFile structure.
    Returns (pixels: np.ndarray, intensities: np.ndarray).
    """
    if trim_left < 0:
        trim_left = cfg.pixel_trim_left
    if trim_right < 0:
        trim_right = cfg.pixel_trim_right

    si = sdx_file.spark_info
    fw = si.effective_frame_width(ccd_index)

    raw = sdx_file.frames[spark_index][ccd_index]
    intensities_full = raw.mean(axis=0)

    n_active = fw - trim_left - trim_right
    intensities = intensities_full[trim_left: trim_left + n_active].copy()
    pixels = np.arange(1, n_active + 1, dtype=float)
    return pixels, intensities


def apply_pixel_shift(tgt_pixels: np.ndarray, tgt_int: np.ndarray,
                      all_pixels: np.ndarray,
                      dense_offsets: np.ndarray) -> np.ndarray:
    cs = CubicSplineInterp(tgt_pixels, tgt_int)
    lookup = all_pixels + dense_offsets
    shifted = cs.evaluate_many(lookup)
    return np.clip(shifted, 0, None)


def _unpack_matches(matched: list):
    ref_pos = np.array([m.ref_pos for m in matched], dtype=float)
    offsets = np.array([m.tgt_pos - m.ref_pos for m in matched], dtype=float)
    ref_amps = np.array([m.ref_amp for m in matched], dtype=float)
    tgt_amps = np.array([m.tgt_amp for m in matched], dtype=float)
    return ref_pos, offsets, ref_amps, tgt_amps


def _empty_bool(size: int = 0) -> np.ndarray:
    return np.array([False] * size, dtype=bool)


def _build_peak_diagnostics(ref_peaks: list, tgt_peaks: list,
                            ref_int: np.ndarray, tgt_int: np.ndarray):
    matched = match_peaks(ref_peaks, tgt_peaks, ref_int, tgt_int)
    if not matched:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            _empty_bool(),
        )

    ref_pos, offsets, ref_amps, tgt_amps = _unpack_matches(matched)
    inlier_mask = reject_outliers(ref_pos, offsets) if len(ref_pos) else _empty_bool()
    return ref_pos, offsets, ref_amps, tgt_amps, inlier_mask


def pixel_correct_peak_spline(ref_px, ref_int, tgt_px, tgt_int, all_pixels,
                              dtw_window: int = -1):
    """
    A1: Peak matching + cubic spline with wide-xcorr pre-shift for large drifts.
    """
    if dtw_window < 0:
        dtw_window = cfg.dtw_window

    ref_peaks = detect_peaks(ref_px, ref_int)
    tgt_peaks = detect_peaks(tgt_px, tgt_int)
    global_off, _ = estimate_global_offset(ref_int, tgt_int, max_lag=cfg.wide_xcorr_lag)

    cs_tgt = CubicSplineInterp(tgt_px.astype(float), tgt_int)
    if abs(global_off) > dtw_window:
        pre_shift = float(global_off)
        work_tgt = np.clip(cs_tgt.evaluate_many(all_pixels.astype(float) + pre_shift), 0, None)
        tgt_peaks_work = detect_peaks(ref_px, work_tgt)
    else:
        pre_shift = 0.0
        work_tgt = tgt_int
        tgt_peaks_work = tgt_peaks

    matched = match_peaks(ref_peaks, tgt_peaks_work, ref_int, work_tgt,
                          search_tol=cfg.xcorr_search_tol)
    if len(matched) < cfg.min_peaks_required:
        dense_offsets = np.full(len(all_pixels), pre_shift, dtype=float)
        shift_corr = np.clip(cs_tgt.evaluate_many(all_pixels.astype(float) + pre_shift), 0, None)
        return {
            "ref_peaks": ref_peaks,
            "tgt_peaks": tgt_peaks,
            "ref_pos": np.array([], dtype=float),
            "offsets": np.array([], dtype=float),
            "ref_amps": np.array([], dtype=float),
            "tgt_amps": np.array([], dtype=float),
            "inlier_mask": _empty_bool(),
            "dense_offsets": dense_offsets,
            "shift_corr": shift_corr,
        }

    ref_pos, raw_offsets, ref_amps, tgt_amps = _unpack_matches(matched)
    inlier_mask = reject_outliers(ref_pos, raw_offsets)
    if int(inlier_mask.sum()) < cfg.min_peaks_required:
        dense_offsets = np.full(len(all_pixels), pre_shift, dtype=float)
        shift_corr = np.clip(cs_tgt.evaluate_many(all_pixels.astype(float) + pre_shift), 0, None)
        return {
            "ref_peaks": ref_peaks,
            "tgt_peaks": tgt_peaks,
            "ref_pos": ref_pos,
            "offsets": raw_offsets,
            "ref_amps": ref_amps,
            "tgt_amps": tgt_amps,
            "inlier_mask": inlier_mask,
            "dense_offsets": dense_offsets,
            "shift_corr": shift_corr,
        }

    cp = ref_pos[inlier_mask]
    co = raw_offsets[inlier_mask]
    spline_offsets = CubicSplineInterp(cp, co).evaluate_many(all_pixels.astype(float))

    off_mean = float(co.mean())
    off_std = max(float(co.std()), 0.5)
    spline_offsets = np.clip(
        spline_offsets,
        off_mean - 3.0 * off_std,
        off_mean + 3.0 * off_std,
    )

    dense_offsets = pre_shift + spline_offsets
    shift_corr = np.clip(cs_tgt.evaluate_many(all_pixels.astype(float) + dense_offsets), 0, None)
    return {
        "ref_peaks": ref_peaks,
        "tgt_peaks": tgt_peaks,
        "ref_pos": ref_pos,
        "offsets": raw_offsets,
        "ref_amps": ref_amps,
        "tgt_amps": tgt_amps,
        "inlier_mask": inlier_mask,
        "dense_offsets": dense_offsets,
        "shift_corr": shift_corr,
    }


def _local_dtw_rect(s1n, s2n, r0, c0, r1, c1):
    nr = r1 - r0 + 1
    nc = c1 - c0 + 1
    if nr <= 0 or nc <= 0:
        return [(r0, c0)]

    sub1 = s1n[r0:r1 + 1]
    sub2 = s2n[c0:c1 + 1]
    n, m = len(sub1), len(sub2)
    inf = 1e18
    dist = np.full((n, m), inf)

    for i in range(n):
        for j in range(m):
            cost = float((sub1[i] - sub2[j]) ** 2)
            if i == 0 and j == 0:
                dist[i, j] = cost
                continue
            cands = []
            if i > 0:
                cands.append(dist[i - 1, j])
            if j > 0:
                cands.append(dist[i, j - 1])
            if i > 0 and j > 0:
                cands.append(dist[i - 1, j - 1])
            dist[i, j] = cost + min(cands)

    path = []
    i, j = n - 1, m - 1
    while i > 0 or j > 0:
        path.append((i + r0, j + c0))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            step = int(np.argmin([dist[i - 1, j - 1], dist[i - 1, j], dist[i, j - 1]]))
            if step == 0:
                i -= 1
                j -= 1
            elif step == 1:
                i -= 1
            else:
                j -= 1
    path.append((r0, c0))
    path.reverse()
    return path


def _coarse_dtw(s1n, s2n, window=28):
    n, m = len(s1n), len(s2n)
    inf = 1e18
    dist = np.full((n, m), inf)
    dist[0, 0] = float((s1n[0] - s2n[0]) ** 2)
    for i in range(n):
        j0 = max(0, i - window)
        j1 = min(m - 1, i + window)
        for j in range(j0, j1 + 1):
            cost = float((s1n[i] - s2n[j]) ** 2)
            if i == 0 and j == 0:
                dist[i, j] = cost
                continue
            cands = []
            if i > 0 and dist[i - 1, j] < inf:
                cands.append(dist[i - 1, j])
            if j > 0 and dist[i, j - 1] < inf:
                cands.append(dist[i, j - 1])
            if i > 0 and j > 0 and dist[i - 1, j - 1] < inf:
                cands.append(dist[i - 1, j - 1])
            if cands:
                dist[i, j] = cost + min(cands)

    path = []
    i, j = n - 1, m - 1
    while i > 0 or j > 0:
        path.append((i, j))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            step = int(np.argmin([dist[i - 1, j - 1], dist[i - 1, j], dist[i, j - 1]]))
            if step == 0:
                i -= 1
                j -= 1
            elif step == 1:
                i -= 1
            else:
                j -= 1
    path.append((0, 0))
    path.reverse()
    return path


def _project_path(path_c, ds, n_ref, n_tgt):
    fine = []
    for ic, jc in path_c:
        i_f = min(ic * ds + ds // 2, n_ref - 1)
        j_f = min(jc * ds + ds // 2, n_tgt - 1)
        fine.append((i_f, j_f))

    fine[0] = (0, 0)
    fine[-1] = (n_ref - 1, n_tgt - 1)

    clean = [fine[0]]
    for pair in fine[1:]:
        if pair[0] >= clean[-1][0] and pair[1] >= clean[-1][1] and pair != clean[-1]:
            clean.append(pair)
    if clean[-1] != (n_ref - 1, n_tgt - 1):
        clean.append((n_ref - 1, n_tgt - 1))
    return clean


def _derive_anchors(path, tau):
    def bisect_path(sub_path):
        if len(sub_path) <= 1:
            return list(sub_path)
        a1, a2 = sub_path[0], sub_path[-1]
        if (a2[0] - a1[0] + 1) * (a2[1] - a1[1] + 1) <= tau:
            return [a1, a2]
        mid = sub_path[len(sub_path) // 2]
        left = bisect_path(sub_path[:len(sub_path) // 2 + 1])
        right = bisect_path(sub_path[len(sub_path) // 2:])
        return left[:-1] + right if left and right else [a1, mid, a2]

    return bisect_path(path)


def pixel_correct_dtw(ref_px, ref_int, tgt_px, tgt_int, all_pixels,
                      window: int = -1, tau: int = -1, downsample: int = -1):
    """
    A2: Memory-restricted multiscale DTW with optional xcorr pre-shift.
    """
    if window < 0:
        window = cfg.dtw_window
    if tau < 0:
        tau = cfg.dtw_tau
    if downsample < 0:
        downsample = cfg.dtw_downsample
    downsample = max(int(downsample), 1)

    n_ref = len(ref_int)
    n_tgt = len(tgt_int)

    ref_peaks = detect_peaks(ref_px, ref_int)
    tgt_peaks = detect_peaks(tgt_px, tgt_int)
    ref_pos, offsets, ref_amps, tgt_amps, inlier_mask = _build_peak_diagnostics(
        ref_peaks, tgt_peaks, ref_int, tgt_int
    )

    global_off, _ = estimate_global_offset(ref_int, tgt_int, max_lag=cfg.wide_xcorr_lag)
    cs_tgt = CubicSplineInterp(tgt_px.astype(float), tgt_int)
    if abs(global_off) > window:
        pre_shift = float(global_off)
        work_tgt = np.clip(cs_tgt.evaluate_many(all_pixels.astype(float) + pre_shift), 0, None)
    else:
        pre_shift = 0.0
        work_tgt = tgt_int.copy()

    s1 = savitzky_golay(ref_int)
    s2 = savitzky_golay(work_tgt)
    s1n = (s1 - s1.mean()) / (s1.std() + 1e-10)
    s2n = (s2 - s2.mean()) / (s2.std() + 1e-10)

    s1c = s1n[::downsample]
    s2c = s2n[::downsample]
    win_c = max(3, int(window) // downsample + 3)
    path_c = _coarse_dtw(s1c, s2c, window=win_c)
    path_f = _project_path(path_c, downsample, n_ref, n_tgt)

    anchors = _derive_anchors(path_f, tau)
    if anchors[0] != (0, 0):
        anchors.insert(0, (0, 0))
    if anchors[-1] != (n_ref - 1, n_tgt - 1):
        anchors.append((n_ref - 1, n_tgt - 1))

    rect_paths = []
    for k in range(len(anchors) - 1):
        a1 = anchors[k]
        a2 = anchors[k + 1]
        rect_paths.append(_local_dtw_rect(s1n, s2n, a1[0], a1[1], a2[0], a2[1]))

    refine_paths = []
    for k in range(len(rect_paths) - 1):
        hk = rect_paths[k][len(rect_paths[k]) // 2]
        hk1 = rect_paths[k + 1][len(rect_paths[k + 1]) // 2]
        if hk[0] <= hk1[0] and hk[1] <= hk1[1]:
            refine_paths.append((hk, hk1, _local_dtw_rect(s1n, s2n, hk[0], hk[1], hk1[0], hk1[1])))

    final_path = list(rect_paths[0])
    for path in rect_paths[1:]:
        final_path.extend(path[1:])

    for hk, hk1, refined in refine_paths:
        try:
            i0 = next(idx for idx, pair in enumerate(final_path) if pair == hk)
            i1 = next(idx for idx, pair in enumerate(final_path) if pair == hk1)
        except StopIteration:
            continue
        if i0 < i1:
            final_path = final_path[:i0] + refined + final_path[i1 + 1:]

    clean = [final_path[0]]
    for pair in final_path[1:]:
        if pair != clean[-1]:
            clean.append(pair)

    r2t = np.zeros(n_ref, dtype=float)
    cnt = np.zeros(n_ref, dtype=float)
    for ri, ti in clean:
        if 0 <= ri < n_ref:
            r2t[ri] += ti
            cnt[ri] += 1.0

    visible = cnt > 0
    r2t[visible] /= cnt[visible]
    if not visible.all():
        xi = np.where(visible)[0]
        yi = r2t[visible]
        fi = interp1d(xi, yi, bounds_error=False, fill_value=(yi[0], yi[-1]))
        r2t[~visible] = fi(np.where(~visible)[0])

    dtw_offset = r2t - np.arange(n_ref, dtype=float)
    dense_offsets = pre_shift + dtw_offset
    shift_corr = np.clip(cs_tgt.evaluate_many(all_pixels.astype(float) + dense_offsets), 0, None)

    return {
        "ref_peaks": ref_peaks,
        "tgt_peaks": tgt_peaks,
        "ref_pos": ref_pos,
        "offsets": offsets,
        "ref_amps": ref_amps,
        "tgt_amps": tgt_amps,
        "inlier_mask": inlier_mask,
        "dense_offsets": dense_offsets,
        "shift_corr": shift_corr,
    }


def intensity_correct_ycorrection(ref, drift, region_px: int = -1,
                                  low: float = -1.0, high: float = -1.0,
                                  tol: float = -1.0):
    if region_px < 0:
        region_px = cfg.ycorr_region_px
    if low < 0:
        low = cfg.ycorr_low
    if high < 0:
        high = cfg.ycorr_high
    if tol < 0:
        tol = cfg.ycorr_tol

    n = len(ref)
    corrected = drift.copy().astype(float)
    factors = []
    regions = []

    start = 0
    while start < n:
        end = min(start + region_px, n)
        ref_region = ref[start:end].copy().astype(float)
        drift_region = drift[start:end].copy().astype(float)
        ref_region[np.isnan(ref_region)] = 1.0
        drift_region[np.isnan(drift_region)] = 1.0

        lo = float(low)
        hi = float(high)
        best_factor = 1.0
        best_region = drift_region.copy()

        for _ in range(64):
            cl = drift_region * lo
            ch = drift_region * hi
            ref_min = float(ref_region.min())
            dl = cl - float(cl.min()) + ref_min
            dh = ch - float(ch.min()) + ref_min
            el = float(np.sqrt(np.sum((ref_region - dl) ** 2)))
            eh = float(np.sqrt(np.sum((ref_region - dh) ** 2)))
            mid = (lo + hi) / 2.0
            if el <= eh:
                best_factor = lo
                best_region = dl
                hi = mid
            else:
                best_factor = hi
                best_region = dh
                lo = mid
            if abs(hi - lo) <= tol:
                break

        corrected[start:end] = best_region
        factors.append(best_factor)
        regions.append((start, end))
        start = end

    dense_factors = np.ones(n, dtype=float)
    ctrl_px = []
    for (start, end), factor in zip(regions, factors):
        dense_factors[start:end] = factor
        ctrl_px.append((start + end - 1) / 2.0 + 1.0)

    return {
        "final_corr": np.clip(corrected, 0, None),
        "dense_factors": dense_factors,
        "ctrl_px_int": np.array(ctrl_px, dtype=float),
        "int_factors": np.array(factors, dtype=float),
        "int_diag_pos": np.array(ctrl_px, dtype=float),
        "int_diag_factors": np.array(factors, dtype=float),
        "int_diag_inlier_mask": np.ones(len(factors), dtype=bool),
    }


def intensity_correct_envelope(ref_int, shift_corr, all_pixels, sg_window: int = -1):
    if sg_window < 0:
        sg_window = cfg.envelope_sg_window

    rs = savitzky_golay(ref_int, half_win=max((sg_window - 1) // 2, 1), poly=2)
    ss = savitzky_golay(shift_corr, half_win=max((sg_window - 1) // 2, 1), poly=2)

    thresh_r = max(float(np.percentile(rs, 20)) * 3.0, float(rs.max()) * 0.01)
    thresh_s = max(float(np.percentile(ss, 20)) * 3.0, float(ss.max()) * 0.01)
    mask = (rs > thresh_r) & (ss > thresh_s)

    raw_ratio = np.where(mask, rs / (ss + 1e-6), np.nan)
    valid = ~np.isnan(raw_ratio)
    if int(valid.sum()) < 20:
        dense_factors = np.ones(len(all_pixels), dtype=float)
    else:
        fi = interp1d(
            all_pixels[valid],
            raw_ratio[valid],
            bounds_error=False,
            fill_value=(raw_ratio[valid][0], raw_ratio[valid][-1]),
        )
        filled = fi(all_pixels.astype(float))
        dense_factors = savitzky_golay(
            filled,
            half_win=max((sg_window - 1) // 2, 1),
            poly=2,
        )
        dense_factors = np.clip(dense_factors, cfg.int_factor_min, cfg.int_factor_max)

    return {
        "final_corr": np.clip(shift_corr * dense_factors, 0, None),
        "dense_factors": dense_factors,
        "ctrl_px_int": np.array([], dtype=float),
        "int_factors": np.array([], dtype=float),
        "int_diag_pos": np.array([], dtype=float),
        "int_diag_factors": np.array([], dtype=float),
        "int_diag_inlier_mask": _empty_bool(),
    }


def intensity_correct_pixel_ratio(ref_int, shift_corr, all_pixels):
    """
    B4: Per-pixel intensity factor from ref / shift_corr after Step A.

    Low-signal or invalid pixels are gap-filled from neighbouring valid ratios,
    and the final factor curve is clamped to the configured bounds.
    """
    ref = np.asarray(ref_int, dtype=float)
    shifted = np.asarray(shift_corr, dtype=float)
    pixels = np.asarray(all_pixels, dtype=float)
    n = len(pixels)

    if n == 0:
        return {
            "final_corr": np.array([], dtype=float),
            "dense_factors": np.array([], dtype=float),
            "ctrl_px_int": np.array([], dtype=float),
            "int_factors": np.array([], dtype=float),
            "int_diag_pos": np.array([], dtype=float),
            "int_diag_factors": np.array([], dtype=float),
            "int_diag_inlier_mask": _empty_bool(),
        }

    ref_floor = max(float(np.percentile(ref, 10)), 1.0)
    shifted_floor = max(float(np.percentile(shifted, 10)), 1.0)
    signal_floor = max(min(ref_floor, shifted_floor), 1.0)

    raw_ratio = np.full(n, np.nan, dtype=float)
    valid = (
        np.isfinite(ref) &
        np.isfinite(shifted) &
        (ref > signal_floor) &
        (shifted > signal_floor)
    )

    if int(valid.sum()) < max(20, n // 20):
        valid = np.isfinite(ref) & np.isfinite(shifted) & (shifted > 1e-6)

    raw_ratio[valid] = ref[valid] / (shifted[valid] + 1e-6)

    if int(valid.sum()) == 0:
        dense_factors = np.ones(n, dtype=float)
        return {
            "final_corr": np.clip(shifted.copy(), 0, None),
            "dense_factors": dense_factors,
            "ctrl_px_int": np.array([], dtype=float),
            "int_factors": np.array([], dtype=float),
            "int_diag_pos": np.array([], dtype=float),
            "int_diag_factors": np.array([], dtype=float),
            "int_diag_inlier_mask": _empty_bool(),
        }

    dense_factors = np.ones(n, dtype=float)
    dense_factors[valid] = np.clip(raw_ratio[valid], cfg.int_factor_min, cfg.int_factor_max)

    if not valid.all():
        xi = np.where(valid)[0]
        yi = dense_factors[valid]
        if len(xi) == 1:
            dense_factors[:] = yi[0]
        else:
            fi = interp1d(xi, yi, bounds_error=False, fill_value=(yi[0], yi[-1]))
            missing = np.where(~valid)[0]
            dense_factors[missing] = fi(missing)

    dense_factors = np.clip(dense_factors, cfg.int_factor_min, cfg.int_factor_max)
    final_corr = np.clip(shifted * dense_factors, 0, None)

    valid_idx = np.where(valid)[0]
    stride = max(len(valid_idx) // 180, 1)
    diag_idx = valid_idx[::stride]
    diag_pos = pixels[diag_idx]
    diag_factors = dense_factors[diag_idx]

    return {
        "final_corr": final_corr,
        "dense_factors": dense_factors,
        "ctrl_px_int": diag_pos,
        "int_factors": diag_factors,
        "int_diag_pos": diag_pos,
        "int_diag_factors": diag_factors,
        "int_diag_inlier_mask": np.ones(len(diag_idx), dtype=bool),
    }


def _reject_factor_outliers(ctrl_px: np.ndarray, factors: np.ndarray):
    if len(factors) == 0:
        return _empty_bool()

    mask = np.ones(len(factors), dtype=bool)

    med = float(np.median(factors))
    mad = float(np.median(np.abs(factors - med)))
    if mad > 0:
        mask &= (0.6745 * np.abs(factors - med) / mad) <= cfg.ih_threshold

    while True:
        inliers = factors[mask]
        n = int(mask.sum())
        if n < 3:
            break
        mean = float(inliers.mean())
        std = float(inliers.std(ddof=1))
        if std == 0:
            break
        g_all = np.where(mask, np.abs(factors - mean) / std, -np.inf)
        max_idx = int(np.argmax(g_all))
        max_g = float(g_all[max_idx])
        t_crit = float(_t_dist.ppf(1.0 - cfg.grubbs_alpha / (2 * n), n - 2))
        g_crit = ((n - 1) / np.sqrt(n)) * np.sqrt(t_crit ** 2 / (n - 2 + t_crit ** 2))
        if max_g > g_crit:
            mask[max_idx] = False
        else:
            break

    inlier_idx = np.where(mask)[0]
    if len(inlier_idx) >= 2:
        order = inlier_idx[np.argsort(ctrl_px[inlier_idx])]
        fac_sorted = factors[order]
        connected = np.zeros(len(order), dtype=bool)
        for i in range(len(order) - 1):
            if abs(fac_sorted[i + 1] - fac_sorted[i]) < cfg.cluster_gap:
                connected[i] = True
                connected[i + 1] = True
        for j, idx in enumerate(order):
            if not connected[j]:
                mask[idx] = False

    return mask


def intensity_correct_peak_spline(ref_px, ref_int, shift_corr, all_pixels,
                                  sat_thresh: float = -1.0):
    if sat_thresh < 0:
        sat_thresh = cfg.peak_spline_sat_thresh

    ref_sm = savitzky_golay(ref_int)
    shift_sm = savitzky_golay(shift_corr)
    n = len(ref_sm)

    def find_peaks_no_sat(px, sm):
        peaks = detect_peaks(px, sm)
        return [peak for peak in peaks if peak.amplitude < sat_thresh]

    def bg_at_peak(px, sm, peak_pos, search=20):
        idx = int(np.argmin(np.abs(px.astype(float) - peak_pos)))
        ls = max(0, idx - 15 - search)
        le = max(0, idx - 15)
        hs = min(n - 1, idx + 15)
        he = min(n - 1, idx + 15 + search)
        li = ls + int(np.argmin(sm[ls:le + 1])) if le > ls else idx
        ri = hs + int(np.argmin(sm[hs:he + 1])) if he > hs else idx
        lpx = float(px[li])
        rpx = float(px[ri])
        lv = float(sm[li])
        rv = float(sm[ri])
        if rpx == lpx:
            return 0.0
        t = (peak_pos - lpx) / (rpx - lpx)
        return max(0.0, lv + t * (rv - lv))

    ref_peaks = find_peaks_no_sat(ref_px, ref_sm)
    tgt_peaks = find_peaks_no_sat(ref_px, shift_sm)
    if len(ref_peaks) < cfg.min_peaks_required or len(tgt_peaks) < cfg.min_peaks_required:
        dense_factors = np.ones(n, dtype=float)
        return {
            "final_corr": np.clip(shift_corr.copy(), 0, None),
            "dense_factors": dense_factors,
            "ctrl_px_int": np.array([], dtype=float),
            "int_factors": np.array([], dtype=float),
            "int_diag_pos": np.array([], dtype=float),
            "int_diag_factors": np.array([], dtype=float),
            "int_diag_inlier_mask": _empty_bool(),
        }

    available = list(range(len(tgt_peaks)))
    matched = []
    for ref_peak in ref_peaks:
        best_idx = -1
        best_dist = 6.0
        for j in available:
            dist = abs(tgt_peaks[j].position - ref_peak.position)
            if dist < best_dist:
                best_dist = dist
                best_idx = j
        if best_idx >= 0 and best_dist <= 5.0:
            matched.append((ref_peak, tgt_peaks[best_idx]))
            available.remove(best_idx)

    all_ctrl_px = []
    all_ctrl_fac = []
    for ref_peak, tgt_peak in matched:
        bg_r = bg_at_peak(ref_px, ref_sm, ref_peak.position)
        bg_t = bg_at_peak(ref_px, shift_sm, tgt_peak.position)
        net_r = max(ref_peak.amplitude - bg_r, 1.0)
        net_t = max(tgt_peak.amplitude - bg_t, 1.0)
        factor = net_r / net_t
        if cfg.int_factor_min <= factor <= cfg.int_factor_max:
            all_ctrl_px.append(ref_peak.position)
            all_ctrl_fac.append(factor)

    if len(all_ctrl_px) < cfg.min_peaks_required:
        dense_factors = np.ones(n, dtype=float)
        return {
            "final_corr": np.clip(shift_corr.copy(), 0, None),
            "dense_factors": dense_factors,
            "ctrl_px_int": np.array([], dtype=float),
            "int_factors": np.array([], dtype=float),
            "int_diag_pos": np.array(all_ctrl_px, dtype=float),
            "int_diag_factors": np.array(all_ctrl_fac, dtype=float),
            "int_diag_inlier_mask": _empty_bool(len(all_ctrl_px)),
        }

    int_diag_pos = np.array(all_ctrl_px, dtype=float)
    int_diag_factors = np.array(all_ctrl_fac, dtype=float)
    int_diag_inlier_mask = _reject_factor_outliers(int_diag_pos, int_diag_factors)

    in_ctrl_px = int_diag_pos[int_diag_inlier_mask]
    in_factors = int_diag_factors[int_diag_inlier_mask]
    if len(in_ctrl_px) < cfg.min_peaks_required:
        dense_factors = np.ones(n, dtype=float)
        return {
            "final_corr": np.clip(shift_corr.copy(), 0, None),
            "dense_factors": dense_factors,
            "ctrl_px_int": np.array([], dtype=float),
            "int_factors": np.array([], dtype=float),
            "int_diag_pos": int_diag_pos,
            "int_diag_factors": int_diag_factors,
            "int_diag_inlier_mask": int_diag_inlier_mask,
        }

    order = np.argsort(in_ctrl_px)
    px_sorted = in_ctrl_px[order]
    fac_sorted = in_factors[order]
    _, uniq_idx = np.unique(px_sorted.round(1), return_index=True)
    px_sorted = px_sorted[uniq_idx]
    fac_sorted = fac_sorted[uniq_idx]

    pmin = float(all_pixels[0])
    pmax = float(all_pixels[-1])
    if px_sorted[0] > pmin + cfg.spline_edge_anchor:
        px_sorted = np.r_[pmin, px_sorted]
        fac_sorted = np.r_[fac_sorted[0], fac_sorted]
    if px_sorted[-1] < pmax - cfg.spline_edge_anchor:
        px_sorted = np.r_[px_sorted, pmax]
        fac_sorted = np.r_[fac_sorted, fac_sorted[-1]]

    dense_factors = PchipInterpolator(px_sorted, fac_sorted, extrapolate=True)(all_pixels.astype(float))
    dense_factors = np.clip(dense_factors, cfg.int_factor_min, cfg.int_factor_max)

    return {
        "final_corr": np.clip(shift_corr * dense_factors, 0, None),
        "dense_factors": dense_factors,
        "ctrl_px_int": in_ctrl_px,
        "int_factors": in_factors,
        "int_diag_pos": int_diag_pos,
        "int_diag_factors": int_diag_factors,
        "int_diag_inlier_mask": int_diag_inlier_mask,
    }


def run_correction(ref_sdx, tgt_sdx, ccd_idx: int, spark_idx: int) -> CorrectionResult:
    """
    Complete correction pipeline for one (CCD, Spark) pair.
    ref_sdx / tgt_sdx are sdx_reader.SDXFile objects.
    """
    result = CorrectionResult(
        ccd_index=ccd_idx,
        spark_index=spark_idx,
        pixel_method=cfg.pixel_method,
        intensity_method=cfg.intensity_method,
    )

    try:
        ref_px, ref_int = extract_spectrum(ref_sdx, ccd_idx, spark_idx)
        tgt_px, tgt_int = extract_spectrum(tgt_sdx, ccd_idx, spark_idx)
        all_pixels = ref_px.copy()

        result.ref_pixels = ref_px
        result.ref_int = ref_int
        result.tgt_pixels = tgt_px
        result.tgt_int = tgt_int
        result.all_pixels = all_pixels

        if ref_int.max() < cfg.min_abs_intensity or tgt_int.max() < cfg.min_abs_intensity:
            result.message = "Insufficient signal"
            return result

        if cfg.pixel_method == "A1_PkSpline":
            px_result = pixel_correct_peak_spline(ref_px, ref_int, tgt_px, tgt_int, all_pixels)
        elif cfg.pixel_method == "A2_DTW":
            px_result = pixel_correct_dtw(ref_px, ref_int, tgt_px, tgt_int, all_pixels)
        else:
            raise ValueError(f"Unknown pixel method: {cfg.pixel_method}")

        result.ref_peaks = px_result["ref_peaks"]
        result.tgt_peaks = px_result["tgt_peaks"]
        result.ref_pos = px_result["ref_pos"]
        result.offsets = px_result["offsets"]
        result.ref_amps = px_result["ref_amps"]
        result.tgt_amps = px_result["tgt_amps"]
        result.inlier_mask = px_result["inlier_mask"]
        result.dense_offsets = px_result["dense_offsets"]
        result.shift_corr = px_result["shift_corr"]

        if cfg.intensity_method == "B1_YCorr":
            int_result = intensity_correct_ycorrection(ref_int, result.shift_corr)
        elif cfg.intensity_method == "B2_Envelope":
            int_result = intensity_correct_envelope(ref_int, result.shift_corr, all_pixels)
        elif cfg.intensity_method == "B3_PkSpline":
            int_result = intensity_correct_peak_spline(ref_px, ref_int, result.shift_corr, all_pixels)
        elif cfg.intensity_method == "B4_PxRatio":
            int_result = intensity_correct_pixel_ratio(ref_int, result.shift_corr, all_pixels)
        else:
            raise ValueError(f"Unknown intensity method: {cfg.intensity_method}")

        result.ctrl_px_int = int_result["ctrl_px_int"]
        result.int_factors = int_result["int_factors"]
        result.dense_factors = int_result["dense_factors"]
        result.final_corr = int_result["final_corr"]
        result.int_diag_pos = int_result["int_diag_pos"]
        result.int_diag_factors = int_result["int_diag_factors"]
        result.int_diag_inlier_mask = int_result["int_diag_inlier_mask"]
        result.status = "OK"
        result.message = (
            f"{PIXEL_METHOD_LABELS.get(result.pixel_method, result.pixel_method)} + "
            f"{INTENSITY_METHOD_LABELS.get(result.intensity_method, result.intensity_method)}"
        )

    except Exception as ex:
        result.message = str(ex)[:160]

    return result
