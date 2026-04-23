# Auto-extracted from notebook — backend computation module
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io, base64, os, warnings

import os, sys, struct, warnings
import numpy as np
from datetime import datetime, timedelta
from scipy.signal import savgol_filter, correlate
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d
from scipy.stats import t as t_dist
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.figsize":(14,5),"axes.grid":True,"grid.alpha":0.3,"font.size":11})

# ── Config defaults (overridable at runtime) ──────────────────────────
PIXEL_TRIM_LEFT      = 5
PIXEL_TRIM_RIGHT     = 5
N_ACTIVE_PIXELS      = 2038
SMOOTH_HALF_WIN      = 3
SMOOTH_POLY          = 2
IGNORE_EDGE_LEFT     = 5
IGNORE_EDGE_RIGHT    = 5
MIN_ABS_INTENSITY    = 100.0
MIN_REL_PEAK_HEIGHT  = 0.05
PEAK_SEARCH_WIN      = 15
SUB_PIX_WIN          = 5
MAX_MATCH_DISTANCE   = 25
MIN_PEAKS_REQUIRED   = 3
IH_THRESHOLD         = 3.5
GRUBBS_ALPHA         = 0.05
CLUSTER_GAP          = 3.0
DTW_WINDOW           = 25
DTW_TAU              = 50000
DTW_DOWNSAMPLE       = 8
INT_FACTOR_MIN       = 0.3
INT_FACTOR_MAX       = 3.0
MIN_CCD_MAX_INTENSITY= 50.0
YCORR_REGION_PX      = 50
YCORR_LOW            = 0.5
YCORR_HIGH           = 2.0
YCORR_TOL            = 1e-8

def _ticks_to_datetime(ticks):
    """Convert .NET DateTime ticks stored in SDX to Python datetime."""
    ticks &= 0x3FFFFFFFFFFFFFFF
    return datetime(1, 1, 1) + timedelta(microseconds=ticks // 10)


def read_sdx(filepath):
    """
    Parse a binary .sdx file.

    Returns dict with keys:
        spark_info   — metadata (CCDs, sparks, temperatures, ...)
        spec_headers — spec_headers[spark][ccd]  acquisition parameters
        spectra      — spectra[spark][ccd][frame] = float64 intensity array
        filepath     — source path
    """
    with open(filepath, "rb") as f:
        raw = f.read()
    pos = 0

    def rd(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, raw, pos)
        pos += size
        return vals

    # -- Spark info ----------------------------------------------------
    slave_fw          = rd("<25i")[:]
    ccdno             = rd("<i")[0];  no_of_ccd      = rd("<i")[0]
    spectral_fw       = rd("<i")[0];  ccd_fw         = rd("<i")[0]
    no_of_spectra     = rd("<i")[0];  spark_dt_ticks = rd("<q")[0]
    rd("<i"); rd("<f"); rd("<f"); rd("<i")          # preburn fields
    temperature       = rd("<f")[0]
    optics1_temp      = rd("<f")[0];  optics2_temp   = rd("<f")[0]
    optics3_temp      = rd("<f")[0]
    rd("<i"); rd("<i"); pos += 88                   # flags + reserved
    argon_consumption = rd("<f")[0];  total_pressure = rd("<f")[0]

    spark_info = {
        "Slave_FrameWidth": list(slave_fw), "CCDNO": ccdno,
        "NoOfCCD": no_of_ccd, "NoOfSpectra": no_of_spectra,
        "SparkDateTime": _ticks_to_datetime(spark_dt_ticks),
        "Temperature": temperature, "Optics1_Temp": optics1_temp,
        "Optics2_Temp": optics2_temp, "Optics3_Temp": optics3_temp,
        "Total_PRESSURE": total_pressure, "ArgonConsumption": argon_consumption,
    }

    # -- Per-spark, per-CCD acquisition headers ------------------------
    spec_headers = []
    for i in range(no_of_spectra):
        row = []
        for j in range(no_of_ccd):
            nof=rd("<i")[0]; exp_time=rd("<i")[0]; inductor=rd("<i")[0]
            b_volt=rd("<f")[0]; b_curr=rd("<f")[0]; b_freq=rd("<i")[0]
            actuator=bool(rd("<i")[0]); offset_v=rd("<i")[0]
            dark_sub=bool(rd("<i")[0]); time_gat=bool(rd("<i")[0])
            pos += 96
            row.append({"NoOfFrames": nof, "ExposureTime_us": exp_time,
                        "BurnVoltage": b_volt, "BurnCurrent": b_curr})
        spec_headers.append(row)

    # -- Spectral intensity arrays (float64) ---------------------------
    spectra = []
    for i in range(no_of_spectra):
        spec_ccds = []
        for j in range(no_of_ccd):
            fw = slave_fw[j]; nf = spec_headers[i][j]["NoOfFrames"]
            frames = []
            for _ in range(nf):
                nb_bytes = fw * 8
                arr = np.frombuffer(raw[pos:pos+nb_bytes], dtype="<f8").copy()
                arr = np.nan_to_num(arr, nan=0.0)
                pos += nb_bytes; frames.append(arr)
            spec_ccds.append(frames)
        spectra.append(spec_ccds)

    return {"spark_info": spark_info, "spec_headers": spec_headers,
            "spectra": spectra, "filepath": str(filepath)}


print("read_sdx() defined.")


# ======================================================================
# S4a — Extraction & Smoothing
# ======================================================================

def extract_spectrum(sdx_data, ccd_index, spark_index,
                     trim_left=PIXEL_TRIM_LEFT, trim_right=PIXEL_TRIM_RIGHT):
    """
    Extract active pixels from one CCD/spark.
    Raw frame = 2048 px.  Left/right trim = 5 px each.  Active = 2038 px.
    Returns 1-indexed pixel numbers (1 ... 2038) and their intensities.
    """
    fw  = sdx_data["spark_info"]["Slave_FrameWidth"][ccd_index]
    raw = sdx_data["spectra"][spark_index][ccd_index][0]
    n   = fw - trim_left - trim_right
    return np.arange(1, n+1, dtype=int), raw[trim_left:trim_left+n].copy()


def smooth_spectrum(intensities, half_win=SMOOTH_HALF_WIN, poly=SMOOTH_POLY):
    """Savitzky-Golay smoothing. Preserves peak positions better than moving average."""
    return savgol_filter(intensities, window_length=2*half_win+1, polyorder=poly)


# ======================================================================
# S4b — Peak Detection & XCorr-Guided Matching
# ======================================================================

def detect_peaks(pixels, intensities):
    """
    Detect spectral emission peaks with sub-pixel refinement.

    Steps:
      1. Smooth (SG window=7) to reduce noise
      2. Find local maxima within ±15 px above intensity threshold
      3. Refine each peak to sub-pixel accuracy via cubic spline over ±5 px

    Returns list of (sub-pixel position, smoothed amplitude), sorted by position.
    """
    smoothed  = smooth_spectrum(intensities)
    n         = len(smoothed)
    spec_max  = smoothed.max()
    threshold = max(MIN_ABS_INTENSITY, MIN_REL_PEAK_HEIGHT * spec_max)
    left_lim  = pixels[0]  + IGNORE_EDGE_LEFT
    right_lim = pixels[-1] - IGNORE_EDGE_RIGHT

    peak_idxs = []
    for i in range(n):
        if pixels[i] < left_lim or pixels[i] > right_lim: continue
        if smoothed[i] < threshold: continue
        lo = max(0, i - PEAK_SEARCH_WIN)
        hi = min(n-1, i + PEAK_SEARCH_WIN)
        if smoothed[i] == smoothed[lo:hi+1].max():
            peak_idxs.append(i)

    results = []
    for idx in peak_idxs:
        lo = max(0, idx - SUB_PIX_WIN)
        hi = min(n-1, idx + SUB_PIX_WIN)
        wp = pixels[lo:hi+1].astype(float)
        wi = smoothed[lo:hi+1]
        if len(wp) >= 4:
            try:
                cs   = CubicSpline(wp, wi)
                fine = np.linspace(wp[0], wp[-1], 2000)
                pos  = float(fine[np.argmax(cs(fine))])
            except Exception:
                pos  = float(pixels[idx])
        else:
            pos = float(pixels[idx])
        results.append((pos, float(smoothed[idx])))

    results.sort(key=lambda x: x[0])
    return results


def estimate_global_offset(ref_int, tgt_int, max_lag=50):
    """
    Estimate the global pixel shift via cross-correlation.

    Sign convention: correlate(ref, tgt) peaks at lag=L  ->  ref[i] ~ tgt[i+L]
    =>  tgt_pos - ref_pos = -L  =>  global_offset = -xcorr_lag

    Returns (offset_pixels, quality).
    """
    rn = (ref_int - ref_int.mean()) / (ref_int.std() + 1e-10)
    tn = (tgt_int - tgt_int.mean()) / (tgt_int.std() + 1e-10)
    xc = correlate(rn, tn, mode="full")
    n  = len(ref_int); c = n - 1
    lags   = np.arange(-(n-1), n)
    window = xc[c-max_lag : c+max_lag+1]
    xcorr_lag = int(lags[c-max_lag : c+max_lag+1][np.argmax(window)])
    return -xcorr_lag, float(np.max(window)) / n


def match_peaks(ref_peaks, tgt_peaks, ref_int=None, tgt_int=None,
                max_dist=MAX_MATCH_DISTANCE, search_tol=10):
    """
    XCorr-guided peak matching (falls back to nearest-neighbour).

    Guided strategy:
        Estimate global offset via cross-correlation, then search for each
        ref peak's match near (ref_pos + global_offset) within search_tol.
        This prevents wrong-neighbour grabs on large-offset CCDs
        (e.g. CCD 14 has -23 px offset — plain nearest-neighbour fails).

    Fallback: plain nearest-neighbour within max_dist.
    """
    if ref_int is not None and tgt_int is not None:
        global_offset, _ = estimate_global_offset(ref_int, tgt_int)
        available = list(range(len(tgt_peaks)))
        matched   = []
        for rpos, ramp in ref_peaks:
            expected = rpos + global_offset
            bi, bd   = None, search_tol + 1
            for j in available:
                d = abs(tgt_peaks[j][0] - expected)
                if d < bd: bd, bi = d, j
            if bi is not None and bd <= search_tol:
                matched.append((rpos, ramp, tgt_peaks[bi][0], tgt_peaks[bi][1]))
                available.remove(bi)
        if len(matched) >= MIN_PEAKS_REQUIRED:
            return matched

    available = list(range(len(tgt_peaks)))
    matched   = []
    for rpos, ramp in ref_peaks:
        bi, bd = None, max_dist + 1
        for j in available:
            d = abs(rpos - tgt_peaks[j][0])
            if d < bd: bd, bi = d, j
        if bi is not None and bd <= max_dist:
            matched.append((rpos, ramp, tgt_peaks[bi][0], tgt_peaks[bi][1]))
            available.remove(bi)
    return matched


def compute_offsets(matched_peaks):
    """Unpack matched list -> (ref_positions, offsets, ref_amps, tgt_amps)."""
    rp = np.array([m[0] for m in matched_peaks])
    ra = np.array([m[1] for m in matched_peaks])
    tp = np.array([m[2] for m in matched_peaks])
    ta = np.array([m[3] for m in matched_peaks])
    return rp, tp - rp, ra, ta


# ======================================================================
# S4c — 3-Stage Outlier Rejection
# ======================================================================

def iglewicz_hoaglin(values, threshold=IH_THRESHOLD):
    """
    Stage 1 — Iglewicz-Hoaglin modified Z-score (MAD-based).
    More robust than standard Z-score when outliers skew mean/std.
    Modified Z = 0.6745 x |x - median| / MAD  > threshold -> outlier.
    """
    values = np.asarray(values, float)
    median = np.median(values)
    mad    = np.median(np.abs(values - median))
    if mad == 0: return np.ones(len(values), bool)
    return (0.6745 * np.abs(values - median) / mad) <= threshold


def grubbs_test(values, alpha=GRUBBS_ALPHA):
    """
    Stage 2 — Iterative Grubbs test.
    Repeatedly removes the most extreme point until none exceeds the
    critical value at significance level alpha. Requires >= 3 points.
    """
    values = np.asarray(values, float)
    mask   = np.ones(len(values), bool)
    while True:
        inliers = values[mask]; n = len(inliers)
        if n < 3: break
        mean, std = inliers.mean(), inliers.std(ddof=1)
        if std == 0: break
        g = np.abs(values - mean) / std; g[~mask] = -1
        mi = np.argmax(g)
        tc = t_dist.ppf(1 - alpha/(2*n), df=n-2)
        gc = ((n-1)/np.sqrt(n)) * np.sqrt(tc**2/(n-2+tc**2))
        if g[mi] > gc: mask[mi] = False
        else: break
    return mask


def cluster_elimination(ref_positions, offsets, mask, gap=CLUSTER_GAP):
    """
    Stage 3 — Cluster elimination.
    Remove inlier peaks not connected to the main offset cluster.
    Two adjacent peaks (sorted by ref position) are connected if their
    offset values differ by < gap px. Isolated peaks are removed.
    """
    mask  = mask.copy()
    ii    = np.where(mask)[0]
    if len(ii) < 2: return mask
    order = ii[np.argsort(ref_positions[ii])]
    ofs   = offsets[order]
    conn  = np.zeros(len(order), bool)
    for i in range(len(order)-1):
        if abs(ofs[i+1] - ofs[i]) < gap:
            conn[i] = conn[i+1] = True
    for j, oi in enumerate(order):
        if not conn[j]: mask[oi] = False
    return mask


def reject_outliers(ref_positions, offsets):
    """Run 3-stage pipeline: IH -> Grubbs -> Cluster. Returns inlier boolean mask."""
    m = iglewicz_hoaglin(offsets)
    m = m & grubbs_test(offsets)
    return cluster_elimination(ref_positions, offsets, m)


def build_dense_offsets(ref_positions, offsets, inlier_mask, all_pixels):
    """Cubic spline through inlier (ref_pos, offset) control points -> dense array."""
    cp = ref_positions[inlier_mask]; co = offsets[inlier_mask]
    order = np.argsort(cp)
    return CubicSpline(cp[order], co[order], extrapolate=True)(all_pixels.astype(float))


# ======================================================================
# S4d — Pixel Correction Method A1: Peak Matching + Cubic Spline
# ======================================================================

def pixel_correct_peak_spline(ref_px, ref_int, tgt_px, tgt_int, all_pixels,
                               dtw_window=DTW_WINDOW):
    """
    Method A1: Pixel correction via peak matching + cubic spline.

    Pipeline:
      Step 1  SG smooth both spectra
      Step 2  Detect peaks (sub-pixel refined)
      Step 3  Wide XCorr (max_lag=200) -> true global offset
              If |offset| > dtw_window: pre-shift target to bring residual near 0
              (Fixes CCD 16 which has -71 px offset, beyond dtw_window=25)
      Step 4  XCorr-guided peak matching (search near ref_pos + residual_guide)
      Step 5  Raw offsets = tgt_pos - ref_pos per matched peak pair
      Step 6  3-stage outlier rejection (IH -> Grubbs -> Cluster)
      Step 7  Cubic spline through inlier (ref_px, offset) control points
              Clamped to mean +- 3*std to prevent edge extrapolation blowup
              (Without clamp, CCD 16 reached +223 px at right edge)
      Step 8  total_offset = pre_shift + spline_residual
      Step 9  shift_corr[i] = Target_Spline(i + total_offset[i]), clamp >= 0
    """
    ref_peaks = detect_peaks(ref_px, ref_int)
    tgt_peaks = detect_peaks(tgt_px, tgt_int)

    # Wide XCorr: max_lag=200 catches any offset including CCD 16 (-71 px)
    rn = (ref_int - ref_int.mean()) / (ref_int.std() + 1e-10)
    tn = (tgt_int - tgt_int.mean()) / (tgt_int.std() + 1e-10)
    xc     = correlate(rn, tn, mode="full")
    c_idx  = len(ref_int) - 1
    lags   = np.arange(-200, 201)
    global_off = -int(lags[np.argmax(xc[c_idx-200 : c_idx+201])])

    cs_tgt = CubicSpline(tgt_px.astype(float), tgt_int, extrapolate=True)

    # Pre-shift only if offset exceeds dtw_window
    # Most CCDs: |offset| <= 23 px -> no pre-shift, guide_off = global_off
    # CCD 16:    |offset| = 71 px  -> pre-shift, guide_off = 0
    if abs(global_off) > dtw_window:
        pre_shift      = global_off
        ti_shifted     = np.clip(cs_tgt(all_pixels.astype(float) + pre_shift), 0, None)
        tgt_peaks_work = detect_peaks(ref_px, ti_shifted)
        guide_off      = 0
    else:
        pre_shift      = 0
        ti_shifted     = tgt_int
        tgt_peaks_work = tgt_peaks
        guide_off      = global_off

    matched = match_peaks(ref_peaks, tgt_peaks_work,
                          ref_int   = ref_int,
                          tgt_int   = ti_shifted if pre_shift != 0 else tgt_int,
                          search_tol = 10)

    if len(matched) < MIN_PEAKS_REQUIRED:
        sc = np.clip(cs_tgt(all_pixels.astype(float) + pre_shift), 0, None)
        return sc, np.full(len(all_pixels), float(pre_shift)), np.array([]),                np.array([]), np.array([], bool), ref_peaks, tgt_peaks, matched

    ref_pos, raw_offsets, ref_amps, tgt_amps = compute_offsets(matched)
    inlier_mask = reject_outliers(ref_pos, raw_offsets)

    if inlier_mask.sum() < MIN_PEAKS_REQUIRED:
        sc = np.clip(cs_tgt(all_pixels.astype(float) + pre_shift), 0, None)
        return sc, np.full(len(all_pixels), float(pre_shift)), ref_pos, raw_offsets,                inlier_mask, ref_peaks, tgt_peaks, matched

    # Cubic spline + clamp to prevent extrapolation blowup
    cp    = ref_pos[inlier_mask]
    co    = raw_offsets[inlier_mask]
    order = np.argsort(cp)
    spline_offsets = CubicSpline(cp[order], co[order], extrapolate=True)(
        all_pixels.astype(float))

    off_mean = co.mean()
    off_std  = max(co.std(), 0.5)    # minimum 0.5 px tolerance
    spline_offsets = np.clip(spline_offsets,
                             off_mean - 3 * off_std,
                             off_mean + 3 * off_std)

    total_offsets = pre_shift + spline_offsets
    shift_corr    = np.clip(cs_tgt(all_pixels.astype(float) + total_offsets), 0, None)

    return shift_corr, total_offsets, ref_pos, raw_offsets, inlier_mask,            ref_peaks, tgt_peaks, matched

# ----------------------------------------------------------------
# Helper: local DTW on a rectangular submatrix [r0:r1, c0:c1]
# No Sakoe-Chiba band needed -- the rectangle IS the constraint.
# Called by MrMsDTW Step 1 and Step 2.
# ----------------------------------------------------------------
def _local_dtw_rect(s1n, s2n, r0, c0, r1, c1):
    """
    DTW on submatrix s1n[r0:r1+1], s2n[c0:c1+1].
    Returns path as list of (row, col) in FULL index space.
    Memory cost: (r1-r0+1) * (c1-c0+1) cells = O(tau).
    """
    nr = r1-r0+1; nc = c1-c0+1
    if nr <= 0 or nc <= 0: return [(r0, c0)]
    sub1 = s1n[r0:r1+1]; sub2 = s2n[c0:c1+1]
    n, m = len(sub1), len(sub2); INF = 1e18
    D = np.full((n, m), INF)
    for i in range(n):
        for j in range(m):
            cost = (sub1[i]-sub2[j])**2
            if i == 0 and j == 0: D[i,j] = cost; continue
            cands = []
            if i > 0:           cands.append(D[i-1, j])
            if j > 0:           cands.append(D[i, j-1])
            if i > 0 and j > 0: cands.append(D[i-1, j-1])
            D[i,j] = cost + min(cands)
    path = []; i, j = n-1, m-1
    while i > 0 or j > 0:
        path.append((i+r0, j+c0))
        if i == 0: j -= 1
        elif j == 0: i -= 1
        else:
            s = np.argmin([D[i-1,j-1], D[i-1,j], D[i,j-1]])
            if s == 0: i -= 1; j -= 1
            elif s == 1: i -= 1
            else: j -= 1
    path.append((r0, c0)); path.reverse()
    return path


def _coarse_dtw(s1n, s2n, window=28):
    """Standard DTW with Sakoe-Chiba band for the coarse LEVEL C."""
    n, m = len(s1n), len(s2n); INF = 1e18
    D = np.full((n, m), INF); D[0,0] = (s1n[0]-s2n[0])**2
    for i in range(n):
        for j in range(max(0,i-window), min(m-1,i+window)+1):
            cost = (s1n[i]-s2n[j])**2
            if i == 0 and j == 0: D[i,j] = cost; continue
            cands = []
            if i > 0 and D[i-1,j]   < INF: cands.append(D[i-1,j])
            if j > 0 and D[i,j-1]   < INF: cands.append(D[i,j-1])
            if i > 0 and j > 0 and D[i-1,j-1] < INF: cands.append(D[i-1,j-1])
            if cands: D[i,j] = cost + min(cands)
    path = []; i, j = n-1, m-1
    while i > 0 or j > 0:
        path.append((i,j))
        if i == 0: j -= 1
        elif j == 0: i -= 1
        else:
            s = np.argmin([D[i-1,j-1], D[i-1,j], D[i,j-1]])
            if s == 0: i -= 1; j -= 1
            elif s == 1: i -= 1
            else: j -= 1
    path.append((0,0)); path.reverse()
    return path


def _project_path(path_c, ds, N, M):
    """
    Project coarse warping path to fine resolution.
    Coarse index ic -> fine center ic*ds + ds//2 (clamped to [0, N-1]).
    Enforces boundary conditions (0,0) and (N-1,M-1).
    """
    fine = []
    for (ic, jc) in path_c:
        i_f = min(ic*ds + ds//2, N-1)
        j_f = min(jc*ds + ds//2, M-1)
        fine.append((i_f, j_f))
    fine[0]  = (0, 0)
    fine[-1] = (N-1, M-1)
    # Remove duplicates, keep monotone
    clean = [fine[0]]
    for p in fine[1:]:
        if p[0] >= clean[-1][0] and p[1] >= clean[-1][1] and p != clean[-1]:
            clean.append(p)
    if clean[-1] != (N-1, M-1):
        clean.append((N-1, M-1))
    return clean


def _derive_anchors(path, tau):
    """
    Recursively bisect path until every consecutive anchor pair spans
    a rectangle of at most tau cells  (R(A) <= tau in the paper).

    R(A) = max_k  (row_k+1 - row_k + 1) * (col_k+1 - col_k + 1)

    Algorithm: start with [first, last], halve the sub-path at its
    center until the rectangle of each pair satisfies the constraint.
    """
    def bisect(sub):
        if len(sub) <= 1: return list(sub)
        a1, a2 = sub[0], sub[-1]
        if (a2[0]-a1[0]+1)*(a2[1]-a1[1]+1) <= tau:
            return [a1, a2]
        mid   = sub[len(sub)//2]
        left  = bisect(sub[:len(sub)//2+1])
        right = bisect(sub[len(sub)//2:])
        return left[:-1] + right   # avoid duplicating mid
    return bisect(path)


def pixel_correct_dtw(ref_int, tgt_int, tgt_pixels, all_pixels,
                      window=DTW_WINDOW, tau=50000, downsample=8):
    """
    Method A2: Pixel correction using Memory-Restricted Multiscale DTW.

    Implements MrMsDTW from:
        Pratzlich, Driedger, Muller -- ICASSP 2016
        "Memory-Restricted Multiscale Dynamic Time Warping"

    Why MrMsDTW instead of standard DTW?
    -----------------------------------------------
    Standard DTW builds a cost matrix of size N x M.
    For our spectra (N = M = 2038):
        Memory  = 2038 x 2038 x 8 bytes = 33 MB per CCD x Spark
        Runtime = O(N x window)

    MrMsDTW with tau = 50000:
        Memory  = tau x 8 bytes = 0.40 MB per CCD  (83x reduction)
        Runtime ~ 8x faster (measured on OES data)
        Accuracy ~ 99.9% cells agree with standard DTW (paper Table 2)

    Algorithm (2 levels):
    -----------------------------------------------
    LEVEL C -- Coarse:
        Downsample both signals by factor `downsample` (default 8)
        Run standard DTW with Sakoe-Chiba band on small matrix
        -> warping path P*_C  (~255 x 255 cells)

    LEVEL F -- Fine (the MrMsDTW improvement):
        Project P*_C to full resolution -> P_F
        Derive anchor sequence A from P_F such that R(A) <= tau
        (recursively bisect P_F until all rectangles fit in tau cells)

        Step 1: For each consecutive anchor pair (a_k, a_{k+1})
                run local DTW in that rectangle
                -> local paths Q_1 ... Q_{K-1}

        Step 2: At each internal anchor junction, the transition was
                forced -- re-refine using centers of Q_k and Q_{k+1}
                as new anchor pair
                -> refined paths Q'_1 ... Q'_{K-2}

        Step 3: Concatenate Q_k and Q'_k into final warping path P*_F

    Also includes XCorr pre-shift for large offsets (e.g. CCD 16: -71px).
    """
    N = len(ref_int); M = len(tgt_int)

    # ---- XCorr pre-shift (handles offsets > DTW_WINDOW) ----------------
    rn = (ref_int - ref_int.mean()) / (ref_int.std() + 1e-10)
    tn = (tgt_int - tgt_int.mean()) / (tgt_int.std() + 1e-10)
    xc     = correlate(rn, tn, mode="full")
    c_idx  = N - 1
    lags   = np.arange(-200, 201)
    global_off = -int(lags[np.argmax(xc[c_idx-200 : c_idx+201])])

    cs_tgt = CubicSpline(tgt_pixels.astype(float), tgt_int, extrapolate=True)
    if abs(global_off) > window:
        pre_shift = global_off
        ti_work   = np.clip(cs_tgt(all_pixels.astype(float) + pre_shift), 0, None)
    else:
        pre_shift = 0
        ti_work   = tgt_int.copy()

    # Normalise for DTW cost matrix
    s1  = smooth_spectrum(ref_int)
    s2  = smooth_spectrum(ti_work)
    s1n = (s1 - s1.mean()) / (s1.std() + 1e-10)
    s2n = (s2 - s2.mean()) / (s2.std() + 1e-10)

    # ---- LEVEL C: Coarse DTW on downsampled signals --------------------
    s1c = s1n[::downsample]; s2c = s2n[::downsample]
    win_c = max(3, window//downsample + 3)
    path_c = _coarse_dtw(s1c, s2c, window=win_c)

    # ---- Project coarse path to fine level ----------------------------
    path_f = _project_path(path_c, downsample, N, M)

    # ---- Derive anchor sequence A such that R(A) <= tau ---------------
    anchors = _derive_anchors(path_f, tau)
    if anchors[0]  != (0, 0):    anchors.insert(0, (0, 0))
    if anchors[-1] != (N-1, M-1): anchors.append((N-1, M-1))
    K = len(anchors)

    # ---- Step 1: Local DTW in each rectangle --------------------------
    Q = []
    for k in range(K-1):
        a1 = anchors[k]; a2 = anchors[k+1]
        Q.append(_local_dtw_rect(s1n, s2n, a1[0], a1[1], a2[0], a2[1]))

    # ---- Step 2: Re-refine at anchor junctions ------------------------
    Q_prime = []
    for k in range(K-2):
        hk   = Q[k][len(Q[k])//2]       # center of Q_k
        hk1  = Q[k+1][len(Q[k+1])//2]   # center of Q_{k+1}
        if hk[0] <= hk1[0] and hk[1] <= hk1[1]:
            rp = _local_dtw_rect(s1n, s2n, hk[0], hk[1], hk1[0], hk1[1])
            Q_prime.append((k, rp, hk, hk1))

    # ---- Step 3: Concatenate ------------------------------------------
    final_path = list(Q[0])
    for k in range(1, K-1):
        final_path.extend(Q[k][1:])     # skip first (= end of previous)

    # Apply Step 2 refinements
    for k, rp, hk, hk1 in Q_prime:
        try:
            i0 = next(i for i,p in enumerate(final_path) if p == hk)
            i1 = next(i for i,p in enumerate(final_path) if p == hk1)
            if i0 < i1:
                final_path = final_path[:i0] + rp + final_path[i1+1:]
        except StopIteration:
            pass

    # Remove consecutive duplicates
    clean = [final_path[0]]
    for p in final_path[1:]:
        if p != clean[-1]: clean.append(p)

    # ---- Convert path -> dense offset map -> corrected spectrum -------
    n = len(all_pixels)
    r2t = np.zeros(n); cnt = np.zeros(n)
    for ri, ti in clean:
        if ri < n: r2t[ri] += ti; cnt[ri] += 1
    vis = cnt > 0; r2t[vis] /= cnt[vis]
    if not vis.all():
        xi = np.where(vis)[0]; yi = r2t[vis]
        fi = interp1d(xi, yi, bounds_error=False, fill_value=(yi[0], yi[-1]))
        r2t[~vis] = fi(np.where(~vis)[0])
    dtw_offset = r2t - np.arange(n)

    total_offset = pre_shift + dtw_offset
    shift_corr   = np.clip(cs_tgt(all_pixels.astype(float) + total_offset), 0, None)
    return shift_corr, total_offset

def intensity_correct_ycorrection(ref, drift, region_px, low, high, tol):
    """
    Y Correction: bisection intensity correction.

    Exact Python translation of ProcessAIS() from the C# firmware
    (frmCopyCalibrationByST.cs). Applied after pixel correction.

    For each pixel region of width region_px, find scale factor Y in [low, high]
    minimising RMS(ref, driftxY - min(driftxY) + min(ref)).

    Steps per region
    -----------------
    B1  Scale drift at both bounds: Dxlow, Dxhigh
    B2  Find region minimums: min(ref), min(Dxlow), min(Dxhigh)
    B3  Baseline shift: D_corr = DxY - min(DxY) + min(ref)
        -> aligns the minimum of the corrected drift to the reference minimum
        -> corrects DC baseline offset between instruments
    B4  RMS error at low and high
    B5  Narrow bracket: move the bound with larger RMS inward (bisection step)
    B6  Convergence: |high - low| <= tol  (~50 iterations from [0.5, 2.0])
    C   Apply winning factor to this region; advance to next region

    Why region_px = 50?
        Tested against 100, 200, 300, 500, 2038 px across all 16 CCDs x 5 sparks.
        50 px wins on every CCD — finer regions better capture element-specific
        sensitivity variation between instruments.

    Returns  corrected (1-D), factors (list), regions (list of (start, end))
    """
    n         = len(ref)
    n_regions = n // region_px + (1 if n % region_px > 0 else 0)
    corrected = drift.copy().astype(float)
    factors, regions = [], []
    start, end = 0, region_px

    for _ in range(n_regions):
        end = min(end, n)
        R = ref[start:end].copy().astype(float);   R[np.isnan(R)] = 1.0
        D = drift[start:end].copy().astype(float); D[np.isnan(D)] = 1.0
        lo, hi = low, high
        Dl = D.copy(); Dh = D.copy()

        while lo <= hi:
            Cl = D * lo; Ch = D * hi                   # B1
            rm = R.min(); ml = Cl.min(); mh = Ch.min() # B2
            Dl = Cl - ml + rm                          # B3 baseline shift at low
            Dh = Ch - mh + rm                          # B3 baseline shift at high
            el = np.sqrt(np.sum((R - Dl)**2))          # B4
            eh = np.sqrt(np.sum((R - Dh)**2))          # B4
            mid = (lo + hi) / 2.0
            if el < eh: hi = mid  # B5 low side better -> shrink from high
            else:       lo = mid  # B5 high side better -> shrink from low
            if abs(hi - lo) <= tol or lo == hi: break  # B6

        # C — pick winning side
        if lo < hi: factor, corr_region = lo, Dl
        else:       factor, corr_region = hi, Dh
        corrected[start:end] = corr_region
        factors.append(factor); regions.append((start, end))
        start = end; remaining = n - end
        end = end + (remaining if remaining < region_px else region_px)
        if start >= n: break

    return corrected, factors, regions


# ======================================================================
# S4g — Intensity Correction Method B2: Sensitivity Envelope
# ======================================================================

def intensity_correct_envelope(ref_int, shift_corr, all_pixels, sg_window=51):
    """
    Sensitivity Envelope intensity correction.

    Computes the smooth sensitivity ratio across the CCD:
        envelope = smooth(ref) / smooth(shifted_target)

    This extracts the low-frequency detector sensitivity variation,
    ignoring per-element peak-ratio noise.

    Two passes of Savitzky-Golay (window=51) are applied:
      Pass 1: suppress individual peak variation before computing ratio
      Pass 2: smooth the ratio curve to get the final envelope

    Returns dense_factors (1-D), clamped to [INT_FACTOR_MIN, INT_FACTOR_MAX].
    """
    rs = savgol_filter(ref_int,    window_length=51, polyorder=2)
    ss = savgol_filter(shift_corr, window_length=51, polyorder=2)

    thresh_r = max(np.percentile(rs, 20) * 3, rs.max() * 0.01)
    thresh_s = max(np.percentile(ss, 20) * 3, ss.max() * 0.01)
    mask      = (rs > thresh_r) & (ss > thresh_s)

    raw_ratio = np.where(mask, rs / (ss + 1e-6), np.nan)
    valid     = ~np.isnan(raw_ratio)
    if valid.sum() < 20:
        return np.ones(len(all_pixels))

    fi     = interp1d(all_pixels[valid], raw_ratio[valid], bounds_error=False,
                      fill_value=(raw_ratio[valid][0], raw_ratio[valid][-1]))
    filled = fi(all_pixels.astype(float))
    w      = min(sg_window, len(filled) // 4 * 2 - 1)
    w      = max(w - (w % 2 == 0), 51)
    envelope = savgol_filter(filled, window_length=w, polyorder=2)
    return np.clip(envelope, INT_FACTOR_MIN, INT_FACTOR_MAX)


# ======================================================================
# S4h — Utility
# ======================================================================

def pearson_correlation(a, b):
    """Pearson r between two arrays (uses shorter length)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n    = min(len(a), len(b)); a, b = a[:n], b[:n]
    num  = np.sum((a - a.mean()) * (b - b.mean()))
    den  = np.sqrt(np.sum((a - a.mean())**2) * np.sum((b - b.mean())**2))
    return float(num / den) if den > 0 else 0.0


def cross_correlation_lag(ref, target, max_lag=20):
    """Residual xcorr lag after pixel correction. Should be 0 after good correction."""
    r = np.asarray(ref,    float); r = (r - r.mean()) / (r.std() + 1e-10)
    t = np.asarray(target, float); t = (t - t.mean()) / (t.std() + 1e-10)
    n  = len(r); xc = correlate(r, t, mode="full"); c = n - 1
    lags = np.arange(-(n-1), n)
    xclag = int(lags[c-max_lag:c+max_lag+1][np.argmax(xc[c-max_lag:c+max_lag+1])])
    return -xclag, xc


print("All core functions defined (S4a–S4h).")


def intensity_correct_peak_spline(ref_px, ref_int, shift_corr, all_pixels,
                                   sat_thresh=60000):
    """
    Method B3: Intensity correction via peak matching + PCHIP spline.

    Pipeline:
      Step 1  SG smooth ref and pixel-corrected target
      Step 2  Detect peaks, exclude saturated (>60000 counts)
      Step 3  Match peaks tight +-5 px (already pixel-aligned after Step A)
      Step 4  Background correction per peak pair:
              bg = linear baseline from local minima left and right of peak
              net_ref[k] = ref_amp[k] - bg_ref[k]
              net_tgt[k] = tgt_amp[k] - bg_tgt[k]
      Step 5  factor[k] = net_ref[k] / net_tgt[k]
      Step 6  3-stage outlier rejection (IH -> Grubbs -> Cluster)
      Step 7  PCHIP spline through inlier (ref_px, factor) control points
              (PCHIP is monotone -- no overshoot between knots)
      Step 8  Final[i] = ShiftCorr[i] x factor[i], clamp >= 0
    """
    rs = smooth_spectrum(ref_int)
    ss = smooth_spectrum(shift_corr)
    n  = len(rs)

    def find_peaks_no_sat(px, sm):
        thresh = max(MIN_ABS_INTENSITY, MIN_REL_PEAK_HEIGHT * sm.max())
        idxs = []
        for i in range(n):
            if px[i] < px[0]+IGNORE_EDGE_LEFT or px[i] > px[-1]-IGNORE_EDGE_RIGHT: continue
            if sm[i] < thresh or sm[i] >= sat_thresh: continue
            lo = max(0, i-PEAK_SEARCH_WIN); hi = min(n-1, i+PEAK_SEARCH_WIN)
            if sm[i] == sm[lo:hi+1].max(): idxs.append(i)
        results = []
        for idx in idxs:
            lo = max(0, idx-SUB_PIX_WIN); hi = min(n-1, idx+SUB_PIX_WIN)
            wp = px[lo:hi+1].astype(float); wi = sm[lo:hi+1]
            if len(wp) >= 4:
                try:
                    cs   = CubicSpline(wp, wi)
                    fine = np.linspace(wp[0], wp[-1], 2000)
                    pos  = float(fine[np.argmax(cs(fine))])
                except Exception: pos = float(px[idx])
            else: pos = float(px[idx])
            results.append((pos, float(sm[idx])))
        results.sort(key=lambda x: x[0])
        return results

    ref_peaks = find_peaks_no_sat(ref_px, rs)
    tgt_peaks = find_peaks_no_sat(ref_px, ss)

    if len(ref_peaks) < MIN_PEAKS_REQUIRED or len(tgt_peaks) < MIN_PEAKS_REQUIRED:
        return np.clip(shift_corr.copy(), 0, None), np.ones(n), [], []

    # Tight +-5 px matching (peaks pixel-aligned after Step A)
    avail = list(range(len(tgt_peaks))); matched = []
    for rpos, ramp in ref_peaks:
        bi, bd = None, 6.0
        for j in avail:
            d = abs(tgt_peaks[j][0] - rpos)
            if d < bd: bd, bi = d, j
        if bi is not None and bd <= 5.0:
            matched.append((rpos, ramp, tgt_peaks[bi][0], tgt_peaks[bi][1]))
            avail.remove(bi)

    if len(matched) < MIN_PEAKS_REQUIRED:
        return np.clip(shift_corr.copy(), 0, None), np.ones(n), [], []

    def bg_at_peak(px, sm, peak_pos, search=20):
        idx  = int(np.argmin(np.abs(px.astype(float) - peak_pos)))
        ls   = max(0, idx-15-search); le = max(0, idx-15)
        hs   = min(n-1, idx+15);      he = min(n-1, idx+15+search)
        li   = ls + int(np.argmin(sm[ls:le+1])) if le > ls else idx
        ri2  = hs + int(np.argmin(sm[hs:he+1])) if he > hs else idx
        lpx2, rpx2 = float(px[li]), float(px[ri2])
        lv,   rv   = float(sm[li]),  float(sm[ri2])
        if rpx2 == lpx2: return 0.0
        t = (peak_pos - lpx2) / (rpx2 - lpx2)
        return max(0.0, lv + t * (rv - lv))

    all_ctrl_px = []; all_ctrl_fac = []
    for rpos, ramp, tpos, tamp in matched:
        bg_r  = bg_at_peak(ref_px, rs, rpos)
        bg_t  = bg_at_peak(ref_px, ss, tpos)
        net_r = max(ramp - bg_r, 1.0)
        net_t = max(tamp - bg_t, 1.0)
        factor = net_r / net_t
        if INT_FACTOR_MIN <= factor <= INT_FACTOR_MAX:
            all_ctrl_px.append(rpos); all_ctrl_fac.append(factor)

    if len(all_ctrl_px) < MIN_PEAKS_REQUIRED:
        return np.clip(shift_corr.copy(), 0, None), np.ones(n), all_ctrl_px, all_ctrl_fac

    cpx = np.array(all_ctrl_px); cfac = np.array(all_ctrl_fac)

    # 3-stage outlier rejection
    med = np.median(cfac); mad = np.median(np.abs(cfac - med))
    mask = np.ones(len(cfac), bool)
    if mad > 0: mask &= (0.6745 * np.abs(cfac - med) / mad) <= IH_THRESHOLD
    while True:
        inl = cfac[mask]; nm = len(inl)
        if nm < 3: break
        mean, std = inl.mean(), inl.std(ddof=1)
        if std == 0: break
        g = np.abs(cfac - mean) / std; g[~mask] = -1; mi = np.argmax(g)
        tc = t_dist.ppf(1 - GRUBBS_ALPHA/(2*nm), df=nm-2)
        gc = ((nm-1)/np.sqrt(nm)) * np.sqrt(tc**2/(nm-2+tc**2))
        if g[mi] > gc: mask[mi] = False
        else: break
    ii = np.where(mask)[0]
    if len(ii) >= 2:
        order = ii[np.argsort(cpx[ii])]; ofs = cfac[order]
        conn  = np.zeros(len(order), bool)
        for i in range(len(order)-1):
            if abs(ofs[i+1] - ofs[i]) < CLUSTER_GAP: conn[i] = conn[i+1] = True
        for j, oi in enumerate(order):
            if not conn[j]: mask[oi] = False

    in_cpx = cpx[mask]; in_cfac = cfac[mask]
    if len(in_cpx) < MIN_PEAKS_REQUIRED:
        return np.clip(shift_corr.copy(), 0, None), np.ones(n), cpx.tolist(), cfac.tolist()

    order = np.argsort(in_cpx); px_s = in_cpx[order]; fac_s = in_cfac[order]
    _, uniq = np.unique(px_s.round(1), return_index=True)
    px_s = px_s[uniq]; fac_s = fac_s[uniq]
    pmin, pmax = float(all_pixels[0]), float(all_pixels[-1])
    if px_s[0]  > pmin + 50: px_s = np.r_[pmin, px_s]; fac_s = np.r_[fac_s[0],  fac_s]
    if px_s[-1] < pmax - 50: px_s = np.r_[px_s, pmax]; fac_s = np.r_[fac_s, fac_s[-1]]

    ph        = PchipInterpolator(px_s, fac_s, extrapolate=True)
    dense_fac = np.clip(ph(all_pixels.astype(float)), INT_FACTOR_MIN, INT_FACTOR_MAX)
    return np.clip(shift_corr * dense_fac, 0, None), dense_fac,            in_cpx.tolist(), in_cfac.tolist()




def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')
