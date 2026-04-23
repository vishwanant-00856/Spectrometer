"""
spectral_correction/config.py
All tunable algorithm parameters (mirrors Config.cs + ConfigRuntime.cs).
"""
from dataclasses import dataclass


@dataclass
class SCConfig:
    """Mutable runtime configuration edited in-place by the UI."""

    # Algorithm selection
    pixel_method: str = "A2_DTW"
    intensity_method: str = "B1_YCorr"

    # Pixel trimming
    pixel_trim_left: int = 5
    pixel_trim_right: int = 5    # 2048 - 5 - 5 = 2038 active pixels

    # Savitzky-Golay smoothing
    smooth_half_win: int = 3       # window = 2*half_win+1 = 7
    smooth_poly: int = 2

    # Peak detection
    ignore_edge_left: int = 5
    ignore_edge_right: int = 5
    min_abs_intensity: float = 100.0
    min_rel_peak_height: float = 0.05
    peak_search_win: int = 15
    sub_pix_win: int = 5

    # Peak matching
    max_match_distance: int = 25
    xcorr_search_tol: int = 10
    max_xcorr_lag: int = 50
    wide_xcorr_lag: int = 200

    # Outlier rejection
    min_peaks_required: int = 3
    max_pixel_offset: float = 20.0
    ih_threshold: float = 3.5
    grubbs_alpha: float = 0.05
    cluster_gap: float = 3.0

    # Intensity factor bounds
    int_factor_min: float = 0.3
    int_factor_max: float = 3.0

    # Active CCD detection
    min_ccd_max_intensity: float = 50.0

    # Cubic spline edge anchoring
    spline_edge_anchor: int = 50

    # A2 - DTW
    dtw_window: int = 25
    dtw_tau: int = 50000
    dtw_downsample: int = 8

    # B1 - Y correction
    ycorr_region_px: int = 50
    ycorr_low: float = 0.5
    ycorr_high: float = 2.0
    ycorr_tol: float = 1e-8

    # B2 / B3
    envelope_sg_window: int = 51
    peak_spline_sat_thresh: float = 60000.0


# Module-level singleton used by all algorithm functions
cfg = SCConfig()
