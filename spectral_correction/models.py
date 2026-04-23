"""
spectral_correction/models.py
Data structures mirroring the spectral correction result model.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Peak:
    position: float
    amplitude: float


@dataclass
class PeakMatch:
    ref_pos: float
    ref_amp: float
    tgt_pos: float
    tgt_amp: float


@dataclass
class CorrectionResult:
    ccd_index: int = 0
    spark_index: int = 0
    status: str = "FAIL"
    message: str = ""
    pixel_method: str = ""
    intensity_method: str = ""

    # Raw data
    ref_pixels: np.ndarray = field(default_factory=lambda: np.array([]))
    ref_int: np.ndarray = field(default_factory=lambda: np.array([]))
    tgt_pixels: np.ndarray = field(default_factory=lambda: np.array([]))
    tgt_int: np.ndarray = field(default_factory=lambda: np.array([]))
    all_pixels: np.ndarray = field(default_factory=lambda: np.array([]))

    # Peak matching / pixel diagnostics
    ref_peaks: list = field(default_factory=list)
    tgt_peaks: list = field(default_factory=list)
    ref_pos: np.ndarray = field(default_factory=lambda: np.array([]))
    offsets: np.ndarray = field(default_factory=lambda: np.array([]))
    ref_amps: np.ndarray = field(default_factory=lambda: np.array([]))
    tgt_amps: np.ndarray = field(default_factory=lambda: np.array([]))
    inlier_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))

    # Step A - pixel shift
    dense_offsets: np.ndarray = field(default_factory=lambda: np.array([]))
    shift_corr: np.ndarray = field(default_factory=lambda: np.array([]))

    # Step B - intensity correction
    ctrl_px_int: np.ndarray = field(default_factory=lambda: np.array([]))
    int_factors: np.ndarray = field(default_factory=lambda: np.array([]))
    dense_factors: np.ndarray = field(default_factory=lambda: np.array([]))
    final_corr: np.ndarray = field(default_factory=lambda: np.array([]))

    # Step B diagnostics
    int_diag_pos: np.ndarray = field(default_factory=lambda: np.array([]))
    int_diag_factors: np.ndarray = field(default_factory=lambda: np.array([]))
    int_diag_inlier_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))

    # Verification metrics
    rms_before: float = 0.0
    rms_after: float = 0.0
    corr_ref_raw: float = 0.0
    corr_ref_pxc: float = 0.0
    corr_ref_full: float = 0.0
    lag_after: int = 0
    verdict: str = ""

    @property
    def is_ok(self) -> bool:
        return self.status == "OK"

    @property
    def has_step_a(self) -> bool:
        return len(self.shift_corr) > 0

    @property
    def has_step_b(self) -> bool:
        return len(self.final_corr) > 0

    @property
    def n_inliers(self) -> int:
        return int(self.inlier_mask.sum()) if len(self.inlier_mask) else 0

    @property
    def n_outliers(self) -> int:
        return len(self.offsets) - self.n_inliers

    @property
    def n_int_inliers(self) -> int:
        return int(self.int_diag_inlier_mask.sum()) if len(self.int_diag_inlier_mask) else 0

    @property
    def n_int_outliers(self) -> int:
        return len(self.int_diag_factors) - self.n_int_inliers
