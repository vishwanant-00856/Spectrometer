"""
spectral_correction/verification.py
QC metrics: RMS peak error, Pearson correlations, xcorr lag, PASS/WARN verdict.
Mirrors Verification.cs exactly.
"""
import numpy as np

from .models import CorrectionResult
from .peak_analysis import detect_peaks, match_peaks
from .signal_processing import cross_correlate, pearson, rms


def compute_metrics(r: CorrectionResult) -> None:
    """Populate r.rms_before/after, r.corr_*, r.lag_after, r.verdict in-place."""
    if not r.has_step_a:
        return

    # Peak residuals before correction
    matched_before = match_peaks(r.ref_peaks, r.tgt_peaks, max_dist=20)
    shifted_peaks  = detect_peaks(r.all_pixels, r.shift_corr)
    matched_after  = match_peaks(r.ref_peaks, shifted_peaks,
                                  r.ref_int, r.shift_corr,
                                  max_dist=5, search_tol=5)

    be, ae = [], []
    for mb in matched_before:
        be.append(mb.tgt_pos - mb.ref_pos)
        for ma in matched_after:
            if abs(ma.ref_pos - mb.ref_pos) < 3:
                ae.append(ma.tgt_pos - ma.ref_pos)
                break

    r.rms_before = rms(np.array(be) if be else np.array([0.0]))
    r.rms_after  = rms(np.array(ae) if ae else np.array([0.0]))

    # Pearson correlations
    r.corr_ref_raw  = pearson(r.ref_int, r.tgt_int)
    r.corr_ref_pxc  = pearson(r.ref_int, r.shift_corr)
    r.corr_ref_full = pearson(r.ref_int, r.final_corr) if r.has_step_b else r.corr_ref_pxc

    # Cross-correlation lag after pixel correction
    xc, lags = cross_correlate(r.ref_int, r.shift_corr)
    window   = np.abs(lags) <= 20
    best_idx = int(np.argmax(np.where(window, xc, -np.inf)))
    r.lag_after = int(lags[best_idx])

    passed = (r.rms_after < 1.0 and
              r.corr_ref_pxc > 0.97 and
              r.lag_after == 0)
    r.verdict = "PASS" if passed else "WARN"


def format_summary(results: dict, active_ccds: list, n_sparks: int) -> str:
    """Build a human-readable summary table (replaces Console output in C#)."""
    lines = []
    sep   = "=" * 110

    lines.append(sep)
    lines.append("  VERIFICATION — ALL CCDs x SPARKS")
    lines.append(sep)
    lines.append(
        f"  {'CCD':>4}  {'Spark':>6}  {'Matched':>8}  {'Inliers':>8}  "
        f"{'RMS-B':>7}  {'RMS-A':>7}  {'Improv%':>8}  "
        f"{'r(Ref,Raw)':>11}  {'r(Ref,PxC)':>11}  {'r(Ref,Full)':>12}  "
        f"{'Lag-A':>6}  {'Status':>7}"
    )

    n_pass = n_warn = n_fail = 0
    for (ci, si) in sorted(results.keys()):
        r = results[(ci, si)]
        if   r.verdict == "PASS": n_pass += 1
        elif r.verdict == "WARN": n_warn += 1
        else:                     n_fail += 1

        if r.has_step_a:
            improv = (1 - r.rms_after / r.rms_before) * 100 if r.rms_before > 0 else 0
            lines.append(
                f"  {ci+1:>4}  {si+1:>6}  {len(r.ref_peaks):>8}  "
                f"{r.n_inliers:>8}  "
                f"{r.rms_before:>7.3f}  {r.rms_after:>7.3f}  {improv:>7.1f}%  "
                f"{r.corr_ref_raw:>11.6f}  {r.corr_ref_pxc:>11.6f}  "
                f"{r.corr_ref_full:>12.6f}  "
                f"{r.lag_after:>+6}  {r.verdict:>7}"
            )
        else:
            lines.append(
                f"  {ci+1:>4}  {si+1:>6}  {'—':>8}  {'—':>8}  "
                f"{'—':>7}  {'—':>7}  {'—':>8}  {'—':>11}  {'—':>11}  "
                f"{'—':>12}  {'—':>6}  {'FAIL':>7}  {r.message}"
            )

    lines.append(f"\n  Total: {len(results)}  |  "
                 f"PASS: {n_pass}  |  WARN: {n_warn}  |  FAIL: {n_fail}")

    # Per-spark averages
    for s in range(n_sparks):
        spark_res = [results[(c, s)] for (c, ss) in results if ss == s
                     and results[(c, s)].verdict in ("PASS", "WARN")]
        if not spark_res:
            continue
        lines.append(f"\n  ── Spark {s+1} ──")
        for r in spark_res:
            lines.append(
                f"    CCD {r.ccd_index+1:>2}  "
                f"r(raw)={r.corr_ref_raw:.4f}  "
                f"r(pxc)={r.corr_ref_pxc:.4f}  "
                f"r(full)={r.corr_ref_full:.4f}"
            )

    # Overall
    pr = [r for r in results.values() if r.verdict in ("PASS", "WARN")]
    if pr:
        lines.append(f"\n{sep}")
        lines.append("  OVERALL SUMMARY")
        lines.append(sep)
        lines.append(f"  Avg RMS before    : {np.mean([r.rms_before for r in pr]):.4f} px")
        lines.append(f"  Avg RMS after     : {np.mean([r.rms_after  for r in pr]):.4f} px")
        lines.append(f"  Avg r(Ref,Raw)    : {np.mean([r.corr_ref_raw  for r in pr]):.6f}")
        lines.append(f"  Avg r(Ref,PxCorr) : {np.mean([r.corr_ref_pxc  for r in pr]):.6f}")
        lines.append(f"  Avg r(Ref,Full)   : {np.mean([r.corr_ref_full for r in pr]):.6f}")

    return "\n".join(lines)
