"""
spectral_correction/file_io.py
Save Step A / Step B results to tab-delimited text files.
Mirrors FileIO.cs exactly (column names, order, residual sign).
"""
from pathlib import Path
from .models import CorrectionResult


def _sub_dir(out_dir: str, ccd_idx: int, spark_idx: int) -> Path:
    return Path(out_dir) / f"CCD_{ccd_idx + 1:02d}" / f"Spark_{spark_idx + 1}"


def save_step_a(r: CorrectionResult, out_dir: str) -> None:
    """
    Save pixel-shifted result for one (CCD, Spark).
    Columns: PixelNo  Intensity  Offset
      - Intensity = ShiftCorr  (pixel-shifted target)
      - Offset    = DenseOffsets (applied pixel offset)
    Mirrors FileIO.SaveStepA in C#.
    """
    if not r.has_step_a:
        return
    folder = _sub_dir(out_dir, r.ccd_index, r.spark_index)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "Step_A_Pixel_Shifted.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("PixelNo\tIntensity\tOffset\n")
        for i in range(len(r.all_pixels)):
            f.write(f"{r.all_pixels[i]:.0f}\t"
                    f"{r.shift_corr[i]:.4f}\t"
                    f"{r.dense_offsets[i]:.4f}\n")


def save_step_b(r: CorrectionResult, out_dir: str) -> None:
    """
    Save fully corrected result for one (CCD, Spark).

    File 1 — Step_B_Full_Corrected.txt
      Columns: PixelNo  Intensity  IntFactor
        - Intensity  = FinalCorr
        - IntFactor  = DenseFactors

    File 2 — Comparison_Ref_vs_Corrected.txt
      Columns: PixelNo  Reference  Px_Shifted  Full_Corrected  Residual
        - Residual = FinalCorr − RefInt  (same sign convention as C#)

    Mirrors FileIO.SaveStepB in C#.
    """
    if not r.has_step_b:
        return
    folder = _sub_dir(out_dir, r.ccd_index, r.spark_index)
    folder.mkdir(parents=True, exist_ok=True)

    # Step B full corrected
    p1 = folder / "Step_B_Full_Corrected.txt"
    with open(p1, "w", encoding="utf-8") as f:
        f.write("PixelNo\tIntensity\tIntFactor\n")
        for i in range(len(r.all_pixels)):
            f.write(f"{r.all_pixels[i]:.0f}\t"
                    f"{r.final_corr[i]:.4f}\t"
                    f"{r.dense_factors[i]:.4f}\n")

    # Comparison reference vs corrected
    p2 = folder / "Comparison_Ref_vs_Corrected.txt"
    with open(p2, "w", encoding="utf-8") as f:
        f.write("PixelNo\tReference\tPx_Shifted\tFull_Corrected\tResidual\n")
        for i in range(len(r.all_pixels)):
            residual = r.final_corr[i] - r.ref_int[i]   # same as C#
            f.write(f"{r.all_pixels[i]:.0f}\t"
                    f"{r.ref_int[i]:.4f}\t"
                    f"{r.shift_corr[i]:.4f}\t"
                    f"{r.final_corr[i]:.4f}\t"
                    f"{residual:.4f}\n")
