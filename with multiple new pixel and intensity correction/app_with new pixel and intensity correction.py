"""
OES Spectral Correction Dashboard - native Python desktop app
Run:  python app.py
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import traceback
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import core as C
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


RUN_MODE_LABELS = {
    "BOTH": "Step A + Step B",
    "A_ONLY": "Step A only",
    "B_ONLY": "Step B only",
}

PIXEL_METHOD_LABELS = {
    "A2_DTW": "A2 - DTW",
    "A1_PkSpline": "A1 - Peak Spline",
}

INTENSITY_METHOD_LABELS = {
    "B1_YCorr": "B1 - Y Correction",
    "B2_Envelope": "B2 - Sensitivity Envelope",
    "B3_PkSpline": "B3 - Peak PCHIP Spline",
}


@dataclass
class DashboardState:
    ref_sdx: dict | None = None
    tgt_sdx: dict | None = None
    ref_path: str | None = None
    tgt_path: str | None = None
    ref_name: str | None = None
    tgt_name: str | None = None
    active_ccds: list[int] = field(default_factory=list)
    n_sparks: int = 0
    n_ccd: int = 0
    ccd_info: list[dict] = field(default_factory=list)
    pixel_results: dict[tuple[int, int], dict] = field(default_factory=dict)
    step_a_results: dict[tuple[int, int], dict] = field(default_factory=dict)
    step_a_signature: tuple | None = None
    last_run_meta: dict | None = None
    last_run_pairs: list[tuple[int, int]] = field(default_factory=list)
    summary_rows: list[dict] = field(default_factory=list)
    summary_metrics: dict[str, float] = field(default_factory=dict)
    ready: bool = False


def _step_a_signature(state: DashboardState, params: dict) -> tuple:
    return (
        state.ref_path,
        state.tgt_path,
        params["px_method"],
        params["dtw_window"],
        params["dtw_tau"],
        params["dtw_ds"],
    )


def _build_detail_figure(result: dict, ccd_no: int, spark_no: int, run_mode: str, px_method: str, int_method: str) -> Figure:
    bg = "#f4f7fb"
    surf = "#ffffff"
    ref_col = "#111827"
    raw_col = "#b91c1c"
    px_col = "#1d4ed8"
    int_col = "#166534"

    fig = Figure(figsize=(16.2, 5.0), dpi=100, facecolor=bg)
    axes = fig.subplots(1, 3)
    fig.suptitle(
        f"CCD {ccd_no}   Spark {spark_no}     "
        f"r(raw)={result['r_raw']:.4f}  ->  r(+px)={result['r_px']:.4f}  ->  r(final)={result['r_int']:.4f}",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
    )

    final_label = "+Step A"
    if run_mode == "B_ONLY":
        final_label = f"+{INTENSITY_METHOD_LABELS.get(int_method, int_method)}  [Step B]"
    elif run_mode == "BOTH":
        final_label = f"+{INTENSITY_METHOD_LABELS.get(int_method, int_method)}"

    pairs = [
        (result["tgt_int"], f"Raw  [r={result['r_raw']:.4f}]", raw_col),
        (result["shift_corr"], f"+{PIXEL_METHOD_LABELS.get(px_method, px_method)}  [r={result['r_px']:.4f}]", px_col),
        (result["final_corr"], f"{final_label}  [r={result['r_int']:.4f}]", int_col),
    ]

    for ax, (ydata, label, color) in zip(axes, pairs):
        ax.set_facecolor(surf)
        ax.grid(True, color="#dbe4ee", alpha=0.95, linewidth=0.9)
        ax.plot(result["all_pixels"], result["ref_int"], lw=3.0, color=ref_col, alpha=0.14)
        ax.plot(result["all_pixels"], ydata, lw=3.0, color=color, alpha=0.12)
        ax.plot(result["all_pixels"], result["ref_int"], lw=1.45, color=ref_col, alpha=0.98, label="Reference")
        ax.plot(result["all_pixels"], ydata, lw=1.75, color=color, alpha=1.0, label=label)
        ax.fill_between(result["all_pixels"], ydata, color=color, alpha=0.07)
        ax.set_title(label, fontsize=10.5, color="#0f172a", pad=7, fontweight="bold")
        ax.set_xlabel("Pixel", fontsize=9, color="#334155")
        ax.set_ylabel("Intensity", fontsize=9, color="#334155")
        ax.tick_params(colors="#334155", labelsize=8)
        ax.legend(fontsize=8, framealpha=0.92, facecolor="#ffffff", edgecolor="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(1.1)

    fig.subplots_adjust(left=0.04, right=0.995, bottom=0.15, top=0.83, wspace=0.18)
    return fig


def _build_summary_figure(state: DashboardState) -> Figure | None:
    if not state.pixel_results or not state.last_run_pairs:
        return None

    run_pairs = list(state.last_run_pairs)
    ccds_u = sorted({c for c, _ in run_pairs})
    if not ccds_u:
        return None

    bg = "#f4f7fb"
    surf = "#ffffff"
    raw_col = "#b91c1c"
    px_col = "#1d4ed8"
    int_col = "#166534"
    spark_count = len({s for _, s in run_pairs})

    fig = Figure(figsize=(12.5, 4.8), dpi=100, facecolor=bg)
    axes = fig.subplots(1, 2)
    for ax in axes:
        ax.set_facecolor(surf)
        ax.grid(True, axis="y", color="#dbe4ee", alpha=0.95, linewidth=0.9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(1.05)
        ax.tick_params(colors="#334155", labelsize=8)
        ax.yaxis.label.set_color("#334155")

    avg_raw = [
        float(np.mean([state.pixel_results[(c, s)]["r_raw"] for cc, s in run_pairs if cc == c]))
        for c in ccds_u
    ]
    avg_px = [
        float(np.mean([state.pixel_results[(c, s)]["r_px"] for cc, s in run_pairs if cc == c]))
        for c in ccds_u
    ]
    avg_int = [
        float(np.mean([state.pixel_results[(c, s)]["r_int"] for cc, s in run_pairs if cc == c]))
        for c in ccds_u
    ]

    x = np.arange(len(ccds_u))
    width = 0.26
    run_mode = (state.last_run_meta or {}).get("run_mode", "BOTH")
    px_method = (state.last_run_meta or {}).get("px_method", "A2_DTW")
    int_method = (state.last_run_meta or {}).get("int_method", "B1_YCorr")
    final_label = "+Step A" if run_mode == "A_ONLY" else f"+Int ({INTENSITY_METHOD_LABELS.get(int_method, int_method)})"
    final_box_label = "+Step A" if run_mode == "A_ONLY" else f"+Int\n({INTENSITY_METHOD_LABELS.get(int_method, int_method)})"

    axes[0].bar(x - width, avg_raw, width, label="Raw", color=raw_col, alpha=0.92)
    axes[0].bar(x, avg_px, width, label=f"+Px ({PIXEL_METHOD_LABELS.get(px_method, px_method)})", color=px_col, alpha=0.92)
    axes[0].bar(x + width, avg_int, width, label=final_label, color=int_col, alpha=0.92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"CCD{c + 1}" for c in ccds_u], rotation=45, ha="right", fontsize=8, color="#334155")
    spark_word = "spark" if spark_count == 1 else "sparks"
    axes[0].set_ylabel(f"Mean Pearson r  ({spark_count} {spark_word})")
    axes[0].set_ylim(0, 1.05)
    axes[0].axhline(0.95, color="#b45309", lw=1.2, ls="--", alpha=0.85, label="r=0.95")
    axes[0].legend(fontsize=8, framealpha=0.92, facecolor="#ffffff", edgecolor="#cbd5e1")
    axes[0].set_title("Per-CCD Correction Quality", color="#0f172a", fontsize=11, fontweight="bold")

    all_r_raw = [state.pixel_results[key]["r_raw"] for key in run_pairs]
    all_r_px = [state.pixel_results[key]["r_px"] for key in run_pairs]
    all_r_int = [state.pixel_results[key]["r_int"] for key in run_pairs]
    series = [all_r_raw, all_r_px, all_r_int]
    labels = ["Raw", f"+Px\n({PIXEL_METHOD_LABELS.get(px_method, px_method)})", final_box_label]
    colors = [raw_col, px_col, int_col]
    positions = np.arange(1, 4)
    violin = axes[1].violinplot(series, positions=positions, widths=0.82, showmeans=False, showmedians=True, showextrema=False)
    for body, color in zip(violin["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.18)
    violin["cmedians"].set_color("#0f172a")
    violin["cmedians"].set_linewidth(2.2)
    for idx, (vals, color) in enumerate(zip(series, colors), start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else np.array([0.0])
        axes[1].scatter(np.full(len(vals), idx) + jitter, vals, s=24, color=color, alpha=0.8, edgecolors="white", linewidths=0.3)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(labels, color="#334155")
    axes[1].axhline(0.95, color="#b45309", lw=1.2, ls="--", alpha=0.85)
    axes[1].set_ylabel("Pearson r  (all CCDs x Sparks)")
    axes[1].set_title("Distribution of r values", color="#0f172a", fontsize=11, fontweight="bold")

    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.15, top=0.93, wspace=0.22)
    return fig


def load_sdx_pair(state: DashboardState, ref_path: str, tgt_path: str) -> dict:
    for label, path in (("Reference", ref_path), ("Target", tgt_path)):
        if not path:
            raise RuntimeError(f"{label} file is required.")
        if not os.path.isfile(path):
            raise RuntimeError(f"{label} file does not exist:\n{path}")
        if not path.lower().endswith(".sdx"):
            raise RuntimeError(f"{label} must be an .sdx file.")

    ref_sdx = C.read_sdx(ref_path)
    tgt_sdx = C.read_sdx(tgt_path)
    rsi = ref_sdx["spark_info"]
    tsi = tgt_sdx["spark_info"]
    n_ccd = min(rsi["NoOfCCD"], tsi["NoOfCCD"])
    n_sparks = min(rsi["NoOfSpectra"], tsi["NoOfSpectra"])

    active = []
    ccd_info = []
    for ccd_index in range(n_ccd):
        ref_max = float(max(np.max(ref_sdx["spectra"][spark][ccd_index][0]) for spark in range(n_sparks)))
        tgt_max = float(max(np.max(tgt_sdx["spectra"][spark][ccd_index][0]) for spark in range(n_sparks)))
        is_active = ref_max > C.MIN_CCD_MAX_INTENSITY and tgt_max > C.MIN_CCD_MAX_INTENSITY
        if is_active:
            active.append(ccd_index)
        ccd_info.append(
            {
                "ccd": ccd_index + 1,
                "ref_max": round(ref_max, 0),
                "tgt_max": round(tgt_max, 0),
                "active": is_active,
            }
        )

    state.ref_sdx = ref_sdx
    state.tgt_sdx = tgt_sdx
    state.ref_path = ref_path
    state.tgt_path = tgt_path
    state.ref_name = os.path.basename(ref_path)
    state.tgt_name = os.path.basename(tgt_path)
    state.active_ccds = active
    state.n_sparks = n_sparks
    state.n_ccd = n_ccd
    state.ccd_info = ccd_info
    state.pixel_results = {}
    state.step_a_results = {}
    state.step_a_signature = None
    state.last_run_meta = None
    state.last_run_pairs = []
    state.summary_rows = []
    state.summary_metrics = {}
    state.ready = True

    frame_width = int(rsi["Slave_FrameWidth"][0])
    return {
        "ref_file": state.ref_name,
        "tgt_file": state.tgt_name,
        "n_ccd": n_ccd,
        "n_sparks": n_sparks,
        "active_ccds": [ccd + 1 for ccd in active],
        "ccd_info": ccd_info,
        "raw_pixels": frame_width,
        "active_pixels": frame_width - C.PIXEL_TRIM_LEFT - C.PIXEL_TRIM_RIGHT,
    }


def run_correction_pipeline(state: DashboardState, params: dict, emit) -> dict:
    if not state.ready or state.ref_sdx is None or state.tgt_sdx is None:
        raise RuntimeError("Load files first.")

    C.DTW_WINDOW = params["dtw_window"]
    C.DTW_TAU = params["dtw_tau"]
    C.DTW_DOWNSAMPLE = params["dtw_ds"]
    C.YCORR_REGION_PX = params["ycorr_rpx"]
    C.YCORR_LOW = params["ycorr_low"]
    C.YCORR_HIGH = params["ycorr_high"]

    run_mode = params["run_mode"]
    px_method = params["px_method"]
    int_method = params["int_method"]
    selected_ccd = params["selected_ccd"]
    selected_spark = params["selected_spark"]

    if selected_ccd == "all":
        ccd_indices = list(state.active_ccds)
    else:
        ccd_idx = int(selected_ccd) - 1
        if ccd_idx < 0 or ccd_idx >= state.n_ccd:
            raise RuntimeError("Selected CCD is out of range.")
        if ccd_idx not in state.active_ccds:
            raise RuntimeError(f"CCD {ccd_idx + 1} is not active for the loaded files.")
        ccd_indices = [ccd_idx]

    if selected_spark == "all":
        spark_indices = list(range(state.n_sparks))
    else:
        spark_idx = int(selected_spark) - 1
        if spark_idx < 0 or spark_idx >= state.n_sparks:
            raise RuntimeError("Selected spark is out of range.")
        spark_indices = [spark_idx]

    total = len(ccd_indices) * len(spark_indices)
    if total == 0:
        raise RuntimeError("No active CCD/Spark combinations are available for this run.")

    step_a_signature = _step_a_signature(state, params)
    cached_step_a = state.step_a_results if state.step_a_signature == step_a_signature else {}
    if run_mode == "B_ONLY":
        missing = [(ccd, spark) for ccd in ccd_indices for spark in spark_indices if (ccd, spark) not in cached_step_a]
        if missing:
            first_ccd, first_spark = missing[0]
            raise RuntimeError(
                "Step B only requires cached Step A results for the same files and Step A settings. "
                f"Missing Step A data for CCD {first_ccd + 1}, Spark {first_spark + 1}."
            )

    done = 0
    pixel_results = {}
    step_a_results = {}
    summary_rows = []
    ordered_pairs = []

    for ccd_index in ccd_indices:
        for spark_index in spark_indices:
            ordered_pairs.append((ccd_index, spark_index))
            ref_px, ref_int = C.extract_spectrum(state.ref_sdx, ccd_index, spark_index)
            tgt_px, tgt_int = C.extract_spectrum(state.tgt_sdx, ccd_index, spark_index)
            all_pixels = ref_px.astype(float)
            r_raw = C.pearson_correlation(ref_int, tgt_int)

            if run_mode == "B_ONLY":
                cached = cached_step_a[(ccd_index, spark_index)]
                shift_corr = cached["shift_corr"].copy()
                off_map = cached["off_map"].copy()
                r_px = float(cached["r_px"])
                px_ok = bool(cached["px_ok"])
            else:
                try:
                    if px_method == "A1_PkSpline":
                        shift_corr, dense_offsets, *_ = C.pixel_correct_peak_spline(ref_px, ref_int, tgt_px, tgt_int, all_pixels)
                        off_map = np.asarray(dense_offsets).copy()
                    else:
                        shift_corr, off_map = C.pixel_correct_dtw(ref_int, tgt_int, tgt_px, all_pixels)
                        off_map = np.asarray(off_map).copy()
                    r_px = C.pearson_correlation(ref_int, shift_corr)
                    px_ok = True
                except Exception:
                    shift_corr = tgt_int.copy()
                    off_map = np.zeros(len(ref_int))
                    r_px = 0.0
                    px_ok = False

            step_a_results[(ccd_index, spark_index)] = {
                "shift_corr": shift_corr.copy(),
                "off_map": off_map.copy(),
                "r_px": float(r_px),
                "px_ok": px_ok,
            }

            if run_mode == "A_ONLY":
                final_corr = shift_corr.copy()
                dense_factors = np.ones(len(ref_int))
                r_int = r_px
                int_ok = True
            else:
                try:
                    if int_method == "B1_YCorr":
                        final_corr, factors, regions = C.intensity_correct_ycorrection(
                            ref_int,
                            shift_corr,
                            C.YCORR_REGION_PX,
                            C.YCORR_LOW,
                            C.YCORR_HIGH,
                            C.YCORR_TOL,
                        )
                        dense_factors = np.ones(len(all_pixels))
                        for (start, end), factor in zip(regions, factors):
                            dense_factors[start:end] = factor
                    elif int_method == "B2_Envelope":
                        dense_factors = C.intensity_correct_envelope(ref_int, shift_corr, all_pixels)
                        final_corr = np.clip(shift_corr * dense_factors, 0, None)
                    else:
                        final_corr, dense_factors, *_ = C.intensity_correct_peak_spline(ref_px, ref_int, shift_corr, all_pixels)
                    r_int = C.pearson_correlation(ref_int, final_corr)
                    int_ok = True
                except Exception:
                    final_corr = shift_corr.copy()
                    dense_factors = np.ones(len(ref_int))
                    r_int = r_px
                    int_ok = False

            pixel_results[(ccd_index, spark_index)] = {
                "ref_int": ref_int,
                "tgt_int": tgt_int,
                "shift_corr": shift_corr,
                "final_corr": final_corr,
                "dense_factors": dense_factors,
                "all_pixels": all_pixels,
                "off_map": off_map,
                "r_raw": r_raw,
                "r_px": r_px,
                "r_int": r_int,
                "px_ok": px_ok,
                "int_ok": int_ok,
            }

            done += 1
            pct = round(done / total * 100)
            row = {
                "ccd": ccd_index + 1,
                "spark": spark_index + 1,
                "r_raw": round(r_raw, 5),
                "r_px": round(r_px, 5),
                "r_int": round(r_int, 5),
                "delta_px": round(r_px - r_raw, 5),
                "delta_int": round(r_int - r_px, 5),
                "px_ok": px_ok,
                "int_ok": int_ok,
            }
            summary_rows.append(row)

            emit(
                {
                    "type": "ccd_done",
                    "ccd": ccd_index + 1,
                    "spark": spark_index + 1,
                    "pct": pct,
                    "done": done,
                    "total": total,
                    "r_raw": round(r_raw, 4),
                    "r_px": round(r_px, 4),
                    "r_int": round(r_int, 4),
                }
            )

    all_r_raw = [pixel_results[key]["r_raw"] for key in ordered_pairs]
    all_r_px = [pixel_results[key]["r_px"] for key in ordered_pairs]
    all_r_int = [pixel_results[key]["r_int"] for key in ordered_pairs]

    state.pixel_results = pixel_results
    state.step_a_results = step_a_results
    state.step_a_signature = step_a_signature
    state.last_run_meta = {
        "run_mode": run_mode,
        "px_method": px_method,
        "int_method": int_method,
        "selected_ccd": selected_ccd,
        "selected_spark": selected_spark,
    }
    state.last_run_pairs = ordered_pairs
    state.summary_rows = summary_rows
    state.summary_metrics = {
        "avg_raw": round(float(np.mean(all_r_raw)), 5),
        "avg_px": round(float(np.mean(all_r_px)), 5),
        "avg_int": round(float(np.mean(all_r_int)), 5),
    }

    return {
        "type": "done",
        "summary_rows": summary_rows,
        "avg_raw": state.summary_metrics["avg_raw"],
        "avg_px": state.summary_metrics["avg_px"],
        "avg_int": state.summary_metrics["avg_int"],
    }


def export_results(state: DashboardState, out_dir: str | None = None) -> tuple[int, str]:
    if not state.pixel_results:
        raise RuntimeError("No results to export.")

    base_dir = os.path.dirname(state.ref_path) if state.ref_path else os.getcwd()
    output_dir = out_dir or os.path.join(base_dir, "Output")
    os.makedirs(output_dir, exist_ok=True)
    saved = 0

    for (ccd_index, spark_index), result in state.pixel_results.items():
        sub_dir = os.path.join(output_dir, f"CCD_{ccd_index + 1:02d}", f"Spark_{spark_index + 1}")
        os.makedirs(sub_dir, exist_ok=True)

        with open(os.path.join(sub_dir, "Step_A_Pixel.txt"), "w", encoding="utf-8") as handle:
            handle.write("PixelNo\tIntensity\tOffset\n")
            for pixel, intensity, offset in zip(result["all_pixels"], result["shift_corr"], result["off_map"]):
                handle.write(f"{pixel}\t{intensity:.4f}\t{offset:.4f}\n")

        with open(os.path.join(sub_dir, "Step_B_Full.txt"), "w", encoding="utf-8") as handle:
            handle.write("PixelNo\tIntensity\tIntFactor\n")
            for pixel, intensity, factor in zip(result["all_pixels"], result["final_corr"], result["dense_factors"]):
                handle.write(f"{pixel}\t{intensity:.4f}\t{factor:.4f}\n")

        with open(os.path.join(sub_dir, "Comparison.txt"), "w", encoding="utf-8") as handle:
            handle.write("PixelNo\tReference\tAfterPixel\tAfterFull\tResidual\n")
            for pixel, ref_val, after_px, after_full in zip(
                result["all_pixels"],
                result["ref_int"],
                result["shift_corr"],
                result["final_corr"],
            ):
                handle.write(f"{pixel}\t{ref_val:.4f}\t{after_px:.4f}\t{after_full:.4f}\t{after_full - ref_val:.4f}\n")

        saved += 1

    return saved, output_dir


class PlotPanel(ttk.Frame):
    def __init__(self, master, empty_message: str):
        super().__init__(master)
        self.empty_message = empty_message
        self.figure: Figure | None = None
        self.canvas: FigureCanvasTkAgg | None = None
        self.toolbar: NavigationToolbar2Tk | None = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self.toolbar_frame = ttk.Frame(self)
        self.toolbar_frame.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.content_frame = ttk.Frame(self)
        self.content_frame.grid(row=1, column=0, sticky="nsew")
        self.content_frame.columnconfigure(0, weight=1)
        self.content_frame.rowconfigure(0, weight=1)

        self.placeholder = ttk.Label(
            self.content_frame,
            text=self.empty_message,
            anchor="center",
            justify="center",
        )
        self.placeholder.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

    def clear(self, message: str | None = None):
        if self.toolbar is not None:
            self.toolbar.destroy()
            self.toolbar = None
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        if self.figure is not None:
            self.figure.clear()
            self.figure = None
        for child in self.content_frame.winfo_children():
            child.destroy()
        self.placeholder = ttk.Label(
            self.content_frame,
            text=message or self.empty_message,
            anchor="center",
            justify="center",
        )
        self.placeholder.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

    def show_figure(self, figure: Figure):
        if self.toolbar is not None:
            self.toolbar.destroy()
            self.toolbar = None
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        if self.figure is not None:
            self.figure.clear()

        self.figure = figure
        for child in self.content_frame.winfo_children():
            child.destroy()
        for child in self.toolbar_frame.winfo_children():
            child.destroy()

        self.canvas = FigureCanvasTkAgg(figure, master=self.content_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.toolbar_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.LEFT, fill=tk.X)


class OESDashboardApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("OES Spectral Correction Dashboard")
        self.geometry("1600x980")
        self.minsize(1250, 760)

        self.state_data = DashboardState()
        self.worker_queue: queue.Queue = queue.Queue()
        self.running = False

        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        self.ref_path_var = tk.StringVar()
        self.tgt_path_var = tk.StringVar()
        self.status_var = tk.StringVar(value="No files loaded")
        self.method_var = tk.StringVar(value="No run yet")
        self.file_info_var = tk.StringVar(value="Load a reference and target .sdx file to begin.")
        self.active_ccds_var = tk.StringVar(value="No files loaded")
        self.progress_status_var = tk.StringVar(value="Idle")
        self.progress_percent_var = tk.StringVar(value="0%")
        self.raw_stat_var = tk.StringVar(value="--")
        self.px_stat_var = tk.StringVar(value="--")
        self.int_stat_var = tk.StringVar(value="--")

        self.run_mode_var = tk.StringVar(value="BOTH")
        self.px_method_var = tk.StringVar(value="A2_DTW")
        self.int_method_var = tk.StringVar(value="B1_YCorr")
        self.ccd_scope_var = tk.StringVar(value="all")
        self.spark_scope_var = tk.StringVar(value="all")
        self.dtw_window_var = tk.StringVar(value="25")
        self.dtw_tau_var = tk.StringVar(value="50000")
        self.dtw_ds_var = tk.StringVar(value="8")
        self.ycorr_rpx_var = tk.StringVar(value="50")
        self.ycorr_low_var = tk.StringVar(value="0.5")
        self.ycorr_high_var = tk.StringVar(value="2.0")

        self.sidebar_canvas: tk.Canvas | None = None
        self.sidebar_window_id: int | None = None
        self.sidebar_frame: ttk.Frame | None = None

        self._build_ui()
        self.bind_all("<MouseWheel>", self._on_sidebar_mousewheel)
        self.bind_all("<Button-4>", self._on_sidebar_mousewheel)
        self.bind_all("<Button-5>", self._on_sidebar_mousewheel)
        self._sync_control_states()
        self._set_action_states()
        self.after(120, self._poll_worker_queue)

    def _build_ui(self):
        header = ttk.Frame(self, padding=(12, 10, 12, 8))
        header.pack(fill="x")
        ttk.Label(header, text="OES Spectral Correction Dashboard", font=("Segoe UI", 15, "bold")).pack(side="left")

        header_right = ttk.Frame(header)
        header_right.pack(side="right")
        ttk.Label(header_right, textvariable=self.method_var, font=("Segoe UI", 10, "bold")).pack(anchor="e")
        ttk.Label(header_right, textvariable=self.status_var, foreground="#1f5c99").pack(anchor="e")

        body = ttk.Frame(self, padding=(12, 0, 12, 12))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        sidebar_container = ttk.Frame(body)
        sidebar_container.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        sidebar_container.columnconfigure(0, weight=1)
        sidebar_container.rowconfigure(0, weight=1)

        sidebar_bg = ttk.Style(self).lookup("TFrame", "background") or self.cget("bg")
        self.sidebar_canvas = tk.Canvas(
            sidebar_container,
            width=360,
            highlightthickness=0,
            borderwidth=0,
            background=sidebar_bg,
        )
        sidebar_scroll = ttk.Scrollbar(sidebar_container, orient="vertical", command=self.sidebar_canvas.yview)
        self.sidebar_canvas.configure(yscrollcommand=sidebar_scroll.set)
        self.sidebar_canvas.grid(row=0, column=0, sticky="nsew")
        sidebar_scroll.grid(row=0, column=1, sticky="ns")

        sidebar = ttk.Frame(self.sidebar_canvas)
        self.sidebar_frame = sidebar
        self.sidebar_window_id = self.sidebar_canvas.create_window((0, 0), window=sidebar, anchor="nw")
        sidebar.bind("<Configure>", self._update_sidebar_scrollregion)
        self.sidebar_canvas.bind("<Configure>", self._resize_sidebar_width)

        content = ttk.Frame(body)
        content.grid(row=0, column=1, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)

        self._build_sidebar(sidebar)
        self._build_content(content)

    def _update_sidebar_scrollregion(self, _event=None):
        if self.sidebar_canvas is not None:
            self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all"))

    def _resize_sidebar_width(self, event):
        if self.sidebar_canvas is not None and self.sidebar_window_id is not None:
            self.sidebar_canvas.itemconfigure(self.sidebar_window_id, width=event.width)

    def _is_widget_in_sidebar(self, widget):
        current = widget
        while current is not None:
            if current == self.sidebar_frame or current == self.sidebar_canvas:
                return True
            current = getattr(current, "master", None)
        return False

    def _on_sidebar_mousewheel(self, event):
        if self.sidebar_canvas is None:
            return
        pointer_widget = self.winfo_containing(self.winfo_pointerx(), self.winfo_pointery())
        if pointer_widget is None or not self._is_widget_in_sidebar(pointer_widget):
            return
        if getattr(event, "num", None) == 4:
            delta = -1
        elif getattr(event, "num", None) == 5:
            delta = 1
        else:
            delta = -1 * int(event.delta / 120) if event.delta else 0
        if delta:
            self.sidebar_canvas.yview_scroll(delta, "units")

    def _build_sidebar(self, parent):
        files_frame = ttk.LabelFrame(parent, text="Files", padding=10)
        files_frame.pack(fill="x", pady=(0, 10))
        files_frame.columnconfigure(0, weight=1)

        ttk.Label(files_frame, text="Reference SDX").grid(row=0, column=0, sticky="w")
        ttk.Entry(files_frame, textvariable=self.ref_path_var, width=32).grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(2, 8))
        self.ref_browse_btn = ttk.Button(files_frame, text="Browse", command=self._browse_ref)
        self.ref_browse_btn.grid(row=1, column=1, sticky="ew", pady=(2, 8))

        ttk.Label(files_frame, text="Target SDX").grid(row=2, column=0, sticky="w")
        ttk.Entry(files_frame, textvariable=self.tgt_path_var, width=32).grid(row=3, column=0, sticky="ew", padx=(0, 6), pady=(2, 8))
        self.tgt_browse_btn = ttk.Button(files_frame, text="Browse", command=self._browse_tgt)
        self.tgt_browse_btn.grid(row=3, column=1, sticky="ew", pady=(2, 8))

        self.load_btn = ttk.Button(files_frame, text="Load Files", command=self._load_files)
        self.load_btn.grid(row=4, column=0, columnspan=2, sticky="ew")
        ttk.Label(files_frame, textvariable=self.file_info_var, justify="left", wraplength=285).grid(row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))

        active_frame = ttk.LabelFrame(parent, text="Active CCDs", padding=10)
        active_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(active_frame, textvariable=self.active_ccds_var, justify="left", wraplength=285).pack(anchor="w")

        scope_frame = ttk.LabelFrame(parent, text="Run Scope", padding=10)
        scope_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(scope_frame, text="Run Mode").grid(row=0, column=0, sticky="w")
        self.run_mode_combo = ttk.Combobox(
            scope_frame,
            textvariable=self.run_mode_var,
            values=("BOTH", "A_ONLY", "B_ONLY"),
            state="readonly",
            width=18,
        )
        self.run_mode_combo.grid(row=1, column=0, sticky="ew", pady=(2, 8))
        self.run_mode_combo.bind("<<ComboboxSelected>>", lambda _event: self._sync_control_states())

        ttk.Label(scope_frame, text="CCD").grid(row=2, column=0, sticky="w")
        self.ccd_scope_combo = ttk.Combobox(scope_frame, textvariable=self.ccd_scope_var, values=("all",), state="readonly", width=18)
        self.ccd_scope_combo.grid(row=3, column=0, sticky="ew", pady=(2, 8))

        ttk.Label(scope_frame, text="Spark").grid(row=4, column=0, sticky="w")
        self.spark_scope_combo = ttk.Combobox(scope_frame, textvariable=self.spark_scope_var, values=("all",), state="readonly", width=18)
        self.spark_scope_combo.grid(row=5, column=0, sticky="ew", pady=(2, 0))

        step_a_frame = ttk.LabelFrame(parent, text="Step A - Pixel", padding=10)
        step_a_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(step_a_frame, text="Method").grid(row=0, column=0, sticky="w")
        self.px_method_combo = ttk.Combobox(
            step_a_frame,
            textvariable=self.px_method_var,
            values=("A2_DTW", "A1_PkSpline"),
            state="readonly",
            width=18,
        )
        self.px_method_combo.grid(row=1, column=0, sticky="ew", pady=(2, 8))
        self.px_method_combo.bind("<<ComboboxSelected>>", lambda _event: self._sync_control_states())

        ttk.Label(step_a_frame, text="Window").grid(row=2, column=0, sticky="w")
        self.dtw_window_entry = ttk.Entry(step_a_frame, textvariable=self.dtw_window_var, width=10)
        self.dtw_window_entry.grid(row=3, column=0, sticky="ew", pady=(2, 6))
        ttk.Label(step_a_frame, text="Downsample").grid(row=4, column=0, sticky="w")
        self.dtw_ds_entry = ttk.Entry(step_a_frame, textvariable=self.dtw_ds_var, width=10)
        self.dtw_ds_entry.grid(row=5, column=0, sticky="ew", pady=(2, 6))
        ttk.Label(step_a_frame, text="tau (memory cells)").grid(row=6, column=0, sticky="w")
        self.dtw_tau_entry = ttk.Entry(step_a_frame, textvariable=self.dtw_tau_var, width=10)
        self.dtw_tau_entry.grid(row=7, column=0, sticky="ew", pady=(2, 0))

        step_b_frame = ttk.LabelFrame(parent, text="Step B - Intensity", padding=10)
        step_b_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(step_b_frame, text="Method").grid(row=0, column=0, sticky="w")
        self.int_method_combo = ttk.Combobox(
            step_b_frame,
            textvariable=self.int_method_var,
            values=("B1_YCorr", "B2_Envelope", "B3_PkSpline"),
            state="readonly",
            width=18,
        )
        self.int_method_combo.grid(row=1, column=0, sticky="ew", pady=(2, 8))
        self.int_method_combo.bind("<<ComboboxSelected>>", lambda _event: self._sync_control_states())

        ttk.Label(step_b_frame, text="Region px").grid(row=2, column=0, sticky="w")
        self.ycorr_rpx_entry = ttk.Entry(step_b_frame, textvariable=self.ycorr_rpx_var, width=10)
        self.ycorr_rpx_entry.grid(row=3, column=0, sticky="ew", pady=(2, 6))
        ttk.Label(step_b_frame, text="Factor low").grid(row=4, column=0, sticky="w")
        self.ycorr_low_entry = ttk.Entry(step_b_frame, textvariable=self.ycorr_low_var, width=10)
        self.ycorr_low_entry.grid(row=5, column=0, sticky="ew", pady=(2, 6))
        ttk.Label(step_b_frame, text="Factor high").grid(row=6, column=0, sticky="w")
        self.ycorr_high_entry = ttk.Entry(step_b_frame, textvariable=self.ycorr_high_var, width=10)
        self.ycorr_high_entry.grid(row=7, column=0, sticky="ew", pady=(2, 0))

        actions_frame = ttk.Frame(parent)
        actions_frame.pack(fill="x", pady=(4, 0))
        self.run_btn = ttk.Button(actions_frame, text="Run Correction", command=self._start_run)
        self.run_btn.pack(fill="x", pady=(0, 6))
        self.export_btn = ttk.Button(actions_frame, text="Export Results", command=self._export_results)
        self.export_btn.pack(fill="x")

    def _build_content(self, parent):
        notebook = ttk.Notebook(parent)
        notebook.grid(row=0, column=0, sticky="nsew")
        self.notebook = notebook

        overview_tab = ttk.Frame(notebook, padding=12)
        charts_tab = ttk.Frame(notebook, padding=12)
        table_tab = ttk.Frame(notebook, padding=12)
        summary_tab = ttk.Frame(notebook, padding=12)
        notebook.add(overview_tab, text="Overview")
        notebook.add(charts_tab, text="Charts")
        notebook.add(table_tab, text="Results Table")
        notebook.add(summary_tab, text="Summary")

        self._build_overview_tab(overview_tab)
        self._build_charts_tab(charts_tab)
        self._build_table_tab(table_tab)
        self._build_summary_tab(summary_tab)

    def _build_overview_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        progress_frame = ttk.LabelFrame(parent, text="Progress", padding=10)
        progress_frame.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        progress_frame.columnconfigure(0, weight=1)
        ttk.Label(progress_frame, textvariable=self.progress_status_var).grid(row=0, column=0, sticky="w")
        ttk.Label(progress_frame, textvariable=self.progress_percent_var, font=("Segoe UI", 10, "bold")).grid(row=0, column=1, sticky="e")
        self.progress_bar = ttk.Progressbar(progress_frame, maximum=100, mode="determinate")
        self.progress_bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 8))
        self.log_text = ScrolledText(progress_frame, height=8, wrap="word")
        self.log_text.grid(row=2, column=0, columnspan=2, sticky="nsew")
        self.log_text.configure(state="disabled")
        self.log_text.tag_configure("good", foreground="#166534")
        self.log_text.tag_configure("warn", foreground="#b45309")
        self.log_text.tag_configure("error", foreground="#b91c1c")

        stats_frame = ttk.Frame(parent)
        stats_frame.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        for idx in range(3):
            stats_frame.columnconfigure(idx, weight=1)
        self._build_stat_card(stats_frame, 0, "Mean r - Raw", self.raw_stat_var)
        self._build_stat_card(stats_frame, 1, "Mean r - After Pixel", self.px_stat_var)
        self._build_stat_card(stats_frame, 2, "Mean r - After Full", self.int_stat_var)

        self.overview_plot = PlotPanel(parent, "Run correction to see the latest detail chart.")
        self.overview_plot.grid(row=2, column=0, sticky="nsew")

    def _build_stat_card(self, parent, column: int, title: str, value_var: tk.StringVar):
        frame = ttk.LabelFrame(parent, text=title, padding=10)
        frame.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 6, 0))
        ttk.Label(frame, textvariable=value_var, font=("Segoe UI", 18, "bold")).pack(anchor="center")

    def _build_charts_tab(self, parent):
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)

        list_frame = ttk.LabelFrame(parent, text="Available Results", padding=10)
        list_frame.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        self.chart_tree = ttk.Treeview(list_frame, columns=("ccd", "spark", "r_final"), show="headings", height=18)
        self.chart_tree.heading("ccd", text="CCD")
        self.chart_tree.heading("spark", text="Spark")
        self.chart_tree.heading("r_final", text="Final r")
        self.chart_tree.column("ccd", width=55, anchor="center")
        self.chart_tree.column("spark", width=60, anchor="center")
        self.chart_tree.column("r_final", width=80, anchor="center")
        self.chart_tree.grid(row=0, column=0, sticky="nsew")
        chart_scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.chart_tree.yview)
        chart_scroll.grid(row=0, column=1, sticky="ns")
        self.chart_tree.configure(yscrollcommand=chart_scroll.set)
        self.chart_tree.bind("<<TreeviewSelect>>", self._on_chart_selected)

        self.detail_plot = PlotPanel(parent, "Select a CCD/Spark result to inspect its chart.")
        self.detail_plot.grid(row=0, column=1, sticky="nsew")

    def _build_table_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)

        columns = ("ccd", "spark", "r_raw", "r_px", "delta_px", "r_int", "delta_int", "status")
        self.results_tree = ttk.Treeview(parent, columns=columns, show="headings")
        for column, title, width in (
            ("ccd", "CCD", 55),
            ("spark", "Spark", 60),
            ("r_raw", "r Raw", 90),
            ("r_px", "r +Pixel", 90),
            ("delta_px", "Delta Pixel", 95),
            ("r_int", "r +Intensity", 95),
            ("delta_int", "Delta Intensity", 100),
            ("status", "Status", 85),
        ):
            self.results_tree.heading(column, text=title)
            self.results_tree.column(column, width=width, anchor="center")

        self.results_tree.grid(row=0, column=0, sticky="nsew")
        y_scroll = ttk.Scrollbar(parent, orient="vertical", command=self.results_tree.yview)
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll = ttk.Scrollbar(parent, orient="horizontal", command=self.results_tree.xview)
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.results_tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        self.results_tree.bind("<Double-1>", self._on_results_double_click)

    def _build_summary_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        self.summary_plot = PlotPanel(parent, "Run correction to see summary metrics.")
        self.summary_plot.grid(row=0, column=0, sticky="nsew")

    def _browse_ref(self):
        path = filedialog.askopenfilename(title="Select Reference SDX", filetypes=[("SDX files", "*.sdx"), ("All files", "*.*")])
        if path:
            self.ref_path_var.set(path)

    def _browse_tgt(self):
        path = filedialog.askopenfilename(title="Select Target SDX", filetypes=[("SDX files", "*.sdx"), ("All files", "*.*")])
        if path:
            self.tgt_path_var.set(path)

    def _load_files(self):
        try:
            metadata = load_sdx_pair(self.state_data, self.ref_path_var.get().strip(), self.tgt_path_var.get().strip())
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))
            return

        active_numbers = metadata["active_ccds"]
        self.status_var.set(
            f"{metadata['ref_file']} <-> {metadata['tgt_file']} | {len(active_numbers)} active CCDs | {metadata['n_sparks']} sparks"
        )
        self.method_var.set("No run yet")
        self.file_info_var.set(
            f"Raw px/CCD: {metadata['raw_pixels']}\n"
            f"Active px/CCD: {metadata['active_pixels']}\n"
            f"CCDs total: {metadata['n_ccd']} | Active: {len(active_numbers)}\n"
            f"Sparks: {metadata['n_sparks']}"
        )

        if active_numbers:
            ccd_lines = []
            for info in metadata["ccd_info"]:
                marker = "on" if info["active"] else "off"
                ccd_lines.append(f"CCD {info['ccd']:>2}: {marker}  (Ref max {int(info['ref_max'])}, Tgt max {int(info['tgt_max'])})")
            self.active_ccds_var.set("\n".join(ccd_lines))
        else:
            self.active_ccds_var.set("No active CCDs were detected for the loaded files.")

        self._populate_scope_filters()
        self._reset_results_views(clear_log=True)
        self._set_action_states()

    def _populate_scope_filters(self):
        active_ccds = ["all"] + [str(ccd + 1) for ccd in self.state_data.active_ccds]
        sparks = ["all"] + [str(idx + 1) for idx in range(self.state_data.n_sparks)]
        self.ccd_scope_combo.configure(values=active_ccds)
        self.spark_scope_combo.configure(values=sparks)
        self.ccd_scope_var.set("all")
        self.spark_scope_var.set("all")

    def _sync_control_states(self):
        run_mode = self.run_mode_var.get()
        show_step_a = run_mode != "B_ONLY"
        show_step_b = run_mode != "A_ONLY"
        show_dtw_params = show_step_a and self.px_method_var.get() == "A2_DTW"
        show_ycorr_params = show_step_b and self.int_method_var.get() == "B1_YCorr"

        self.px_method_combo.configure(state="readonly" if show_step_a else "disabled")
        for widget in (self.dtw_window_entry, self.dtw_ds_entry, self.dtw_tau_entry):
            widget.configure(state="normal" if show_dtw_params else "disabled")

        self.int_method_combo.configure(state="readonly" if show_step_b else "disabled")
        for widget in (self.ycorr_rpx_entry, self.ycorr_low_entry, self.ycorr_high_entry):
            widget.configure(state="normal" if show_ycorr_params else "disabled")

    def _set_action_states(self):
        can_load = not self.running
        can_run = self.state_data.ready and bool(self.state_data.active_ccds) and not self.running
        can_export = bool(self.state_data.pixel_results) and not self.running

        self.ref_browse_btn.configure(state="normal" if can_load else "disabled")
        self.tgt_browse_btn.configure(state="normal" if can_load else "disabled")
        self.load_btn.configure(state="normal" if can_load else "disabled")
        self.run_btn.configure(state="normal" if can_run else "disabled")
        self.export_btn.configure(state="normal" if can_export else "disabled")

    def _reset_results_views(self, clear_log: bool):
        self.progress_bar["value"] = 0
        self.progress_status_var.set("Idle")
        self.progress_percent_var.set("0%")
        self.raw_stat_var.set("--")
        self.px_stat_var.set("--")
        self.int_stat_var.set("--")
        self.overview_plot.clear("Run correction to see the latest detail chart.")
        self.detail_plot.clear("Select a CCD/Spark result to inspect its chart.")
        self.summary_plot.clear("Run correction to see summary metrics.")
        self._clear_tree(self.chart_tree)
        self._clear_tree(self.results_tree)
        if clear_log:
            self._clear_log()

    def _clear_tree(self, tree: ttk.Treeview):
        for item in tree.get_children():
            tree.delete(item)

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _append_log(self, message: str, tag: str | None = None):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n", tag or ())
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _collect_run_params(self) -> dict:
        def parse_int(name: str, value: str, minimum: int = 1) -> int:
            try:
                parsed = int(value)
            except ValueError as exc:
                raise RuntimeError(f"{name} must be an integer.") from exc
            if parsed < minimum:
                raise RuntimeError(f"{name} must be >= {minimum}.")
            return parsed

        def parse_float(name: str, value: str) -> float:
            try:
                return float(value)
            except ValueError as exc:
                raise RuntimeError(f"{name} must be a number.") from exc

        params = {
            "run_mode": self.run_mode_var.get(),
            "px_method": self.px_method_var.get(),
            "int_method": self.int_method_var.get(),
            "selected_ccd": self.ccd_scope_var.get() or "all",
            "selected_spark": self.spark_scope_var.get() or "all",
            "dtw_window": parse_int("DTW window", self.dtw_window_var.get(), minimum=1),
            "dtw_tau": parse_int("DTW tau", self.dtw_tau_var.get(), minimum=1),
            "dtw_ds": parse_int("DTW downsample", self.dtw_ds_var.get(), minimum=1),
            "ycorr_rpx": parse_int("Y Correction region px", self.ycorr_rpx_var.get(), minimum=1),
            "ycorr_low": parse_float("Y Correction low factor", self.ycorr_low_var.get()),
            "ycorr_high": parse_float("Y Correction high factor", self.ycorr_high_var.get()),
        }
        if params["ycorr_low"] <= 0:
            raise RuntimeError("Y Correction low factor must be > 0.")
        if params["ycorr_high"] <= params["ycorr_low"]:
            raise RuntimeError("Y Correction high factor must be greater than the low factor.")
        return params

    def _start_run(self):
        if self.running:
            return
        try:
            params = self._collect_run_params()
        except Exception as exc:
            messagebox.showerror("Invalid parameters", str(exc))
            return

        self.running = True
        self._set_action_states()
        self._reset_results_views(clear_log=True)
        self.progress_status_var.set("Running correction...")
        self.method_var.set(RUN_MODE_LABELS.get(params["run_mode"], params["run_mode"]))
        self._append_log(
            f"Started {RUN_MODE_LABELS.get(params['run_mode'], params['run_mode'])} | "
            f"CCD={params['selected_ccd']} | Spark={params['selected_spark']}",
            tag="warn",
        )

        threading.Thread(target=self._run_worker, args=(params,), daemon=True).start()

    def _run_worker(self, params: dict):
        try:
            done_event = run_correction_pipeline(self.state_data, params, self.worker_queue.put)
            self.worker_queue.put(done_event)
        except Exception:
            self.worker_queue.put({"type": "error", "msg": traceback.format_exc()})

    def _poll_worker_queue(self):
        while True:
            try:
                event = self.worker_queue.get_nowait()
            except queue.Empty:
                break
            self._handle_worker_event(event)
        self.after(120, self._poll_worker_queue)

    def _handle_worker_event(self, event: dict):
        event_type = event.get("type")
        if event_type == "ccd_done":
            self.progress_bar["value"] = event["pct"]
            self.progress_status_var.set(f"Processing CCD {event['ccd']} / Spark {event['spark']}")
            self.progress_percent_var.set(f"{event['pct']}%")
            tag = "good" if event["r_int"] >= 0.95 else "warn" if event["r_int"] >= 0.85 else "error"
            self._append_log(
                f"CCD {event['ccd']:02d} Spark {event['spark']}  "
                f"raw={event['r_raw']:.4f}  +px={event['r_px']:.4f}  +int={event['r_int']:.4f}",
                tag=tag,
            )
        elif event_type == "done":
            self.running = False
            self._set_action_states()
            self.progress_bar["value"] = 100
            self.progress_status_var.set("Complete")
            self.progress_percent_var.set("100%")
            self._append_log("Run completed successfully.", tag="good")
            self._apply_results(event)
        elif event_type == "error":
            self.running = False
            self._set_action_states()
            self.progress_status_var.set("Failed")
            self._append_log(event["msg"].splitlines()[-1], tag="error")
            messagebox.showerror("Run failed", event["msg"])

    def _apply_results(self, _event: dict):
        metrics = self.state_data.summary_metrics
        self.raw_stat_var.set(f"{metrics.get('avg_raw', 0.0):.4f}")
        self.px_stat_var.set(f"{metrics.get('avg_px', 0.0):.4f}")
        self.int_stat_var.set(f"{metrics.get('avg_int', 0.0):.4f}")

        self._clear_tree(self.chart_tree)
        self._clear_tree(self.results_tree)

        for row in self.state_data.summary_rows:
            status = "OK" if row["r_int"] >= 0.95 else "WARN" if row["r_int"] >= 0.85 else "FAIL"
            iid = f"{row['ccd']}-{row['spark']}"
            self.chart_tree.insert("", "end", iid=iid, values=(row["ccd"], row["spark"], f"{row['r_int']:.4f}"))
            self.results_tree.insert(
                "",
                "end",
                iid=iid,
                values=(
                    row["ccd"],
                    row["spark"],
                    f"{row['r_raw']:.5f}",
                    f"{row['r_px']:.5f}",
                    f"{row['delta_px']:+.5f}",
                    f"{row['r_int']:.5f}",
                    f"{row['delta_int']:+.5f}",
                    status,
                ),
            )

        summary_fig = _build_summary_figure(self.state_data)
        if summary_fig is not None:
            self.summary_plot.show_figure(summary_fig)
        else:
            self.summary_plot.clear("No summary chart is available for this run.")

        if self.state_data.summary_rows:
            last_row = self.state_data.summary_rows[-1]
            iid = f"{last_row['ccd']}-{last_row['spark']}"
            self.chart_tree.selection_set(iid)
            self.chart_tree.focus(iid)
            self.chart_tree.see(iid)
            self._show_chart(last_row["ccd"], last_row["spark"])

    def _on_chart_selected(self, _event):
        selection = self.chart_tree.selection()
        if not selection:
            return
        ccd_text, spark_text, _ = self.chart_tree.item(selection[0], "values")
        self._show_chart(int(ccd_text), int(spark_text))

    def _on_results_double_click(self, _event):
        selection = self.results_tree.selection()
        if not selection:
            return
        ccd_text, spark_text, *_ = self.results_tree.item(selection[0], "values")
        iid = f"{ccd_text}-{spark_text}"
        if iid in self.chart_tree.get_children():
            self.chart_tree.selection_set(iid)
            self.chart_tree.focus(iid)
            self.chart_tree.see(iid)
        self._show_chart(int(ccd_text), int(spark_text))
        self.notebook.select(1)

    def _show_chart(self, ccd_no: int, spark_no: int):
        result = self.state_data.pixel_results.get((ccd_no - 1, spark_no - 1))
        if result is None:
            self.detail_plot.clear("The requested chart is not available.")
            self.overview_plot.clear("The requested chart is not available.")
            return

        meta = self.state_data.last_run_meta or {}
        detail_fig = _build_detail_figure(
            result,
            ccd_no,
            spark_no,
            meta.get("run_mode", "BOTH"),
            meta.get("px_method", "A2_DTW"),
            meta.get("int_method", "B1_YCorr"),
        )
        overview_fig = _build_detail_figure(
            result,
            ccd_no,
            spark_no,
            meta.get("run_mode", "BOTH"),
            meta.get("px_method", "A2_DTW"),
            meta.get("int_method", "B1_YCorr"),
        )
        self.detail_plot.show_figure(detail_fig)
        self.overview_plot.show_figure(overview_fig)

    def _export_results(self):
        if not self.state_data.pixel_results:
            return
        initial_dir = os.path.join(os.path.dirname(self.state_data.ref_path), "Output") if self.state_data.ref_path else BASE_DIR
        output_dir = filedialog.askdirectory(title="Choose export directory", initialdir=initial_dir, mustexist=False)
        if not output_dir:
            return
        try:
            saved, final_dir = export_results(self.state_data, output_dir)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        messagebox.showinfo("Export complete", f"Exported {saved} CCD/Spark folders to:\n{final_dir}")


if __name__ == "__main__":
    print("\n  OES Dashboard -> native desktop UI\n")
    app = OESDashboardApp()
    app.mainloop()
