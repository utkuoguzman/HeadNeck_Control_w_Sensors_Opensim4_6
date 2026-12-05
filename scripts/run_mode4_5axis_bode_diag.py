#!/usr/bin/env python3
"""Two-phase Mode 4 vs Mode 0 QP Bode & oscillation diagnostic across 5 Happee (2023) conditions.

Phase 1: PitchMA_Fig8 & RollEC_Fig7 (4 parallel workers)
Phase 2: APEO, LatEC, & YawMA (6 parallel workers)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Sequence, Tuple

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.run_kuo20dof_hyoid72_bode import ART_DIR, run_kuo20_axis_worker

TAGS = [
    ("mode0_qp", "Mode 0 (QP)", [("premotor_allocator_mode", "0")], "#0284c7", "--", "s"),
    ("mode4", "Mode 4 (QP-Free)", [("premotor_allocator_mode", "4")], "#dc2626", "-", "o"),
]

MODE_META: Dict[str, Tuple[str, str, str, Tuple[str, str]]] = {
    "PitchMA": ("PitchMA_Fig8 (Trunk Pitch -> Head Pitch)", "deg/deg", ".2f", ("r_rel_post", "y_rel_post")),
    "RollEC": ("RollEC_Fig7 (Trunk Roll -> Head Roll)", "deg/deg", ".2f", ("p_rel_post", "y_rel_post")),
    "APEO": ("APEO (AP Trans -> Head Pitch)", "deg/m", ".3f", ("r_rel_post", "y_rel_post")),
    "LatEC": ("LatEC (Lat Trans -> Head Roll)", "deg/m", ".2f", ("p_rel_post", "y_rel_post")),
    "YawMA": ("YawMA (Trunk Yaw -> Head Yaw)", "deg/deg", ".2f", ("p_rel_post", "r_rel_post")),
}

CROSSTALK_LABELS = {
    "p_rel_post": "p_rel",
    "r_rel_post": "r_rel",
    "y_rel_post": "y_rel",
}


def run_phase(modes: Sequence[str], max_workers: int) -> Dict[str, Dict[str, Any]]:
    """Run Mode 0 QP vs Mode 4 in parallel for the given list of Bode conditions."""
    tasks = [
        (tag, mode, ovr, 15.0, True)
        for mode in modes
        for tag, _lbl, ovr, _col, _ls, _mk in TAGS
    ]
    by_mode: Dict[str, Dict[str, Any]] = {m: {} for m in modes}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(run_kuo20_axis_worker, tasks):
            by_mode[res["mode"]][res["tag"]] = res
    return by_mode


def print_phase_table(title: str, modes: Sequence[str], by_mode: Dict[str, Dict[str, Any]], show_totals: bool = False) -> None:
    """Print concise comparison table of Bode, HF oscillation, and crosstalk metrics."""
    print(f"\n=== {title} ===", flush=True)
    header = (
        f"{'Mode':<8} {'Tag':<10} {'Total':>9} {'Classic':>9} {'Gain':>7} {'Phase':>7} "
        f"{'HF_pen':>8} {'HF_rms':>7} {'HF_Hz':>6} {'XVel':>6} "
        f"{'dPmax':>6} {'Rmax':>6} {'Ymax':>6} {'Abrt':>5}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for mode in modes:
        for tag, _lbl, _ovr, _col, _ls, _mk in TAGS:
            r = by_mode[mode][tag]
            print(
                f"{mode:<8} {tag:<10} {r['total_score']:>9.2f} {r['classic_bode_score']:>9.2f} "
                f"{r['gain_loss_pts']:>7.1f} {r['phase_loss_pts']:>7.1f} "
                f"{r['hf_penalty']:>8.1f} {r['hf_noise_rms']:>7.3f} {r['hf_peak_hz']:>6.2f} "
                f"{r['cross_vel_rms_degs']:>6.2f} {r['post_pitch_dev_max_deg']:>6.2f} "
                f"{r['post_roll_max_deg']:>6.2f} {r['post_yaw_rel_max_deg']:>6.2f} {str(r['aborted']):>5}",
                flush=True,
            )
    if show_totals:
        print("-" * len(header), flush=True)
        for tag, _lbl, _ovr, _col, _ls, _mk in TAGS:
            recs = [by_mode[m][tag] for m in modes]
            tot = sum(r["total_score"] for r in recs)
            cls = sum(r["classic_bode_score"] for r in recs)
            gl = sum(r["gain_loss_pts"] for r in recs)
            pl = sum(r["phase_loss_pts"] for r in recs)
            hfp = sum(r["hf_penalty"] for r in recs)
            print(
                f"{'SUM':<8} {tag:<10} {tot:>9.2f} {cls:>9.2f} {gl:>7.1f} {pl:>7.1f} {hfp:>8.1f}",
                flush=True,
            )


def strip_traces_for_json(by_mode: Dict[str, Dict[str, Any]], modes: Sequence[str], wall_s: float) -> Dict[str, Any]:
    """Strip bulky raw arrays so JSON logs stay compact and clean."""
    summary_modes: Dict[str, Dict[str, Any]] = {}
    for m in modes:
        summary_modes[m] = {}
        for tag, rec in by_mode[m].items():
            summary_modes[m][tag] = {k: v for k, v in rec.items() if k != "traces"}
    totals = {}
    for tag, _lbl, _ovr, _col, _ls, _mk in TAGS:
        recs = [summary_modes[m][tag] for m in modes]
        totals[tag] = {
            "total_score": round(sum(r["total_score"] for r in recs), 2),
            "classic_bode_score": round(sum(r["classic_bode_score"] for r in recs), 2),
            "gain_loss_pts": round(sum(r["gain_loss_pts"] for r in recs), 2),
            "phase_loss_pts": round(sum(r["phase_loss_pts"] for r in recs), 2),
            "hf_penalty": round(sum(r["hf_penalty"] for r in recs), 2),
            "pitch_crosstalk_penalty": round(sum(r["pitch_crosstalk_penalty"] for r in recs), 2),
            "any_aborted": any(r["aborted"] for r in recs),
        }
    return {
        "wall_s": round(wall_s, 2),
        "modes": list(modes),
        "totals": totals,
        "by_mode": summary_modes,
    }


def build_diagnostic_figure(
    modes: Sequence[str],
    by_mode: Dict[str, Dict[str, Any]],
    suptitle: str,
    out_png: str,
) -> None:
    """Plot N x 4 figure: Gain | Phase | Residual velocity & crosstalk | Residual FFT."""
    n_rows = len(modes)
    fig, axes = plt.subplots(n_rows, 4, figsize=(21.0, 4.4 * n_rows), dpi=150, squeeze=False)
    fig.patch.set_facecolor("#ffffff")

    for r_idx, mode in enumerate(modes):
        title_base, g_unit, f_fmt, xtalk_keys = MODE_META[mode]
        ax_g, ax_p, ax_t, ax_f = axes[r_idx]
        ax_t_xtalk = ax_t.twinx()

        # Reference Bode points
        ref_rec = by_mode[mode]["mode4"]
        if not ref_rec["freq_results"]:
            ref_rec = by_mode[mode]["mode0_qp"]
        if ref_rec["freq_results"]:
            keys = sorted(ref_rec["freq_results"].keys(), key=lambda s: float(s))
            freqs = np.array([ref_rec["freq_results"][k]["freq_hz"] for k in keys], dtype=float)
            tgt_g = np.array([ref_rec["freq_results"][k]["target_gain"] for k in keys], dtype=float)
            tgt_p = np.array([ref_rec["freq_results"][k]["target_phase"] for k in keys], dtype=float)
            ax_g.plot(freqs, tgt_g, "k--o", lw=2.0, ms=4.8, label="Human Exp")
            ax_p.plot(freqs, tgt_p, "k--o", lw=2.0, ms=4.8, label="Human Exp")
        else:
            keys, freqs = [], np.array([], dtype=float)

        for tag, lbl_base, _ovr, col, ls, mk in TAGS:
            rec = by_mode[mode][tag]
            lbl = (
                f"{lbl_base} [{rec['total_score']:.0f}]"
                if not rec["aborted"]
                else f"{lbl_base} [ABORT {rec['abort_time_s']}s]"
            )
            if not rec["aborted"] and rec["freq_results"] and keys:
                g_vals = [rec["freq_results"][k]["sim_gain"] for k in keys]
                p_vals = [rec["freq_results"][k]["sim_phase"] for k in keys]
                ax_g.plot(freqs, g_vals, linestyle=ls, marker=mk, color=col, lw=1.9, ms=4.5, label=lbl)
                ax_p.plot(freqs, p_vals, linestyle=ls, marker=mk, color=col, lw=1.9, ms=4.5, label=lbl)

            tr = rec.get("traces", {})
            if tr and len(tr.get("t_post", [])) > 1:
                t_post = np.asarray(tr["t_post"], dtype=float)
                vel_res = np.asarray(tr["vel_resid"], dtype=float)
                ax_t.plot(
                    t_post,
                    vel_res,
                    linestyle=ls,
                    color=col,
                    lw=1.35,
                    alpha=0.9,
                    label=f"{lbl_base} dV resid (HF={rec['hf_noise_rms']:.2f})",
                )
                if tag == "mode4":
                    x_styles = [(":", "#059669"), ("-.", "#7c3aed")]
                    for xk, (xls, xcol) in zip(xtalk_keys, x_styles):
                        ax_t_xtalk.plot(
                            t_post,
                            np.asarray(tr[xk], dtype=float),
                            linestyle=xls,
                            color=xcol,
                            lw=1.25,
                            alpha=0.85,
                            label=f"Mode 4 {CROSSTALK_LABELS[xk]} (deg)",
                        )

                fft_f = np.asarray(tr["fft_freqs"], dtype=float)
                fft_m = np.asarray(tr["fft_mag"], dtype=float)
                msk = (fft_f >= 0.5) & (fft_f <= 25.0)
                if np.any(msk):
                    ax_f.plot(
                        fft_f[msk],
                        fft_m[msk],
                        linestyle=ls,
                        color=col,
                        lw=1.6,
                        label=f"{lbl_base} pk={rec['hf_peak_hz']:.1f}Hz ({rec['hf_peak_amp_degs']:.2f})",
                    )

        for ax, ylab, stitle in (
            (ax_g, f"Gain ({g_unit})", f"{title_base} — Gain"),
            (ax_p, "Phase (deg)", f"{title_base} — Phase"),
        ):
            if len(freqs):
                ax.set_xscale("log")
                ax.xaxis.set_minor_locator(ticker.NullLocator())
                ax.minorticks_off()
                ax.set_xticks(freqs)
                ax.set_xticklabels([f"{f:{f_fmt}}" for f in freqs], fontsize=7.5)
            ax.set_ylabel(ylab, fontweight="bold", fontsize=8.5)
            ax.set_title(stitle, fontweight="bold", fontsize=9.5)
            ax.grid(True, alpha=0.28)
            ax.legend(fontsize=7.2, loc="best")

        ax_t.set_title(f"{mode} — Vel Residual & Crosstalk (t ≥ 5 s)", fontweight="bold", fontsize=9.5)
        ax_t.set_ylabel("Vel residual (deg/s)", fontweight="bold", fontsize=8.5)
        ax_t_xtalk.set_ylabel("Off-axis rel angle (deg)", fontweight="bold", fontsize=8.0, color="#4c1d95")
        ax_t.grid(True, alpha=0.28)
        h1, l1 = ax_t.get_legend_handles_labels()
        h2, l2 = ax_t_xtalk.get_legend_handles_labels()
        ax_t.legend(h1 + h2, l1 + l2, fontsize=6.7, loc="upper right")

        ax_f.set_title(f"{mode} — Residual FFT (0.5–25 Hz)", fontweight="bold", fontsize=9.5)
        ax_f.set_ylabel("Amplitude (deg/s)", fontweight="bold", fontsize=8.5)
        ax_f.set_xlim(0.5, 25.0)
        ax_f.grid(True, alpha=0.28)
        ax_f.legend(fontsize=7.2, loc="best")

        if r_idx == n_rows - 1:
            ax_g.set_xlabel("Frequency (Hz)", fontweight="bold", fontsize=8.5)
            ax_p.set_xlabel("Frequency (Hz)", fontweight="bold", fontsize=8.5)
            ax_t.set_xlabel("Time (s)", fontweight="bold", fontsize=8.5)
            ax_f.set_xlabel("Frequency (Hz)", fontweight="bold", fontsize=8.5)

    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    if sys.platform.startswith("win"):
        os.makedirs(ART_DIR, exist_ok=True)
        shutil.copy2(out_png, os.path.join(ART_DIR, os.path.basename(out_png)))


def main() -> int:
    # Phase 1: PitchMA_Fig8 & RollEC_Fig7
    t1 = time.time()
    p1_modes = ("PitchMA", "RollEC")
    print("[PHASE 1] Launching PitchMA & RollEC (Mode 0 QP vs Mode 4, 4 workers)...", flush=True)
    p1_by_mode = run_phase(p1_modes, max_workers=4)
    p1_wall = time.time() - t1
    print_phase_table("PHASE 1: PitchMA_Fig8 & RollEC_Fig7", p1_modes, p1_by_mode, show_totals=True)

    p1_json = os.path.join(_ROOT, "logs", "mode4_pitchma_rollec_diag.json")
    p1_png = os.path.join(_ROOT, "results", "mode4_pitchma_rollec_oscillations.png")
    with open(p1_json, "w", encoding="utf-8") as f:
        json.dump(strip_traces_for_json(p1_by_mode, p1_modes, p1_wall), f, indent=2)
    build_diagnostic_figure(
        p1_modes,
        p1_by_mode,
        "Phase 1: Mode 4 (QP-Free) vs Mode 0 (QP) — PitchMA_Fig8 & RollEC_Fig7 Bode + Oscillations",
        p1_png,
    )
    print(f"[PHASE 1 DONE] wall={p1_wall:.1f}s -> {p1_json}, {p1_png}", flush=True)

    # Phase 2: APEO, LatEC, YawMA
    t2 = time.time()
    p2_modes = ("APEO", "LatEC", "YawMA")
    print("\n[PHASE 2] Launching APEO, LatEC, YawMA (Mode 0 QP vs Mode 4, 6 workers)...", flush=True)
    p2_by_mode = run_phase(p2_modes, max_workers=6)
    p2_wall = time.time() - t2
    print_phase_table("PHASE 2: APEO / LatEC / YawMA", p2_modes, p2_by_mode, show_totals=True)

    p2_json = os.path.join(_ROOT, "logs", "mode4_3axis_bode_diag.json")
    p2_png = os.path.join(_ROOT, "results", "mode4_3axis_bode_oscillations.png")
    with open(p2_json, "w", encoding="utf-8") as f:
        json.dump(strip_traces_for_json(p2_by_mode, p2_modes, p2_wall), f, indent=2)
    build_diagnostic_figure(
        p2_modes,
        p2_by_mode,
        "Phase 2: Mode 4 (QP-Free) vs Mode 0 (QP) — APEO / LatEC / YawMA Bode + Oscillations",
        p2_png,
    )
    print(f"[PHASE 2 DONE] wall={p2_wall:.1f}s -> {p2_json}, {p2_png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
