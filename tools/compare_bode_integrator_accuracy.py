#!/usr/bin/env python3
"""Compare full-length 5-axis Bode simulations on Kuo20DOF v2 at accuracy=1e-4 vs 1e-3 (dt_max=0.001 s)."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
    "SIMB_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.run_kuo20dof_hyoid72_bode import run_kuo20_axis_worker

MODES: Tuple[str, ...] = ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC")
V2_OSIM = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
CHAMP_JSON = os.path.join(_ROOT, "logs", "kuo20_5axis_clean_sub5k_champion.json")
OUT_JSON = os.path.join(_ROOT, "logs", "v2_acc_1e4_vs_1e3_bode_comparison.json")
OUT_PNG = os.path.join(_ROOT, "results", "kuo20_v2_acc_1e4_vs_1e3_5axis_bode.png")
ART_PNG = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae\kuo20_v2_acc_1e4_vs_1e3_5axis_bode.png"


def _load_v2_neck_overrides() -> List[Tuple[str, Any]]:
    ov: Dict[str, Any] = {}
    if os.path.exists(CHAMP_JSON):
        with open(CHAMP_JSON, encoding="utf-8") as f:
            data = json.load(f)
        ov = dict(data.get("params", data))
    for k in (
        "enable_gvs", "enable_auditory_fusion", "enable_visual_fusion",
        "enable_eye_afferents", "enable_eye_head_synergy", "enable_gaze_ray_priority",
    ):
        ov[k] = False
    ov["enable_size_principle_recruitment"] = True
    ov["enable_retic_dynamics"] = True
    return list(ov.items())


def _run_wave(tag: str, acc_str: str, dtmax_str: str, overrides: List[Tuple[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], float]:
    os.environ["KUO20_MODEL_PATH"] = V2_OSIM
    os.environ["KUO20_INTEGRATOR_ACC"] = acc_str
    os.environ["KUO20_INTEGRATOR_DTMAX"] = dtmax_str
    tasks = [(f"{tag}_{m}", m, overrides, "auto", True, 1800.0) for m in MODES]
    print(f"[WAVE {tag}] Launching 5 modes at SemiExplicitEuler2 (acc={acc_str}, dt_max={dtmax_str})...", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(run_kuo20_axis_worker, tasks))
    wave_wall = time.perf_counter() - t0
    by_mode = {r["mode"]: r for r in results}
    print(f"[WAVE {tag}] Finished in {wave_wall:.1f}s.", flush=True)
    return by_mode, wave_wall


def _compute_metrics(r4: Dict[str, Any], r3: Dict[str, Any]) -> Dict[str, Any]:
    fr4 = r4.get("freq_results", {})
    fr3 = r3.get("freq_results", {})
    max_db_diff = 0.0
    max_ph_diff = 0.0
    for k in fr4:
        if k in fr3:
            g4 = max(float(fr4[k]["sim_gain"]), 1e-9)
            g3 = max(float(fr3[k]["sim_gain"]), 1e-9)
            db_d = abs(20.0 * math.log10(g3 / g4))
            ph_d = abs(((float(fr3[k]["sim_phase"]) - float(fr4[k]["sim_phase"]) + 180.0) % 360.0) - 180.0)
            if db_d > max_db_diff:
                max_db_diff = db_d
            if ph_d > max_ph_diff:
                max_ph_diff = ph_d

    tr4 = r4.get("traces", {})
    tr3 = r3.get("traces", {})
    wave_rms = 0.0
    wave_max = 0.0
    wave_corr = 1.0
    if tr4 and tr3 and tr4.get("t_post") and tr3.get("t_post"):
        t4 = np.asarray(tr4["t_post"], dtype=float)
        y4 = np.asarray(tr4["main_post"], dtype=float)
        t3 = np.asarray(tr3["t_post"], dtype=float)
        y3 = np.asarray(tr3["main_post"], dtype=float)
        if len(t3) != len(t4) or not np.allclose(t3, t4, atol=1e-6):
            y3_i = np.interp(t4, t3, y3)
        else:
            y3_i = y3
        diff = y3_i - y4
        wave_rms = float(np.sqrt(np.mean(diff ** 2)))
        wave_max = float(np.max(np.abs(diff)))
        if np.std(y4) > 1e-12 and np.std(y3_i) > 1e-12:
            wave_corr = float(np.corrcoef(y4, y3_i)[0, 1])

    tot4 = float(r4["total_score"])
    tot3 = float(r3["total_score"])
    w4 = float(r4["wall_s"])
    w3 = float(r3["wall_s"])
    return {
        "wall_1e4_s": round(w4, 2),
        "wall_1e3_s": round(w3, 2),
        "speedup": round(w4 / w3, 3) if w3 > 0 else 0.0,
        "aborted_1e4": bool(r4["aborted"]),
        "aborted_1e3": bool(r3["aborted"]),
        "total_1e4": round(tot4, 2),
        "total_1e3": round(tot3, 2),
        "total_diff": round(tot3 - tot4, 2),
        "total_rel_pct": round(100.0 * (tot3 - tot4) / max(tot4, 1e-6), 3),
        "gain_pts_1e4": float(r4["gain_loss_pts"]),
        "gain_pts_1e3": float(r3["gain_loss_pts"]),
        "phase_pts_1e4": float(r4["phase_loss_pts"]),
        "phase_pts_1e3": float(r3["phase_loss_pts"]),
        "xt_1e4": float(r4["pitch_crosstalk_penalty"]),
        "xt_1e3": float(r3["pitch_crosstalk_penalty"]),
        "hf8_1e4": float(r4["hf_gt8p5_rms_degs"]),
        "hf8_early_1e4": float(r4["hf_gt8p5_early3s_degs"]),
        "hf8_late_1e4": float(r4["hf_gt8p5_last3s_degs"]),
        "hf8_1e3": float(r3["hf_gt8p5_rms_degs"]),
        "hf8_early_1e3": float(r3["hf_gt8p5_early3s_degs"]),
        "hf8_late_1e3": float(r3["hf_gt8p5_last3s_degs"]),
        "hf8_diff": round(float(r3["hf_gt8p5_rms_degs"]) - float(r4["hf_gt8p5_rms_degs"]), 4),
        "max_abs_gain_db_diff": round(max_db_diff, 4),
        "max_abs_phase_deg_diff": round(max_ph_diff, 3),
        "wave_rms_diff_deg": round(wave_rms, 5),
        "wave_max_diff_deg": round(wave_max, 5),
        "wave_corr": round(wave_corr, 6),
    }


def _plot_overlay(w1: Dict[str, Dict[str, Any]], w2: Dict[str, Dict[str, Any]], metrics: Dict[str, Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(5, 4, figsize=(21, 18), dpi=150)
    fig.suptitle(
        "Kuo20DOF v2 Full 5-Axis Bode Overlay: SemiExplicitEuler2 acc=1e-4 vs acc=1e-3 (dt_max=1 ms)",
        fontsize=14, fontweight="bold", y=0.992,
    )

    for row_i, mode in enumerate(MODES):
        r4 = w1[mode]
        r3 = w2[mode]
        m = metrics[mode]
        ax_g, ax_p, ax_t, ax_f = axes[row_i]

        fr4 = sorted(r4.get("freq_results", {}).values(), key=lambda x: x["freq_hz"])
        fr3 = sorted(r3.get("freq_results", {}).values(), key=lambda x: x["freq_hz"])
        if fr4 and fr3:
            f_hz = [x["freq_hz"] for x in fr4]
            tg = [x["target_gain"] for x in fr4]
            g4 = [x["sim_gain"] for x in fr4]
            g3 = [x["sim_gain"] for x in fr3]
            tp = [x["target_phase"] for x in fr4]
            p4 = [x["sim_phase"] for x in fr4]
            p3 = [x["sim_phase"] for x in fr3]

            ax_g.loglog(f_hz, tg, "ko-", ms=4, lw=1.1, label="Target")
            ax_g.loglog(f_hz, g4, "-", color="#1d4ed8", lw=2.0, label="1e-4")
            ax_g.loglog(f_hz, g3, "--", color="#ea580c", lw=1.8, label="1e-3")
            ax_g.set_ylabel(f"{mode}\nGain", fontweight="bold")
            ax_g.grid(True, which="both", alpha=0.25)
            ax_g.text(0.03, 0.05, f"max|ΔG|={m['max_abs_gain_db_diff']:.3f} dB", transform=ax_g.transAxes, fontsize=8,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))

            ax_p.semilogx(f_hz, tp, "ko-", ms=4, lw=1.1, label="Target")
            ax_p.semilogx(f_hz, p4, "-", color="#1d4ed8", lw=2.0, label="1e-4")
            ax_p.semilogx(f_hz, p3, "--", color="#ea580c", lw=1.8, label="1e-3")
            ax_p.set_ylabel("Phase (deg)")
            ax_p.grid(True, which="both", alpha=0.25)
            ax_p.text(0.03, 0.05, f"max|Δφ|={m['max_abs_phase_deg_diff']:.2f}°", transform=ax_p.transAxes, fontsize=8,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))

        tr4 = r4.get("traces", {})
        tr3 = r3.get("traces", {})
        if tr4 and tr3 and tr4.get("t_post"):
            ax_t.plot(tr4["t_post"], tr4["main_post"], "-", color="#1d4ed8", lw=1.5, label="1e-4")
            ax_t.plot(tr3["t_post"], tr3["main_post"], "--", color="#ea580c", lw=1.3, label="1e-3")
            ax_t.set_ylabel("Head Ang (deg)")
            ax_t.grid(True, alpha=0.25)
            ax_t.text(0.03, 0.05, f"RMSΔ={m['wave_rms_diff_deg']:.4f}° | MaxΔ={m['wave_max_diff_deg']:.4f}°",
                      transform=ax_t.transAxes, fontsize=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))

        if tr4 and tr3 and tr4.get("fft_freqs"):
            f4 = np.asarray(tr4["fft_freqs"], dtype=float)
            m4 = np.asarray(tr4["fft_mag"], dtype=float)
            f3 = np.asarray(tr3["fft_freqs"], dtype=float)
            m3 = np.asarray(tr3["fft_mag"], dtype=float)
            mask4 = f4 <= 30.0
            mask3 = f3 <= 30.0
            ax_f.axvspan(8.5, 30.0, color="#fef2f2", alpha=0.65)
            ax_f.plot(f4[mask4], m4[mask4], "-", color="#1d4ed8", lw=1.4, label="1e-4")
            ax_f.plot(f3[mask3], m3[mask3], "--", color="#ea580c", lw=1.3, label="1e-3")
            ax_f.set_xlim(0, 30)
            ax_f.set_ylabel("Resid Vel FFT")
            ax_f.grid(True, alpha=0.25)
            ax_f.text(0.03, 0.78, f"hf8: {m['hf8_1e4']:.3f} vs {m['hf8_1e3']:.3f} °/s\nspd: {m['speedup']:.2f}x",
                      transform=ax_f.transAxes, fontsize=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85))

        if row_i == 0:
            ax_g.set_title("Bode Gain")
            ax_p.set_title("Bode Phase")
            ax_t.set_title("Post-Ramp Trajectory")
            ax_f.set_title("Residual Velocity FFT (0–30 Hz)")
            ax_g.legend(loc="upper right", fontsize=8)
        if row_i == 4:
            ax_g.set_xlabel("Frequency (Hz)")
            ax_p.set_xlabel("Frequency (Hz)")
            ax_t.set_xlabel("Time (s)")
            ax_f.set_xlabel("Frequency (Hz)")

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    shutil.copy2(OUT_PNG, ART_PNG)
    print(f"[PLOT] Saved {OUT_PNG} and copied to artifact.", flush=True)


def main() -> int:
    overrides = _load_v2_neck_overrides()
    w1, wall1 = _run_wave("acc1e4", "1e-4", "0.001", overrides)
    w2, wall2 = _run_wave("acc1e3", "1e-3", "0.001", overrides)

    metrics: Dict[str, Dict[str, Any]] = {}
    print("\n=== FULL 5-AXIS COMPARISON: acc=1e-4 vs acc=1e-3 (dt_max=0.001s) ===", flush=True)
    print(
        f"  {'Mode':8s} | {'W(1e-4)':>8s} | {'W(1e-3)':>8s} | {'SpdUp':>6s} | {'Tot(1e-4)':>9s} | {'Tot(1e-3)':>9s} | "
        f"{'ΔTot%':>7s} | {'max|ΔdB|':>8s} | {'max|Δφ|':>7s} | {'hf8(1e-4/1e-3)':>15s} | {'RMSΔ°':>8s}",
        flush=True,
    )
    print("  " + "-" * 116, flush=True)

    for mode in MODES:
        m = _compute_metrics(w1[mode], w2[mode])
        metrics[mode] = m
        print(
            f"  {mode:8s} | {m['wall_1e4_s']:7.1f}s | {m['wall_1e3_s']:7.1f}s | {m['speedup']:5.2f}x | "
            f"{m['total_1e4']:9.1f} | {m['total_1e3']:9.1f} | {m['total_rel_pct']:+6.2f}% | "
            f"{m['max_abs_gain_db_diff']:8.3f} | {m['max_abs_phase_deg_diff']:6.2f}° | "
            f"{m['hf8_1e4']:.3f} / {m['hf8_1e3']:.3f} | {m['wave_rms_diff_deg']:8.5f}",
            flush=True,
        )

    summary = {
        "model_path": V2_OSIM,
        "wave_wall_s": {"acc_1e4": round(wall1, 2), "acc_1e3": round(wall2, 2), "overall_speedup": round(wall1 / max(wall2, 1e-6), 3)},
        "by_mode": metrics,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[SAVED] {OUT_JSON}", flush=True)

    _plot_overlay(w1, w2, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
