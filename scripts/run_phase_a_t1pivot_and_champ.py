#!/usr/bin/env python3
"""Overnight Phase A: Verify T1-pivot PitchMA/RollEC_T1 + seeded champion across all 5 conditions."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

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


def load_champion_overrides(mode_val: int) -> Tuple[str, List[Tuple[str, str]]]:
    qp_path = os.path.join(_ROOT, "logs", "kuo20_coop_qpfree_unified_champion.json")
    base_path = os.path.join(_ROOT, "logs", "kuo20_coop_unified_champion.json")
    src = qp_path if os.path.exists(qp_path) else base_path
    with open(src, "r", encoding="utf-8") as f:
        doc = json.load(f)
    params = dict(doc.get("params", {}))
    params["premotor_allocator_mode"] = int(mode_val)
    params["tau_premotor_ode"] = 0.005
    params["gamma_premotor_ode"] = 3.0
    params["tau_gf_ode"] = 0.005
    ovr = [(k, str(int(v)) if k == "premotor_allocator_mode" else f"{float(v):.12g}") for k, v in params.items()]
    return src, ovr


def build_figure(records: List[Dict[str, Any]], out_png: str) -> None:
    by_key = {(r["tag"], r["mode"]): r for r in records}
    modes = ["PitchMA", "RollEC_T1", "RollEC", "APEO", "LatEC", "YawMA"]
    series = [
        ("osim_m4", ".osim Default (Mode 4)", ":", "#94a3b8", "^"),
        ("champ_m0", "Champion (Mode 0 QP)", "--", "#0284c7", "s"),
        ("champ_m4", "Champion (Mode 4 5ms/g=3)", "-", "#dc2626", "o"),
    ]
    fig, axes = plt.subplots(len(modes), 4, figsize=(21.5, 3.9 * len(modes)), dpi=145, squeeze=False)
    fig.patch.set_facecolor("#ffffff")

    for r_idx, mode in enumerate(modes):
        ax_g, ax_p, ax_t, ax_f = axes[r_idx]
        ref = by_key.get(("champ_m4", mode)) or by_key.get(("osim_m4", mode))
        keys = sorted(ref["freq_results"].keys(), key=lambda s: float(s)) if ref and ref["freq_results"] else []
        freqs = np.array([ref["freq_results"][k]["freq_hz"] for k in keys], dtype=float) if keys else np.array([])
        if len(freqs):
            ax_g.plot(freqs, [ref["freq_results"][k]["target_gain"] for k in keys], "k--o", lw=2.0, ms=4.5, label="Human Exp")
            ax_p.plot(freqs, [ref["freq_results"][k]["target_phase"] for k in keys], "k--o", lw=2.0, ms=4.5, label="Human Exp")

        for tag, lbl_base, ls, col, mk in series:
            rec = by_key.get((tag, mode))
            if not rec:
                continue
            lbl = f"{lbl_base} [{rec['total_score']:.0f}]" if not rec["aborted"] else f"{lbl_base} [ABORT]"
            if not rec["aborted"] and keys and rec["freq_results"]:
                ax_g.plot(freqs, [rec["freq_results"][k]["sim_gain"] for k in keys], linestyle=ls, marker=mk, color=col, lw=1.8, ms=4.2, label=lbl)
                ax_p.plot(freqs, [rec["freq_results"][k]["sim_phase"] for k in keys], linestyle=ls, marker=mk, color=col, lw=1.8, ms=4.2, label=lbl)
            tr = rec.get("traces", {})
            if tr and len(tr.get("t_post", [])) > 1:
                ax_t.plot(tr["t_post"], tr["vel_resid"], linestyle=ls, color=col, lw=1.25, alpha=0.88, label=f"{lbl_base} (HF={rec['hf_noise_rms']:.2f})")
                fft_f = np.asarray(tr["fft_freqs"], dtype=float)
                fft_m = np.asarray(tr["fft_mag"], dtype=float)
                msk = (fft_f >= 0.5) & (fft_f <= 25.0)
                if np.any(msk):
                    ax_f.plot(fft_f[msk], fft_m[msk], linestyle=ls, color=col, lw=1.5, label=f"{lbl_base} pk={rec['hf_peak_hz']:.1f}Hz")

        for ax, ylab, ttl in ((ax_g, "Gain", f"{mode} — Gain"), (ax_p, "Phase (deg)", f"{mode} — Phase")):
            if len(freqs):
                ax.set_xscale("log")
                ax.xaxis.set_minor_locator(ticker.NullLocator())
                ax.minorticks_off()
                ax.set_xticks(freqs)
                ax.set_xticklabels([f"{f:.2f}" for f in freqs], fontsize=7.2)
            ax.set_ylabel(ylab, fontsize=8.5, fontweight="bold")
            ax.set_title(ttl, fontsize=9.5, fontweight="bold")
            ax.grid(True, alpha=0.28)
            ax.legend(fontsize=6.8, loc="best")

        ax_t.set_title(f"{mode} — Residual Vel (t >= 5s)", fontsize=9.5, fontweight="bold")
        ax_t.set_ylabel("deg/s", fontsize=8.5, fontweight="bold")
        ax_t.grid(True, alpha=0.28)
        ax_t.legend(fontsize=6.8, loc="best")

        ax_f.set_title(f"{mode} — Residual FFT (0.5–25 Hz)", fontsize=9.5, fontweight="bold")
        ax_f.set_ylabel("deg/s", fontsize=8.5, fontweight="bold")
        ax_f.set_xlim(0.5, 25.0)
        ax_f.grid(True, alpha=0.28)
        ax_f.legend(fontsize=6.8, loc="best")

        if r_idx == len(modes) - 1:
            ax_g.set_xlabel("Frequency (Hz)", fontsize=8.5)
            ax_p.set_xlabel("Frequency (Hz)", fontsize=8.5)
            ax_t.set_xlabel("Time (s)", fontsize=8.5)
            ax_f.set_xlabel("Frequency (Hz)", fontsize=8.5)

    fig.suptitle("Phase A: T1-Pivot Compensation + Champion Seed Benchmark (Mode 4 vs Mode 0 QP)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=145)
    plt.close(fig)
    if sys.platform.startswith("win"):
        os.makedirs(ART_DIR, exist_ok=True)
        shutil.copy2(out_png, os.path.join(ART_DIR, os.path.basename(out_png)))


def main() -> int:
    t0 = time.time()
    src_path, ovr_m4 = load_champion_overrides(4)
    _, ovr_m0 = load_champion_overrides(0)
    print(f"[PHASE A] Seed champion: {src_path}", flush=True)

    tasks: List[Tuple[Any, ...]] = [
        ("osim_m4", "PitchMA", [("premotor_allocator_mode", "4")], 15.0, True),
        ("osim_m4", "RollEC_T1", [("premotor_allocator_mode", "4")], 15.0, True),
        ("champ_m4", "PitchMA", ovr_m4, 15.0, True),
        ("champ_m4", "RollEC_T1", ovr_m4, 15.0, True),
        ("champ_m4", "RollEC", ovr_m4, 15.0, True),
        ("champ_m4", "APEO", ovr_m4, 15.0, True),
        ("champ_m4", "LatEC", ovr_m4, 15.0, True),
        ("champ_m4", "YawMA", ovr_m4, 15.0, True),
        ("champ_m0", "PitchMA", ovr_m0, 15.0, True),
        ("champ_m0", "RollEC_T1", ovr_m0, 15.0, True),
    ]
    print(f"[PHASE A] Launching {len(tasks)} parallel 15.8s Bode runs...", flush=True)
    records: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=10) as pool:
        for res in pool.map(run_kuo20_axis_worker, tasks):
            records.append(res)

    print("\n=== PHASE A RESULTS ===", flush=True)
    hdr = f"{'Tag':<10} {'Mode':<10} {'Total':>9} {'Classic':>9} {'Gain':>7} {'Phase':>7} {'HF_pen':>7} {'HF_rms':>7} {'HF_Hz':>6} {'XVel':>6} {'dP':>5} {'R':>5} {'Y':>5} {'Abrt':>5}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in records:
        print(
            f"{r['tag']:<10} {r['mode']:<10} {r['total_score']:>9.2f} {r['classic_bode_score']:>9.2f} "
            f"{r['gain_loss_pts']:>7.1f} {r['phase_loss_pts']:>7.1f} {r['hf_penalty']:>7.1f} "
            f"{r['hf_noise_rms']:>7.3f} {r['hf_peak_hz']:>6.2f} {r['cross_vel_rms_degs']:>6.2f} "
            f"{r['post_pitch_dev_max_deg']:>5.2f} {r['post_roll_max_deg']:>5.2f} {r['post_yaw_rel_max_deg']:>5.2f} {str(r['aborted']):>5}",
            flush=True,
        )

    c_m4 = {r["mode"]: r for r in records if r["tag"] == "champ_m4"}
    sum3 = sum(c_m4[m]["total_score"] for m in ("APEO", "LatEC", "YawMA"))
    sum5 = sum(c_m4[m]["total_score"] for m in ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC_T1"))
    print(f"\n[SUMMARY champ_m4] 3-Axis (APEO+LatEC+YawMA) = {sum3:.2f} | 5-Axis (+PitchMA+RollEC_T1) = {sum5:.2f}", flush=True)

    out_json = os.path.join(_ROOT, "logs", "phase_a_t1pivot_champ.json")
    out_png = os.path.join(_ROOT, "results", "phase_a_t1pivot_champ.png")
    stripped = [{k: v for k, v in r.items() if k != "traces"} for r in records]
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "wall_s": round(time.time() - t0, 2),
            "seed_path": os.path.relpath(src_path, _ROOT),
            "champ_m4_sum3": round(sum3, 2),
            "champ_m4_sum5_t1": round(sum5, 2),
            "records": stripped,
        }, f, indent=2)
    build_figure(records, out_png)
    print(f"[PHASE A DONE] wall={time.time() - t0:.1f}s -> {out_json}, {out_png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
