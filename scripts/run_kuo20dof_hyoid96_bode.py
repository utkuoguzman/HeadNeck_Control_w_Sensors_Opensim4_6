#!/usr/bin/env python3
"""Full 15.8 s 3-Axis Bode Benchmark on HYOID_HeadNeckNeural_Model_Kuo20DOF.osim (96 Muscles: 72 HYOID + 24 Lit-Scaled Multifidus).

Compares persisted 20-DOF HYOID-96 (tau_lead_pole = 0.035 s, zero CLI overrides) and
tau_lead_pole = 0.045 s against:
  - 6-DOF HYOID_HeadNeckNeural_Model_KuoLigaments.osim (72 HYOID muscles)
  - 20-DOF HYOID-72 baseline (logs/kuo20dof_hyoid72_bode_summary.json)
  - Human experimental Bode targets (APEO, LatEC, YawMA)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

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

from scripts.run_kuo20dof_hyoid72_bode import ART_DIR, MODEL_20DOF_PATH, run_kuo20_axis_worker

OUT_JSON = os.path.join(_ROOT, "logs", "kuo20dof_hyoid96_bode_summary.json")
OUT_PNG = os.path.join(_ROOT, "results", "kuo20dof_hyoid96_vs_72_vs_6dof_bode.png")


def build_three_way_figure(payload: Dict[str, Any]) -> None:
    """Plot 3-axis Gain & Phase Bode comparison across 6-DOF(72), 20-DOF(72), and 20-DOF(96)."""
    by_tag = payload["by_tag"]
    fig, axes = plt.subplots(3, 2, figsize=(14.8, 12.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    series_specs = [
        ("kuo6_tau45ms", "6-DOF HYOID-72 (tau=0.045s)", "-.", "#0284c7", "^", 1.85),
        ("kuo20_72_tau45ms", "20-DOF HYOID-72 (tau=0.045s)", "--", "#64748b", "v", 1.75),
        ("kuo20_96_tau45ms", "20-DOF HYOID-96 (tau=0.045s)", ":", "#ea580c", "s", 1.9),
        ("kuo20_96_persisted", "20-DOF HYOID-96 Persisted (tau=0.035s)", "-", "#16a34a", "D", 2.4),
    ]
    axis_meta = [
        ("APEO", "APEO Head Pitch vs Spine X (deg/m)", ".3f"),
        ("LatEC", "LatEC Head Roll vs Spine Z (deg/m)", ".2f"),
        ("YawMA", "YawMA Global Yaw vs Trunk Yaw (deg/deg)", ".2f"),
    ]

    for row_idx, (md, title_base, f_fmt) in enumerate(axis_meta):
        ax_g, ax_p = axes[row_idx, 0], axes[row_idx, 1]
        ref_dict = by_tag["kuo20_96_persisted"][md]["freq_results"] or by_tag["kuo6_tau45ms"][md]["freq_results"]
        keys = sorted(ref_dict.keys(), key=lambda s: float(s))
        freqs = np.array([ref_dict[k]["freq_hz"] for k in keys], dtype=float)
        tgt_g = np.array([ref_dict[k]["target_gain"] for k in keys], dtype=float)
        tgt_p = np.array([ref_dict[k]["target_phase"] for k in keys], dtype=float)

        ax_g.plot(freqs, tgt_g, "k--o", lw=2.2, ms=5.5, label="Human Exp Target")
        ax_p.plot(freqs, tgt_p, "k--o", lw=2.2, ms=5.5, label="Human Exp Target")

        for tag, lbl_base, ls, col, mk, lw in series_specs:
            rec = by_tag[tag][md]
            lbl = f"{lbl_base} [{rec['total_score']:.0f}]" if not rec["aborted"] else f"{lbl_base} [ABORT {rec['abort_time_s']}s]"
            if not rec["aborted"] and rec["freq_results"]:
                g_vals = [rec["freq_results"][k]["sim_gain"] for k in keys]
                p_vals = [rec["freq_results"][k]["sim_phase"] for k in keys]
                ax_g.plot(freqs, g_vals, linestyle=ls, marker=mk, color=col, lw=lw, ms=4.8, label=lbl)
                ax_p.plot(freqs, p_vals, linestyle=ls, marker=mk, color=col, lw=lw, ms=4.8, label=lbl)
            else:
                ax_g.plot([], [], linestyle=ls, marker=mk, color=col, lw=lw, label=lbl)

        for ax, ylab, sub_t in (
            (ax_g, f"Gain ({'deg/m' if md != 'YawMA' else 'deg/deg'})", f"{title_base} — Gain"),
            (ax_p, "Phase (deg)", f"{title_base} — Phase"),
        ):
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.minorticks_off()
            ax.set_xticks(freqs)
            ax.set_xticklabels([f"{f:{f_fmt}}" for f in freqs], fontsize=8.0)
            ax.set_ylabel(ylab, fontweight="bold")
            ax.set_title(sub_t, fontweight="bold", fontsize=10.5)
            ax.grid(True, alpha=0.28)
            ax.legend(fontsize=7.3, loc="best")
            if row_idx == 2:
                ax.set_xlabel("Frequency (Hz)", fontweight="bold")

    fig.suptitle(
        "20-DOF Spine (72 HYOID + 24 Anderson-2004/Mortensen-2018 Multifidus, 12 AF Discs + 67 Ligaments) vs HYOID-72 & 6-DOF",
        fontsize=12.0,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    os.makedirs(ART_DIR, exist_ok=True)
    shutil.copy2(OUT_PNG, os.path.join(ART_DIR, os.path.basename(OUT_PNG)))


def main() -> int:
    t_wall0 = time.time()
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    with open(os.path.join(_ROOT, "logs", "adaptive_and_lead_verification.json"), encoding="utf-8") as f:
        s2_6dof = json.load(f)["suite2_lead_bode"]["by_tag"]
    with open(os.path.join(_ROOT, "logs", "kuo20dof_hyoid72_bode_summary.json"), encoding="utf-8") as f:
        s2_72 = json.load(f)["by_tag"]

    tasks: List[Tuple[str, str, List[Tuple[str, str]]]] = [
        ("kuo20_96_persisted", md, [])
        for md in ("APEO", "LatEC", "YawMA")
    ] + [
        ("kuo20_96_tau45ms", md, [("tau_lead_pole", "0.045")])
        for md in ("APEO", "LatEC", "YawMA")
    ]

    print(f"[INFO] Launching {len(tasks)} full 15.8 s 20-DOF HYOID-96 Bode simulations...", flush=True)
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for res in pool.map(run_kuo20_axis_worker, tasks):
            results.append(res)
            print(
                f"  [{res['tag']} {res['mode']}] score={res['total_score']:.2f} "
                f"(G={res['gain_loss_pts']:.1f}, P={res['phase_loss_pts']:.1f}, aborted={res['aborted']}, wall={res['wall_s']}s)",
                flush=True,
            )

    by_tag: Dict[str, Dict[str, Any]] = {
        "kuo6_tau21ms": s2_6dof["baseline_21ms"],
        "kuo6_tau45ms": s2_6dof["tau_lead_45ms"],
        "kuo20_72_tau21ms": s2_72["kuo20_tau21ms"],
        "kuo20_72_tau45ms": s2_72["kuo20_tau45ms"],
    }
    for r in results:
        by_tag.setdefault(r["tag"], {})[r["mode"]] = r

    payload = {
        "wall_total_s": round(time.time() - t_wall0, 2),
        "model": os.path.relpath(MODEL_20DOF_PATH, _ROOT),
        "by_tag": by_tag,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    build_three_way_figure(payload)
    print(f"[DONE] Saved {OUT_JSON} and {OUT_PNG} in {payload['wall_total_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
