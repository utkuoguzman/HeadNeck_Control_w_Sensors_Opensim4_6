#!/usr/bin/env python3
"""BushingForce rotational damping & stiffness sweep on APEO (15.8 s) across Full Closed-Loop and Passive u0."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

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

V2_OSIM = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
CHAMP_JSON = os.path.join(_ROOT, "logs", "kuo20_5axis_clean_sub5k_champion.json")
TMP_DIR = os.path.join(_ROOT, "logs", "_damp_sweep_tmp")
OUT_JSON = os.path.join(_ROOT, "logs", "v2_disc_damping_apeo_sweep.json")
OUT_PNG = os.path.join(_ROOT, "results", "v2_disc_damping_apeo_sweep.png")
ART_PNG = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae\v2_disc_damping_apeo_sweep.png"

SUBAXIAL_BUSHINGS = {
    "Spine_C7_Bushing",
    "C7_C6_Bushing",
    "C6_C5_Bushing",
    "C5_C4_Bushing",
    "C4_C3_Bushing",
    "C3_C2_Bushing",
}


def _load_seed_params(extra_ov: Dict[str, Any]) -> List[Tuple[str, Any]]:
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
    ov.update(extra_ov)
    return list(ov.items())


def _make_bushing_variant(
    dst_path: str,
    c_scale: float,
    c01_pitch_k: Optional[float] = None,
    add_subaxial_pitch_k: float = 0.0,
) -> Tuple[float, float]:
    tree = ET.parse(V2_OSIM)
    root = tree.getroot()
    pitch_damps: List[float] = []
    for bf in root.findall(".//ForceSet/objects/BushingForce"):
        nm = bf.attrib.get("name", "")
        rd_el = bf.find("rotational_damping")
        if rd_el is not None and rd_el.text:
            rc = [float(x) * c_scale for x in rd_el.text.split()]
            rd_el.text = f"{rc[0]:.6f} {rc[1]:.6f} {rc[2]:.6f}"
            pitch_damps.append(rc[2])
        rk_el = bf.find("rotational_stiffness")
        if rk_el is not None and rk_el.text:
            rk = [float(x) for x in rk_el.text.split()]
            if c01_pitch_k is not None and nm == "C1_skull_Bushing":
                rk[2] = float(c01_pitch_k)
            if add_subaxial_pitch_k != 0.0 and nm in SUBAXIAL_BUSHINGS:
                rk[2] += float(add_subaxial_pitch_k)
            rk_el.text = f"{rk[0]:.6f} {rk[1]:.6f} {rk[2]:.6f}"
    tree.write(dst_path, encoding="utf-8", xml_declaration=True)
    return (min(pitch_damps), max(pitch_damps)) if pitch_damps else (0.0, 0.0)


def _run_variant_worker(task: Tuple[str, str, float, str, Dict[str, Any], str, float, float]) -> Dict[str, Any]:
    tag, group, c_scale, variant_osim_path, extra_ov, regime_lbl, c_min, c_max = task
    os.environ["KUO20_MODEL_PATH"] = variant_osim_path
    os.environ["KUO20_INTEGRATOR_ACC"] = "1e-3"
    os.environ["KUO20_INTEGRATOR_DTMAX"] = "0.001"
    overrides = _load_seed_params(extra_ov)
    res = run_kuo20_axis_worker((tag, "APEO", overrides, "auto", False, 900.0))

    fr = res.get("freq_results", {})
    pts_0p3_5p6 = 0.0
    for k_str, fv in fr.items():
        if float(fv["freq_hz"]) < 7.0:
            pts_0p3_5p6 += float(fv["gain_loss_pts"]) + float(fv["phase_loss_pts"])
    p79 = fr.get("7.927", {})
    return {
        "tag": tag,
        "group": group,
        "regime": regime_lbl,
        "c_scale": c_scale,
        "c_pitch_min_nms": round(c_min, 4),
        "c_pitch_max_nms": round(c_max, 4),
        "aborted": bool(res["aborted"]),
        "abort_reason": res.get("abort_reason", ""),
        "wall_s": float(res["wall_s"]),
        "total_score": float(res["total_score"]),
        "score_0p3_5p6hz": round(pts_0p3_5p6, 1),
        "gain_7p93": float(p79.get("sim_gain", 0.0)),
        "gain_db_7p93": float(p79.get("gain_db_diff", 0.0)),
        "phase_7p93": float(p79.get("sim_phase", 0.0)),
        "phase_err_7p93": float(p79.get("phase_err", 0.0)),
        "pts_7p93": round(float(p79.get("gain_loss_pts", 0.0)) + float(p79.get("phase_loss_pts", 0.0)), 1),
        "hf8_rms": float(res.get("hf_gt8p5_rms_degs", 0.0)),
        "hf8_early": float(res.get("hf_gt8p5_early3s_degs", 0.0)),
        "hf8_late": float(res.get("hf_gt8p5_last3s_degs", 0.0)),
        "freq_results": fr,
    }


def _plot_sweep(rows: List[Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5), dpi=150)
    fig.suptitle(
        "Kuo20DOF v2 Disc Damping & Stiffness Sweep on APEO (Literature [0.05–1.5 N·m·s/rad] vs Extended Limits)",
        fontsize=13, fontweight="bold",
    )
    ax_g, ax_p = axes[0]
    ax_79, ax_sc = axes[1]

    full_rows = [r for r in rows if r["group"] == "full" and not r["aborted"]]
    pass_rows = [r for r in rows if r["group"] == "passive" and not r["aborted"]]
    full_rows.sort(key=lambda r: r["c_scale"])
    pass_rows.sort(key=lambda r: r["c_scale"])

    cmap = plt.get_cmap("viridis")
    for idx, r in enumerate(full_rows):
        pts = sorted(r["freq_results"].values(), key=lambda x: x["freq_hz"])
        f_hz = [x["freq_hz"] for x in pts]
        if idx == 0:
            ax_g.loglog(f_hz, [x["target_gain"] for x in pts], "ko-", lw=1.6, ms=5, label="Human Target", zorder=10)
            ax_p.semilogx(f_hz, [x["target_phase"] for x in pts], "ko-", lw=1.6, ms=5, label="Human Target", zorder=10)
        col = cmap(idx / max(1, len(full_rows) - 1))
        lw = 2.4 if abs(r["c_scale"] - 1.0) < 1e-6 else 1.5
        lbl = f"{r['tag']} ({r['c_scale']:.2f}×)"
        ax_g.loglog(f_hz, [x["sim_gain"] for x in pts], color=col, lw=lw, marker=".", label=lbl)
        ax_p.semilogx(f_hz, [x["sim_phase"] for x in pts], color=col, lw=lw, marker=".", label=lbl)

    for p_tag, p_ls, p_col in (("P_c0p00", "--", "#94a3b8"), ("P_c1p00", ":", "#475569")):
        pr = next((r for r in pass_rows if r["tag"] == p_tag), None)
        if pr:
            pts = sorted(pr["freq_results"].values(), key=lambda x: x["freq_hz"])
            ax_p.semilogx([x["freq_hz"] for x in pts], [x["sim_phase"] for x in pts], color=p_col, ls=p_ls, lw=1.6, label=f"{p_tag} (Passive)")

    for r_extra, col, ls in (
        (next((r for r in rows if r["tag"] == "F_c0p10_softC01" and not r["aborted"]), None), "#dc2626", "--"),
        (next((r for r in rows if r["tag"] == "F_c0p10_stiffDisc" and not r["aborted"]), None), "#d97706", "-."),
    ):
        if r_extra:
            pts = sorted(r_extra["freq_results"].values(), key=lambda x: x["freq_hz"])
            ax_g.loglog([x["freq_hz"] for x in pts], [x["sim_gain"] for x in pts], color=col, ls=ls, lw=1.6, label=r_extra["tag"])
            ax_p.semilogx([x["freq_hz"] for x in pts], [x["sim_phase"] for x in pts], color=col, ls=ls, lw=1.6, label=r_extra["tag"])

    ax_g.axvline(7.927, color="#ef4444", ls="--", alpha=0.4)
    ax_p.axvline(7.927, color="#ef4444", ls="--", alpha=0.4)
    ax_g.set_title("APEO Bode Gain vs. Disc Damping")
    ax_p.set_title("APEO Bode Phase vs. Disc Damping")
    ax_g.set_xlabel("Frequency (Hz)")
    ax_p.set_xlabel("Frequency (Hz)")
    ax_g.set_ylabel("Gain (deg/m)")
    ax_p.set_ylabel("Phase (deg)")
    ax_g.grid(True, which="both", alpha=0.25)
    ax_p.grid(True, which="both", alpha=0.25)
    ax_g.legend(fontsize=7.5, ncol=2, loc="lower right")
    ax_p.legend(fontsize=7.5, ncol=2, loc="lower left")

    # Bottom-Left: 7.927 Hz Gain & Phase vs c_scale (mapped to display x using c_max Nms/rad, floor 0.005 for log plotting of c=0)
    x_full = [max(0.005, r["c_scale"]) for r in full_rows]
    x_pass = [max(0.005, r["c_scale"]) for r in pass_rows]
    ax_79_ph = ax_79.twinx()
    ax_79.axvspan(0.06, 1.80, color="#dcfce7", alpha=0.55, label="Literature Band (0.05–1.5 N·m·s/rad)")
    l1 = ax_79.semilogx(x_full, [r["gain_7p93"] for r in full_rows], "o-", color="#1d4ed8", lw=2.0, label="Full Gain @7.93Hz")
    l2 = ax_79.semilogx(x_pass, [r["gain_7p93"] for r in pass_rows], "s--", color="#64748b", lw=1.6, label="Passive Gain @7.93Hz")
    l3 = ax_79.axhline(572.69, color="#1d4ed8", ls=":", lw=1.4, label="Target Gain (572.7)")
    l4 = ax_79_ph.semilogx(x_full, [r["phase_7p93"] for r in full_rows], "^-", color="#dc2626", lw=2.0, label="Full Phase @7.93Hz")
    l5 = ax_79_ph.semilogx(x_pass, [r["phase_7p93"] for r in pass_rows], "v--", color="#ea580c", lw=1.6, label="Passive Phase @7.93Hz")
    l6 = ax_79_ph.axhline(-247.62, color="#dc2626", ls=":", lw=1.4, label="Target Phase (-247.6°)")
    ax_79.set_title("7.927 Hz Gain & Phase vs. Damping Scale (0.005 = 0.00× Undamped)")
    ax_79.set_xlabel("Bushing Rotational Damping Scale (1.0× = 0.23–0.83 N·m·s/rad)")
    ax_79.set_ylabel("Gain @ 7.927 Hz (deg/m)", color="#1d4ed8")
    ax_79_ph.set_ylabel("Phase @ 7.927 Hz (deg)", color="#dc2626")
    ax_79.grid(True, which="both", alpha=0.25)
    lines = l1 + l2 + [l3] + l4 + l5 + [l6]
    ax_79.legend(lines, [ln.get_label() for ln in lines], fontsize=7.5, loc="center right")

    # Bottom-Right: Score 0.3-5.6 Hz, Total Score, and hf>8.5 Hz
    ax_sc_hf = ax_sc.twinx()
    ax_sc.axvspan(0.06, 1.80, color="#dcfce7", alpha=0.55)
    s1 = ax_sc.semilogx(x_full, [r["total_score"] for r in full_rows], "o-", color="#111827", lw=2.0, label="APEO Total Score")
    s2 = ax_sc.semilogx(x_full, [r["score_0p3_5p6hz"] for r in full_rows], "s-", color="#059669", lw=2.0, label="0.32–5.58 Hz Error Pts")
    s3 = ax_sc_hf.semilogx(x_full, [r["hf8_rms"] for r in full_rows], "^--", color="#7c3aed", lw=1.8, label="HF > 8.5 Hz (deg/s)")
    ax_sc.set_title("APEO 0.32–5.58 Hz Fit & HF Stability vs. Disc Damping")
    ax_sc.set_xlabel("Bushing Rotational Damping Scale")
    ax_sc.set_ylabel("Score Points (lower = better)")
    ax_sc_hf.set_ylabel("HF > 8.5 Hz RMS (deg/s)", color="#7c3aed")
    ax_sc.grid(True, which="both", alpha=0.25)
    slines = s1 + s2 + s3
    ax_sc.legend(slines, [ln.get_label() for ln in slines], fontsize=8, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    shutil.copy2(OUT_PNG, ART_PNG)
    print(f"[PLOT] Saved {OUT_PNG} and copied to artifact.", flush=True)


def main() -> int:
    os.makedirs(TMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    try:
        # Build variant XMLs cleanly once in main
        c_full_specs = [
            ("F_c0p00", 0.00, "Ext-Undamped"),
            ("F_c0p02", 0.02, "Ext-NearZero"),
            ("F_c0p10", 0.10, "Lit-InVitroLo"),
            ("F_c0p25", 0.25, "Lit-LowPost"),
            ("F_c0p50", 0.50, "Lit-MidLow"),
            ("F_c1p00", 1.00, "Lit-BaseV2"),
            ("F_c2p00", 2.00, "Lit-deJagerHi"),
            ("F_c4p00", 4.00, "Ext-Overdamp"),
        ]
        c_pass_specs = [
            ("P_c0p00", 0.00, "Ext-Undamped"),
            ("P_c0p02", 0.02, "Ext-NearZero"),
            ("P_c0p10", 0.10, "Lit-InVitroLo"),
            ("P_c0p25", 0.25, "Lit-LowPost"),
            ("P_c1p00", 1.00, "Lit-BaseV2"),
            ("P_c2p00", 2.00, "Lit-deJagerHi"),
        ]
        extra_specs = [
            ("F_c0p10_softC01", 0.10, "Struct-SoftC01", 1.50, 0.0),
            ("F_c0p10_stiffDisc", 0.10, "Struct-StiffDisc", None, 2.0),
        ]

        variant_cache: Dict[Tuple[float, Optional[float], float], Tuple[str, float, float]] = {}
        tasks: List[Tuple[str, str, float, str, Dict[str, Any], str, float, float]] = []

        def _get_var(c_sc: float, c01_k: Optional[float] = None, add_sub_k: float = 0.0) -> Tuple[str, float, float]:
            key = (c_sc, c01_k, add_sub_k)
            if key not in variant_cache:
                p = os.path.join(TMP_DIR, f"var_{len(variant_cache)}.osim")
                cmin, cmax = _make_bushing_variant(p, c_sc, c01_pitch_k=c01_k, add_subaxial_pitch_k=add_sub_k)
                variant_cache[key] = (p, cmin, cmax)
            return variant_cache[key]

        for tag, c_sc, reg in c_full_specs:
            p, cmin, cmax = _get_var(c_sc)
            tasks.append((tag, "full", c_sc, p, {}, reg, cmin, cmax))
        for tag, c_sc, reg in c_pass_specs:
            p, cmin, cmax = _get_var(c_sc)
            tasks.append((tag, "passive", c_sc, p, {"enable_vcr": False, "enable_ccr": False}, reg, cmin, cmax))
        for tag, c_sc, reg, c01_k, add_sub_k in extra_specs:
            p, cmin, cmax = _get_var(c_sc, c01_k, add_sub_k)
            tasks.append((tag, "struct", c_sc, p, {}, reg, cmin, cmax))

        print(f"[SWEEP] Launching {len(tasks)} APEO (15.8s, acc=1e-3) runs across 8 workers...", flush=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(_run_variant_worker, tasks))
        elapsed = time.perf_counter() - t0
        print(f"[SWEEP] Completed {len(rows)} runs in {elapsed:.1f}s.", flush=True)

        print(
            f"\n  {'Tag':18s} | {'Regime':16s} | {'c_pitch (Nms/rad)':17s} | {'Tot':>7s} | {'0.3-5.6':>7s} | "
            f"{'G@7.93(dB)':>14s} | {'Ph@7.93(Δ°)':>15s} | {'7.93pt':>7s} | {'hf8[e->l]':>13s} | Abrt",
            flush=True,
        )
        print("  " + "-" * 140, flush=True)
        for r in rows:
            crng = f"{r['c_pitch_min_nms']:.3f}-{r['c_pitch_max_nms']:.3f}"
            g_str = f"{r['gain_7p93']:5.1f}({r['gain_db_7p93']:+5.2f})"
            p_str = f"{r['phase_7p93']:6.1f}({r['phase_err_7p93']:+5.1f})"
            hf_str = f"{r['hf8_rms']:.2f}[{r['hf8_early']:.2f}->{r['hf8_late']:.2f}]"
            print(
                f"  {r['tag']:18s} | {r['regime']:16s} | {crng:17s} | {r['total_score']:7.0f} | {r['score_0p3_5p6hz']:7.0f} | "
                f"{g_str:>14s} | {p_str:>15s} | {r['pts_7p93']:7.0f} | {hf_str:>13s} | {r['aborted']}",
                flush=True,
            )

        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump({"elapsed_s": round(elapsed, 2), "rows": rows}, f, indent=2)
        print(f"[SAVED] {OUT_JSON}", flush=True)
        _plot_sweep(rows)
        return 0
    finally:
        shutil.rmtree(TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
