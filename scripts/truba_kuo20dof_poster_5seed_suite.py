#!/usr/bin/env python3
"""TRUBA Unified 83-Simulation Poster & 5-Seed Biological Noise Benchmark Suite.

Runs on the latest cooperative champion JSON (`--champion-json`):
  1. Noiseless full behavioral + SVG suite (23 sims):
     - 3 Bode 4-panel (APEO, LatEC, YawMA, 15.8 s)
     - 1 Voluntary 3D Attitude Tracking (18.0 s)
     - 4 C1 Horizontal Shift (2.0 s)
     - 14 Zheng 2g/3g Frontal Sled Urgency Sweep (0.7 s)
     - 1 B27.1 Anti-Buckling Pulse (0.65 s)
  2. Full 5-Seed Biological Sensorimotor Noise suite (seeds 42, 101, 202, 303, 404;
     enable_sensor_noise=True, enable_motor_noise=True, noise_scale=1.0; 60 sims):
     - 5 x 3 Bode (APEO, LatEC, YawMA, 15.8 s) -> 5-seed Complex EnsFRF & gamma^2
     - 5 x 1 Voluntary 3D (18.0 s) -> 5-seed Ensemble-Averaged 3D SS error & crosstalk
     - 5 x 1 B27.1 Anti-Buckling (0.65 s)
     - 5 x 4 C1 Horizontal Shift (2.0 s)
     - 5 x 3 Zheng Sled (2g u=+1, 3g u=0, 3g u=+1; 0.7 s)

Outputs:
  - results/poster_svgs/{bode_APEO,bode_LatEC,bode_YawMA,poster_voluntary_3d,poster_sled_2x2,poster_c1_shift_2x2}.svg
  - logs/kuo20_poster_5seed_metrics.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util"), os.path.join(_ROOT, "unit_tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["axes.unicode_minus"] = False

import scripts.generate_standard_plot as gsp
from scripts.plot_kuo20dof_standard_4panel import run_axis_for_standard_4panel
from scripts.run_kuo20dof_hyoid72_bode import run_kuo20_axis_worker
from scripts.run_kuo20dof_hyoid96_full_suites import (
    SHIFT_CASES,
    SLED_GS,
    SLED_URGENCIES,
    VOL_PHASES,
    run_shift_worker,
    run_sled_worker,
    run_voluntary_worker,
)
from scripts.run_kuo20dof_noise_impact_study import _run_b27_1_worker, _to_pairs
from scripts.truba_kuo20dof_ensfrf_5seed import (
    BODE_AXES,
    SEEDS,
    _compute_ens_frf,
    _compute_vol3d_ens,
)

DEFAULT_CHAMP = os.path.join(_ROOT, "logs", "kuo20_coop_unified_champion.json")
SVG_DIR = Path(_ROOT) / "results" / "poster_svgs"
OUT_JSON = Path(_ROOT) / "logs" / "kuo20_poster_5seed_metrics.json"

BODE_META = {
    "APEO": {"title": "APEO - Sagittal Pitch", "unit": "deg/m", "ref": "Happee et al. (2017)", "accent": "#059669"},
    "LatEC": {"title": "LatEC - Coronal Roll", "unit": "deg/m", "ref": "Happee et al. (2023)", "accent": "#2563eb"},
    "YawMA": {"title": "YawMA - Axial Yaw", "unit": "deg/deg", "ref": "Happee et al. (2023)", "accent": "#7c3aed"},
}


def _clean_svg(path: Path) -> None:
    txt = path.read_text(encoding="utf-8").replace("\u2014", "-").replace("\u2013", "-")
    path.write_text(txt, encoding="utf-8")


def _worker(job: Dict[str, Any]) -> Dict[str, Any]:
    cond = job["cond"]
    kind = job["kind"]
    params = job["params"]
    if kind in BODE_AXES:
        overrides = _to_pairs(params)
        if cond == "noiseless":
            res = run_axis_for_standard_4panel((kind, overrides))
        else:
            res = run_kuo20_axis_worker((f"{cond}_{kind}", kind, overrides, 15.0))
        return {"cond": cond, "kind": kind, "res": res}
    if kind == "B27_1":
        res = _run_b27_1_worker(cond, params)
        return {"cond": cond, "kind": "B27_1", "res": res}
    if kind == "voluntary":
        res = run_voluntary_worker({"ctrl_overrides": params})
        return {"cond": cond, "kind": "voluntary", "res": res}
    if kind.startswith("shift_"):
        sp = dict(job["spec"])
        sp["ctrl_overrides"] = params
        res = run_shift_worker(sp)
        return {"cond": cond, "kind": kind, "res": res}
    if kind.startswith("sled_"):
        res = run_sled_worker({"g_level": job["g_level"], "urgency": job["urgency"], "ctrl_overrides": params})
        return {"cond": cond, "kind": kind, "res": res}
    raise ValueError(f"Unknown job kind: {kind}")


def save_bode_svgs(bode_results: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_art = gsp.ART_DIR
    orig_copy = shutil.copyfile
    orig_suptitle = Figure.suptitle
    try:
        gsp.ART_DIR = str(out_dir)
        shutil.copyfile = lambda src, dst, *a, **kw: dst
        Figure.suptitle = lambda self, *a, **kw: None
        for mode in BODE_AXES:
            gsp.render_standard_4panel(bode_results[mode], f"bode_{mode}.svg")
            _clean_svg(out_dir / f"bode_{mode}.svg")
            print(f"[OK] Saved {out_dir / f'bode_{mode}.svg'}", flush=True)
    finally:
        gsp.ART_DIR = orig_art
        shutil.copyfile = orig_copy
        Figure.suptitle = orig_suptitle


def save_voluntary_strip_svg(vol_res: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = vol_res["trace"]
    t = np.array(tr["t"])
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 3.15), constrained_layout=True)
    axis_meta = [
        ("Pitch (Z-Axis)", "pitch", "ref_pitch", "#0f766e"),
        ("Roll (X-Axis)", "roll", "ref_roll", "#2563eb"),
        ("Yaw (Y-Axis)", "yaw", "ref_yaw", "#9333ea"),
    ]
    bnds = [ph["t_start"] for ph in VOL_PHASES[1:]]
    for col, (title, ak, rk, color) in enumerate(axis_meta):
        ax = axes[col]
        ax.plot(t, tr[rk], "--", color="#64748b", lw=1.4, label="SE(3) 3rd-Order Ref")
        ax.plot(t, tr[ak], "-", color=color, lw=2.0, label="Actual Skull (deg)")
        for b in bnds:
            ax.axvline(b, color="#cbd5e1", lw=0.7, ls=":")
        ax.set_title(f"{title} - Attitude Tracking", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Angle [deg]")
        ax.set_xlabel("Time [s]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right")
    out = out_dir / "poster_voluntary_3d.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    _clean_svg(out)
    print(f"[OK] Saved {out}", flush=True)


def save_sled_2x2_svg(sled_results: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_gu = {(round(r["g_level"], 1), round(r["urgency"], 2)): r for r in sled_results}
    cmap_u = {
        -1.00: ("#dc2626", "-", "u = -1.00 (Passive)"),
        -0.50: ("#ea580c", "--", "u = -0.50 (Low Alert)"),
        -0.25: ("#d97706", "-.", "u = -0.25 (Relaxed)"),
        0.00: ("#0f766e", "-", "u =  0.00 (Reflex Only)"),
        0.20: ("#0284c7", "--", "u = +0.20 (Pre-Brace)"),
        0.50: ("#2563eb", "-.", "u = +0.50 (Mod. Brace)"),
        1.00: ("#4338ca", "-", "u = +1.00 (Max Brace)"),
    }
    corridors = {
        2.0: (33.0, 40.0, "NBDL 2G corridor (33-40°)"),
        3.0: (40.0, 47.0, "NBDL 3G corridor (40-47°)"),
    }
    splen_tgts = {
        2.0: (0.50, "Zheng 2021 2G peak (~0.50)"),
        3.0: (0.60, "Zheng 2021 3G peak (~0.60)"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), constrained_layout=True)

    for row, g in enumerate(SLED_GS):
        ax = axes[row, 0]
        c_lo, c_hi, c_lbl = corridors[g]
        ax.axhspan(c_lo, c_hi, color="#f59e0b", alpha=0.16, label=c_lbl)
        ax.axhline(c_lo, color="#d97706", ls="--", lw=1.0, alpha=0.85)
        ax.axhline(c_hi, color="#d97706", ls="--", lw=1.0, alpha=0.85)

        ax_g = ax.twinx()
        ref_tr = by_gu[(g, 0.00)]["trace"]
        ax_g.fill_between(ref_tr["t_ms"], 0.0, ref_tr["sled_g"], color="#cbd5e1", alpha=0.32)
        ax_g.set_ylim(0, g * 1.4)
        ax_g.set_ylabel("Sled [g]", color="#64748b", fontsize=8.0)

        for u in SLED_URGENCIES:
            tr = by_gu[(g, round(u, 2))]["trace"]
            clr, ls, lbl = cmap_u[round(u, 2)]
            ax.plot(tr["t_ms"], tr["flex_deg"], color=clr, ls=ls, lw=1.7, label=lbl if row == 0 else None)
        ax.set_xlim(-20.0, 350.0)
        ax.set_title(f"{int(g)}G Frontal Sled - Head Flexion vs Urgency", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Time wrt Impact Onset [ms]", fontsize=8.5)
        ax.set_ylabel("Head Flexion [deg]", fontsize=8.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.2, loc="upper left" if row == 1 else "lower right")

        ax_m = axes[row, 1]
        s_tgt, s_lbl = splen_tgts[g]
        ax_m.axhline(s_tgt, color="#dc2626", ls="--", lw=1.4, alpha=0.9, label=s_lbl)
        for u in (-1.00, 0.00, 0.20, 0.50, 1.00):
            tr = by_gu[(g, round(u, 2))]["trace"]
            clr, ls, lbl = cmap_u[round(u, 2)]
            ax_m.plot(tr["t_ms"], tr["splen_act"], color=clr, ls=ls, lw=1.7, label=lbl if row == 1 else None)
        ax_m.set_xlim(-20.0, 350.0)
        ax_m.set_ylim(0, 1.05)
        ax_m.set_title(f"{int(g)}G Extensor Muscle Activation (Splenius)", fontsize=9.8, fontweight="bold")
        ax_m.set_xlabel("Time wrt Impact Onset [ms]", fontsize=8.5)
        ax_m.set_ylabel("Mean Activation [0..1]", fontsize=8.5)
        ax_m.grid(alpha=0.25)
        ax_m.legend(fontsize=6.2, loc="upper left")

    out = out_dir / "poster_sled_2x2.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    _clean_svg(out)
    print(f"[OK] Saved {out}", flush=True)


def save_shift_2x2_svg(shift_results: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {r["spec"]["id"]: r for r in shift_results}
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 5.8), constrained_layout=True)

    ax = axes[0, 0]
    for idx, (cid, c_act, c_ref, lbl) in enumerate([
        ("AP_Protraction_+2.0cm", "#0f766e", "#14b8a6", "+2.0 cm Protraction"),
        ("AP_Retraction_-1.5cm", "#b91c1c", "#f87171", "-1.5 cm Retraction"),
    ]):
        tr = by_id[cid]["trace"]
        ax.plot(tr["t"], tr["ap_cm"], "-", color=c_act, lw=2.0, label=f"{lbl} (True)")
        ax.plot(tr["t"], tr["ref_ap_cm"], "--", color=c_ref, lw=1.3, label=f"{lbl} (Ref)")
        ax.plot(tr["t"], tr["cun_ap_cm"], ":", color="#334155", lw=1.2, label="Spindle Est. (Cuneate)" if idx == 0 else None)
    ax.axvline(0.15, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("A. Sagittal C1 AP Protraction & Retraction", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("C1 AP Shift [cm]", fontsize=8.5)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper right")

    ax = axes[0, 1]
    for idx, (cid, c_act, c_ref, lbl) in enumerate([
        ("Lat_Right_+0.6cm", "#1d4ed8", "#60a5fa", "+0.6 cm Right Glide"),
        ("Lat_Left_-0.6cm", "#7e22ce", "#c084fc", "-0.6 cm Left Glide"),
    ]):
        tr = by_id[cid]["trace"]
        ax.plot(tr["t"], tr["lat_cm"], "-", color=c_act, lw=2.0, label=f"{lbl} (True)")
        ax.plot(tr["t"], tr["ref_lat_cm"], "--", color=c_ref, lw=1.3, label=f"{lbl} (Ref)")
        ax.plot(tr["t"], tr["cun_lat_cm"], ":", color="#334155", lw=1.2, label="Spindle Est. (Cuneate)" if idx == 0 else None)
    ax.axvline(0.15, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("B. Coronal C1 Left & Right Lateral Glide", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("C1 Lateral Shift [cm]", fontsize=8.5)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper right")

    ax = axes[1, 0]
    tr_p = by_id["AP_Protraction_+2.0cm"]["trace"]
    tr_r = by_id["AP_Retraction_-1.5cm"]["trace"]
    tr_l = by_id["Lat_Right_+0.6cm"]["trace"]
    ax.plot(tr_p["t"], tr_p["p_up"], "-", color="#0f766e", lw=1.8, label="Protraction C0-C1 Pitch")
    ax.plot(tr_p["t"], tr_p["p_low"], "--", color="#0f766e", lw=1.6, label="Protraction C2-T1 Pitch")
    ax.plot(tr_r["t"], tr_r["p_up"], "-", color="#b91c1c", lw=1.8, label="Retraction C0-C1 Pitch")
    ax.plot(tr_r["t"], tr_r["p_low"], "--", color="#b91c1c", lw=1.6, label="Retraction C2-T1 Pitch")
    ax.plot(tr_l["t"], tr_l["r_low"], "-", color="#1d4ed8", lw=1.5, label="Right Glide C2-T1 Roll")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_title("C. Anti-Phase Cervical S-Curve Joint Sharing", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Joint Angle [deg]", fontsize=8.5)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, ncol=2, loc="lower left")

    ax = axes[1, 1]
    ax.plot(tr_p["t"], tr_p["pitch"], "-", color="#0f766e", lw=1.8, label="Protraction Skull Pitch")
    ax.plot(tr_r["t"], tr_r["pitch"], "-", color="#b91c1c", lw=1.8, label="Retraction Skull Pitch")
    ax.plot(tr_l["t"], tr_l["roll"], "-", color="#1d4ed8", lw=1.8, label="Right Glide Skull Roll")
    ax.plot(tr_l["t"], tr_l["yaw"], ":", color="#64748b", lw=1.5, label="Right Glide Skull Yaw")
    ax.axhspan(-1.5, 1.5, color="#10b981", alpha=0.10, label="±1.5° Levelness Band")
    ax.set_title("D. Skull Attitude Levelness During C1 Shift", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Skull Attitude [deg]", fontsize=8.5)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.set_ylim(-2.5, 2.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.0, loc="upper right")

    out = out_dir / "poster_c1_shift_2x2.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    _clean_svg(out)
    print(f"[OK] Saved {out}", flush=True)


def _scalar_seed_row(metric: str, v0: float, seed_vals: List[float], note: str = "5-seed mean") -> Dict[str, Any]:
    v_mean = float(np.mean(seed_vals))
    v_sd = float(np.std(seed_vals, ddof=1)) if len(seed_vals) >= 2 else 0.0
    pct = 100.0 * (v_mean - v0) / max(abs(v0), 1e-9)
    return {
        "metric": metric,
        "method": note,
        "noiseless": round(v0, 4),
        "noisy_5seed": round(v_mean, 4),
        "noisy_5seed_sd": round(v_sd, 4),
        "noisy_min": round(float(np.min(seed_vals)), 4),
        "noisy_max": round(float(np.max(seed_vals)), 4),
        "pct_change": round(pct, 2),
    }


def _bode_export(res: Dict[str, Any]) -> Dict[str, Any]:
    mode = res["mode"]
    meta = BODE_META[mode]
    fkeys = list(res["freq_results"].keys())
    fr = res["freq_results"]
    return {
        "mode": mode,
        "title": meta["title"],
        "unit": meta["unit"],
        "ref": meta["ref"],
        "accent": meta["accent"],
        "bode_score": float(res["classic_bode_score"]),
        "total_score": float(res["total_score"]),
        "gain_loss": float(res["gain_loss_pts"]),
        "phase_loss": float(res["phase_loss_pts"]),
        "corr_vel": float(res["corr_vel"]),
        "aborted": bool(res["aborted"]),
        "freqs": [float(fr[k]["freq_hz"]) for k in fkeys],
        "sim_gain": [float(fr[k]["sim_gain"]) for k in fkeys],
        "tgt_gain": [float(fr[k]["target_gain"]) for k in fkeys],
        "sim_phase": [float(fr[k]["sim_phase"]) for k in fkeys],
        "tgt_phase": [float(fr[k]["target_phase"]) for k in fkeys],
        "freq_results": fr,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="TRUBA 83-sim Poster + 5-Seed Noise Benchmark Suite")
    ap.add_argument("--champion-json", default=DEFAULT_CHAMP)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.champion_json, "r", encoding="utf-8") as f:
        champ = json.load(f)
    base_params = dict(champ.get("params", champ))

    p_clean = {**base_params, "enable_sensor_noise": False, "enable_motor_noise": False, "noise_scale": 1.0, "noise_seed": 42}

    jobs: List[Dict[str, Any]] = []
    # 1. Noiseless full behavioral + SVG suite (23 sims)
    for md in BODE_AXES:
        jobs.append({"cond": "noiseless", "kind": md, "params": p_clean})
    jobs.append({"cond": "noiseless", "kind": "B27_1", "params": p_clean})
    jobs.append({"cond": "noiseless", "kind": "voluntary", "params": p_clean})
    for sp in SHIFT_CASES:
        jobs.append({"cond": "noiseless", "kind": f"shift_{sp['id']}", "spec": sp, "params": p_clean})
    for g in SLED_GS:
        for u in SLED_URGENCIES:
            if abs(g - 2.0) < 0.1 and abs(u - 1.0) < 0.05:
                utag = "sled_2g_u1"
            elif abs(g - 3.0) < 0.1 and abs(u - 0.0) < 0.05:
                utag = "sled_3g_u0"
            elif abs(g - 3.0) < 0.1 and abs(u - 1.0) < 0.05:
                utag = "sled_3g_u1"
            else:
                utag = f"sled_{int(g)}g_u{round(u,2):+.2f}".replace("+", "p").replace("-", "m").replace(".", "")
            jobs.append({"cond": "noiseless", "kind": utag, "g_level": float(g), "urgency": float(u), "params": p_clean})

    # 2. 5-Seed full biological noise benchmark (5 x 12 = 60 sims)
    for sd in SEEDS:
        cond = f"seed{sd}"
        p_noisy = {**base_params, "enable_sensor_noise": True, "enable_motor_noise": True, "noise_scale": 1.0, "noise_seed": int(sd)}
        for md in BODE_AXES:
            jobs.append({"cond": cond, "kind": md, "params": p_noisy})
        jobs.append({"cond": cond, "kind": "B27_1", "params": p_noisy})
        jobs.append({"cond": cond, "kind": "voluntary", "params": p_noisy})
        for sp in SHIFT_CASES:
            jobs.append({"cond": cond, "kind": f"shift_{sp['id']}", "spec": sp, "params": p_noisy})
        for tag, g, u in [("sled_2g_u1", 2.0, 1.0), ("sled_3g_u0", 3.0, 0.0), ("sled_3g_u1", 3.0, 1.0)]:
            jobs.append({"cond": cond, "kind": tag, "g_level": float(g), "urgency": float(u), "params": p_noisy})

    if args.dry_run:
        print(
            f"[DRY-RUN OK] champion={args.champion_json} | jobs={len(jobs)} "
            f"(23 noiseless + 5 seeds {SEEDS} x 12 = 60 noisy) | workers={args.workers} | "
            f"tau_lead_pole={base_params.get('tau_lead_pole'):.4f}, Kp_mahony={base_params.get('Kp_mahony')}, "
            f"c_oto_schur={base_params.get('c_oto_schur')}"
        )
        return 0

    t0 = time.time()
    print(f"[START Poster5S] champion={args.champion_json} jobs={len(jobs)} workers={args.workers}", flush=True)
    out_map: Dict[str, Dict[str, Any]] = {"noiseless": {}}
    for sd in SEEDS:
        out_map[f"seed{sd}"] = {}

    n_done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_worker, j) for j in jobs]
        for fut in as_completed(futs):
            item = fut.result()
            cond, kind, raw = item["cond"], item["kind"], item["res"]
            out_map[cond][kind] = raw
            n_done += 1
            ab = bool(raw.get("aborted", False))
            if kind in BODE_AXES:
                print(
                    f"  [{n_done:2d}/{len(jobs)}] [{cond:9s} | {kind:18s}] classic={raw['classic_bode_score']:.2f} "
                    f"total={raw['total_score']:.2f} aborted={ab} wall={raw.get('wall_s', 0):.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"  [{n_done:2d}/{len(jobs)}] [{cond:9s} | {kind:22s}] aborted={ab} wall={raw.get('wall_s', 0):.1f}s",
                    flush=True,
                )

    # Render 6 noiseless vector SVGs
    nl = out_map["noiseless"]
    bode_res = {md: nl[md] for md in BODE_AXES}
    vol_res = nl["voluntary"]
    shift_res = [nl[f"shift_{sp['id']}"] for sp in SHIFT_CASES]
    sled_res = [v for k, v in nl.items() if k.startswith("sled_")]

    save_bode_svgs(bode_res, SVG_DIR)
    save_voluntary_strip_svg(vol_res, SVG_DIR)
    save_sled_2x2_svg(sled_res, SVG_DIR)
    save_shift_2x2_svg(shift_res, SVG_DIR)

    # 5-seed complex EnsFRF across all 3 Bode axes
    axes_ens = {}
    for axis in BODE_AXES:
        slist = [out_map[f"seed{sd}"][axis] for sd in SEEDS]
        axes_ens[axis] = _compute_ens_frf(bode_res[axis], slist)

    # 5-seed Ensemble-Averaged Voluntary 3D
    vol_ens = _compute_vol3d_ens(vol_res, [out_map[f"seed{sd}"]["voluntary"] for sd in SEEDS])

    # 5-seed scalar noise metrics (B27.1, C1 Shift, Sleds)
    b27_row = _scalar_seed_row(
        "B27.1 Anti-Buckling (%)",
        float(nl["B27_1"]["b27_pct"]),
        [float(out_map[f"seed{sd}"]["B27_1"]["b27_pct"]) for sd in SEEDS],
    )

    def _shift_summary(cond_dict: Dict[str, Any]) -> Tuple[float, float]:
        errs, atts = [], []
        for sp in SHIFT_CASES:
            sm = cond_dict[f"shift_{sp['id']}"]["summary"]
            actual_cm = float(sm["final_ap_cm"]) if sm["axis"] == "ap" else float(sm["final_lat_cm"])
            errs.append(abs(actual_cm - float(sm["target_cm"])))
            atts.append(max(float(sm["max_abs_pitch_deg"]), float(sm["max_abs_roll_deg"]), float(sm["max_abs_yaw_deg"])))
        return float(np.mean(errs)), float(np.max(atts))

    sh_err_nl, sh_att_nl = _shift_summary(nl)
    sh_pairs = [_shift_summary(out_map[f"seed{sd}"]) for sd in SEEDS]
    sh_err_row = _scalar_seed_row("C1 Shift Mean Err (cm)", sh_err_nl, [p[0] for p in sh_pairs])
    sh_att_row = _scalar_seed_row("C1 Max Head Tilt (°)", sh_att_nl, [p[1] for p in sh_pairs])

    sled_2g_u1_row = _scalar_seed_row(
        "2g Sled u=+1 Peak Flex (°)",
        float(nl["sled_2g_u1"]["summary"]["peak_flex_deg"]),
        [float(out_map[f"seed{sd}"]["sled_2g_u1"]["summary"]["peak_flex_deg"]) for sd in SEEDS],
    )
    sled_3g_u0_row = _scalar_seed_row(
        "3g Sled u=0 Peak Flex (°)",
        float(nl["sled_3g_u0"]["summary"]["peak_flex_deg"]),
        [float(out_map[f"seed{sd}"]["sled_3g_u0"]["summary"]["peak_flex_deg"]) for sd in SEEDS],
    )
    sled_3g_u1_row = _scalar_seed_row(
        "3g Sled u=+1 Peak Flex (°)",
        float(nl["sled_3g_u1"]["summary"]["peak_flex_deg"]),
        [float(out_map[f"seed{sd}"]["sled_3g_u1"]["summary"]["peak_flex_deg"]) for sd in SEEDS],
    )
    sled_3g_spl_row = _scalar_seed_row(
        "3g Sled u=+1 Splenius",
        float(nl["sled_3g_u1"]["summary"]["peak_splen_act"]),
        [float(out_map[f"seed{sd}"]["sled_3g_u1"]["summary"]["peak_splen_act"]) for sd in SEEDS],
    )

    def _bode_row(axis: str, metric_name: str) -> Dict[str, Any]:
        ae = axes_ens[axis]
        return {
            "metric": metric_name,
            "method": "5-seed complex EnsFRF",
            "noiseless": ae["noiseless_classic"],
            "noisy_5seed": ae["ens5_classic"],
            "single_seed_mean": ae["single_seed_classic_mean"],
            "mean_coherence_gamma2": ae["mean_coherence_gamma2"],
            "pct_change": ae["ens5_pct_vs_noiseless"],
        }

    vol_err_row = {
        "metric": "Voluntary Mean SS Err (°)",
        "method": "5-seed ensemble trace",
        "noiseless": vol_ens["noiseless_mean_ss_err_deg"],
        "noisy_5seed": vol_ens["ens5_mean_ss_err_deg"],
        "single_seed_mean": vol_ens["single_seed_mean_ss_err_mean_deg"],
        "intertrial_ss_sd_deg": vol_ens["ens5_mean_intertrial_ss_sd_deg"],
        "pct_change": vol_ens["ens5_pct_vs_noiseless"],
    }
    vol_xt_row = {
        "metric": "Voluntary Max Crosstalk (°)",
        "method": "5-seed ensemble trace",
        "noiseless": vol_ens["noiseless_max_xtalk_deg"],
        "noisy_5seed": vol_ens["ens5_max_xtalk_deg"],
        "pct_change": round(
            100.0 * (vol_ens["ens5_max_xtalk_deg"] - vol_ens["noiseless_max_xtalk_deg"])
            / max(abs(vol_ens["noiseless_max_xtalk_deg"]), 1e-9),
            2,
        ),
    }

    noise_12bar = [
        _bode_row("APEO", "APEO Bode"),
        _bode_row("LatEC", "LatEC Bode"),
        _bode_row("YawMA", "YawMA Bode"),
        b27_row,
        vol_err_row,
        vol_xt_row,
        sh_err_row,
        sh_att_row,
        sled_2g_u1_row,
        sled_3g_u0_row,
        sled_3g_u1_row,
        sled_3g_spl_row,
    ]
    noise_9bar = [
        {"label": "APEO Pitch Bode (5-Seed)", "pct": axes_ens["APEO"]["ens5_pct_vs_noiseless"]},
        {"label": "LatEC Roll Bode (5-Seed)", "pct": axes_ens["LatEC"]["ens5_pct_vs_noiseless"]},
        {"label": "YawMA Yaw Bode (5-Seed)", "pct": axes_ens["YawMA"]["ens5_pct_vs_noiseless"]},
        {"label": "Spine Anti-Buckling (5-Seed)", "pct": b27_row["pct_change"]},
        {"label": "Voluntary Tracking Error (5-Seed)", "pct": vol_err_row["pct_change"]},
        {"label": "2G Braced Sled Flexion (5-Seed)", "pct": sled_2g_u1_row["pct_change"]},
        {"label": "3G Braced Sled Flexion (5-Seed)", "pct": sled_3g_u1_row["pct_change"]},
        {"label": "3G Reflex Sled Flexion (5-Seed)", "pct": sled_3g_u0_row["pct_change"]},
        {"label": "3G Muscle Activation (5-Seed)", "pct": sled_3g_spl_row["pct_change"]},
    ]

    payload = {
        "champion_json": args.champion_json,
        "synced_at": champ.get("synced_at"),
        "gen": champ.get("gen"),
        "reflex_summary": champ.get("reflex_summary"),
        "cortical_summary": champ.get("cortical_summary"),
        "seeds": list(SEEDS),
        "wall_s": round(time.time() - t0, 2),
        "n_total_aborted": sum(
            1 for cd in out_map.values() for rr in cd.values() if rr.get("aborted", False)
        ),
        "bode": {md: _bode_export(bode_res[md]) for md in BODE_AXES},
        "axes_ensfrf5": axes_ens,
        "voluntary": {
            "aborted": bool(vol_res["aborted"]),
            "phase_summaries": vol_res["phase_summaries"],
        },
        "voluntary_3d_5seed": vol_ens,
        "shift": [r["summary"] for r in shift_res],
        "sled": [r["summary"] for r in sled_res],
        "b27_1_noiseless": nl["B27_1"],
        "noise_9bar": noise_9bar,
        "noise_12bar": noise_12bar,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== 5-SEED POSTER NOISE BENCHMARK (9-BAR) ===", flush=True)
    for r in noise_9bar:
        print(f"  {r['label']:24s}: {r['pct']:+.2f}%", flush=True)
    print("\n=== 12-METRIC 5-SEED SUMMARY ===", flush=True)
    for r in noise_12bar:
        print(f"  {r['metric']:28s}: nl={r['noiseless']} -> 5s={r['noisy_5seed']} ({r['pct_change']:+.2f}%)", flush=True)
    print(f"[DONE Poster5S] Saved {OUT_JSON} + 6 SVGs in {payload['wall_s']:.1f}s (aborts={payload['n_total_aborted']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
