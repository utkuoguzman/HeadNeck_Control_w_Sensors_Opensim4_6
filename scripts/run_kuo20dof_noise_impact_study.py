#!/usr/bin/env python3
"""Paired Noiseless vs. Full Biological Sensorimotor Noise Impact Study (20-DOF HYOID-96).

Runs all suites under two paired conditions on the reconstructed Pass-2 Gen-4 champion:
  1. `noiseless`: enable_sensor_noise=false, enable_motor_noise=false
  2. `noisy`:     enable_sensor_noise=true,  enable_motor_noise=true, noise_scale=1.0, noise_seed=42

Outputs:
  - logs/kuo20dof_biological_noise_impact.json
  - results/kuo20dof_hyoid96_biological_noise_impact.png (+ artifact copy)
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util"), os.path.join(_ROOT, "unit_tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.generate_coord_free_master_report import ART_DIR, SHIFT_CASES
from scripts.run_kuo20dof_hyoid72_bode import run_kuo20_axis_worker
from scripts.run_kuo20dof_hyoid96_full_suites import (
    run_shift_worker,
    run_sled_worker,
    run_voluntary_worker,
)
from unit_tests.common import integrate_and_sample, make_spline
from unit_tests.test_layer7_kuo20dof import _build_kuo20_isolated

CHAMP_JSON = os.path.join(_ROOT, "logs", "kuo20_pass2_gen4_champ.json")
OUT_JSON = os.path.join(_ROOT, "logs", "kuo20dof_biological_noise_impact.json")
OUT_PNG = os.path.join(_ROOT, "results", "kuo20dof_hyoid96_biological_noise_impact.png")


def _to_pairs(params: Dict[str, Any]) -> List[Tuple[str, str]]:
    pairs = []
    for k, v in params.items():
        if isinstance(v, bool):
            pairs.append((k, "true" if v else "false"))
        elif isinstance(v, int):
            pairs.append((k, str(v)))
        else:
            pairs.append((k, f"{float(v):.15g}"))
    return pairs


def _run_b27_1_worker(cond: str, params: Dict[str, Any]) -> Dict[str, Any]:
    import opensim as osim
    t0 = time.time()
    ts_p = np.linspace(0.0, 0.80, 401)
    pulse = np.array([
        1.20 * 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, (t - 0.02) / 0.12)))) if t >= 0.02 else 0.0
        for t in ts_p
    ])

    def add_zig(model, _ctrl):
        pc = osim.PrescribedController()
        pc.setName("UT_ZigZag")
        for cname, sgn in [("C5_C6_pitch", +1.0), ("C4_C5_pitch", -1.0), ("C3_C4_pitch", +1.0), ("C2_C3_pitch", -1.0)]:
            act = osim.CoordinateActuator(cname)
            act.setName("zz_" + cname)
            act.setOptimalForce(1.0)
            model.addForce(act)
            pc.addActuator(act)
            pc.prescribeControlForActuator("zz_" + cname, make_spline(ts_p, sgn * pulse))
        model.addController(pc)

    m, _, st, nnames = _build_kuo20_isolated(ctrl_overrides=params, extra_setup_fn=add_zig)
    cs = m.getCoordinateSet()
    aborted = False
    try:
        tr = integrate_and_sample(
            m, st, t_end=0.65, dt=0.13,
            probe_fn=lambda t, s: {"q_rms": math.sqrt(float(np.mean([math.degrees(cs.get(cn).getValue(s)) ** 2 for cn in nnames])))},
        )
        q_rms = float(tr[-1]["q_rms"])
    except Exception:
        aborted = True
        q_rms = 99.0
    b27_pct = 100.0 * (2.177 - q_rms) / 2.177
    return {"cond": cond, "kind": "B27_1", "aborted": aborted, "q_rms": q_rms, "b27_pct": b27_pct, "wall_s": round(time.time() - t0, 2)}


def _dispatch(job: Tuple[str, str, Dict[str, Any]]) -> Dict[str, Any]:
    cond, kind, payload = job
    if kind in ("APEO", "LatEC", "YawMA"):
        res = run_kuo20_axis_worker((f"{cond}_{kind}", kind, _to_pairs(payload), 15.0))
        return {
            "cond": cond,
            "kind": kind,
            "aborted": bool(res["aborted"]),
            "total_score": float(res["total_score"]),
            "classic_bode_score": float(res["classic_bode_score"]),
            "gain_loss_pts": float(res["gain_loss_pts"]),
            "phase_loss_pts": float(res["phase_loss_pts"]),
            "hf_penalty": float(res["hf_penalty"]),
            "hf_noise_rms": float(res["hf_noise_rms"]),
            "wall_s": float(res["wall_s"]),
        }
    if kind == "B27_1":
        return _run_b27_1_worker(cond, payload)
    if kind == "voluntary":
        res = run_voluntary_worker({"ctrl_overrides": payload})
        phases = [p for p in res["phase_summaries"] if p["id"] >= 1]
        mean_ss_err = float(np.mean([p["ss_err_deg"] for p in phases]))
        max_ss_err = float(np.max([p["ss_err_deg"] for p in phases]))
        max_xtalk = float(np.max([p["max_xtalk_deg"] for p in phases]))
        return {
            "cond": cond,
            "kind": "voluntary",
            "aborted": bool(res["aborted"]),
            "mean_ss_err_deg": round(mean_ss_err, 3),
            "max_ss_err_deg": round(max_ss_err, 3),
            "max_xtalk_deg": round(max_xtalk, 3),
            "wall_s": float(res["wall_s"]),
        }
    if kind.startswith("shift_"):
        sp = dict(payload["spec"])
        sp["ctrl_overrides"] = payload["params"]
        res = run_shift_worker(sp)
        s = res["summary"]
        tgt_cm = float(s["target_cm"])
        actual_cm = float(s["final_ap_cm"]) if s["axis"] == "ap" else float(s["final_lat_cm"])
        err_cm = abs(actual_cm - tgt_cm)
        max_att = max(float(s["max_abs_pitch_deg"]), float(s["max_abs_roll_deg"]), float(s["max_abs_yaw_deg"]))
        return {
            "cond": cond,
            "kind": kind,
            "aborted": bool(res["aborted"]),
            "err_cm": round(err_cm, 4),
            "max_att_deg": round(max_att, 3),
            "wall_s": float(res["wall_s"]),
        }
    if kind.startswith("sled_"):
        res = run_sled_worker({"g_level": payload["g_level"], "urgency": payload["urgency"], "ctrl_overrides": payload["params"]})
        s = res["summary"]
        return {
            "cond": cond,
            "kind": kind,
            "aborted": bool(res["aborted"]),
            "peak_flex_deg": float(s["peak_flex_deg"]),
            "peak_splen_act": float(s["peak_splen_act"]),
            "max_abs_vol_torque_nm": float(s["max_abs_vol_torque_nm"]),
            "wall_s": float(res["wall_s"]),
        }
    raise ValueError(f"Unknown job kind: {kind}")


def _extract_metrics(raw: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    shift_errs = [raw[f"shift_{sp['id']}"]["err_cm"] for sp in SHIFT_CASES]
    shift_atts = [raw[f"shift_{sp['id']}"]["max_att_deg"] for sp in SHIFT_CASES]
    return {
        "APEO Bode": float(raw["APEO"]["total_score"]),
        "LatEC Bode": float(raw["LatEC"]["total_score"]),
        "YawMA Bode": float(raw["YawMA"]["total_score"]),
        "B27.1 Anti-Buckling (%)": float(raw["B27_1"]["b27_pct"]),
        "Voluntary Mean SS Err (°)": float(raw["voluntary"]["mean_ss_err_deg"]),
        "Voluntary Max Crosstalk (°)": float(raw["voluntary"]["max_xtalk_deg"]),
        "C1 Shift Mean Err (cm)": float(np.mean(shift_errs)),
        "C1 Max Head Tilt (°)": float(np.max(shift_atts)),
        "2g Sled u=+1 Peak Flex (°)": float(raw["sled_2g_u1"]["peak_flex_deg"]),
        "3g Sled u=0 Peak Flex (°)": float(raw["sled_3g_u0"]["peak_flex_deg"]),
        "3g Sled u=+1 Peak Flex (°)": float(raw["sled_3g_u1"]["peak_flex_deg"]),
        "3g Sled u=+1 Splenius": float(raw["sled_3g_u1"]["peak_splen_act"]),
    }


def _plot_summary(rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    os.makedirs(ART_DIR, exist_ok=True)

    fig = plt.figure(figsize=(16.5, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    ax_tbl = fig.add_subplot(gs[0, 1])

    labels = [r["metric"] for r in rows][::-1]
    pcts = [r["pct_change"] for r in rows][::-1]
    y = np.arange(len(labels))

    colors = []
    for p in pcts:
        ap = abs(p)
        if ap <= 5.0:
            colors.append("#0f766e")  # teal green: <5% change
        elif ap <= 15.0:
            colors.append("#d97706")  # amber: 5-15% change
        else:
            colors.append("#dc2626")  # red: >15% change

    ax.axvspan(-5.0, 5.0, color="#10b981", alpha=0.10, label="±5% Robustness Band")
    ax.axvline(0.0, color="#334155", lw=1.2, ls="-")
    bars = ax.barh(y, pcts, height=0.62, color=colors, alpha=0.90, edgecolor="#1e293b", linewidth=0.6)

    max_abs = max(12.0, max(abs(p) for p in pcts) * 1.45)
    ax.set_xlim(-max_abs, max_abs)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Percentage Change under Full Biological Noise vs. Noiseless [%]", fontsize=10.5, fontweight="bold")
    ax.set_title("Biological Sensorimotor Noise Impact Across All Suites\n(Pass-2 Gen-4 Champion: Noiseless vs. Sensory + Motor SDN, scale=1.0)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    for bar, r in zip(bars, rows[::-1]):
        p = r["pct_change"]
        v0, v1 = r["noiseless"], r["noisy"]
        if v0 >= 100.0:
            val_txt = f"{p:+.2f}%  ({v0:.0f} → {v1:.0f})"
        elif v0 >= 10.0:
            val_txt = f"{p:+.2f}%  ({v0:.2f} → {v1:.2f})"
        else:
            val_txt = f"{p:+.2f}%  ({v0:.3f} → {v1:.3f})"
        if p >= 0.0:
            ax.text(p + max_abs * 0.02, bar.get_y() + bar.get_height() / 2.0, val_txt, va="center", ha="left", fontsize=8.5, color="#0f172a", fontweight="medium")
        else:
            ax.text(p - max_abs * 0.02, bar.get_y() + bar.get_height() / 2.0, val_txt, va="center", ha="right", fontsize=8.5, color="#0f172a", fontweight="medium")

    ax.legend(loc="lower right", fontsize=9.0)

    ax_tbl.axis("off")
    ax_tbl.set_title("Physiological Noise Channels Active (BiologicalNoiseBank)", fontsize=11.5, fontweight="bold", pad=10)
    cols = ["Channel (Ch)", "τ [ms]", "Noise Model (Base / CV)", "Literature Source"]
    tbl_rows = [
        ["Reg SCC (0–5)", "15", "0.010 rad/s, 2.5% CV", "Karmali 2016; Sadeghi 2007"],
        ["Irr SCC (6–11)", "12", "0.020 rad/s, 5.0% CV", "Sadeghi 2007 (high CV)"],
        ["Reg Otolith (12–17)", "20", "0.030 m/s², 0.4% CV", "Fernandez & Goldberg 1976"],
        ["Irr Otolith (18–23)", "15", "0.055 m/s², 1.5% CV", "Yu et al. 2012"],
        ["Spindle Ia (24..+M)", "20", "0.35 pps env, 2.5% CV", "Ribot-Ciscar 2000; Edin 1990"],
        ["Spindle II / Cuneate", "30", "0.20 pps env, 1.5% CV", "Burke 1978; Prochazka 1999"],
        ["GTO Ib (+3M..+4M)", "20", "0.25 env, 1.5% CV", "Mileusnic & Loeb 2009"],
        ["Ligament (+4M..+4)", "25", "0.005 env, 4.0% CV", "Solomonow 2004; Grigg 1994"],
        ["Motor SDN (+2M..+3M)", "60", "0.0015 + 3.5% CV·mot_sz", "Harris & Wolpert 1998; Faisal"],
    ]
    tbl = ax_tbl.table(cellText=tbl_rows, colLabels=cols, loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    tbl.scale(1.0, 1.85)
    for (ri, ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor("#1e3a8a")
            cell.set_text_props(color="white", fontweight="bold")
        elif ri % 2 == 1:
            cell.set_facecolor("#f8fafc")
        if ci == 1 and ri > 0:
            cell.set_text_props(ha="center")

    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    p_art = os.path.join(ART_DIR, os.path.basename(OUT_PNG))
    shutil.copyfile(OUT_PNG, p_art)
    plt.close(fig)
    print(f"[OK] Saved noise impact figure: {OUT_PNG} (+ {p_art})", flush=True)


def main() -> int:
    t0 = time.time()
    with open(CHAMP_JSON, "r", encoding="utf-8") as f:
        champ = json.load(f)
    base_params = dict(champ["params"])

    cond_params = {
        "noiseless": {**base_params, "enable_sensor_noise": False, "enable_motor_noise": False, "noise_scale": 1.0, "noise_seed": 42},
        "noisy":     {**base_params, "enable_sensor_noise": True,  "enable_motor_noise": True,  "noise_scale": 1.0, "noise_seed": 42},
    }

    jobs: List[Tuple[str, str, Any]] = []
    for cond, p in cond_params.items():
        for mode in ("APEO", "LatEC", "YawMA", "B27_1", "voluntary"):
            jobs.append((cond, mode, p))
        for sp in SHIFT_CASES:
            jobs.append((cond, f"shift_{sp['id']}", {"spec": sp, "params": p}))
        for tag, g, u in [("sled_2g_u1", 2.0, 1.0), ("sled_3g_u0", 3.0, 0.0), ("sled_3g_u1", 3.0, 1.0)]:
            jobs.append((cond, tag, {"g_level": g, "urgency": u, "params": p}))

    print(f"[INFO] Running {len(jobs)} paired simulations (Noiseless vs. Full Biological Noise) on 8 workers...", flush=True)
    raw: Dict[str, Dict[str, Any]] = {"noiseless": {}, "noisy": {}}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(_dispatch, j) for j in jobs]):
            r = fut.result()
            raw[r["cond"]][r["kind"]] = r
            print(f"  [{r['cond']:9s} | {r['kind']:22s}] aborted={r['aborted']} wall={r['wall_s']}s", flush=True)

    m_off = _extract_metrics(raw["noiseless"])
    m_on = _extract_metrics(raw["noisy"])
    rows: List[Dict[str, Any]] = []
    for metric in m_off:
        v0 = float(m_off[metric])
        v1 = float(m_on[metric])
        pct = 100.0 * (v1 - v0) / max(abs(v0), 1e-9)
        rows.append({
            "metric": metric,
            "noiseless": round(v0, 4),
            "noisy": round(v1, 4),
            "pct_change": round(pct, 2),
        })

    _plot_summary(rows)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    payload = {
        "champion_source": CHAMP_JSON,
        "wall_s": round(time.time() - t0, 2),
        "rows": rows,
        "raw": raw,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[DONE] Saved {OUT_JSON} in {payload['wall_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
