#!/usr/bin/env python3
"""Head-to-Head 4-Way Benchmark: Exact Bounded QP vs. Gain-Field Pure-ReLU E/I Rate-RNN (tau=5.0ms).

Evaluates 4 conditions on `logs/kuo20_coop_unified_champion.json` (noiseless):
  - mode0_qp:          premotor_allocator_mode=0 (Exact Semismooth-Newton Bounded QP oracle)
  - mode2_A0_t5_g2:    premotor_allocator_mode=2, tau=5.0ms, gamma=2.0 (Static-weight Rate-RNN A0)
  - mode4_gf_t5_g2:    premotor_allocator_mode=4, tau=5.0ms, gamma=2.0 (Gain-Field A_hat/P_hat)
  - mode4_gf_t5_g3:    premotor_allocator_mode=4, tau=5.0ms, gamma=3.0 (Fast-gain Gain-Field A_hat/P_hat)

Suites per condition (12 sims each, 48 total on 40 TRUBA CPUs):
  - 3 Bode (APEO, LatEC, YawMA, 15.8 s)
  - 1 Voluntary 3D Attitude Tracking (18.0 s)
  - 1 B27.1 Anti-Buckling Pulse (0.65 s)
  - 4 C1 Horizontal Shift (2.0 s)
  - 3 Zheng Sled (2g u=+1, 3g u=0, 3g u=+1, 0.7 s)

Outputs: logs/benchmark_qp_vs_premotor_rnn.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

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

import numpy as np

from scripts.run_kuo20dof_hyoid72_bode import run_kuo20_axis_worker
from scripts.run_kuo20dof_hyoid96_full_suites import (
    SHIFT_CASES,
    run_shift_worker,
    run_sled_worker,
    run_voluntary_worker,
)
from scripts.run_kuo20dof_noise_impact_study import _run_b27_1_worker, _to_pairs

DEFAULT_CHAMP = Path(_ROOT) / "logs" / "kuo20_coop_unified_champion.json"
OUT_JSON = Path(_ROOT) / "logs" / "benchmark_qp_vs_premotor_rnn.json"

CONDITIONS = [
    ("mode0_qp",            0, 0.005, 1.0),
    ("mode2_A0_t5_g2",      2, 0.005, 2.0),
    ("mode4_gf_t5_g2",      4, 0.005, 2.0),
    ("mode4_gf_t5_g3",      4, 0.005, 3.0),
]


def _worker(job: Dict[str, Any]) -> Dict[str, Any]:
    cond = job["cond"]
    kind = job["kind"]
    params = job["params"]
    if kind in ("APEO", "LatEC", "YawMA"):
        res = run_kuo20_axis_worker((f"{cond}_{kind}", kind, _to_pairs(params), 15.0))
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
    raise ValueError(f"Unknown kind: {kind}")


def _summarize_mode(d: Dict[str, Any]) -> Dict[str, Any]:
    phases = [p for p in d["voluntary"]["phase_summaries"] if int(p["id"]) >= 1]
    sh_errs, sh_atts = [], []
    for sp in SHIFT_CASES:
        sm = d[f"shift_{sp['id']}"]["summary"]
        act = float(sm["final_ap_cm"]) if sm["axis"] == "ap" else float(sm["final_lat_cm"])
        sh_errs.append(abs(act - float(sm["target_cm"])))
        sh_atts.append(max(float(sm["max_abs_pitch_deg"]), float(sm["max_abs_roll_deg"]), float(sm["max_abs_yaw_deg"])))

    wall_sum = sum(float(v.get("wall_s", 0.0)) for v in d.values())
    n_abort = sum(1 for v in d.values() if bool(v.get("aborted", False)))
    return {
        "n_aborted": n_abort,
        "sum_sim_wall_s": round(wall_sum, 2),
        "APEO_classic": round(float(d["APEO"]["classic_bode_score"]), 2),
        "APEO_total": round(float(d["APEO"]["total_score"]), 2),
        "LatEC_classic": round(float(d["LatEC"]["classic_bode_score"]), 2),
        "LatEC_total": round(float(d["LatEC"]["total_score"]), 2),
        "YawMA_classic": round(float(d["YawMA"]["classic_bode_score"]), 2),
        "YawMA_total": round(float(d["YawMA"]["total_score"]), 2),
        "B27_1_pct": round(float(d["B27_1"]["b27_pct"]), 2),
        "Vol_mean_ss_err_deg": round(float(np.mean([p["ss_err_deg"] for p in phases])), 3),
        "Vol_max_ss_err_deg": round(float(np.max([p["ss_err_deg"] for p in phases])), 2),
        "Vol_max_xtalk_deg": round(float(np.max([p["max_xtalk_deg"] for p in phases])), 2),
        "Shift_mean_err_cm": round(float(np.mean(sh_errs)), 4),
        "Shift_max_tilt_deg": round(float(np.max(sh_atts)), 2),
        "Sled_2g_u1_flex_deg": round(float(d["sled_2g_u1"]["summary"]["peak_flex_deg"]), 2),
        "Sled_3g_u0_flex_deg": round(float(d["sled_3g_u0"]["summary"]["peak_flex_deg"]), 2),
        "Sled_3g_u1_flex_deg": round(float(d["sled_3g_u1"]["summary"]["peak_flex_deg"]), 2),
        "Sled_3g_u1_splen": round(float(d["sled_3g_u1"]["summary"]["peak_splen_act"]), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Bounded QP vs Pure-ReLU E/I Rate-RNN (4-way tau=2.5ms)")
    ap.add_argument("--champion-json", type=Path, default=DEFAULT_CHAMP)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    champ = json.loads(args.champion_json.read_text(encoding="utf-8"))
    base_params = dict(champ.get("params", champ))

    jobs: List[Dict[str, Any]] = []
    for cond, m_id, tau_p, gam_p in CONDITIONS:
        p_m = {
            **base_params,
            "enable_sensor_noise": False,
            "enable_motor_noise": False,
            "noise_scale": 1.0,
            "noise_seed": 42,
            "premotor_allocator_mode": int(m_id),
            "tau_premotor_ode": float(tau_p),
            "gamma_premotor_ode": float(gam_p),
            "tau_gf_ode": 0.005,
        }
        for md in ("APEO", "LatEC", "YawMA", "B27_1", "voluntary"):
            jobs.append({"cond": cond, "kind": md, "params": p_m})
        for sp in SHIFT_CASES:
            jobs.append({"cond": cond, "kind": f"shift_{sp['id']}", "spec": sp, "params": p_m})
        for tag, g, u in [("sled_2g_u1", 2.0, 1.0), ("sled_3g_u0", 3.0, 0.0), ("sled_3g_u1", 3.0, 1.0)]:
            jobs.append({"cond": cond, "kind": tag, "g_level": float(g), "urgency": float(u), "params": p_m})

    if args.dry_run:
        print(f"[DRY-RUN OK] champion={args.champion_json} jobs={len(jobs)} workers={args.workers} conditions={[c[0] for c in CONDITIONS]}")
        return 0

    t0 = time.time()
    print(f"[START 4-Way QP vs Rate-RNN] jobs={len(jobs)} workers={args.workers}", flush=True)
    out_map: Dict[str, Dict[str, Any]] = {c[0]: {} for c in CONDITIONS}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_worker, j) for j in jobs]
        for fut in as_completed(futs):
            it = fut.result()
            cond, kind, res = it["cond"], it["kind"], it["res"]
            out_map[cond][kind] = res
            done += 1
            ab = bool(res.get("aborted", False))
            extra = f"classic={res['classic_bode_score']:.1f} total={res['total_score']:.1f}" if kind in ("APEO", "LatEC", "YawMA") else ""
            print(f"  [{done:2d}/{len(jobs)}] [{cond:19s} | {kind:22s}] {extra} aborted={ab} wall={res.get('wall_s', 0):.1f}s", flush=True)

    summaries = {c[0]: _summarize_mode(out_map[c[0]]) for c in CONDITIONS}
    keys = list(next(iter(summaries.values())).keys())
    print("\n=== 4-WAY HEAD-TO-HEAD SUMMARY (QP vs Gain-Field Pure-ReLU E/I Rate-RNN, tau=5.0ms) ===", flush=True)
    print(
        f"{'Metric':24s} | {'mode0_qp':>12s} | {'m2_A0_t5_g2':>13s} | {'m4_gf_t5_g2':>13s} | {'m4_gf_t5_g3':>13s}",
        flush=True,
    )
    print("-" * 88, flush=True)
    for k in keys:
        v0 = summaries["mode0_qp"][k]
        v1 = summaries["mode2_A0_t5_g2"][k]
        v2 = summaries["mode4_gf_t5_g2"][k]
        v3 = summaries["mode4_gf_t5_g3"][k]
        print(f"{k:24s} | {str(v0):>12s} | {str(v1):>13s} | {str(v2):>13s} | {str(v3):>13s}", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "champion_json": str(args.champion_json),
                "conditions": [{"name": c[0], "mode": c[1], "tau_premotor_ode": c[2], "gamma_premotor_ode": c[3]} for c in CONDITIONS],
                "wall_s": round(time.time() - t0, 2),
                "summaries": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
