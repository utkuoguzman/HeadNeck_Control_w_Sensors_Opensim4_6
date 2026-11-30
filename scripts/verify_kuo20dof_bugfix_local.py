#!/usr/bin/env python3
"""Local Bugfix Verification: 3 Separate 4-Panel Bode Plots + Noisy/Noiseless Stability Suite."""
from __future__ import annotations

import json
import math
import os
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

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util"), os.path.join(_ROOT, "unit_tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.generate_coord_free_master_report import SHIFT_CASES
from scripts.generate_standard_plot import render_standard_4panel
from scripts.plot_kuo20dof_standard_4panel import run_axis_for_standard_4panel
from scripts.run_kuo20dof_hyoid72_bode import _mat33_np, _so3_log_vec, run_kuo20_axis_worker
from scripts.run_kuo20dof_hyoid96_full_suites import run_shift_worker
from scripts.run_kuo20dof_noise_impact_study import _run_b27_1_worker, _to_pairs
from scripts.truba_kuo20dof_hyoid96_coop_cmaes import init_kuo20_worker

CFG_JSON = os.path.join(_ROOT, "logs", "kuo20_bugfix_local_test.json")
OUT_JSON = os.path.join(_ROOT, "logs", "kuo20_bugfix_local_verify.json")


def _run_quiet_stance(cond: str, params: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    m, _, st, mgr, skull, spine, R_ts0 = init_kuo20_worker(params)
    aborted = False
    max_r, max_y, max_p = 0.0, 0.0, 0.0
    t_now = 0.0
    while t_now < 1.5 - 1e-9:
        t_now = min(1.5, t_now + 0.01)
        try:
            st = mgr.integrate(t_now)
            m.realizePosition(st)
        except Exception:
            aborted = True
            break
        w = _so3_log_vec((_mat33_np(spine.getTransformInGround(st).R()).T @ _mat33_np(skull.getTransformInGround(st).R())) @ R_ts0.T)
        max_r = max(max_r, abs(math.degrees(float(w[0]))))
        max_y = max(max_y, abs(math.degrees(float(w[1]))))
        max_p = max(max_p, abs(math.degrees(float(w[2]))))
    return {
        "key": f"{cond}_quiet",
        "aborted": aborted,
        "max_roll_deg": round(max_r, 3),
        "max_yaw_deg": round(max_y, 3),
        "max_pitch_deg": round(max_p, 3),
        "wall_s": round(time.time() - t0, 2),
    }


def _dispatch(job: Tuple[str, Dict[str, Any]]) -> Dict[str, Any]:
    key, payload = job
    if key.startswith("std_"):
        mode = key.split("_", 1)[1]
        res = run_axis_for_standard_4panel((mode, _to_pairs(payload)))
        res["key"] = key
        return res
    if key.startswith("noisy_bode_"):
        mode = key.split("_", 2)[2]
        res = run_kuo20_axis_worker((key, mode, _to_pairs(payload), 15.0))
        res["key"] = key
        return res
    if key.endswith("_quiet"):
        cond = key.split("_", 1)[0]
        return _run_quiet_stance(cond, payload)
    if key.endswith("_b27"):
        cond = key.split("_", 1)[0]
        res = _run_b27_1_worker(cond, payload)
        res["key"] = key
        return res
    if key == "noisy_shift_retract":
        sp = dict(SHIFT_CASES[1])  # AP_Retraction_-1.5cm
        sp["ctrl_overrides"] = payload
        res = run_shift_worker(sp)
        s = res["summary"]
        return {
            "key": key,
            "aborted": bool(res["aborted"]),
            "final_ap_cm": float(s["final_ap_cm"]),
            "max_roll_deg": float(s["max_abs_roll_deg"]),
            "max_yaw_deg": float(s["max_abs_yaw_deg"]),
            "max_pitch_deg": float(s["max_abs_pitch_deg"]),
            "wall_s": float(res["wall_s"]),
        }
    raise ValueError(key)


def main() -> int:
    t0 = time.time()
    base = dict(json.load(open(CFG_JSON, "r", encoding="utf-8"))["params"])
    p_off = {**base, "enable_sensor_noise": False, "enable_motor_noise": False, "noise_scale": 1.0, "noise_seed": 42}
    p_on = {**base, "enable_sensor_noise": True, "enable_motor_noise": True, "noise_scale": 1.0, "noise_seed": 42}

    jobs = [
        ("std_APEO", p_off),
        ("std_LatEC", p_off),
        ("std_YawMA", p_off),
        ("noisy_bode_APEO", p_on),
        ("noisy_bode_LatEC", p_on),
        ("noisy_bode_YawMA", p_on),
        ("noisy_quiet", p_on),
        ("noiseless_b27", p_off),
        ("noisy_b27", p_on),
        ("noisy_shift_retract", p_on),
    ]

    print(f"[INFO] Running {len(jobs)} bugfix verification sims across 8 workers...", flush=True)
    out: Dict[str, Any] = {}
    std_res: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(_dispatch, j) for j in jobs]):
            r = fut.result()
            k = r["key"]
            if k.startswith("std_"):
                mode = k.split("_", 1)[1]
                std_res[mode] = r
                out[k] = {
                    kk: vv for kk, vv in r.items()
                    if kk not in ("t", "main_angle", "pitch", "roll", "yaw_rel", "pert", "freqs", "amps_input_unit", "phases", "tgt_gains", "tgt_phases")
                }
                print(f"  [{k:18s}] total={r['total_score']:.2f} (classic={r['classic_bode_score']:.2f}, xtalk={r['pitch_crosstalk_penalty']:.2f}) wall={r['wall_s']}s", flush=True)
            else:
                out[k] = r
                print(f"  [{k:18s}] { {kk: vv for kk, vv in r.items() if kk != 'key'} }", flush=True)

    fnames = {
        "APEO": "standard_plot_apeo_pitch_kuo20_bugfix.png",
        "LatEC": "standard_plot_latec_roll_kuo20_bugfix.png",
        "YawMA": "standard_plot_yawma_yaw_kuo20_bugfix.png",
    }
    for md, fn in fnames.items():
        render_standard_4panel(std_res[md], fn)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"wall_s": round(time.time() - t0, 2), "results": out}, f, indent=2)
    print(f"[DONE] Bugfix verification finished in {time.time() - t0:.1f}s -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
