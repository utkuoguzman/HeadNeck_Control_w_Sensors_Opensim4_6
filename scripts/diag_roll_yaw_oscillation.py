#!/usr/bin/env python3
"""6-Way Ablation Diagnostic for the 5.0 Hz Yaw Oscillation During Trunk Roll."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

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

import numpy as np

from scripts.run_kuo20dof_hyoid72_bode import _mat33_np, _so3_log_vec
from scripts.run_kuo20dof_hyoid96_full_suites import init_kuo20_model
from scripts.test_trunk_rotation_around_c1 import (
    DEFAULT_CHAMP,
    _build_piecewise_cosine_trajectory,
    _measure_neutral_c1_offset,
    _rot_zxy,
)
from unit_tests.common import make_spline, read_out_double, read_out_vec3

OUT_JSON = Path(_ROOT) / "logs" / "diag_roll_yaw_oscillation.json"

ROLL_REVERSAL_KEYFRAMES = [
    (0.0, 0.0, 0.0, 0.0),
    (0.3, 0.0, 0.0, 0.0),
    (1.0, 0.0, 25.0, 0.0),
    (1.4, 0.0, 25.0, 0.0),
    (2.4, 0.0, -25.0, 0.0),
    (3.0, 0.0, -25.0, 0.0),
]

VARIANTS: List[Dict[str, Any]] = [
    {"name": "decoupled_mode4", "overrides": {}},
    {"name": "decoupled_mode0", "overrides": {"premotor_allocator_mode": 0}},
    {"name": "decoupled_ff1p0", "overrides": {"c_ff_disc_trunk": 1.0}},
    {"name": "decoupled_coact0p12", "overrides": {"coactivation_null_preload": 0.12}},
    {"name": "decoupled_ff1p0_coact0p12", "overrides": {"c_ff_disc_trunk": 1.0, "coactivation_null_preload": 0.12}},
    {"name": "decoupled_no_ccr", "overrides": {"enable_ccr": False}},
    {"name": "decoupled_no_vcr", "overrides": {"enable_vcr": False}},
    {"name": "decoupled_no_buckle", "overrides": {"enable_antibuckling": False}},
]

MODE4_VARIANTS: List[Dict[str, Any]] = [
    {"name": "mode0_qp", "overrides": {"premotor_allocator_mode": 0}},
    {"name": "mode1_t5_g3", "overrides": {"premotor_allocator_mode": 1, "tau_premotor_ode": 0.005, "gamma_premotor_ode": 3.0}},
    {"name": "mode1_t1_g4", "overrides": {"premotor_allocator_mode": 1, "tau_premotor_ode": 0.001, "gamma_premotor_ode": 4.0}},
    {"name": "mode4_t5_g3", "overrides": {"premotor_allocator_mode": 4, "tau_premotor_ode": 0.005, "gamma_premotor_ode": 3.0, "tau_gf_ode": 0.005}},
    {"name": "mode4_t1_g4", "overrides": {"premotor_allocator_mode": 4, "tau_premotor_ode": 0.001, "gamma_premotor_ode": 4.0, "tau_gf_ode": 0.005}},
    {"name": "mode4_t5_g4_tgf1", "overrides": {"premotor_allocator_mode": 4, "tau_premotor_ode": 0.005, "gamma_premotor_ode": 4.0, "tau_gf_ode": 0.001}},
]

UNILATERAL_VARIANTS: List[Dict[str, Any]] = [
    {"name": "mode0_qp", "overrides": {"premotor_allocator_mode": 0}},
    {"name": "mode4_uni0p0", "overrides": {"premotor_allocator_mode": 4, "premotor_unilateral_ff_gain": 0.0}},
    {"name": "mode4_uni0p6", "overrides": {"premotor_allocator_mode": 4, "premotor_unilateral_ff_gain": 0.60}},
    {"name": "mode4_uni0p85", "overrides": {"premotor_allocator_mode": 4, "premotor_unilateral_ff_gain": 0.85}},
    {"name": "mode4_uni1p0", "overrides": {"premotor_allocator_mode": 4, "premotor_unilateral_ff_gain": 1.00}},
    {"name": "mode4_uni0p85_coact0p12", "overrides": {"premotor_allocator_mode": 4, "premotor_unilateral_ff_gain": 0.85, "coactivation_null_preload": 0.12}},
]

MULTIDOF_FF_VARIANTS: List[Dict[str, Any]] = [
    {"name": "mode0_qp", "overrides": {"premotor_allocator_mode": 0}},
    {"name": "mode4_ff0", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 0, "premotor_unilateral_ff_gain": 0.0}},
    {"name": "mode4_cg2_g1p0", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 2, "premotor_unilateral_ff_gain": 1.0}},
    {"name": "mode4_cg4_g1p0", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 4, "premotor_unilateral_ff_gain": 1.0}},
    {"name": "mode4_cg6_g1p0", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 6, "premotor_unilateral_ff_gain": 1.0}},
    {"name": "mode4_cg8_g1p0", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 8, "premotor_unilateral_ff_gain": 1.0}},
    {"name": "mode4_cg10_g1p0", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 10, "premotor_unilateral_ff_gain": 1.0}},
    {"name": "mode1_cg8_g1p0", "overrides": {"premotor_allocator_mode": 1, "premotor_ff_passes": 8, "premotor_unilateral_ff_gain": 1.0}},
]

RP_DAMP_VARIANTS: List[Dict[str, Any]] = [
    {"name": "mode0_qp", "overrides": {"premotor_allocator_mode": 0}},
    {"name": "mode4_cg6_gpre3p0", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 6, "premotor_unilateral_ff_gain": 1.0, "gamma_premotor_ode": 3.0}},
    {"name": "mode4_cg6_gpre0p5", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 6, "premotor_unilateral_ff_gain": 1.0, "gamma_premotor_ode": 0.5}},
    {"name": "mode4_cg6_gpre0p2", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 6, "premotor_unilateral_ff_gain": 1.0, "gamma_premotor_ode": 0.2}},
    {"name": "mode4_cg6_gpre0p05", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 6, "premotor_unilateral_ff_gain": 1.0, "gamma_premotor_ode": 0.05}},
    {"name": "mode4_cg10_gpre0p05", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 10, "premotor_unilateral_ff_gain": 1.0, "gamma_premotor_ode": 0.05}},
    {"name": "mode4_cg2_gpre0p2", "overrides": {"premotor_allocator_mode": 4, "premotor_ff_passes": 2, "premotor_unilateral_ff_gain": 1.0, "gamma_premotor_ode": 0.2}},
    {"name": "mode1_cg8_gpre0p05", "overrides": {"premotor_allocator_mode": 1, "premotor_ff_passes": 8, "premotor_unilateral_ff_gain": 1.0, "gamma_premotor_ode": 0.05}},
]

TRACE_VARIANT_NAMES = {
    "decoupled_mode4",
    "decoupled_mode0",
    "decoupled_ff1p0_coact0p12",
    "mode0_qp",
    "mode1_t1_g4",
    "mode4_t5_g3",
    "mode4_t1_g4",
    "mode4_uni0p0",
    "mode4_uni0p85",
    "mode4_uni1p0",
    "mode4_uni0p85_coact0p12",
    "mode4_cg2_g1p0",
    "mode4_cg4_g1p0",
    "mode4_cg6_g1p0",
    "mode4_cg8_g1p0",
    "mode4_cg10_g1p0",
    "mode1_cg8_g1p0",
    "mode4_cg6_gpre0p2",
    "mode4_cg10_gpre0p05",
    "mode1_cg8_gpre0p05",
}


def _hp_fft(x: np.ndarray, dt: float, fc: float = 3.0) -> np.ndarray:
    if len(x) < 4:
        return np.zeros_like(x)
    freqs = np.fft.rfftfreq(len(x), d=dt)
    F = np.fft.rfft(x - np.mean(x))
    F[freqs < fc] = 0.0
    return np.fft.irfft(F, n=len(x))


def _hp_metrics(x: np.ndarray, dt: float, fc: float = 3.0) -> Dict[str, float]:
    h = _hp_fft(x, dt, fc=fc)
    return {
        "rms": round(float(np.sqrt(np.mean(h * h))), 4),
        "peak": round(float(np.max(np.abs(h))), 4),
    }


def _run_variant(spec: Dict[str, Any], base_params: Dict[str, Any], r0_c1: np.ndarray) -> Dict[str, Any]:
    t_s = time.time()
    dur = 3.00
    dt = 0.01
    ts = np.linspace(0.0, dur, int(round(dur / 0.005)) + 1)
    gp_arr, gr_arr, gy_arr = _build_piecewise_cosine_trajectory(ROLL_REVERSAL_KEYFRAMES, ts)

    dp = np.zeros((len(ts), 3), dtype=float)
    for idx in range(len(ts)):
        R_tr = _rot_zxy(float(gp_arr[idx]), float(gr_arr[idx]), float(gy_arr[idx]))
        dp[idx] = r0_c1 - R_tr @ r0_c1

    prescribed = {
        "gndpitch": make_spline(ts, gp_arr),
        "gndroll": make_spline(ts, gr_arr),
        "gndyaw": make_spline(ts, gy_arr),
        "spine_tx": make_spline(ts, dp[:, 0]),
        "spine_ty": make_spline(ts, dp[:, 1]),
        "spine_tz": make_spline(ts, dp[:, 2]),
    }

    params = {
        **base_params,
        "enable_sensor_noise": False,
        "enable_motor_noise": False,
        "premotor_allocator_mode": 4,
        "tau_premotor_ode": 0.005,
        "gamma_premotor_ode": 3.0,
        "tau_gf_ode": 0.005,
        "enable_premotor_diagnostics": False,
        **spec["overrides"],
    }

    model, ctrl, state, manager, _ = init_kuo20_model(
        urgency=1.0,
        w_translation=0.0,
        desired_rot_vec=(0.0, 0.0, 0.0),
        desired_trans_vec=(0.0, 0.0, 0.0),
        prescribed_coords=prescribed,
        ctrl_overrides=params,
    )

    skull = model.getBodySet().get("skull")
    coord_set = model.getCoordinateSet()
    neck_yaw_coords = [
        coord_set.get(i)
        for i in range(coord_set.getSize())
        if "yaw" in coord_set.get(i).getName().lower()
        and coord_set.get(i).getName() != "gndyaw"
    ]
    neck_roll_coords = [
        coord_set.get(i)
        for i in range(coord_set.getSize())
        if "roll" in coord_set.get(i).getName().lower()
        and coord_set.get(i).getName() != "gndroll"
    ]
    c12_yaw_coord = coord_set.get("C1_C2_yaw")
    muscles = model.getMuscles()
    omo_r = muscles.get("Omo_hyoid")
    omo_l = muscles.get("Omo_hyoid_L")
    active_muscles = [
        muscles.get(mi)
        for mi in range(muscles.getSize())
        if not muscles.get(mi).getName().startswith(("r_", "l_"))
    ]

    model.realizePosition(state)
    R_hw0 = _mat33_np(skull.getTransformInGround(state).R())

    aborted = False
    abort_reason = ""
    rows: List[Dict[str, Any]] = []
    t_now = 0.0
    while t_now < dur - 1e-9:
        t_next = min(dur, t_now + dt)
        try:
            state = manager.integrate(t_next)
            model.realizeDynamics(state)
        except Exception as exc:
            aborted = True
            abort_reason = str(exc).splitlines()[0]
            break
        t_now = t_next

        R_hw = _mat33_np(skull.getTransformInGround(state).R())
        head_W_deg = np.degrees(_so3_log_vec(R_hw @ R_hw0.T))
        neck_yaw_deg = math.degrees(sum(float(c.getValue(state)) for c in neck_yaw_coords))
        neck_roll_deg = math.degrees(sum(float(c.getValue(state)) for c in neck_roll_coords))
        c12_yaw_deg = math.degrees(float(c12_yaw_coord.getValue(state)))

        rows.append({
            "t": round(t_now, 4),
            "head_W_deg": head_W_deg.tolist(),
            "head_W_norm_deg": float(np.linalg.norm(head_W_deg)),
            "neck_yaw_deg": neck_yaw_deg,
            "c12_yaw_deg": c12_yaw_deg,
            "neck_roll_deg": neck_roll_deg,
            "omo_r": float(omo_r.getActivation(state)),
            "omo_l": float(omo_l.getActivation(state)),
            "mean_act": float(np.mean([float(m.getActivation(state)) for m in active_muscles])),
            "vol": read_out_vec3(ctrl, "dbg_vol_torque", state).tolist(),
            "vcr": read_out_vec3(ctrl, "dbg_vcr_torque", state).tolist(),
            "ccr": read_out_vec3(ctrl, "dbg_ccr_torque", state).tolist(),
            "buckle": read_out_vec3(ctrl, "dbg_buckle_torque", state).tolist(),
            "deliv": read_out_vec3(ctrl, "dbg_qp_delivered_3dof", state).tolist(),
            "est_neck": read_out_vec3(ctrl, "est_neck_rotvec", state).tolist(),
            "cun_rot": read_out_vec3(ctrl, "cuneate_rotvec", state).tolist(),
            "mahony": read_out_vec3(ctrl, "mahony_rotvec", state).tolist(),
            "vol_gate": read_out_double(ctrl, "dbg_vol_gate", state),
        })

    if aborted or len(rows) < 200:
        return {
            "name": spec["name"],
            "aborted": True,
            "abort_reason": abort_reason,
            "n_rows": len(rows),
            "wall_s": round(time.time() - t_s, 2),
        }

    win = [r for r in rows if r["t"] >= 1.40 - 1e-9]
    hw_norm_win = np.array([r["head_W_norm_deg"] for r in win], dtype=float)
    ny = np.array([r["neck_yaw_deg"] for r in win], dtype=float)
    c12 = np.array([r["c12_yaw_deg"] for r in win], dtype=float)
    nr = np.array([r["neck_roll_deg"] for r in win], dtype=float)
    hw_y = np.array([r["head_W_deg"][1] for r in win], dtype=float)
    hw_x = np.array([r["head_W_deg"][0] for r in win], dtype=float)
    omo = np.maximum(
        np.array([r["omo_r"] for r in win], dtype=float),
        np.array([r["omo_l"] for r in win], dtype=float),
    )

    ny_hp = _hp_fft(ny, dt, fc=3.0)
    freqs = np.fft.rfftfreq(len(ny_hp), d=dt)
    amp = np.abs(np.fft.rfft(ny_hp)) * 2.0 / len(ny_hp)
    f_peak_hz = float(freqs[int(np.argmax(amp))]) if len(amp) > 0 else 0.0
    dny = np.gradient(ny, dt)

    vol = np.array([r["vol"] for r in win], dtype=float)
    vcr = np.array([r["vcr"] for r in win], dtype=float)
    ccr = np.array([r["ccr"] for r in win], dtype=float)
    bkl = np.array([r["buckle"] for r in win], dtype=float)
    deliv = np.array([r["deliv"] for r in win], dtype=float)
    tgt_minus_deliv = (vol + vcr + ccr) - deliv

    summary = {
        "name": spec["name"],
        "aborted": False,
        "head_W_peak_norm_deg": round(float(np.max(hw_norm_win)), 2),
        "head_W_rms_norm_deg": round(float(np.sqrt(np.mean(hw_norm_win * hw_norm_win))), 2),
        "mean_act_win": round(float(np.mean([r["mean_act"] for r in win])), 4),
        "ny_hp_rms_deg": round(float(np.sqrt(np.mean(ny_hp * ny_hp))), 4),
        "ny_hp_peak_deg": round(float(np.max(np.abs(ny_hp))), 4),
        "c12_hp_peak_deg": _hp_metrics(c12, dt)["peak"],
        "nr_hp_peak_deg": _hp_metrics(nr, dt)["peak"],
        "head_W_yaw_hp_peak_deg": _hp_metrics(hw_y, dt)["peak"],
        "head_W_roll_hp_peak_deg": _hp_metrics(hw_x, dt)["peak"],
        "max_dny_dps": round(float(np.max(np.abs(dny))), 2),
        "f_peak_hz": round(f_peak_hz, 3),
        "omo_r_hp_peak": _hp_metrics(np.array([r["omo_r"] for r in win]), dt)["peak"],
        "omo_l_hp_peak": _hp_metrics(np.array([r["omo_l"] for r in win]), dt)["peak"],
        "omo_max_hp_peak": _hp_metrics(omo, dt)["peak"],
        "torque_hp_rms": {
            "vol_x": _hp_metrics(vol[:, 0], dt)["rms"],
            "vol_y": _hp_metrics(vol[:, 1], dt)["rms"],
            "vcr_x": _hp_metrics(vcr[:, 0], dt)["rms"],
            "vcr_y": _hp_metrics(vcr[:, 1], dt)["rms"],
            "ccr_x": _hp_metrics(ccr[:, 0], dt)["rms"],
            "ccr_y": _hp_metrics(ccr[:, 1], dt)["rms"],
            "buckle_x": _hp_metrics(bkl[:, 0], dt)["rms"],
            "buckle_y": _hp_metrics(bkl[:, 1], dt)["rms"],
            "deliv_x": _hp_metrics(deliv[:, 0], dt)["rms"],
            "deliv_y": _hp_metrics(deliv[:, 1], dt)["rms"],
            "tgt_minus_deliv_y": _hp_metrics(tgt_minus_deliv[:, 1], dt)["rms"],
        },
        "mean_vol_gate_win": round(float(np.mean([r["vol_gate"] for r in win])), 4),
        "min_vol_gate_win": round(float(np.min([r["vol_gate"] for r in win])), 4),
        "wall_s": round(time.time() - t_s, 2),
    }

    trace = None
    if spec["name"] in TRACE_VARIANT_NAMES:
        # 50 Hz downsampled trace (every 0.02 s) over t in [1.4, 3.0]
        trace = [
            {k: (round(v, 4) if isinstance(v, float) else [round(float(x), 4) for x in v]) for k, v in r.items()}
            for i, r in enumerate(win)
            if i % 2 == 0
        ]

    return {"summary": summary, "trace": trace}


def main() -> int:
    ap = argparse.ArgumentParser(description="Roll-Yaw Oscillation & Mode-4 Reversal-Lag Diagnostic")
    ap.add_argument("--champion-json", type=Path, default=DEFAULT_CHAMP)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mode4-ablation", action="store_true")
    ap.add_argument("--unilateral-ablation", action="store_true")
    ap.add_argument("--multidof-ff-ablation", action="store_true")
    ap.add_argument("--rp-damp-ablation", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.rp_damp_ablation:
        variants = RP_DAMP_VARIANTS
        default_out = Path(_ROOT) / "logs" / "diag_mode4_rp_damp.json"
    elif args.multidof_ff_ablation:
        variants = MULTIDOF_FF_VARIANTS
        default_out = Path(_ROOT) / "logs" / "diag_mode4_multidof_ff.json"
    elif args.unilateral_ablation:
        variants = UNILATERAL_VARIANTS
        default_out = Path(_ROOT) / "logs" / "diag_mode4_unilateral_ff.json"
    elif args.mode4_ablation:
        variants = MODE4_VARIANTS
        default_out = Path(_ROOT) / "logs" / "diag_mode4_reversal_lag.json"
    else:
        variants = VARIANTS
        default_out = OUT_JSON
    out_json = args.out_json if args.out_json is not None else default_out

    t0 = time.time()
    champ = json.loads(args.champion_json.read_text(encoding="utf-8"))
    base_params = dict(champ["params"])
    r0_c1 = _measure_neutral_c1_offset(base_params)

    if args.dry_run:
        print(f"[DRY-RUN OK] r0_c1={r0_c1.round(4).tolist()} variants={len(variants)} workers={args.workers} out_json={out_json}")
        return 0

    print(f"[START diag_roll_yaw_oscillation] r0_c1={r0_c1.round(4).tolist()} variants={len(variants)} mode4_ablation={args.mode4_ablation}", flush=True)
    results_map: Dict[str, Dict[str, Any]] = {}
    traces_map: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(variants))) as pool:
        futs = {pool.submit(_run_variant, sp, base_params, r0_c1): sp["name"] for sp in variants}
        for fut in as_completed(futs):
            out = fut.result()
            if "summary" in out:
                s = out["summary"]
                results_map[s["name"]] = s
                if out["trace"] is not None:
                    traces_map[s["name"]] = out["trace"]
                print(
                    f"  [{s['name']:18s}] hw_pk={s['head_W_peak_norm_deg']:5.2f}d hw_rms={s['head_W_rms_norm_deg']:4.2f}d "
                    f"ny_hp_rms={s['ny_hp_rms_deg']:5.3f}d ny_hp_pk={s['ny_hp_peak_deg']:5.3f}d "
                    f"f={s['f_peak_hz']:4.2f}Hz dny={s['max_dny_dps']:5.1f}/s "
                    f"err_y={s['torque_hp_rms']['tgt_minus_deliv_y']:.3f} "
                    f"vol_y={s['torque_hp_rms']['vol_y']:.3f} bkl_y={s['torque_hp_rms']['buckle_y']:.3f} "
                    f"wall={s['wall_s']}s",
                    flush=True,
                )
            else:
                results_map[out["name"]] = out
                print(f"  [{out['name']:18s}] ABORTED: {out.get('abort_reason')}", flush=True)

    ordered = [results_map[sp["name"]] for sp in variants]
    payload = {
        "champion_json": str(args.champion_json),
        "r0_c1_m": [round(float(x), 5) for x in r0_c1],
        "wall_s": round(time.time() - t0, 2),
        "variants": ordered,
        "traces_50hz_t1p4_to_3p0": traces_map,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
