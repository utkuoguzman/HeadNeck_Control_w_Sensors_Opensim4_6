#!/usr/bin/env python3
"""3D Trunk-Rotation-Around-C1 Verification & Regression Suite (Mode 4, 5ms/5ms).

Verifies coordinate-free SO(3) world <-> head <-> trunk frame transforms by:
  1. Starting from level neutral posture (desired_rotation_vec = (0, 0, 0)).
  2. Prescribing smooth 3D trunk rotations (Pitch, Roll, Yaw, and combined 3D)
     pivoted around C1 (world C1 translation < 1 mm via exact compensating
     spine_tx/ty/tz splines).
  3. Testing both passive vestibulocollic stabilization (urgency = 0.0) and
     active cortical world-level head hold (urgency = 1.0).
  4. Running Mode-4 5ms/5ms regression checks on YawMA, APEO, and Voluntary.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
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

import numpy as np
import opensim as osim

from scripts.run_kuo20dof_hyoid72_bode import _mat33_np, _so3_log_vec, run_kuo20_axis_worker
from scripts.run_kuo20dof_hyoid96_full_suites import init_kuo20_model, run_voluntary_worker
from scripts.run_kuo20dof_noise_impact_study import _to_pairs
from unit_tests.common import make_spline, read_out_double

DEFAULT_CHAMP = Path(_ROOT) / "logs" / "kuo20_coop_unified_champion.json"
OUT_JSON = Path(_ROOT) / "logs" / "trunk_rotation_around_c1_results.json"


def _rot_zxy(gp: float, gr: float, gy: float) -> np.ndarray:
    """OpenSim CustomJoint('spine') rotation matrix: Rz(gndpitch) @ Rx(gndroll) @ Ry(gndyaw)."""
    cp, sp = math.cos(gp), math.sin(gp)
    cr, sr = math.cos(gr), math.sin(gr)
    cy, sy = math.cos(gy), math.sin(gy)
    Rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    return Rz @ Rx @ Ry


def _measure_neutral_c1_offset(base_params: Dict[str, Any]) -> np.ndarray:
    model, _, state, _, _ = init_kuo20_model(
        urgency=0.0, w_translation=0.0, ctrl_overrides=base_params
    )
    model.realizePosition(state)
    spine = model.getBodySet().get("spine")
    c1 = model.getBodySet().get("cerv1")
    p_sp = spine.getTransformInGround(state).p()
    p_c1 = c1.getTransformInGround(state).p()
    return np.array(
        [float(p_c1.get(i) - p_sp.get(i)) for i in range(3)], dtype=float
    )


TRUNK_CASES: List[Dict[str, Any]] = [
    {"name": "trunk_pitch_+25_u0", "roll_deg": 0.0, "yaw_deg": 0.0, "pitch_deg": 25.0, "urgency": 0.0},
    {"name": "trunk_pitch_+25_u1", "roll_deg": 0.0, "yaw_deg": 0.0, "pitch_deg": 25.0, "urgency": 1.0},
    {"name": "trunk_roll_+25_u0",  "roll_deg": 25.0, "yaw_deg": 0.0, "pitch_deg": 0.0, "urgency": 0.0},
    {"name": "trunk_roll_+25_u1",  "roll_deg": 25.0, "yaw_deg": 0.0, "pitch_deg": 0.0, "urgency": 1.0},
    {"name": "trunk_yaw_+40_u0",   "roll_deg": 0.0, "yaw_deg": 40.0, "pitch_deg": 0.0, "urgency": 0.0},
    {"name": "trunk_yaw_+40_u1",   "roll_deg": 0.0, "yaw_deg": 40.0, "pitch_deg": 0.0, "urgency": 1.0},
    {"name": "trunk_3d_Y35_P18_R15_u1", "roll_deg": 15.0, "yaw_deg": 35.0, "pitch_deg": 18.0, "urgency": 1.0},
]

SHOWCASE_CASE: Dict[str, Any] = {
    "name": "trunk_c1_pitch_roll_yaw_showcase_u1",
    "urgency": 1.0,
    "dur": 10.0,
    "keyframes": [
        (0.00, 0.0, 0.0, 0.0),
        (0.30, 0.0, 0.0, 0.0),
        (1.10, 25.0, 0.0, 0.0),
        (1.70, 25.0, 0.0, 0.0),
        (2.70, -20.0, 0.0, 0.0),
        (3.30, -20.0, 0.0, 0.0),
        (4.00, 0.0, 0.0, 0.0),
        (4.80, 0.0, 25.0, 0.0),
        (5.40, 0.0, 25.0, 0.0),
        (6.40, 0.0, -25.0, 0.0),
        (7.00, 0.0, -25.0, 0.0),
        (7.70, 0.0, 0.0, 0.0),
        (8.50, 0.0, 0.0, 35.0),
        (9.20, 0.0, 0.0, 35.0),
        (10.00, 0.0, 0.0, 0.0),
    ],
    "hold_windows": [
        ("pitch_+25", 1.30, 1.70),
        ("pitch_-20", 2.90, 3.30),
        ("roll_+25", 5.00, 5.40),
        ("roll_-25", 6.60, 7.00),
        ("yaw_+35", 8.70, 9.20),
    ],
}


def _write_mot_file(
    filepath: Path,
    header_title: str,
    col_names: List[str],
    data_rows: List[List[float]],
    in_degrees: str = "yes",
) -> None:
    """Write an OpenSim version=1 .mot file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as f_out:
        f_out.write(f"{header_title}\n")
        f_out.write("version=1\n")
        f_out.write(f"nRows={len(data_rows)}\n")
        f_out.write(f"nColumns={len(col_names)}\n")
        f_out.write(f"inDegrees={in_degrees}\n")
        f_out.write("endheader\n")
        f_out.write("\t".join(col_names) + "\n")
        for row in data_rows:
            f_out.write("\t".join(f"{val:.8f}" for val in row) + "\n")


def _build_piecewise_cosine_trajectory(
    keyframes: List[Tuple[float, float, float, float]], ts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smoothly interpolate (t_s, pitch_deg, roll_deg, yaw_deg) keyframes with half-cosine segments."""
    gp_deg = np.zeros_like(ts, dtype=float)
    gr_deg = np.zeros_like(ts, dtype=float)
    gy_deg = np.zeros_like(ts, dtype=float)

    for seg_i in range(len(keyframes) - 1):
        t0, p0, r0, y0 = keyframes[seg_i]
        t1, p1, r1, y1 = keyframes[seg_i + 1]
        if seg_i == len(keyframes) - 2:
            mask = (ts >= t0) & (ts <= t1 + 1e-12)
        else:
            mask = (ts >= t0) & (ts < t1)
        if not np.any(mask):
            continue
        span = max(t1 - t0, 1e-9)
        u = np.clip((ts[mask] - t0) / span, 0.0, 1.0)
        s = 0.5 * (1.0 - np.cos(math.pi * u))
        gp_deg[mask] = p0 + (p1 - p0) * s
        gr_deg[mask] = r0 + (r1 - r0) * s
        gy_deg[mask] = y0 + (y1 - y0) * s

    if ts[-1] > keyframes[-1][0]:
        _, pf, rf, yf = keyframes[-1]
        mask_tail = ts >= keyframes[-1][0]
        gp_deg[mask_tail] = pf
        gr_deg[mask_tail] = rf
        gy_deg[mask_tail] = yf

    return np.radians(gp_deg), np.radians(gr_deg), np.radians(gy_deg)


def _run_trunk_case(
    spec: Dict[str, Any],
    base_params: Dict[str, Any],
    r0_c1: np.ndarray,
    export_mot_dir: Path | None = None,
    enable_diagnostics: bool = True,
    dt_override: float | None = None,
) -> Dict[str, Any]:
    t_s = time.time()
    if "keyframes" in spec:
        dur = float(spec["dur"])
        n_pts = int(round(dur / 0.005)) + 1
        ts = np.linspace(0.0, dur, n_pts)
        gp_arr, gr_arr, gy_arr = _build_piecewise_cosine_trajectory(spec["keyframes"], ts)
    else:
        dur = 2.50
        t_ramp0 = 0.25
        t_ramp_dur = 0.80
        ts = np.linspace(0.0, dur, 501)
        u = np.clip((ts - t_ramp0) / t_ramp_dur, 0.0, 1.0)
        s = 0.5 * (1.0 - np.cos(math.pi * u))

        gp_arr = math.radians(float(spec["pitch_deg"])) * s
        gr_arr = math.radians(float(spec["roll_deg"])) * s
        gy_arr = math.radians(float(spec["yaw_deg"])) * s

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
        "enable_premotor_diagnostics": bool(enable_diagnostics),
    }

    model, ctrl, state, manager, _ = init_kuo20_model(
        urgency=float(spec["urgency"]),
        w_translation=0.0,
        desired_rot_vec=(0.0, 0.0, 0.0),
        desired_trans_vec=(0.0, 0.0, 0.0),
        prescribed_coords=prescribed,
        ctrl_overrides=params,
    )
    skull = model.getBodySet().get("skull")
    spine = model.getBodySet().get("spine")
    c1 = model.getBodySet().get("cerv1")
    muscles = model.getMuscles()
    n_mus = muscles.getSize()

    coord_set = model.getCoordinateSet()
    coord_objs = [coord_set.get(i) for i in range(coord_set.getSize())]
    coord_names = [c.getName() for c in coord_objs]
    coord_is_rot = [int(c.getMotionType()) == 1 for c in coord_objs]

    active_muscle_objs = []
    active_muscle_names = []
    for mi in range(n_mus):
        m = muscles.get(mi)
        mname = m.getName()
        if not mname.startswith(("r_", "l_")):
            active_muscle_objs.append(m)
            active_muscle_names.append(mname)

    model.realizePosition(state)
    R_hw0 = _mat33_np(skull.getTransformInGround(state).R())
    R_tw0 = _mat33_np(spine.getTransformInGround(state).R())
    p_c1_0 = np.array([float(c1.getTransformInGround(state).p().get(i)) for i in range(3)], dtype=float)

    mot_rows: List[List[float]] = []
    mot_cols: List[str] = (
        ["time"] + coord_names + [f"/forceset/{m}/activation" for m in active_muscle_names]
    )

    def _record_mot_row(t_val: float, st: Any) -> None:
        row = [float(t_val)]
        for c_obj, is_rot in zip(coord_objs, coord_is_rot):
            v_raw = float(c_obj.getValue(st))
            row.append(math.degrees(v_raw) if is_rot else v_raw)
        for m_obj in active_muscle_objs:
            row.append(float(m_obj.getActivation(st)))
        mot_rows.append(row)

    if export_mot_dir is not None:
        model.realizeDynamics(state)
        _record_mot_row(0.0, state)

    aborted = False
    abort_reason = ""
    recs: List[Dict[str, Any]] = []
    t_now = 0.0
    if dt_override is not None:
        dt = float(dt_override)
    elif export_mot_dir is not None:
        dt = 0.01
    else:
        dt = 0.025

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

        if export_mot_dir is not None:
            _record_mot_row(t_now, state)

        R_hw = _mat33_np(skull.getTransformInGround(state).R())
        R_tw = _mat33_np(spine.getTransformInGround(state).R())
        p_c1 = np.array([float(c1.getTransformInGround(state).p().get(i)) for i in range(3)], dtype=float)

        w_hw_deg = np.degrees(_so3_log_vec(R_hw @ R_hw0.T))
        w_tw_deg = np.degrees(_so3_log_vec(R_tw @ R_tw0.T))
        R_ts0 = R_tw0.T @ R_hw0
        w_neck_deg = np.degrees(_so3_log_vec((R_tw.T @ R_hw) @ R_ts0.T))
        c1_drift_mm = 1000.0 * float(np.linalg.norm(p_c1 - p_c1_0))
        a_frob = read_out_double(ctrl, "dbg_premotor_a_frob_err", state) if enable_diagnostics else 0.0
        acts = [float(m_obj.getActivation(state)) for m_obj in active_muscle_objs]
        recs.append({
            "t": t_now,
            "w_hw_deg": w_hw_deg,
            "hw_norm_deg": float(np.linalg.norm(w_hw_deg)),
            "w_tw_deg": w_tw_deg,
            "w_neck_deg": w_neck_deg,
            "c1_drift_mm": c1_drift_mm,
            "a_frob": a_frob,
            "mean_act": float(np.mean(acts)),
        })

    mot_info: Dict[str, Any] = {}
    if export_mot_dir is not None and mot_rows:
        mot_path = Path(export_mot_dir) / f"{spec['name']}_with_muscles.mot"
        _write_mot_file(mot_path, f"{spec['name']}_with_muscles", mot_cols, mot_rows, in_degrees="yes")
        mot_info = {
            "mot_file": str(mot_path),
            "n_rows": len(mot_rows),
            "n_cols": len(mot_cols),
        }

    if aborted or not recs:
        return {
            "name": spec["name"],
            "urgency": spec["urgency"],
            "aborted": True,
            "abort_reason": abort_reason,
            **mot_info,
            "wall_s": round(time.time() - t_s, 2),
        }

    if "keyframes" in spec:
        hw_rms_deg = float(np.sqrt(np.mean([r["hw_norm_deg"] ** 2 for r in recs])))
        seg_stats: Dict[str, Any] = {}
        for seg_name, t_lo, t_hi in spec.get("hold_windows", []):
            seg_recs = [r for r in recs if t_lo - 1e-9 <= r["t"] <= t_hi + 1e-9]
            if seg_recs:
                seg_tw = np.mean([r["w_tw_deg"] for r in seg_recs], axis=0)
                seg_hw = np.mean([r["w_hw_deg"] for r in seg_recs], axis=0)
                seg_nk = np.mean([r["w_neck_deg"] for r in seg_recs], axis=0)
                seg_stats[seg_name] = {
                    "trunk_deg": [round(float(x), 2) for x in seg_tw],
                    "head_world_deg": [round(float(x), 2) for x in seg_hw],
                    "head_world_norm_deg": round(float(np.linalg.norm(seg_hw)), 2),
                    "neck_rel_deg": [round(float(x), 2) for x in seg_nk],
                }
        return {
            "name": spec["name"],
            "urgency": float(spec["urgency"]),
            "aborted": False,
            "c1_max_drift_mm": round(max(r["c1_drift_mm"] for r in recs), 3),
            "head_world_peak_norm_deg": round(max(r["hw_norm_deg"] for r in recs), 2),
            "head_world_rms_norm_deg": round(hw_rms_deg, 2),
            "hold_mean_act": round(float(np.mean([r["mean_act"] for r in recs])), 4),
            "segment_holds": seg_stats,
            **mot_info,
            "wall_s": round(time.time() - t_s, 2),
        }

    hold = [r for r in recs if r["t"] >= 2.00 - 1e-9]
    hw_hold_vec = np.mean([r["w_hw_deg"] for r in hold], axis=0)
    tw_hold_vec = np.mean([r["w_tw_deg"] for r in hold], axis=0)
    nk_hold_vec = np.mean([r["w_neck_deg"] for r in hold], axis=0)

    return {
        "name": spec["name"],
        "urgency": float(spec["urgency"]),
        "aborted": False,
        "c1_max_drift_mm": round(max(r["c1_drift_mm"] for r in recs), 3),
        "trunk_hold_rx_ry_rz_deg": [round(float(x), 2) for x in tw_hold_vec],
        "head_world_hold_rx_ry_rz_deg": [round(float(x), 2) for x in hw_hold_vec],
        "head_world_hold_norm_deg": round(float(np.linalg.norm(hw_hold_vec)), 2),
        "head_world_peak_norm_deg": round(max(r["hw_norm_deg"] for r in recs), 2),
        "neck_rel_hold_rx_ry_rz_deg": [round(float(x), 2) for x in nk_hold_vec],
        "max_a_frob_err": round(max(r["a_frob"] for r in recs), 4),
        "end_a_frob_err": round(recs[-1]["a_frob"], 4),
        "hold_mean_act": round(float(np.mean([r["mean_act"] for r in hold])), 4),
        **mot_info,
        "wall_s": round(time.time() - t_s, 2),
    }


def _worker(job: Dict[str, Any]) -> Dict[str, Any]:
    kind = job["kind"]
    if kind == "trunk":
        return {
            "kind": "trunk",
            "res": _run_trunk_case(
                job["spec"],
                job["base_params"],
                job["r0_c1"],
                export_mot_dir=job.get("export_mot_dir"),
                enable_diagnostics=bool(job.get("enable_diagnostics", True)),
                dt_override=job.get("dt_override"),
            ),
        }
    if kind in ("YawMA", "APEO"):
        res = run_kuo20_axis_worker((f"reg_{kind}", kind, _to_pairs(job["mode4_params"]), 15.0))
        return {
            "kind": kind,
            "res": {
                "aborted": bool(res["aborted"]),
                "classic_score": round(float(res["classic_bode_score"]), 2),
                "total_score": round(float(res["total_score"]), 2),
                "wall_s": round(float(res.get("wall_s", 0.0)), 2),
            },
        }
    if kind == "voluntary":
        res = run_voluntary_worker({"ctrl_overrides": job["mode4_params"]})
        phases = [p for p in res["phase_summaries"] if int(p["id"]) >= 1]
        return {
            "kind": "voluntary",
            "res": {
                "aborted": bool(res.get("aborted", False)),
                "mean_ss_err_deg": round(float(np.mean([float(p["ss_err_deg"]) for p in phases])), 3),
                "max_ss_err_deg": round(float(np.max([float(p["ss_err_deg"]) for p in phases])), 2),
                "max_xtalk_deg": round(float(np.max([float(p["max_xtalk_deg"]) for p in phases])), 2),
                "wall_s": round(float(res.get("wall_s", 0.0)), 2),
            },
        }
    raise ValueError(f"Unknown job kind: {kind}")


def main() -> int:
    ap = argparse.ArgumentParser(description="3D Trunk-Rotation-Around-C1 & Mode-4 Regression Suite")
    ap.add_argument("--champion-json", type=Path, default=DEFAULT_CHAMP)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--export-mot-dir", type=Path, default=None)
    ap.add_argument("--mot-only", action="store_true")
    ap.add_argument("--dt", type=float, default=None)
    args = ap.parse_args()

    if args.mot_only and args.export_mot_dir is None:
        args.export_mot_dir = Path(_ROOT) / "state_files" / "trunk_c1_mot"

    t0 = time.time()
    champ = json.loads(args.champion_json.read_text(encoding="utf-8"))
    base_params = dict(champ["params"])
    mode4_params = {
        **base_params,
        "enable_sensor_noise": False,
        "enable_motor_noise": False,
        "premotor_allocator_mode": 4,
        "tau_premotor_ode": 0.005,
        "gamma_premotor_ode": 3.0,
        "tau_gf_ode": 0.005,
    }
    r0_c1 = _measure_neutral_c1_offset(base_params)

    specs_to_run = list(TRUNK_CASES)
    if args.mot_only:
        specs_to_run.append(SHOWCASE_CASE)

    jobs: List[Dict[str, Any]] = [
        {
            "kind": "trunk",
            "spec": sp,
            "base_params": base_params,
            "r0_c1": r0_c1,
            "export_mot_dir": args.export_mot_dir,
            "enable_diagnostics": not args.mot_only,
            "dt_override": args.dt,
        }
        for sp in specs_to_run
    ]
    if not args.mot_only:
        for reg in ("YawMA", "APEO", "voluntary"):
            jobs.append({"kind": reg, "mode4_params": mode4_params})

    if args.dry_run:
        print(
            f"[DRY-RUN OK] r0_c1={r0_c1.round(4).tolist()} jobs={len(jobs)} "
            f"workers={args.workers} mot_only={args.mot_only} export_mot_dir={args.export_mot_dir}"
        )
        return 0

    if args.export_mot_dir is not None:
        args.export_mot_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[START Trunk-Rotation-Around-C1] r0_c1={r0_c1.round(4).tolist()} "
        f"jobs={len(jobs)} workers={args.workers} mot_only={args.mot_only}",
        flush=True,
    )
    trunk_results: Dict[str, Any] = {}
    reg_results: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futs = [pool.submit(_worker, j) for j in jobs]
        for fut in as_completed(futs):
            out = fut.result()
            k = out["kind"]
            r = out["res"]
            if k == "trunk":
                trunk_results[r["name"]] = r
                if "segment_holds" in r:
                    print(
                        f"  [MOT   {r['name']:34s}] aborted={r['aborted']} "
                        f"c1_drift={r.get('c1_max_drift_mm', -1)}mm "
                        f"hw_peak={r.get('head_world_peak_norm_deg', -1)}d "
                        f"hw_rms={r.get('head_world_rms_norm_deg', -1)}d "
                        f"rows={r.get('n_rows', -1)} cols={r.get('n_cols', -1)} wall={r['wall_s']}s",
                        flush=True,
                    )
                else:
                    print(
                        f"  [TRUNK {r['name']:34s}] aborted={r['aborted']} "
                        f"c1_drift={r.get('c1_max_drift_mm', -1)}mm "
                        f"head_W_hold={r.get('head_world_hold_norm_deg', -1)}d "
                        f"head_W_vec={r.get('head_world_hold_rx_ry_rz_deg')} "
                        f"neck_rel={r.get('neck_rel_hold_rx_ry_rz_deg')} "
                        f"a_frob={r.get('max_a_frob_err', -1)} wall={r['wall_s']}s",
                        flush=True,
                    )
            else:
                reg_results[k] = r
                print(f"  [REG   {k:34s}] {r}", flush=True)

    ordered_trunk = [trunk_results[sp["name"]] for sp in specs_to_run]
    if args.mot_only:
        summary_path = Path(args.export_mot_dir) / "mot_summary.json"
        payload = {
            "champion_json": str(args.champion_json),
            "r0_c1_m": [round(float(x), 5) for x in r0_c1],
            "wall_s": round(time.time() - t0, 2),
            "trunk_cases": ordered_trunk,
        }
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[DONE MOT] Saved {summary_path} in {time.time() - t0:.1f}s", flush=True)
        return 0

    payload = {
        "champion_json": str(args.champion_json),
        "r0_c1_m": [round(float(x), 5) for x in r0_c1],
        "wall_s": round(time.time() - t0, 2),
        "trunk_cases": ordered_trunk,
        "regression": reg_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
