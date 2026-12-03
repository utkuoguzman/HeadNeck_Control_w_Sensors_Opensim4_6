#!/usr/bin/env python3
"""Layer 8 Verification Suite (B35): Proprioceptive ReLU Gain-Field E/I Rate-RNN (Mode 4).

Strictly verifies inferred A_hat(xi_cun), orthogonality P_hat(xi_cun), KKT/saturation parity
vs. Exact QP (Mode 0), ReLU nonnegativity & zero-windup invariants, and adversarial spindle-noise
robustness on HYOID_HeadNeckNeural_Model_Kuo20DOF.osim with kuo20_coop_unified_champion.json.

Tests:
  - B35.1_inferred_A_hat_3d_rom:       A_hat Frobenius error across 5 postures (including unseen compound 3D) vs static A0
  - B35.2_P_hat_orthogonality_3d_rom:  P_hat * (A_true*A_true^T + rho*I) vs I orthogonality error vs Mode 1 static P0
  - B35.3_kkt_and_saturation_parity:   Torque, effort, B27.1 zigzag damping, and 3G u=+1 saturation parity vs Exact QP
  - B35.4_relu_nonnegativity_windup:   Strict r+, r- >= 0 and negligible reciprocal-inhibition overlap after rapid reversals
  - B35.5_adversarial_spindle_noise:   Mode 4 under full biological sensor/motor noise (scale=1.0) on 3G sled & 3D turn

Outputs: logs/layer8_qp_free_verification.json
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
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from scripts.run_kuo20dof_hyoid96_full_suites import (
    _read_attitude_and_vel_deg,
    init_kuo20_model,
    run_sled_worker,
)
from scripts.run_kuo20dof_noise_impact_study import _run_b27_1_worker
from unit_tests.common import read_out_double

DEFAULT_CHAMP = Path(_ROOT) / "logs" / "kuo20_coop_unified_champion.json"
OUT_JSON = Path(_ROOT) / "logs" / "layer8_qp_free_verification.json"

ROM_POSTURES: List[Tuple[str, float, float, float]] = [
    ("Ext_+40", 40.0, 0.0, 0.0),
    ("Flex_-35", -35.0, 0.0, 0.0),
    ("Roll_+25", 0.0, 25.0, 0.0),
    ("Yaw_+40", 0.0, 0.0, 40.0),
    ("Diag3D_+25_+15_+25", 25.0, 15.0, 25.0),
]


def _load_base_params(champ_path: Path) -> Dict[str, Any]:
    champ = json.loads(champ_path.read_text(encoding="utf-8"))
    return dict(champ.get("params", champ))


def _posture_probe_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    name = task["name"]
    mode = int(task["mode"])
    p_tgt, r_tgt, y_tgt = float(task["pitch"]), float(task["roll"]), float(task["yaw"])
    dur = float(task.get("dur", 1.6))
    noisy = bool(task.get("noisy", False))
    params = {
        **task["base_params"],
        "enable_sensor_noise": noisy,
        "enable_motor_noise": noisy,
        "noise_scale": 1.0,
        "noise_seed": int(task.get("seed", 42)),
        "premotor_allocator_mode": mode,
        "tau_premotor_ode": float(task.get("tau_pre", 0.005)),
        "gamma_premotor_ode": float(task.get("gamma_pre", 3.0)),
        "tau_gf_ode": float(task.get("tau_gf", 0.005)),
        "enable_premotor_diagnostics": True,
    }
    model, ctrl, state, manager, R_ts0 = init_kuo20_model(
        urgency=1.0,
        w_translation=0.0,
        desired_rot_vec=(math.radians(r_tgt), math.radians(y_tgt), math.radians(p_tgt)),
        desired_trans_vec=(0.0, 0.0, 0.0),
        ctrl_overrides=params,
    )
    skull = model.getBodySet().get("skull")
    spine = model.getBodySet().get("spine")
    muscles = model.getMuscles()
    n_mus = muscles.getSize()

    dt = 0.05
    t_now = 0.0
    aborted = False
    abort_reason = ""
    min_rate_seen = 1e9
    max_ov_seen = 0.0
    max_a_err_seen = 0.0
    while t_now < dur - 1e-9:
        t_next = min(t_now + dt, dur)
        try:
            state = manager.integrate(t_next)
            model.realizeDynamics(state)
        except Exception as e:
            aborted = True
            abort_reason = str(e).splitlines()[0]
            break
        t_now = t_next
        if t_now >= 0.3:
            mr = read_out_double(ctrl, "dbg_premotor_relu_min_rate", state)
            ov = read_out_double(ctrl, "dbg_premotor_relu_overlap", state)
            ae = read_out_double(ctrl, "dbg_premotor_a_frob_err", state)
            min_rate_seen = min(min_rate_seen, mr)
            max_ov_seen = max(max_ov_seen, ov)
            max_a_err_seen = max(max_a_err_seen, ae)

    if not aborted:
        model.realizeDynamics(state)
        p_deg, r_deg, y_deg, _, _, _ = _read_attitude_and_vel_deg(model, state, skull, spine, R_ts0)
        a_frob = read_out_double(ctrl, "dbg_premotor_a_frob_err", state)
        p_ortho = read_out_double(ctrl, "dbg_premotor_p_ortho_err", state)
        t_rel = read_out_double(ctrl, "dbg_premotor_torque_err_rel", state)
        acts = [
            float(muscles.get(mi).getActivation(state))
            for mi in range(n_mus)
            if not muscles.get(mi).getName().startswith(("r_", "l_"))
        ]
        mean_act = float(np.mean(acts))
    else:
        p_deg = r_deg = y_deg = 0.0
        a_frob = p_ortho = t_rel = 999.0
        mean_act = 1.0

    return {
        "tag": task["tag"],
        "name": name,
        "mode": mode,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "final_pry_deg": [round(p_deg, 2), round(r_deg, 2), round(y_deg, 2)],
        "a_frob_err": round(a_frob, 4),
        "p_ortho_err": round(p_ortho, 4),
        "torque_err_rel": round(t_rel, 4),
        "mean_act": round(mean_act, 4),
        "min_relu_rate": round(0.0 if min_rate_seen > 1e8 else min_rate_seen, 6),
        "max_relu_overlap": round(max_ov_seen, 6),
        "max_a_frob_seen": round(max_a_err_seen, 4),
    }


def _reversal_probe_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    from unit_tests.common import set_ctrl_vec3

    params = {
        **task["base_params"],
        "enable_sensor_noise": False,
        "enable_motor_noise": False,
        "premotor_allocator_mode": 4,
        "tau_premotor_ode": 0.005,
        "gamma_premotor_ode": 3.0,
        "tau_gf_ode": 0.005,
        "enable_premotor_diagnostics": True,
    }
    model, ctrl, state, manager, _ = init_kuo20_model(
        urgency=1.0,
        w_translation=0.0,
        desired_rot_vec=(0.0, 0.0, math.radians(40.0)),
        desired_trans_vec=(0.0, 0.0, 0.0),
        ctrl_overrides=params,
    )
    dt, dur = 0.02, 2.8
    t_now = 0.0
    flipped = False
    aborted = False
    abort_reason = ""
    min_rate = 1e9
    max_ov = 0.0
    end_ov = 0.0
    while t_now < dur - 1e-9:
        if not flipped and t_now >= 1.2:
            set_ctrl_vec3(ctrl, "desired_rotation_vec", (0.0, 0.0, math.radians(-35.0)))
            flipped = True
        t_next = min(t_now + dt, dur)
        try:
            state = manager.integrate(t_next)
            model.realizeDynamics(state)
        except Exception as e:
            aborted = True
            abort_reason = str(e).splitlines()[0]
            break
        t_now = t_next
        mr = read_out_double(ctrl, "dbg_premotor_relu_min_rate", state)
        ov = read_out_double(ctrl, "dbg_premotor_relu_overlap", state)
        min_rate = min(min_rate, mr)
        max_ov = max(max_ov, ov)
        if t_now >= dur - 0.15:
            end_ov = max(end_ov, ov)

    return {
        "tag": task["tag"],
        "aborted": aborted,
        "abort_reason": abort_reason,
        "min_relu_rate": round(0.0 if min_rate > 1e8 else min_rate, 6),
        "max_relu_overlap": round(max_ov, 6),
        "settled_relu_overlap": round(end_ov, 6),
    }


def _dispatch(task: Dict[str, Any]) -> Dict[str, Any]:
    kind = task["kind"]
    if kind == "posture":
        return _posture_probe_worker(task)
    if kind == "reversal":
        return _reversal_probe_worker(task)
    if kind == "b27_1":
        res = _run_b27_1_worker(task["tag"], task["params"])
        return {"tag": task["tag"], **res}
    if kind == "sled":
        res = run_sled_worker({"g_level": 3.0, "urgency": 1.0, "ctrl_overrides": task["params"]})
        return {
            "tag": task["tag"],
            "aborted": bool(res["aborted"]),
            "abort_reason": res.get("abort_reason", ""),
            "peak_flex_deg": float(res["summary"]["peak_flex_deg"]),
            "peak_splen_act": float(res["summary"]["peak_splen_act"]),
        }
    raise ValueError(f"Unknown task kind: {kind}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Layer 8 Verification Suite for Mode 4 Gain-Field E/I Rate-RNN")
    ap.add_argument("--champion-json", type=Path, default=DEFAULT_CHAMP)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    base = _load_base_params(args.champion_json)

    tasks: List[Dict[str, Any]] = []
    # B35.1 & B35.2: ROM postures for Mode 4, Mode 2 (static A0), and Mode 1 (static P0 mismatch)
    for name, p_d, r_d, y_d in ROM_POSTURES:
        for mode in (4, 2, 1):
            tasks.append({
                "kind": "posture",
                "tag": f"rom_m{mode}_{name}",
                "name": name,
                "mode": mode,
                "pitch": p_d,
                "roll": r_d,
                "yaw": y_d,
                "base_params": base,
            })

    # B35.3: Submaximal QP vs Mode 4 posture hold, B27.1 zigzag, and 3G u=+1 saturating sled
    tasks.append({
        "kind": "posture",
        "tag": "hold_m0_P35",
        "name": "Ext_+35",
        "mode": 0,
        "pitch": 35.0,
        "roll": 0.0,
        "yaw": 0.0,
        "dur": 1.5,
        "base_params": base,
    })
    tasks.append({
        "kind": "posture",
        "tag": "hold_m4_P35",
        "name": "Ext_+35",
        "mode": 4,
        "pitch": 35.0,
        "roll": 0.0,
        "yaw": 0.0,
        "dur": 1.5,
        "base_params": base,
    })

    for m in (0, 4):
        pm = {
            **base,
            "enable_sensor_noise": False,
            "enable_motor_noise": False,
            "premotor_allocator_mode": m,
            "tau_premotor_ode": 0.005,
            "gamma_premotor_ode": 3.0,
            "tau_gf_ode": 0.005,
        }
        tasks.append({"kind": "b27_1", "tag": f"b27_m{m}", "params": pm})
        tasks.append({"kind": "sled", "tag": f"sled3g_m{m}", "params": pm})

    # B35.4: Rapid reversal +40 -> -35 pitch
    tasks.append({"kind": "reversal", "tag": "rev_m4", "base_params": base})

    # B35.5: Adversarial full biological noise (scale=1.0) on Mode 4 3D turn + 3G u=+1 sled
    tasks.append({
        "kind": "posture",
        "tag": "noisy_m4_diag3d",
        "name": "Diag3D_Noisy",
        "mode": 4,
        "pitch": 25.0,
        "roll": 15.0,
        "yaw": 25.0,
        "dur": 2.5,
        "noisy": True,
        "seed": 42,
        "base_params": base,
    })
    pm4_noisy = {
        **base,
        "enable_sensor_noise": True,
        "enable_motor_noise": True,
        "noise_scale": 1.0,
        "noise_seed": 42,
        "premotor_allocator_mode": 4,
        "tau_premotor_ode": 0.005,
        "gamma_premotor_ode": 3.0,
        "tau_gf_ode": 0.005,
    }
    tasks.append({"kind": "sled", "tag": "noisy_sled3g_m4", "params": pm4_noisy})

    print(f"[Layer 8] Running {len(tasks)} strict Mode-4 verification simulations on {args.workers} workers...", flush=True)
    res: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_dispatch, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            res[r["tag"]] = r
            print(f"  [{r['tag']:24s}] aborted={r.get('aborted', False)}", flush=True)

    # Evaluate B35.1..B35.5
    m4_a = [res[f"rom_m4_{n}"]["a_frob_err"] for n, *_ in ROM_POSTURES]
    m2_a = [res[f"rom_m2_{n}"]["a_frob_err"] for n, *_ in ROM_POSTURES]
    m4_p = [res[f"rom_m4_{n}"]["p_ortho_err"] for n, *_ in ROM_POSTURES]
    m1_p = [res[f"rom_m1_{n}"]["p_ortho_err"] for n, *_ in ROM_POSTURES]
    m4_aborts = sum(1 for n, *_ in ROM_POSTURES if res[f"rom_m4_{n}"]["aborted"])

    b35_1_pass = (m4_aborts == 0) and (max(m4_a) < 0.14) and (float(np.mean(m4_a)) < float(np.mean(m2_a)))
    b35_2_pass = (m4_aborts == 0) and (float(np.mean(m4_p)) < float(np.mean(m1_p))) and (max(m4_p) < max(m1_p) + 0.05)

    h0, h4 = res["hold_m0_P35"], res["hold_m4_P35"]
    hold_ang_diff = abs(h4["final_pry_deg"][0] - h0["final_pry_deg"][0])
    hold_act_diff = abs(h4["mean_act"] - h0["mean_act"])
    b27_0, b27_4 = res["b27_m0"]["b27_pct"], res["b27_m4"]["b27_pct"]
    s0, s4 = res["sled3g_m0"], res["sled3g_m4"]
    sled_flex_diff = abs(s4["peak_flex_deg"] - s0["peak_flex_deg"])
    b35_3_pass = (
        (not h4["aborted"])
        and (not res["b27_m4"]["aborted"])
        and (not s4["aborted"])
        and (hold_ang_diff < 2.5)
        and (hold_act_diff < 0.03)
        and (b27_4 >= 22.0)
        and (sled_flex_diff < 2.5)
    )

    rev = res["rev_m4"]
    min_relu_all = min([rev["min_relu_rate"]] + [res[f"rom_m4_{n}"]["min_relu_rate"] for n, *_ in ROM_POSTURES])
    b35_4_pass = (not rev["aborted"]) and (min_relu_all >= -1e-9) and (rev["settled_relu_overlap"] < 0.02)

    nd, ns = res["noisy_m4_diag3d"], res["noisy_sled3g_m4"]
    b35_5_pass = (not nd["aborted"]) and (not ns["aborted"]) and (nd["max_a_frob_seen"] < 0.15)

    checks = {
        "B35.1_inferred_A_hat_3d_rom": {
            "passed": bool(b35_1_pass),
            "mode4_mean_frob": round(float(np.mean(m4_a)), 4),
            "mode4_max_frob": round(float(np.max(m4_a)), 4),
            "mode2_A0_mean_frob": round(float(np.mean(m2_a)), 4),
            "mode2_A0_max_frob": round(float(np.max(m2_a)), 4),
            "per_posture_mode4": {n: res[f"rom_m4_{n}"]["a_frob_err"] for n, *_ in ROM_POSTURES},
            "per_posture_mode2": {n: res[f"rom_m2_{n}"]["a_frob_err"] for n, *_ in ROM_POSTURES},
        },
        "B35.2_P_hat_orthogonality_3d_rom": {
            "passed": bool(b35_2_pass),
            "mode4_mean_ortho": round(float(np.mean(m4_p)), 4),
            "mode4_max_ortho": round(float(np.max(m4_p)), 4),
            "mode1_P0_mean_ortho": round(float(np.mean(m1_p)), 4),
            "mode1_P0_max_ortho": round(float(np.max(m1_p)), 4),
            "per_posture_mode4": {n: res[f"rom_m4_{n}"]["p_ortho_err"] for n, *_ in ROM_POSTURES},
            "per_posture_mode1": {n: res[f"rom_m1_{n}"]["p_ortho_err"] for n, *_ in ROM_POSTURES},
        },
        "B35.3_kkt_and_saturation_parity": {
            "passed": bool(b35_3_pass),
            "hold_P35_angle_m0_m4": [h0["final_pry_deg"][0], h4["final_pry_deg"][0]],
            "hold_P35_mean_act_m0_m4": [h0["mean_act"], h4["mean_act"]],
            "mode4_torque_err_rel": h4["torque_err_rel"],
            "b27_1_pct_m0_m4": [round(b27_0, 2), round(b27_4, 2)],
            "sled3g_flex_m0_m4": [s0["peak_flex_deg"], s4["peak_flex_deg"]],
            "sled3g_splen_m0_m4": [s0["peak_splen_act"], s4["peak_splen_act"]],
        },
        "B35.4_relu_nonnegativity_windup": {
            "passed": bool(b35_4_pass),
            "min_relu_rate": round(min_relu_all, 6),
            "reversal_max_overlap": rev["max_relu_overlap"],
            "reversal_settled_overlap": rev["settled_relu_overlap"],
        },
        "B35.5_adversarial_spindle_noise": {
            "passed": bool(b35_5_pass),
            "noisy_diag3d_aborted": nd["aborted"],
            "noisy_diag3d_a_frob_end": nd["a_frob_err"],
            "noisy_diag3d_a_frob_max": nd["max_a_frob_seen"],
            "noisy_sled3g_aborted": ns["aborted"],
            "noisy_sled3g_flex_deg": ns["peak_flex_deg"],
        },
    }

    all_pass = all(c["passed"] for c in checks.values())
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "champion_json": str(args.champion_json),
                "all_passed": all_pass,
                "wall_s": round(time.time() - t0, 2),
                "checks": checks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== LAYER 8 MODE-4 STRICT VERIFICATION SUMMARY ===")
    for k, v in checks.items():
        status = "PASS" if v["passed"] else "FAIL"
        print(f"  [{status}] {k}: {v}", flush=True)
    print(f"[DONE Layer 8] all_passed={all_pass} in {time.time() - t0:.1f}s -> {OUT_JSON}", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
