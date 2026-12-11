#!/usr/bin/env python3
"""Deep Diagnostic Audit Probe for 20-DOF Voluntary 1-Axis, 2-Axis, and 3-Axis Attitude Tracking.

Compares:
  1. V1_OSIM properties (why N1_v1_bit_exact triggered is_v2_vol_mode).
  2. Mode 4 (Spindle S^2 Gain-Field Premotor ODE) vs Mode 0 (Live A(q) Exact QP) across:
     - Single-axis: +12 deg Roll, +30 deg Yaw, +18 deg Pitch
     - 2-axis: (+12R, +30Y), (+30Y, +18P), (+12R, +18P)
     - 3-axis sequence: (+12R, +30Y, +18P) -> (-10R, -26Y, -14P) -> (0, 0, 0)
  3. True 3D skull torque delivered by muscles vs commanded 3D wrench (vol_arr + vcr_arr + ccr_3),
     Gain-Field Frobenius error, nullspace S-curve buckling (intervertebral joint spread), and
     passive ligament/disc restoring wrench at (+12R, +30Y, +18P) and (-10R, -26Y, -14P).
"""
from __future__ import annotations

import json
import math
import os
import sys
import numpy as np
import opensim as osim
from scipy.spatial.transform import Rotation as Rot

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import ensure_libraries_loaded
from scripts.generate_standard_plot import apply_cli_overrides_and_inspect
from scripts.optimize_5axis_bode_local import to_overrides

MODEL_PATH = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim")
V1_PATH = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF.osim")
SEED_PATH = os.path.join(_ROOT, "logs", "seed_v2p4_clean_initial.json")
EYE_COORDS = ("r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc", "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc")
BASE_COORDS = ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz")


def _rot_mat(r: osim.Rotation) -> np.ndarray:
    return np.array([[float(r.get(i, j)) for j in range(3)] for i in range(3)], dtype=float)


def _read_v3(ctrl: osim.Controller, name: str, st: osim.State) -> np.ndarray:
    v = osim.OutputVec3.safeDownCast(ctrl.getOutput(name)).getValue(st)
    return np.array([float(v.get(0)), float(v.get(1)), float(v.get(2))], dtype=float)


def _set_wp(ctrl: osim.Controller, r_deg: float, y_deg: float, p_deg: float) -> None:
    pr = ctrl.updPropertyByName("desired_rotation_vec")
    for idx, val_deg in enumerate((r_deg, y_deg, p_deg)):
        osim.PropertyHelper.setValueVec3(float(math.radians(val_deg)), pr, idx)


def run_case(label: str, waypoints: list[tuple[float, tuple[float, float, float]]], mode: int, extra_overrides: dict | None = None) -> dict:
    m = osim.Model(MODEL_PATH)
    ctrl = None
    for i in range(m.getControllerSet().getSize()):
        c = m.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif "HeadNeckNeuralController" in c.getConcreteClassName():
            ctrl = c
    p = dict(json.load(open(SEED_PATH, encoding="utf-8"))["params"])
    p.update({
        "enable_visual_fusion": False,
        "enable_task_controller": True,
        "enable_size_principle_recruitment": True,
        "k_size_principle": 0.35,
        "urgency": 0.65,
        "premotor_allocator_mode": mode,
        "enable_premotor_diagnostics": False,
    })
    if extra_overrides:
        p.update(extra_overrides)
    apply_cli_overrides_and_inspect(ctrl, to_overrides(p))
    _set_wp(ctrl, 0.0, 0.0, 0.0)

    cs = m.updCoordinateSet()
    for ec in EYE_COORDS:
        if cs.contains(ec):
            cs.get(ec).setDefaultValue(0.0)
            cs.get(ec).setDefaultLocked(True)
    zfn = osim.Constant(0.0)
    for bc in BASE_COORDS:
        c = cs.get(bc)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(zfn)

    neck_coords = [
        cs.get(i) for i in range(cs.getSize())
        if (not cs.get(i).get_locked()) and (cs.get(i).getName() not in BASE_COORDS) and (cs.get(i).getName() not in EYE_COORDS)
    ]

    s = m.initSystem()
    muscles = m.updMuscles()
    for i in range(muscles.getSize()):
        mu = muscles.get(i)
        if mu.getName().startswith(("r_", "l_")):
            mu.setAppliesForce(s, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(mu.getPropertyByName("default_activation")))
        mu.setActivation(s, a0)
    m.equilibrateMuscles(s)
    skull = m.getBodySet().get("skull")
    R_H0W = _rot_mat(skull.getTransformInGround(s).R())

    mgr = osim.Manager(m)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.setIntegratorAccuracy(1.5e-3)
    mgr.setIntegratorMaximumStepSize(0.002)
    mgr.initialize(s)

    t_end = waypoints[-1][0]
    wp_idx = 0
    cur_wp = (0.0, 0.0, 0.0)
    snaps = []
    for t in np.arange(0.05, t_end + 1e-9, 0.05):
        while wp_idx < len(waypoints) - 1 and t >= waypoints[wp_idx][0] - 1e-9:
            cur_wp = waypoints[wp_idx][1]
            _set_wp(ctrl, *cur_wp)
            wp_idx += 1
        s = mgr.integrate(float(t))
        m.realizeDynamics(s)
        R_HW = _rot_mat(skull.getTransformInGround(s).R())
        xi_true = np.rad2deg(Rot.from_matrix(R_HW @ R_H0W.T).as_rotvec())
        xi_plan = np.rad2deg([float(ctrl.getStateVariableValue(s, f"traj_rot_{ax}")) for ax in ("x", "y", "z")])
        vol_t = _read_v3(ctrl, "dbg_vol_torque", s)
        vcr_t = _read_v3(ctrl, "dbg_vcr_torque", s)
        del_t = _read_v3(ctrl, "dbg_qp_delivered_3dof", s)
        a_err = float(osim.OutputDouble.safeDownCast(ctrl.getOutput("dbg_premotor_a_frob_err")).getValue(s))
        t_err = float(osim.OutputDouble.safeDownCast(ctrl.getOutput("dbg_premotor_torque_err_rel")).getValue(s))
        p_err = float(osim.OutputDouble.safeDownCast(ctrl.getOutput("dbg_premotor_p_ortho_err")).getValue(s))
        q_degs = {c.getName(): round(math.degrees(float(c.getValue(s))), 2) for c in neck_coords}
        snaps.append((round(float(t), 2), tuple(np.round(cur_wp, 1)), np.round(xi_plan, 2).tolist(), np.round(xi_true, 2).tolist(),
                      np.round(vol_t, 2).tolist(), np.round(vcr_t, 2).tolist(), np.round(del_t, 2).tolist(),
                      round(a_err, 3), round(t_err, 3), round(p_err, 3), q_degs))

    print(f"\n=== {label} (mode={mode}) ===", flush=True)
    for row in snaps:
        t, wp, pl, tr, vt, vcrt, dt, ae, te, pe, qd = row
        if abs(t * 10 - round(t * 10)) < 1e-6 and (round(t * 10) % 2 == 0 or abs(t - t_end) < 0.03):
            c1c2 = qd.get("C1_C2_yaw", 0.0)
            c0c1 = qd.get("C0_C1_pitch", 0.0)
            rolls = [v for k, v in qd.items() if "roll" in k]
            pitches = [v for k, v in qd.items() if "pitch" in k and k != "C0_C1_pitch"]
            print(f"  t={t:4.2f} cmd={list(wp)} plan={pl} TRUE={tr} | vol={vt} vcr={vcrt} del3={dt} | A_err={ae:.2f} T_err={te:.2f} P_err={pe:.2f} | C1C2y={c1c2:5.1f} C0C1p={c0c1:5.1f} subR={rolls} subP={pitches}", flush=True)
    return {"label": label, "final_true": snaps[-1][3]}


def main() -> int:
    ensure_libraries_loaded()
    m1 = osim.Model(V1_PATH)
    c1 = [m1.updControllerSet().get(i) for i in range(m1.getControllerSet().getSize()) if "HeadNeckNeuralController" in m1.updControllerSet().get(i).getConcreteClassName()][0]
    print("=== V1_OSIM properties ===", flush=True)
    for pn in ("premotor_allocator_mode", "enable_size_principle_recruitment", "k_spinovest_pos", "d_spinovest_vel", "tau_7b_gamma", "rfn_ccr_filt_hz"):
        if c1.hasProperty(pn):
            print(f"  {pn} = {c1.getPropertyByName(pn).toString()}", flush=True)

    # 1. Single-axis checks in Mode 4 (1.8 s each)
    run_case("1A_Roll_pos12", [(0.1, (12.0, 0.0, 0.0)), (1.8, (12.0, 0.0, 0.0))], mode=4)
    run_case("1B_Yaw_pos30", [(0.1, (0.0, 30.0, 0.0)), (1.8, (0.0, 30.0, 0.0))], mode=4)
    run_case("1C_Pitch_pos18", [(0.1, (0.0, 0.0, 18.0)), (1.8, (0.0, 0.0, 18.0))], mode=4)

    # 2. Two-axis combinations in Mode 4 (1.8 s each)
    run_case("2A_Roll12_Yaw30", [(0.1, (12.0, 30.0, 0.0)), (1.8, (12.0, 30.0, 0.0))], mode=4)
    run_case("2B_Yaw30_Pitch18", [(0.1, (0.0, 30.0, 18.0)), (1.8, (0.0, 30.0, 18.0))], mode=4)
    run_case("2C_Roll12_Pitch18", [(0.1, (12.0, 0.0, 18.0)), (1.8, (12.0, 0.0, 18.0))], mode=4)

    # 3. 3-axis sequence in Mode 4
    seq3 = [(0.2, (12.0, 30.0, 18.0)), (2.4, (-10.0, -26.0, -14.0)), (4.6, (0.0, 0.0, 0.0)), (6.4, (0.0, 0.0, 0.0))]
    run_case("3D_Combined_Mode4_GF", seq3, mode=4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
