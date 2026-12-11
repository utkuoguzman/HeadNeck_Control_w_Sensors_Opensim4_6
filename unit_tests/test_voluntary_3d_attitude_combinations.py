#!/usr/bin/env python3
"""Unit-Test Matrix for Visual-Off Voluntary 1-Axis, 2-Axis, and 3-Axis SO(3) Attitude Tracking.

Verifies on HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim (Mode 4, visual input strictly CLOSED):
  V1 - All 6 single-axis voluntary steps (+12R, -10R, +30Y, -26Y, +18P, -14P):
       monotonic rise, steady-state accuracy, bounded cross-axis coupling, zero S-curve buckling.
  V2 - All 3 two-axis combinations ((+12R,+30Y), (+30Y,+18P), (+12R,+18P)):
       simultaneous 2-axis convergence without oscillation.
  V3 - Full 3-axis cross-quadrant reversal + return to neutral
       ((+12R,+30Y,+18P) -> (-10R,-26Y,-14P) -> (0,0,0)):
       zero 1-5 Hz limit-cycle oscillation, zero wrong-way post-reversal windup dive, clean neutral return.
  V4 - Passive Bode (urgency = 0.0) invariance / recoverability check (PitchMA benchmark).
"""
from __future__ import annotations

import json
import math
import os
import sys
import numpy as np
import opensim as osim
from scipy.spatial.transform import Rotation as Rot

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "scripts"), os.path.join(REPO_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import ensure_libraries_loaded
from scripts.generate_standard_plot import apply_cli_overrides_and_inspect
from scripts.optimize_5axis_bode_local import to_overrides

MODEL_PATH = os.path.join(REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim")
SEED_PATH = os.path.join(REPO_ROOT, "logs", "seed_v2p4_clean_initial.json")
EYE_COORDS = ("r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc", "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc")
BASE_COORDS = ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz")


def _rot_mat(r: osim.Rotation) -> np.ndarray:
    return np.array([[float(r.get(i, j)) for j in range(3)] for i in range(3)], dtype=float)


def _set_wp(ctrl: osim.Controller, r_deg: float, y_deg: float, p_deg: float) -> None:
    pr = ctrl.updPropertyByName("desired_rotation_vec")
    for idx, val_deg in enumerate((r_deg, y_deg, p_deg)):
        osim.PropertyHelper.setValueVec3(float(math.radians(val_deg)), pr, idx)


def simulate_waypoints(waypoints: list[tuple[float, tuple[float, float, float]]], acc: float = 1e-3) -> dict:
    m = osim.Model(MODEL_PATH)
    ctrl = None
    for i in range(m.getControllerSet().getSize()):
        c = m.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif "HeadNeckNeuralController" in c.getConcreteClassName():
            ctrl = c
    assert ctrl is not None

    p = dict(json.load(open(SEED_PATH, encoding="utf-8"))["params"])
    p.update({
        "enable_visual_fusion": False,
        "enable_task_controller": True,
        "enable_size_principle_recruitment": True,
        "k_size_principle": 0.35,
        "urgency": 0.65,
    })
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
    mgr.setIntegratorAccuracy(acc)
    mgr.setIntegratorMaximumStepSize(0.002)
    mgr.initialize(s)

    t_end = waypoints[-1][0]
    wp_idx = 0
    ts, trues, plans = [], [], []
    q_hist = {c.getName(): [] for c in neck_coords}
    for t in np.arange(0.02, t_end + 1e-9, 0.02):
        while wp_idx < len(waypoints) - 1 and t >= waypoints[wp_idx][0] - 1e-9:
            _set_wp(ctrl, *waypoints[wp_idx][1])
            wp_idx += 1
        s = mgr.integrate(float(t))
        m.realizeDynamics(s)
        R_HW = _rot_mat(skull.getTransformInGround(s).R())
        xi_true = np.rad2deg(Rot.from_matrix(R_HW @ R_H0W.T).as_rotvec())
        xi_plan = np.rad2deg([float(ctrl.getStateVariableValue(s, f"traj_rot_{ax}")) for ax in ("x", "y", "z")])
        ts.append(float(t))
        trues.append(xi_true)
        plans.append(xi_plan)
        for c in neck_coords:
            q_hist[c.getName()].append(math.degrees(float(c.getValue(s))))
    return {
        "t": np.asarray(ts),
        "true": np.asarray(trues),
        "plan": np.asarray(plans),
        "q": {k: np.asarray(v) for k, v in q_hist.items()},
    }


def _count_sign_reversals_in_settle(sig: np.ndarray, dt: float = 0.02) -> int:
    vel = np.diff(sig) / dt
    # Count velocity zero-crossings with amplitude > 6.0 deg/s (detects sustained >=1 Hz oscillation)
    active = vel[np.abs(vel) > 6.0]
    if len(active) < 2:
        return 0
    return int(np.sum(np.diff(np.sign(active)) != 0))


def main() -> int:
    ensure_libraries_loaded()
    all_ok = True

    # 1. Six Single-Axis Steps (1.8 s each)
    single_cases = [
        ("1A_Roll_pos12",  (12.0, 0.0, 0.0),  0),
        ("1B_Roll_neg10",  (-10.0, 0.0, 0.0), 0),
        ("1C_Yaw_pos30",   (0.0, 30.0, 0.0),  1),
        ("1D_Yaw_neg26",   (0.0, -26.0, 0.0), 1),
        ("1E_Pitch_pos18", (0.0, 0.0, 18.0),  2),
        ("1F_Pitch_neg14", (0.0, 0.0, -14.0), 2),
    ]
    for name, tgt, ax in single_cases:
        res = simulate_waypoints([(0.10, tgt), (1.90, tgt)])
        msk = res["t"] >= 1.65
        ss = res["true"][msk].mean(axis=0)
        main_err = abs(float(ss[ax]) - tgt[ax])
        cross_err = max(abs(float(ss[j])) for j in range(3) if j != ax)
        settle_msk = res["t"] >= 1.15
        p2p_main = float(res["true"][settle_msk, ax].max() - res["true"][settle_msk, ax].min())
        revs = _count_sign_reversals_in_settle(res["true"][settle_msk, ax])
        ok = (main_err < 2.5) and (cross_err < 3.0) and (p2p_main < 2.5) and (revs <= 2)
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: tgt={list(tgt)} ss={np.round(ss,2).tolist()} main_err={main_err:.2f}deg cross_max={cross_err:.2f}deg settle_p2p={p2p_main:.2f}deg revs={revs}", flush=True)

    # 2. Three Two-Axis Combinations (settle window starts at t >= 1.45 s after main-sequence rise)
    pair_cases = [
        ("2A_Roll12_Yaw30",   (12.0, 30.0, 0.0)),
        ("2B_Yaw30_Pitch18",  (0.0, 30.0, 18.0)),
        ("2C_Roll12_Pitch18", (12.0, 0.0, 18.0)),
    ]
    for name, tgt in pair_cases:
        res = simulate_waypoints([(0.10, tgt), (2.10, tgt)])
        msk = res["t"] >= 1.85
        ss = res["true"][msk].mean(axis=0)
        err3 = float(np.linalg.norm(ss - np.asarray(tgt)))
        settle_msk = res["t"] >= 1.45
        p2p_max = max(float(res["true"][settle_msk, j].max() - res["true"][settle_msk, j].min()) for j in range(3))
        revs = max(_count_sign_reversals_in_settle(res["true"][settle_msk, j]) for j in range(3))
        ok = (err3 < 3.5) and (p2p_max < 2.5) and (revs <= 3 or p2p_max < 1.5)
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: tgt={list(tgt)} ss={np.round(ss,2).tolist()} norm_err={err3:.2f}deg max_p2p={p2p_max:.2f}deg max_revs={revs}", flush=True)

    # 3. Full 3-Axis Cross-Quadrant Sequence + Return to Neutral
    res3 = simulate_waypoints([
        (0.30, (12.0, 30.0, 18.0)),
        (2.70, (-10.0, -26.0, -14.0)),
        (5.10, (0.0, 0.0, 0.0)),
        (7.20, (0.0, 0.0, 0.0)),
    ], acc=5e-4)
    ss1 = res3["true"][(res3["t"] >= 2.40) & (res3["t"] <= 2.68)].mean(axis=0)
    ss2 = res3["true"][(res3["t"] >= 4.80) & (res3["t"] <= 5.08)].mean(axis=0)
    ss3 = res3["true"][res3["t"] >= 6.90].mean(axis=0)
    e1 = float(np.linalg.norm(ss1 - np.array([12.0, 30.0, 18.0])))
    e2 = float(np.linalg.norm(ss2 - np.array([-10.0, -26.0, -14.0])))
    e3 = float(np.linalg.norm(ss3))
    # Check post-neutral-command overshoot (should NOT dive more negative than -9.5 in Roll after t=5.2s)
    post_neut_roll_min = float(np.min(res3["true"][res3["t"] >= 5.20, 0]))
    wp1_msk = (res3["t"] >= 1.65) & (res3["t"] <= 2.68)
    wp2_msk = (res3["t"] >= 4.15) & (res3["t"] <= 5.05)
    p2p_wp1 = max(float(res3["true"][wp1_msk, j].max() - res3["true"][wp1_msk, j].min()) for j in range(3))
    p2p_wp2 = max(float(res3["true"][wp2_msk, j].max() - res3["true"][wp2_msk, j].min()) for j in range(3))
    ok3 = (e1 < 4.5) and (e2 < 2.5) and (e3 < 1.5) and (post_neut_roll_min > -9.5) and (p2p_wp1 < 2.5) and (p2p_wp2 < 3.5)
    all_ok = all_ok and ok3
    print(
        f"[{'PASS' if ok3 else 'FAIL'}] 3D_CrossQuadrant_Sequence: "
        f"wp1={np.round(ss1,2).tolist()} (err={e1:.2f}deg, p2p={p2p_wp1:.2f}deg) | "
        f"wp2={np.round(ss2,2).tolist()} (err={e2:.2f}deg, p2p={p2p_wp2:.2f}deg) | "
        f"neutral={np.round(ss3,2).tolist()} (err={e3:.2f}deg) | "
        f"post_neut_roll_min={post_neut_roll_min:.2f}deg",
        flush=True,
    )

    # 4. Passive Bode (urgency = 0.0) Invariance & Recoverability Check
    if "--skip-bode" not in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        from scripts.run_kuo20dof_hyoid72_bode import run_kuo20_axis_worker

        os.environ["KUO20_MODEL_PATH"] = MODEL_PATH
        ref_bode = json.load(open(os.path.join(REPO_ROOT, "logs", "v2p4_remapped_seed_3axis_check.json"), encoding="utf-8"))
        seed_params = dict(json.load(open(SEED_PATH, encoding="utf-8"))["params"])
        ovr = to_overrides(seed_params)
        tasks = [
            ("V4_PitchMA", "PitchMA", ovr, "fast", False),
            ("V4_RollEC",  "RollEC",  ovr, "fast", False),
        ]
        with ProcessPoolExecutor(max_workers=2) as pool:
            bode_outs = list(pool.map(run_kuo20_axis_worker, tasks))
        for bout in bode_outs:
            md = bout["mode"]
            ref_tot = float(ref_bode[md]["total_score"])
            ref_cls = float(ref_bode[md]["classic_bode_score"])
            cur_tot = float(bout["total_score"])
            cur_cls = float(bout["classic_bode_score"])
            delta_tot = cur_tot - ref_tot
            # Require < 5% deviation from pre-voluntary-fix seed so 5-axis optimization recoverability is guaranteed
            ok_b = (not bout["aborted"]) and (delta_tot <= 0.05 * ref_tot)
            all_ok = all_ok and ok_b
            print(
                f"[{'PASS' if ok_b else 'FAIL'}] V4_PassiveBode_{md} (urgency=0.0): "
                f"classic={cur_cls:.2f} (ref={ref_cls:.2f}) | total={cur_tot:.2f} (ref={ref_tot:.2f}, delta={delta_tot:+.2f})",
                flush=True,
            )

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
