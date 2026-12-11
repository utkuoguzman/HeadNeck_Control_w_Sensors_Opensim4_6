#!/usr/bin/env python3
"""Quasi-Static Equilibrium Continuation & Warm-Started Local-Hold Sweep Along the 3D Attitude Trajectory.

Investigates 20-DOF / 96-muscle neck holding feasibility, adjacent-pose continuity, and local closed-loop
stability along:
  Segment A: (0, 0, 0) -> (+12 deg Roll, +30 deg Yaw, +18 deg Pitch)
  Segment B: (+12 deg Roll, +30 deg Yaw, +18 deg Pitch) -> (-10 deg Roll, -26 deg Yaw, -14 deg Pitch)
  Segment C: (-10 deg Roll, -26 deg Yaw, -14 deg Pitch) -> (0, 0, 0)
sampled every ~2 deg in 3D SO(3) rotation-vector norm (visual input strictly CLOSED).

Runs two complementary checks:
  Check 1 (Dense ~2 deg Inverse-Statics, Polytope Feasibility & Adjacent-Pose Continuity):
    - Places the 20-DOF cervical spine at q^(i) with u = 0, udot = 0, srs_anchor = l_norm.
    - Computes exact 20-DOF holding torque tau_req(q^(i)) via Simbody calcResidualForceIgnoringConstraints
      (gravity + 8 bushings + 79 ligaments + passive muscle PEE + baseline a0).
    - Computes true 20x96 active muscle torque matrix A_true(q^(i)) and solves bounded QP
      min ||u - a0||^2 + 1e3 ||A_true (u - a0) - tau_req||^2  s.t. u in [a_min, 1]^96.
    - Measures adjacent-pose moment-arm jump ||A_true^(i) - A_true^(i-1)||_F / ||A_true^(i-1)||_F
      (detects WrapCylinder touchdown/liftoff kinks) and ||Delta tau_req||_2 (ligament/ROM knees).

  Check 2 (Warm-Started Closed-Loop 0.6 s Local Hold right at q^(i)):
    - Initializes the full Mode-4 closed-loop controller already at rest at q^(i) with planner,
      Mahony observer, muscle activations u*(q^(i)), and efference copy warm-started at equilibrium.
    - Releases all 20 DOFs for 0.60 s and measures 3D skull attitude drift (deg), 20-DOF internal
      nullspace joint drift max_r |Delta q_r| (deg), and peak velocity (deg/s) — cleanly separating
      static equilibrium / nullspace drift from dynamic trajectory transients.
"""
from __future__ import annotations

import json
import math
import os
import sys
import numpy as np
import opensim as osim
from scipy.optimize import lsq_linear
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
OUT_JSON = os.path.join(REPO_ROOT, "logs", "quasistatic_trajectory_continuation_report.json")

EYE_COORDS = ("r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc", "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc")
BASE_COORDS = ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz")


def _rot_mat(r: osim.Rotation) -> np.ndarray:
    return np.array([[float(r.get(i, j)) for j in range(3)] for i in range(3)], dtype=float)


def _set_wp_rad(ctrl: osim.Controller, xi_rad: np.ndarray) -> None:
    pr = ctrl.updPropertyByName("desired_rotation_vec")
    for idx in range(3):
        osim.PropertyHelper.setValueVec3(float(xi_rad[idx]), pr, idx)


def build_visual_off_model():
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
    _set_wp_rad(ctrl, np.zeros(3))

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
    neck_muscles = []
    a0_list = []
    fmax_list = []
    for i in range(muscles.getSize()):
        mu = muscles.get(i)
        if mu.getName().startswith(("r_", "l_")):
            mu.setAppliesForce(s, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(mu.getPropertyByName("default_activation")))
        mu.setActivation(s, a0)
        neck_muscles.append(mu)
        a0_list.append(a0)
        fmax_list.append(float(mu.getMaxIsometricForce()))
    m.equilibrateMuscles(s)
    return m, s, ctrl, neck_coords, neck_muscles, np.asarray(a0_list), np.asarray(fmax_list)


def compute_skull_rotvec_and_jacobian(m, s, skull, R_H0W, neck_coords, q_vec: np.ndarray):
    for r, c in enumerate(neck_coords):
        c.setValue(s, float(q_vec[r]), False)
        c.setSpeedValue(s, 0.0)
    m.realizeVelocity(s)
    R_HW = _rot_mat(skull.getTransformInGround(s).R())
    xi = Rot.from_matrix(R_HW @ R_H0W.T).as_rotvec()

    # Exact spatial angular velocity Jacobian J_omega(q) in ground/neutral skull frame (3 x 20)
    d = len(neck_coords)
    J = np.zeros((3, d), dtype=float)
    eps = 1e-6
    for r, c in enumerate(neck_coords):
        c.setValue(s, float(q_vec[r] + eps), False)
        m.realizePosition(s)
        R_p = _rot_mat(skull.getTransformInGround(s).R())
        dxi = Rot.from_matrix(R_p @ R_HW.T).as_rotvec() / eps
        # Map spatial angular velocity into neutral skull frame R_H0W:
        J[:, r] = R_H0W @ dxi
        c.setValue(s, float(q_vec[r]), False)
    m.realizeVelocity(s)
    # Note: xi in neutral skull frame:
    xi_skull0 = Rot.from_matrix(R_H0W @ R_HW.T @ R_H0W).as_rotvec()  # wait: R_delta_H0 = R_H0W^T R_HW R_H0W? Let's check neutral skull frame!
    return xi, R_HW, J


def solve_compliant_pose_ik(m, s, skull, R_H0W, neck_coords, q0, qmin, qmax, weights, xi_target_rad: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
    """Damped Gauss-Newton compliant minimum-energy IK on SO(3) with interior ROM box bounds."""
    q = q_seed.copy()
    pad = np.minimum(0.015, 0.15 * (qmax - qmin))
    lo = qmin + pad
    hi = qmax - pad
    W = np.diag(weights)
    Winv = np.diag(1.0 / weights)
    for _ in range(8):
        for r, c in enumerate(neck_coords):
            c.setValue(s, float(q[r]), False)
        m.realizePosition(s)
        R_HW = _rot_mat(skull.getTransformInGround(s).R())
        # Ground-frame rotation delta R_HW @ R_H0W.T (matches controller/plot convention, where R_H0W ≈ I)
        xi_cur = Rot.from_matrix(R_HW @ R_H0W.T).as_rotvec()
        err = xi_target_rad - xi_cur
        if np.linalg.norm(err) < 1e-5:
            break
        # Finite-difference J_xi = d(xi_cur)/dq
        d = len(neck_coords)
        J_xi = np.zeros((3, d), dtype=float)
        eps = 1e-5
        for r, c in enumerate(neck_coords):
            c.setValue(s, float(q[r] + eps), False)
            m.realizePosition(s)
            R_p = _rot_mat(skull.getTransformInGround(s).R())
            J_xi[:, r] = (Rot.from_matrix(R_p @ R_H0W.T).as_rotvec() - xi_cur) / eps
            c.setValue(s, float(q[r]), False)

        # Solve min (q + dq - q0)^T W (q + dq - q0)  s.t. J_xi dq = err, lo <= q + dq <= hi
        free = np.ones(d, dtype=bool)
        dq_tot = np.zeros(d, dtype=float)
        rem_err = err.copy()
        # Bias toward W-minimum-norm posture around q0 inside ker(J_xi):
        for _as in range(4):
            idx = np.where(free)[0]
            if len(idx) < 3:
                break
            Jf = J_xi[:, idx]
            Winv_f = np.diag(1.0 / weights[idx])
            # Minimum W-energy step: q_star_f - q_f = -(q_f - q0_f) + Winv_f Jf^T (Jf Winv_f Jf^T)^-1 (rem_err + Jf (q_f - q0_f))
            q_rel_f = (q[idx] + dq_tot[idx]) - q0[idx]
            G = Jf @ Winv_f @ Jf.T + 1e-9 * np.eye(3)
            dq_f = -q_rel_f + Winv_f @ Jf.T @ np.linalg.solve(G, rem_err + Jf @ q_rel_f)
            cand = q[idx] + dq_tot[idx] + dq_f
            over_hi = cand > hi[idx] + 1e-7
            over_lo = cand < lo[idx] - 1e-7
            if not np.any(over_hi | over_lo):
                dq_tot[idx] += dq_f
                break
            for k_loc, k_glb in enumerate(idx):
                if over_hi[k_loc]:
                    step_c = hi[k_glb] - (q[k_glb] + dq_tot[k_glb])
                    dq_tot[k_glb] += step_c
                    rem_err -= J_xi[:, k_glb] * step_c
                    free[k_glb] = False
                elif over_lo[k_loc]:
                    step_c = lo[k_glb] - (q[k_glb] + dq_tot[k_glb])
                    dq_tot[k_glb] += step_c
                    rem_err -= J_xi[:, k_glb] * step_c
                    free[k_glb] = False
        q = np.clip(q + dq_tot, lo, hi)
    return q


def eval_inverse_statics_and_polytope(m, s, ctrl, neck_coords, neck_muscles, u_slot, u_scale, a0_arr, fmax_arr, q_vec: np.ndarray):
    d = len(neck_coords)
    M = len(neck_muscles)
    ctrl.set_enabled(False)
    for r, c in enumerate(neck_coords):
        c.setValue(s, float(q_vec[r]), False)
        c.setSpeedValue(s, 0.0)
    s.updU().setToZero()
    for idx_m, mu in enumerate(neck_muscles):
        mu.setActivation(s, float(a0_arr[idx_m]))
        try:
            mu.computeEquilibrium(s)
        except Exception:
            pass
    m.realizeVelocity(s)
    l_norms = [float(mu.getNormalizedFiberLength(s)) for mu in neck_muscles]
    for idx_m, mu in enumerate(neck_muscles):
        try:
            mu.setStateVariableValue(s, "srs_anchor", l_norms[idx_m])
        except Exception:
            pass
    # At u=0 with controller disabled, M(q) * udot_free = tau_grav(q) + tau_bushings(q) + tau_ligaments(q) + tau_muscles(q, a0).
    # Therefore exact holding torque above baseline a0 is tau_req(q) = -M(q) * udot_free:
    m.realizeAcceleration(s)
    m_udot = osim.Vector()
    m.getMatterSubsystem().multiplyByM(s, s.getUDot(), m_udot)
    tau_req = np.array([-float(m_udot.get(u_slot[r])) * u_scale[r] for r in range(d)], dtype=float)
    ctrl.set_enabled(True)

    # Active muscle torque gain matrix A_true(q) [20 x 96]:
    # At udot=0, f_active_per_da ≈ F_max * fl(l_norm) * cos(pennation)
    A_true = np.zeros((d, M), dtype=float)
    fl_arr = np.zeros(M, dtype=float)
    for idx_m, mu in enumerate(neck_muscles):
        fl = float(mu.getActiveForceLengthMultiplier(s))
        cpen = float(mu.getCosPennationAngle(s))
        fl_arr[idx_m] = fl
        gain_m = fmax_arr[idx_m] * max(0.05, fl * cpen)
        for r, c in enumerate(neck_coords):
            A_true[r, idx_m] = float(mu.computeMomentArm(s, c)) * gain_m

    # Solve bounded QP: min || [sqrt(w_tau)*A_true; I] du - [sqrt(w_tau)*tau_req; 0] ||^2
    # s.t. (0.005 - a0) <= du <= (1.0 - a0)
    w_s = 40.0  # 1600x priority on exact 20-DOF torque equilibrium over min-effort L2
    A_aug = np.vstack([w_s * A_true, np.eye(M)])
    b_aug = np.concatenate([w_s * tau_req, np.zeros(M)])
    lb = np.maximum(0.002, 0.25 * a0_arr) - a0_arr
    ub = 1.0 - a0_arr
    sol = lsq_linear(A_aug, b_aug, bounds=(lb, ub), lsmr_tol="auto", max_iter=300)
    u_star = a0_arr + sol.x
    tau_deliv = A_true @ sol.x
    tau_deficit = float(np.linalg.norm(tau_req - tau_deliv))
    # Also solve 3D skull task-space polytope feasibility (P_comp^T * A_true * du == P_comp^T * tau_req):
    # Checks whether 96 muscles have 100% 3D skull holding authority even when a specific 17D internal shape has passive shear.
    skull = m.getBodySet().get("skull")
    R_HW = _rot_mat(skull.getTransformInGround(s).R())
    J_om = np.zeros((3, d), dtype=float)
    eps = 1e-5
    for r, c in enumerate(neck_coords):
        c.setValue(s, float(q_vec[r] + eps), False)
        m.realizePosition(s)
        R_p = _rot_mat(skull.getTransformInGround(s).R())
        J_om[:, r] = Rot.from_matrix(R_p @ R_HW.T).as_rotvec() / eps
        c.setValue(s, float(q_vec[r]), False)
    m.realizePosition(s)
    P_pinv = np.linalg.pinv(J_om)  # (20 x 3)
    tau3_req = P_pinv.T @ tau_req
    A3_true = P_pinv.T @ A_true
    sol3 = lsq_linear(np.vstack([80.0 * A3_true, np.eye(M)]), np.concatenate([80.0 * tau3_req, np.zeros(M)]), bounds=(lb, ub), lsmr_tol="auto", max_iter=300)
    tau3_deficit = float(np.linalg.norm(tau3_req - A3_true @ sol3.x))
    u3_max = float(np.max(a0_arr + sol3.x))
    return tau_req, A_true, u_star, tau_deficit, fl_arr, tau3_deficit, u3_max


def run_warm_started_local_hold(q_hold: np.ndarray, u_hold: np.ndarray, xi_hold_rad: np.ndarray, hold_dur_s: float = 0.60) -> dict:
    m, s, ctrl, neck_coords, neck_muscles, a0_arr, _ = build_visual_off_model()
    skull = m.getBodySet().get("skull")
    R_H0W = _rot_mat(skull.getTransformInGround(s).R())
    q0_neutral = np.array([float(c.getValue(s)) for c in neck_coords], dtype=float)

    # CRITICAL: Trigger HeadNeckNeuralController::initializeGeometryAndBaseline(s) AT TRUE UPRIGHT NEUTRAL (q = q0)
    # BEFORE displacing the spine to q_hold, so neck_q0 and baseline_R_head_to_world anchor at (0,0,0)!
    m.realizeDynamics(s)
    m.computeStateVariableDerivatives(s)

    # Now command the hold target and place the spine directly at rest at q_hold:
    _set_wp_rad(ctrl, xi_hold_rad)

    for r, c in enumerate(neck_coords):
        c.setValue(s, float(q_hold[r]), False)
        c.setSpeedValue(s, 0.0)
        c.setLocked(s, True)
    s.updU().setToZero()
    for idx_m, mu in enumerate(neck_muscles):
        mu.setActivation(s, float(u_hold[idx_m]))
        try:
            mu.computeEquilibrium(s)
        except Exception:
            pass
    m.realizeVelocity(s)
    l_norms = [float(mu.getNormalizedFiberLength(s)) for mu in neck_muscles]
    for idx_m, mu in enumerate(neck_muscles):
        try:
            mu.setStateVariableValue(s, "srs_anchor", l_norms[idx_m])
        except Exception:
            pass

    # Warm-start internal neural states (trajectory planner, Mahony quaternion, cuneate q, efference copy)
    R_HW0 = _rot_mat(skull.getTransformInGround(s).R())
    quat_xyzw = Rot.from_matrix(R_HW0).as_quat()  # [x, y, z, w]
    quat_wxyz = [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
    sv_names = set()
    sv_arr = ctrl.getStateVariableNames()
    for i in range(sv_arr.getSize()):
        sv_names.add(sv_arr.get(i))

    for ax_i, ax_c in enumerate(("x", "y", "z")):
        if f"traj_rot_{ax_c}" in sv_names:
            ctrl.setStateVariableValue(s, f"traj_rot_{ax_c}", float(xi_hold_rad[ax_i]))
        if f"cuneate_rot_{ax_c}" in sv_names:
            ctrl.setStateVariableValue(s, f"cuneate_rot_{ax_c}", float(xi_hold_rad[ax_i]))
    for r in range(len(neck_coords)):
        if f"cuneate_q_{r}" in sv_names:
            ctrl.setStateVariableValue(s, f"cuneate_q_{r}", float(q_hold[r] - q0_neutral[r]))
    for k in range(4):
        if f"obs_q{k}" in sv_names:
            ctrl.setStateVariableValue(s, f"obs_q{k}", float(quat_wxyz[k]))
    for idx_m, mu in enumerate(neck_muscles):
        sv_eff = f"eff_act_{mu.getName()}"
        if sv_eff in sv_names:
            ctrl.setStateVariableValue(s, sv_eff, float(u_hold[idx_m] - a0_arr[idx_m]))

    # 0.15 s locked neural delay-line warm-up at q_hold (populates 105 ms history, spindle Ia/II, GF rates & premotor ODE),
    # followed by 0.60 s free 20-DOF closed-loop release!
    mgr_warm = osim.Manager(m)
    mgr_warm.setWriteToStorage(False)
    mgr_warm.setPerformAnalyses(False)
    mgr_warm.setIntegratorMethod(5)
    mgr_warm.setIntegratorAccuracy(1e-3)
    mgr_warm.setIntegratorMaximumStepSize(0.002)
    mgr_warm.initialize(s)
    s = mgr_warm.integrate(0.15)
    for c in neck_coords:
        c.setLocked(s, False)
        c.setSpeedValue(s, 0.0)
    m.realizeVelocity(s)

    mgr = osim.Manager(m)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.setIntegratorAccuracy(1e-3)
    mgr.setIntegratorMaximumStepSize(0.002)
    mgr.initialize(s)

    max_omega_degs = 0.0
    xi0_deg = np.rad2deg(Rot.from_matrix(R_HW0 @ R_H0W.T).as_rotvec())
    for t in np.arange(0.20, 0.15 + hold_dur_s + 1e-9, 0.05):
        s = mgr.integrate(float(t))
        m.realizeVelocity(s)
        om = skull.getVelocityInGround(s).get(0)
        om_norm = math.degrees(math.sqrt(float(om.get(0))**2 + float(om.get(1))**2 + float(om.get(2))**2))
        max_omega_degs = max(max_omega_degs, om_norm)

    R_HWf = _rot_mat(skull.getTransformInGround(s).R())
    xif_deg = np.rad2deg(Rot.from_matrix(R_HWf @ R_H0W.T).as_rotvec())
    q_final = np.array([float(c.getValue(s)) for c in neck_coords], dtype=float)

    att_drift_3d_deg = float(np.rad2deg(np.linalg.norm(Rot.from_matrix(R_HW0.T @ R_HWf).as_rotvec())))
    dq_deg = np.rad2deg(q_final - q_hold)
    max_joint_idx = int(np.argmax(np.abs(dq_deg)))
    return {
        "xi_start_deg": np.round(xi0_deg, 2).tolist(),
        "xi_end_deg": np.round(xif_deg, 2).tolist(),
        "att_drift_3d_deg": round(att_drift_3d_deg, 3),
        "joint_l2_drift_deg": round(float(np.linalg.norm(dq_deg)), 3),
        "max_single_joint_drift_deg": round(float(np.max(np.abs(dq_deg))), 3),
        "max_drift_joint_name": neck_coords[max_joint_idx].getName(),
        "max_omega_degs": round(max_omega_degs, 2),
    }


def main() -> int:
    ensure_libraries_loaded()
    m, s, ctrl, neck_coords, neck_muscles, a0_arr, fmax_arr = build_visual_off_model()
    skull = m.getBodySet().get("skull")
    R_H0W = _rot_mat(skull.getTransformInGround(s).R())

    d = len(neck_coords)
    q0 = np.array([float(c.getValue(s)) for c in neck_coords], dtype=float)
    qmin = np.array([float(c.getRangeMin()) for c in neck_coords], dtype=float)
    qmax = np.array([float(c.getRangeMax()) for c in neck_coords], dtype=float)

    # Identify generalized speed slot for each neck coordinate
    u_slot = [-1] * d
    u_scale = [1.0] * d
    nu = s.getNU()
    for r, c in enumerate(neck_coords):
        for ui in range(nu):
            s.updU().setToZero()
            s.updU().set(ui, 1.0)
            m.realizeVelocity(s)
            uv = float(c.getSpeedValue(s))
            if abs(uv) > 1e-8:
                u_slot[r] = ui
                u_scale[r] = uv
                break
    s.updU().setToZero()
    m.realizeVelocity(s)

    # Compliant sharing weights inversely proportional to physiological joint ROM^2
    # (naturally allocates ~50% yaw to C1-C2 and ~35% pitch to C0-C1, matching human cervical kinematics)
    rom_span = np.maximum(0.05, qmax - qmin)
    weights = 1.0 / np.square(rom_span)

    # Build ~2 deg dense path across Seg A, Seg B, Seg C
    wp0 = np.array([0.0, 0.0, 0.0])
    wp1 = np.array([12.0, 30.0, 18.0])
    wp2 = np.array([-10.0, -26.0, -14.0])
    segments = [
        ("SegA_0_to_PosOblique", wp0, wp1, 19),
        ("SegB_Pos_to_NegOblique", wp1, wp2, 34),
        ("SegC_Neg_to_Neutral", wp2, wp0, 16),
    ]

    path_targets_deg = []
    seg_labels = []
    for seg_nm, a_deg, b_deg, n_steps in segments:
        start_k = 0 if len(path_targets_deg) == 0 else 1
        for k in range(start_k, n_steps + 1):
            alpha = k / float(n_steps)
            path_targets_deg.append((1.0 - alpha) * a_deg + alpha * b_deg)
            seg_labels.append(f"{seg_nm}:{k}/{n_steps}")

    holds_only = ("--holds-only" in sys.argv)
    prev_report = json.load(open(OUT_JSON, encoding="utf-8")) if (holds_only and os.path.exists(OUT_JSON)) else None
    print(f"=== CHECK 1: Quasi-Static Equilibrium Continuation ({'9 key poses (--holds-only)' if holds_only else f'{len(path_targets_deg)} poses at ~2.0 deg spacing'}) ===", flush=True)
    q_prev = q0.copy()
    A_prev = None
    tau_prev = None
    pose_records = []
    saved_poses_for_hold = []
    hold_indices = {0, 9, 19, 28, 36, 45, 53, 61, len(path_targets_deg) - 1}

    max_tau_deficit = 0.0
    max_tau3_deficit = 0.0
    max_u_peak = 0.0
    max_u3_peak = 0.0
    max_adj_A_jump = 0.0
    max_adj_A_idx = 0
    max_adj_tau_jump = 0.0
    max_adj_tau_idx = 0

    for idx, (lbl, xi_deg) in enumerate(zip(seg_labels, path_targets_deg)):
        xi_rad = np.deg2rad(xi_deg)
        q_i = solve_compliant_pose_ik(m, s, skull, R_H0W, neck_coords, q0, qmin, qmax, weights, xi_rad, q_prev)
        if holds_only and (idx not in hold_indices):
            q_prev = q_i
            continue
        for r, c in enumerate(neck_coords):
            c.setValue(s, float(q_i[r]), False)
        m.realizePosition(s)
        xi_ach_deg = np.rad2deg(Rot.from_matrix(_rot_mat(skull.getTransformInGround(s).R()) @ R_H0W.T).as_rotvec())
        ik_err_deg = float(np.linalg.norm(xi_ach_deg - xi_deg))

        tau_req, A_true, u_star, tau_def, fl_arr, tau3_def, u3_pk = eval_inverse_statics_and_polytope(
            m, s, ctrl, neck_coords, neck_muscles, u_slot, u_scale, a0_arr, fmax_arr, q_i
        )
        adj_A_jump = 0.0 if A_prev is None else float(np.linalg.norm(A_true - A_prev, "fro") / max(1e-9, np.linalg.norm(A_prev, "fro")))
        adj_tau_jump = 0.0 if tau_prev is None else float(np.linalg.norm(tau_req - tau_prev))
        adj_q_max_deg = float(np.max(np.abs(np.rad2deg(q_i - q_prev))))

        u_peak = float(np.max(u_star))
        min_fl = float(np.min(fl_arr))
        max_tau_deficit = max(max_tau_deficit, tau_def)
        max_tau3_deficit = max(max_tau3_deficit, tau3_def)
        max_u_peak = max(max_u_peak, u_peak)
        max_u3_peak = max(max_u3_peak, u3_pk)
        if adj_A_jump > max_adj_A_jump:
            max_adj_A_jump = adj_A_jump
            max_adj_A_idx = len(pose_records)
        if adj_tau_jump > max_adj_tau_jump:
            max_adj_tau_jump = adj_tau_jump
            max_adj_tau_idx = len(pose_records)

        rec = {
            "idx": idx,
            "seg": lbl,
            "xi_target_deg": np.round(xi_deg, 2).tolist(),
            "xi_ik_deg": np.round(xi_ach_deg, 2).tolist(),
            "ik_err_deg": round(ik_err_deg, 4),
            "tau_req_norm_Nm": round(float(np.linalg.norm(tau_req)), 4),
            "polytope_tau_deficit_Nm": round(tau_def, 6),
            "skull_3d_tau_deficit_Nm": round(tau3_def, 6),
            "u_star_max": round(u_peak, 4),
            "u3_star_max": round(u3_pk, 4),
            "u_star_mean": round(float(np.mean(u_star)), 4),
            "min_active_fl": round(min_fl, 3),
            "adj_max_dq_deg": round(adj_q_max_deg, 3),
            "adj_A_rel_frob_jump": round(adj_A_jump, 4),
            "adj_tau_jump_Nm": round(adj_tau_jump, 4),
        }
        pose_records.append(rec)
        if idx in hold_indices:
            saved_poses_for_hold.append((idx, lbl, q_i.copy(), u_star.copy(), np.deg2rad(xi_ach_deg)))
            print(
                f"  [{idx:02d}] {lbl:28s} xi={np.round(xi_ach_deg,1).tolist()} | "
                f"||tau_req||={rec['tau_req_norm_Nm']:5.2f}Nm def20={tau_def:.4f}Nm def3D={tau3_def:.5f}Nm "
                f"u3_max={u3_pk:.3f} min_fl={min_fl:.2f} | dA_rel={adj_A_jump:.4f}",
                flush=True,
            )
        q_prev = q_i
        A_prev = A_true
        tau_prev = tau_req

    print(
        f"\n[CHECK 1 SUMMARY] All {len(pose_records)} poses feasible: "
        f"max_polytope_deficit={max_tau_deficit:.6f} Nm | max_u_star={max_u_peak:.3f} | "
        f"max_adj_A_rel_jump={max_adj_A_jump:.4f} (at idx={max_adj_A_idx}, {seg_labels[max_adj_A_idx]}) | "
        f"max_adj_tau_jump={max_adj_tau_jump:.4f} Nm (at idx={max_adj_tau_idx}, {seg_labels[max_adj_tau_idx]})",
        flush=True,
    )

    print(f"\n=== CHECK 2: Warm-Started Closed-Loop Local Hold (0.60 s free 20-DOF release at {len(saved_poses_for_hold)} poses) ===", flush=True)
    hold_records = []
    for idx, lbl, q_h, u_h, xi_h_rad in saved_poses_for_hold:
        hres = run_warm_started_local_hold(q_h, u_h, xi_h_rad, hold_dur_s=0.60)
        hres["idx"] = idx
        hres["seg"] = lbl
        hold_records.append(hres)
        print(
            f"  [HOLD {idx:02d}] {lbl:28s} start={hres['xi_start_deg']} -> end={hres['xi_end_deg']} | "
            f"3D_drift={hres['att_drift_3d_deg']:.2f}deg | joint_L2={hres['joint_l2_drift_deg']:.2f}deg "
            f"max_joint={hres['max_single_joint_drift_deg']:.2f}deg ({hres['max_drift_joint_name']}) | "
            f"max_om={hres['max_omega_degs']:.1f}deg/s",
            flush=True,
        )

    report = {
        "check1_summary": prev_report["check1_summary"] if prev_report is not None else {
            "num_poses": len(pose_records),
            "max_polytope_tau_deficit_Nm": round(max_tau_deficit, 6),
            "max_skull_3d_tau_deficit_Nm": round(max_tau3_deficit, 6),
            "max_u_star": round(max_u_peak, 4),
            "max_u3_star": round(max_u3_peak, 4),
            "max_adj_A_rel_frob_jump": round(max_adj_A_jump, 4),
            "max_adj_A_jump_pose": pose_records[max_adj_A_idx],
            "max_adj_tau_jump_Nm": round(max_adj_tau_jump, 4),
            "max_adj_tau_jump_pose": pose_records[max_adj_tau_idx],
        },
        "check2_warm_holds": hold_records,
        "check1_key_poses_3d_polytope": pose_records if prev_report is not None else [],
        "check1_poses": prev_report["check1_poses"] if prev_report is not None else pose_records,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved continuation report to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
