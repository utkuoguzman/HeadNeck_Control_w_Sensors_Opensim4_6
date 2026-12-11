#!/usr/bin/env python3
"""Quantitative multi-state evaluation of:
  (A) Proprioceptive Neck State Estimation: Constant J_0 vs Posture-Dependent Gain-Field D_kin(q) + PoE J_omega(q)
  (B) Mahony SE_2(3) Attitude & Velocity Observer across 6 distinct physiological states:
        1. Quiet upright stance (u = 0)
        2. Large voluntary 3D gaze turn (32 deg Yaw + 18 deg Pitch + 10 deg Roll, u = 0.65)
        3. Static 10 deg Trunk Roll Tilt (s_rw reweighting regime)
        4. Eyes-Open AP Linear Sled Translation (0.5 + 2.4 Hz, peak ~0.25 g)
        5. Eyes-Closed Lateral Linear Sled Translation (0.5 + 2.1 Hz, peak ~0.25 g)
        6. Earth-Vertical Chair Yaw & Trunk Pitch Rotation (0.7 + 2.1 Hz)
"""
from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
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
SEED_PATH = os.path.join(_ROOT, "logs", "seed_v2p4_clean_initial.json")
OUT_JSON = os.path.join(_ROOT, "logs", "mahony_and_proprio_jq_benchmark.json")

EYE_COORDS = (
    "r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc",
    "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc",
)
BASE_COORDS = ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz")


def _rot_to_mat(r: osim.Rotation) -> np.ndarray:
    return np.array([[float(r.get(i, j)) for j in range(3)] for i in range(3)], dtype=float)


def _eval_proprio_jq_sweep() -> list[dict]:
    """Compare Constant J_0 vs Secant Gain-Field D_kin(q) + PoE J_omega(q) across 5 multi-axis postures."""
    ensure_libraries_loaded()
    m = osim.Model(MODEL_PATH)
    m.updControllerSet().clearAndDestroy()
    s0 = m.initSystem()
    coords = [
        m.getCoordinateSet().get(i)
        for i in range(m.getCoordinateSet().getSize())
        if (not m.getCoordinateSet().get(i).get_locked())
        and (m.getCoordinateSet().get(i).getName() not in BASE_COORDS)
        and (m.getCoordinateSet().get(i).getName() not in EYE_COORDS)
    ]
    muscles = [
        m.getMuscles().get(i)
        for i in range(m.getMuscles().getSize())
        if not m.getMuscles().get(i).getName().startswith(("r_", "l_"))
    ]
    skull = m.getBodySet().get("skull")
    spine = m.getBodySet().get("spine")

    def get_R_SA(st):
        m.realizePosition(st)
        return _rot_to_mat(spine.getTransformInGround(st).R()).T @ _rot_to_mat(skull.getTransformInGround(st).R())

    R0 = get_R_SA(s0)
    q0 = np.array([c.getValue(s0) for c in coords])
    L0 = np.array([mu.getLength(s0) for mu in muscles])
    d, M = len(coords), len(muscles)

    # Measure J_m(q0) and J_omega(q0)
    Jm0 = np.zeros((d, M))
    w0 = np.zeros((d, 3))
    h = 1e-6
    for r, c in enumerate(coords):
        for mi, mu in enumerate(muscles):
            Jm0[r, mi] = mu.computeMomentArm(s0, c)
        sp, sm = osim.State(s0), osim.State(s0)
        c.setValue(sp, q0[r] + h)
        c.setValue(sm, q0[r] - h)
        w0[r] = Rot.from_matrix((get_R_SA(sm) @ R0.T).T @ (get_R_SA(sp) @ R0.T)).as_rotvec() / (2 * h)

    tik = 1e-4
    D0 = -np.linalg.solve(Jm0 @ Jm0.T + tik * np.eye(d), Jm0)

    postures = [
        ("Small Bode (±3°)",          {"yaw": 0.4,  "C1_C2_yaw": 1.8,  "pitch": 0.4, "C0_C1_pitch": 1.5,  "roll": 0.5}),
        ("Moderate Turn (20° Y, 12° P)", {"yaw": 1.4, "C1_C2_yaw": 12.0, "pitch": 1.5, "C0_C1_pitch": 4.5, "roll": 0.8}),
        ("Large Gaze (40° Y, 25° P)", {"yaw": 2.6,  "C1_C2_yaw": 25.0, "pitch": 2.8, "C0_C1_pitch": 10.0, "roll": 1.5}),
        ("3G Sled Flexion (42° P)",   {"yaw": 0.0,  "C1_C2_yaw": 0.0,  "pitch": 5.2, "C0_C1_pitch": 12.0, "roll": 0.0}),
        ("Extreme 3D (45°Y,32°P,21°R)", {"yaw": 3.0, "C1_C2_yaw": 28.0, "pitch": 3.0, "C0_C1_pitch": 14.0, "roll": 3.5}),
    ]
    qd_test = np.full(d, np.deg2rad(15.0))  # 15 deg/s per joint multi-axis motion

    rows = []
    for label, spec in postures:
        dq = np.zeros(d)
        for r, c in enumerate(coords):
            nm = c.getName()
            if nm == "C1_C2_yaw":
                dq[r] = np.deg2rad(spec["C1_C2_yaw"])
            elif nm == "C0_C1_pitch":
                dq[r] = np.deg2rad(spec["C0_C1_pitch"])
            elif "yaw" in nm:
                dq[r] = np.deg2rad(spec["yaw"])
            elif "pitch" in nm:
                dq[r] = np.deg2rad(spec["pitch"])
            elif "roll" in nm:
                dq[r] = np.deg2rad(spec["roll"])

        st = osim.State(s0)
        for r, c in enumerate(coords):
            c.setValue(st, q0[r] + dq[r])
        m.realizePosition(st)
        dL = np.array([mu.getLength(st) for mu in muscles]) - L0
        Jmq = np.zeros((d, M))
        for r, c in enumerate(coords):
            for mi, mu in enumerate(muscles):
                Jmq[r, mi] = mu.computeMomentArm(st, c)
        dL_dot = -Jmq.T @ qd_test

        # Ground-truth head-on-trunk rotvec & spatial omega
        R_true = get_R_SA(st) @ R0.T
        xi_true = Rot.from_matrix(R_true).as_rotvec()
        R_acc = np.eye(3)
        Jom_exact = np.zeros((3, d))
        for r in range(d):
            Jom_exact[:, r] = R_acc @ w0[r]
            R_acc = R_acc @ Rot.from_rotvec(w0[r] * dq[r]).as_matrix()
        om_true = Jom_exact @ qd_test

        # Method 1: Pure Constant J_0 (D0 + J_omega_0)
        q_hat_0 = D0 @ dL
        qd_hat_0 = D0 @ dL_dot
        xi_0 = w0.T @ q_hat_0
        om_0 = w0.T @ qd_hat_0

        # Method 2: Tangent D_kin(q) + Constant J_omega_0 (what C++ did BEFORE PoE + secant fix)
        Dq = -np.linalg.solve(Jmq @ Jmq.T + tik * np.eye(d), Jmq)
        q_hat_tan = Dq @ dL
        qd_hat_tan = Dq @ dL_dot
        xi_old = w0.T @ q_hat_tan
        om_old = w0.T @ qd_hat_tan

        # Method 3: Upgraded C++ Secant 0.5*(D0 + Dq) + PoE(q_hat) & J_omega(q_hat)
        D_sec = 0.5 * (D0 + Dq)
        q_hat_new = D_sec @ dL
        qd_hat_new = Dq @ dL_dot
        R_poe = np.eye(3)
        om_new = np.zeros(3)
        for r in range(d):
            om_new += (R_poe @ w0[r]) * qd_hat_new[r]
            R_poe = R_poe @ Rot.from_rotvec(w0[r] * q_hat_new[r]).as_matrix()
        xi_new = Rot.from_matrix(R_poe).as_rotvec()

        rows.append({
            "posture": label,
            "true_norm_deg": round(float(np.rad2deg(np.linalg.norm(xi_true))), 2),
            "pos_err_J0_only_deg": round(float(np.rad2deg(np.linalg.norm(xi_0 - xi_true))), 3),
            "pos_err_before_fix_deg": round(float(np.rad2deg(np.linalg.norm(xi_old - xi_true))), 3),
            "pos_err_upgraded_PoE_deg": round(float(np.rad2deg(np.linalg.norm(xi_new - xi_true))), 3),
            "vel_err_J0_only_pct": round(100.0 * float(np.linalg.norm(om_0 - om_true) / max(1e-6, np.linalg.norm(om_true))), 2),
            "vel_err_before_fix_pct": round(100.0 * float(np.linalg.norm(om_old - om_true) / max(1e-6, np.linalg.norm(om_true))), 2),
            "vel_err_upgraded_PoE_pct": round(100.0 * float(np.linalg.norm(om_new - om_true) / max(1e-6, np.linalg.norm(om_true))), 2),
        })
    return rows


def _make_spline(ts: np.ndarray, ys: np.ndarray) -> osim.SimmSpline:
    sp = osim.SimmSpline()
    for t_i, y_i in zip(ts, ys):
        sp.addPoint(float(t_i), float(y_i))
    return sp


def _eval_mahony_worker(spec: dict) -> dict:
    name = spec["name"]
    seed_params = spec["seed_params"]
    dur_s = float(spec.get("dur_s", 4.0))
    eyes_open = bool(spec.get("eyes_open", False))
    urgency = float(spec.get("urgency", 0.0))
    des_rot_rad = spec.get("des_rot_rad", (0.0, 0.0, 0.0))
    ts = np.asarray(spec["ts"], dtype=float)
    prescribed_fn = {k: _make_spline(ts, np.asarray(v, dtype=float)) for k, v in (spec.get("splines") or {}).items()}
    ensure_libraries_loaded()
    m = osim.Model(MODEL_PATH)
    ctrl = None
    for i in range(m.getControllerSet().getSize()):
        c = m.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(bool(eyes_open))
        elif "HeadNeckNeuralController" in c.getConcreteClassName():
            ctrl = c
    assert ctrl is not None

    p = dict(seed_params)
    p["enable_visual_fusion"] = bool(eyes_open)
    p["urgency"] = float(urgency)
    apply_cli_overrides_and_inspect(ctrl, to_overrides(p))
    pr = ctrl.updPropertyByName("desired_rotation_vec")
    for k in range(3):
        osim.PropertyHelper.setValueVec3(float(des_rot_rad[k]), pr, k)

    cs = m.updCoordinateSet()
    for ec in EYE_COORDS:
        if cs.contains(ec):
            cs.get(ec).setDefaultValue(0.0)
            cs.get(ec).setDefaultLocked(not eyes_open)
    zfn = osim.Constant(0.0)
    for bc in BASE_COORDS:
        c = cs.get(bc)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction((prescribed_fn or {}).get(bc, zfn))

    s = m.initSystem()
    muscles = m.updMuscles()
    for i in range(muscles.getSize()):
        mu = muscles.get(i)
        if mu.getName().startswith(("r_", "l_")):
            if not eyes_open:
                mu.setAppliesForce(s, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(mu.getPropertyByName("default_activation"))) if mu.hasProperty("default_activation") else 0.03
        mu.setActivation(s, a0)
    m.equilibrateMuscles(s)

    skull = m.getBodySet().get("skull")
    R_H0W = _rot_to_mat(skull.getTransformInGround(s).R())

    mgr = osim.Manager(m)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.setIntegratorAccuracy(1e-4)
    mgr.setIntegratorMaximumStepSize(0.001)
    mgr.initialize(s)

    att_errs_deg = []
    tilt_errs_deg = []
    vel_errs_mps = []
    true_rots_deg = []
    s_rw_vals = []

    for t_cur in np.arange(0.02, dur_s + 1e-9, 0.02):
        s = mgr.integrate(float(t_cur))
        m.realizeVelocity(s)
        m.realizeDynamics(s)
        if t_cur < 0.40:
            continue

        R_true_HW = _rot_to_mat(skull.getTransformInGround(s).R())
        q_obs = [float(ctrl.getStateVariableValue(s, f"obs_q{k}")) for k in range(4)]
        qn = math.sqrt(sum(x * x for x in q_obs))
        q_obs = [x / max(1e-9, qn) for x in q_obs]
        # SimTK::Quaternion is (w, x, y, z); scipy Rotation.from_quat takes (x, y, z, w)
        R_est_HW = Rot.from_quat([q_obs[1], q_obs[2], q_obs[3], q_obs[0]]).as_matrix()

        # Full 3D geodesic SO(3) attitude error ||log(R_true^T R_est)||
        dR = R_true_HW.T @ R_est_HW
        err_3d_deg = float(np.rad2deg(np.linalg.norm(Rot.from_matrix(dR).as_rotvec())))

        # Gravity/tilt direction error angle(R_true^T e_y, R_est^T e_y)
        up_true = R_true_HW.T @ np.array([0.0, 1.0, 0.0])
        up_est = R_est_HW.T @ np.array([0.0, 1.0, 0.0])
        tilt_err_deg = float(np.rad2deg(math.acos(np.clip(float(np.dot(up_true, up_est)), -1.0, 1.0))))

        # True excursion from neutral
        exc_deg = float(np.rad2deg(np.linalg.norm(Rot.from_matrix(R_true_HW @ R_H0W.T).as_rotvec())))

        # Linear velocity in ground vs Mahony SE_2(3) est_lin_v
        v_true = skull.getVelocityInGround(s).get(1)
        v_true_np = np.array([float(v_true.get(0)), float(v_true.get(1)), float(v_true.get(2))])
        v_est_np = np.array([
            float(ctrl.getStateVariableValue(s, "obs_vx")),
            float(ctrl.getStateVariableValue(s, "obs_vy")),
            float(ctrl.getStateVariableValue(s, "obs_vz")),
        ])

        rfn_t = float(ctrl.getStateVariableValue(s, "rfn_tilt_env"))
        rfn_l = float(ctrl.getStateVariableValue(s, "rfn_lin_env"))
        sig_t = float(p.get("rfn_tilt_sigma_rad", 0.019))
        lam_l = float(p.get("rfn_lin_acc_weight", 0.0011))
        urw = (rfn_t * rfn_t) / max(1e-12, sig_t * sig_t + lam_l * rfn_l * rfn_l)
        srw = (urw * urw) / (1.0 + urw * urw)

        att_errs_deg.append(err_3d_deg)
        tilt_errs_deg.append(tilt_err_deg)
        vel_errs_mps.append(float(np.linalg.norm(v_est_np - v_true_np)))
        true_rots_deg.append(exc_deg)
        s_rw_vals.append(srw)

    return {
        "state": name,
        "peak_head_rot_deg": round(float(np.max(true_rots_deg)), 2),
        "mahony_3d_rms_err_deg": round(float(np.sqrt(np.mean(np.square(att_errs_deg)))), 3),
        "mahony_3d_max_err_deg": round(float(np.max(att_errs_deg)), 3),
        "mahony_grav_tilt_rms_deg": round(float(np.sqrt(np.mean(np.square(tilt_errs_deg)))), 3),
        "lin_vel_rms_err_mps": round(float(np.sqrt(np.mean(np.square(vel_errs_mps)))), 4),
        "mean_s_rw": round(float(np.mean(s_rw_vals)), 3),
    }


def main() -> int:
    print("=== [1/2] Evaluating Proprioceptive J(q) vs J_0 across 5 Multi-Axis Postures ===", flush=True)
    jq_rows = _eval_proprio_jq_sweep()
    for r in jq_rows:
        print(
            f"  {r['posture']:30s} (|xi|={r['true_norm_deg']:5.1f} deg): "
            f"pos_err J0={r['pos_err_J0_only_deg']:6.3f} -> before={r['pos_err_before_fix_deg']:6.3f} -> PoE+Secant={r['pos_err_upgraded_PoE_deg']:6.3f} deg | "
            f"vel_err J0={r['vel_err_J0_only_pct']:5.2f}% -> PoE={r['vel_err_upgraded_PoE_pct']:5.2f}%",
            flush=True,
        )

    print("\n=== [2/2] Evaluating Mahony SE_2(3) Observer across 6 Physiological States ===", flush=True)
    seed_p = json.load(open(SEED_PATH, encoding="utf-8"))["params"]
    ts = np.linspace(0.0, 4.5, 901)
    env = 0.5 * (1.0 - np.cos(np.pi * np.minimum(1.0, np.maximum(0.0, ts - 0.2) / 0.6)))

    y_tilt = np.deg2rad(10.0) * env
    y_ap = env * (0.030 * np.sin(2 * np.pi * 0.55 * ts) + 0.008 * np.sin(2 * np.pi * 2.4 * ts))
    y_lat = env * (0.030 * np.sin(2 * np.pi * 0.55 * ts) + 0.008 * np.sin(2 * np.pi * 2.1 * ts))
    y_yaw = env * np.deg2rad(8.0 * np.sin(2 * np.pi * 0.7 * ts) + 3.0 * np.sin(2 * np.pi * 2.0 * ts))
    y_pit = env * np.deg2rad(5.0 * np.sin(2 * np.pi * 0.68 * ts) + 2.0 * np.sin(2 * np.pi * 2.1 * ts))

    specs = [
        {"name": "1. Quiet Upright Stance (u=0, Visual OFF)", "seed_params": seed_p, "dur_s": 3.0, "eyes_open": False, "ts": ts.tolist()},
        {
            "name": "2. Voluntary 3D Turn (32°Y+18°P+10°R, Visual OFF)",
            "seed_params": seed_p, "dur_s": 3.0, "eyes_open": False, "urgency": 0.65,
            "des_rot_rad": (float(np.deg2rad(10.0)), float(np.deg2rad(32.0)), float(np.deg2rad(18.0))),
            "ts": ts.tolist(),
        },
        {"name": "3. Static 10° Trunk Roll Tilt (Visual OFF)", "seed_params": seed_p, "dur_s": 3.5, "eyes_open": False, "ts": ts.tolist(), "splines": {"gndroll": y_tilt.tolist()}},
        {"name": "4. AP Linear Sled Translation (Visual OFF)", "seed_params": seed_p, "dur_s": 4.0, "eyes_open": False, "ts": ts.tolist(), "splines": {"spine_tx": y_ap.tolist()}},
        {"name": "5. Lateral Linear Sled Translation (Visual OFF)", "seed_params": seed_p, "dur_s": 4.0, "eyes_open": False, "ts": ts.tolist(), "splines": {"spine_tz": y_lat.tolist()}},
        {"name": "6. Combined Chair Yaw + Pitch Tilt (Visual OFF)", "seed_params": seed_p, "dur_s": 4.0, "eyes_open": False, "ts": ts.tolist(), "splines": {"gndyaw": y_yaw.tolist(), "gndpitch": y_pit.tolist()}},
    ]
    with ProcessPoolExecutor(max_workers=6) as pool:
        mah_rows = list(pool.map(_eval_mahony_worker, specs))
    for mr in mah_rows:
        print(
            f"  {mr['state']:44s} | peak={mr['peak_head_rot_deg']:5.2f}° | "
            f"3D_RMS={mr['mahony_3d_rms_err_deg']:5.3f}° (max {mr['mahony_3d_max_err_deg']:5.3f}°) | "
            f"GravTilt_RMS={mr['mahony_grav_tilt_rms_deg']:5.3f}° | v_RMS={mr['lin_vel_rms_err_mps']:6.4f} m/s | s_rw={mr['mean_s_rw']:.3f}",
            flush=True,
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"proprioceptive_jq": jq_rows, "mahony_states": mah_rows}, f, indent=2)
    print(f"\nSaved {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
