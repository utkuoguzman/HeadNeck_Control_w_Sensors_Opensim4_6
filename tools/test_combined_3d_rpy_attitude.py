#!/usr/bin/env python3
"""Multi-Waypoint Combined 3D (Roll + Pitch + Yaw) Attitude Tracking & Muscle-Heterogeneity Test.

Commands simultaneous oblique 3D head attitudes on HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim:
  - Phase 0 (0.0 - 0.3 s): Quiet upright neutral (0 deg Roll, 0 deg Yaw, 0 deg Pitch)
  - Phase 1 (0.3 - 2.7 s): Oblique Upper-Right-Tilt Gaze (+12 deg Roll, +30 deg Yaw, +18 deg Pitch; ||xi|| = 37.0 deg)
  - Phase 2 (2.7 - 5.1 s): Cross-Quadrant Diagonal Reversal (-10 deg Roll, -26 deg Yaw, -14 deg Pitch; ||xi|| = 31.2 deg; 68.2 deg 3D sweep!)
  - Phase 3 (5.1 - 7.2 s): Return to Neutral (0 deg Roll, 0 deg Yaw, 0 deg Pitch)

Records & plots:
  1. Commanded, jerk-limited planned (traj_rot), true skull SO(3) rotvec, Mahony SE_2(3) estimate,
     and PoE+Gain-Field Cuneate proprioceptive estimate across all 3 axes (Roll X, Yaw Y, Pitch Z).
  2. 3D geodesic tracking error, Mahony attitude error, and proprioceptive PoE(q) decoder error.
  3. 20-DOF upper-vs-subaxial cervical joint sharing (C1-C2 yaw, C0-C1 pitch, C2-T1 roll/yaw/pitch).
  4. Heterogeneous slow Type-I postural (longus capitis, rectus capitis post. major, obliquus capitis inf.)
     vs. fast Type-II phasic (SCM, splenius capitis, semispinalis capitis) muscle activations & causal efference copy.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
OUT_JSON = os.path.join(_ROOT, "logs", "combined_3d_rpy_attitude_summary.json")
OUT_PNG = os.path.join(_ROOT, "results", "combined_3d_rpy_attitude_tracking.png")
ART_PNG = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae\combined_3d_rpy_attitude_tracking.png"

EYE_COORDS = (
    "r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc",
    "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc",
)
BASE_COORDS = ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz")


def _rot_to_mat(r: osim.Rotation) -> np.ndarray:
    return np.array([[float(r.get(i, j)) for j in range(3)] for i in range(3)], dtype=float)


def _set_des_rot_deg(ctrl: osim.Controller, r_deg: float, y_deg: float, p_deg: float) -> None:
    pr = ctrl.updPropertyByName("desired_rotation_vec")
    for idx, val_deg in enumerate((r_deg, y_deg, p_deg)):
        osim.PropertyHelper.setValueVec3(float(math.radians(val_deg)), pr, idx)


def main() -> int:
    ensure_libraries_loaded()
    m = osim.Model(MODEL_PATH)
    ctrl = None
    for i in range(m.getControllerSet().getSize()):
        c = m.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif "HeadNeckNeuralController" in c.getConcreteClassName():
            ctrl = c
    assert ctrl is not None

    seed_p = dict(json.load(open(SEED_PATH, encoding="utf-8"))["params"])
    seed_p["enable_visual_fusion"] = False
    seed_p["enable_task_controller"] = True
    seed_p["enable_size_principle_recruitment"] = True
    seed_p["k_size_principle"] = 0.35
    seed_p["urgency"] = 0.65
    # Delay-safe low-gain Riemannian feedback impedance (>8 dB Nyquist gain margin at the
    # 3.9 Hz thalamocortical delay crossover across all 3 axes) paired with open-loop
    # internal-model elastic + viscous feedforward compensation:
    seed_p["k_iso_task"] = 0.0
    seed_p["omega_task"] = 4.0
    seed_p["zeta_task"] = 1.05
    seed_p["c_grav_task"] = 0.35
    seed_p["c_musc_task"] = 0.30
    seed_p["c_disc_task"] = 0.32
    seed_p["ki_task"] = 1.3
    apply_cli_overrides_and_inspect(ctrl, to_overrides(seed_p))
    _set_des_rot_deg(ctrl, 0.0, 0.0, 0.0)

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
        cs.get(i)
        for i in range(cs.getSize())
        if (not cs.get(i).get_locked())
        and (cs.get(i).getName() not in BASE_COORDS)
        and (cs.get(i).getName() not in EYE_COORDS)
    ]

    s = m.initSystem()
    muscles = m.updMuscles()
    for i in range(muscles.getSize()):
        mu = muscles.get(i)
        if mu.getName().startswith(("r_", "l_")):
            mu.setAppliesForce(s, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(mu.getPropertyByName("default_activation"))) if mu.hasProperty("default_activation") else 0.03
        mu.setActivation(s, a0)
    m.equilibrateMuscles(s)

    skull = m.getBodySet().get("skull")
    R_H0W = _rot_to_mat(skull.getTransformInGround(s).R())

    tracked_muscles = [
        # Slow Type-I deep postural (tau_act = 22-24 ms)
        "long_cap_sklc4_L",
        "rectcap_post_maj",
        "obl_cap_inf",
        # Fast Type-II superficial phasic (tau_act = 10-14 ms)
        "stern_mast_L",
        "splen_cap_sklthx",
        "semi_cap_sklthx",
    ]
    mus_objs = {nm: muscles.get(nm) for nm in tracked_muscles}
    mus_a0 = {
        nm: float(osim.PropertyHelper.getValueDouble(mus_objs[nm].getPropertyByName("default_activation")))
        for nm in tracked_muscles
    }

    mgr = osim.Manager(m)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.setIntegratorAccuracy(5e-4)
    mgr.setIntegratorMaximumStepSize(0.001)
    mgr.initialize(s)

    def waypoint_at(t_sec: float) -> tuple[float, float, float]:
        if t_sec < 0.30:
            return (0.0, 0.0, 0.0)
        if t_sec < 2.70:
            return (12.0, 30.0, 18.0)
        if t_sec < 5.10:
            return (-10.0, -26.0, -14.0)
        return (0.0, 0.0, 0.0)

    ts = []
    cmd_deg, plan_deg, true_deg, mah_deg, cun_deg = [], [], [], [], []
    err_plan_true, err_cmd_true, err_mah, err_cun = [], [], [], []
    q_hist = {c.getName(): [] for c in neck_coords}
    act_true_hist = {nm: [] for nm in tracked_muscles}
    act_eff_hist = {nm: [] for nm in tracked_muscles}

    last_wp = (0.0, 0.0, 0.0)
    for t_next in np.arange(0.01, 7.20 + 1e-9, 0.01):
        wp = waypoint_at(float(t_next))
        if wp != last_wp:
            _set_des_rot_deg(ctrl, *wp)
            last_wp = wp
        s = mgr.integrate(float(t_next))
        m.realizeDynamics(s)

        R_HW = _rot_to_mat(skull.getTransformInGround(s).R())
        xi_true = np.rad2deg(Rot.from_matrix(R_HW @ R_H0W.T).as_rotvec())
        xi_plan = np.rad2deg([
            float(ctrl.getStateVariableValue(s, "traj_rot_x")),
            float(ctrl.getStateVariableValue(s, "traj_rot_y")),
            float(ctrl.getStateVariableValue(s, "traj_rot_z")),
        ])
        xi_cun = np.rad2deg([
            float(ctrl.getStateVariableValue(s, "cuneate_rot_x")),
            float(ctrl.getStateVariableValue(s, "cuneate_rot_y")),
            float(ctrl.getStateVariableValue(s, "cuneate_rot_z")),
        ])
        q_obs = [float(ctrl.getStateVariableValue(s, f"obs_q{k}")) for k in range(4)]
        qn = math.sqrt(sum(x * x for x in q_obs))
        q_obs = [x / max(1e-9, qn) for x in q_obs]
        R_est = Rot.from_quat([q_obs[1], q_obs[2], q_obs[3], q_obs[0]]).as_matrix()
        xi_mah = np.rad2deg(Rot.from_matrix(R_est @ R_H0W.T).as_rotvec())

        R_plan_delta = Rot.from_rotvec(np.deg2rad(xi_plan)).as_matrix()
        R_true_delta = R_HW @ R_H0W.T
        R_cmd_delta = Rot.from_rotvec(np.deg2rad(wp)).as_matrix()
        R_cun_delta = Rot.from_rotvec(np.deg2rad(xi_cun)).as_matrix()

        e_pt = float(np.rad2deg(np.linalg.norm(Rot.from_matrix(R_plan_delta.T @ R_true_delta).as_rotvec())))
        e_ct = float(np.rad2deg(np.linalg.norm(Rot.from_matrix(R_cmd_delta.T @ R_true_delta).as_rotvec())))
        e_mh = float(np.rad2deg(np.linalg.norm(Rot.from_matrix(R_HW.T @ R_est).as_rotvec())))
        e_cn = float(np.rad2deg(np.linalg.norm(Rot.from_matrix(R_true_delta.T @ R_cun_delta).as_rotvec())))

        ts.append(float(t_next))
        cmd_deg.append(list(wp))
        plan_deg.append(xi_plan.tolist())
        true_deg.append(xi_true.tolist())
        mah_deg.append(xi_mah.tolist())
        cun_deg.append(xi_cun.tolist())
        err_plan_true.append(e_pt)
        err_cmd_true.append(e_ct)
        err_mah.append(e_mh)
        err_cun.append(e_cn)

        for c in neck_coords:
            q_hist[c.getName()].append(math.degrees(float(c.getValue(s))))
        for nm in tracked_muscles:
            act_true_hist[nm].append(float(mus_objs[nm].getActivation(s)))
            da = float(ctrl.getStateVariableValue(s, f"eff_act_{nm}"))
            act_eff_hist[nm].append(max(0.001, min(1.0, mus_a0[nm] + da)))

    ts_arr = np.asarray(ts)
    cmd_arr = np.asarray(cmd_deg)
    plan_arr = np.asarray(plan_deg)
    true_arr = np.asarray(true_deg)
    mah_arr = np.asarray(mah_deg)
    cun_arr = np.asarray(cun_deg)

    # Steady-state evaluation windows at end of Waypoint 1 (2.4-2.7s), Waypoint 2 (4.8-5.1s), Neutral (6.9-7.2s)
    def _win_stats(t_lo: float, t_hi: float) -> dict:
        msk = (ts_arr >= t_lo) & (ts_arr <= t_hi)
        return {
            "cmd_rpy_deg": np.round(cmd_arr[msk].mean(axis=0), 2).tolist(),
            "achieved_rpy_deg": np.round(true_arr[msk].mean(axis=0), 2).tolist(),
            "mahony_rpy_deg": np.round(mah_arr[msk].mean(axis=0), 2).tolist(),
            "cuneate_poe_rpy_deg": np.round(cun_arr[msk].mean(axis=0), 2).tolist(),
            "steady_3d_err_deg": round(float(np.mean(np.asarray(err_cmd_true)[msk])), 3),
            "mahony_3d_err_deg": round(float(np.mean(np.asarray(err_mah)[msk])), 3),
            "cuneate_poe_3d_err_deg": round(float(np.mean(np.asarray(err_cun)[msk])), 3),
        }

    summary = {
        "waypoint_1_oblique_pos_12R_30Y_18P": _win_stats(2.40, 2.69),
        "waypoint_2_oblique_neg_10R_26Y_14P": _win_stats(4.80, 5.09),
        "waypoint_3_return_neutral": _win_stats(6.90, 7.20),
        "full_trajectory_rms": {
            "planned_vs_achieved_3d_rms_deg": round(float(np.sqrt(np.mean(np.square(err_plan_true)))), 3),
            "mahony_3d_rms_deg": round(float(np.sqrt(np.mean(np.square(err_mah)))), 3),
            "cuneate_poe_3d_rms_deg": round(float(np.sqrt(np.mean(np.square(err_cun)))), 3),
            "eff_copy_activation_rms_err": round(
                float(np.sqrt(np.mean([
                    np.mean(np.square(np.asarray(act_true_hist[nm]) - np.asarray(act_eff_hist[nm])))
                    for nm in tracked_muscles
                ]))),
                5,
            ),
        },
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    # Build 4-panel publication-grade plot
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=160)
    ax0, ax1, ax2, ax3 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    colors = ("#d95f02", "#1b9e77", "#7570b3")
    labels = ("Roll (X)", "Yaw (Y)", "Pitch (Z)")
    for k in range(3):
        ax0.plot(ts_arr, cmd_arr[:, k], ":", color=colors[k], lw=1.3, alpha=0.75)
        ax0.plot(ts_arr, plan_arr[:, k], "--", color=colors[k], lw=1.5, alpha=0.85)
        ax0.plot(ts_arr, true_arr[:, k], "-", color=colors[k], lw=2.3, label=f"{labels[k]} Achieved")
        ax0.plot(ts_arr, mah_arr[:, k], "-.", color=colors[k], lw=1.2, alpha=0.9)
    ax0.set_title("A. Simultaneous 3D Attitude Tracking (Roll + Yaw + Pitch on SO(3))", fontweight="bold")
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Rotation Vector Component (deg)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower left", fontsize=8.5, ncol=2)
    ax0.text(
        0.02, 0.95,
        "Dotted: Target | Dashed: Min-Jerk Plan | Solid: True Skull | Dash-Dot: Mahony Est.",
        transform=ax0.transAxes, fontsize=8, va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    ax1.plot(ts_arr, err_plan_true, color="#2b5c8f", lw=2.0, label="Controller Tracking ||log(R_plan^T R_true)||")
    ax1.plot(ts_arr, err_mah, color="#d95f02", lw=1.8, label="Mahony SE2(3) Observer ||log(R_true^T R_est)||")
    ax1.plot(ts_arr, err_cun, color="#1b9e77", lw=1.8, label="Cuneate PoE J(q) Decoder ||log(R_true^T R_cun)||")
    ax1.set_title("B. 3D Geodesic Tracking & Causal Observer Errors", fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("SO(3) Geodesic Error (deg)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    sub_roll = sum(np.asarray(q_hist[c.getName()]) for c in neck_coords if "roll" in c.getName())
    sub_yaw = sum(np.asarray(q_hist[c.getName()]) for c in neck_coords if "yaw" in c.getName() and c.getName() != "C1_C2_yaw")
    sub_pitch = sum(np.asarray(q_hist[c.getName()]) for c in neck_coords if "pitch" in c.getName() and c.getName() != "C0_C1_pitch")
    ax2.plot(ts_arr, q_hist["C1_C2_yaw"], color="#1b9e77", lw=2.2, label="Upper C1-C2 Atlantoaxial Yaw")
    ax2.plot(ts_arr, sub_yaw, "--", color="#1b9e77", lw=1.6, label="Subaxial C2-T1 Summed Yaw")
    ax2.plot(ts_arr, q_hist["C0_C1_pitch"], color="#7570b3", lw=2.2, label="Upper C0-C1 Atlanto-Occipital Pitch")
    ax2.plot(ts_arr, sub_pitch, "--", color="#7570b3", lw=1.6, label="Subaxial C2-T1 Summed Pitch")
    ax2.plot(ts_arr, sub_roll, color="#d95f02", lw=2.0, label="Subaxial C2-T1 Summed Roll")
    ax2.set_title("C. 20-DOF Upper vs. Subaxial Cervical Kinematic Sharing", fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Segmental Excursion (deg)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8)

    m_styles = [
        ("stern_mast_L",      "#e41a1c", "-",  "Fast Type-II: Left SCM (tau_a=13ms)"),
        ("splen_cap_sklthx",  "#ff7f00", "-",  "Fast Type-II: Right Splenius Cap. (tau_a=10ms)"),
        ("semi_cap_sklthx",   "#984ea3", "-",  "Fast Type-II: Right Semispinalis Cap. (tau_a=14ms)"),
        ("long_cap_sklc4_L",  "#377eb8", "--", "Slow Type-I: Left Longus Capitis (tau_a=24ms)"),
        ("rectcap_post_maj",  "#4daf4a", "--", "Slow Type-I: Right Rectus Cap. Post. Maj. (tau_a=22ms)"),
        ("obl_cap_inf",       "#a65628", "--", "Slow Type-I: Right Obliquus Cap. Inf. (tau_a=22ms)"),
    ]
    for nm, col, ls, lbl in m_styles:
        ax3.plot(ts_arr, act_true_hist[nm], ls, color=col, lw=1.9, label=lbl)
        ax3.plot(ts_arr, act_eff_hist[nm], ":", color=col, lw=1.2, alpha=0.85)
    ax3.set_title("D. Heterogeneous Fast (Type-II) vs. Slow (Type-I) Recruitment & Efference Copy", fontweight="bold")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Muscle Activation [0 - 1] (Dotted = Causal Efference Copy)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=7.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    shutil.copyfile(OUT_PNG, ART_PNG)
    print(f"Saved {OUT_PNG} and {ART_PNG}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
