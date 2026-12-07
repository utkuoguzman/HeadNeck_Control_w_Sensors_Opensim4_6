#!/usr/bin/env python3
"""Full 19-Simulation Behavioral Evaluation on Finalized 20-DOF HYOID-96 Model.

Runs all 3 coordinate-free behavioral suites in parallel on persisted
`osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF.osim` (Zero-RPY, ZERO gain overrides):
  - Suite A (1 sim, 18.0 s): 10-Phase 3D Voluntary Attitude Tracking
  - Suite B (4 sims, 2.0 s): C1 Horizontal Translation Command (AP & Lateral Glide)
  - Suite C (14 sims, 0.7 s): Zheng et al. (2021) / NBDL 2g & 3g Frontal Sled Urgency Sweep

Outputs:
  - logs/kuo20dof_hyoid96_full_suites.json
  - results/kuo20dof_hyoid96_voluntary.png (+ artifact copy)
  - results/kuo20dof_hyoid96_c1_shift.png (+ artifact copy)
  - results/kuo20dof_hyoid96_sled_2g_3g.png (+ artifact copy)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import opensim as osim

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import ensure_libraries_loaded
from scripts.generate_coord_free_master_report import (
    ART_DIR,
    SHIFT_CASES,
    SLED_GS,
    SLED_URGENCIES,
    VOL_PHASES,
    _compute_overshoot,
    _compute_t95,
)
from scripts.run_kuo20dof_hyoid72_bode import BASE_COORDS, EYE_COORDS, _mat33_np, _so3_log_vec
from scripts.run_zheng_2g_3g_urgency_sweep import (
    SCM_NAMES,
    SPLEN_CAP_NAMES,
    T_SETTLE,
    T_TOTAL,
    build_sled_spline,
    eval_haversine_sled_kinematics,
)
from unit_tests.common import read_out_double, read_out_vec3, set_ctrl_vec3

KUO20_MODEL_PATH = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF.osim")
CTRL_PATH = "/controllerset/VCR_CCR_Controller"
RES_DIR = os.path.join(_ROOT, "results")
LOGS_DIR = os.path.join(_ROOT, "logs")

LOWER_PITCH_COORDS = (
    "C7_T1_pitch", "C6_C7_pitch", "C5_C6_pitch",
    "C4_C5_pitch", "C3_C4_pitch", "C2_C3_pitch",
)
LOWER_ROLL_COORDS = (
    "C7_T1_roll", "C6_C7_roll", "C5_C6_roll",
    "C4_C5_roll", "C3_C4_roll", "C2_C3_roll",
)
LOWER_YAW_COORDS = (
    "C7_T1_yaw", "C6_C7_yaw", "C5_C6_yaw",
    "C4_C5_yaw", "C3_C4_yaw", "C2_C3_yaw",
)


def init_kuo20_model(
    urgency: float = 0.0,
    w_translation: float = 0.0,
    desired_rot_vec=(0.0, 0.0, 0.0),
    desired_trans_vec=(0.0, 0.0, 0.0),
    prescribed_coords: Optional[Dict[str, Any]] = None,
    ctrl_overrides: Optional[Dict[str, float]] = None,
    model_path: Optional[str] = None,
):
    """Initialize 20-DOF HYOID-96 model with optional champion overrides."""
    ensure_libraries_loaded()
    active_model_path = model_path or os.environ.get("KUO20_MODEL_PATH") or KUO20_MODEL_PATH
    model = osim.Model(active_model_path)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        ctrl = model.updControllerSet().get(i)
        if ctrl.getConcreteClassName() == "FixationController":
            ctrl.set_enabled(False)
        elif "HeadNeckNeuralController" in ctrl.getConcreteClassName():
            controller = ctrl
    if controller is None:
        raise RuntimeError("HeadNeckNeuralController not found in Kuo20DOF model")

    if ctrl_overrides:
        from scripts.generate_standard_plot import apply_cli_overrides_and_inspect
        pairs = []
        for k, v in ctrl_overrides.items():
            if not controller.hasProperty(k):
                continue
            if isinstance(v, bool):
                pairs.append((k, "true" if v else "false"))
            elif isinstance(v, int):
                pairs.append((k, str(v)))
            else:
                pairs.append((k, f"{float(v):.15g}"))
        if pairs:
            apply_cli_overrides_and_inspect(controller, pairs)

    osim.PropertyHelper.setValueDouble(float(urgency), controller.updPropertyByName("urgency"))
    osim.PropertyHelper.setValueDouble(float(w_translation), controller.updPropertyByName("w_translation"))
    set_ctrl_vec3(controller, "desired_rotation_vec", desired_rot_vec)
    set_ctrl_vec3(controller, "desired_translation_vec", desired_trans_vec)

    for eye_c in EYE_COORDS:
        if model.getCoordinateSet().contains(eye_c):
            c = model.updCoordinateSet().get(eye_c)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)

    zero_func = osim.Constant(0.0)
    for cname in BASE_COORDS:
        c = model.updCoordinateSet().get(cname)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(
            prescribed_coords[cname] if (prescribed_coords and cname in prescribed_coords) else zero_func
        )

    skip = BASE_COORDS | EYE_COORDS
    neck_coords = []
    cs = model.updCoordinateSet()
    for ci in range(cs.getSize()):
        c = cs.get(ci)
        if c.getName() not in skip:
            c.set_locked(False)
            c.setDefaultLocked(False)
            c.setDefaultIsPrescribed(False)
            neck_coords.append(c)

    fus_on = controller.getPropertyByName("enable_fusimotor").toString().strip().lower() == "true"
    k_gdyn = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn")), 0.0), 1.0) if fus_on else 0.0
    k_gstat = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat")), 0.0), 1.0) if fus_on else 0.0

    state = model.initSystem()
    for c in neck_coords:
        c.setIsPrescribed(state, False)
    if prescribed_coords:
        for cname in prescribed_coords:
            model.updCoordinateSet().get(cname).setSpeedValue(state, 0.0)

    model.realizePosition(state)
    skull = model.getBodySet().get("skull")
    spine = model.getBodySet().get("spine")
    R_sp0 = _mat33_np(spine.getTransformInGround(state).R())
    R_sk0 = _mat33_np(skull.getTransformInGround(state).R())
    R_ts0 = R_sp0.T @ R_sk0

    q0 = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"{CTRL_PATH}/obs_q{idx}", q0.get(idx))

    for sv in (
        "rot_err_int_x",
        "rot_err_int_y",
        "rot_err_int_z",
        "vol_filt_pos_x",
        "vol_filt_pos_y",
        "vol_filt_pos_z",
    ):
        model.setStateVariableValue(state, f"{CTRL_PATH}/{sv}", 0.0)

    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        name = m.getName()
        if name.startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation"))) if m.hasProperty("default_activation") else 0.030
        m.setActivation(state, a0)
        gd0 = 100.0 * k_gdyn * (0.25 + 0.75 * a0)
        gs0 = 100.0 * k_gstat * a0
        fdyn0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fstat0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        m.setStateVariableValue(state, "spindle/dynamic_activation", fdyn0)
        m.setStateVariableValue(state, "spindle/static_activation", fstat0)
        model.setStateVariableValue(state, f"{CTRL_PATH}/sp_fdyn_{name}", fdyn0)
        model.setStateVariableValue(state, f"{CTRL_PATH}/sp_fstat_{name}", fstat0)

    model.equilibrateMuscles(state)
    manager = osim.Manager(model)
    manager.setWriteToStorage(False)
    manager.setPerformAnalyses(False)
    manager.setIntegratorMethod(5)  # SemiExplicitEuler2
    manager.setIntegratorAccuracy(1e-4)
    manager.setIntegratorMinimumStepSize(1e-4)
    manager.setIntegratorMaximumStepSize(0.001)
    state.setTime(0.0)
    manager.initialize(state)
    return model, controller, state, manager, R_ts0


def _read_attitude_and_vel_deg(model, state, skull, spine, R_ts0):
    R_sp = _mat33_np(spine.getTransformInGround(state).R())
    R_sk = _mat33_np(skull.getTransformInGround(state).R())
    w_vec = _so3_log_vec((R_sp.T @ R_sk) @ R_ts0.T)
    r_deg = math.degrees(float(w_vec[0]))
    y_deg = math.degrees(float(w_vec[1]))
    p_deg = math.degrees(float(w_vec[2]))

    w_sk = skull.getVelocityInGround(state).get(0)
    w_sp = spine.getVelocityInGround(state).get(0)
    dw = np.array([
        float(w_sk.get(0) - w_sp.get(0)),
        float(w_sk.get(1) - w_sp.get(1)),
        float(w_sk.get(2) - w_sp.get(2)),
    ], dtype=float)
    w_rel = R_sp.T @ dw
    vr = math.degrees(float(w_rel[0]))
    vy = math.degrees(float(w_rel[1]))
    vp = math.degrees(float(w_rel[2]))
    return p_deg, r_deg, y_deg, vp, vr, vy


def _maybe_make_streamer(spec: dict, model, controller, default_name: str):
    if not spec.get("live_view"):
        return None
    from scripts.live_sim_viewer import LiveSimStreamer
    return LiveSimStreamer(
        model,
        controller,
        run_name=spec.get("live_run_name") or default_name,
        model_path=spec.get("model_path"),
        port=int(spec.get("live_port", 8765)),
    )


def run_voluntary_worker(spec: dict) -> dict:
    t0 = time.time()
    model, controller, state, manager, R_ts0 = init_kuo20_model(
        urgency=0.0, w_translation=0.0,
        desired_rot_vec=(0.0, 0.0, 0.0), desired_trans_vec=(0.0, 0.0, 0.0),
        ctrl_overrides=spec.get("ctrl_overrides"),
        model_path=spec.get("model_path"),
    )
    streamer = _maybe_make_streamer(spec, model, controller, "voluntary")
    if streamer is not None:
        streamer.push(state, force=True)
    skull = model.getBodySet().get("skull")
    spine = model.getBodySet().get("spine")
    cs = model.getCoordinateSet()
    c_c0c1_p = cs.get("C0_C1_pitch")
    c_c1c2_y = cs.get("C1_C2_yaw")
    low_p_coords = [cs.get(cn) for cn in LOWER_PITCH_COORDS]
    low_r_coords = [cs.get(cn) for cn in LOWER_ROLL_COORDS]
    low_y_coords = [cs.get(cn) for cn in LOWER_YAW_COORDS]
    muscles = model.getMuscles()
    n_mus = muscles.getSize()
    p_urg = controller.updPropertyByName("urgency")

    dt, duration = 0.01, 18.0
    t_now, curr_id = 0.0, -1
    tr = {
        "t": [], "phase": [],
        "pitch": [], "roll": [], "yaw": [],
        "ref_pitch": [], "ref_roll": [], "ref_yaw": [],
        "vp": [], "vr": [], "vy": [],
        "ref_vp": [], "ref_vr": [], "ref_vy": [],
        "p_up": [], "p_low": [], "r_up": [], "r_low": [], "y_up": [], "y_low": [],
        "max_act": [],
    }
    aborted = False
    abort_reason = ""
    while t_now < duration - 1e-9:
        for ph in VOL_PHASES:
            if ph["t_start"] - 1e-9 <= t_now < ph["t_end"] - 1e-9:
                if ph["id"] != curr_id:
                    curr_id = ph["id"]
                    osim.PropertyHelper.setValueDouble(float(ph["urgency"]), p_urg)
                    set_ctrl_vec3(
                        controller,
                        "desired_rotation_vec",
                        (math.radians(ph["roll_deg"]), math.radians(ph["yaw_deg"]), math.radians(ph["pitch_deg"])),
                    )
                break
        t_next = min(t_now + dt, duration)
        try:
            state = manager.integrate(t_next)
            model.realizeVelocity(state)
        except Exception as e:
            aborted = True
            abort_reason = f"Aborted at t={t_next:.3f}s (phase {curr_id}): {str(e).splitlines()[0]}"
            break
        t_now = t_next
        if streamer is not None:
            streamer.push(state)

        p_deg, r_deg, y_deg, vp, vr, vy = _read_attitude_and_vel_deg(model, state, skull, spine, R_ts0)
        rx = math.degrees(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_rot_x"))
        ry = math.degrees(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_rot_y"))
        rz = math.degrees(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_rot_z"))
        rvx = math.degrees(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_vel_x"))
        rvy = math.degrees(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_vel_y"))
        rvz = math.degrees(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_vel_z"))

        p_up = math.degrees(float(c_c0c1_p.getValue(state)))
        p_low = sum(math.degrees(float(c.getValue(state))) for c in low_p_coords)
        r_up = 0.0
        r_low = sum(math.degrees(float(c.getValue(state))) for c in low_r_coords)
        y_up = math.degrees(float(c_c1c2_y.getValue(state)))
        y_low = sum(math.degrees(float(c.getValue(state))) for c in low_y_coords)

        m_act = 0.0
        for mi in range(n_mus):
            m = muscles.get(mi)
            mn = m.getName()
            if mn.startswith(("r_", "l_")):
                continue
            a = float(m.getActivation(state))
            if a > m_act:
                m_act = a

        tr["t"].append(t_now); tr["phase"].append(curr_id)
        tr["pitch"].append(p_deg); tr["roll"].append(r_deg); tr["yaw"].append(y_deg)
        tr["ref_pitch"].append(rz); tr["ref_roll"].append(rx); tr["ref_yaw"].append(ry)
        tr["vp"].append(vp); tr["vr"].append(vr); tr["vy"].append(vy)
        tr["ref_vp"].append(rvz); tr["ref_vr"].append(rvx); tr["ref_vy"].append(rvy)
        tr["p_up"].append(p_up); tr["p_low"].append(p_low)
        tr["r_up"].append(r_up); tr["r_low"].append(r_low)
        tr["y_up"].append(y_up); tr["y_low"].append(y_low)
        tr["max_act"].append(m_act)

    if streamer is not None:
        streamer.push(state, force=True)
        streamer.close()

    t_np = np.array(tr["t"])
    summaries = []
    prev_end = {"pitch": 0.0, "roll": 0.0, "yaw": 0.0}
    for ph in VOL_PHASES:
        mask = (t_np >= ph["t_start"]) & (t_np <= ph["t_end"])
        if not np.any(mask):
            continue
        t_ph = t_np[mask]
        idx_mask = np.where(mask)[0]
        n_tail = max(1, min(25, len(idx_mask)))
        idx_tail = idx_mask[-n_tail:]
        ss = {ax: round(float(np.mean(np.array(tr[ax])[idx_tail])), 2) for ax in ("pitch", "roll", "yaw")}
        ax = ph["axis"]
        if ax:
            vals = np.array(tr[ax])[mask]
            vels = np.array(tr[{"pitch": "vp", "roll": "vr", "yaw": "vy"}[ax]])[mask]
            tgt = float(ph[f"{ax}_deg"])
            ovs_deg, ovs_pct = _compute_overshoot(vals, tgt, prev_end[ax])
            t95 = _compute_t95(t_ph, vals, ph["t_start"], tgt, prev_end[ax])
            pk_vel = round(float(np.max(np.abs(vels))), 1)
            xt = max(
                abs(float(np.max(np.abs(np.array(tr[other])[mask]))))
                for other in ("pitch", "roll", "yaw") if other != ax
            )
            row = {
                "id": ph["id"], "name": ph["name"], "axis": ax,
                "target_deg": tgt, "ss_deg": ss[ax],
                "ss_err_deg": round(abs(ss[ax] - tgt), 2),
                "ovs_deg": ovs_deg, "ovs_pct": ovs_pct,
                "t95_s": t95, "peak_vel_dps": pk_vel,
                "max_xtalk_deg": round(xt, 2),
                "max_act": round(float(np.max(np.array(tr["max_act"])[mask])), 3),
            }
        else:
            row = {
                "id": ph["id"], "name": ph["name"], "axis": "none",
                "target_deg": 0.0, "ss_deg": ss["pitch"],
                "ss_err_deg": round(max(abs(ss[k]) for k in ss), 3),
                "ovs_deg": 0.0, "ovs_pct": 0.0, "t95_s": 0.0,
                "peak_vel_dps": round(float(np.max(np.abs(tr["vp"]))), 2),
                "max_xtalk_deg": 0.0,
                "max_act": round(float(np.max(np.array(tr["max_act"])[mask])), 3),
            }
        summaries.append(row)
        prev_end = ss

    return {
        "kind": "voluntary",
        "aborted": aborted,
        "abort_reason": abort_reason,
        "wall_s": round(time.time() - t0, 2),
        "trace": tr,
        "phase_summaries": summaries,
    }


def run_shift_worker(spec: dict) -> dict:
    t0 = time.time()
    model, controller, state, manager, R_ts0 = init_kuo20_model(
        urgency=0.0, w_translation=1.0,
        desired_rot_vec=(0.0, 0.0, 0.0), desired_trans_vec=(0.0, 0.0, 0.0),
        ctrl_overrides=spec.get("ctrl_overrides"),
        model_path=spec.get("model_path"),
    )
    streamer = _maybe_make_streamer(spec, model, controller, spec.get("id", "shift"))
    if streamer is not None:
        streamer.push(state, force=True)
    c1 = model.getBodySet().get("cerv1")
    sp = model.getBodySet().get("spine")
    sk = model.getBodySet().get("skull")
    cs = model.getCoordinateSet()
    c_c0c1_p = cs.get("C0_C1_pitch")
    low_p_coords = [cs.get(cn) for cn in LOWER_PITCH_COORDS]
    low_r_coords = [cs.get(cn) for cn in LOWER_ROLL_COORDS]
    c_c6_r = cs.get("C5_C6_roll")
    c_c2_r = cs.get("C2_C3_roll")

    model.realizePosition(state)
    p0, s0 = c1.getTransformInGround(state).p(), sp.getTransformInGround(state).p()
    dx0, dz0 = float(p0.get(0) - s0.get(0)), float(p0.get(2) - s0.get(2))
    p_urg = controller.updPropertyByName("urgency")

    dt, duration = 0.005, 2.00
    t_now, stepped = 0.0, False
    tr = {
        "t": [], "ap_cm": [], "lat_cm": [],
        "ref_ap_cm": [], "ref_lat_cm": [],
        "cun_ap_cm": [], "cun_lat_cm": [],
        "pitch": [], "roll": [], "yaw": [],
        "p_up": [], "p_low": [], "r_low": [], "r_upper_c23": [], "r_lower_c56": [],
    }
    aborted = False
    abort_reason = ""
    while t_now < duration - 1e-9:
        if not stepped and t_now >= 0.15 - 1e-9:
            set_ctrl_vec3(controller, "desired_translation_vec", spec["tgt_m"])
            osim.PropertyHelper.setValueDouble(0.55, p_urg)
            stepped = True
        t_next = min(t_now + dt, duration)
        try:
            state = manager.integrate(t_next)
            model.realizeVelocity(state)
        except Exception as e:
            aborted = True
            abort_reason = str(e).splitlines()[0]
            break
        t_now = t_next
        if streamer is not None:
            streamer.push(state)

        pc, ps = c1.getTransformInGround(state).p(), sp.getTransformInGround(state).p()
        ap_cm = 100.0 * (float(pc.get(0) - ps.get(0)) - dx0)
        lat_cm = 100.0 * (float(pc.get(2) - ps.get(2)) - dz0)
        ref_ap = 100.0 * float(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_pos_x"))
        ref_lat = 100.0 * float(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_pos_z"))
        cun = read_out_vec3(controller, "cuneate_shift_vec", state)
        p_deg, r_deg, y_deg, _, _, _ = _read_attitude_and_vel_deg(model, state, sk, sp, R_ts0)
        p_up = math.degrees(float(c_c0c1_p.getValue(state)))
        p_low = sum(math.degrees(float(c.getValue(state))) for c in low_p_coords)
        r_low = sum(math.degrees(float(c.getValue(state))) for c in low_r_coords)

        tr["t"].append(t_now)
        tr["ap_cm"].append(ap_cm); tr["lat_cm"].append(lat_cm)
        tr["ref_ap_cm"].append(ref_ap); tr["ref_lat_cm"].append(ref_lat)
        tr["cun_ap_cm"].append(100.0 * cun[0]); tr["cun_lat_cm"].append(100.0 * cun[2])
        tr["pitch"].append(p_deg); tr["roll"].append(r_deg); tr["yaw"].append(y_deg)
        tr["p_up"].append(p_up); tr["p_low"].append(p_low); tr["r_low"].append(r_low)
        tr["r_upper_c23"].append(math.degrees(float(c_c2_r.getValue(state))))
        tr["r_lower_c56"].append(math.degrees(float(c_c6_r.getValue(state))))

    if streamer is not None:
        streamer.push(state, force=True)
        streamer.close()

    return {
        "kind": "shift",
        "spec": spec,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "wall_s": round(time.time() - t0, 2),
        "trace": tr,
        "summary": {
            "id": spec["id"],
            "label": spec["label"],
            "axis": spec["axis"],
            "target_cm": spec["tgt_cm"],
            "final_ap_cm": round(float(tr["ap_cm"][-1]), 3),
            "final_lat_cm": round(float(tr["lat_cm"][-1]), 3),
            "final_cun_ap_cm": round(float(tr["cun_ap_cm"][-1]), 3),
            "final_cun_lat_cm": round(float(tr["cun_lat_cm"][-1]), 3),
            "max_abs_pitch_deg": round(float(np.max(np.abs(tr["pitch"]))), 2),
            "max_abs_roll_deg": round(float(np.max(np.abs(tr["roll"]))), 2),
            "max_abs_yaw_deg": round(float(np.max(np.abs(tr["yaw"]))), 2),
            "final_p_up_deg": round(float(tr["p_up"][-1]), 2),
            "final_p_low_deg": round(float(tr["p_low"][-1]), 2),
            "final_r_low_deg": round(float(tr["r_low"][-1]), 2),
        },
    }


def run_sled_worker(spec: dict) -> dict:
    t0 = time.time()
    g_level = float(spec["g_level"])
    urgency = float(spec["urgency"])
    sp_sled = build_sled_spline(g_level, sign_x=-1.0)
    model, controller, state, manager, R_ts0 = init_kuo20_model(
        urgency=urgency, w_translation=0.0,
        desired_rot_vec=(0.0, 0.0, 0.0), desired_trans_vec=(0.0, 0.0, 0.0),
        prescribed_coords={"spine_tx": sp_sled},
        ctrl_overrides=spec.get("ctrl_overrides"),
        model_path=spec.get("model_path"),
    )
    streamer = _maybe_make_streamer(spec, model, controller, f"sled_{int(g_level)}g_u{int(round(urgency*10))}")
    if streamer is not None:
        streamer.push(state, force=True)
    skull = model.getBodySet().get("skull")
    spine = model.getBodySet().get("spine")
    cs = model.getCoordinateSet()
    c_c0c1_p = cs.get("C0_C1_pitch")
    low_p_coords = [cs.get(cn) for cn in LOWER_PITCH_COORDS]
    muscles = model.getMuscles()
    splen_mus = [muscles.get(n) for n in SPLEN_CAP_NAMES]
    scm_mus = [muscles.get(n) for n in SCM_NAMES]

    dt = 0.004
    t_now = 0.0
    tr = {
        "t_ms": [], "sled_g": [], "flex_deg": [], "p_up_flex": [], "p_low_flex": [],
        "splen_act": [], "scm_act": [], "w_oto_rw": [],
        "vcr_z": [], "ccr_z": [], "vol_z": [],
    }
    aborted = False
    abort_reason = ""
    while t_now < T_TOTAL - 1e-9:
        t_next = min(t_now + dt, T_TOTAL)
        try:
            state = manager.integrate(t_next)
            model.realizeDynamics(state)
        except Exception as e:
            aborted = True
            abort_reason = str(e).splitlines()[0]
            break
        t_now = t_next
        if streamer is not None:
            streamer.push(state)
        a_sled, _, _ = eval_haversine_sled_kinematics(t_now, g_level, sign_x=-1.0)
        p_deg, _, _, _, _, _ = _read_attitude_and_vel_deg(model, state, skull, spine, R_ts0)
        p_up = math.degrees(float(c_c0c1_p.getValue(state)))
        p_low = sum(math.degrees(float(c.getValue(state))) for c in low_p_coords)
        splen = float(np.mean([m.getActivation(state) for m in splen_mus]))
        scm = float(np.mean([m.getActivation(state) for m in scm_mus]))
        w_rw = read_out_double(controller, "dbg_w_oto_rw", state)
        vcr = read_out_vec3(controller, "dbg_vcr_torque", state)
        ccr = read_out_vec3(controller, "dbg_ccr_torque", state)
        vol = read_out_vec3(controller, "dbg_vol_torque", state)

        tr["t_ms"].append((t_now - T_SETTLE) * 1000.0)
        tr["sled_g"].append(abs(a_sled) / 9.81)
        tr["flex_deg"].append(-p_deg)
        tr["p_up_flex"].append(-p_up)
        tr["p_low_flex"].append(-p_low)
        tr["splen_act"].append(splen)
        tr["scm_act"].append(scm)
        tr["w_oto_rw"].append(w_rw)
        tr["vcr_z"].append(float(vcr[2]))
        tr["ccr_z"].append(float(ccr[2]))
        tr["vol_z"].append(float(vol[2]))

    t_ms = np.array(tr["t_ms"])
    flex = np.array(tr["flex_deg"])
    imp_mask = t_ms >= 0.0
    if streamer is not None:
        streamer.push(state, force=True)
        streamer.close()
    pk_idx = int(np.argmax(flex[imp_mask])) if np.any(imp_mask) else 0
    t_peak_ms = float(t_ms[imp_mask][pk_idx]) if np.any(imp_mask) else 0.0
    return {
        "kind": "sled",
        "g_level": g_level,
        "urgency": urgency,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "wall_s": round(time.time() - t0, 2),
        "trace": tr,
        "summary": {
            "g_level": g_level,
            "urgency": urgency,
            "peak_flex_deg": round(float(np.max(flex[imp_mask])), 2) if np.any(imp_mask) else 0.0,
            "t_peak_ms": round(t_peak_ms, 1),
            "end_flex_deg": round(float(flex[-1]), 2) if len(flex) else 0.0,
            "peak_splen_act": round(float(np.max(np.array(tr["splen_act"])[imp_mask])), 3) if np.any(imp_mask) else 0.0,
            "peak_scm_act": round(float(np.max(np.array(tr["scm_act"])[imp_mask])), 3) if np.any(imp_mask) else 0.0,
            "min_w_oto_rw": round(float(np.min(np.array(tr["w_oto_rw"])[imp_mask])), 4) if np.any(imp_mask) else 1.0,
            "max_abs_vol_torque_nm": round(float(np.max(np.abs(np.array(tr["vol_z"])[imp_mask]))), 6) if np.any(imp_mask) else 0.0,
        },
    }


def _dispatch_worker(job: dict) -> dict:
    kind = job["kind"]
    if kind == "voluntary":
        return run_voluntary_worker(job)
    if kind == "shift":
        return run_shift_worker(job["spec"])
    if kind == "sled":
        return run_sled_worker(job)
    raise ValueError(f"Unknown job kind: {kind}")


def _save_fig(fig, fname: str) -> str:
    os.makedirs(ART_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    p_art = os.path.join(ART_DIR, fname)
    p_res = os.path.join(RES_DIR, fname)
    fig.savefig(p_res, dpi=180, bbox_inches="tight")
    shutil.copyfile(p_res, p_art)
    plt.close(fig)
    print(f"[OK] Saved plot: {p_res} (+ {p_art})", flush=True)
    return p_res


def plot_voluntary_suite(vol_res: dict, suffix: str = "") -> str:
    tr = vol_res["trace"]
    t = np.array(tr["t"])
    fig = plt.figure(figsize=(15.5, 11.8), constrained_layout=True)
    gs = fig.add_gridspec(4, 3, height_ratios=[1.05, 1.0, 1.0, 1.15])
    fig.suptitle(
        "20-DOF HYOID-96 Persisted Model (Zero-RPY, Zero Overrides) — 18.0 s Voluntary 3D Attitude Tracking\n"
        "96 Cervical Muscles, 79 Kuo Ligaments (12 AF Discs), 8 Viscous Bushings, All 19 Subsystems Active",
        fontsize=12.0, fontweight="bold",
    )
    axis_meta = [
        ("Pitch (Z-Axis)", "pitch", "ref_pitch", "vp", "ref_vp", "p_up", "p_low", "#0f766e"),
        ("Roll (X-Axis)",  "roll",  "ref_roll",  "vr", "ref_vr", "r_up", "r_low", "#2563eb"),
        ("Yaw (Y-Axis)",   "yaw",   "ref_yaw",   "vy", "ref_vy", "y_up", "y_low", "#9333ea"),
    ]
    bnds = [ph["t_start"] for ph in VOL_PHASES[1:]]
    for col, (title, ak, rk, vk, rvk, u1, u2, color) in enumerate(axis_meta):
        ax0 = fig.add_subplot(gs[0, col])
        ax0.plot(t, tr[rk], "--", color="#64748b", lw=1.4, label="SE(3) 3rd-Order Ref (traj_rot)")
        ax0.plot(t, tr[ak], "-", color=color, lw=2.0, label="Actual Skull SO(3) [deg]")
        for b in bnds:
            ax0.axvline(b, color="#cbd5e1", lw=0.7, ls=":")
        ax0.set_title(f"{title} — Attitude Tracking", fontsize=10.5, fontweight="bold")
        ax0.set_ylabel("Angle [deg]"); ax0.grid(alpha=0.25); ax0.legend(fontsize=7.5, loc="upper right")

        ax1 = fig.add_subplot(gs[1, col], sharex=ax0)
        ax1.plot(t, tr[rvk], "--", color="#64748b", lw=1.2, label="Planner Vel (traj_vel)")
        ax1.plot(t, tr[vk], "-", color=color, lw=1.5, label="Skull Vel [deg/s]")
        for b in bnds:
            ax1.axvline(b, color="#cbd5e1", lw=0.7, ls=":")
        ax1.set_title(f"{title} — Angular Velocity", fontsize=10.5, fontweight="bold")
        ax1.set_ylabel("Vel [deg/s]"); ax1.grid(alpha=0.25); ax1.legend(fontsize=7.5, loc="upper right")

        ax2 = fig.add_subplot(gs[2, col], sharex=ax0)
        ax2.plot(t, tr[u1], "-", color="#ea580c", lw=1.5, label=f"Upper ({u1})")
        ax2.plot(t, tr[u2], "-", color="#0284c7", lw=1.5, label=f"Lower C2-T1 ({u2})")
        for b in bnds:
            ax2.axvline(b, color="#cbd5e1", lw=0.7, ls=":")
        ax2.set_title(f"{title} — Upper vs Lower Cervical Share", fontsize=10.5, fontweight="bold")
        ax2.set_ylabel("Joint [deg]"); ax2.set_xlabel("Time [s]"); ax2.grid(alpha=0.25)
        ax2.legend(fontsize=7.5, loc="upper right")

    ax_act = fig.add_subplot(gs[3, 0])
    ax_act.plot(t, tr["max_act"], color="#be123c", lw=1.6, label="Max 96-Muscle Activation")
    ax_act.set_title("Peak Neuromuscular Activation", fontsize=10.5, fontweight="bold")
    ax_act.set_ylabel("Activation [0..1]"); ax_act.set_xlabel("Time [s]"); ax_act.set_ylim(0, 1.05)
    ax_act.grid(alpha=0.25); ax_act.legend(fontsize=8)

    ax_tbl = fig.add_subplot(gs[3, 1:])
    ax_tbl.axis("off")
    cols = ["Phase", "Target", "Steady-State", "|Err|", "Overshoot", "T95 [s]", "Peak Vel", "Max XTalk"]
    cell_rows = []
    for r in vol_res["phase_summaries"]:
        cell_rows.append([
            r["name"],
            f"{r['target_deg']:+.0f}°",
            f"{r['ss_deg']:+.2f}°",
            f"{r['ss_err_deg']:.2f}°",
            f"{r['ovs_deg']:.2f}° ({r['ovs_pct']:.1f}%)",
            f"{r['t95_s']:.2f}" if r["t95_s"] is not None else ">ph",
            f"{r['peak_vel_dps']:.0f} °/s",
            f"{r['max_xtalk_deg']:.2f}°",
        ])
    tbl = ax_tbl.table(cellText=cell_rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1.0, 1.25)
    for (ri, _ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor("#0f766e"); cell.set_text_props(color="white", fontweight="bold")
        elif ri % 2 == 1:
            cell.set_facecolor("#f8fafc")

    fname = f"kuo20dof_hyoid96_voluntary{suffix}.png"
    _save_fig(fig, fname)
    return fname


def plot_shift_suite(shift_results: list, suffix: str = "") -> str:
    by_id = {r["spec"]["id"]: r for r in shift_results}
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), constrained_layout=True)
    fig.suptitle(
        "20-DOF HYOID-96 Persisted Model — C1 Horizontal Translation Command (w_translation=1.0, u=0.55)\n"
        "Khatib Nullspace Projector: S-Curve Protraction/Retraction & Lateral Glide Keeping Skull Level",
        fontsize=12.0, fontweight="bold",
    )

    ax = axes[0, 0]
    for cid, c_act, c_ref, lbl in [
        ("AP_Protraction_+2.0cm", "#0f766e", "#14b8a6", "+2.0 cm Protraction"),
        ("AP_Retraction_-1.5cm",  "#b91c1c", "#f87171", "-1.5 cm Retraction (Chin Tuck)"),
    ]:
        tr = by_id[cid]["trace"]
        ax.plot(tr["t"], tr["ap_cm"], "-", color=c_act, lw=2.2, label=f"{lbl} (True C1)")
        ax.plot(tr["t"], tr["ref_ap_cm"], "--", color=c_ref, lw=1.4, label=f"{lbl} (Planner)")
        ax.plot(tr["t"], tr["cun_ap_cm"], ":", color="#334155", lw=1.2)
    ax.axvline(0.15, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("A. Sagittal C1 AP Protraction & Retraction (+ dotted Cuneate)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("C1 AP Shift wrt Spine [cm]"); ax.set_xlabel("Time [s]")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[0, 1]
    for cid, c_act, c_ref, lbl in [
        ("Lat_Right_+0.6cm", "#1d4ed8", "#60a5fa", "+0.6 cm Right Glide"),
        ("Lat_Left_-0.6cm",  "#7e22ce", "#c084fc", "-0.6 cm Left Glide"),
    ]:
        tr = by_id[cid]["trace"]
        ax.plot(tr["t"], tr["lat_cm"], "-", color=c_act, lw=2.2, label=f"{lbl} (True C1)")
        ax.plot(tr["t"], tr["ref_lat_cm"], "--", color=c_ref, lw=1.4, label=f"{lbl} (Planner)")
        ax.plot(tr["t"], tr["cun_lat_cm"], ":", color="#334155", lw=1.2)
    ax.axvline(0.15, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("B. Coronal C1 Left & Right Lateral Glide (+ dotted Cuneate)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("C1 Lateral Shift wrt Spine [cm]"); ax.set_xlabel("Time [s]")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[1, 0]
    tr_p = by_id["AP_Protraction_+2.0cm"]["trace"]
    tr_r = by_id["AP_Retraction_-1.5cm"]["trace"]
    tr_l = by_id["Lat_Right_+0.6cm"]["trace"]
    ax.plot(tr_p["t"], tr_p["p_up"], "-", color="#0f766e", lw=2.0, label="Protraction C0-C1 Pitch")
    ax.plot(tr_p["t"], tr_p["p_low"], "--", color="#0f766e", lw=1.8, label="Protraction C2-T1 Pitch")
    ax.plot(tr_r["t"], tr_r["p_up"], "-", color="#b91c1c", lw=2.0, label="Retraction C0-C1 Pitch")
    ax.plot(tr_r["t"], tr_r["p_low"], "--", color="#b91c1c", lw=1.8, label="Retraction C2-T1 Pitch")
    ax.plot(tr_l["t"], tr_l["r_low"], "-", color="#1d4ed8", lw=1.6, label="Right Glide C2-T1 Roll")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_title("C. Anti-Phase Cervical S-Curve Joint Sharing (C0-C1 vs C2-T1)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Joint Angle [deg]"); ax.set_xlabel("Time [s]")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.3, ncol=2, loc="lower left")

    ax = axes[1, 1]
    ax.plot(tr_p["t"], tr_p["pitch"], "-", color="#0f766e", lw=2.0, label="Protraction Skull Pitch [deg]")
    ax.plot(tr_r["t"], tr_r["pitch"], "-", color="#b91c1c", lw=2.0, label="Retraction Skull Pitch [deg]")
    ax.plot(tr_l["t"], tr_l["roll"], "-", color="#1d4ed8", lw=2.0, label="Right Glide Skull Roll [deg]")
    ax.plot(tr_l["t"], tr_l["yaw"], ":", color="#64748b", lw=1.6, label="Right Glide Skull Yaw [deg]")
    ax.axhspan(-1.5, 1.5, color="#10b981", alpha=0.10, label="+-1.5 deg Levelness Band")
    ax.set_title("D. Skull Attitude Levelness During Pure C1 Translation", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Skull Net Attitude [deg]"); ax.set_xlabel("Time [s]"); ax.set_ylim(-2.5, 2.5)
    ax.grid(alpha=0.25); ax.legend(fontsize=7.5, loc="upper right")

    fname = f"kuo20dof_hyoid96_c1_shift{suffix}.png"
    _save_fig(fig, fname)
    return fname


def plot_sled_suite(sled_results: list, suffix: str = "") -> str:
    by_gu = {(round(r["g_level"], 1), round(r["urgency"], 2)): r for r in sled_results}
    cmap_u = {
        -1.00: ("#dc2626", "-",  "u = -1.00 (Unaware / Passive)"),
        -0.50: ("#ea580c", "--", "u = -0.50 (Drowsy / Low Alert)"),
        -0.25: ("#d97706", "-.", "u = -0.25 (Mild Relaxed)"),
         0.00: ("#0f766e", "-",  "u =  0.00 (Quiet Reflex Only)"),
         0.20: ("#0284c7", "--", "u = +0.20 (Alert Pre-Brace)"),
         0.50: ("#2563eb", "-.", "u = +0.50 (Moderate Brace)"),
         1.00: ("#4338ca", "-",  "u = +1.00 (Max Cortical Brace)"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.6), constrained_layout=True)
    fig.suptitle(
        "20-DOF HYOID-96 Persisted Model — Zheng et al. (2021) / NBDL 2g & 3g Frontal Sled Urgency Sweep\n"
        "Continuous CNS Alertness Dial u in [-1, +1] (Zero Cortical Leak at u=0; Hill-4 Somatogravic Reweighting Active)",
        fontsize=12.0, fontweight="bold",
    )

    corridors = {
        2.0: (33.0, 40.0, "NBDL 2g corridor (33-40°)"),
        3.0: (40.0, 47.0, "NBDL 3g corridor (40-47°)"),
    }
    for col, g in enumerate(SLED_GS):
        ax = axes[0, col]
        c_lo, c_hi, c_lbl = corridors[g]
        ax.axhspan(c_lo, c_hi, color="#f59e0b", alpha=0.14, label=c_lbl)
        ax.axhline(c_lo, color="#d97706", ls="--", lw=0.9, alpha=0.75)
        ax.axhline(c_hi, color="#d97706", ls="--", lw=0.9, alpha=0.75)
        ax_g = ax.twinx()
        ref_tr = by_gu[(g, 0.00)]["trace"]
        ax_g.fill_between(ref_tr["t_ms"], 0.0, ref_tr["sled_g"], color="#cbd5e1", alpha=0.35, label="Sled Pulse [g]")
        ax_g.set_ylim(0, g * 1.4); ax_g.set_ylabel("Sled [g]", color="#64748b", fontsize=8.5)
        for u in SLED_URGENCIES:
            tr = by_gu[(g, round(u, 2))]["trace"]
            clr, ls, lbl = cmap_u[round(u, 2)]
            ax.plot(tr["t_ms"], tr["flex_deg"], color=clr, ls=ls, lw=1.9, label=lbl)
        ax.set_xlim(-20.0, 350.0)
        ax.set_title(f"{int(g)}g Frontal Sled — Head Flexion vs Urgency", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Time wrt Impact Onset [ms]"); ax.set_ylabel("Head Flexion [deg]")
        ax.grid(alpha=0.25)
        if col == 1:
            ax.legend(fontsize=7.0, loc="upper left")

    ax = axes[0, 2]
    for g, clr, mkr in [(2.0, "#0f766e", "o"), (3.0, "#1d4ed8", "s")]:
        ys = [by_gu[(g, round(u, 2))]["summary"]["peak_flex_deg"] for u in SLED_URGENCIES]
        ax.plot(SLED_URGENCIES, ys, f"-{mkr}", color=clr, lw=2.2, ms=6.0, label=f"{int(g)}g Peak Flexion")
    ax.axvline(0.0, color="#64748b", ls=":", lw=1.0, label="u=0 Voluntary Threshold")
    ax.set_title("Peak Flexion Excursion vs Urgency (u)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Cortical Urgency Dial u [-1..+1]"); ax.set_ylabel("Peak Head Flexion [deg]")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.0)

    ax = axes[1, 0]
    ax.axhline(0.60, color="#dc2626", ls="--", lw=1.5, alpha=0.9, label="Zheng Fig. 6 3g Target (~0.60)")
    for u in (-1.00, 0.00, 0.20, 0.50, 1.00):
        tr = by_gu[(3.0, round(u, 2))]["trace"]
        clr, ls, lbl = cmap_u[round(u, 2)]
        ax.plot(tr["t_ms"], tr["splen_act"], color=clr, ls=ls, lw=1.9, label=lbl)
    ax.set_xlim(-20.0, 350.0); ax.set_ylim(0, 1.05)
    ax.set_title("3g Extensor Recruitment (Splenius Capitis)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Time wrt Impact Onset [ms]"); ax.set_ylabel("Mean Splenius Activation [0..1]")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.0, loc="upper left")

    ax = axes[1, 1]
    tr0 = by_gu[(3.0, 0.00)]["trace"]
    tr1 = by_gu[(3.0, 1.00)]["trace"]
    ax.plot(tr0["t_ms"], tr0["vcr_z"], "-", color="#0284c7", lw=1.8, label="u=0 VCR Sagittal Torque [Nm]")
    ax.plot(tr0["t_ms"], tr0["ccr_z"], "-", color="#0f766e", lw=1.8, label="u=0 CCR Sagittal Torque [Nm]")
    ax.plot(tr0["t_ms"], tr0["vol_z"], ":", color="#dc2626", lw=2.0, label="u=0 Cortical Vol Torque (=0.000 Nm)")
    ax.plot(tr1["t_ms"], tr1["vol_z"], "-", color="#4338ca", lw=2.0, label="u=+1 Cortical Brace Torque [Nm]")
    ax.set_xlim(-20.0, 350.0)
    ax.set_title("3g Torque Pathways (VCR + CCR vs Cortical Brace)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Time wrt Impact Onset [ms]"); ax.set_ylabel("Sagittal Extension Torque [Nm]")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.3, loc="upper right")

    ax_tbl = axes[1, 2]
    ax_tbl.axis("off")
    cols = ["Urgency u", "2g Peak\n(33-40°)", "2g Splen\n(tgt ~0.50)", "3g Peak\n(40-47°)", "3g Splen\n(tgt ~0.60)", "3g w_oto"]
    rows = []
    for u in SLED_URGENCIES:
        s2 = by_gu[(2.0, round(u, 2))]["summary"]
        s3 = by_gu[(3.0, round(u, 2))]["summary"]
        rows.append([
            f"{u:+.2f}",
            f"{s2['peak_flex_deg']:.2f}°",
            f"{s2['peak_splen_act']:.3f}",
            f"{s3['peak_flex_deg']:.2f}°",
            f"{s3['peak_splen_act']:.3f}",
            f"{s3['min_w_oto_rw']:.3f}",
        ])
    tbl = ax_tbl.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.0); tbl.scale(1.0, 1.35)
    for (ri, _ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor("#1d4ed8"); cell.set_text_props(color="white", fontweight="bold")
        elif ri % 2 == 1:
            cell.set_facecolor("#f8fafc")

    fname = f"kuo20dof_hyoid96_sled_2g_3g{suffix}.png"
    _save_fig(fig, fname)
    return fname


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion-json", default=None, help="Optional champion JSON to overlay onto .osim")
    ap.add_argument("--suffix", default="", help="Optional output filename suffix (e.g. _ph2)")
    ap.add_argument("--model-path", default=None, help="Optional .osim override path")
    ap.add_argument("--live-view", action="store_true", help="Stream live 3D simulation to localhost viewer")
    ap.add_argument("--live-port", type=int, default=8765)
    ap.add_argument("--live-mode", choices=("voluntary", "sled_3g", "sled_2g", "shift_ap"), default="sled_3g")
    args = ap.parse_args()

    ctrl_overrides = None
    if args.champion_json:
        with open(args.champion_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        ctrl_overrides = {k: float(v) for k, v in raw.get("params", raw).items()}

    if args.live_view:
        from scripts.live_sim_viewer import ensure_viewer_server
        ensure_viewer_server(port=args.live_port, open_browser=True)
        if args.live_mode == "voluntary":
            run_voluntary_worker({"ctrl_overrides": ctrl_overrides, "model_path": args.model_path, "live_view": True, "live_port": args.live_port})
        elif args.live_mode == "shift_ap":
            sp = dict(SHIFT_CASES[0]); sp["ctrl_overrides"] = ctrl_overrides; sp["model_path"] = args.model_path
            sp["live_view"] = True; sp["live_port"] = args.live_port
            run_shift_worker(sp)
        else:
            g_lvl = 3.0 if args.live_mode == "sled_3g" else 2.0
            run_sled_worker({"g_level": g_lvl, "urgency": 0.0, "ctrl_overrides": ctrl_overrides, "model_path": args.model_path, "live_view": True, "live_port": args.live_port})
        return 0

    t_wall0 = time.time()
    jobs: List[Dict[str, Any]] = [{"kind": "voluntary", "ctrl_overrides": ctrl_overrides}]
    for sp in SHIFT_CASES:
        sp_job = dict(sp)
        sp_job["ctrl_overrides"] = ctrl_overrides
        jobs.append({"kind": "shift", "spec": sp_job})
    for g in SLED_GS:
        for u in SLED_URGENCIES:
            jobs.append({"kind": "sled", "g_level": float(g), "urgency": float(u), "ctrl_overrides": ctrl_overrides})

    print(f"[INFO] Running all {len(jobs)} 20-DOF HYOID-96 behavioral simulations on 8 workers (champion={args.champion_json or 'PERSISTED_OSIM'})...", flush=True)
    vol_res = None
    shift_results: List[Dict[str, Any]] = []
    sled_results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_dispatch_worker, jobs):
            k = res["kind"]
            if k == "voluntary":
                vol_res = res
                print(f"  [Suite A Voluntary] aborted={res['aborted']}, wall={res['wall_s']}s", flush=True)
            elif k == "shift":
                shift_results.append(res)
                s = res["summary"]
                print(
                    f"  [Suite B {s['id']}] ap={s['final_ap_cm']:+.3f}cm lat={s['final_lat_cm']:+.3f}cm "
                    f"max_att=({s['max_abs_pitch_deg']:.2f},{s['max_abs_roll_deg']:.2f},{s['max_abs_yaw_deg']:.2f})deg "
                    f"aborted={res['aborted']} wall={res['wall_s']}s",
                    flush=True,
                )
            else:
                sled_results.append(res)
                s = res["summary"]
                print(
                    f"  [Suite C {int(s['g_level'])}g u={s['urgency']:+.2f}] peak={s['peak_flex_deg']:.2f}deg "
                    f"splen={s['peak_splen_act']:.3f} vol_max={s['max_abs_vol_torque_nm']:.6f}Nm "
                    f"aborted={res['aborted']} wall={res['wall_s']}s",
                    flush=True,
                )

    plot_voluntary_suite(vol_res, suffix=args.suffix)
    plot_shift_suite(shift_results, suffix=args.suffix)
    plot_sled_suite(sled_results, suffix=args.suffix)

    n_aborted = (
        (1 if vol_res["aborted"] else 0)
        + sum(1 for r in shift_results if r["aborted"])
        + sum(1 for r in sled_results if r["aborted"])
    )
    sled_by_g = {
        g: [r["summary"] for r in sorted([x for x in sled_results if abs(x["g_level"] - g) < 0.1], key=lambda x: x["urgency"])]
        for g in SLED_GS
    }
    mono_checks = {}
    for g in SLED_GS:
        peaks = [s["peak_flex_deg"] for s in sled_by_g[g]]
        mono_checks[f"{int(g)}g_monotonic_nonincreasing"] = all(peaks[i + 1] <= peaks[i] + 0.05 for i in range(len(peaks) - 1))
        mono_checks[f"{int(g)}g_peaks_deg"] = peaks

    max_vol_u_le0 = max(
        r["summary"]["max_abs_vol_torque_nm"]
        for r in sled_results
        if r["urgency"] <= 1e-9
    )

    out_json = os.path.join(LOGS_DIR, "kuo20dof_hyoid96_full_suites.json")
    os.makedirs(LOGS_DIR, exist_ok=True)
    summary_payload = {
        "wall_total_s": round(time.time() - t_wall0, 2),
        "model": os.path.relpath(KUO20_MODEL_PATH, _ROOT),
        "n_simulations": len(jobs),
        "n_aborted": n_aborted,
        "max_abs_vol_torque_u_le_0_nm": max_vol_u_le0,
        "sled_monotonicity": mono_checks,
        "voluntary": {"aborted": vol_res["aborted"], "abort_reason": vol_res["abort_reason"], "phase_summaries": vol_res["phase_summaries"]},
        "shift": [{"aborted": r["aborted"], "abort_reason": r["abort_reason"], "summary": r["summary"]} for r in shift_results],
        "sled": [{"aborted": r["aborted"], "abort_reason": r["abort_reason"], "summary": r["summary"]} for r in sled_results],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"[DONE] 19-sim suites finished in {summary_payload['wall_total_s']:.1f}s (aborted={n_aborted}/19, max_vol_u<=0={max_vol_u_le0:.6f} Nm). Saved {out_json}", flush=True)
    return 0 if n_aborted == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
