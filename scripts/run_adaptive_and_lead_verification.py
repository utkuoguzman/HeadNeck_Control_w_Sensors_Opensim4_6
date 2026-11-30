#!/usr/bin/env python3
"""Unified Parallel Verification Script:
  1. Immediate Check: use_dynamically_consistent_osc = False vs True on all 4 C1 Shift cases
  2. tau_lead_pole & Reflex Phase-Lead Sensitivity on full 15.8s 3-Axis Bodes (APEO, LatEC, YawMA)
  3. 5-Run Adaptive Bode Verification (Residual 17D Mode starting from < 5,000 delta_theta=0):
     Mode A Harmonic RLS + Mode B Online Filtered-X RLS, plus full 15.8s 3-axis check at Run 5
  4. 5-Run Residual 17D Adaptation on:
     - 4A: +50 deg Voluntary Pitch Ext + +50 deg Left Yaw (Cortical cols 12..14)
     - 4B: +1.5 kg Eccentric Helmet + 35% Fatigue + 5.7 Hz Ringing (fx_omega_ref=14.5 vs 40.0)
     - 4C: +2.0 cm C1 Protraction Shift (Nullspace cols 15..16)
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from typing import Any, Dict, List, Optional, Tuple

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

from cmaes_worker_p22 import CANONICAL_TARGETS, PER_MUSCLE_72_U0, ensure_libraries_loaded
from scripts.generate_coord_free_master_report import CTRL_PATH, SHIFT_CASES
from scripts.generate_standard_plot import run_axis_worker
from scripts.run_roll_yaw_baseline import (
    build_c2_multisine_spline,
    get_latec_amplitudes,
    get_yawma_amplitudes_deg,
    load_aligned_data,
)
from scripts.tune_roll_and_yaw import build_c2_zero_offset_spline_yaw
from unit_tests.common import make_spline, read_out_double, read_out_vec, read_out_vec3, set_ctrl_vec3
from unit_tests.test_layer9_adaptive import (
    ADAPTIVE_MODEL_PATH,
    _apply_adaptive_overrides,
    _load_adaptive_plugin,
)

ART_DIR = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae"
LOGS_DIR = os.path.join(_ROOT, "logs")
RES_DIR = os.path.join(_ROOT, "results")
OUT_JSON = os.path.join(LOGS_DIR, "adaptive_and_lead_verification.json")
OUT_PNG = os.path.join(RES_DIR, "adaptive_5run_and_lead_verification.png")


# ---------------------------------------------------------------------------
# Shared Adaptive Model Initialization Helper
# ---------------------------------------------------------------------------
def init_adaptive_kuo_model(
    urgency: float = 0.0,
    w_translation: float = 0.0,
    desired_rot_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    desired_trans_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    prescribed_coords: Optional[Dict[str, osim.Function]] = None,
    theta_init: Optional[np.ndarray] = None,
    P_init: Optional[List[float]] = None,
    enable_adaptation: bool = False,
    use_lip_reflex_law: bool = True,
    use_residual_lip_law: bool = True,
    enable_extended_17d_lip: bool = True,
    fx_omega_ref: float = 18.0,
    adaptation_gain: float = 14.0,
    rls_cov_init: float = 4.0,
    rls_cov_max: float = 20.0,
    rls_forgetting_rate: float = 0.85,
    helmet_and_fatigue: bool = False,
):
    _load_adaptive_plugin()
    model = osim.Model(ADAPTIVE_MODEL_PATH)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        c = model.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif c.getConcreteClassName() == "HeadNeckNeuralControllerAdaptive":
            controller = c
    if controller is None:
        raise RuntimeError("HeadNeckNeuralControllerAdaptive not found")

    ov: Dict[str, Any] = {
        "urgency": float(urgency),
        "w_translation": float(w_translation),
        "desired_rotation_vec": tuple(float(v) for v in desired_rot_vec),
        "desired_translation_vec": tuple(float(v) for v in desired_trans_vec),
        "enable_adaptation": bool(enable_adaptation),
        "use_lip_reflex_law": bool(use_lip_reflex_law),
        "use_residual_lip_law": bool(use_residual_lip_law),
        "enable_extended_17d_lip": bool(enable_extended_17d_lip),
        "fx_omega_ref": float(fx_omega_ref),
        "adaptation_gain": float(adaptation_gain),
        "rls_cov_init": float(rls_cov_init),
        "rls_cov_max": float(rls_cov_max),
        "rls_forgetting_rate": float(rls_forgetting_rate),
    }
    if theta_init is not None:
        ov["initial_lip_theta"] = [float(v) for v in theta_init]
    _apply_adaptive_overrides(controller, ov)

    for eye_c in ("r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc",
                  "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc"):
        if model.getCoordinateSet().contains(eye_c):
            c = model.updCoordinateSet().get(eye_c)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)

    zero_fn = osim.Constant(0.0)
    for cname in ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz"):
        c = model.updCoordinateSet().get(cname)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(
            prescribed_coords[cname] if (prescribed_coords and cname in prescribed_coords) else zero_fn
        )

    c_yaw1 = model.updCoordinateSet().get("yaw1")
    c_yaw1.set_locked(False)
    c_yaw1.setDefaultIsPrescribed(False)

    if helmet_and_fatigue:
        sk = model.updBodySet().get("skull")
        m_h = 1.5
        p_h = np.array([0.05, 0.08, 0.0], dtype=float)
        m0_sk = float(sk.getMass())
        c_mc = sk.getMassCenter()
        c0_sk = np.array([float(c_mc.get(i)) for i in range(3)], dtype=float)
        iner0 = sk.getInertia()
        mom = iner0.getMoments()
        prd = iner0.getProducts()
        I0 = np.array([
            [float(mom.get(0)), float(prd.get(0)), float(prd.get(1))],
            [float(prd.get(0)), float(mom.get(1)), float(prd.get(2))],
            [float(prd.get(1)), float(prd.get(2)), float(mom.get(2))],
        ], dtype=float)
        m_tot = m0_sk + m_h
        c_new = (m0_sk * c0_sk + m_h * p_h) / m_tot
        d0 = c0_sk - c_new
        dh = p_h - c_new
        I_new = (
            I0
            + m0_sk * ((d0 @ d0) * np.eye(3) - np.outer(d0, d0))
            + m_h * ((dh @ dh) * np.eye(3) - np.outer(dh, dh))
        )
        sk.setMass(m_tot)
        sk.setMassCenter(osim.Vec3(float(c_new[0]), float(c_new[1]), float(c_new[2])))
        sk.setInertia(osim.Inertia(
            float(I_new[0, 0]), float(I_new[1, 1]), float(I_new[2, 2]),
            float(I_new[0, 1]), float(I_new[0, 2]), float(I_new[1, 2]),
        ))
        mus = model.updMuscles()
        for mi in range(mus.getSize()):
            mu = mus.get(mi)
            if not mu.getName().startswith(("r_", "l_")):
                mu.setMaxIsometricForce(0.65 * float(mu.getMaxIsometricForce()))

    k_gdyn = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn")), 0.0), 1.0)
    k_gstat = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat")), 0.0), 1.0)

    state = model.initSystem()
    c_yaw1.setIsPrescribed(state, False)
    if prescribed_coords:
        for cname in prescribed_coords:
            model.updCoordinateSet().get(cname).setSpeedValue(state, 0.0)
    model.realizePosition(state)

    skull = model.getBodySet().get("skull")
    q0 = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"{CTRL_PATH}/obs_q{idx}", q0.get(idx))
    for sv in (
        "rot_err_int_x", "rot_err_int_y", "rot_err_int_z",
        "vol_filt_pos_x", "vol_filt_pos_y", "vol_filt_pos_z",
    ):
        model.setStateVariableValue(state, f"{CTRL_PATH}/{sv}", 0.0)

    if theta_init is not None:
        for k in range(len(theta_init)):
            model.setStateVariableValue(state, f"{CTRL_PATH}/adapt_theta_{k}", float(theta_init[k]))
    if P_init is not None:
        for i in range(len(P_init)):
            model.setStateVariableValue(state, f"{CTRL_PATH}/adapt_P_{i}", float(P_init[i]))

    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        name = m.getName()
        if name.startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        a0 = PER_MUSCLE_72_U0.get(name, 0.030)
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
    manager.setIntegratorMethod(5)
    manager.setIntegratorAccuracy(1e-4)
    manager.setIntegratorMinimumStepSize(1e-4)
    manager.setIntegratorMaximumStepSize(0.001)
    state.setTime(0.0)
    manager.initialize(state)
    return model, controller, state, manager


def _read_P_state(model, state, dim: int = 17) -> List[float]:
    n_cov = dim * (dim + 1) // 2
    return [float(model.getStateVariableValue(state, f"{CTRL_PATH}/adapt_P_{i}")) for i in range(n_cov)]


# ---------------------------------------------------------------------------
# Suite 1: Immediate Check (use_dynamically_consistent_osc on 4 C1 Shift Cases)
# ---------------------------------------------------------------------------
def suite1_shift_worker(task: dict) -> dict:
    spec = task["spec"]
    dyn_osc = bool(task["dyn_osc"])
    t0 = time.time()
    ensure_libraries_loaded()
    model = osim.Model(os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_KuoLigaments.osim"))
    controller = None
    for i in range(model.getControllerSet().getSize()):
        ctrl = model.updControllerSet().get(i)
        if ctrl.getConcreteClassName() == "FixationController":
            ctrl.set_enabled(False)
        elif ctrl.getConcreteClassName() == "HeadNeckNeuralController":
            controller = ctrl
    osim.PropertyHelper.setValueDouble(0.0, controller.updPropertyByName("urgency"))
    osim.PropertyHelper.setValueDouble(1.0, controller.updPropertyByName("w_translation"))
    osim.PropertyHelper.setValueBool(dyn_osc, controller.updPropertyByName("use_dynamically_consistent_osc"))
    set_ctrl_vec3(controller, "desired_rotation_vec", (0.0, 0.0, 0.0))
    set_ctrl_vec3(controller, "desired_translation_vec", (0.0, 0.0, 0.0))

    for eye_c in ("r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc",
                  "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc"):
        if model.getCoordinateSet().contains(eye_c):
            c = model.updCoordinateSet().get(eye_c)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)
    zero_fn = osim.Constant(0.0)
    for cname in ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz"):
        c = model.updCoordinateSet().get(cname)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(zero_fn)
    c_yaw1 = model.updCoordinateSet().get("yaw1")
    c_yaw1.set_locked(False)
    c_yaw1.setDefaultIsPrescribed(False)

    k_gdyn = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn")), 0.0), 1.0)
    k_gstat = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat")), 0.0), 1.0)
    state = model.initSystem()
    c_yaw1.setIsPrescribed(state, False)
    model.realizePosition(state)
    skull = model.getBodySet().get("skull")
    q0 = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"{CTRL_PATH}/obs_q{idx}", q0.get(idx))
    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        name = m.getName()
        if name.startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        a0 = PER_MUSCLE_72_U0.get(name, 0.030)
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
    manager.setIntegratorMethod(5)
    manager.setIntegratorAccuracy(1e-4)
    manager.setIntegratorMinimumStepSize(1e-4)
    manager.setIntegratorMaximumStepSize(0.001)
    state.setTime(0.0)
    manager.initialize(state)

    c1 = model.getBodySet().get("cerv1")
    sp = model.getBodySet().get("spine")
    cs = model.getCoordinateSet()
    c_p1, c_p2 = cs.get("pitch1"), cs.get("pitch2")
    c_r1, c_r2 = cs.get("roll1"), cs.get("roll2")
    c_y1, c_y2 = cs.get("yaw1"), cs.get("yaw2")
    p0, s0 = c1.getTransformInGround(state).p(), sp.getTransformInGround(state).p()
    dx0, dz0 = float(p0.get(0) - s0.get(0)), float(p0.get(2) - s0.get(2))
    p_urg = controller.updPropertyByName("urgency")

    dt, duration = 0.005, 2.00
    t_now, stepped = 0.0, False
    ts, ap_list, lat_list, pitches, rolls, yaws, leaks = [], [], [], [], [], [], []
    while t_now < duration - 1e-9:
        if not stepped and t_now >= 0.15 - 1e-9:
            set_ctrl_vec3(controller, "desired_translation_vec", spec["tgt_m"])
            osim.PropertyHelper.setValueDouble(0.55, p_urg)
            stepped = True
        t_next = min(t_now + dt, duration)
        state = manager.integrate(t_next)
        model.realizeDynamics(state)
        t_now = t_next
        pc, ps = c1.getTransformInGround(state).p(), sp.getTransformInGround(state).p()
        ap_cm = 100.0 * (float(pc.get(0) - ps.get(0)) - dx0)
        lat_cm = 100.0 * (float(pc.get(2) - ps.get(2)) - dz0)
        p_deg = math.degrees(c_p1.getValue(state) + c_p2.getValue(state))
        r_deg = math.degrees(c_r1.getValue(state) + c_r2.getValue(state))
        y_deg = math.degrees(c_y1.getValue(state) + c_y2.getValue(state))
        leak = read_out_double(controller, "dbg_osc_accel_leak", state)
        ts.append(t_now); ap_list.append(ap_cm); lat_list.append(lat_cm)
        pitches.append(p_deg); rolls.append(r_deg); yaws.append(y_deg); leaks.append(leak)

    keep_trace = (spec["id"] == "AP_Retraction_-1.5cm")
    return {
        "case_id": spec["id"],
        "label": spec["label"],
        "axis": spec["axis"],
        "target_cm": spec["tgt_cm"],
        "dyn_osc": dyn_osc,
        "final_ap_cm": round(float(ap_list[-1]), 3),
        "final_lat_cm": round(float(lat_list[-1]), 3),
        "max_abs_pitch_deg": round(float(max(abs(v) for v in pitches)), 2),
        "end_pitch_deg": round(float(pitches[-1]), 2),
        "max_abs_roll_deg": round(float(max(abs(v) for v in rolls)), 2),
        "max_abs_yaw_deg": round(float(max(abs(v) for v in yaws)), 2),
        "max_osc_accel_leak": float(max(leaks)),
        "wall_s": round(time.time() - t0, 2),
        "trace": {"t": ts, "ap_cm": ap_list, "pitch": pitches} if keep_trace else None,
    }


# ---------------------------------------------------------------------------
# Suite 2: tau_lead_pole & Phase-Lead Sensitivity Worker
# ---------------------------------------------------------------------------
def suite2_bode_worker(task: dict) -> dict:
    t0 = time.time()
    r = run_axis_worker((task["mode"], task["overrides"]))
    keep_freqs = {}
    for fk, fd in r["freq_results"].items():
        keep_freqs[fk] = {
            "freq_hz": fd["freq_hz"],
            "sim_gain": round(fd["sim_gain"], 3),
            "target_gain": round(fd["target_gain"], 3),
            "gain_db_diff": round(fd["gain_db_diff"], 3),
            "sim_phase": round(fd["sim_phase"], 2),
            "target_phase": round(fd["target_phase"], 2),
            "phase_err": round(fd["phase_err"], 2),
            "gain_loss_pts": round(fd["gain_loss_pts"], 2),
            "phase_loss_pts": round(fd["phase_loss_pts"], 2),
        }
    return {
        "tag": task["tag"],
        "mode": task["mode"],
        "aborted": bool(r["aborted"]),
        "abort_reason": r["abort_reason"],
        "total_score": float(r["total_score"]),
        "classic_bode_score": float(r["classic_bode_score"]),
        "gain_loss_pts": float(r["gain_loss_pts"]),
        "phase_loss_pts": float(r["phase_loss_pts"]),
        "pitch_crosstalk_penalty": float(r["pitch_crosstalk_penalty"]),
        "hf_penalty": float(r["hf_penalty"]),
        "corr_vel": float(r["corr_vel"]),
        "post_pitch_dev_max_deg": float(r["post_pitch_dev_max_deg"]),
        "post_roll_max_deg": float(r["post_roll_max_deg"]),
        "freq_results": keep_freqs,
        "wall_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Suite 3: Residual 17D Adaptive Multisine Runner (Mid/High 3.2s or Full 15.8s)
# ---------------------------------------------------------------------------
def run_adaptive_multisine_single(
    mode: str,
    theta_init: np.ndarray,
    P_init: Optional[List[float]] = None,
    enable_adaptation: bool = False,
    full_15p8: bool = False,
    fx_omega_ref: float = 18.0,
    adaptation_gain: float = 14.0,
) -> dict:
    t0 = time.time()
    df_lat, df_yaw = load_aligned_data()
    if full_15p8:
        delay, ramp, target_time, eval_start = 0.8, 1.5, 15.8, 5.0
    else:
        delay, ramp, target_time, eval_start = 0.3, 0.5, 3.2, 0.9

    if mode == "APEO":
        ordered = sorted(CANONICAL_TARGETS, key=lambda x: x[0])
        f_all = np.array([t[0] for t in ordered], dtype=float)
        g_all = np.array([t[1] for t in ordered], dtype=float)
        p_all = np.array([t[2] for t in ordered], dtype=float)
        K_all = len(f_all)
        ph_all = np.array([math.pi * k * (k - 1) / K_all for k in range(K_all)], dtype=float)
        amp_all = np.array([0.0215 * (0.835 / f) / math.sqrt(K_all) for f in f_all], dtype=float)
        mask = np.ones(K_all, dtype=bool) if full_15p8 else (f_all >= 0.70)
        freqs, tgt_gains, tgt_phases, phases = f_all[mask], g_all[mask], p_all[mask], ph_all[mask]
        amps_in = amp_all[mask]
        amps_sim = amps_in.copy()
        prescribed_coord = "spine_tx"
        ms_spline, _ = build_c2_multisine_spline(freqs, amps_sim, phases, delay, ramp, target_time)
    elif mode == "LatEC":
        f_all = np.array(df_lat["Frequency_Hz"], dtype=float)
        g_all = np.array(df_lat["Exp_Roll_Gain_deg_per_m"], dtype=float)
        p_all = np.array(df_lat["Exp_Roll_Phase_deg"], dtype=float)
        K_all = len(f_all)
        ph_all = np.array([math.pi * k * (k - 1) / K_all for k in range(K_all)], dtype=float)
        amp_all = np.array(get_latec_amplitudes(f_all), dtype=float)
        mask = np.ones(K_all, dtype=bool) if full_15p8 else (f_all >= 0.50)
        freqs, tgt_gains, tgt_phases, phases = f_all[mask], g_all[mask], p_all[mask], ph_all[mask]
        amps_in = amp_all[mask]
        amps_sim = amps_in.copy()
        prescribed_coord = "spine_tz"
        ms_spline, _ = build_c2_multisine_spline(freqs, amps_sim, phases, delay, ramp, target_time)
    elif mode == "YawMA":
        f_all = np.array(df_yaw["Frequency_Hz"], dtype=float)
        g_all = np.array(df_yaw["Exp_Yaw_Gain_deg_per_deg"], dtype=float)
        p_all = np.array(df_yaw["Exp_Yaw_Phase_deg"], dtype=float)
        K_all = len(f_all)
        ph_all = np.array([math.pi * k * (k - 1) / K_all for k in range(K_all)], dtype=float)
        amp_all = np.array(get_yawma_amplitudes_deg(f_all), dtype=float)
        mask = np.ones(K_all, dtype=bool) if full_15p8 else (f_all >= 0.45)
        freqs, tgt_gains, tgt_phases, phases = f_all[mask], g_all[mask], p_all[mask], ph_all[mask]
        amps_in = amp_all[mask]
        amps_sim = np.radians(amps_in)
        prescribed_coord = "gndyaw"
        ms_spline, _ = build_c2_zero_offset_spline_yaw(freqs, amps_sim, phases, delay, ramp, target_time)
    else:
        raise ValueError(mode)

    model, controller, state, manager = init_adaptive_kuo_model(
        urgency=0.0,
        w_translation=0.0,
        prescribed_coords={prescribed_coord: ms_spline},
        theta_init=theta_init,
        P_init=P_init,
        enable_adaptation=enable_adaptation,
        use_lip_reflex_law=True,
        use_residual_lip_law=True,
        enable_extended_17d_lip=True,
        fx_omega_ref=fx_omega_ref,
        adaptation_gain=adaptation_gain,
    )
    cs = model.getCoordinateSet()
    cp1, cp2 = cs.get("pitch1"), cs.get("pitch2")
    cr1, cr2 = cs.get("roll1"), cs.get("roll2")
    cy1, cy2 = cs.get("yaw1"), cs.get("yaw2")
    c_gy = cs.get("gndyaw")

    model.realizeVelocity(state)
    tensors = {
        "I_d": read_out_vec3(controller, "dbg_tensor_inertia_diag", state).tolist(),
        "Kg_d": read_out_vec3(controller, "dbg_tensor_kgrav_diag", state).tolist(),
        "Kd_d": read_out_vec3(controller, "dbg_tensor_kdisc_diag", state).tolist(),
        "Gm_d": read_out_vec3(controller, "dbg_tensor_gmusc_diag", state).tolist(),
    }

    step = 0.01
    t_now = 0.0
    ts, p_arr, r_arr, yr_arr, yg_arr, y_reg_list, cone_list = [], [], [], [], [], [], []
    aborted = False
    abort_reason = ""
    while t_now < target_time - 1e-9:
        t_next = min(t_now + step, target_time)
        try:
            state = manager.integrate(t_next)
            model.realizeVelocity(state)
        except Exception as e:
            aborted = True
            abort_reason = str(e).splitlines()[0]
            break
        t_now = t_next
        p1d = math.degrees(cp1.getValue(state))
        p2d = math.degrees(cp2.getValue(state))
        r1d = math.degrees(cr1.getValue(state))
        r2d = math.degrees(cr2.getValue(state))
        y1d = math.degrees(cy1.getValue(state))
        y2d = math.degrees(cy2.getValue(state))
        p_d, r_d, yr_d = p1d + p2d, r1d + r2d, y1d + y2d
        yg_d = math.degrees(c_gy.getValue(state)) + yr_d
        ts.append(t_now)
        p_arr.append(p_d); r_arr.append(r_d); yr_arr.append(yr_d); yg_arr.append(yg_d)
        cone_list.append(read_out_double(controller, "dbg_upright_cone_margin", state))
        if t_now >= eval_start - 1e-9:
            y_reg_list.append(read_out_vec(controller, "dbg_raw_regressor_flat", state))

        if mode == "APEO":
            if (p1d < -12 or p1d > 18 or p2d < -24.75 or p2d > 36 or p_d < -36.75 or p_d > 54
                    or abs(r_d) > 29.25 or abs(yr_d) > 48.75):
                aborted = True
                abort_reason = f"ROM exceed t={t_now:.2f} p={p_d:+.1f} r={r_d:+.1f} y={yr_d:+.1f}"
                break
        else:
            if abs(p_d) > 45.0 or abs(r_d) > 35.0 or abs(yr_d) > 48.0:
                aborted = True
                abort_reason = f"ROM exceed t={t_now:.2f} p={p_d:+.1f} r={r_d:+.1f} y={yr_d:+.1f}"
                break

    th_end = read_out_vec(controller, "adapt_theta", state).tolist()
    P_end = _read_P_state(model, state, dim=17)
    min_cone = float(min(cone_list)) if cone_list else 0.0

    t_np = np.array(ts, dtype=float)
    p_np = np.array(p_arr, dtype=float)
    r_np = np.array(r_arr, dtype=float)
    yr_np = np.array(yr_arr, dtype=float)
    yg_np = np.array(yg_arr, dtype=float)
    if mode == "APEO":
        main_np = -p_np
    elif mode == "LatEC":
        main_np = -r_np
    else:
        main_np = yg_np

    m_post = t_np >= eval_start - 1e-9
    n_post = int(np.sum(m_post))
    freq_results: Dict[str, Any] = {}
    Z_sim_list: List[complex] = []
    Z_tgt_list: List[complex] = []
    Y_hat_np = None

    if aborted or n_post < 30:
        total_score = 1e6
        classic_score = 1e6
        gain_loss = phase_loss = xtalk_pen = hf_pen = corr_vel = rms_main = 0.0
    else:
        t_fit = t_np[m_post]
        t_rel = t_fit - delay
        y_fit = main_np[m_post]
        cols = [np.ones_like(t_fit), t_fit - eval_start]
        K = len(freqs)
        for k in range(K):
            psi_k = 2.0 * math.pi * float(freqs[k]) * t_rel + float(phases[k])
            cols.append(np.sin(psi_k))
            cols.append(np.cos(psi_k))
        A_mat = np.column_stack(cols)
        coeffs, _, _, _ = np.linalg.lstsq(A_mat, y_fit, rcond=None)

        Y_arr = np.asarray(y_reg_list, dtype=float)
        if len(Y_arr) == len(t_fit):
            Y_coef, _, _, _ = np.linalg.lstsq(A_mat, Y_arr, rcond=None)
            Y_hat_np = np.zeros((K, 3, 12), dtype=np.complex128)
            for k in range(K):
                Y_hat_np[k] = (Y_coef[2 + 2 * k] + 1j * Y_coef[2 + 2 * k + 1]).reshape((3, 12))

        ref_fit = np.zeros_like(t_fit)
        harm_fit = np.zeros_like(t_fit)
        gain_loss = 0.0
        phase_loss = 0.0
        for k in range(K):
            fk = float(freqs[k])
            psi = 2.0 * np.pi * fk * t_rel + float(phases[k])
            tg = float(tgt_gains[k])
            tp = float(tgt_phases[k])
            ain = float(amps_in[k])
            ref_fit += ain * tg * np.sin(psi + math.radians(tp))
            a_sin = float(coeffs[2 + 2 * k])
            b_cos = float(coeffs[2 + 2 * k + 1])
            harm_fit += a_sin * np.sin(psi) + b_cos * np.cos(psi)
            amp_out = math.hypot(a_sin, b_cos)
            sim_gain = amp_out / ain
            raw_phase = math.degrees(math.atan2(b_cos, a_sin))
            ph_err = ((raw_phase - tp + 180.0) % 360.0) - 180.0
            db_err = 20.0 * math.log10(max(sim_gain, 1e-6) / tg)
            gp = 100.0 * (db_err ** 2)
            pp = 1.0 * (ph_err ** 2)
            gain_loss += gp
            phase_loss += pp
            z_s = a_sin + 1j * b_cos
            z_t = (ain * tg) * (math.cos(math.radians(tp)) + 1j * math.sin(math.radians(tp)))
            Z_sim_list.append(z_s)
            Z_tgt_list.append(z_t)
            key_str = f"{fk:.3f}" if mode == "APEO" else f"{fk:.4f}"
            freq_results[key_str] = {
                "freq_hz": fk,
                "sim_gain": round(sim_gain, 3),
                "target_gain": round(tg, 3),
                "gain_db_diff": round(db_err, 3),
                "sim_phase": round(tp + ph_err, 2),
                "target_phase": round(tp, 2),
                "phase_err": round(ph_err, 2),
                "gain_loss_pts": round(gp, 2),
                "phase_loss_pts": round(pp, 2),
            }

        vel_act = np.gradient(y_fit, t_fit)
        vel_hrm = np.gradient(harm_fit, t_fit)
        vel_ref = np.gradient(ref_fit, t_fit)
        hf_rms = float(np.sqrt(np.mean((vel_act - vel_hrm) ** 2)))
        corr_vel = float(np.corrcoef(vel_act, vel_ref)[0, 1]) if np.std(vel_act) > 1e-6 else 0.0
        rms_main = float(np.sqrt(np.mean(y_fit ** 2)))
        post_p = float(np.max(np.abs(p_np[m_post] - p_np[0])))
        post_r = float(np.max(np.abs(r_np[m_post])))
        post_y = float(np.max(np.abs(yr_np[m_post])))
        classic_score = gain_loss + phase_loss
        if mode == "APEO":
            xtalk_pen = 100.0 * (post_r ** 2 + post_y ** 2)
            hf_pen = 5.0 * (hf_rms ** 2)
        elif mode == "LatEC":
            xtalk_pen = 100.0 * (post_p ** 2 + post_y ** 2)
            hf_pen = 25.0 * (hf_rms ** 2)
        else:
            xtalk_pen = 100.0 * (post_p ** 2 + post_r ** 2)
            hf_pen = 25.0 * (hf_rms ** 2)
        total_score = classic_score + xtalk_pen + hf_pen

    return {
        "mode": mode,
        "full_15p8": full_15p8,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "total_score": round(float(total_score), 2),
        "classic_bode_score": round(float(classic_score), 2),
        "gain_loss_pts": round(float(gain_loss), 2),
        "phase_loss_pts": round(float(phase_loss), 2),
        "pitch_crosstalk_penalty": round(float(xtalk_pen), 2),
        "hf_penalty": round(float(hf_pen), 2),
        "corr_vel": round(float(corr_vel), 4),
        "rms_main_deg": round(float(rms_main), 3),
        "min_cone_margin": round(float(min_cone), 4),
        "freq_results": freq_results,
        "theta_end": th_end,
        "P_end": P_end,
        "tensors": tensors,
        "freqs": freqs.tolist(),
        "Z_sim": Z_sim_list,
        "Z_tgt": Z_tgt_list,
        "Y_hat": Y_hat_np,
        "wall_s": round(time.time() - t0, 2),
    }


def _strip_heavy_bode(r: dict) -> dict:
    out = dict(r)
    out.pop("P_end", None)
    out.pop("Y_hat", None)
    out.pop("Z_sim", None)
    out.pop("Z_tgt", None)
    return out


def suite3_adaptive_bode_worker(task: dict) -> dict:
    return run_adaptive_multisine_single(
        mode=task["mode"],
        theta_init=np.array(task["theta_init"], dtype=float),
        P_init=task.get("P_init"),
        enable_adaptation=bool(task["enable_adaptation"]),
        full_15p8=bool(task.get("full_15p8", False)),
        fx_omega_ref=float(task.get("fx_omega_ref", 18.0)),
        adaptation_gain=float(task.get("adaptation_gain", 14.0)),
    )


def suite3_mode_b_chain_worker(task: dict) -> dict:
    mode = task["mode"]
    th = np.zeros(17, dtype=float)
    P_cur = None
    runs = []
    for r_idx in range(6):
        res = run_adaptive_multisine_single(
            mode=mode,
            theta_init=th,
            P_init=P_cur,
            enable_adaptation=(r_idx > 0),
            full_15p8=False,
            fx_omega_ref=18.0,
            adaptation_gain=14.0,
        )
        if r_idx > 0 and not res["aborted"]:
            th = np.array(res["theta_end"], dtype=float)
            P_cur = res["P_end"]
        rec = _strip_heavy_bode(res)
        rec["run"] = r_idx
        runs.append(rec)
    return {"mode": mode, "runs": runs}


def _project_residual_cone_17d(
    delta_th: np.ndarray,
    Kg_d: np.ndarray,
    Kd_d: np.ndarray,
    Gm_d: np.ndarray,
) -> np.ndarray:
    th = np.clip(np.asarray(delta_th, dtype=float), -8.0, 12.0)
    # Conservative residual cone bound matching calibrated baseline floor
    rhs_res = 1.05 * Kg_d - np.maximum(1.05 * Kg_d + 4.0, 4.0 * Kd_d + 0.45 * Kd_d)
    for ax in (0, 2):
        c_vec = np.zeros(len(th), dtype=float)
        c_vec[0] = float(Kg_d[ax])
        c_vec[1] = float(Kd_d[ax])
        c_vec[9] = float(Kd_d[ax])
        c_vec[10] = float(Gm_d[ax])
        g = float(c_vec @ th) - float(rhs_res[ax])
        if g < 0.0:
            denom = float(c_vec @ c_vec) + 1e-12
            th = np.clip(th - (g / denom) * c_vec, -8.0, 12.0)
    return th


def compute_mode_a_residual_step(
    delta_th: np.ndarray,
    res_apeo: dict,
    res_lat: dict,
    res_yaw: dict,
    step_scale: float = 0.45,
) -> np.ndarray:
    """Single-step damped 3-axis logarithmic Bode Gauss-Newton update on delta_theta[0..11] on top of <5,000 baseline."""
    tens = res_lat["tensors"]
    I_d = np.array(tens["I_d"], dtype=float)
    Kg_d = np.array(tens["Kg_d"], dtype=float)
    Kd_d = np.array(tens["Kd_d"], dtype=float)
    Gm_d = np.array(tens["Gm_d"], dtype=float)

    J_rows = []
    r_vals = []
    ln10_20 = 20.0 / math.log(10.0)
    rad2deg = 180.0 / math.pi

    for res, ax_idx, body_sign in ((res_apeo, 2, +1.0), (res_lat, 0, +1.0), (res_yaw, 1, -1.0)):
        if res["aborted"] or res["Y_hat"] is None:
            continue
        freqs = res["freqs"]
        Y_hat = res["Y_hat"]
        Z_sim = res["Z_sim"]
        Z_tgt = res["Z_tgt"]
        Ia, Kga, Kda, Gma = I_d[ax_idx], Kg_d[ax_idx], Kd_d[ax_idx], Gm_d[ax_idx]
        for k, f in enumerate(freqs):
            w = 2.0 * math.pi * float(f)
            jw = 1j * w
            # Calibrated <5,000 effective plant impedance + incremental delta_theta perturbation
            th_eff_stiff = max(1.5, 4.0 + delta_th[1] + delta_th[9])
            th_eff_sc = max(0.05, 0.55 + delta_th[4])
            th_eff_ccr_v = max(0.05, 0.22 + delta_th[11])
            Z_diag = (
                (-w * w) * Ia + th_eff_stiff * Kda + max(0.2, 0.5 + delta_th[0]) * Kga
                + (jw * 1.65 / (1.65 + jw)) * (th_eff_sc * Gma + max(0.02, 0.08 + delta_th[3]) * 50.0 * Ia)
                + 0.15 * th_eff_ccr_v * jw * Gma
            )
            J_c = (body_sign * rad2deg * np.exp(-jw * 0.012) / Z_diag) * Y_hat[k, ax_idx, :]
            ratio = J_c / Z_sim[k]
            db_err = ln10_20 * math.log(max(abs(Z_sim[k]), 1e-8) / max(abs(Z_tgt[k]), 1e-8))
            ph_err = math.degrees(math.atan2(Z_sim[k].imag, Z_sim[k].real)) - math.degrees(
                math.atan2(Z_tgt[k].imag, Z_tgt[k].real)
            )
            ph_err = ((ph_err + 180.0) % 360.0) - 180.0
            J_rows.append(10.0 * ln10_20 * np.real(ratio))
            r_vals.append(10.0 * db_err)
            J_rows.append(1.0 * rad2deg * np.imag(ratio))
            r_vals.append(1.0 * ph_err)

    if not J_rows:
        return delta_th.copy()
    J_mat = np.vstack(J_rows)
    r_vec = np.array(r_vals, dtype=float)
    H = J_mat.T @ J_mat
    lam = 0.50 * float(np.trace(H)) / 12.0 + 120.0
    dth12 = -np.linalg.solve(H + lam * np.eye(12), J_mat.T @ r_vec)
    mx = float(np.max(np.abs(dth12)))
    if mx > 0.15:
        dth12 *= 0.15 / mx
    th_out = delta_th.copy()
    th_out[:12] += step_scale * dth12
    th_out[12:] = 0.0
    return _project_residual_cone_17d(th_out, Kg_d, Kd_d, Gm_d)


# ---------------------------------------------------------------------------
# Suite 4: Residual 17D Chains for Voluntary, Helmet 5.7 Hz, & C1 Shift (Run 0..5)
# ---------------------------------------------------------------------------
def _fft_bandpass_rms(sig: np.ndarray, dt: float, f_lo: float, f_hi: float) -> float:
    if len(sig) < 16:
        return 0.0
    s = sig - np.mean(sig)
    win = np.hanning(len(s))
    fr = np.fft.rfftfreq(len(s), d=dt)
    spec = np.fft.rfft(s * win)
    spec[(fr < f_lo) | (fr > f_hi)] = 0.0
    bp = np.fft.irfft(spec, n=len(s)) / max(1e-6, float(np.sqrt(np.mean(win ** 2))))
    return float(np.sqrt(np.mean(bp ** 2)))


def suite4_residual_chain_worker(task: dict) -> dict:
    case_name = task["case_name"]
    fx_omega = float(task["fx_omega_ref"])
    adapt_gain = float(task["adaptation_gain"])
    rls_cov0 = float(task.get("rls_cov_init", 6.0))
    rls_cmax = float(task.get("rls_cov_max", 30.0))

    th = np.zeros(17, dtype=float)
    P_cur = None
    runs = []

    for r_idx in range(6):
        t0 = time.time()
        presc = None
        is_helmet = case_name.startswith("4B_Helmet")
        is_vol = case_name == "4A_Vol_PitchExt50_and_Yaw50"
        is_shift = case_name == "4C_C1_Shift_Protraction_2cm"

        if is_helmet:
            duration, dt, urg0, w_tr = 3.0, 0.01, 0.65, 0.0
            ts_gp = np.linspace(0.0, duration + 0.05, 306)
            env = 0.5 * (1.0 - np.cos(np.pi * np.clip(ts_gp / 0.25, 0.0, 1.0)))
            gp = 0.008 * env * np.sin(2.0 * math.pi * 5.7 * ts_gp)
            presc = {"gndpitch": make_spline(ts_gp, gp)}
        elif is_vol:
            duration, dt, urg0, w_tr = 3.4, 0.01, 0.0, 0.0
        elif is_shift:
            duration, dt, urg0, w_tr = 1.8, 0.01, 0.0, 1.0
        else:
            raise ValueError(case_name)

        model, controller, state, manager = init_adaptive_kuo_model(
            urgency=urg0,
            w_translation=w_tr,
            theta_init=th,
            P_init=P_cur,
            enable_adaptation=(r_idx > 0),
            use_lip_reflex_law=True,
            use_residual_lip_law=True,
            enable_extended_17d_lip=True,
            fx_omega_ref=fx_omega,
            adaptation_gain=adapt_gain,
            rls_cov_init=rls_cov0,
            rls_cov_max=rls_cmax,
            rls_forgetting_rate=0.90,
            prescribed_coords=presc,
            helmet_and_fatigue=is_helmet,
        )
        cs = model.getCoordinateSet()
        cp1, cp2 = cs.get("pitch1"), cs.get("pitch2")
        cy1, cy2 = cs.get("yaw1"), cs.get("yaw2")
        c1, sp = model.getBodySet().get("cerv1"), model.getBodySet().get("spine")
        p0_c1, s0_sp = c1.getTransformInGround(state).p(), sp.getTransformInGround(state).p()
        dx0 = float(p0_c1.get(0) - s0_sp.get(0))
        p_urg = controller.updPropertyByName("urgency")

        t_now = 0.0
        st1 = st2 = False
        ts, pitches, ref_pitches, yaws, ref_yaws, ap_cms, cones = [], [], [], [], [], [], []
        aborted = False
        abort_reason = ""

        while t_now < duration - 1e-9:
            if is_vol:
                if not st1 and t_now >= 0.25 - 1e-9:
                    osim.PropertyHelper.setValueDouble(1.0, p_urg)
                    set_ctrl_vec3(controller, "desired_rotation_vec", (0.0, 0.0, math.radians(50.0)))
                    st1 = True
                if not st2 and t_now >= 1.80 - 1e-9:
                    set_ctrl_vec3(controller, "desired_rotation_vec", (0.0, math.radians(50.0), 0.0))
                    st2 = True
            elif is_helmet:
                if not st1 and t_now >= 0.25 - 1e-9:
                    set_ctrl_vec3(controller, "desired_rotation_vec", (0.0, 0.0, math.radians(35.0)))
                    st1 = True
                if not st2 and t_now >= 1.65 - 1e-9:
                    set_ctrl_vec3(controller, "desired_rotation_vec", (0.0, 0.0, 0.0))
                    st2 = True
            elif is_shift:
                if not st1 and t_now >= 0.15 - 1e-9:
                    set_ctrl_vec3(controller, "desired_translation_vec", (0.020, 0.0, 0.0))
                    osim.PropertyHelper.setValueDouble(0.55, p_urg)
                    st1 = True

            t_next = min(t_now + dt, duration)
            try:
                state = manager.integrate(t_next)
                model.realizeVelocity(state)
            except Exception as e:
                aborted = True
                abort_reason = str(e).splitlines()[0]
                break
            t_now = t_next
            ts.append(t_now)
            pitches.append(math.degrees(cp1.getValue(state) + cp2.getValue(state)))
            ref_pitches.append(math.degrees(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_rot_z")))
            yaws.append(math.degrees(cy1.getValue(state) + cy2.getValue(state)))
            ref_yaws.append(math.degrees(model.getStateVariableValue(state, f"{CTRL_PATH}/traj_rot_y")))
            ap_cms.append(100.0 * (float(c1.getTransformInGround(state).p().get(0) - sp.getTransformInGround(state).p().get(0)) - dx0))
            cones.append(read_out_double(controller, "dbg_upright_cone_margin", state))

        th_end = read_out_vec(controller, "adapt_theta", state)
        P_end = _read_P_state(model, state, dim=17)
        if r_idx > 0 and not aborted:
            th = th_end.copy()
            P_cur = P_end

        t_np = np.array(ts, dtype=float)
        p_np = np.array(pitches, dtype=float)
        rp_np = np.array(ref_pitches, dtype=float)
        y_np = np.array(yaws, dtype=float)
        ap_np = np.array(ap_cms, dtype=float)

        rec: Dict[str, Any] = {
            "run": r_idx,
            "aborted": aborted,
            "abort_reason": abort_reason,
            "min_cone_margin": round(float(min(cones)) if cones else 0.0, 4),
            "theta_norm": round(float(np.linalg.norm(th_end)), 4),
            "theta_12_16": [round(float(x), 3) for x in th_end[12:17]],
            "wall_s": round(time.time() - t0, 2),
        }
        if is_vol:
            m_p = (t_np >= 0.25) & (t_np <= 1.80)
            m_p_ss = (t_np >= 1.55) & (t_np <= 1.80)
            m_y_ss = t_np >= 3.15
            max_p = float(np.max(p_np[m_p])) if np.any(m_p) else 0.0
            ss_p = float(np.mean(p_np[m_p_ss])) if np.any(m_p_ss) else 0.0
            ss_y = float(np.mean(y_np[m_y_ss])) if np.any(m_y_ss) else 0.0
            rec.update({
                "pitch_max_deg": round(max_p, 2),
                "pitch_ss_deg": round(ss_p, 2),
                "pitch_ovs_deg": round(max(0.0, max_p - 50.0), 2),
                "yaw_ss_deg": round(ss_y, 2),
                "yaw_ss_err_deg": round(abs(50.0 - ss_y), 2),
                "trace": {"t": ts, "pitch": pitches, "yaw": yaws} if r_idx in (0, 5) else None,
            })
        elif is_helmet:
            m_post = t_np >= 0.25
            err_np = p_np - rp_np
            track_rmse = float(np.sqrt(np.mean((err_np[m_post]) ** 2))) if np.any(m_post) else 0.0
            bp_ring = _fft_bandpass_rms(err_np[m_post], dt, 4.0, 8.0) if np.any(m_post) else 0.0
            max_p = float(np.max(p_np)) if len(p_np) else 0.0
            rec.update({
                "max_pitch_deg": round(max_p, 2),
                "ovs_vs_tgt_deg": round(max(0.0, max_p - 35.0), 2),
                "track_rmse_deg": round(track_rmse, 3),
                "ring_4_8hz_rms_deg": round(bp_ring, 4),
            })
        elif is_shift:
            ss_ap = float(np.mean(ap_np[-15:])) if len(ap_np) else 0.0
            rec.update({
                "final_ap_cm": round(ss_ap, 3),
                "shift_err_cm": round(abs(2.0 - ss_ap), 3),
                "max_abs_pitch_deg": round(float(np.max(np.abs(p_np))) if len(p_np) else 0.0, 2),
                "trace": {"t": ts, "ap_cm": ap_cms} if r_idx in (0, 5) else None,
            })
        runs.append(rec)
    return {"case_name": case_name, "fx_omega_ref": fx_omega, "runs": runs}


# ---------------------------------------------------------------------------
# Plotting Helper
# ---------------------------------------------------------------------------
def build_summary_figure(data: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Immediate Check (AP Retraction dyn_osc=False vs True)
    ax = axes[0, 0]
    s1_rows = [r for r in data["suite1_osc_shift"] if r["case_id"] == "AP_Retraction_-1.5cm"]
    for row in s1_rows:
        tr = row["trace"]
        lbl = f"dyn_osc={row['dyn_osc']} (max|P|={row['max_abs_pitch_deg']:.2f}°, leak={row['max_osc_accel_leak']:.1e})"
        col = "#dc2626" if row["dyn_osc"] else "#0284c7"
        ls = "--" if row["dyn_osc"] else "-"
        ax.plot(tr["t"], tr["pitch"], color=col, linestyle=ls, lw=2.2, label=lbl)
    ax.axhline(0.0, color="#64748b", lw=0.9, ls=":")
    ax.set_title("A. Immediate Check: C1 Retraction (-1.5 cm) Pitch Leak vs 72-Muscle Torque", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Head Pitch [deg]")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.3, loc="upper right")

    # Panel B: 5-Run Adaptive Bode Trajectory from <5,000 Baseline (Mode A vs Mode B)
    ax = axes[0, 1]
    runs_a = data["suite3_adaptive_bode"]["mode_a_runs"]
    runs_b = data["suite3_adaptive_bode"]["mode_b_runs"]
    r_idx = [r["run"] for r in runs_a]
    if "apeo_total_score" in runs_a[0]:
        ax.plot(r_idx, [r["apeo_total_score"] for r in runs_a], "-d", color="#dc2626", lw=2.1, label="Mode A Residual APEO (starts @ <5k)")
    ax.plot(r_idx, [r["lat_total_score"] for r in runs_a], "-o", color="#0d9488", lw=2.3, label="Mode A Residual LatEC (starts @ <5k)")
    ax.plot(r_idx, [r["yaw_total_score"] for r in runs_a], "-s", color="#2563eb", lw=2.3, label="Mode A Residual YawMA (starts @ <5k)")
    ax.plot(r_idx, [r["total_score"] for r in runs_b["LatEC"]], "--^", color="#f59e0b", lw=1.9, label="Mode B Online LatEC (-> 0 space err)")
    ax.plot(r_idx, [r["total_score"] for r in runs_b["YawMA"]], "--v", color="#9333ea", lw=1.9, label="Mode B Online YawMA (-> 0 space err)")
    ax.set_yscale("log")
    ax.set_xticks(r_idx)
    ax.set_title("B. 5-Run Residual Adaptive Bodes (Run 0 = Calibrated <5k -> Runs 1..5)", fontweight="bold")
    ax.set_xlabel("Sequential Run Index (Run 0: delta_theta = 0)")
    ax.set_ylabel("Mid/High Multisine Bode Score (log scale)")
    ax.grid(alpha=0.28, which="both")
    ax.legend(fontsize=7.8, loc="best")

    # Panel C: 5-Run Residual 17D Cortical/Helmet/Nullspace Performance
    ax = axes[1, 0]
    c4a = data["suite4_residual"]["4A_Vol_PitchExt50_and_Yaw50"]["runs"]
    c4b_lo = data["suite4_residual"]["4B_Helmet_5p7Hz_fx14p5"]["runs"]
    c4b_hi = data["suite4_residual"]["4B_Helmet_5p7Hz_fx40"]["runs"]
    c4c = data["suite4_residual"]["4C_C1_Shift_Protraction_2cm"]["runs"]
    rx = [r["run"] for r in c4a]
    ax.plot(rx, [r["yaw_ss_err_deg"] for r in c4a], "-o", color="#2563eb", lw=2.2, label="4A Cortical +50° Yaw Offset [deg]")
    ax.plot(rx, [r["pitch_ovs_deg"] for r in c4a], "-d", color="#059669", lw=2.0, label="4A +50° Pitch Ext Overshoot [deg]")
    ax.plot(rx, [r["track_rmse_deg"] for r in c4b_lo], "--s", color="#ea580c", lw=1.9, label="4B Helmet+5.7Hz RMSE (fx=14.5) [deg]")
    ax.plot(rx, [r["track_rmse_deg"] for r in c4b_hi], "-^", color="#7c3aed", lw=2.1, label="4B Helmet+5.7Hz RMSE (fx=40.0) [deg]")
    ax2 = ax.twinx()
    ax2.plot(rx, [r["shift_err_cm"] for r in c4c], "-*", markersize=8, color="#dc2626", lw=2.1, label="4C Nullspace +2.0cm Shift Err [cm]")
    ax2.set_ylabel("C1 Shift Offset |2.0 - AP| [cm]", color="#dc2626")
    ax.set_xticks(rx)
    ax.set_title("C. 5-Run Residual 17D Adaptation (Cortical +5, Helmet 5.7 Hz, Shift)", fontweight="bold")
    ax.set_xlabel("Sequential Run Index")
    ax.set_ylabel("Attitude Offset / RMSE [deg]")
    ax.grid(alpha=0.28)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="upper right")

    # Panel D: tau_lead_pole & Reflex Lead Sensitivity on APEO 7.93 Hz & Total Score
    ax = axes[1, 1]
    s2 = data["suite2_lead_bode"]
    order_tags = [
        ("more_block_lead", "More Lead\n(10ms+zeros)"),
        ("tau_lead_10ms", "Fast Pole\n(10 ms)"),
        ("baseline_21ms", "Baseline\n(21 ms)"),
        ("tau_lead_45ms", "Slow Pole\n(45 ms)"),
        ("lead_comp_off", "Axonal Lead\nOFF"),
        ("less_hf_lead", "Less HF\nLead"),
    ]
    labels = [lbl for t, lbl in order_tags if t in s2["by_tag"] and "APEO" in s2["by_tag"][t]]
    apeo_scores = [s2["by_tag"][t]["APEO"]["total_score"] for t, _ in order_tags if t in s2["by_tag"] and "APEO" in s2["by_tag"][t]]
    ph79 = [s2["by_tag"][t]["APEO"]["freq_results"].get("7.927", {}).get("phase_err", float("nan")) for t, _ in order_tags if t in s2["by_tag"] and "APEO" in s2["by_tag"][t]]
    x = np.arange(len(labels))
    bars = ax.bar(x - 0.18, apeo_scores, width=0.35, color="#0284c7", label="APEO Total Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("APEO Total Score", color="#0284c7")
    ax_p = ax.twinx()
    ax_p.plot(x + 0.18, ph79, "-o", color="#dc2626", lw=2.2, label="7.93 Hz Phase Err (sim - tgt) [deg]")
    ax_p.axhline(0.0, color="#64748b", lw=0.8, ls="--")
    ax_p.set_ylabel("7.93 Hz Phase Error [deg] (+ = excess lead)", color="#dc2626")
    ax.set_title("D. tau_lead_pole & Reflex Lead Sweep on APEO (Excess Phase Lead Diagnosis)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for b, val in zip(bars, apeo_scores):
        ax.text(b.get_x() + b.get_width() / 2.0, val + max(apeo_scores) * 0.02, f"{val:.0f}", ha="center", va="bottom", fontsize=7.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_p.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    fig.tight_layout()
    os.makedirs(RES_DIR, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    os.makedirs(ART_DIR, exist_ok=True)
    shutil.copy2(OUT_PNG, os.path.join(ART_DIR, os.path.basename(OUT_PNG)))


# ---------------------------------------------------------------------------
# Main Parallel Orchestrator (max_workers = 8 to prevent cache thrashing)
# ---------------------------------------------------------------------------
def main() -> int:
    t_wall0 = time.time()
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)

    # 2-second fail-fast smoke check (catches any OpenSim property/inertia API errors immediately)
    _m_sm, _c_sm, _s_sm, _mgr_sm = init_adaptive_kuo_model(
        urgency=0.65, enable_adaptation=True, use_lip_reflex_law=True,
        use_residual_lip_law=True, enable_extended_17d_lip=True, helmet_and_fatigue=True,
    )
    _mgr_sm.integrate(0.02)
    print("[INFO] Fail-fast smoke check (helmet_and_fatigue + 17D residual): OK", flush=True)

    with open(os.path.join(LOGS_DIR, "standard_plot_summary.json"), encoding="utf-8") as f:
        base_bode = json.load(f)

    s1_tasks = [{"spec": sp, "dyn_osc": dyn} for sp in SHIFT_CASES for dyn in (False, True)]
    s2_configs = {
        "tau_lead_10ms": [("tau_lead_pole", "0.010")],
        "tau_lead_45ms": [("tau_lead_pole", "0.045")],
        "lead_comp_off": [("enable_lead_compensators", "false")],
        "more_block_lead": [("tau_lead_pole", "0.010"), ("z_phas", "0.015"), ("z_sc", "0.015"), ("z_ccr", "0.012")],
        "less_hf_lead": [("enable_lead_compensators", "false"), ("c_inert_sc", "0.10"), ("z_ccr", "0.001")],
    }
    s2_queue = [
        {"tag": tag, "mode": mode, "overrides": ov}
        for tag, ov in s2_configs.items()
        for mode in (("APEO", "LatEC", "YawMA") if tag in ("tau_lead_10ms", "tau_lead_45ms", "lead_comp_off") else ("APEO",))
    ]

    max_workers = 10
    print(f"[INFO] Launching Residual 17D & Lead-Pole verification ({len(s2_queue)} Suite 2 tasks) across max_workers={max_workers}...", flush=True)

    s1_results: List[dict] = []
    s2_results: List[dict] = []
    mode_b_chains: Dict[str, Any] = {}
    s4_chains: Dict[str, Any] = {}
    full15_r5: Dict[str, Any] = {}
    mode_a_runs: List[dict] = []

    def _assemble_and_save() -> dict:
        by_tag: Dict[str, Dict[str, Any]] = {"baseline_21ms": {}}
        for md in ("APEO", "LatEC", "YawMA"):
            ax_b = base_bode["axes"][md]
            by_tag["baseline_21ms"][md] = {
                "tag": "baseline_21ms",
                "mode": md,
                "aborted": ax_b["aborted"],
                "total_score": ax_b["total_score"],
                "classic_bode_score": ax_b["classic_bode_score"],
                "gain_loss_pts": ax_b["gain_loss_pts"],
                "phase_loss_pts": ax_b["phase_loss_pts"],
                "pitch_crosstalk_penalty": ax_b["pitch_crosstalk_penalty"],
                "hf_penalty": ax_b["hf_penalty"],
                "corr_vel": ax_b["corr_vel"],
                "post_pitch_dev_max_deg": ax_b["post_pitch_dev_max_deg"],
                "post_roll_max_deg": ax_b["post_roll_max_deg"],
                "freq_results": {
                    fk: {k: round(v, 3) if isinstance(v, float) else v for k, v in fv.items()}
                    for fk, fv in ax_b["frequencies"].items()
                },
            }
        for r2 in s2_results:
            by_tag.setdefault(r2["tag"], {})[r2["mode"]] = r2
        payload = {
            "wall_total_s": round(time.time() - t_wall0, 2),
            "suite1_osc_shift": sorted(s1_results, key=lambda x: (x["case_id"], int(x["dyn_osc"]))),
            "suite2_lead_bode": {"by_tag": by_tag},
            "suite3_adaptive_bode": {
                "mode_a_runs": mode_a_runs,
                "mode_b_runs": mode_b_chains,
                "full_15p8_run5_mode_a": full15_r5,
            },
            "suite4_residual": s4_chains,
        }
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return payload

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        # 1. Start Suite 4 chains (4) + Mode B chains (2) + Suite 1 fast jobs (8)
        long_futs = {}
        for md in ("LatEC", "YawMA"):
            long_futs[ex.submit(suite3_mode_b_chain_worker, {"mode": md})] = ("mode_b", md)
        for cname, fxw, ga in (
            ("4A_Vol_PitchExt50_and_Yaw50", 38.0, 22.0),
            ("4B_Helmet_5p7Hz_fx14p5", 14.5, 22.0),
            ("4B_Helmet_5p7Hz_fx40", 40.0, 22.0),
            ("4C_C1_Shift_Protraction_2cm", 25.0, 24.0),
        ):
            long_futs[ex.submit(suite4_residual_chain_worker, {
                "case_name": cname, "fx_omega_ref": fxw, "adaptation_gain": ga
            })] = ("suite4", cname)

        s1_futs = [ex.submit(suite1_shift_worker, t) for t in s1_tasks]

        # 2. Mode A sequential 3-axis loop (Runs 0..5) using 3 workers from delta_theta = 0
        th_a = np.zeros(17, dtype=float)
        for r_idx in range(6):
            f_apeo = ex.submit(suite3_adaptive_bode_worker, {
                "mode": "APEO", "theta_init": th_a.tolist(),
                "enable_adaptation": False, "full_15p8": False,
            })
            f_lat = ex.submit(suite3_adaptive_bode_worker, {
                "mode": "LatEC", "theta_init": th_a.tolist(),
                "enable_adaptation": False, "full_15p8": False,
            })
            f_yaw = ex.submit(suite3_adaptive_bode_worker, {
                "mode": "YawMA", "theta_init": th_a.tolist(),
                "enable_adaptation": False, "full_15p8": False,
            })
            # Fail-fast check on any long future that already errored
            for lf, (lkind, lkey) in list(long_futs.items()):
                if lf.done():
                    _ = lf.result()
            res_apeo = f_apeo.result()
            res_lat = f_lat.result()
            res_yaw = f_yaw.result()
            if (res_apeo["aborted"] or res_lat["aborted"] or res_yaw["aborted"]) and r_idx > 0:
                print(f"  [Mode A] Run {r_idx} aborted, retrying half-step from Run {r_idx - 1}", flush=True)
                th_prev = np.array(mode_a_runs[-1]["theta"], dtype=float)
                th_a = _project_residual_cone_17d(
                    0.5 * (th_prev + th_a),
                    np.array(res_lat["tensors"]["Kg_d"]),
                    np.array(res_lat["tensors"]["Kd_d"]),
                    np.array(res_lat["tensors"]["Gm_d"]),
                )
                res_apeo = suite3_adaptive_bode_worker({"mode": "APEO", "theta_init": th_a.tolist(), "enable_adaptation": False, "full_15p8": False})
                res_lat = suite3_adaptive_bode_worker({"mode": "LatEC", "theta_init": th_a.tolist(), "enable_adaptation": False, "full_15p8": False})
                res_yaw = suite3_adaptive_bode_worker({"mode": "YawMA", "theta_init": th_a.tolist(), "enable_adaptation": False, "full_15p8": False})

            yaw_f19 = res_yaw["freq_results"].get("1.9855", {})
            yaw_f28 = res_yaw["freq_results"].get("2.8742", {})
            rec_a = {
                "run": r_idx,
                "theta": [round(float(x), 4) for x in th_a],
                "apeo_total_score": res_apeo["total_score"],
                "apeo_classic_score": res_apeo["classic_bode_score"],
                "lat_total_score": res_lat["total_score"],
                "lat_classic_score": res_lat["classic_bode_score"],
                "lat_gain_pts": res_lat["gain_loss_pts"],
                "lat_phase_pts": res_lat["phase_loss_pts"],
                "lat_cone": res_lat["min_cone_margin"],
                "yaw_total_score": res_yaw["total_score"],
                "yaw_classic_score": res_yaw["classic_bode_score"],
                "yaw_gain_pts": res_yaw["gain_loss_pts"],
                "yaw_phase_pts": res_yaw["phase_loss_pts"],
                "yaw_1p99_db": yaw_f19.get("gain_db_diff"),
                "yaw_2p87_ph_err": yaw_f28.get("phase_err"),
                "yaw_cone": res_yaw["min_cone_margin"],
                "aborted": bool(res_apeo["aborted"] or res_lat["aborted"] or res_yaw["aborted"]),
            }
            mode_a_runs.append(rec_a)
            print(f"  [Mode A] Run {r_idx}: APEO={rec_a['apeo_total_score']:.1f}, LatEC={rec_a['lat_total_score']:.1f}, YawMA={rec_a['yaw_total_score']:.1f} (1.99Hz {rec_a['yaw_1p99_db']}dB, 2.87Hz {rec_a['yaw_2p87_ph_err']}d)", flush=True)
            if r_idx < 5:
                th_a = compute_mode_a_residual_step(th_a, res_apeo, res_lat, res_yaw, step_scale=0.45)

        _assemble_and_save()

        # 3. Collect Suite 1 and submit Full 15.8s check on learned theta_5 + 11 Suite 2 jobs!
        for sf in s1_futs:
            s1_results.append(sf.result())
        print(f"  [Suite1] 8 OSC shift runs collected", flush=True)
        _assemble_and_save()

        r5_full_futs = {
            ex.submit(suite3_adaptive_bode_worker, {
                "mode": md, "theta_init": th_a.tolist(),
                "enable_adaptation": False, "full_15p8": True,
            }): md
            for md in ("APEO", "LatEC", "YawMA")
        }
        s2_futs = [ex.submit(suite2_bode_worker, item) for item in s2_queue]

        for fut, (kind, key) in long_futs.items():
            res = fut.result()
            if kind == "mode_b":
                mode_b_chains[key] = res["runs"]
                print(f"  [Mode B Chain] {key}: Run0={res['runs'][0]['total_score']:.1f} -> Run5={res['runs'][-1]['total_score']:.1f}", flush=True)
            else:
                s4_chains[key] = res
                print(f"  [Suite4 Chain] {key}: done", flush=True)
            _assemble_and_save()

        for fut in s2_futs:
            res2 = fut.result()
            s2_results.append(res2)
            print(f"  [Suite2] {res2['tag']} {res2['mode']}: score={res2['total_score']:.1f} ({res2['wall_s']}s)", flush=True)
            _assemble_and_save()

        for fut, md in r5_full_futs.items():
            full15_r5[md] = _strip_heavy_bode(fut.result())
            print(f"  [Full15.8 Run5] {md}: score={full15_r5[md]['total_score']:.1f}", flush=True)
            _assemble_and_save()

    payload = _assemble_and_save()
    build_summary_figure(payload)
    print(f"[DONE] Saved {OUT_JSON} and {OUT_PNG} in {payload['wall_total_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
