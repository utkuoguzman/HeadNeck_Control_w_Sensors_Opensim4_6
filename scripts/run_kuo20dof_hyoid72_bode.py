#!/usr/bin/env python3
"""Full 15.8 s 3-Axis Bode Benchmark on HYOID_HeadNeckNeural_Model_Kuo20DOF.osim (72 HYOID Muscles).

Compares tau_lead_pole = 0.021 s vs 0.045 s on the uncoupled 20-DOF spine against:
  - 6-DOF HYOID_HeadNeckNeural_Model_KuoLigaments.osim (baseline_21ms & tau_lead_45ms)
  - Human experimental Bode targets (APEO, LatEC, YawMA)

Uses exact coordinate-free SO(3) skull-to-spine relative orientation (matching
pitch1+pitch2, roll1+roll2, yaw1+yaw2 within 0.005 deg) and the exact same
multisine inputs and scoring equations as scripts/generate_standard_plot.py.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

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
import matplotlib.ticker as ticker
import numpy as np
import opensim as osim

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import CANONICAL_TARGETS, ensure_libraries_loaded
from scripts.generate_standard_plot import apply_cli_overrides_and_inspect
from scripts.run_roll_yaw_baseline import (
    _read_csv_cols,
    build_c2_multisine_spline,
    get_latec_amplitudes,
    get_yawma_amplitudes_deg,
    load_aligned_data,
)
from scripts.tune_roll_and_yaw import build_c2_zero_offset_spline_yaw

MODEL_20DOF_PATH = os.environ.get("KUO20_MODEL_PATH") or os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF.osim")
ART_DIR = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae"
OUT_JSON = os.path.join(_ROOT, "logs", "kuo20dof_hyoid72_bode_summary.json")
OUT_PNG = os.path.join(_ROOT, "results", "kuo20dof_hyoid72_bode_comparison.png")

BASE_COORDS = {"gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz"}
EYE_COORDS = {
    "r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc",
    "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc",
}

# Literature-grounded physiological cervical coupling tolerances (Ishii 2004/2006, Panjabi 2001, Anderst 2015):
# - C0-C1: contralateral (~4.1 deg coupled lateral bend in axial rotation; ~0.2 deg rot in lateral bend)
# - C1-C2: contralateral (~3.8 deg coupled lateral bend in axial rotation; ~17.1 deg rot in lateral bend)
# - C2-C7: ipsilateral 45-deg facet coupling (~1.2-5.4 deg coupled lateral bend / ~1.6-5.7 deg coupled axial rot per level)
PHYSIOLOGICAL_COUPLING_TOL: Dict[str, Dict[str, float]] = {
    "sagittal": {"roll_floor": 0.5, "yaw_floor": 0.5},
    "coronal": {"yaw_frac": 0.30, "yaw_floor": 1.5, "yaw_cap": 3.0, "pitch_frac": 0.12, "pitch_floor": 0.8, "pitch_cap": 1.5},
    "axial": {"roll_frac": 0.25, "roll_floor": 1.5, "roll_cap": 3.0, "pitch_frac": 0.12, "pitch_floor": 0.8, "pitch_cap": 1.5},
}


def _crosstalk_penalty_with_tol(
    mode: str,
    pitch_deg: float,
    roll_deg: float,
    yaw_deg: float,
) -> Tuple[float, Dict[str, float]]:
    if mode in ("APEO", "PitchMA"):
        tol_r = PHYSIOLOGICAL_COUPLING_TOL["sagittal"]["roll_floor"]
        tol_y = PHYSIOLOGICAL_COUPLING_TOL["sagittal"]["yaw_floor"]
        pen = 100.0 * (max(0.0, roll_deg - tol_r) ** 2 + max(0.0, yaw_deg - tol_y) ** 2)
        return pen, {"tol_roll_deg": round(tol_r, 3), "tol_yaw_deg": round(tol_y, 3)}
    if mode in ("LatEC", "RollEC", "RollEC_T1"):
        c = PHYSIOLOGICAL_COUPLING_TOL["coronal"]
        tol_y = min(c["yaw_cap"], max(c["yaw_floor"], c["yaw_frac"] * abs(roll_deg)))
        tol_p = min(c["pitch_cap"], max(c["pitch_floor"], c["pitch_frac"] * abs(roll_deg)))
        pen = 100.0 * (max(0.0, pitch_deg - tol_p) ** 2 + max(0.0, yaw_deg - tol_y) ** 2)
        return pen, {"tol_pitch_deg": round(tol_p, 3), "tol_yaw_deg": round(tol_y, 3)}
    c = PHYSIOLOGICAL_COUPLING_TOL["axial"]
    tol_r = min(c["roll_cap"], max(c["roll_floor"], c["roll_frac"] * abs(yaw_deg)))
    tol_p = min(c["pitch_cap"], max(c["pitch_floor"], c["pitch_frac"] * abs(yaw_deg)))
    pen = 100.0 * (max(0.0, pitch_deg - tol_p) ** 2 + max(0.0, roll_deg - tol_r) ** 2)
    return pen, {"tol_pitch_deg": round(tol_p, 3), "tol_roll_deg": round(tol_r, 3)}


def _mat33_np(R) -> np.ndarray:
    return np.array([[float(R.get(r, c)) for c in range(3)] for r in range(3)], dtype=float)


def _so3_log_vec(dR: np.ndarray) -> np.ndarray:
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(dR)) - 1.0)))
    ang = math.acos(tr)
    if ang < 1e-8:
        return 0.5 * np.array([
            dR[2, 1] - dR[1, 2],
            dR[0, 2] - dR[2, 0],
            dR[1, 0] - dR[0, 1],
        ], dtype=float)
    s = ang / (2.0 * math.sin(ang))
    return s * np.array([
        dR[2, 1] - dR[1, 2],
        dR[0, 2] - dR[2, 0],
        dR[1, 0] - dR[0, 1],
    ], dtype=float)


def _unwrap_deg(series_deg: np.ndarray) -> np.ndarray:
    return np.degrees(np.unwrap(np.radians(series_deg)))


def _build_t1_pivot_splines(
    axis: str,
    freqs: np.ndarray,
    amps_rad: np.ndarray,
    phases: np.ndarray,
    delay: float,
    ramp_duration: float,
    target_time: float,
    p_t1: Tuple[float, float, float] = (-0.0543, 0.3670, 0.0),
    spline_dt: float = 0.0025,
) -> Dict[str, Any]:
    """Build C^2 multisine rotation spline around T1 (cerv7) with zero T1 translation."""
    theta_spline, _ = build_c2_zero_offset_spline_yaw(
        freqs, amps_rad, phases, delay, ramp_duration, target_time, spline_dt=spline_dt
    )
    x0, y0, z0 = float(p_t1[0]), float(p_t1[1]), float(p_t1[2])
    n_knots = theta_spline.getSize()
    tx_spline = osim.SimmSpline()
    ty_spline = osim.SimmSpline()
    tz_spline = osim.SimmSpline()
    for i_k in range(n_knots):
        t_k = float(theta_spline.getX(i_k))
        th = float(theta_spline.getY(i_k))
        c_th = math.cos(th)
        s_th = math.sin(th)
        if axis == "pitch":
            tx_k = x0 - (x0 * c_th - y0 * s_th)
            ty_k = y0 - (x0 * s_th + y0 * c_th)
            tx_spline.addPoint(t_k, tx_k)
            ty_spline.addPoint(t_k, ty_k)
        elif axis == "roll":
            ty_k = y0 - (y0 * c_th - z0 * s_th)
            tz_k = z0 - (y0 * s_th + z0 * c_th)
            ty_spline.addPoint(t_k, ty_k)
            tz_spline.addPoint(t_k, tz_k)
        else:
            raise ValueError(f"Unsupported T1 pivot axis: {axis}")
    if axis == "pitch":
        return {"gndpitch": theta_spline, "spine_tx": tx_spline, "spine_ty": ty_spline}
    return {"gndroll": theta_spline, "spine_ty": ty_spline, "spine_tz": tz_spline}


def run_kuo20_axis_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    max_wall_s = None
    if len(task) == 6:
        tag, mode, overrides, pert_duration_override, return_traces, max_wall_s = task
    elif len(task) == 5:
        tag, mode, overrides, pert_duration_override, return_traces = task
    elif len(task) == 4:
        tag, mode, overrides, pert_duration_override = task
        return_traces = False
    else:
        tag, mode, overrides = task
        pert_duration_override = 15.0
        return_traces = False
    t0 = time.time()
    ensure_libraries_loaded()

    active_model_path = os.environ.get("KUO20_MODEL_PATH") or MODEL_20DOF_PATH
    model = osim.Model(active_model_path)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        ctrl = model.updControllerSet().get(i)
        if ctrl.getConcreteClassName() == "FixationController":
            ctrl.set_enabled(False)
        elif ctrl.getConcreteClassName() == "HeadNeckNeuralController":
            controller = ctrl
    if controller is None:
        raise RuntimeError("HeadNeckNeuralController not found in Kuo20DOF model")

    bool_state, false_booleans, bool_banner = apply_cli_overrides_and_inspect(controller, overrides)

    # Hard neck-only isolation: keep GVS, auditory, visual fusion, and eye-head synergy OFF
    for _off_prop in (
        "enable_gvs",
        "enable_auditory_fusion",
        "enable_visual_fusion",
        "enable_eye_afferents",
        "enable_eye_head_synergy",
        "enable_gaze_ray_priority",
    ):
        if controller.hasProperty(_off_prop):
            osim.PropertyHelper.setValueBool(False, controller.updPropertyByName(_off_prop))
            bool_state[_off_prop] = False

    k_gamma_dyn_raw = osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn"))
    k_gamma_stat_raw = osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat"))
    fusimotor_on = bool_state["enable_fusimotor"]
    k_gdyn_eff = min(max(k_gamma_dyn_raw, 0.0), 1.0) if fusimotor_on else 0.0
    k_gstat_eff = min(max(k_gamma_stat_raw, 0.0), 1.0) if fusimotor_on else 0.0

    for eye_c in EYE_COORDS:
        if model.getCoordinateSet().contains(eye_c):
            c = model.updCoordinateSet().get(eye_c)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)

    zero_func = osim.Constant(0.0)
    for coord_name in BASE_COORDS:
        c = model.updCoordinateSet().get(coord_name)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(zero_func)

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

    delay = 0.8
    ramp_duration = 1.5
    if pert_duration_override is None or (isinstance(pert_duration_override, str) and pert_duration_override.lower() == "auto"):
        pert_duration = 20.8 if mode in ("LatEC", "RollEC", "RollEC_T1") else 15.0
    elif isinstance(pert_duration_override, str) and pert_duration_override.lower() == "fast":
        pert_duration = 12.5 if mode in ("LatEC", "RollEC", "RollEC_T1") else 9.7
    else:
        pert_duration = float(pert_duration_override)
    if max_wall_s is None:
        max_wall_s = 1600.0 if pert_duration <= 14.5 else (1900.0 if pert_duration <= 16.0 else 2500.0)
    else:
        max_wall_s = float(max_wall_s)
    target_time = delay + pert_duration  # 21.6 s (LatEC/RollEC) or 15.8 s (APEO/PitchMA/YawMA)

    prescribed_dict: Dict[str, Any] = {}
    if mode == "APEO":
        ordered_targets = sorted(CANONICAL_TARGETS, key=lambda x: x[0])
        freqs = np.array([t[0] for t in ordered_targets], dtype=float)
        tgt_gains = np.array([t[1] for t in ordered_targets], dtype=float)
        tgt_phases = np.array([t[2] for t in ordered_targets], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_input_unit = np.array([0.0215 * (0.835 / f) / math.sqrt(K) for f in freqs], dtype=float)
        amps_sim_unit = amps_input_unit.copy()
        ms_spline, _ = build_c2_multisine_spline(freqs, amps_sim_unit, phases, delay, ramp_duration, target_time)
        prescribed_dict = {"spine_tx": ms_spline}
    elif mode == "LatEC":
        df_lat, _ = load_aligned_data()
        freqs = np.array(df_lat["Frequency_Hz"], dtype=float)
        tgt_gains = np.array(df_lat["Exp_Roll_Gain_deg_per_m"], dtype=float)
        tgt_phases = np.array(df_lat["Exp_Roll_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_input_unit = np.array(get_latec_amplitudes(freqs), dtype=float)
        amps_sim_unit = amps_input_unit.copy()
        ms_spline, _ = build_c2_multisine_spline(freqs, amps_sim_unit, phases, delay, ramp_duration, target_time)
        prescribed_dict = {"spine_tz": ms_spline}
    elif mode == "YawMA":
        _, df_yaw = load_aligned_data()
        freqs = np.array(df_yaw["Frequency_Hz"], dtype=float)
        tgt_gains = np.array(df_yaw["Exp_Yaw_Gain_deg_per_deg"], dtype=float)
        tgt_phases = np.array(df_yaw["Exp_Yaw_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_input_unit = np.array(get_yawma_amplitudes_deg(freqs), dtype=float)
        amps_sim_unit = np.radians(amps_input_unit)
        ms_spline, _ = build_c2_zero_offset_spline_yaw(freqs, amps_sim_unit, phases, delay, ramp_duration, target_time)
        prescribed_dict = {"gndyaw": ms_spline}
    elif mode == "PitchMA":
        df_pitch = _read_csv_cols(
            os.path.join(_ROOT, "extracted_data", "Happee_2023", "PitchMA_Fig8", "aligned_PitchMA_Pitch_data.csv")
        )
        freqs = np.array(df_pitch["Frequency_Hz"], dtype=float)
        tgt_gains = np.array(df_pitch["Exp_Pitch_Gain_deg_per_deg"], dtype=float)
        tgt_phases = np.array(df_pitch["Exp_Pitch_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_input_unit = np.array([3.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
        amps_sim_unit = np.radians(amps_input_unit)
        prescribed_dict = _build_t1_pivot_splines("pitch", freqs, amps_sim_unit, phases, delay, ramp_duration, target_time)
    elif mode == "RollEC":
        df_roll = _read_csv_cols(
            os.path.join(_ROOT, "extracted_data", "Happee_2023", "RollEC_Fig7", "aligned_RollEC_Roll_data.csv")
        )
        freqs = np.array(df_roll["Frequency_Hz"], dtype=float)
        tgt_gains = np.array(df_roll["Exp_Roll_Gain_deg_per_deg"], dtype=float)
        tgt_phases = np.array(df_roll["Exp_Roll_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_input_unit = np.array([2.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
        amps_sim_unit = np.radians(amps_input_unit)
        ms_spline, _ = build_c2_zero_offset_spline_yaw(freqs, amps_sim_unit, phases, delay, ramp_duration, target_time)
        prescribed_dict = {"gndroll": ms_spline}
    elif mode == "RollEC_T1":
        df_roll = _read_csv_cols(
            os.path.join(_ROOT, "extracted_data", "Happee_2023", "RollEC_Fig7", "aligned_RollEC_Roll_data.csv")
        )
        freqs = np.array(df_roll["Frequency_Hz"], dtype=float)
        tgt_gains = np.array(df_roll["Exp_Roll_Gain_deg_per_deg"], dtype=float)
        tgt_phases = np.array(df_roll["Exp_Roll_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_input_unit = np.array([2.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
        amps_sim_unit = np.radians(amps_input_unit)
        prescribed_dict = _build_t1_pivot_splines("roll", freqs, amps_sim_unit, phases, delay, ramp_duration, target_time)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    pert_coords = []
    for cname, sp in prescribed_dict.items():
        cp = model.updCoordinateSet().get(cname)
        cp.set_locked(False)
        cp.setDefaultIsPrescribed(True)
        cp.setPrescribedFunction(sp)
        pert_coords.append(cp)

    state = model.initSystem()
    for c in neck_coords:
        c.setIsPrescribed(state, False)
    for cp in pert_coords:
        cp.setSpeedValue(state, 0.0)

    model.realizePosition(state)
    skull = model.getBodySet().get("skull")
    spine = model.getBodySet().get("spine")
    R_sp0 = _mat33_np(spine.getTransformInGround(state).R())
    R_sk0 = _mat33_np(skull.getTransformInGround(state).R())
    R_ts0 = R_sp0.T @ R_sk0

    q = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/obs_q{idx}", q.get(idx))

    for sv in (
        "rot_err_int_x",
        "rot_err_int_y",
        "rot_err_int_z",
        "vol_filt_pos_x",
        "vol_filt_pos_y",
        "vol_filt_pos_z",
    ):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/{sv}", 0.0)

    # Read each muscle's calibrated default_activation (20-DOF 72-muscle u0)
    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        name = m.getName()
        if name.startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation"))) if m.hasProperty("default_activation") else 0.030
        m.setActivation(state, a0)
        gd0 = 100.0 * k_gdyn_eff * (0.25 + 0.75 * a0)
        gs0 = 100.0 * k_gstat_eff * a0
        fdyn0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fstat0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        m.setStateVariableValue(state, "spindle/dynamic_activation", fdyn0)
        m.setStateVariableValue(state, "spindle/static_activation", fstat0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fdyn_{name}", fdyn0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fstat_{name}", fstat0)

    model.equilibrateMuscles(state)

    manager = osim.Manager(model)
    manager.setWriteToStorage(False)
    manager.setPerformAnalyses(False)
    manager.setIntegratorMethod(5)  # SemiExplicitEuler2
    manager.setIntegratorAccuracy(float(os.environ.get("KUO20_INTEGRATOR_ACC", "1e-4")))
    manager.setIntegratorMinimumStepSize(1e-4)
    manager.setIntegratorMaximumStepSize(float(os.environ.get("KUO20_INTEGRATOR_DTMAX", "0.001")))

    state.setTime(0.0)
    manager.initialize(state)

    live_streamer = None
    if os.environ.get("KUO20_LIVE_VIEW") == "1":
        from scripts.live_sim_viewer import LiveSimStreamer
        live_streamer = LiveSimStreamer(
            model, controller,
            run_name=f"{tag}_{mode}",
            model_path=active_model_path,
            port=int(os.environ.get("KUO20_LIVE_PORT", "8765")),
        )
        live_streamer.push(state, force=True)

    coord_tx = model.getCoordinateSet().get("spine_tx")
    coord_tz = model.getCoordinateSet().get("spine_tz")
    coord_gndpitch = model.getCoordinateSet().get("gndpitch")
    coord_gndroll = model.getCoordinateSet().get("gndroll")
    coord_gndyaw = model.getCoordinateSet().get("gndyaw")

    step = 0.005
    current_time = 0.0
    t_list, p_list, r_list, yr_list, yg_list, pg_list, rg_list, pert_list = [], [], [], [], [], [], [], []
    max_q_deg = 0.0
    aborted = False
    abort_time_s = float(target_time)
    abort_reason = ""

    while current_time < target_time - 1e-12:
        if (time.time() - t0) > max_wall_s:
            aborted = True
            abort_time_s = float(current_time)
            abort_reason = f"wall_timeout_{max_wall_s:.0f}s_at_{current_time:.2f}s"
            break
        current_time = min(current_time + step, target_time)
        try:
            state = manager.integrate(current_time)
            model.realizePosition(state)
        except Exception as e:
            aborted = True
            abort_time_s = float(current_time)
            abort_reason = str(e).splitlines()[0]
            break

        if live_streamer is not None:
            live_streamer.push(state)

        R_sp = _mat33_np(spine.getTransformInGround(state).R())
        R_sk = _mat33_np(skull.getTransformInGround(state).R())
        w_vec = _so3_log_vec((R_sp.T @ R_sk) @ R_ts0.T)
        w_glob = _so3_log_vec(R_sk @ R_sk0.T)
        p_deg = math.degrees(float(w_vec[2]))
        r_deg = math.degrees(float(w_vec[0]))
        y_rel_deg = math.degrees(float(w_vec[1]))
        p_glob_deg = math.degrees(float(w_glob[2]))
        r_glob_deg = math.degrees(float(w_glob[0]))
        gnd_p_deg = math.degrees(coord_gndpitch.getValue(state))
        gnd_r_deg = math.degrees(coord_gndroll.getValue(state))
        gnd_y_deg = math.degrees(coord_gndyaw.getValue(state))
        y_glob_deg = gnd_y_deg + y_rel_deg

        for c in neck_coords:
            max_q_deg = max(max_q_deg, abs(math.degrees(float(c.getValue(state)))))

        if mode == "APEO":
            pert_val = coord_tx.getValue(state)
        elif mode == "LatEC":
            pert_val = coord_tz.getValue(state)
        elif mode == "PitchMA":
            pert_val = gnd_p_deg
        elif mode in ("RollEC", "RollEC_T1"):
            pert_val = gnd_r_deg
        else:
            pert_val = gnd_y_deg

        t_list.append(current_time)
        p_list.append(p_deg)
        r_list.append(r_deg)
        yr_list.append(y_rel_deg)
        yg_list.append(y_glob_deg)
        pg_list.append(p_glob_deg)
        rg_list.append(r_glob_deg)
        pert_list.append(pert_val)

        if mode == "APEO":
            if p_deg < -36.75 or p_deg > 54.0 or abs(r_deg) > 29.25 or abs(y_rel_deg) > 48.75:
                aborted = True
                abort_time_s = float(current_time)
                abort_reason = f"t={current_time:.2f}s p={p_deg:+.2f} r={r_deg:+.2f} y={y_rel_deg:+.2f}"
                break
        else:
            if abs(p_deg) > 45.0 or abs(r_deg) > 35.0 or abs(y_rel_deg) > 48.0:
                aborted = True
                abort_time_s = float(current_time)
                abort_reason = f"t={current_time:.2f}s p={p_deg:+.2f} r={r_deg:+.2f} y={y_rel_deg:+.2f}"
                break

    if live_streamer is not None:
        live_streamer.push(state, force=True)
        live_streamer.close()

    t_arr = np.array(t_list, dtype=float)
    p_arr = _unwrap_deg(np.array(p_list, dtype=float)) if len(p_list) else np.array([], dtype=float)
    r_arr = _unwrap_deg(np.array(r_list, dtype=float)) if len(r_list) else np.array([], dtype=float)
    yaw_rel_arr = _unwrap_deg(np.array(yr_list, dtype=float)) if len(yr_list) else np.array([], dtype=float)
    yaw_glob_arr = _unwrap_deg(np.array(yg_list, dtype=float)) if len(yg_list) else np.array([], dtype=float)
    pitch_glob_arr = _unwrap_deg(np.array(pg_list, dtype=float)) if len(pg_list) else np.array([], dtype=float)
    roll_glob_arr = _unwrap_deg(np.array(rg_list, dtype=float)) if len(rg_list) else np.array([], dtype=float)

    if mode == "APEO":
        main_arr = -p_arr
    elif mode == "LatEC":
        main_arr = -r_arr
    elif mode == "PitchMA":
        main_arr = pitch_glob_arr
    elif mode in ("RollEC", "RollEC_T1"):
        main_arr = roll_glob_arr
    else:
        main_arr = yaw_glob_arr

    eval_start_time = 5.0
    m_quiet = t_arr <= delay
    m_post = t_arr >= eval_start_time
    n_post = int(np.sum(m_post))

    quiet_main_max = float(np.max(np.abs(main_arr[m_quiet] - main_arr[0]))) if np.any(m_quiet) else 0.0
    full_pitch_dev_max = float(np.max(np.abs(p_arr - p_arr[0]))) if len(p_arr) else 0.0
    full_roll_max = float(np.max(np.abs(r_arr))) if len(r_arr) else 0.0
    full_yaw_rel_max = float(np.max(np.abs(yaw_rel_arr))) if len(yaw_rel_arr) else 0.0

    post_pitch_dev_max = float(np.max(np.abs(p_arr[m_post] - p_arr[0]))) if np.any(m_post) else full_pitch_dev_max
    post_roll_max = float(np.max(np.abs(r_arr[m_post]))) if np.any(m_post) else full_roll_max
    post_yaw_rel_max = float(np.max(np.abs(yaw_rel_arr[m_post]))) if np.any(m_post) else full_yaw_rel_max

    freq_results: Dict[str, Any] = {}
    hf_noise_rms = 0.0
    hf_peak_hz = 0.0
    hf_peak_amp_degs = 0.0
    hf_gt8p5_rms_degs = 0.0
    sig_vel_rms_degs = 0.0
    hf_gt8p5_rel_pct = 100.0
    hf_gt8p5_early3s_degs = 0.0
    hf_gt8p5_last3s_degs = 0.0
    hf_gt8p5_end_peak_degs = 0.0
    end_vel_resid_rms_degs = 0.0
    end_crosstalk_vel_rms_degs = 0.0
    cross_vel_rms_degs = 0.0
    corr_vel = 0.0
    hf_penalty = 0.0
    pitch_crosstalk_penalty = 0.0
    tol_dict: Dict[str, float] = {}
    gain_loss_pts = 0.0
    phase_loss_pts = 0.0
    classic_score = 0.0
    traces_out: Dict[str, Any] = {}

    if aborted or n_post < 50:
        progress = max(0.0, min(1.0, abort_time_s / target_time))
        classic_score = 6.0 * (200000.0 + (1.0 - progress) * 50000.0)
        pitch_crosstalk_penalty, tol_dict = _crosstalk_penalty_with_tol(
            mode, full_pitch_dev_max, full_roll_max, full_yaw_rel_max
        )
        total_score = classic_score + pitch_crosstalk_penalty
    else:
        t_fit = t_arr[m_post]
        t_rel = t_fit - delay
        y_fit_deg = main_arr[m_post]

        cols = [np.ones_like(t_fit), t_fit - eval_start_time]
        for k in range(K):
            omega_k = 2.0 * math.pi * float(freqs[k])
            psi_k = omega_k * t_rel + float(phases[k])
            cols.append(np.sin(psi_k))
            cols.append(np.cos(psi_k))
        A_mat = np.column_stack(cols)
        coeffs, _, _, _ = np.linalg.lstsq(A_mat, y_fit_deg, rcond=None)

        ref_fit = np.zeros_like(t_fit)
        sim_harm_fit = np.zeros_like(t_fit)
        for k in range(K):
            f_k = float(freqs[k])
            psi = 2.0 * np.pi * f_k * t_rel + float(phases[k])
            ref_fit += float(amps_input_unit[k]) * float(tgt_gains[k]) * np.sin(psi + math.radians(float(tgt_phases[k])))
            a_sin = float(coeffs[2 + 2 * k])
            b_cos = float(coeffs[2 + 2 * k + 1])
            sim_harm_fit += a_sin * np.sin(psi) + b_cos * np.cos(psi)

            amp_out_deg = math.hypot(a_sin, b_cos)
            sim_gain = amp_out_deg / float(amps_input_unit[k])
            raw_phase = math.degrees(math.atan2(b_cos, a_sin))
            tp = float(tgt_phases[k])
            ph_err = ((raw_phase - tp + 180.0) % 360.0) - 180.0
            db_err = 20.0 * math.log10(max(sim_gain, 1e-6) / float(tgt_gains[k]))

            g_pts = 100.0 * (db_err ** 2)
            p_pts = 1.0 * (ph_err ** 2)
            gain_loss_pts += g_pts
            phase_loss_pts += p_pts

            key_str = f"{f_k:.3f}" if mode == "APEO" else f"{f_k:.4f}"
            freq_results[key_str] = {
                "freq_hz": f_k,
                "sim_gain": round(sim_gain, 3),
                "target_gain": round(float(tgt_gains[k]), 3),
                "gain_db_diff": round(db_err, 3),
                "gain_loss_pts": round(g_pts, 2),
                "sim_phase": round(tp + ph_err, 2),
                "target_phase": round(tp, 2),
                "phase_err": round(ph_err, 2),
                "phase_loss_pts": round(p_pts, 2),
            }

        vel_actual = np.gradient(y_fit_deg, t_fit)
        vel_harm = np.gradient(sim_harm_fit, t_fit)
        vel_ref = np.gradient(ref_fit, t_fit)
        vel_resid = vel_actual - vel_harm
        sig_vel_rms_degs = float(np.sqrt(np.mean(vel_harm ** 2)))
        hf_noise_rms = float(np.sqrt(np.mean(vel_resid ** 2)))
        corr_vel = float(np.corrcoef(vel_actual, vel_ref)[0, 1]) if np.std(vel_actual) > 1e-6 else 0.0

        fft_freqs = np.fft.rfftfreq(len(vel_resid), d=step)
        V_resid_fft = np.fft.rfft(vel_resid - np.mean(vel_resid))
        fft_mag = (2.0 / max(1, len(vel_resid))) * np.abs(V_resid_fft)
        mask_fft = fft_freqs >= 0.5
        if np.any(mask_fft):
            idx_pk = int(np.argmax(fft_mag[mask_fft]))
            hf_peak_hz = float(fft_freqs[mask_fft][idx_pk])
            hf_peak_amp_degs = float(fft_mag[mask_fft][idx_pk])

        V_gt8p5 = V_resid_fft.copy()
        V_gt8p5[fft_freqs < 8.5] = 0.0
        v_gt8p5 = np.fft.irfft(V_gt8p5, n=len(vel_resid))
        n_win3 = min(len(v_gt8p5), max(1, int(round(3.0 / step))))
        hf_gt8p5_rms_degs = float(np.sqrt(np.mean(v_gt8p5 ** 2)))
        hf_gt8p5_rel_pct = 100.0 * hf_gt8p5_rms_degs / max(sig_vel_rms_degs, 0.5)
        hf_gt8p5_early3s_degs = float(np.sqrt(np.mean(v_gt8p5[:n_win3] ** 2)))
        hf_gt8p5_last3s_degs = float(np.sqrt(np.mean(v_gt8p5[-n_win3:] ** 2)))
        hf_gt8p5_end_peak_degs = float(np.max(np.abs(v_gt8p5[-n_win3:])))
        end_vel_resid_rms_degs = float(np.sqrt(np.mean(vel_resid[-n_win3:] ** 2)))

        dp_post = np.gradient(p_arr[m_post], t_fit)
        dr_post = np.gradient(r_arr[m_post], t_fit)
        dy_post = np.gradient(yaw_rel_arr[m_post], t_fit)
        if mode in ("APEO", "PitchMA"):
            cross_vel_sq = dr_post ** 2 + dy_post ** 2
        elif mode in ("LatEC", "RollEC", "RollEC_T1"):
            cross_vel_sq = dp_post ** 2 + dy_post ** 2
        else:
            cross_vel_sq = dp_post ** 2 + dr_post ** 2
        cross_vel_rms_degs = float(np.sqrt(np.mean(cross_vel_sq)))
        end_crosstalk_vel_rms_degs = float(np.sqrt(np.mean(cross_vel_sq[-n_win3:])))

        if return_traces:
            traces_out = {
                "t_post": np.round(t_fit, 4).tolist(),
                "main_post": np.round(y_fit_deg, 4).tolist(),
                "vel_actual": np.round(vel_actual, 3).tolist(),
                "vel_harm": np.round(vel_harm, 3).tolist(),
                "vel_resid": np.round(vel_resid, 3).tolist(),
                "p_rel_post": np.round(p_arr[m_post] - p_arr[0], 4).tolist(),
                "r_rel_post": np.round(r_arr[m_post], 4).tolist(),
                "y_rel_post": np.round(yaw_rel_arr[m_post], 4).tolist(),
                "fft_freqs": np.round(fft_freqs, 4).tolist(),
                "fft_mag": np.round(fft_mag, 4).tolist(),
            }

        classic_score = gain_loss_pts + phase_loss_pts
        pitch_crosstalk_penalty, tol_dict = _crosstalk_penalty_with_tol(
            mode, post_pitch_dev_max, post_roll_max, post_yaw_rel_max
        )
        if mode == "APEO":
            hf_penalty = 5.0 * (hf_noise_rms ** 2)
        else:
            hf_penalty = 25.0 * (hf_noise_rms ** 2)
        total_score = classic_score + pitch_crosstalk_penalty + hf_penalty

    out = {
        "tag": tag,
        "mode": mode,
        "aborted": aborted,
        "abort_time_s": round(abort_time_s, 2),
        "abort_reason": abort_reason,
        "false_booleans": false_booleans,
        "bool_banner": bool_banner,
        "classic_bode_score": round(classic_score, 2),
        "pitch_crosstalk_penalty": round(pitch_crosstalk_penalty, 2),
        "total_score": round(total_score, 2),
        "gain_loss_pts": round(gain_loss_pts, 2),
        "phase_loss_pts": round(phase_loss_pts, 2),
        "hf_penalty": round(hf_penalty, 2),
        "hf_noise_rms": round(hf_noise_rms, 3),
        "hf_peak_hz": round(hf_peak_hz, 3),
        "hf_peak_amp_degs": round(hf_peak_amp_degs, 3),
        "hf_gt8p5_rms_degs": round(hf_gt8p5_rms_degs, 3),
        "sig_vel_rms_degs": round(sig_vel_rms_degs, 3),
        "hf_gt8p5_rel_pct": round(hf_gt8p5_rel_pct, 2),
        "hf_gt8p5_early3s_degs": round(hf_gt8p5_early3s_degs, 3),
        "hf_gt8p5_last3s_degs": round(hf_gt8p5_last3s_degs, 3),
        "hf_gt8p5_end_peak_degs": round(hf_gt8p5_end_peak_degs, 3),
        "end_vel_resid_rms_degs": round(end_vel_resid_rms_degs, 3),
        "cross_vel_rms_degs": round(cross_vel_rms_degs, 3),
        "end_crosstalk_vel_rms_degs": round(end_crosstalk_vel_rms_degs, 3),
        "corr_vel": round(corr_vel, 4),
        "quiet_main_max_deg": round(quiet_main_max, 4),
        "post_pitch_dev_max_deg": round(post_pitch_dev_max, 3),
        "post_roll_max_deg": round(post_roll_max, 3),
        "post_yaw_rel_max_deg": round(post_yaw_rel_max, 3),
        "crosstalk_tol_deg": tol_dict,
        "max_joint_q_deg": round(max_q_deg, 2),
        "freq_results": freq_results,
        "wall_s": round(time.time() - t0, 2),
    }
    if return_traces:
        out["traces"] = traces_out
    return out


def build_comparison_figure(payload: Dict[str, Any]) -> None:
    by_tag = payload["by_tag"]
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 12.0), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    series_specs = [
        ("exp", "Human Exp Target", "k--", "#111827", "o", 2.2),
        ("kuo6_tau45ms", "6-DOF KuoLigaments (tau=0.045s)", "-.", "#0284c7", "^", 1.9),
        ("kuo20_tau21ms", "20-DOF HYOID-72 (tau=0.021s)", ":", "#ea580c", "s", 2.0),
        ("kuo20_tau45ms", "20-DOF HYOID-72 (tau=0.045s)", "-", "#16a34a", "D", 2.3),
    ]
    axis_meta = [
        ("APEO", "APEO Head Pitch vs Spine X (deg/m)", ".3f"),
        ("LatEC", "LatEC Head Roll vs Spine Z (deg/m)", ".2f"),
        ("YawMA", "YawMA Global Yaw vs Trunk Yaw (deg/deg)", ".2f"),
    ]

    for row_idx, (md, title_base, f_fmt) in enumerate(axis_meta):
        ax_g = axes[row_idx, 0]
        ax_p = axes[row_idx, 1]

        ref_dict = by_tag["kuo20_tau45ms"][md]["freq_results"] or by_tag["kuo6_tau45ms"][md]["freq_results"]
        keys = sorted(ref_dict.keys(), key=lambda s: float(s))
        freqs = np.array([ref_dict[k]["freq_hz"] for k in keys], dtype=float)
        tgt_g = np.array([ref_dict[k]["target_gain"] for k in keys], dtype=float)
        tgt_p = np.array([ref_dict[k]["target_phase"] for k in keys], dtype=float)

        ax_g.plot(freqs, tgt_g, "k--o", lw=2.1, ms=5.5, label="Human Exp Target")
        ax_p.plot(freqs, tgt_p, "k--o", lw=2.1, ms=5.5, label="Human Exp Target")

        for tag, lbl_base, ls, col, mk, lw in series_specs[1:]:
            rec = by_tag[tag][md]
            lbl = f"{lbl_base} [{rec['total_score']:.0f}]" if not rec["aborted"] else f"{lbl_base} [ABORT {rec['abort_time_s']}s]"
            if not rec["aborted"] and rec["freq_results"]:
                g_vals = [rec["freq_results"][k]["sim_gain"] for k in keys]
                p_vals = [rec["freq_results"][k]["sim_phase"] for k in keys]
                ax_g.plot(freqs, g_vals, linestyle=ls, marker=mk, color=col, lw=lw, ms=5.0, label=lbl)
                ax_p.plot(freqs, p_vals, linestyle=ls, marker=mk, color=col, lw=lw, ms=5.0, label=lbl)
            else:
                ax_g.plot([], [], linestyle=ls, marker=mk, color=col, lw=lw, label=lbl)

        for ax, ylab, sub_t in (
            (ax_g, f"Gain ({'deg/m' if md != 'YawMA' else 'deg/deg'})", f"{title_base} — Gain"),
            (ax_p, "Phase (deg)", f"{title_base} — Phase"),
        ):
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.minorticks_off()
            ax.set_xticks(freqs)
            ax.set_xticklabels([f"{f:{f_fmt}}" for f in freqs], fontsize=8.0)
            ax.set_ylabel(ylab, fontweight="bold")
            ax.set_title(sub_t, fontweight="bold", fontsize=10.5)
            ax.grid(True, alpha=0.28)
            ax.legend(fontsize=7.6, loc="best")
            if row_idx == 2:
                ax.set_xlabel("Frequency (Hz)", fontweight="bold")

    fig.suptitle(
        "20-DOF Spine (72 HYOID Muscles, 12 Kuo AF Discs + 67 Ligaments, Viscous-Only Bushings) vs 6-DOF Baseline",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    os.makedirs(ART_DIR, exist_ok=True)
    shutil.copy2(OUT_PNG, os.path.join(ART_DIR, os.path.basename(OUT_PNG)))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-view", action="store_true", help="Stream a single local Bode mode live to localhost viewer")
    ap.add_argument("--mode", default="APEO", choices=("APEO", "LatEC", "YawMA", "PitchMA", "RollEC", "RollEC_T1"))
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--live-port", type=int, default=8765)
    args = ap.parse_args()

    if args.live_view:
        from scripts.live_sim_viewer import ensure_viewer_server
        if args.model_path:
            os.environ["KUO20_MODEL_PATH"] = os.path.abspath(args.model_path)
        os.environ["KUO20_LIVE_VIEW"] = "1"
        os.environ["KUO20_LIVE_PORT"] = str(args.live_port)
        ensure_viewer_server(port=args.live_port, open_browser=True)
        res = run_kuo20_axis_worker(("live", args.mode, []))
        print(f"[LIVE BODE {args.mode}] score={res['total_score']:.2f} aborted={res['aborted']} wall={res['wall_s']}s", flush=True)
        return 0

    t_wall0 = time.time()
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    # Load existing 6-DOF baseline_21ms & tau_lead_45ms references verbatim
    with open(os.path.join(_ROOT, "logs", "adaptive_and_lead_verification.json"), encoding="utf-8") as f:
        s2_6dof = json.load(f)["suite2_lead_bode"]["by_tag"]

    tasks: List[Tuple[str, str, List[Tuple[str, str]]]] = [
        ("kuo20_tau21ms", md, [("tau_lead_pole", "0.021")])
        for md in ("APEO", "LatEC", "YawMA")
    ] + [
        ("kuo20_tau45ms", md, [("tau_lead_pole", "0.045")])
        for md in ("APEO", "LatEC", "YawMA")
    ]

    print(f"[INFO] Launching {len(tasks)} full 15.8 s 20-DOF HYOID-72 Bode simulations...", flush=True)
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for res in pool.map(run_kuo20_axis_worker, tasks):
            results.append(res)
            print(
                f"  [{res['tag']} {res['mode']}] score={res['total_score']:.2f} "
                f"(G={res['gain_loss_pts']:.1f}, P={res['phase_loss_pts']:.1f}, aborted={res['aborted']}, wall={res['wall_s']}s)",
                flush=True,
            )

    by_tag: Dict[str, Dict[str, Any]] = {
        "kuo6_tau21ms": s2_6dof["baseline_21ms"],
        "kuo6_tau45ms": s2_6dof["tau_lead_45ms"],
    }
    for r in results:
        by_tag.setdefault(r["tag"], {})[r["mode"]] = r

    payload = {
        "wall_total_s": round(time.time() - t_wall0, 2),
        "model": os.path.relpath(MODEL_20DOF_PATH, _ROOT),
        "by_tag": by_tag,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    build_comparison_figure(payload)
    print(f"[DONE] Saved {OUT_JSON} and {OUT_PNG} in {payload['wall_total_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
