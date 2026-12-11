#!/usr/bin/env python3
"""Export OpenSim .mot files, Bode plots, full operational-vs-outside (>8.5 Hz) FFT frequency
content plots, and Vol3D 3D tracking + diagnostic plots for all 6 modes of a Kuo20DOF champion.

Strict visual-off isolation on all 6 modes (FixationController disabled, visual fusion OFF,
eye DOFs locked, eye muscles setAppliesForce=False).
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
import numpy as np
import opensim as osim
from scipy.spatial.transform import Rotation as Rot

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import CANONICAL_TARGETS, ensure_libraries_loaded
from scripts.export_and_plot_5axis_clean_kuo20 import (
    build_c2_multisine_with_settle,
    build_t1_pivot_with_settle,
)
from scripts.generate_standard_plot import apply_cli_overrides_and_inspect
from scripts.run_kuo20dof_hyoid72_bode import (
    ART_DIR,
    BASE_COORDS,
    EYE_COORDS,
    MODEL_20DOF_PATH,
    _crosstalk_penalty_with_tol,
    _mat33_np,
    _set_des_rot_deg_vol,
    _so3_log_vec,
    _unwrap_deg,
)
from scripts.run_roll_yaw_baseline import (
    _read_csv_cols,
    get_latec_amplitudes,
    get_yawma_amplitudes_deg,
    load_aligned_data,
)

ALL_5_MODES = ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC")
ALL_6_MODES = ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC", "Vol3D")
DEFAULT_CHAMP = os.path.join(_ROOT, "logs", "kuo20_v2p4_vol6_champion.json")


def _to_overrides(params: Dict[str, Any]) -> List[Tuple[str, str]]:
    out = []
    for k, v in params.items():
        if isinstance(v, bool):
            out.append((k, "true" if v else "false"))
        elif k == "premotor_allocator_mode":
            out.append((k, str(int(v))))
        else:
            out.append((k, f"{float(v):.12g}"))
    return out


def _write_mot(mot_path: str, title: str, coord_names: List[str], rows: List[List[float]]) -> None:
    os.makedirs(os.path.dirname(mot_path), exist_ok=True)
    cols = ["time"] + coord_names
    with open(mot_path, "w", encoding="utf-8") as fm:
        fm.write(
            f"{title}\nversion=1\nnRows={len(rows)}\nnColumns={len(cols)}\n"
            f"inDegrees=yes\nendheader\n"
        )
        fm.write("\t".join(cols) + "\n")
        for row in rows:
            fm.write("\t".join(f"{v:.8f}" for v in row) + "\n")


def _export_one_bode(args: Tuple[str, Dict[str, Any], str, str, str]) -> Dict[str, Any]:
    mode, params, model_path, mot_dir, mot_prefix = args
    t0 = time.time()
    ensure_libraries_loaded()

    model = osim.Model(model_path)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        c = model.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif "HeadNeckNeuralController" in c.getConcreteClassName():
            controller = c
    if controller is None:
        raise RuntimeError("HeadNeckNeuralController not found")

    overrides = _to_overrides(params)
    apply_cli_overrides_and_inspect(controller, overrides)
    for _off in (
        "enable_gvs", "enable_auditory_fusion", "enable_visual_fusion",
        "enable_eye_afferents", "enable_eye_head_synergy", "enable_gaze_ray_priority",
    ):
        if controller.hasProperty(_off):
            osim.PropertyHelper.setValueBool(False, controller.updPropertyByName(_off))
    if controller.hasProperty("urgency"):
        osim.PropertyHelper.setValueDouble(0.0, controller.updPropertyByName("urgency"))

    k_gdyn_eff = float(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn")))
    k_gstat_eff = float(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat")))

    cs = model.updCoordinateSet()
    for eye_c in EYE_COORDS:
        if cs.contains(eye_c):
            ce = cs.get(eye_c)
            ce.setDefaultValue(0.0)
            ce.setDefaultLocked(True)
    zero_func = osim.Constant(0.0)
    for cname in BASE_COORDS:
        cb = cs.get(cname)
        cb.set_locked(False)
        cb.setDefaultIsPrescribed(True)
        cb.setPrescribedFunction(zero_func)

    skip = BASE_COORDS | EYE_COORDS
    neck_coords = []
    coord_objs, coord_names, coord_is_ang = [], [], []
    for ci in range(cs.getSize()):
        cc = cs.get(ci)
        coord_objs.append(cc)
        coord_names.append(cc.getName())
        coord_is_ang.append(cc.getMotionType() == osim.Coordinate.Rotational)
        if cc.getName() not in skip:
            cc.set_locked(False)
            cc.setDefaultLocked(False)
            cc.setDefaultIsPrescribed(False)
            neck_coords.append(cc)

    delay = 0.8
    ramp_up = 2.0
    pert_dur = 20.8
    ramp_dn = 1.5
    post_hold = 1.5
    t_bode_end = delay + pert_dur
    t_sim_end = t_bode_end + ramp_dn + post_hold

    if mode == "APEO":
        ordered = sorted(CANONICAL_TARGETS, key=lambda x: x[0])
        freqs = np.array([t[0] for t in ordered], dtype=float)
        tgt_g = np.array([t[1] for t in ordered], dtype=float)
        tgt_p = np.array([t[2] for t in ordered], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array([0.0215 * (0.835 / f) / math.sqrt(K) for f in freqs], dtype=float)
        presc = {"spine_tx": build_c2_multisine_with_settle(freqs, amps_in, phases, delay, ramp_up, pert_dur, ramp_dn, post_hold, False)}
    elif mode == "LatEC":
        df_lat, _ = load_aligned_data()
        freqs = np.array(df_lat["Frequency_Hz"], dtype=float)
        tgt_g = np.array(df_lat["Exp_Roll_Gain_deg_per_m"], dtype=float)
        tgt_p = np.array(df_lat["Exp_Roll_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array(get_latec_amplitudes(freqs), dtype=float)
        presc = {"spine_tz": build_c2_multisine_with_settle(freqs, amps_in, phases, delay, ramp_up, pert_dur, ramp_dn, post_hold, False)}
    elif mode == "YawMA":
        _, df_yaw = load_aligned_data()
        freqs = np.array(df_yaw["Frequency_Hz"], dtype=float)
        tgt_g = np.array(df_yaw["Exp_Yaw_Gain_deg_per_deg"], dtype=float)
        tgt_p = np.array(df_yaw["Exp_Yaw_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array(get_yawma_amplitudes_deg(freqs), dtype=float)
        presc = {"gndyaw": build_c2_multisine_with_settle(freqs, np.radians(amps_in), phases, delay, ramp_up, pert_dur, ramp_dn, post_hold, True)}
    elif mode == "PitchMA":
        df_p = _read_csv_cols(os.path.join(_ROOT, "extracted_data", "Happee_2023", "PitchMA_Fig8", "aligned_PitchMA_Pitch_data.csv"))
        freqs = np.array(df_p["Frequency_Hz"], dtype=float)
        tgt_g = np.array(df_p["Exp_Pitch_Gain_deg_per_deg"], dtype=float)
        tgt_p = np.array(df_p["Exp_Pitch_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array([3.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
        presc = build_t1_pivot_with_settle("pitch", freqs, np.radians(amps_in), phases, delay, ramp_up, pert_dur, ramp_dn, post_hold)
    elif mode == "RollEC":
        df_r = _read_csv_cols(os.path.join(_ROOT, "extracted_data", "Happee_2023", "RollEC_Fig7", "aligned_RollEC_Roll_data.csv"))
        freqs = np.array(df_r["Frequency_Hz"], dtype=float)
        tgt_g = np.array(df_r["Exp_Roll_Gain_deg_per_deg"], dtype=float)
        tgt_p = np.array(df_r["Exp_Roll_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array([2.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
        presc = {"gndroll": build_c2_multisine_with_settle(freqs, np.radians(amps_in), phases, delay, ramp_up, pert_dur, ramp_dn, post_hold, True)}
    else:
        raise ValueError(mode)

    pert_coords = []
    for cname, sp in presc.items():
        cp = cs.get(cname)
        cp.set_locked(False)
        cp.setDefaultIsPrescribed(True)
        cp.setPrescribedFunction(sp)
        pert_coords.append(cp)

    state = model.initSystem()
    for nc in neck_coords:
        nc.setIsPrescribed(state, False)
    for cp in pert_coords:
        cp.setSpeedValue(state, 0.0)
    model.realizePosition(state)

    skull = model.getBodySet().get("skull")
    spine = model.getBodySet().get("spine")
    R_sp0 = _mat33_np(spine.getTransformInGround(state).R())
    R_sk0 = _mat33_np(skull.getTransformInGround(state).R())
    R_ts0 = R_sp0.T @ R_sk0
    q_init = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/obs_q{idx}", q_init.get(idx))
    for sv in ("rot_err_int_x", "rot_err_int_y", "rot_err_int_z", "vol_filt_pos_x", "vol_filt_pos_y", "vol_filt_pos_z"):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/{sv}", 0.0)

    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        name = m.getName()
        if name.startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation"))) if m.hasProperty("default_activation") else 0.03
        m.setActivation(state, a0)
        gd0 = 100.0 * k_gdyn_eff * (0.25 + 0.75 * a0)
        gs0 = 100.0 * k_gstat_eff * a0
        fd0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fs0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        m.setStateVariableValue(state, "spindle/dynamic_activation", fd0)
        m.setStateVariableValue(state, "spindle/static_activation", fs0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fdyn_{name}", fd0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fstat_{name}", fs0)
    model.equilibrateMuscles(state)

    mgr = osim.Manager(model)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.setIntegratorAccuracy(float(os.environ.get("KUO20_INTEGRATOR_ACC", "1e-3")))
    mgr.setIntegratorMinimumStepSize(1e-4)
    mgr.setIntegratorMaximumStepSize(float(os.environ.get("KUO20_INTEGRATOR_DTMAX", "0.001")))
    state.setTime(0.0)
    mgr.initialize(state)

    c_gy = cs.get("gndyaw")
    step = 0.005
    t_now = 0.0
    t_list, p_list, r_list, yr_list, yg_list, pg_list, rg_list = [], [], [], [], [], [], []
    mot_rows = []

    def rec_frame(t_v, st):
        R_sp = _mat33_np(spine.getTransformInGround(st).R())
        R_sk = _mat33_np(skull.getTransformInGround(st).R())
        wv = _so3_log_vec((R_sp.T @ R_sk) @ R_ts0.T)
        wg = _so3_log_vec(R_sk @ R_sk0.T)
        yr = math.degrees(float(wv[1]))
        t_list.append(t_v)
        p_list.append(math.degrees(float(wv[2])))
        r_list.append(math.degrees(float(wv[0])))
        yr_list.append(yr)
        yg_list.append(math.degrees(c_gy.getValue(st)) + yr)
        pg_list.append(math.degrees(float(wg[2])))
        rg_list.append(math.degrees(float(wg[0])))
        mot_rows.append([t_v] + [math.degrees(c.getValue(st)) if ia else c.getValue(st) for c, ia in zip(coord_objs, coord_is_ang)])

    rec_frame(0.0, state)
    while t_now < t_sim_end - 1e-12:
        t_now = min(t_now + step, t_sim_end)
        state = mgr.integrate(t_now)
        model.realizePosition(state)
        rec_frame(t_now, state)

    mot_path = os.path.join(mot_dir, f"{mot_prefix}_{mode}.mot")
    mot_rows_out = mot_rows[::4]  # 50 Hz clean OpenSim playback
    if mot_rows and mot_rows_out[-1][0] < mot_rows[-1][0] - 1e-12:
        mot_rows_out.append(mot_rows[-1])
    _write_mot(mot_path, f"{mot_prefix}_{mode}", coord_names, mot_rows_out)

    t_arr = np.asarray(t_list, dtype=float)
    p_arr = _unwrap_deg(np.asarray(p_list, dtype=float))
    r_arr = _unwrap_deg(np.asarray(r_list, dtype=float))
    yr_arr = _unwrap_deg(np.asarray(yr_list, dtype=float))
    pg_arr = _unwrap_deg(np.asarray(pg_list, dtype=float))
    rg_arr = _unwrap_deg(np.asarray(rg_list, dtype=float))
    yg_arr = _unwrap_deg(np.asarray(yg_list, dtype=float))
    main_arr = {"APEO": -p_arr, "LatEC": -r_arr, "PitchMA": pg_arr, "RollEC": rg_arr, "YawMA": yg_arr}[mode]

    m_post = (t_arr >= 5.0) & (t_arr <= t_bode_end + 1e-9)
    t_fit = t_arr[m_post]
    t_rel = t_fit - delay
    y_fit = main_arr[m_post]
    post_p_dev = float(np.max(np.abs(p_arr[m_post] - p_arr[0])))
    post_r_max = float(np.max(np.abs(r_arr[m_post])))
    post_y_max = float(np.max(np.abs(yr_arr[m_post])))

    cols_lst = [np.ones_like(t_fit), t_fit - 5.0]
    for k in range(K):
        psi_k = 2.0 * np.pi * freqs[k] * t_rel + phases[k]
        cols_lst.append(np.sin(psi_k))
        cols_lst.append(np.cos(psi_k))
    coeffs, _, _, _ = np.linalg.lstsq(np.column_stack(cols_lst), y_fit, rcond=None)

    sim_g, sim_p = [], []
    sim_harm = np.zeros_like(t_fit)
    g_pts, p_pts = 0.0, 0.0
    for k in range(K):
        psi = 2.0 * np.pi * freqs[k] * t_rel + phases[k]
        a_s, b_c = float(coeffs[2 + 2 * k]), float(coeffs[2 + 2 * k + 1])
        sim_harm += a_s * np.sin(psi) + b_c * np.cos(psi)
        sg = math.hypot(a_s, b_c) / float(amps_in[k])
        rp = math.degrees(math.atan2(b_c, a_s))
        tp = float(tgt_p[k])
        pe = ((rp - tp + 180.0) % 360.0) - 180.0
        db = 20.0 * math.log10(max(sg, 1e-6) / float(tgt_g[k]))
        g_pts += 100.0 * (db ** 2)
        p_pts += 1.0 * (pe ** 2)
        sim_g.append(sg)
        sim_p.append(tp + pe)

    v_full = np.gradient(main_arr, t_arr)
    v_act = np.gradient(y_fit, t_fit)
    v_h = np.gradient(sim_harm, t_fit)
    v_res = v_act - v_h
    sig_vel_rms = float(np.sqrt(np.mean(v_h ** 2)))

    fft_f = np.fft.rfftfreq(len(v_act), d=step)
    V_act_fft = np.fft.rfft(v_act - np.mean(v_act))
    V_res_fft = np.fft.rfft(v_res - np.mean(v_res))
    fft_act_m = (2.0 / len(v_act)) * np.abs(V_act_fft)
    fft_res_m = (2.0 / len(v_res)) * np.abs(V_res_fft)

    V_hf = V_res_fft.copy()
    V_hf[fft_f < 8.5] = 0.0
    v_hf = np.fft.irfft(V_hf, n=len(v_res))
    n3 = int(round(3.0 / step))
    hf8_all = float(np.sqrt(np.mean(v_hf ** 2)))
    hf8_rel_pct = 100.0 * hf8_all / max(sig_vel_rms, 0.5)
    hf_e = float(np.sqrt(np.mean(v_hf[:n3] ** 2)))
    hf_l = float(np.sqrt(np.mean(v_hf[-n3:] ** 2)))

    xt_pen, _ = _crosstalk_penalty_with_tol(mode, post_p_dev, post_r_max, post_y_max)
    hf_rel_ex = max(0.0, hf8_rel_pct - 5.0)
    hf_pen = 25.0 * (hf8_all ** 2) + 1.5 * (hf_rel_ex ** 2)
    total_score = g_pts + p_pts + xt_pen + hf_pen

    m_settle = t_arr >= (t_bode_end + ramp_dn + 0.3)
    settle_vel_rms = float(np.sqrt(np.mean(v_full[m_settle] ** 2)))

    return {
        "mode": mode,
        "mot_path": mot_path,
        "classic": round(g_pts + p_pts, 2),
        "total_score": round(total_score, 2),
        "xt_pts": round(xt_pen, 2),
        "hf_pts": round(hf_pen, 2),
        "gain_pts": round(g_pts, 2),
        "phase_pts": round(p_pts, 2),
        "sig_vel_rms": round(sig_vel_rms, 3),
        "hf8_all": round(hf8_all, 3),
        "hf8_rel_pct": round(hf8_rel_pct, 2),
        "hf8_early3s": round(hf_e, 3),
        "hf8_last3s": round(hf_l, 3),
        "settle_vel_rms": round(settle_vel_rms, 3),
        "freqs": freqs.tolist(),
        "tgt_g": tgt_g.tolist(),
        "tgt_p": tgt_p.tolist(),
        "sim_g": sim_g,
        "sim_p": sim_p,
        "t_arr": t_arr[::2].tolist(),
        "v_full": v_full[::2].tolist(),
        "t_fit": t_fit[::2].tolist(),
        "v_res": v_res[::2].tolist(),
        "fft_f": fft_f.tolist(),
        "fft_act_m": fft_act_m.tolist(),
        "fft_res_m": fft_res_m.tolist(),
        "wall_s": round(time.time() - t0, 2),
    }


def _export_vol3d(args: Tuple[Dict[str, Any], str, str, str]) -> Dict[str, Any]:
    params, model_path, mot_dir, mot_prefix = args
    t0 = time.time()
    ensure_libraries_loaded()

    model = osim.Model(model_path)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        c = model.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif "HeadNeckNeuralController" in c.getConcreteClassName():
            controller = c
    if controller is None:
        raise RuntimeError("HeadNeckNeuralController not found")

    apply_cli_overrides_and_inspect(controller, _to_overrides(params))
    for _off in (
        "enable_gvs", "enable_auditory_fusion", "enable_visual_fusion",
        "enable_eye_afferents", "enable_eye_head_synergy", "enable_gaze_ray_priority",
    ):
        if controller.hasProperty(_off):
            osim.PropertyHelper.setValueBool(False, controller.updPropertyByName(_off))
    osim.PropertyHelper.setValueBool(True, controller.updPropertyByName("enable_task_controller"))
    osim.PropertyHelper.setValueBool(True, controller.updPropertyByName("enable_size_principle_recruitment"))
    osim.PropertyHelper.setValueDouble(0.65, controller.updPropertyByName("urgency"))
    _set_des_rot_deg_vol(controller, 0.0, 0.0, 0.0)

    cs = model.updCoordinateSet()
    for eye_c in EYE_COORDS:
        if cs.contains(eye_c):
            ce = cs.get(eye_c)
            ce.setDefaultValue(0.0)
            ce.setDefaultLocked(True)
    zero_func = osim.Constant(0.0)
    for cname in BASE_COORDS:
        cb = cs.get(cname)
        cb.set_locked(False)
        cb.setDefaultIsPrescribed(True)
        cb.setPrescribedFunction(zero_func)

    skip = BASE_COORDS | EYE_COORDS
    neck_coords = []
    coord_objs, coord_names, coord_is_ang = [], [], []
    for ci in range(cs.getSize()):
        cc = cs.get(ci)
        coord_objs.append(cc)
        coord_names.append(cc.getName())
        coord_is_ang.append(cc.getMotionType() == osim.Coordinate.Rotational)
        if cc.getName() not in skip:
            cc.set_locked(False)
            cc.setDefaultLocked(False)
            cc.setDefaultIsPrescribed(False)
            neck_coords.append(cc)

    state = model.initSystem()
    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        mu = muscles.get(i)
        if mu.getName().startswith(("r_", "l_")):
            mu.setAppliesForce(state, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(mu.getPropertyByName("default_activation"))) if mu.hasProperty("default_activation") else 0.03
        mu.setActivation(state, a0)
    model.equilibrateMuscles(state)

    skull = model.getBodySet().get("skull")
    R_H0W = _mat33_np(skull.getTransformInGround(state).R())

    env_acc = float(os.environ.get("KUO20_INTEGRATOR_ACC", "1e-3"))
    vol_acc = 5e-4 if env_acc <= 2e-4 else 1e-3
    vol_dtmax = 0.001 if env_acc <= 2e-4 else 0.002

    mgr = osim.Manager(model)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.setIntegratorAccuracy(vol_acc)
    mgr.setIntegratorMaximumStepSize(vol_dtmax)
    mgr.initialize(state)

    def _wp_at(t_s: float) -> Tuple[float, float, float]:
        if t_s < 0.30:
            return (0.0, 0.0, 0.0)
        if t_s < 2.70:
            return (12.0, 30.0, 18.0)
        if t_s < 5.10:
            return (-10.0, -26.0, -14.0)
        return (0.0, 0.0, 0.0)

    sub_r_idx = [i for i, c in enumerate(neck_coords) if "roll" in c.getName()]
    sub_p_idx = [i for i, c in enumerate(neck_coords) if "pitch" in c.getName() and c.getName() != "C0_C1_pitch"]
    c12_idx = [i for i, c in enumerate(neck_coords) if c.getName() == "C1_C2_yaw"][0]
    c01_idx = [i for i, c in enumerate(neck_coords) if c.getName() == "C0_C1_pitch"][0]

    ts, des_list, plan_list, true_list, est_list = [], [], [], [], []
    om_vec_list, om_norm_list, err_pt, err_mh, e_int_list, c12_list, c01_list = [], [], [], [], [], [], []
    sub_r_hist, sub_p_hist, mot_rows = [], [], []
    mot_rows.append([0.0] + [math.degrees(c.getValue(state)) if ia else c.getValue(state) for c, ia in zip(coord_objs, coord_is_ang)])

    last_wp = (0.0, 0.0, 0.0)
    dt_samp = 0.01  # 100 Hz so Nyquist = 50 Hz for Vol3D FFT!
    for t_next in np.arange(dt_samp, 7.20 + 1e-9, dt_samp):
        wp = _wp_at(float(t_next))
        if wp != last_wp:
            _set_des_rot_deg_vol(controller, *wp)
            last_wp = wp
        state = mgr.integrate(float(t_next))
        model.realizeVelocity(state)

        R_HW = _mat33_np(skull.getTransformInGround(state).R())
        R_true_delta = R_HW @ R_H0W.T
        xi_true = np.rad2deg(Rot.from_matrix(R_true_delta).as_rotvec())
        xi_plan = np.rad2deg([
            float(controller.getStateVariableValue(state, "traj_rot_x")),
            float(controller.getStateVariableValue(state, "traj_rot_y")),
            float(controller.getStateVariableValue(state, "traj_rot_z")),
        ])
        q_obs = [float(controller.getStateVariableValue(state, f"obs_q{k}")) for k in range(4)]
        qn = math.sqrt(sum(x * x for x in q_obs))
        q_obs = [x / max(1e-9, qn) for x in q_obs]
        R_est = Rot.from_quat([q_obs[1], q_obs[2], q_obs[3], q_obs[0]]).as_matrix()
        xi_est = np.rad2deg(Rot.from_matrix(R_est @ R_H0W.T).as_rotvec())

        R_plan_delta = Rot.from_rotvec(np.deg2rad(xi_plan)).as_matrix()
        e_pt = float(np.rad2deg(np.linalg.norm(Rot.from_matrix(R_plan_delta.T @ R_true_delta).as_rotvec())))
        e_mh = float(np.rad2deg(np.linalg.norm(Rot.from_matrix(R_HW.T @ R_est).as_rotvec())))

        om_g = skull.getVelocityInGround(state).get(0)
        om_v = [math.degrees(float(om_g.get(k))) for k in range(3)]
        om_n = math.sqrt(sum(v * v for v in om_v))
        e_int = [
            float(controller.getStateVariableValue(state, "rot_err_int_x")),
            float(controller.getStateVariableValue(state, "rot_err_int_y")),
            float(controller.getStateVariableValue(state, "rot_err_int_z")),
        ]

        ts.append(float(t_next))
        des_list.append(list(wp))
        plan_list.append(xi_plan.tolist())
        true_list.append(xi_true.tolist())
        est_list.append(xi_est.tolist())
        om_vec_list.append(om_v)
        om_norm_list.append(om_n)
        err_pt.append(e_pt)
        err_mh.append(e_mh)
        e_int_list.append(e_int)
        c12_list.append(math.degrees(float(neck_coords[c12_idx].getValue(state))))
        c01_list.append(math.degrees(float(neck_coords[c01_idx].getValue(state))))
        sub_r_hist.append([math.degrees(float(neck_coords[i].getValue(state))) for i in sub_r_idx])
        sub_p_hist.append([math.degrees(float(neck_coords[i].getValue(state))) for i in sub_p_idx])
        if len(ts) % 2 == 0:
            mot_rows.append([float(t_next)] + [math.degrees(c.getValue(state)) if ia else c.getValue(state) for c, ia in zip(coord_objs, coord_is_ang)])

    mot_path = os.path.join(mot_dir, f"{mot_prefix}_Vol3D.mot")
    _write_mot(mot_path, f"{mot_prefix}_Vol3D", coord_names, mot_rows)

    t_arr = np.asarray(ts, dtype=float)
    tr_arr = np.asarray(true_list, dtype=float)
    pl_arr = np.asarray(plan_list, dtype=float)
    es_arr = np.asarray(est_list, dtype=float)
    om_vec = np.asarray(om_vec_list, dtype=float)
    om_arr = np.asarray(om_norm_list, dtype=float)
    ept_arr = np.asarray(err_pt, dtype=float)
    emh_arr = np.asarray(err_mh, dtype=float)
    sr_arr = np.asarray(sub_r_hist, dtype=float)
    sp_arr = np.asarray(sub_p_hist, dtype=float)
    ei_arr = np.asarray(e_int_list, dtype=float)

    def _geo_err(a, b):
        Ra = Rot.from_rotvec(np.deg2rad(a)).as_matrix()
        Rb = Rot.from_rotvec(np.deg2rad(b)).as_matrix()
        return float(np.rad2deg(np.linalg.norm(Rot.from_matrix(Ra.T @ Rb).as_rotvec())))

    m_ss1 = (t_arr >= 2.40) & (t_arr <= 2.68)
    m_ss2 = (t_arr >= 4.80) & (t_arr <= 5.08)
    m_ss3 = t_arr >= 6.90
    ss1, ss2, ss3 = tr_arr[m_ss1].mean(axis=0), tr_arr[m_ss2].mean(axis=0), tr_arr[m_ss3].mean(axis=0)
    pl1, es1 = pl_arr[m_ss1].mean(axis=0), es_arr[m_ss1].mean(axis=0)
    ei1 = ei_arr[m_ss1].mean(axis=0)
    e1, e2, e3 = _geo_err([12, 30, 18], ss1), _geo_err([-10, -26, -14], ss2), _geo_err([0, 0, 0], ss3)
    steady_err_pts = 45.0 * (e1**2 + e2**2 + 2.0 * (e3**2))

    m_h1 = (t_arr >= 1.65) & (t_arr <= 2.68)
    m_h2 = (t_arr >= 4.15) & (t_arr <= 5.05)
    m_h3 = t_arr >= 6.10
    p2p1 = max(float(tr_arr[m_h1, j].max() - tr_arr[m_h1, j].min()) for j in range(3))
    p2p2 = max(float(tr_arr[m_h2, j].max() - tr_arr[m_h2, j].min()) for j in range(3))
    p2p3 = max(float(tr_arr[m_h3, j].max() - tr_arr[m_h3, j].min()) for j in range(3))
    om1 = float(np.sqrt(np.mean(np.square(om_arr[m_h1]))))
    om2 = float(np.sqrt(np.mean(np.square(om_arr[m_h2]))))
    om3 = float(np.sqrt(np.mean(np.square(om_arr[m_h3]))))
    osc_settle_pts = 70.0 * (p2p1**2 + p2p2**2 + p2p3**2) + 1.0 * (om1**2 + om2**2 + om3**2)
    traj_rms = float(np.sqrt(np.mean(np.square(ept_arr[t_arr >= 0.30]))))
    traj_track_pts = 12.0 * (traj_rms**2)
    hold_sc = m_h1 | m_h2 | m_h3
    s_curve = max(
        float(np.max(np.abs(np.sum(np.abs(sr_arr[hold_sc]), axis=1) - np.abs(np.sum(sr_arr[hold_sc], axis=1))))),
        float(np.max(np.abs(np.sum(np.abs(sp_arr[hold_sc]), axis=1) - np.abs(np.sum(sp_arr[hold_sc], axis=1))))),
    )
    mh_rms = float(np.sqrt(np.mean(np.square(emh_arr[t_arr >= 0.30]))))
    kin_pts = 25.0 * (s_curve**2) + 30.0 * (mh_rms**2)
    tot_vol = steady_err_pts + osc_settle_pts + traj_track_pts + kin_pts

    # Vol3D frequency content (0 - 50 Hz) of 3D angular velocity vector norm
    fft_f = np.fft.rfftfreq(len(t_arr), d=dt_samp)
    fft_m_sq = np.zeros_like(fft_f)
    for j in range(3):
        vj = om_vec[:, j] - np.mean(om_vec[:, j])
        Vj = (2.0 / len(t_arr)) * np.abs(np.fft.rfft(vj))
        fft_m_sq += Vj ** 2
    fft_m = np.sqrt(fft_m_sq)
    # Hold-only FFT (during WP1+WP2 steady holds)
    hold_mask = m_h1 | m_h2
    vh = om_vec[hold_mask]
    fft_hf = np.fft.rfftfreq(len(vh), d=dt_samp)
    fft_hm_sq = np.zeros_like(fft_hf)
    for j in range(3):
        Vj = (2.0 / len(vh)) * np.abs(np.fft.rfft(vh[:, j] - np.mean(vh[:, j])))
        fft_hm_sq += Vj ** 2
    fft_hm = np.sqrt(fft_hm_sq)

    return {
        "mode": "Vol3D",
        "mot_path": mot_path,
        "total_score": round(tot_vol, 2),
        "steady_err_pts": round(steady_err_pts, 2),
        "osc_settle_pts": round(osc_settle_pts, 2),
        "traj_track_pts": round(traj_track_pts, 2),
        "kin_pts": round(kin_pts, 2),
        "e_wp": [round(e1, 2), round(e2, 2), round(e3, 2)],
        "p2p_wp": [round(p2p1, 2), round(p2p2, 2), round(p2p3, 2)],
        "wp1_diag": {
            "des": [12.0, 30.0, 18.0],
            "plan": [round(float(x), 2) for x in pl1],
            "est_mahony": [round(float(x), 2) for x in es1],
            "true": [round(float(x), 2) for x in ss1],
            "rot_err_int": [round(float(x), 4) for x in ei1],
            "c12_yaw_deg": round(float(np.mean(np.asarray(c12_list)[m_ss1])), 2),
        },
        "wp2_true": [round(float(x), 2) for x in ss2],
        "neut_true": [round(float(x), 2) for x in ss3],
        "mahony_rms": round(mh_rms, 3),
        "s_curve": round(s_curve, 3),
        "t": t_arr.tolist(),
        "des": des_list,
        "plan": plan_list,
        "true": true_list,
        "est": est_list,
        "om_norm": om_norm_list,
        "err_pt": err_pt,
        "err_mh": err_mh,
        "c12_yaw": c12_list,
        "c01_pitch": c01_list,
        "fft_f": fft_f.tolist(),
        "fft_m": fft_m.tolist(),
        "fft_hf": fft_hf.tolist(),
        "fft_hm": fft_hm.tolist(),
        "wall_s": round(time.time() - t0, 2),
    }


def _dispatch(task):
    if task[0] == "Vol3D":
        return _export_vol3d(task[1:])
    return _export_one_bode(task)


def render_plots(by_md: Dict[str, Any], out_dir: str, prefix: str, artifact_dir: str = "") -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    # 1. 5-Axis Bode + Time Residual + Operational vs Outside (>8.5 Hz) FFT
    fig, axes = plt.subplots(5, 4, figsize=(20.0, 19.5), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    for row_i, md in enumerate(ALL_5_MODES):
        r = by_md[md]
        fs = np.array(r["freqs"])
        f_max_op = float(np.max(fs))
        ax_g, ax_p, ax_t, ax_f = axes[row_i]

        ax_g.plot(fs, r["tgt_g"], "k--o", lw=2.0, ms=5.0, label="Human Exp")
        ax_g.plot(fs, r["sim_g"], "-D", color="#16a34a", lw=2.1, ms=5.0, label=f"v2p4 [G={r['gain_pts']:.0f}]")
        ax_g.set_xscale("log"); ax_g.minorticks_off(); ax_g.set_xticks(fs)
        ax_g.set_xticklabels([f"{x:.2f}" for x in fs], fontsize=7.5)
        ax_g.set_title(f"{md} — Gain (G+P={r['classic']:.0f}, Tot={r['total_score']:.0f})", fontweight="bold", fontsize=10.5)
        ax_g.grid(True, alpha=0.3); ax_g.legend(fontsize=8.0)

        ax_p.plot(fs, r["tgt_p"], "k--o", lw=2.0, ms=5.0, label="Human Exp")
        ax_p.plot(fs, r["sim_p"], "-s", color="#2563eb", lw=2.1, ms=5.0, label=f"Phase [P={r['phase_pts']:.0f}, XT={r['xt_pts']:.0f}]")
        ax_p.set_xscale("log"); ax_p.minorticks_off(); ax_p.set_xticks(fs)
        ax_p.set_xticklabels([f"{x:.2f}" for x in fs], fontsize=7.5)
        ax_p.set_title(f"{md} — Phase [deg]", fontweight="bold", fontsize=10.5)
        ax_p.grid(True, alpha=0.3); ax_p.legend(fontsize=8.0)

        t_all = np.array(r["t_arr"]); v_all = np.array(r["v_full"])
        t_fit = np.array(r["t_fit"]); v_res = np.array(r["v_res"])
        ax_t.plot(t_fit, v_res, color="#dc2626", lw=1.0, label=f"Resid (hf>8.5={r['hf8_all']:.2f}°/s, {r['hf8_rel_pct']:.1f}%)")
        m_tail = t_all >= 21.6
        ax_t.plot(t_all[m_tail], v_all[m_tail], color="#0f766e", lw=1.4, label=f"Settle tail (v={r['settle_vel_rms']:.2f}°/s)")
        ax_t.axvline(21.6, color="#64748b", ls=":", lw=1.0)
        ax_t.set_title(f"{md} — Velocity Residual & Settle ({r['hf8_early3s']:.2f}→{r['hf8_last3s']:.2f})", fontweight="bold", fontsize=10.0)
        ax_t.set_xlabel("Time [s]" if row_i == 4 else "")
        ax_t.grid(True, alpha=0.3); ax_t.legend(fontsize=7.5)

        ff = np.array(r["fft_f"])
        fa = np.array(r["fft_act_m"])
        fr = np.array(r["fft_res_m"])
        msk = (ff >= 0.1) & (ff <= 35.0)
        ax_f.axvspan(0.1, f_max_op, color="#dbeafe", alpha=0.45, label=f"Operational <= {f_max_op:.1f} Hz")
        ax_f.axvspan(8.5, 35.0, color="#fee2e2", alpha=0.45, label="Outside > 8.5 Hz")
        ax_f.plot(ff[msk], fa[msk], color="#1d4ed8", lw=1.2, alpha=0.85, label=f"Total Vel FFT (op RMS={r['sig_vel_rms']:.1f}°/s)")
        ax_f.plot(ff[msk], fr[msk], color="#dc2626", lw=1.1, alpha=0.90, label=f"Residual FFT (HFpen={r['hf_pts']:.0f})")
        ax_f.axvline(8.5, color="#b91c1c", ls="--", lw=1.1)
        ax_f.set_xlim(0.1, 35.0)
        ax_f.set_title(f"{md} — Frequency Content (Op vs Outside >8.5 Hz)", fontweight="bold", fontsize=10.0)
        ax_f.set_xlabel("Frequency [Hz]" if row_i == 4 else "")
        ax_f.set_ylabel("Vel Amp [deg/s]")
        ax_f.grid(True, alpha=0.3); ax_f.legend(fontsize=7.0, loc="upper right")

    fig.suptitle(
        f"20-DOF HYOID-96 v2p4 Champion ({prefix}) — 5-Axis Bode + Residual Settle + Operational vs Outside (>8.5 Hz) FFT",
        fontsize=13.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    p_bode = os.path.join(out_dir, f"{prefix}_5axis_bode_and_fft.png")
    fig.savefig(p_bode, dpi=150)
    plt.close(fig)

    # 2. Vol3D 4-panel Tracking + Velocity + Frequency Content + Joints
    rv = by_md["Vol3D"]
    t = np.array(rv["t"])
    des = np.array(rv["des"]); pl = np.array(rv["plan"]); tr = np.array(rv["true"]); es = np.array(rv["est"])
    fig2, ax2 = plt.subplots(2, 2, figsize=(16.5, 10.5), dpi=150)
    fig2.patch.set_facecolor("#ffffff")

    colors = ("#2563eb", "#16a34a", "#dc2626")
    labels = ("Roll (X)", "Yaw (Y)", "Pitch (Z)")
    a00 = ax2[0, 0]
    for j in range(3):
        a00.plot(t, des[:, j], ":", color=colors[j], lw=1.2, alpha=0.55)
        a00.plot(t, pl[:, j], "--", color=colors[j], lw=1.3, alpha=0.75)
        a00.plot(t, tr[:, j], "-", color=colors[j], lw=2.1, label=f"{labels[j]} (WP1={rv['wp1_diag']['true'][j]:+.1f}° / tgt {rv['wp1_diag']['des'][j]:+.0f}°)")
    a00.set_title(
        f"Vol3D Attitude Tracking (Visual OFF, urgency=0.65) | Score={rv['total_score']:.0f} (e={rv['e_wp']}°)",
        fontweight="bold", fontsize=10.5,
    )
    a00.set_ylabel("Angle [deg]"); a00.set_xlabel("Time [s]"); a00.grid(True, alpha=0.3); a00.legend(fontsize=8.0)

    a01 = ax2[0, 1]
    a01.plot(t, rv["om_norm"], color="#0f766e", lw=1.8, label="|omega_head| [deg/s]")
    a01.plot(t, rv["err_pt"], color="#ea580c", lw=1.5, label="3D Plan-vs-True Err [deg]")
    a01.plot(t, rv["err_mh"], color="#7c3aed", lw=1.4, label=f"Mahony 3D Err (RMS={rv['mahony_rms']:.2f}°)")
    a01.set_title(f"Vol3D Angular Speed & Tracking/Observer Error (p2p={rv['p2p_wp']}°)", fontweight="bold", fontsize=10.5)
    a01.set_ylabel("deg or deg/s"); a01.set_xlabel("Time [s]"); a01.grid(True, alpha=0.3); a01.legend(fontsize=8.0)

    a10 = ax2[1, 0]
    ff = np.array(rv["fft_f"]); fm = np.array(rv["fft_m"])
    fhf = np.array(rv["fft_hf"]); fhm = np.array(rv["fft_hm"])
    m1 = (ff >= 0.1) & (ff <= 35.0)
    m2 = (fhf >= 0.1) & (fhf <= 35.0)
    a10.axvspan(0.1, 3.0, color="#dbeafe", alpha=0.45, label="Voluntary band <= 3 Hz")
    a10.axvspan(8.5, 35.0, color="#fee2e2", alpha=0.45, label="Outside HF > 8.5 Hz")
    a10.plot(ff[m1], fm[m1], color="#1d4ed8", lw=1.5, label="Full 7.2s 3D Vel FFT")
    a10.plot(fhf[m2], fhm[m2], color="#dc2626", lw=1.3, label="Hold-windows-only Vel FFT")
    a10.axvline(8.5, color="#b91c1c", ls="--", lw=1.0)
    a10.set_xlim(0.1, 35.0)
    a10.set_title("Vol3D Frequency Content (3D Head Angular Velocity FFT)", fontweight="bold", fontsize=10.5)
    a10.set_xlabel("Frequency [Hz]"); a10.set_ylabel("Vel Amp [deg/s]"); a10.grid(True, alpha=0.3); a10.legend(fontsize=8.0)

    a11 = ax2[1, 1]
    a11.plot(t, rv["c12_yaw"], color="#16a34a", lw=1.8, label=f"C1-C2 Yaw (WP1={rv['wp1_diag']['c12_yaw_deg']:+.1f}°)")
    a11.plot(t, rv["c01_pitch"], color="#dc2626", lw=1.6, label="C0-C1 Pitch [deg]")
    a11.plot(t, es[:, 1] - tr[:, 1], color="#7c3aed", lw=1.4, ls="--", label="Mahony Yaw Est - True [deg]")
    a11.plot(t, pl[:, 1] - tr[:, 1], color="#2563eb", lw=1.4, label="Plan Yaw - True [deg]")
    a11.set_title(
        f"Vol3D Upper-Cervical & WP1 Yaw Diagnostic (plan={rv['wp1_diag']['plan'][1]:.1f}°, est={rv['wp1_diag']['est_mahony'][1]:.1f}°, int={rv['wp1_diag']['rot_err_int'][1]:+.3f})",
        fontweight="bold", fontsize=9.8,
    )
    a11.set_xlabel("Time [s]"); a11.set_ylabel("Angle [deg]"); a11.grid(True, alpha=0.3); a11.legend(fontsize=8.0)

    fig2.suptitle(
        f"20-DOF HYOID-96 v2p4 Champion ({prefix}) — Combined 3D Voluntary Attitude Tracking & Frequency Content",
        fontsize=13.0, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p_vol = os.path.join(out_dir, f"{prefix}_vol3d_tracking_and_fft.png")
    fig2.savefig(p_vol, dpi=150)
    plt.close(fig2)

    if artifact_dir:
        os.makedirs(artifact_dir, exist_ok=True)
        shutil.copy2(p_bode, os.path.join(artifact_dir, os.path.basename(p_bode)))
        shutil.copy2(p_vol, os.path.join(artifact_dir, os.path.basename(p_vol)))
    return p_bode, p_vol


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", default=DEFAULT_CHAMP)
    ap.add_argument("--model-path", default=MODEL_20DOF_PATH)
    ap.add_argument("--mot-dir", default=os.path.join(_ROOT, "state_files", "champion_v2p4_vol6"))
    ap.add_argument("--out-dir", default=os.path.join(_ROOT, "results", "champion_v2p4_vol6"))
    ap.add_argument("--prefix", default="kuo20_v2p4_vol6")
    ap.add_argument("--artifact-dir", default=(ART_DIR if sys.platform.startswith("win") else ""))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    champ = json.load(open(args.champion, encoding="utf-8"))
    params = dict(champ.get("params", champ))
    tasks = [(md, params, os.path.abspath(args.model_path), os.path.abspath(args.mot_dir), args.prefix) for md in ALL_5_MODES]
    tasks.append(("Vol3D", params, os.path.abspath(args.model_path), os.path.abspath(args.mot_dir), args.prefix))

    with ProcessPoolExecutor(max_workers=min(args.workers, 6)) as pool:
        results = list(pool.map(_dispatch, tasks))
    by_md = {r["mode"]: r for r in results}

    print("\n=== 6-MODE .MOT EXPORT & DIAGNOSTIC SUMMARY ===", flush=True)
    for md in ALL_5_MODES:
        r = by_md[md]
        print(
            f"  {md:8s}: TOT={r['total_score']:7.1f} (G={r['gain_pts']:.1f}/P={r['phase_pts']:.1f}/XT={r['xt_pts']:.1f}/HF={r['hf_pts']:.1f}) | "
            f"hf8={r['hf8_all']:.2f} ({r['hf8_rel_pct']:.1f}%) [{r['hf8_early3s']:.2f}->{r['hf8_last3s']:.2f}] | "
            f"settle_v={r['settle_vel_rms']:.2f} | {os.path.basename(r['mot_path'])}",
            flush=True,
        )
    rv = by_md["Vol3D"]
    print(
        f"  {'Vol3D':8s}: TOT={rv['total_score']:7.1f} (SS={rv['steady_err_pts']:.1f}/OSC={rv['osc_settle_pts']:.1f}/TRJ={rv['traj_track_pts']:.1f}/KIN={rv['kin_pts']:.1f}) | "
        f"e={rv['e_wp']} p2p={rv['p2p_wp']} | WP1_diag={rv['wp1_diag']} | {os.path.basename(rv['mot_path'])}",
        flush=True,
    )

    p_bode, p_vol = render_plots(by_md, os.path.abspath(args.out_dir), args.prefix, args.artifact_dir)
    summary_path = os.path.join(os.path.abspath(args.out_dir), f"{args.prefix}_summary.json")
    lite = {
        md: {k: v for k, v in r.items() if k not in ("t_arr", "v_full", "t_fit", "v_res", "fft_f", "fft_act_m", "fft_res_m", "t", "des", "plan", "true", "est", "om_norm", "err_pt", "err_mh", "c12_yaw", "c01_pitch", "fft_m", "fft_hf", "fft_hm")}
        for md, r in by_md.items()
    }
    with open(summary_path, "w", encoding="utf-8") as fs:
        json.dump(lite, fs, indent=2)
    print(f"[PLOTS] {p_bode}\n[PLOTS] {p_vol}\n[SUMMARY] {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
