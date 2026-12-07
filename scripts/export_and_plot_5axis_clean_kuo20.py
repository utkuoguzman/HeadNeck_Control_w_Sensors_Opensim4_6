#!/usr/bin/env python3
"""Export clean 20-DOF 5-axis .mot trajectories (with smooth end ramp-down + quiet settle tail)
and render a 5-row x 4-col diagnostic Bode + HF jitter + Residual FFT figure.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from scripts.run_kuo20dof_hyoid72_bode import (
    ART_DIR,
    BASE_COORDS,
    EYE_COORDS,
    MODEL_20DOF_PATH,
    _mat33_np,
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
DEFAULT_CHAMP = os.path.join(_ROOT, "logs", "kuo20_5axis_clean_sub5k_champion.json")


def build_c2_multisine_with_settle(
    freqs: np.ndarray,
    amps: np.ndarray,
    phases: np.ndarray,
    delay: float,
    ramp_up: float,
    pert_dur: float,
    ramp_down: float = 1.0,
    post_hold: float = 1.0,
    zero_end_pos: bool = False,
    spline_dt: float = 0.0025,
) -> osim.SimmSpline:
    """Build C^2 multisine with smooth ramp-up, steady-state multisine, C^2 ramp-down to 0, and quiet hold."""
    t_ss_end = delay + pert_dur
    t_down_end = t_ss_end + ramp_down
    t_total = t_down_end + post_hold
    dt_fine = spline_dt / 10.0
    t_grid = np.linspace(0.0, t_total + 0.50, int(round((t_total + 0.50) / dt_fine)) + 1)

    omegas = 2.0 * np.pi * freqs
    # Acceleration-windowed C^2 envelope w(t) in [0, 1] with w=0 for t<=delay, 1 on [delay+ramp_up, t_ss_end], 0 for t>=t_down_end
    psi = np.outer(np.maximum(0.0, t_grid - delay), omegas) + phases
    y_sin = np.sin(psi) @ amps
    dy_sin = np.cos(psi) @ (amps * omegas)
    ddy_sin = -np.sin(psi) @ (amps * (omegas ** 2))

    # Build smooth window on [delay, delay+ramp_up] identically to Solution-A
    tau_up = np.clip((t_grid - delay) / max(1e-6, ramp_up), 0.0, 1.0)
    w_up = 10.0 * (tau_up ** 3) - 15.0 * (tau_up ** 4) + 6.0 * (tau_up ** 5)
    tau_dn = np.clip((t_grid - t_ss_end) / max(1e-6, ramp_down), 0.0, 1.0)
    w_dn = 1.0 - (10.0 * (tau_dn ** 3) - 15.0 * (tau_dn ** 4) + 6.0 * (tau_dn ** 5))
    w_env = np.where(t_grid <= delay, 0.0, np.where(t_grid < t_ss_end, w_up, w_dn))
    m_ru = (t_grid >= delay) & (t_grid <= delay + ramp_up)
    idx_ru = np.where(m_ru)[0]
    if len(idx_ru) >= 2:
        t_ru = t_grid[idx_ru] - delay
        tau_r = t_ru / ramp_up
        wr = 10.0 * (tau_r ** 3) - 15.0 * (tau_r ** 4) + 6.0 * (tau_r ** 5)
        phi_v = (tau_r ** 2) * ((1.0 - tau_r) ** 2)
        phi_v /= np.sum(0.5 * (phi_v[:-1] + phi_v[1:]) * dt_fine)
        ddx_r = wr * ddy_sin[idx_ru]
        v_end = float(np.sum(0.5 * (ddx_r[:-1] + ddx_r[1:]) * dt_fine))
        ddx_v = ddx_r + (float(dy_sin[idx_ru[-1]]) - v_end) * phi_v
        dx_v = np.zeros_like(t_ru)
        dx_v[1:] = np.cumsum(0.5 * (ddx_v[:-1] + ddx_v[1:]) * dt_fine)
        x_v = np.zeros_like(t_ru)
        x_v[1:] = np.cumsum(0.5 * (dx_v[:-1] + dx_v[1:]) * dt_fine)
        if zero_end_pos:
            x_err = float(y_sin[idx_ru[-1]] - x_v[-1])
            phi_x = (tau_r ** 2) * ((1.0 - tau_r) ** 2) * (0.5 - tau_r)
            v_px = np.zeros_like(t_ru)
            v_px[1:] = np.cumsum(0.5 * (phi_x[:-1] + phi_x[1:]) * dt_fine)
            x_px = float(np.sum(0.5 * (v_px[:-1] + v_px[1:]) * dt_fine))
            phi_x /= x_px
            ddx_fine = ddx_v + x_err * phi_x
            dx_r = np.zeros_like(t_ru)
            dx_r[1:] = np.cumsum(0.5 * (ddx_fine[:-1] + ddx_fine[1:]) * dt_fine)
            x_r = np.zeros_like(t_ru)
            x_r[1:] = np.cumsum(0.5 * (dx_r[:-1] + dx_r[1:]) * dt_fine)
        else:
            x_r = x_v
        x_off = float(x_r[-1] - y_sin[idx_ru[-1]])
    else:
        x_r = np.zeros(0)
        x_off = 0.0

    sp_vals = np.where(
        t_grid <= delay,
        0.0,
        np.where(
            t_grid < delay + ramp_up,
            0.0,
            w_dn * (y_sin + x_off),
        ),
    )
    if len(idx_ru) >= 2:
        sp_vals[idx_ru] = x_r
    sp_vals[t_grid >= t_down_end] = 0.0

    sp = osim.SimmSpline()
    stride = max(1, int(round(spline_dt / dt_fine)))
    for i in range(0, len(t_grid), stride):
        sp.addPoint(float(t_grid[i]), float(sp_vals[i]))
    return sp


def build_t1_pivot_with_settle(
    axis: str,
    freqs: np.ndarray,
    amps_rad: np.ndarray,
    phases: np.ndarray,
    delay: float,
    ramp_up: float,
    pert_dur: float,
    ramp_down: float = 1.5,
    post_hold: float = 1.5,
    p_t1: Tuple[float, float, float] = (-0.0543, 0.3670, 0.0),
) -> Dict[str, Any]:
    th_sp = build_c2_multisine_with_settle(
        freqs, amps_rad, phases, delay, ramp_up, pert_dur,
        ramp_down=ramp_down, post_hold=post_hold, zero_end_pos=True,
    )
    x0, y0, z0 = float(p_t1[0]), float(p_t1[1]), float(p_t1[2])
    tx_sp, ty_sp, tz_sp = osim.SimmSpline(), osim.SimmSpline(), osim.SimmSpline()
    for i in range(th_sp.getSize()):
        t_k = float(th_sp.getX(i))
        th = float(th_sp.getY(i))
        c_th, s_th = math.cos(th), math.sin(th)
        if axis == "pitch":
            tx_sp.addPoint(t_k, x0 - (x0 * c_th - y0 * s_th))
            ty_sp.addPoint(t_k, y0 - (x0 * s_th + y0 * c_th))
        else:
            ty_sp.addPoint(t_k, y0 - (y0 * c_th - z0 * s_th))
            tz_sp.addPoint(t_k, z0 - (y0 * s_th + z0 * c_th))
    if axis == "pitch":
        return {"gndpitch": th_sp, "spine_tx": tx_sp, "spine_ty": ty_sp}
    return {"gndroll": th_sp, "spine_ty": ty_sp, "spine_tz": tz_sp}


def _export_one_mode(task: Tuple[str, Dict[str, Any], str, str]) -> Dict[str, Any]:
    mode, params, model_path, mot_prefix = task
    t0 = time.time()
    ensure_libraries_loaded()
    model = osim.Model(model_path or MODEL_20DOF_PATH)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        ctrl = model.updControllerSet().get(i)
        if ctrl.getConcreteClassName() == "FixationController":
            ctrl.set_enabled(False)
        elif ctrl.getConcreteClassName() == "HeadNeckNeuralController":
            controller = ctrl

    ovr = [
        (k, "true" if v is True else ("false" if v is False else (str(int(v)) if k == "premotor_allocator_mode" else f"{float(v):.12g}")))
        for k, v in params.items()
        if controller.hasProperty(k)
    ]
    apply_cli_overrides_and_inspect(controller, ovr)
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

    k_gd = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn")), 0.0), 1.0)
    k_gs = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat")), 0.0), 1.0)

    for ec in EYE_COORDS:
        if model.getCoordinateSet().contains(ec):
            c = model.updCoordinateSet().get(ec)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)

    zf = osim.Constant(0.0)
    for bc in BASE_COORDS:
        c = model.updCoordinateSet().get(bc)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(zf)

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

    delay, ramp_up, pert_dur, ramp_dn, post_hold = 0.8, 1.5, 20.8, 1.5, 1.5
    t_bode_end = delay + pert_dur       # 21.6 s
    t_sim_end = t_bode_end + ramp_dn + post_hold  # 24.6 s

    if mode == "APEO":
        ord_t = sorted(CANONICAL_TARGETS, key=lambda x: x[0])
        freqs = np.array([t[0] for t in ord_t], dtype=float)
        tgt_g = np.array([t[1] for t in ord_t], dtype=float)
        tgt_p = np.array([t[2] for t in ord_t], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array([0.0215 * (0.835 / f) / math.sqrt(K) for f in freqs], dtype=float)
        prescribed = {"spine_tx": build_c2_multisine_with_settle(freqs, amps_in, phases, delay, ramp_up, pert_dur, ramp_down=ramp_dn, post_hold=post_hold)}
    elif mode == "LatEC":
        df_lat, _ = load_aligned_data()
        freqs = np.array(df_lat["Frequency_Hz"], dtype=float)
        tgt_g = np.array(df_lat["Exp_Roll_Gain_deg_per_m"], dtype=float)
        tgt_p = np.array(df_lat["Exp_Roll_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array(get_latec_amplitudes(freqs), dtype=float)
        prescribed = {"spine_tz": build_c2_multisine_with_settle(freqs, amps_in, phases, delay, ramp_up, pert_dur, ramp_down=ramp_dn, post_hold=post_hold)}
    elif mode == "YawMA":
        _, df_yaw = load_aligned_data()
        freqs = np.array(df_yaw["Frequency_Hz"], dtype=float)
        tgt_g = np.array(df_yaw["Exp_Yaw_Gain_deg_per_deg"], dtype=float)
        tgt_p = np.array(df_yaw["Exp_Yaw_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array(get_yawma_amplitudes_deg(freqs), dtype=float)
        prescribed = {"gndyaw": build_c2_multisine_with_settle(freqs, np.radians(amps_in), phases, delay, ramp_up, pert_dur, ramp_down=ramp_dn, post_hold=post_hold, zero_end_pos=True)}
    elif mode == "PitchMA":
        df_p = _read_csv_cols(os.path.join(_ROOT, "extracted_data", "Happee_2023", "PitchMA_Fig8", "aligned_PitchMA_Pitch_data.csv"))
        freqs = np.array(df_p["Frequency_Hz"], dtype=float)
        tgt_g = np.array(df_p["Exp_Pitch_Gain_deg_per_deg"], dtype=float)
        tgt_p = np.array(df_p["Exp_Pitch_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array([3.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
        prescribed = build_t1_pivot_with_settle("pitch", freqs, np.radians(amps_in), phases, delay, ramp_up, pert_dur, ramp_down=ramp_dn, post_hold=post_hold)
    else:
        df_r = _read_csv_cols(os.path.join(_ROOT, "extracted_data", "Happee_2023", "RollEC_Fig7", "aligned_RollEC_Roll_data.csv"))
        freqs = np.array(df_r["Frequency_Hz"], dtype=float)
        tgt_g = np.array(df_r["Exp_Roll_Gain_deg_per_deg"], dtype=float)
        tgt_p = np.array(df_r["Exp_Roll_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array([2.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
        prescribed = {"gndroll": build_c2_multisine_with_settle(freqs, np.radians(amps_in), phases, delay, ramp_up, pert_dur, ramp_down=ramp_dn, post_hold=post_hold, zero_end_pos=True)}

    p_coords = []
    for cname, sp in prescribed.items():
        cp = model.updCoordinateSet().get(cname)
        cp.set_locked(False)
        cp.setDefaultIsPrescribed(True)
        cp.setPrescribedFunction(sp)
        p_coords.append(cp)

    state = model.initSystem()
    for c in neck_coords:
        c.setIsPrescribed(state, False)
    for cp in p_coords:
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
    for sv in ("rot_err_int_x", "rot_err_int_y", "rot_err_int_z", "vol_filt_pos_x", "vol_filt_pos_y", "vol_filt_pos_z"):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/{sv}", 0.0)

    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        nm = m.getName()
        if nm.startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation"))) if m.hasProperty("default_activation") else 0.030
        m.setActivation(state, a0)
        gd0 = 100.0 * k_gd * (0.25 + 0.75 * a0)
        gs0 = 100.0 * k_gs * a0
        fd0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fs0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        m.setStateVariableValue(state, "spindle/dynamic_activation", fd0)
        m.setStateVariableValue(state, "spindle/static_activation", fs0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fdyn_{nm}", fd0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fstat_{nm}", fs0)
    model.equilibrateMuscles(state)

    mgr = osim.Manager(model)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.setIntegratorAccuracy(1e-4)
    mgr.setIntegratorMinimumStepSize(1e-4)
    mgr.setIntegratorMaximumStepSize(0.001)
    state.setTime(0.0)
    mgr.initialize(state)

    coord_objs = [cs.get(i) for i in range(cs.getSize())]
    coord_names = [c.getName() for c in coord_objs]
    coord_is_ang = [int(c.getMotionType()) != 2 for c in coord_objs]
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

    os.makedirs(os.path.join(_ROOT, "state_files"), exist_ok=True)
    mot_path = os.path.join(_ROOT, "state_files", f"{mot_prefix}_{mode}_multisine.mot")
    cols = ["time"] + coord_names
    mot_rows_out = mot_rows[::4]
    if mot_rows and mot_rows_out[-1][0] < mot_rows[-1][0] - 1e-12:
        mot_rows_out.append(mot_rows[-1])
    with open(mot_path, "w", encoding="utf-8") as fm:
        fm.write(f"{mot_prefix}_{mode}_multisine\nversion=1\nnRows={len(mot_rows_out)}\nnColumns={len(cols)}\ninDegrees=yes\nendheader\n")
        fm.write("\t".join(cols) + "\n")
        for row in mot_rows_out:
            fm.write("\t".join(f"{v:.8f}" for v in row) + "\n")

    t_arr = np.asarray(t_list, dtype=float)
    p_arr = _unwrap_deg(np.asarray(p_list, dtype=float))
    r_arr = _unwrap_deg(np.asarray(r_list, dtype=float))
    yr_arr = _unwrap_deg(np.asarray(yr_list, dtype=float))
    pg_arr = _unwrap_deg(np.asarray(pg_list, dtype=float))
    rg_arr = _unwrap_deg(np.asarray(rg_list, dtype=float))
    yg_arr = _unwrap_deg(np.asarray(yg_list, dtype=float))
    if mode == "APEO":
        main_arr = -p_arr
    elif mode == "LatEC":
        main_arr = -r_arr
    elif mode == "PitchMA":
        main_arr = pg_arr
    elif mode == "RollEC":
        main_arr = rg_arr
    else:
        main_arr = yg_arr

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
    hf_noise_rms = float(np.sqrt(np.mean(v_res ** 2)))
    if mode in ("APEO", "PitchMA"):
        xt_pen = 100.0 * (post_r_max ** 2 + post_y_max ** 2)
    elif mode in ("LatEC", "RollEC"):
        xt_pen = 100.0 * (post_p_dev ** 2 + post_y_max ** 2)
    else:
        xt_pen = 100.0 * (post_p_dev ** 2 + post_r_max ** 2)
    hf_pen = (5.0 if mode == "APEO" else 25.0) * (hf_noise_rms ** 2)
    total_score = g_pts + p_pts + xt_pen + hf_pen

    fft_f = np.fft.rfftfreq(len(v_res), d=step)
    V_fft = np.fft.rfft(v_res - np.mean(v_res))
    fft_m = (2.0 / len(v_res)) * np.abs(V_fft)
    V_hf = V_fft.copy(); V_hf[fft_f < 8.5] = 0.0
    v_hf = np.fft.irfft(V_hf, n=len(v_res))
    n3 = int(round(3.0 / step))
    hf_e = float(np.sqrt(np.mean(v_hf[:n3] ** 2)))
    hf_l = float(np.sqrt(np.mean(v_hf[-n3:] ** 2)))
    m_settle = t_arr >= (t_bode_end + ramp_dn + 0.3)
    settle_vel_rms = float(np.sqrt(np.mean(v_full[m_settle] ** 2)))
    settle_pos_rms = float(np.sqrt(np.mean((main_arr[m_settle] - np.mean(main_arr[m_settle])) ** 2)))

    return {
        "mode": mode,
        "mot_path": mot_path,
        "classic": round(g_pts + p_pts, 2),
        "total_score": round(total_score, 2),
        "xt_pts": round(xt_pen, 2),
        "hf_pts": round(hf_pen, 2),
        "gain_pts": round(g_pts, 2),
        "phase_pts": round(p_pts, 2),
        "hf8_all": round(float(np.sqrt(np.mean(v_hf ** 2))), 3),
        "hf8_early3s": round(hf_e, 3),
        "hf8_last3s": round(hf_l, 3),
        "settle_vel_rms": round(settle_vel_rms, 3),
        "settle_pos_rms": round(settle_pos_rms, 4),
        "freqs": freqs.tolist(),
        "tgt_g": tgt_g.tolist(),
        "tgt_p": tgt_p.tolist(),
        "sim_g": sim_g,
        "sim_p": sim_p,
        "t_arr": t_arr.tolist(),
        "v_full": v_full.tolist(),
        "t_fit": t_fit.tolist(),
        "v_res": v_res.tolist(),
        "fft_f": fft_f.tolist(),
        "fft_m": fft_m.tolist(),
        "wall_s": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", default=DEFAULT_CHAMP)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--mot-prefix", default="kuo20_clean")
    ap.add_argument("--artifact-dir", default=(ART_DIR if sys.platform.startswith("win") else ""))
    ap.add_argument("--modes", nargs="+", default=list(ALL_5_MODES))
    ap.add_argument("--plot-name", default="kuo20_5axis_sub5k_clean_bode.png")
    args = ap.parse_args()

    active_model = os.path.abspath(args.model_path) if args.model_path else (os.environ.get("KUO20_MODEL_PATH") or MODEL_20DOF_PATH)
    modes = tuple(args.modes)
    champ = json.load(open(args.champion, encoding="utf-8"))
    params = dict(champ.get("params", champ))

    with ProcessPoolExecutor(max_workers=len(modes)) as pool:
        results = list(pool.map(_export_one_mode, [(md, params, active_model, args.mot_prefix) for md in modes]))
    by_md = {r["mode"]: r for r in results}

    print("\n=== CLEAN 20-DOF 5-AXIS .MOT EXPORT & SETTLING REPORT ===", flush=True)
    for md in modes:
        r = by_md[md]
        print(
            f"  {md:8s}: total={r['total_score']:7.1f} (classic={r['classic']:7.1f} G={r['gain_pts']:.1f}/P={r['phase_pts']:.1f}/XT={r['xt_pts']:.1f}) | "
            f"hf>8.5Hz={r['hf8_all']:.3f} [{r['hf8_early3s']:.3f}->{r['hf8_last3s']:.3f}] deg/s | "
            f"post_settle_vel={r['settle_vel_rms']:.3f} deg/s | {os.path.basename(r['mot_path'])}",
            flush=True,
        )

    fig, axes = plt.subplots(len(modes), 4, figsize=(19.0, 4.0 * len(modes)), dpi=150, squeeze=False)
    fig.patch.set_facecolor("#ffffff")
    for row_i, md in enumerate(modes):
        r = by_md[md]
        fs = np.array(r["freqs"])
        ax_g, ax_p, ax_t, ax_f = axes[row_i]
        ax_g.plot(fs, r["tgt_g"], "k--o", lw=2.0, ms=5.0, label="Human Exp")
        ax_g.plot(fs, r["sim_g"], "-D", color="#16a34a", lw=2.1, ms=5.0, label=f"20-DOF [tot={r['total_score']:.0f}]")
        ax_g.set_xscale("log"); ax_g.minorticks_off(); ax_g.set_xticks(fs)
        ax_g.set_xticklabels([f"{x:.2f}" for x in fs], fontsize=7.5)
        ax_g.set_title(f"{md} — Gain (G={r['gain_pts']:.0f}, tot={r['total_score']:.0f})", fontweight="bold", fontsize=10.5)
        ax_g.grid(True, alpha=0.3); ax_g.legend(fontsize=8.0)

        ax_p.plot(fs, r["tgt_p"], "k--o", lw=2.0, ms=5.0, label="Human Exp")
        ax_p.plot(fs, r["sim_p"], "-s", color="#2563eb", lw=2.1, ms=5.0, label=f"Phase (P={r['phase_pts']:.0f})")
        ax_p.set_xscale("log"); ax_p.minorticks_off(); ax_p.set_xticks(fs)
        ax_p.set_xticklabels([f"{x:.2f}" for x in fs], fontsize=7.5)
        ax_p.set_title(f"{md} — Phase [deg]", fontweight="bold", fontsize=10.5)
        ax_p.grid(True, alpha=0.3); ax_p.legend(fontsize=8.0)

        t_all = np.array(r["t_arr"])
        v_all = np.array(r["v_full"])
        t_fit = np.array(r["t_fit"])
        v_res = np.array(r["v_res"])
        ax_t.plot(t_fit, v_res, color="#dc2626", lw=1.1, label=f"Vel resid (hf>8.5={r['hf8_all']:.2f}°/s)")
        m_tail = t_all >= 21.6
        ax_t.plot(t_all[m_tail], v_all[m_tail], color="#0f766e", lw=1.4, label=f"Ramp-dn+settle (v={r['settle_vel_rms']:.2f}°/s)")
        ax_t.axvline(21.6, color="#64748b", ls=":", lw=1.1)
        ax_t.axvline(23.1, color="#0f766e", ls="--", lw=1.1)
        ax_t.set_title(f"{md} — Residual & End Settle ({r['hf8_early3s']:.2f}->{r['hf8_last3s']:.2f})", fontweight="bold", fontsize=10.0)
        ax_t.set_xlabel("Time [s]" if row_i == len(modes) - 1 else "")
        ax_t.grid(True, alpha=0.3); ax_t.legend(fontsize=7.6)

        ff = np.array(r["fft_f"]); fm = np.array(r["fft_m"])
        msk = (ff >= 0.5) & (ff <= 50.0)
        ax_f.plot(ff[msk], fm[msk], color="#7c3aed", lw=1.3)
        ax_f.axvline(8.5, color="#dc2626", ls="--", lw=1.0, label="8.5 Hz")
        ax_f.set_xlim(0.5, 50.0)
        ax_f.set_title(f"{md} — Residual FFT (0.5–50 Hz)", fontweight="bold", fontsize=10.5)
        ax_f.set_xlabel("Frequency [Hz]" if row_i == len(modes) - 1 else "")
        ax_f.grid(True, alpha=0.3); ax_f.legend(fontsize=7.8)

    fig.suptitle(
        "20-DOF HYOID-72 Clean All-5-Axis Sub-5000 Benchmark (20.8 s Multisine + 3 s Settle Tail, Zero Hardcoded Hacks)",
        fontsize=13.0, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_res = os.path.join(_ROOT, "results", args.plot_name)
    os.makedirs(os.path.dirname(out_res), exist_ok=True)
    fig.savefig(out_res, dpi=150)
    if args.artifact_dir:
        os.makedirs(args.artifact_dir, exist_ok=True)
        out_art = os.path.join(args.artifact_dir, args.plot_name)
        shutil.copy2(out_res, out_art)
        print(f"[PLOT] Saved {out_res} and {out_art}", flush=True)
    else:
        print(f"[PLOT] Saved {out_res}", flush=True)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
