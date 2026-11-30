#!/usr/bin/env python3
"""Render separate 4-panel Standard Bode Plots (APEO, LatEC, YawMA) for 20-DOF HYOID-96."""
from __future__ import annotations

import argparse
import json
import math
import os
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
import numpy as np
import opensim as osim

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import CANONICAL_TARGETS, ensure_libraries_loaded
from scripts.generate_standard_plot import apply_cli_overrides_and_inspect, render_standard_4panel
from scripts.run_kuo20dof_hyoid72_bode import (
    BASE_COORDS,
    EYE_COORDS,
    MODEL_20DOF_PATH,
    _mat33_np,
    _so3_log_vec,
    _unwrap_deg,
)
from scripts.run_roll_yaw_baseline import (
    build_c2_multisine_spline,
    get_latec_amplitudes,
    get_yawma_amplitudes_deg,
    load_aligned_data,
)
from scripts.tune_roll_and_yaw import build_c2_zero_offset_spline_yaw


def run_axis_for_standard_4panel(task: Tuple[str, List[Tuple[str, str]]]) -> Dict[str, Any]:
    mode, overrides = task
    t0 = time.time()
    ensure_libraries_loaded()

    model = osim.Model(MODEL_20DOF_PATH)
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
    pert_duration = 15.0
    target_time = delay + pert_duration

    if mode == "APEO":
        ordered_targets = sorted(CANONICAL_TARGETS, key=lambda x: x[0])
        freqs = np.array([t[0] for t in ordered_targets], dtype=float)
        tgt_gains = np.array([t[1] for t in ordered_targets], dtype=float)
        tgt_phases = np.array([t[2] for t in ordered_targets], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_input_unit = np.array([0.0215 * (0.835 / f) / math.sqrt(K) for f in freqs], dtype=float)
        amps_sim_unit = amps_input_unit.copy()
        prescribed_coord_name = "spine_tx"
        ms_spline, _ = build_c2_multisine_spline(freqs, amps_sim_unit, phases, delay, ramp_duration, target_time)
    elif mode == "LatEC":
        df_lat, _ = load_aligned_data()
        freqs = np.array(df_lat["Frequency_Hz"], dtype=float)
        tgt_gains = np.array(df_lat["Exp_Roll_Gain_deg_per_m"], dtype=float)
        tgt_phases = np.array(df_lat["Exp_Roll_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_input_unit = np.array(get_latec_amplitudes(freqs), dtype=float)
        amps_sim_unit = amps_input_unit.copy()
        prescribed_coord_name = "spine_tz"
        ms_spline, _ = build_c2_multisine_spline(freqs, amps_sim_unit, phases, delay, ramp_duration, target_time)
    elif mode == "YawMA":
        _, df_yaw = load_aligned_data()
        freqs = np.array(df_yaw["Frequency_Hz"], dtype=float)
        tgt_gains = np.array(df_yaw["Exp_Yaw_Gain_deg_per_deg"], dtype=float)
        tgt_phases = np.array(df_yaw["Exp_Yaw_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_input_unit = np.array(get_yawma_amplitudes_deg(freqs), dtype=float)
        amps_sim_unit = np.radians(amps_input_unit)
        prescribed_coord_name = "gndyaw"
        ms_spline, _ = build_c2_zero_offset_spline_yaw(freqs, amps_sim_unit, phases, delay, ramp_duration, target_time)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    coord_pert = model.updCoordinateSet().get(prescribed_coord_name)
    coord_pert.set_locked(False)
    coord_pert.setDefaultIsPrescribed(True)
    coord_pert.setPrescribedFunction(ms_spline)

    state = model.initSystem()
    for c in neck_coords:
        c.setIsPrescribed(state, False)
    coord_pert.setSpeedValue(state, 0.0)

    model.realizePosition(state)
    skull = model.getBodySet().get("skull")
    spine = model.getBodySet().get("spine")
    R_ts0 = _mat33_np(spine.getTransformInGround(state).R()).T @ _mat33_np(skull.getTransformInGround(state).R())

    q = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/obs_q{idx}", q.get(idx))
    for sv in ("rot_err_int_x", "rot_err_int_y", "rot_err_int_z", "vol_filt_pos_x", "vol_filt_pos_y", "vol_filt_pos_z"):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/{sv}", 0.0)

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
    manager.setIntegratorMethod(5)
    manager.setIntegratorAccuracy(1e-4)
    manager.setIntegratorMinimumStepSize(1e-4)
    manager.setIntegratorMaximumStepSize(0.001)
    state.setTime(0.0)
    manager.initialize(state)

    coord_tx = model.getCoordinateSet().get("spine_tx")
    coord_tz = model.getCoordinateSet().get("spine_tz")
    coord_gndyaw = model.getCoordinateSet().get("gndyaw")

    step = 0.005
    current_time = 0.0
    t_list, p_list, r_list, yr_list, yg_list, pert_list = [], [], [], [], [], []
    aborted = False
    abort_time_s = float(target_time)
    abort_reason = ""

    while current_time < target_time - 1e-12:
        current_time = min(current_time + step, target_time)
        try:
            state = manager.integrate(current_time)
            model.realizePosition(state)
        except Exception as e:
            aborted = True
            abort_time_s = float(current_time)
            abort_reason = str(e).splitlines()[0]
            break

        w_vec = _so3_log_vec((_mat33_np(spine.getTransformInGround(state).R()).T @ _mat33_np(skull.getTransformInGround(state).R())) @ R_ts0.T)
        p_deg = math.degrees(float(w_vec[2]))
        r_deg = math.degrees(float(w_vec[0]))
        y_rel_deg = math.degrees(float(w_vec[1]))
        gnd_y_deg = math.degrees(coord_gndyaw.getValue(state))
        y_glob_deg = gnd_y_deg + y_rel_deg

        if mode == "APEO":
            pert_val = coord_tx.getValue(state)
        elif mode == "LatEC":
            pert_val = coord_tz.getValue(state)
        else:
            pert_val = gnd_y_deg

        t_list.append(current_time)
        p_list.append(p_deg)
        r_list.append(r_deg)
        yr_list.append(y_rel_deg)
        yg_list.append(y_glob_deg)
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

    t_arr = np.array(t_list, dtype=float)
    p_arr = _unwrap_deg(np.array(p_list, dtype=float)) if len(p_list) else np.array([], dtype=float)
    r_arr = _unwrap_deg(np.array(r_list, dtype=float)) if len(r_list) else np.array([], dtype=float)
    yaw_rel_arr = _unwrap_deg(np.array(yr_list, dtype=float)) if len(yr_list) else np.array([], dtype=float)
    yaw_glob_arr = _unwrap_deg(np.array(yg_list, dtype=float)) if len(yg_list) else np.array([], dtype=float)
    pert_arr = np.array(pert_list, dtype=float)

    if mode == "APEO":
        main_arr = -p_arr
    elif mode == "LatEC":
        main_arr = -r_arr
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
    corr_vel = 0.0
    hf_penalty = 0.0
    pitch_crosstalk_penalty = 0.0
    gain_loss_pts = 0.0
    phase_loss_pts = 0.0
    classic_score = 0.0

    if aborted or n_post < 50:
        progress = max(0.0, min(1.0, abort_time_s / target_time))
        classic_score = 6.0 * (200000.0 + (1.0 - progress) * 50000.0)
        if mode == "APEO":
            pitch_crosstalk_penalty = 100.0 * (full_roll_max ** 2 + full_yaw_rel_max ** 2)
        elif mode == "LatEC":
            pitch_crosstalk_penalty = 100.0 * (full_pitch_dev_max ** 2 + full_yaw_rel_max ** 2)
        else:
            pitch_crosstalk_penalty = 100.0 * (full_pitch_dev_max ** 2 + full_roll_max ** 2)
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
        hf_noise_rms = float(np.sqrt(np.mean((vel_actual - vel_harm) ** 2)))
        corr_vel = float(np.corrcoef(vel_actual, vel_ref)[0, 1]) if np.std(vel_actual) > 1e-6 else 0.0

        classic_score = gain_loss_pts + phase_loss_pts
        if mode == "APEO":
            pitch_crosstalk_penalty = 100.0 * (post_roll_max ** 2 + post_yaw_rel_max ** 2)
            hf_penalty = 5.0 * (hf_noise_rms ** 2)
        elif mode == "LatEC":
            pitch_crosstalk_penalty = 100.0 * (post_pitch_dev_max ** 2 + post_yaw_rel_max ** 2)
            hf_penalty = 25.0 * (hf_noise_rms ** 2)
        else:
            pitch_crosstalk_penalty = 100.0 * (post_pitch_dev_max ** 2 + post_roll_max ** 2)
            hf_penalty = 25.0 * (hf_noise_rms ** 2)
        total_score = classic_score + pitch_crosstalk_penalty + hf_penalty

    return {
        "mode": mode,
        "t": t_arr,
        "main_angle": main_arr,
        "pitch": p_arr,
        "roll": r_arr,
        "yaw_rel": yaw_rel_arr,
        "pert": pert_arr,
        "freqs": freqs,
        "amps_input_unit": amps_input_unit,
        "phases": phases,
        "tgt_gains": tgt_gains,
        "tgt_phases": tgt_phases,
        "target_time": target_time,
        "freq_results": freq_results,
        "bool_banner": bool_banner,
        "false_booleans": false_booleans,
        "aborted": aborted,
        "abort_time_s": round(abort_time_s, 2),
        "abort_reason": abort_reason,
        "quiet_main_max_deg": round(quiet_main_max, 4),
        "full_pitch_dev_max_deg": round(full_pitch_dev_max, 3),
        "full_roll_max_deg": round(full_roll_max, 3),
        "full_yaw_rel_max_deg": round(full_yaw_rel_max, 3),
        "post_pitch_dev_max_deg": round(post_pitch_dev_max, 3),
        "post_roll_max_deg": round(post_roll_max, 3),
        "post_yaw_rel_max_deg": round(post_yaw_rel_max, 3),
        "hf_noise_rms": round(hf_noise_rms, 3),
        "corr_vel": round(corr_vel, 4),
        "classic_bode_score": round(classic_score, 2),
        "gain_loss_pts": round(gain_loss_pts, 2),
        "phase_loss_pts": round(phase_loss_pts, 2),
        "pitch_crosstalk_penalty": round(pitch_crosstalk_penalty, 2),
        "hf_penalty": round(hf_penalty, 2),
        "total_score": round(total_score, 2),
        "wall_s": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion-json", default=os.path.join(_ROOT, "logs", "kuo20_coop_unified_champion.json"))
    ap.add_argument("--suffix", default="kuo20_gen24")
    args = ap.parse_args()

    t0 = time.time()
    with open(args.champion_json, "r", encoding="utf-8") as f:
        champ = json.load(f)
    params = champ.get("params", champ)
    overrides = [(k, f"{float(v):.15g}") for k, v in params.items()]

    axes = ("APEO", "LatEC", "YawMA")
    print(f"[INFO] Running 3 separate 4-panel Standard Bode simulations from {args.champion_json}...", flush=True)
    results_by_mode: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for res in pool.map(run_axis_for_standard_4panel, [(m, overrides) for m in axes]):
            md = res["mode"]
            results_by_mode[md] = res
            print(
                f"  [{md}] total={res['total_score']:.2f} (classic={res['classic_bode_score']:.2f}, "
                f"xtalk={res['pitch_crosstalk_penalty']:.2f}, hf={res['hf_penalty']:.2f}) "
                f"aborted={res['aborted']} wall={res['wall_s']}s",
                flush=True,
            )

    fnames = {
        "APEO": f"standard_plot_apeo_pitch_{args.suffix}.png",
        "LatEC": f"standard_plot_latec_roll_{args.suffix}.png",
        "YawMA": f"standard_plot_yawma_yaw_{args.suffix}.png",
    }
    for md in axes:
        render_standard_4panel(results_by_mode[md], fnames[md])

    summary = {
        "champion_json": args.champion_json,
        "gen": champ.get("gen"),
        "wall_s": round(time.time() - t0, 2),
        "axes": {
            md: {
                k: v for k, v in results_by_mode[md].items()
                if k not in ("t", "main_angle", "pitch", "roll", "yaw_rel", "pert", "freqs", "amps_input_unit", "phases", "tgt_gains", "tgt_phases")
            }
            for md in axes
        },
    }
    out_json = os.path.join(_ROOT, "logs", f"standard_plot_{args.suffix}_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved 3 separate 4-panel plots + {out_json} in {summary['wall_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
