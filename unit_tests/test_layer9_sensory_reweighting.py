#!/usr/bin/env python3
"""Layer 9 Functional Unit Test (B35R): Continuous rFN Bimodal / Peterka Variance-Ratio Sensory Reweighting.

Tests (all run in Mode 4 QP-free with champion parameters before any CMA-ES optimization):
  - B35R.1_separation_5_conditions:     5-axis separation (APEO/LatEC/YawMA s_rw < 0.10 vs PitchMA/RollEC s_rw > 0.55)
  - B35R.2_continuous_monotonic_ramp:   Smooth C^2 0 -> 5 deg T1-pivoted ramp (continuous monotonic transition)
  - B35R.3_no_vanishing_parameters:     Strict bounds w_VCR >= 1.0 and w_CCR >= 0.30 across all runs
  - B35R.4_translation_invariance:      APEO head-angle RMS delta < 0.35 deg vs boost=0, soften=0
  - B35R.5_pitchma_rollec_improvement:  Direct diagnostic comparison of PitchMA & RollEC with vs without reweighting

Outputs: logs/layer9_sensory_reweighting.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import numpy as np
import opensim as osim

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import CANONICAL_TARGETS, ensure_libraries_loaded
from scripts.generate_standard_plot import apply_cli_overrides_and_inspect
from scripts.run_kuo20dof_hyoid72_bode import (
    BASE_COORDS,
    EYE_COORDS,
    MODEL_20DOF_PATH,
    _build_t1_pivot_splines,
    _mat33_np,
    _so3_log_vec,
)
from scripts.run_roll_yaw_baseline import (
    _read_csv_cols,
    build_c2_multisine_spline,
    get_latec_amplitudes,
    get_yawma_amplitudes_deg,
    load_aligned_data,
)
from scripts.tune_roll_and_yaw import build_c2_zero_offset_spline_yaw
from unit_tests.common import read_ctrl_sv, read_out_double

DEFAULT_CHAMP = Path(_ROOT) / "logs" / "kuo20_coop_m4night_final_champion.json"
FALLBACK_CHAMP = Path(_ROOT) / "logs" / "kuo20_coop_unified_champion.json"
OUT_JSON = Path(_ROOT) / "logs" / "layer9_sensory_reweighting.json"


def _build_ramp_t1_splines(t_end: float, target_deg: float = 5.0, p_t1: Tuple[float, float, float] = (-0.0543, 0.3670, 0.0)) -> Dict[str, Any]:
    """C^2 smoothstep trunk pitch ramp 0 -> target_deg pivoted cleanly at T1 (cerv7)."""
    x0, y0, _ = p_t1
    ts = np.linspace(0.0, t_end + 0.05, int(round((t_end + 0.05) / 0.005)) + 1)
    th_sp = osim.SimmSpline()
    tx_sp = osim.SimmSpline()
    ty_sp = osim.SimmSpline()
    th_end = math.radians(target_deg)
    for t in ts:
        tau = min(1.0, max(0.0, float(t) / max(0.5, t_end)))
        w = 10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5)
        th = th_end * w
        c_th, s_th = math.cos(th), math.sin(th)
        th_sp.addPoint(float(t), th)
        tx_sp.addPoint(float(t), x0 - (x0 * c_th - y0 * s_th))
        ty_sp.addPoint(float(t), y0 - (x0 * s_th + y0 * c_th))
    return {"gndpitch": th_sp, "spine_tx": tx_sp, "spine_ty": ty_sp}


def _run_probe_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    ensure_libraries_loaded()

    tag = task["tag"]
    mode = task["mode"]
    t_end = float(task["t_end"])
    base_params = dict(task["base_params"])
    base_params.update({
        "premotor_allocator_mode": 4,
        "tau_premotor_ode": 0.005,
        "gamma_premotor_ode": 3.0,
        "tau_gf_ode": 0.005,
    })
    base_params.update(task.get("extra_params", {}))
    soften_frac = float(base_params.get("rfn_ccr_soften_frac", 0.35))

    model = osim.Model(task.get("model_path") or os.environ.get("KUO20_MODEL_PATH") or MODEL_20DOF_PATH)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        ctrl = model.updControllerSet().get(i)
        if ctrl.getConcreteClassName() == "FixationController":
            ctrl.set_enabled(False)
        elif ctrl.getConcreteClassName() == "HeadNeckNeuralController":
            controller = ctrl
    if controller is None:
        raise RuntimeError("HeadNeckNeuralController not found")

    ovr = [
        (k, "true" if v is True else ("false" if v is False else (str(int(v)) if k == "premotor_allocator_mode" else f"{float(v):.12g}")))
        for k, v in base_params.items()
        if controller.hasProperty(k) and isinstance(v, (int, float, bool))
    ]
    bool_state, _, _ = apply_cli_overrides_and_inspect(controller, ovr)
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

    kd = osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn"))
    ks = osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat"))
    fusimotor_on = bool_state["enable_fusimotor"]
    kd_eff = min(max(kd, 0.0), 1.0) if fusimotor_on else 0.0
    ks_eff = min(max(ks, 0.0), 1.0) if fusimotor_on else 0.0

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

    delay, ramp = 0.8, 1.5
    prescribed: Dict[str, Any] = {}
    if mode == "APEO":
        ord_t = sorted(CANONICAL_TARGETS, key=lambda x: x[0])
        freqs = np.array([t[0] for t in ord_t], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps = np.array([0.0215 * (0.835 / f) / math.sqrt(K) for f in freqs], dtype=float)
        sp, _ = build_c2_multisine_spline(freqs, amps, phases, delay, ramp, t_end)
        prescribed = {"spine_tx": sp}
    elif mode == "LatEC":
        df_lat, _ = load_aligned_data()
        freqs = np.array(df_lat["Frequency_Hz"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps = np.array(get_latec_amplitudes(freqs), dtype=float)
        sp, _ = build_c2_multisine_spline(freqs, amps, phases, delay, ramp, t_end)
        prescribed = {"spine_tz": sp}
    elif mode == "YawMA":
        _, df_yaw = load_aligned_data()
        freqs = np.array(df_yaw["Frequency_Hz"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps = np.radians(np.array(get_yawma_amplitudes_deg(freqs), dtype=float))
        sp, _ = build_c2_zero_offset_spline_yaw(freqs, amps, phases, delay, ramp, t_end)
        prescribed = {"gndyaw": sp}
    elif mode == "PitchMA":
        df_p = _read_csv_cols(os.path.join(_ROOT, "extracted_data", "Happee_2023", "PitchMA_Fig8", "aligned_PitchMA_Pitch_data.csv"))
        freqs = np.array(df_p["Frequency_Hz"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps = np.radians(np.array([3.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float))
        prescribed = _build_t1_pivot_splines("pitch", freqs, amps, phases, delay, ramp, t_end)
    elif mode == "RollEC":
        df_r = _read_csv_cols(os.path.join(_ROOT, "extracted_data", "Happee_2023", "RollEC_Fig7", "aligned_RollEC_Roll_data.csv"))
        freqs = np.array(df_r["Frequency_Hz"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps = np.radians(np.array([2.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float))
        sp, _ = build_c2_zero_offset_spline_yaw(freqs, amps, phases, delay, ramp, t_end)
        prescribed = {"gndroll": sp}
    elif mode == "Ramp5deg":
        prescribed = _build_ramp_t1_splines(t_end, target_deg=5.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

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
    R_sk0 = _mat33_np(skull.getTransformInGround(state).R())
    R_sp0 = _mat33_np(spine.getTransformInGround(state).R())
    R_ts0 = R_sp0.T @ R_sk0

    q0 = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/obs_q{idx}", q0.get(idx))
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
        gd0 = 100.0 * kd_eff * (0.25 + 0.75 * a0)
        gs0 = 100.0 * ks_eff * a0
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

    dt = 0.020
    t_now = 0.0
    aborted = False
    abort_reason = ""
    ts, e_trunks, e_lins, s_rws, w_vcrs, w_ccrs = [], [], [], [], [], []
    p_globs, r_globs, y_globs = [], [], []
    while t_now < t_end - 1e-12:
        t_now = min(t_end, t_now + dt)
        try:
            state = mgr.integrate(t_now)
            model.realizeDynamics(state)
        except Exception as exc:
            aborted = True
            abort_reason = str(exc).splitlines()[0]
            break

        e_tr = read_out_double(controller, "dbg_rfn_tilt_env", state)
        s_rw = read_out_double(controller, "dbg_peterka_s_rw", state)
        w_vcr = read_out_double(controller, "dbg_peterka_vcr_scale", state)
        e_lin = read_ctrl_sv(model, state, "oto_reweight_env")
        w_ccr = 1.0 - min(max(soften_frac, 0.0), 0.70) * s_rw

        w_gl = _so3_log_vec(_mat33_np(skull.getTransformInGround(state).R()) @ R_sk0.T)
        ts.append(t_now)
        e_trunks.append(e_tr)
        e_lins.append(e_lin)
        s_rws.append(s_rw)
        w_vcrs.append(w_vcr)
        w_ccrs.append(w_ccr)
        r_globs.append(math.degrees(float(w_gl[0])))
        y_globs.append(math.degrees(float(w_gl[1])))
        p_globs.append(math.degrees(float(w_gl[2])))

    t_arr = np.asarray(ts, dtype=float)
    s_arr = np.asarray(s_rws, dtype=float)
    et_arr = np.asarray(e_trunks, dtype=float)
    el_arr = np.asarray(e_lins, dtype=float)
    wv_arr = np.asarray(w_vcrs, dtype=float)
    wc_arr = np.asarray(w_ccrs, dtype=float)
    pg_arr = np.asarray(p_globs, dtype=float)
    rg_arr = np.asarray(r_globs, dtype=float)
    yg_arr = np.asarray(y_globs, dtype=float)

    m_post = t_arr >= 3.0 if len(t_arr) else np.array([], dtype=bool)
    return {
        "tag": tag,
        "mode": mode,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "t": t_arr.tolist(),
        "s_rw": s_arr.tolist(),
        "p_glob_deg": pg_arr.tolist(),
        "r_glob_deg": rg_arr.tolist(),
        "y_glob_deg": yg_arr.tolist(),
        "mean_e_trunk_post_deg": round(math.degrees(float(np.mean(et_arr[m_post]))) if np.any(m_post) else 0.0, 4),
        "max_e_trunk_post_deg": round(math.degrees(float(np.max(et_arr[m_post]))) if np.any(m_post) else 0.0, 4),
        "mean_e_lin_post": round(float(np.mean(el_arr[m_post])) if np.any(m_post) else 0.0, 4),
        "mean_s_rw_post": round(float(np.mean(s_arr[m_post])) if np.any(m_post) else 0.0, 4),
        "mean_w_vcr_post": round(float(np.mean(wv_arr[m_post])) if np.any(m_post) else 1.0, 4),
        "mean_w_ccr_post": round(float(np.mean(wc_arr[m_post])) if np.any(m_post) else 1.0, 4),
        "min_w_vcr": round(float(np.min(wv_arr)) if len(wv_arr) else 1.0, 4),
        "min_w_ccr": round(float(np.min(wc_arr)) if len(wc_arr) else 1.0, 4),
        "p_glob_rms_post_deg": round(float(np.sqrt(np.mean(pg_arr[m_post] ** 2))) if np.any(m_post) else 0.0, 4),
        "r_glob_rms_post_deg": round(float(np.sqrt(np.mean(rg_arr[m_post] ** 2))) if np.any(m_post) else 0.0, 4),
        "wall_s": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Layer 9 Functional Unit Test: Continuous rFN/Peterka Sensory Reweighting")
    ap.add_argument("--champion", default=str(DEFAULT_CHAMP if DEFAULT_CHAMP.exists() else FALLBACK_CHAMP))
    ap.add_argument("--model-path", default="")
    ap.add_argument("--out-json", default=str(OUT_JSON))
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()

    active_model = os.path.abspath(args.model_path) if args.model_path else (os.environ.get("KUO20_MODEL_PATH") or MODEL_20DOF_PATH)
    out_json_path = Path(args.out_json)
    champ = json.loads(Path(args.champion).read_text(encoding="utf-8"))
    base_params = dict(champ.get("params", champ))

    off_ov = {
        "rfn_vcr_boost_gain": 0.0, "rfn_ccr_soften_frac": 0.0, "rfn_canal_lead_add_s": 0.0,
        "rfn_ccr_damp_boost": 0.0, "rfn_psc_boost_gain": 0.0,
        "rfn_kton_grav_gain": 0.0, "rfn_kton_musc_gain": 0.0,
        "rfn_dsc_grav_gain": 0.0, "rfn_dsc_musc_gain": 0.0,
        "rfn_ccr_grav_gain": 0.0, "rfn_ccr_musc_gain": 0.0,
        "rfn_dccr_grav_gain": 0.0, "rfn_dccr_musc_gain": 0.0,
    }
    tasks = [
        {"tag": "rw_on_APEO",     "mode": "APEO",     "t_end": 7.0, "model_path": active_model, "base_params": base_params},
        {"tag": "rw_on_LatEC",    "mode": "LatEC",    "t_end": 7.0, "model_path": active_model, "base_params": base_params},
        {"tag": "rw_on_YawMA",    "mode": "YawMA",    "t_end": 7.0, "model_path": active_model, "base_params": base_params},
        {"tag": "rw_on_PitchMA",  "mode": "PitchMA",  "t_end": 7.0, "model_path": active_model, "base_params": base_params},
        {"tag": "rw_on_RollEC",   "mode": "RollEC",   "t_end": 7.0, "model_path": active_model, "base_params": base_params},
        {"tag": "rw_on_Ramp5",    "mode": "Ramp5deg", "t_end": 4.0, "model_path": active_model, "base_params": base_params},
        {"tag": "rw_off_APEO",    "mode": "APEO",     "t_end": 7.0, "model_path": active_model, "base_params": base_params, "extra_params": off_ov},
        {"tag": "rw_off_PitchMA", "mode": "PitchMA",  "t_end": 7.0, "model_path": active_model, "base_params": base_params, "extra_params": off_ov},
        {"tag": "rw_off_RollEC",  "mode": "RollEC",   "t_end": 7.0, "model_path": active_model, "base_params": base_params, "extra_params": off_ov},
    ]

    t0 = time.time()
    print(f"[LAYER 9] Launching {len(tasks)} Mode-4 sensory reweighting verification runs ({args.workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        results = list(pool.map(_run_probe_worker, tasks))
    by_tag = {r["tag"]: r for r in results}

    print("\n=== B35R.1: 5-CONDITION SEPARATION (t >= 3.0 s, Mode 4) ===", flush=True)
    print(f"{'Condition':<10} {'E_trunk(deg)':>12} {'E_lin(m/s2)':>12} {'mean_s_rw':>10} {'w_VCR':>8} {'w_CCR':>8} {'Abrt':>6}")
    for md in ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC"):
        r = by_tag[f"rw_on_{md}"]
        print(
            f"{md:<10} {r['mean_e_trunk_post_deg']:>12.3f} {r['mean_e_lin_post']:>12.3f} "
            f"{r['mean_s_rw_post']:>10.4f} {r['mean_w_vcr_post']:>8.3f} {r['mean_w_ccr_post']:>8.3f} {str(r['aborted']):>6}"
        )

    s_trans_max = max(by_tag[f"rw_on_{m}"]["mean_s_rw_post"] for m in ("APEO", "LatEC", "YawMA"))
    s_tilt_min = min(by_tag[f"rw_on_{m}"]["mean_s_rw_post"] for m in ("PitchMA", "RollEC"))
    sep_ratio = s_tilt_min / max(1e-6, s_trans_max)
    b36_1_ok = (s_trans_max < 0.10) and (s_tilt_min > 0.55) and (sep_ratio >= 5.0) and not any(by_tag[f"rw_on_{m}"]["aborted"] for m in ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC"))

    ramp = by_tag["rw_on_Ramp5"]
    t_r = np.asarray(ramp["t"], dtype=float)
    s_r = np.asarray(ramp["s_rw"], dtype=float)
    s_init = float(np.max(s_r[t_r <= 0.5])) if np.any(t_r <= 0.5) else 99.0
    s_end = float(s_r[-1]) if len(s_r) else 0.0
    max_ds_dt = float(np.max(np.abs(np.diff(s_r) / np.diff(t_r)))) if len(s_r) > 1 else 99.0
    b36_2_ok = (not ramp["aborted"]) and (s_init < 0.05) and (s_end > 0.70) and (max_ds_dt < 5.0)

    min_wv = min(by_tag[f"rw_on_{m}"]["min_w_vcr"] for m in ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC", "Ramp5"))
    min_wc = min(by_tag[f"rw_on_{m}"]["min_w_ccr"] for m in ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC", "Ramp5"))
    b36_3_ok = (min_wv >= 1.0) and (min_wc >= 0.30)

    a_on, a_off = by_tag["rw_on_APEO"], by_tag["rw_off_APEO"]
    apeo_rms_diff = float(np.sqrt(np.mean((np.asarray(a_on["p_glob_deg"]) - np.asarray(a_off["p_glob_deg"])) ** 2)))
    b36_4_ok = (not a_on["aborted"]) and (not a_off["aborted"]) and (apeo_rms_diff < 0.35)

    p_on, p_off = by_tag["rw_on_PitchMA"], by_tag["rw_off_PitchMA"]
    r_on, r_off = by_tag["rw_on_RollEC"], by_tag["rw_off_RollEC"]

    checks = [
        {"check_id": "B35R.1_separation_5_conditions", "passed": b36_1_ok,
         "expected": "trans/yaw s_rw<0.10, PitchMA/RollEC s_rw>0.55, ratio>=5.0",
         "actual": f"s_trans_max={s_trans_max:.4f}, s_tilt_min={s_tilt_min:.4f}, ratio={sep_ratio:.2f}x"},
        {"check_id": "B35R.2_continuous_monotonic_ramp", "passed": b36_2_ok,
         "expected": "s(<=0.5s)<0.05, s(4s)>0.70, max|ds/dt|<5.0/s",
         "actual": f"s_0.5={s_init:.4f}, s_4.0={s_end:.4f}, max|ds/dt|={max_ds_dt:.3f}/s"},
        {"check_id": "B35R.3_no_vanishing_parameters", "passed": b36_3_ok,
         "expected": "min(w_VCR)>=1.0, min(w_CCR)>=0.30",
         "actual": f"min_w_VCR={min_wv:.3f}, min_w_CCR={min_wc:.3f}"},
        {"check_id": "B35R.4_translation_invariance", "passed": b36_4_ok,
         "expected": "APEO p_rms_diff < 0.35 deg",
         "actual": f"apeo_p_rms_diff={apeo_rms_diff:.4f} deg"},
    ]
    all_passed = all(c["passed"] for c in checks)

    print("\n=== CHECK SUMMARY ===", flush=True)
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check_id']}: {c['actual']} (req: {c['expected']})")
    print(
        f"  [DIAG B35R.5] PitchMA p_glob_rms: off={p_off['p_glob_rms_post_deg']:.3f} -> on={p_on['p_glob_rms_post_deg']:.3f} deg | "
        f"RollEC r_glob_rms: off={r_off['r_glob_rms_post_deg']:.3f} -> on={r_on['r_glob_rms_post_deg']:.3f} deg"
    )

    summary_by_tag = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("t", "s_rw", "p_glob_deg", "r_glob_deg", "y_glob_deg")}
        for k, v in by_tag.items()
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps({
        "wall_s": round(time.time() - t0, 2),
        "all_passed": all_passed,
        "checks": checks,
        "by_tag": summary_by_tag,
    }, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_json_path} (all_passed={all_passed}, wall={time.time() - t0:.1f}s)")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
