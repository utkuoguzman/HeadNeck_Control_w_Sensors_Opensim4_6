#!/usr/bin/env python3
"""Literature-Grounded Baseline & Sampled-Nominal Eye Fixation Benchmarks at D = 2.0 m.

Evaluates FixationController + 12-EOM / 6-DOF Binocular Eye Plant on top of the converged
20-DOF v2p4 Head-Neck Champion (HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim) BEFORE any tuning:

  - 5 Eye Bode Fixation Tests (exact same trunk perturbations as the 5 neck Bode tests,
    with eyes open fixating on a stationary world point 2.0 m straight ahead):
      1. Eye_APEO    (15.8 s, 6 freqs 0.324..7.927 Hz, AP trunk translation spine_tx)
      2. Eye_LatEC   (21.6 s, 6 freqs 0.121..3.992 Hz, Lateral trunk translation spine_tz; EO fixation)
      3. Eye_YawMA   (15.8 s, 9 freqs 0.202..4.053 Hz, Axial trunk rotation gndyaw)
      4. Eye_PitchMA (15.8 s, 5 freqs 0.302..3.055 Hz, T1-pivoted sagittal trunk rotation)
      5. Eye_RollEC  (21.6 s, 8 freqs 0.122..4.126 Hz, Coronal trunk rotation gndroll; EO fixation)

  - 6th Voluntary 3D Head-Turn Fixation Test:
      6. Eye_Vol3D   (7.2 s, urgency=0.65, [0,0,0] -> [+12,+30,+18] deg -> [-10,-26,-14] deg -> [0,0,0],
                      while eyes maintain binocular fixation on the stationary 2.0 m target)

Samples evaluated:
  - Nominal_Lit: Exact literature nominal values for all 34 FixationController parameters/delays.
  - Sample_1 .. Sample_5: Stratified Latin-Hypercube draws within [lit_lo, lit_hi] from
    docs/eye_literature_parameter_bounds.json (100% literature-compliant).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import numpy as np
import opensim as osim

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import CANONICAL_TARGETS, ensure_libraries_loaded
from scripts.run_kuo20dof_hyoid72_bode import _build_t1_pivot_splines, _mat33_np, _so3_log_vec, _unwrap_deg
from scripts.run_roll_yaw_baseline import (
    _read_csv_cols,
    build_c2_multisine_spline,
    get_latec_amplitudes,
    get_yawma_amplitudes_deg,
    load_aligned_data,
)
from scripts.tune_roll_and_yaw import build_c2_zero_offset_spline_yaw

MODEL_V2P4_PATH = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim")
NECK_CHAMP_JSON = os.path.join(_ROOT, "logs", "kuo20_v2p4_vol6_champion.json")
EYE_BOUNDS_JSON = os.path.join(_ROOT, "docs", "eye_literature_parameter_bounds.json")
SAMPLED_SETS_JSON = os.path.join(_ROOT, "logs", "eye_sampled_nominal_sets.json")
SUMMARY_OUT_JSON = os.path.join(_ROOT, "logs", "eye_fixation_2m_baseline_summary.json")
TRACE_DIR = os.path.join(_ROOT, "results", "eye_controller_baseline", "traces")

BASE_COORDS = ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz")
EYE_COORDS = (
    "r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc",
    "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc",
)
ALL_EYE_MODES = ("Eye_APEO", "Eye_LatEC", "Eye_YawMA", "Eye_PitchMA", "Eye_RollEC", "Eye_Vol3D")

EYE_PARAM_GROUPS = (
    "ocular_delays_and_fractional_leads",
    "ocular_reflex_pursuit_saccade_vergence_gains",
    "neural_integrator_depth_and_motoneuron_pool",
)


def load_eye_bounds_flat(bounds_path: str = EYE_BOUNDS_JSON) -> Dict[str, Dict[str, Any]]:
    raw = json.load(open(bounds_path, encoding="utf-8"))
    flat: Dict[str, Dict[str, Any]] = {}
    for grp in EYE_PARAM_GROUPS:
        for pname, meta in raw.get(grp, {}).items():
            entry = dict(meta)
            entry["group"] = grp
            flat[pname] = entry
    return flat


def generate_and_verify_sampled_sets(
    n_lhs: int = 5,
    seed: int = 20261211,
    interior_margin: float = 0.10,
    out_path: str = SAMPLED_SETS_JSON,
) -> Dict[str, Any]:
    """Build Nominal_Lit + n_lhs Latin-Hypercube nominal parameter sets strictly inside [lit_lo, lit_hi]."""
    bounds = load_eye_bounds_flat()
    pnames = list(bounds.keys())
    d = len(pnames)

    nominal_params = {k: float(bounds[k]["lit_nominal"]) for k in pnames}
    samples: Dict[str, Dict[str, float]] = {"Nominal_Lit": nominal_params}

    rng = np.random.default_rng(seed)
    # Stratified Latin Hypercube across [interior_margin, 1 - interior_margin] of [lit_lo, lit_hi]
    u_lhs = np.zeros((n_lhs, d), dtype=float)
    span_u = 1.0 - 2.0 * interior_margin
    for col in range(d):
        perm = rng.permutation(n_lhs)
        jitter = rng.uniform(0.15, 0.85, size=n_lhs)
        u_col = interior_margin + span_u * ((perm + jitter) / float(n_lhs))
        u_lhs[:, col] = u_col

    for s_idx in range(n_lhs):
        sname = f"Sample_{s_idx + 1}"
        sdict: Dict[str, float] = {}
        for col, k in enumerate(pnames):
            lo = float(bounds[k]["lit_lo"])
            hi = float(bounds[k]["lit_hi"])
            val = lo + float(u_lhs[s_idx, col]) * (hi - lo)
            # Round cleanly while preserving microsecond precision on delays
            sdict[k] = round(val, 6)
        samples[sname] = sdict

    # Strict Literature Audit
    violations: List[str] = []
    for sname, sdict in samples.items():
        for k, val in sdict.items():
            lo = float(bounds[k]["lit_lo"])
            hi = float(bounds[k]["lit_hi"])
            if not (lo - 1e-12 <= val <= hi + 1e-12):
                violations.append(f"{sname}.{k}={val} outside [{lo}, {hi}]")
    if violations:
        raise ValueError(f"Literature bounds violations detected: {violations}")

    payload = {
        "schema_version": "1.0",
        "seed": seed,
        "target_distance_m": 2.0,
        "num_parameters": d,
        "bounds_registry": "docs/eye_literature_parameter_bounds.json",
        "audit_passed": True,
        "num_violations": 0,
        "parameter_order": pnames,
        "samples": samples,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def _set_prop(comp: osim.Component, name: str, val: Any) -> None:
    prop = comp.updPropertyByName(name)
    tname = prop.getTypeName()
    if tname == "bool":
        osim.PropertyHelper.setValueBool(bool(val), prop)
    elif tname == "int":
        osim.PropertyHelper.setValueInt(int(val), prop)
    elif tname == "double":
        osim.PropertyHelper.setValueDouble(float(val), prop)
    elif tname == "string":
        osim.PropertyHelper.setValueString(str(val), prop)
    elif "Vec3" in tname:
        osim.PropertyHelper.setValueVec3(float(val[0]), prop, 0)
        osim.PropertyHelper.setValueVec3(float(val[1]), prop, 1)
        osim.PropertyHelper.setValueVec3(float(val[2]), prop, 2)
    else:
        raise TypeError(f"Unsupported property type '{tname}' for '{name}'")


def _read_out_double(comp: osim.Component, name: str, state: osim.State) -> float:
    out = osim.OutputDouble.safeDownCast(comp.getOutput(name))
    return float(out.getValue(state))


def _geodesic_rotvec(u_from: np.ndarray, u_to: np.ndarray) -> np.ndarray:
    """Shortest-arc rotation vector in R^3 mapping unit vector u_from -> u_to."""
    a = u_from / max(1e-12, float(np.linalg.norm(u_from)))
    b = u_to / max(1e-12, float(np.linalg.norm(u_to)))
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    cr = np.cross(a, b)
    s = float(np.linalg.norm(cr))
    if s < 1e-10:
        return np.zeros(3, dtype=float)
    ang = math.atan2(s, c)
    return (ang / s) * cr


def _fit_harmonics_bode(
    t_fit: np.ndarray,
    delay: float,
    eval_start_time: float,
    freqs: np.ndarray,
    phases: np.ndarray,
    sig_out_deg: np.ndarray,
    sig_ref_deg: np.ndarray,
    amps_trunk_unit: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Exact least-squares harmonic fit at excitation frequencies for Eye-vs-Reference & Eye-vs-Trunk Bode."""
    t_rel = t_fit - delay
    K = len(freqs)
    cols = [np.ones_like(t_fit), t_fit - eval_start_time]
    for k in range(K):
        psi_k = 2.0 * math.pi * float(freqs[k]) * t_rel + float(phases[k])
        cols.append(np.sin(psi_k))
        cols.append(np.cos(psi_k))
    A_mat = np.column_stack(cols)

    c_out, _, _, _ = np.linalg.lstsq(A_mat, sig_out_deg, rcond=None)
    c_ref, _, _, _ = np.linalg.lstsq(A_mat, sig_ref_deg, rcond=None)
    c_err, _, _, _ = np.linalg.lstsq(A_mat, sig_ref_deg - sig_out_deg, rcond=None)

    out_harm = np.zeros_like(t_fit)
    ref_harm = np.zeros_like(t_fit)
    freq_dict: Dict[str, Any] = {}

    for k in range(K):
        f_k = float(freqs[k])
        psi = 2.0 * np.pi * f_k * t_rel + float(phases[k])

        ao, bo = float(c_out[2 + 2 * k]), float(c_out[2 + 2 * k + 1])
        ar, br = float(c_ref[2 + 2 * k]), float(c_ref[2 + 2 * k + 1])
        ae, be = float(c_err[2 + 2 * k]), float(c_err[2 + 2 * k + 1])

        out_harm += ao * np.sin(psi) + bo * np.cos(psi)
        ref_harm += ar * np.sin(psi) + br * np.cos(psi)

        # Complex phasors aligned with sin(psi) -> A*sin(psi + phi) => Z = a + j*b
        Z_out = complex(ao, bo)
        Z_ref = complex(ar, br)
        Z_err = complex(ae, be)

        amp_out = abs(Z_out)
        amp_ref = max(abs(Z_ref), 1e-7)
        amp_err = abs(Z_err)

        H_fix = Z_out / Z_ref if abs(Z_ref) > 1e-7 else complex(0.0, 0.0)
        fix_gain = float(abs(H_fix))
        fix_gain_db = 20.0 * math.log10(max(fix_gain, 1e-6))
        fix_phase_deg = float(math.degrees(math.atan2(H_fix.imag, H_fix.real)))
        err_ratio = float(amp_err / amp_ref)
        err_supp_db = 20.0 * math.log10(max(err_ratio, 1e-6))

        eye_to_trunk_gain = float(amp_out / max(float(amps_trunk_unit[k]), 1e-8))
        eye_to_trunk_phase = float(math.degrees(math.atan2(bo, ao)))

        key_str = f"{f_k:.4f}"
        freq_dict[key_str] = {
            "freq_hz": round(f_k, 4),
            "amp_eye_deg": round(amp_out, 4),
            "amp_req_deg": round(float(abs(Z_ref)), 4),
            "amp_gaze_err_deg": round(amp_err, 4),
            "fix_gain": round(fix_gain, 4),
            "fix_gain_db": round(fix_gain_db, 3),
            "fix_phase_deg": round(fix_phase_deg, 2),
            "gaze_err_ratio": round(err_ratio, 4),
            "gaze_err_supp_db": round(err_supp_db, 2),
            "eye_to_trunk_gain": round(eye_to_trunk_gain, 4),
            "eye_to_trunk_phase_deg": round(eye_to_trunk_phase, 2),
        }

    return freq_dict, out_harm, ref_harm


def _compute_outside_hf_metrics(
    t_fit: np.ndarray,
    sig_deg: np.ndarray,
    harm_deg: np.ndarray,
    dt_s: float,
    f_cut_hz: float = 8.5,
) -> Dict[str, float]:
    vel_act = np.gradient(sig_deg, t_fit)
    vel_harm = np.gradient(harm_deg, t_fit)
    vel_resid = vel_act - vel_harm
    sig_vel_rms = float(np.sqrt(np.mean(vel_harm ** 2)))

    fft_freqs = np.fft.rfftfreq(len(vel_resid), d=dt_s)
    V_fft = np.fft.rfft(vel_resid - float(np.mean(vel_resid)))
    V_hp = V_fft.copy()
    V_hp[fft_freqs < f_cut_hz] = 0.0
    v_hp = np.fft.irfft(V_hp, n=len(vel_resid))
    hf_rms = float(np.sqrt(np.mean(v_hp ** 2)))
    hf_rel_pct = 100.0 * hf_rms / max(sig_vel_rms, 0.5)
    return {
        "op_vel_rms_degs": round(sig_vel_rms, 3),
        "hf_gt8p5_rms_degs": round(hf_rms, 3),
        "hf_gt8p5_rel_pct": round(hf_rel_pct, 2),
    }


def _prepare_coupled_20dof_eye_model(
    eye_params: Dict[str, float],
    neck_params: Dict[str, Any],
    is_vol3d: bool,
    prescribed_dict: Optional[Dict[str, Any]] = None,
    target_distance_m: float = 2.0,
) -> Tuple[osim.Model, osim.State, osim.Controller, osim.Controller, List[osim.Coordinate], List[osim.Muscle]]:
    ensure_libraries_loaded()
    osim.Logger.setLevelString("Error")

    model = osim.Model(MODEL_V2P4_PATH)
    model.setUseVisualizer(False)

    hn_ctrl = None
    fix_ctrl = None
    for i in range(model.getControllerSet().getSize()):
        c = model.updControllerSet().get(i)
        if "HeadNeckNeuralController" in c.getConcreteClassName():
            hn_ctrl = c
            c.set_enabled(True)
        elif c.getConcreteClassName() == "FixationController":
            fix_ctrl = c
            c.set_enabled(True)
    if hn_ctrl is None or fix_ctrl is None:
        raise RuntimeError("Missing HeadNeckNeuralController or FixationController in v2p4 model")

    # 1. Apply converged v2p4 neck champion parameters (strictly keeping neck-side visual feedback OFF)
    for k, v in neck_params.items():
        if hn_ctrl.hasProperty(k):
            _set_prop(hn_ctrl, k, v)
    for _off_prop in (
        "enable_gvs",
        "enable_auditory_fusion",
        "enable_visual_fusion",
        "enable_eye_afferents",
        "enable_eye_head_synergy",
        "enable_gaze_ray_priority",
        "enable_sensor_noise",
    ):
        if hn_ctrl.hasProperty(_off_prop):
            _set_prop(hn_ctrl, _off_prop, False)

    if is_vol3d:
        _set_prop(hn_ctrl, "enable_task_controller", True)
        _set_prop(hn_ctrl, "urgency", 0.65)
        _set_prop(hn_ctrl, "desired_rotation_vec", (0.0, 0.0, 0.0))
    else:
        _set_prop(hn_ctrl, "urgency", 0.0)
        _set_prop(hn_ctrl, "desired_rotation_vec", (0.0, 0.0, 0.0))

    # 2. Configure FixationController to fixate stationary 2.0 m world target straight ahead
    for k, v in eye_params.items():
        if fix_ctrl.hasProperty(k):
            _set_prop(fix_ctrl, k, v)
    _set_prop(fix_ctrl, "eyes_open", True)
    _set_prop(fix_ctrl, "target_is_head_relative_offset", True)
    _set_prop(fix_ctrl, "target_location", (float(target_distance_m), 0.0, 0.0))
    _set_prop(fix_ctrl, "target_velocity_world", (0.0, 0.0, 0.0))
    _set_prop(fix_ctrl, "prior_fixation_distance", 1.5)
    _set_prop(fix_ctrl, "enable_sensor_noise", False)

    # 3. Unlock all 6 eye DOFs + all 20 cervical DOFs; prescribe 6 trunk base coordinates
    cs = model.updCoordinateSet()
    eye_coord_objs: List[osim.Coordinate] = []
    for ec_name in EYE_COORDS:
        ec = cs.get(ec_name)
        ec.set_locked(False)
        ec.setDefaultValue(0.0)
        ec.setDefaultSpeedValue(0.0)
        ec.setDefaultLocked(False)
        ec.setDefaultIsPrescribed(False)
        eye_coord_objs.append(ec)

    zero_fn = osim.Constant(0.0)
    pert_coords: List[osim.Coordinate] = []
    for bname in BASE_COORDS:
        bc = cs.get(bname)
        bc.set_locked(False)
        bc.setDefaultLocked(False)
        bc.setDefaultIsPrescribed(True)
        if prescribed_dict and bname in prescribed_dict:
            bc.setPrescribedFunction(prescribed_dict[bname])
            pert_coords.append(bc)
        else:
            bc.setPrescribedFunction(zero_fn)

    skip = set(BASE_COORDS) | set(EYE_COORDS)
    neck_coords: List[osim.Coordinate] = []
    for ci in range(cs.getSize()):
        c = cs.get(ci)
        if c.getName() not in skip:
            c.set_locked(False)
            c.setDefaultLocked(False)
            c.setDefaultIsPrescribed(False)
            neck_coords.append(c)

    # 4. Enable all 72 neck muscles AND all 12 extraocular muscles
    u0_eom = float(eye_params.get("eom_tonus_excitation", 0.06))
    muscles = model.updMuscles()
    eom_muscles: List[osim.Muscle] = []
    for mi in range(muscles.getSize()):
        m = muscles.get(mi)
        m.set_appliesForce(True)
        if m.getName().startswith(("r_", "l_")):
            eom_muscles.append(m)
            if m.hasProperty("default_activation"):
                osim.PropertyHelper.setValueDouble(u0_eom, m.updPropertyByName("default_activation"))
            if m.hasProperty("enable_eye_afferents"):
                osim.PropertyHelper.setValueBool(True, m.updPropertyByName("enable_eye_afferents"))
            try:
                sp_comp = m.updComponent("spindle")
                if sp_comp.hasProperty("enable_eye_afferents"):
                    osim.PropertyHelper.setValueBool(True, sp_comp.updPropertyByName("enable_eye_afferents"))
            except Exception:
                pass

    model.finalizeConnections()
    state = model.initSystem()

    for nc in neck_coords:
        nc.setIsPrescribed(state, False)
    for ec in eye_coord_objs:
        ec.setIsPrescribed(state, False)
        ec.setLocked(state, False)
    for pc in pert_coords:
        pc.setSpeedValue(state, 0.0)

    model.realizePosition(state)
    skull = model.getBodySet().get("skull")
    q_sk = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/obs_q{idx}", q_sk.get(idx))
    for sv in (
        "rot_err_int_x", "rot_err_int_y", "rot_err_int_z",
        "vol_filt_pos_x", "vol_filt_pos_y", "vol_filt_pos_z",
    ):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/{sv}", 0.0)

    # Initialize neck & extraocular muscle activations + Mileusnic spindle fusimotor states
    k_gdyn_neck = min(max(float(neck_params.get("K_gamma_dyn", 0.58)), 0.0), 1.0)
    k_gstat_neck = min(max(float(neck_params.get("K_gamma_stat", 0.70)), 0.0), 1.0)
    k_gamma_eom = min(max(float(eye_params.get("K_eom_gamma", 0.45)), 0.0), 1.0)

    for i in range(muscles.getSize()):
        m = muscles.get(i)
        nm = m.getName()
        m.setAppliesForce(state, True)
        if nm.startswith(("r_", "l_")):
            m.setActivation(state, u0_eom)
            u_exc_e = max(0.0, u0_eom - 0.02)
            gd_e = 100.0 * k_gamma_eom * (0.25 + 0.75 * u_exc_e)
            gs_e = 100.0 * k_gamma_eom * (0.15 + 0.85 * u_exc_e)
            fd_e = (gd_e * gd_e) / (gd_e * gd_e + 3600.0)
            fs_e = (gs_e * gs_e) / (gs_e * gs_e + 3600.0)
            try:
                m.setStateVariableValue(state, "spindle/dynamic_activation", fd_e)
                m.setStateVariableValue(state, "spindle/static_activation", fs_e)
            except Exception:
                pass
        else:
            a0 = (
                float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation")))
                if m.hasProperty("default_activation")
                else 0.030
            )
            m.setActivation(state, a0)
            gd0 = 100.0 * k_gdyn_neck * (0.25 + 0.75 * a0)
            gs0 = 100.0 * k_gstat_neck * a0
            fd0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
            fs0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
            m.setStateVariableValue(state, "spindle/dynamic_activation", fd0)
            m.setStateVariableValue(state, "spindle/static_activation", fs0)
            model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fdyn_{nm}", fd0)
            model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fstat_{nm}", fs0)

    model.equilibrateMuscles(state)
    model.realizeDynamics(state)
    return model, state, hn_ctrl, fix_ctrl, eye_coord_objs, eom_muscles


def run_single_eye_test_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    if len(task) == 6:
        sample_name, mode, eye_params, neck_params, acc, save_trace = task
        trace_dir = TRACE_DIR
        pert_mode = "full"
    elif len(task) == 7:
        sample_name, mode, eye_params, neck_params, acc, save_trace, trace_dir = task
        pert_mode = "full"
    else:
        sample_name, mode, eye_params, neck_params, acc, save_trace, trace_dir, pert_mode = task[:8]
    t0 = time.time()
    is_vol3d = mode == "Eye_Vol3D"
    base_mode = mode.replace("Eye_", "")

    delay = 0.8
    ramp_duration = 1.5
    is_fast = str(pert_mode).lower() == "fast"
    eval_start_time = 4.0 if is_fast else 5.0
    prescribed_dict: Dict[str, Any] = {}
    freqs = np.array([], dtype=float)
    phases = np.array([], dtype=float)
    amps_input_unit = np.array([], dtype=float)

    if is_vol3d:
        target_time = 7.2
    else:
        if is_fast:
            pert_duration = 12.5 if base_mode in ("LatEC", "RollEC") else 9.7
        else:
            pert_duration = 20.8 if base_mode in ("LatEC", "RollEC") else 15.0
        target_time = delay + pert_duration
        if base_mode == "APEO":
            ordered_targets = sorted(CANONICAL_TARGETS, key=lambda x: x[0])
            freqs = np.array([t[0] for t in ordered_targets], dtype=float)
            K = len(freqs)
            phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
            amps_input_unit = np.array([0.0215 * (0.835 / f) / math.sqrt(K) for f in freqs], dtype=float)
            ms_spline, _ = build_c2_multisine_spline(freqs, amps_input_unit, phases, delay, ramp_duration, target_time)
            prescribed_dict = {"spine_tx": ms_spline}
        elif base_mode == "LatEC":
            df_lat, _ = load_aligned_data()
            freqs = np.array(df_lat["Frequency_Hz"], dtype=float)
            K = len(freqs)
            phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
            amps_input_unit = np.array(get_latec_amplitudes(freqs), dtype=float)
            ms_spline, _ = build_c2_multisine_spline(freqs, amps_input_unit, phases, delay, ramp_duration, target_time)
            prescribed_dict = {"spine_tz": ms_spline}
        elif base_mode == "YawMA":
            _, df_yaw = load_aligned_data()
            freqs = np.array(df_yaw["Frequency_Hz"], dtype=float)
            K = len(freqs)
            phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
            amps_input_unit = np.array(get_yawma_amplitudes_deg(freqs), dtype=float)
            ms_spline, _ = build_c2_zero_offset_spline_yaw(
                freqs, np.radians(amps_input_unit), phases, delay, ramp_duration, target_time
            )
            prescribed_dict = {"gndyaw": ms_spline}
        elif base_mode == "PitchMA":
            df_pitch = _read_csv_cols(
                os.path.join(_ROOT, "extracted_data", "Happee_2023", "PitchMA_Fig8", "aligned_PitchMA_Pitch_data.csv")
            )
            freqs = np.array(df_pitch["Frequency_Hz"], dtype=float)
            K = len(freqs)
            phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
            amps_input_unit = np.array([3.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
            prescribed_dict = _build_t1_pivot_splines(
                "pitch", freqs, np.radians(amps_input_unit), phases, delay, ramp_duration, target_time
            )
        elif base_mode == "RollEC":
            df_roll = _read_csv_cols(
                os.path.join(_ROOT, "extracted_data", "Happee_2023", "RollEC_Fig7", "aligned_RollEC_Roll_data.csv")
            )
            freqs = np.array(df_roll["Frequency_Hz"], dtype=float)
            K = len(freqs)
            phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
            amps_input_unit = np.array([2.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
            ms_spline, _ = build_c2_zero_offset_spline_yaw(
                freqs, np.radians(amps_input_unit), phases, delay, ramp_duration, target_time
            )
            prescribed_dict = {"gndroll": ms_spline}
        else:
            raise ValueError(f"Unsupported eye benchmark mode: {mode}")

    target_distance_m = 2.0
    model, state, hn_ctrl, fix_ctrl, eye_coords, eom_muscles = _prepare_coupled_20dof_eye_model(
        eye_params=eye_params,
        neck_params=neck_params,
        is_vol3d=is_vol3d,
        prescribed_dict=prescribed_dict,
        target_distance_m=target_distance_m,
    )

    skull = model.getBodySet().get("skull")
    r_eye = model.getBodySet().get("r_eye")
    l_eye = model.getBodySet().get("l_eye")

    R_H0W = _mat33_np(skull.getTransformInGround(state).R())
    X_R0 = r_eye.getTransformInGround(state)
    X_L0 = l_eye.getTransformInGround(state)
    R_R0H = R_H0W.T @ _mat33_np(X_R0.R())
    R_L0H = R_H0W.T @ _mat33_np(X_L0.R())

    p_R0_W = np.array([float(X_R0.p().get(i)) for i in range(3)], dtype=float)
    p_L0_W = np.array([float(X_L0.p().get(i)) for i in range(3)], dtype=float)
    p_cyc0_W = 0.5 * (p_R0_W + p_L0_W)
    P_tgt_W = p_cyc0_W + np.array([target_distance_m, 0.0, 0.0], dtype=float)
    fovea_0 = np.array([1.0, 0.0, 0.0], dtype=float)

    mgr = osim.Manager(model)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)  # SemiExplicitEuler2
    mgr.setIntegratorAccuracy(float(acc))
    mgr.setIntegratorMinimumStepSize(1e-4)
    mgr.setIntegratorMaximumStepSize(0.0015 if is_fast else 0.001)
    state.setTime(0.0)
    mgr.initialize(state)

    def _vol_wp_at(t_s: float) -> Tuple[float, float, float]:
        if t_s < 0.30:
            return (0.0, 0.0, 0.0)
        if t_s < 2.70:
            return (12.0, 30.0, 18.0)
        if t_s < 5.10:
            return (-10.0, -26.0, -14.0)
        return (0.0, 0.0, 0.0)

    step = 0.005
    last_wp = (0.0, 0.0, 0.0)
    t_list: List[float] = []
    head_glob_list: List[np.ndarray] = []
    eye_conj_list: List[np.ndarray] = []
    eye_req_list: List[np.ndarray] = []
    err_R_list: List[float] = []
    err_L_list: List[float] = []
    err_bino_list: List[float] = []
    err_az_list: List[float] = []
    err_el_list: List[float] = []
    slip_dps_list: List[float] = []
    verg_act_list: List[float] = []
    verg_req_list: List[float] = []
    inv_depth_list: List[float] = []
    listing_tor_list: List[float] = []
    burst_gate_list: List[float] = []
    eye_q_list: List[np.ndarray] = []
    eom_act_max_list: List[float] = []

    prev_u_R_E: Optional[np.ndarray] = None
    prev_u_L_E: Optional[np.ndarray] = None

    aborted = False
    abort_reason = ""
    abort_time_s = float(target_time)
    max_wall_s = 2800.0

    current_time = 0.0
    while current_time < target_time - 1e-12:
        if (time.time() - t0) > max_wall_s:
            aborted = True
            abort_time_s = current_time
            abort_reason = f"wall_timeout>{max_wall_s:.0f}s"
            break
        current_time = min(current_time + step, target_time)
        if is_vol3d:
            wp = _vol_wp_at(current_time)
            if wp != last_wp:
                _set_prop(hn_ctrl, "desired_rotation_vec", tuple(math.radians(v) for v in wp))
                last_wp = wp

        try:
            state = mgr.integrate(current_time)
            model.realizeVelocity(state)
        except Exception as exc:
            aborted = True
            abort_time_s = current_time
            abort_reason = f"integrator:{str(exc).splitlines()[0]}"
            break

        X_H = skull.getTransformInGround(state)
        X_R = r_eye.getTransformInGround(state)
        X_L = l_eye.getTransformInGround(state)
        R_HW = _mat33_np(X_H.R())
        R_RW = _mat33_np(X_R.R())
        R_LW = _mat33_np(X_L.R())
        if not (np.all(np.isfinite(R_HW)) and np.all(np.isfinite(R_RW)) and np.all(np.isfinite(R_LW))):
            aborted = True
            abort_time_s = current_time
            abort_reason = "non_finite_transform"
            break

        p_R_W = np.array([float(X_R.p().get(i)) for i in range(3)], dtype=float)
        p_L_W = np.array([float(X_L.p().get(i)) for i in range(3)], dtype=float)

        w_head_glob_deg = np.degrees(_so3_log_vec(R_HW @ R_H0W.T))
        R_RH = R_HW.T @ R_RW
        R_LH = R_HW.T @ R_LW
        xi_R_deg = np.degrees(_so3_log_vec(R_RH @ R_R0H.T))
        xi_L_deg = np.degrees(_so3_log_vec(R_LH @ R_L0H.T))
        xi_conj_deg = 0.5 * (xi_R_deg + xi_L_deg)

        dR_tgt = P_tgt_W - p_R_W
        dL_tgt = P_tgt_W - p_L_W
        u_R_W = dR_tgt / max(1e-9, float(np.linalg.norm(dR_tgt)))
        u_L_W = dL_tgt / max(1e-9, float(np.linalg.norm(dL_tgt)))

        g_R_W = R_RW[:, 0]
        g_L_W = R_LW[:, 0]

        err_R = math.degrees(math.acos(float(np.clip(np.dot(g_R_W, u_R_W), -1.0, 1.0))))
        err_L = math.degrees(math.acos(float(np.clip(np.dot(g_L_W, u_L_W), -1.0, 1.0))))
        err_bino = 0.5 * (err_R + err_L)

        # Signed binocular world azimuth & elevation error (act - target) [deg]
        g_cyc_W = 0.5 * (g_R_W + g_L_W)
        u_cyc_W = 0.5 * (u_R_W + u_L_W)
        az_act = math.degrees(math.atan2(-float(g_cyc_W[2]), float(g_cyc_W[0])))
        az_req = math.degrees(math.atan2(-float(u_cyc_W[2]), float(u_cyc_W[0])))
        el_act = math.degrees(math.atan2(float(g_cyc_W[1]), math.hypot(float(g_cyc_W[0]), float(g_cyc_W[2]))))
        el_req = math.degrees(math.atan2(float(u_cyc_W[1]), math.hypot(float(u_cyc_W[0]), float(u_cyc_W[2]))))

        # Required conjugate eye-in-head rotation vector in Skull frame H
        u_R_H = R_HW.T @ u_R_W
        u_L_H = R_HW.T @ u_L_W
        xi_req_R_deg = np.degrees(_geodesic_rotvec(fovea_0, u_R_H))
        xi_req_L_deg = np.degrees(_geodesic_rotvec(fovea_0, u_L_H))
        xi_req_conj_deg = 0.5 * (xi_req_R_deg + xi_req_L_deg)
        # Slot X (index 0) holds ideal 100% geometric head-roll counter-rotation (-head_roll_glob)
        xi_req_conj_deg[0] = -float(w_head_glob_deg[0])

        # Physical retinal image slip speed [deg/s] (rate of target ray across retina in local Eye frame E)
        u_R_E = R_RW.T @ u_R_W
        u_L_E = R_LW.T @ u_L_W
        if prev_u_R_E is None:
            slip_dps = 0.0
        else:
            ang_R = math.degrees(math.acos(float(np.clip(np.dot(u_R_E, prev_u_R_E), -1.0, 1.0)))) / step
            ang_L = math.degrees(math.acos(float(np.clip(np.dot(u_L_E, prev_u_L_E), -1.0, 1.0)))) / step
            slip_dps = 0.5 * (ang_R + ang_L)
        prev_u_R_E = u_R_E
        prev_u_L_E = u_L_E

        verg_act = math.degrees(math.acos(float(np.clip(np.dot(g_R_W, g_L_W), -1.0, 1.0))))
        verg_req = math.degrees(math.acos(float(np.clip(np.dot(u_R_W, u_L_W), -1.0, 1.0))))

        inv_d = _read_out_double(fix_ctrl, "estimated_inv_depth", state)
        list_tor = _read_out_double(fix_ctrl, "dbg_listing_torsion_deg", state)
        bgate = _read_out_double(fix_ctrl, "saccade_burst_gate", state)
        q_eye_deg = np.array([math.degrees(float(ec.getValue(state))) for ec in eye_coords], dtype=float)
        max_eom_a = max(float(m.getActivation(state)) for m in eom_muscles)

        t_list.append(current_time)
        head_glob_list.append(w_head_glob_deg)
        eye_conj_list.append(xi_conj_deg)
        eye_req_list.append(xi_req_conj_deg)
        err_R_list.append(err_R)
        err_L_list.append(err_L)
        err_bino_list.append(err_bino)
        err_az_list.append(az_act - az_req)
        err_el_list.append(el_act - el_req)
        slip_dps_list.append(slip_dps)
        verg_act_list.append(verg_act)
        verg_req_list.append(verg_req)
        inv_depth_list.append(inv_d)
        listing_tor_list.append(list_tor)
        burst_gate_list.append(bgate)
        eye_q_list.append(q_eye_deg)
        eom_act_max_list.append(max_eom_a)

    wall_s = round(time.time() - t0, 2)
    t_arr = np.asarray(t_list, dtype=float)
    head_arr = np.asarray(head_glob_list, dtype=float) if t_list else np.zeros((0, 3))
    eye_arr = np.asarray(eye_conj_list, dtype=float) if t_list else np.zeros((0, 3))
    req_arr = np.asarray(eye_req_list, dtype=float) if t_list else np.zeros((0, 3))
    err_bino_arr = np.asarray(err_bino_list, dtype=float)
    err_az_arr = np.asarray(err_az_list, dtype=float)
    err_el_arr = np.asarray(err_el_list, dtype=float)
    slip_arr = np.asarray(slip_dps_list, dtype=float)
    verg_act_arr = np.asarray(verg_act_list, dtype=float)
    verg_req_arr = np.asarray(verg_req_list, dtype=float)
    inv_d_arr = np.asarray(inv_depth_list, dtype=float)
    list_tor_arr = np.asarray(listing_tor_list, dtype=float)
    burst_arr = np.asarray(burst_gate_list, dtype=float)
    eye_q_arr = np.asarray(eye_q_list, dtype=float) if t_list else np.zeros((0, 6))
    eom_a_arr = np.asarray(eom_act_max_list, dtype=float)

    if save_trace and len(t_arr) > 10:
        os.makedirs(trace_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(trace_dir, f"{sample_name}_{mode}.npz"),
            t=t_arr,
            head_glob_deg=head_arr,
            eye_conj_deg=eye_arr,
            eye_req_deg=req_arr,
            err_bino_deg=err_bino_arr,
            err_az_deg=err_az_arr,
            err_el_deg=err_el_arr,
            slip_dps=slip_arr,
            verg_act_deg=verg_act_arr,
            verg_req_deg=verg_req_arr,
            inv_depth=inv_d_arr,
            listing_tor_deg=list_tor_arr,
            burst_gate=burst_arr,
            eye_q_deg=eye_q_arr,
            eom_act_max=eom_a_arr,
        )

    if aborted or len(t_arr) < 100:
        return {
            "sample": sample_name,
            "mode": mode,
            "aborted": True,
            "abort_time_s": round(abort_time_s, 3),
            "abort_reason": abort_reason,
            "wall_s": wall_s,
        }

    if is_vol3d:
        m_eval = t_arr >= 0.30
        m_ss1 = (t_arr >= 2.40) & (t_arr <= 2.68)
        m_ss2 = (t_arr >= 4.80) & (t_arr <= 5.08)
        m_ss3 = t_arr >= 6.90
        m_holds = ((t_arr >= 1.65) & (t_arr <= 2.68)) | ((t_arr >= 4.15) & (t_arr <= 5.08)) | (t_arr >= 6.10)
        m_trans = m_eval & (~m_holds)

        hv_rms = float(np.sqrt(np.mean(np.sum(np.gradient(eye_arr[m_holds], step, axis=0) ** 2, axis=1))))
        max_hv_q = float(np.max(np.abs(eye_q_arr[:, [0, 1, 3, 4]])))
        max_tor_q = float(np.max(np.abs(eye_q_arr[:, [2, 5]])))

        return {
            "sample": sample_name,
            "mode": mode,
            "aborted": False,
            "wall_s": wall_s,
            "gaze_err_rms_deg": round(float(np.sqrt(np.mean(err_bino_arr[m_eval] ** 2))), 3),
            "gaze_err_p95_deg": round(float(np.percentile(err_bino_arr[m_eval], 95)), 3),
            "gaze_err_max_deg": round(float(np.max(err_bino_arr[m_eval])), 3),
            "gaze_err_hold_rms_deg": round(float(np.sqrt(np.mean(err_bino_arr[m_holds] ** 2))), 3),
            "gaze_err_trans_rms_deg": round(float(np.sqrt(np.mean(err_bino_arr[m_trans] ** 2))), 3),
            "wp1_gaze_err_deg": round(float(np.mean(err_bino_arr[m_ss1])), 3),
            "wp2_gaze_err_deg": round(float(np.mean(err_bino_arr[m_ss2])), 3),
            "neut_gaze_err_deg": round(float(np.mean(err_bino_arr[m_ss3])), 3),
            "wp1_head_deg": np.round(head_arr[m_ss1].mean(axis=0), 2).tolist(),
            "wp1_eye_deg": np.round(eye_arr[m_ss1].mean(axis=0), 2).tolist(),
            "wp2_head_deg": np.round(head_arr[m_ss2].mean(axis=0), 2).tolist(),
            "wp2_eye_deg": np.round(eye_arr[m_ss2].mean(axis=0), 2).tolist(),
            "retinal_slip_rms_dps": round(float(np.sqrt(np.mean(slip_arr[m_eval] ** 2))), 2),
            "retinal_slip_hold_rms_dps": round(float(np.sqrt(np.mean(slip_arr[m_holds] ** 2))), 2),
            "retinal_slip_p95_dps": round(float(np.percentile(slip_arr[m_eval], 95)), 2),
            "vergence_err_rms_deg": round(float(np.sqrt(np.mean((verg_act_arr[m_eval] - verg_req_arr[m_eval]) ** 2))), 3),
            "inv_depth_end_m_inv": round(float(np.mean(inv_d_arr[m_ss3])), 3),
            "listing_torsion_rms_deg": round(float(np.sqrt(np.mean(list_tor_arr[m_eval] ** 2))), 3),
            "hold_eye_vel_rms_dps": round(hv_rms, 2),
            "saccade_burst_duty_pct": round(100.0 * float(np.mean(burst_arr[m_eval] > 0.15)), 2),
            "max_eye_hv_coord_deg": round(max_hv_q, 2),
            "max_eye_torsion_coord_deg": round(max_tor_q, 2),
            "max_eom_activation": round(float(np.max(eom_a_arr)), 3),
        }

    # 5 Eye Bode Fixation Tests (evaluation window: t >= 5.0 s)
    m_post = t_arr >= eval_start_time
    t_fit = t_arr[m_post]

    # Select primary compensatory Bode axis (0=X Torsion, 1=Y Horizontal/Yaw, 2=Z Vertical/Pitch)
    if base_mode in ("APEO", "PitchMA"):
        main_idx = 2
        bode_axis_label = "Vertical_Pitch_Z_vs_Ideal2m"
    elif base_mode in ("YawMA", "LatEC"):
        main_idx = 1
        bode_axis_label = "Horizontal_Yaw_Y_vs_Ideal2m"
    else:  # RollEC: primary sightline foveation is Y (horizontal roll-arc parallax), torsional counter-roll is X!
        main_idx = 1
        bode_axis_label = "Horizontal_Foveation_Y_vs_Ideal2m"

    sig_out = _unwrap_deg(eye_arr[m_post, main_idx])
    sig_ref = _unwrap_deg(req_arr[m_post, main_idx])
    freq_results, out_harm, ref_harm = _fit_harmonics_bode(
        t_fit, delay, eval_start_time, freqs, phases, sig_out, sig_ref, amps_input_unit
    )
    hf_metrics = _compute_outside_hf_metrics(t_fit, sig_out, out_harm, step, f_cut_hz=8.5)

    # Also compute torsional counter-roll Bode for RollEC & LatEC (eye X torsion vs -head_roll_glob)
    torsion_freq_results: Dict[str, Any] = {}
    if base_mode in ("RollEC", "LatEC"):
        tor_out = _unwrap_deg(eye_arr[m_post, 0])
        tor_ref = _unwrap_deg(req_arr[m_post, 0])  # -head_roll_glob
        torsion_freq_results, _, _ = _fit_harmonics_bode(
            t_fit, delay, eval_start_time, freqs, phases, tor_out, tor_ref, amps_input_unit
        )

    gains_db = [ abs(v["fix_gain_db"]) for v in freq_results.values() ]
    phases_abs = [ abs(v["fix_phase_deg"]) for v in freq_results.values() ]
    supp_dbs = [ v["gaze_err_supp_db"] for v in freq_results.values() ]

    max_hv_q = float(np.max(np.abs(eye_q_arr[m_post][:, [0, 1, 3, 4]])))
    max_tor_q = float(np.max(np.abs(eye_q_arr[m_post][:, [2, 5]])))

    return {
        "sample": sample_name,
        "mode": mode,
        "aborted": False,
        "wall_s": wall_s,
        "bode_axis": bode_axis_label,
        "mean_abs_gain_db_err": round(float(np.mean(gains_db)), 3),
        "max_abs_gain_db_err": round(float(np.max(gains_db)), 3),
        "mean_abs_phase_err_deg": round(float(np.mean(phases_abs)), 2),
        "max_abs_phase_err_deg": round(float(np.max(phases_abs)), 2),
        "mean_gaze_supp_db": round(float(np.mean(supp_dbs)), 2),
        "gaze_err_rms_deg": round(float(np.sqrt(np.mean(err_bino_arr[m_post] ** 2))), 3),
        "gaze_err_p95_deg": round(float(np.percentile(err_bino_arr[m_post], 95)), 3),
        "gaze_err_max_deg": round(float(np.max(err_bino_arr[m_post])), 3),
        "retinal_slip_rms_dps": round(float(np.sqrt(np.mean(slip_arr[m_post] ** 2))), 2),
        "retinal_slip_p95_dps": round(float(np.percentile(slip_arr[m_post], 95)), 2),
        "vergence_mean_deg": round(float(np.mean(verg_act_arr[m_post])), 3),
        "vergence_req_mean_deg": round(float(np.mean(verg_req_arr[m_post])), 3),
        "vergence_err_rms_deg": round(float(np.sqrt(np.mean((verg_act_arr[m_post] - verg_req_arr[m_post]) ** 2))), 3),
        "inv_depth_mean_m_inv": round(float(np.mean(inv_d_arr[m_post])), 3),
        "listing_torsion_rms_deg": round(float(np.sqrt(np.mean(list_tor_arr[m_post] ** 2))), 3),
        "saccade_burst_duty_pct": round(100.0 * float(np.mean(burst_arr[m_post] > 0.15)), 2),
        "max_eye_hv_coord_deg": round(max_hv_q, 2),
        "max_eye_torsion_coord_deg": round(max_tor_q, 2),
        "max_eom_activation": round(float(np.max(eom_a_arr[m_post])), 3),
        **hf_metrics,
        "freq_results": freq_results,
        "torsion_freq_results": torsion_freq_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 2.0 m Eye Fixation Bode (x5) + Eye_Vol3D Baseline Benchmarks.")
    ap.add_argument("--generate-samples-only", action="store_true")
    ap.add_argument("--n-lhs", type=int, default=5)
    ap.add_argument("--samples", type=str, default="all", help="Comma-separated sample names or 'all'")
    ap.add_argument("--modes", type=str, default="all", help="Comma-separated modes or 'all'")
    ap.add_argument("--workers", type=int, default=max(1, min(36, (os.cpu_count() or 4))))
    ap.add_argument("--acc", type=float, default=1e-4)
    ap.add_argument("--pert-dur", type=str, default="full", choices=("full", "fast"))
    ap.add_argument("--no-traces", action="store_true")
    ap.add_argument("--trace-dir", type=str, default=TRACE_DIR)
    ap.add_argument("--champion-json", type=str, default="", help="Optional champion JSON with {'params': ...} to evaluate instead of samples")
    ap.add_argument("--sample-label", type=str, default="Eye_Champion")
    ap.add_argument("--out", type=str, default=SUMMARY_OUT_JSON)
    args = ap.parse_args()

    if args.champion_json:
        champ_payload = json.load(open(args.champion_json, encoding="utf-8"))
        c_params = champ_payload.get("params", champ_payload)
        all_samples = {args.sample_label: c_params}
        sel_samples = [args.sample_label]
        payload = {"source_champion_json": args.champion_json, "samples": all_samples}
    else:
        if not os.path.exists(SAMPLED_SETS_JSON) or args.generate_samples_only:
            payload = generate_and_verify_sampled_sets(n_lhs=args.n_lhs)
            print(f"Generated & verified {len(payload['samples'])} literature-compliant eye parameter sets -> {SAMPLED_SETS_JSON}")
            if args.generate_samples_only:
                return
        else:
            payload = json.load(open(SAMPLED_SETS_JSON, encoding="utf-8"))

        all_samples = payload["samples"]
        sel_samples = list(all_samples.keys()) if args.samples == "all" else [s.strip() for s in args.samples.replace("+", ",").split(",") if s.strip()]
    sel_modes = list(ALL_EYE_MODES) if args.modes == "all" else [m.strip() for m in args.modes.replace("+", ",").split(",") if m.strip()]

    neck_params = json.load(open(NECK_CHAMP_JSON, encoding="utf-8"))["params"]

    tasks: List[Tuple[Any, ...]] = []
    for sname in sel_samples:
        for mode in sel_modes:
            tasks.append((sname, mode, all_samples[sname], neck_params, float(args.acc), not args.no_traces, args.trace_dir, args.pert_dur))

    print(
        f"Launching {len(tasks)} eye fixation benchmark runs ({len(sel_samples)} samples x {len(sel_modes)} modes) "
        f"with workers={args.workers}, acc={args.acc:.1e} ...",
        flush=True,
    )
    t_start = time.time()
    results_grid: Dict[str, Dict[str, Any]] = {s: {} for s in sel_samples}

    if args.workers <= 1 or len(tasks) == 1:
        for idx, tsk in enumerate(tasks, 1):
            res = run_single_eye_test_worker(tsk)
            results_grid[res["sample"]][res["mode"]] = res
            print(
                f"[{idx}/{len(tasks)}] {res['sample']} | {res['mode']} | aborted={res['aborted']} | "
                f"gaze_rms={res.get('gaze_err_rms_deg', -1):.3f} deg | slip={res.get('retinal_slip_rms_dps', -1):.2f} deg/s | "
                f"wall={res['wall_s']:.1f}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_single_eye_test_worker, tsk): tsk for tsk in tasks}
            done_cnt = 0
            for fut in as_completed(futs):
                done_cnt += 1
                res = fut.result()
                results_grid[res["sample"]][res["mode"]] = res
                print(
                    f"[{done_cnt}/{len(tasks)}] {res['sample']} | {res['mode']} | aborted={res['aborted']} | "
                    f"gaze_rms={res.get('gaze_err_rms_deg', -1):.3f} deg | slip={res.get('retinal_slip_rms_dps', -1):.2f} deg/s | "
                    f"wall={res['wall_s']:.1f}s",
                    flush=True,
                )

    summary = {
        "model": os.path.basename(MODEL_V2P4_PATH),
        "target_distance_m": 2.0,
        "integrator_acc": float(args.acc),
        "total_wall_s": round(time.time() - t_start, 2),
        "samples_metadata": payload,
        "results": results_grid,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Done in {summary['total_wall_s']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
