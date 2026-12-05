#!/usr/bin/env python3
"""TRUBA Cooperative Synced Dual-CMA-ES Optimizer for 20-DOF HYOID-96.

Exploits exact mathematical decoupling (e_eng(u=0) === 0):
  - `reflex`   (22D Zero-RPY VCR/CCR/anti-buckling/lead ROI, u=0):
      Drives APEO, LatEC, YawMA 3-axis Bode toward < 2,800 while holding
      B27.1 zigzag damping (> 31%) and B27.2 (80 N impact) gates.
  - `cortical` (13D Zero-RPY cortical attitude + C1-shift + brace ROI, u>0):
      Drives +/-50 deg Yaw, +50/-45 deg Pitch, +/-35 deg Roll within +-2 deg,
      Roll->Yaw crosstalk < 3.0 deg, steady-state ripple < 0.5 deg,
      C1 shift levelness < 1.5 deg, and 3g u=+1 brace near Zheng Fig. 6 (~0.60).
  - `dual`     (Single-node orchestrator):
      Alternates `--sync-every` (default 6) generations of reflex and cortical,
      syncing their shared best parameters every 6 generations (or `--sync-minutes 60`)
      and maintaining `logs/kuo20_coop_unified_champion.json`.

Twin-node execution on TRUBA GPFS/Lustre is also supported (`--mode reflex` on
Node 1 + `--mode cortical` on Node 2): both jobs atomically sync partner
champions every `--sync-every` generations or `--sync-minutes` minutes.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import cma
import numpy as np

try:
    import fcntl
except ImportError:
    fcntl = None

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util"), os.path.join(_ROOT, "unit_tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import ensure_libraries_loaded
from scripts.run_kuo20dof_hyoid72_bode import BASE_COORDS, EYE_COORDS, MODEL_20DOF_PATH, _mat33_np, _so3_log_vec, run_kuo20_axis_worker
from scripts.run_zheng_2g_3g_urgency_sweep import SPLEN_CAP_NAMES, T_SETTLE, T_TOTAL, build_sled_spline
from unit_tests.common import read_out_double, read_out_vec3, set_ctrl_vec3

LOG_DIR = os.path.join(_ROOT, "logs")
BEST_REFLEX_JSON = os.path.join(LOG_DIR, "kuo20_coop_best_reflex.json")
BEST_CORTICAL_JSON = os.path.join(LOG_DIR, "kuo20_coop_best_cortical.json")
UNIFIED_CHAMP_JSON = os.path.join(LOG_DIR, "kuo20_coop_unified_champion.json")
SHARED_LOCK_PATH = os.path.join(LOG_DIR, "kuo20_coop_shared.lock")
CTRL_PATH = "/controllerset/VCR_CCR_Controller"


class _SharedLock:
    """Inter-process file lock on POSIX cluster filesystems."""

    def __init__(self, lock_path: str):
        self.lock_path = lock_path
        self.fp = None

    def __enter__(self):
        if fcntl is not None:
            os.makedirs(os.path.dirname(self.lock_path), exist_ok=True)
            self.fp = open(self.lock_path, "a+", encoding="utf-8")
            fcntl.flock(self.fp.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.fp is not None:
            try:
                fcntl.flock(self.fp.fileno(), fcntl.LOCK_UN)
            finally:
                self.fp.close()
                self.fp = None


def atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def safe_load_json(path: str, default=None):
    for attempt in range(4):
        if not os.path.exists(path):
            return default
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            if attempt == 3:
                return default
            time.sleep(0.05 * (attempt + 1))
    return default


def load_osim_controller_scalars(model_path: str = MODEL_20DOF_PATH) -> Dict[str, float]:
    """Read current persisted scalar properties from <HeadNeckNeuralController> in the 20-DOF .osim."""
    root = ET.parse(model_path).getroot()
    ctrl_el = root.find(".//ControllerSet/objects/HeadNeckNeuralController")
    if ctrl_el is None:
        raise RuntimeError(f"HeadNeckNeuralController XML element not found in {model_path}")
    out: Dict[str, float] = {}
    for ch in ctrl_el:
        if ch.text is None:
            continue
        txt = ch.text.strip()
        try:
            out[ch.tag] = float(txt)
        except ValueError:
            continue
    return out


# 37-Parameter Coordinate-Free Reflex ROI (u = 0): full gain, phase, oblique CCR, & anti-buckling space
REFLEX_SPEC_BOUNDS: List[Tuple[str, float, float, float]] = [
    ("alpha_grav_ton",     -6.00,  6.00,  0.25),
    ("gamma_musc_ton",    -10.00, 10.00,  0.40),
    ("c_disc_ton",         -6.00, 28.00,  0.80),
    ("p_ton",               1.00, 35.00,  1.20),
    ("ki_grav_ton",        -2.00, 10.00,  0.25),
    ("c_musc_ki_ton",     -15.00,  2.00,  0.25),
    ("c_ton_schur",        -1.50,  2.50,  0.10),
    ("tau_ton_schur",       0.40,  2.50,  0.12),
    ("beta_ton_schur",      0.00,  0.32,  0.015),
    ("c_oto_schur",        -5.00, 22.00,  1.10),
    ("tau_oto_schur",       0.60,  3.00,  0.14),
    ("omega_sc",            0.00, 30.00,  0.60),
    ("beta_musc_sc",       -6.00,  6.00,  0.25),
    ("c_disc_sc",          -6.00, 16.00,  0.35),
    ("c_grav_sc",          -4.00,  4.00,  0.20),
    ("z_sc",                0.000, 0.400, 0.020),
    ("p_sc",                0.40, 60.00,  1.00),
    ("c_omega_p_sc",       -1.00,  2.00,  0.14),
    ("c_musc_p_sc",        -2.00,  1.00,  0.14),
    ("c_inert_sc",          0.00,  1.50,  0.08),
    ("alpha_inert_phas",  -12.00,  8.00,  0.50),
    ("gamma_musc_phas",    -6.00, 28.00,  0.80),
    ("c_disc_phas",       -25.00, 25.00,  1.00),
    ("z_phas",              0.000, 0.150, 0.008),
    ("p_phas",              0.40, 20.00,  0.40),
    ("c_disc_ccr",         -8.00, 25.00,  0.40),
    ("gamma_musc_ccr",     -8.00, 12.00,  0.30),
    ("c_grav_ccr",         -5.00,  5.00,  0.20),
    ("kappa_obliq_ccr",     0.00,  4.00,  0.20),
    ("beta_obliq_ccr",      0.000, 0.060, 0.003),
    ("c_schur_obliq_ccr",  -2.00,  3.50,  0.20),
    ("kappa_ia_local",      0.0005,0.028, 0.002),
    ("kappa_ia_synergy",    0.000, 0.018, 0.0012),
    ("z_ccr",               0.001, 0.600, 0.025),
    ("kappa_buckle",        1.00,  7.50,  0.45),
    ("beta_buckle",         0.002, 0.025, 0.002),
    ("tau_lead_pole",       0.012, 0.065, 0.0025),
    ("p_ccr",               8.00,140.00,  8.00),
    ("vcr_compliant_share", 0.00,  0.85,  0.08),
    ("omega_ton",           0.00,  8.00,  0.35),
    ("tau_ton_int",         0.40, 12.00,  0.60),
    ("Kp_mahony",           0.02,  2.50,  0.15),
    ("w_oto_mahony",        0.05,  3.00,  0.20),
    ("K_renshaw",           0.00,  0.60,  0.04),
    ("K_gamma_dyn",         0.15,  0.70,  0.10),
    ("K_gamma_stat",        0.35,  0.85,  0.08),
    ("k_act_feedback",      0.00,  0.08,  0.015),
    ("K_lig_protective",    0.01,  0.10,  0.015),
    ("tau_oto_acc_filt",    0.002, 0.012, 0.001),
    ("rfn_reweight_tau_s",  0.15,  2.50,  0.25),
    ("rfn_tilt_sigma_rad",  0.010, 0.060, 0.006),
    ("rfn_lin_acc_weight",  0.0005, 0.0200, 0.0015),
    ("rfn_vcr_boost_gain",  0.00,  4.00,  0.45),
    ("rfn_ccr_soften_frac", 0.00,  0.70,  0.10),
    ("rfn_canal_lead_add_s", 0.00, 0.50,  0.08),
    ("rfn_psc_boost_gain",  0.00,  8.00,  0.60),
    ("rfn_ccr_damp_boost",  0.00,  6.00,  0.50),
]

REFLEX_TRIAGE_STAGES: List[Tuple[str, str, int, int, List[str]]] = [
    ("S1", "HF_Phase_Gain_3to8Hz", 1, 6, [
        "tau_lead_pole", "p_ccr", "z_ccr", "vcr_compliant_share", "K_renshaw",
        "z_sc", "p_sc", "z_phas", "p_phas", "c_inert_sc", "gamma_musc_phas", "alpha_inert_phas",
    ]),
    ("S2", "MidBand_RollPhase_Crosstalk", 7, 12, [
        "Kp_mahony", "w_oto_mahony", "omega_sc", "beta_musc_sc", "c_disc_sc",
        "c_grav_sc", "c_omega_p_sc", "c_musc_p_sc", "c_disc_ccr", "gamma_musc_ccr",
        "c_grav_ccr", "c_disc_phas",
    ]),
    ("S3", "Tonic_Otolith_Schur_Buckling", 13, 16, [
        "alpha_grav_ton", "gamma_musc_ton", "c_disc_ton", "p_ton", "omega_ton",
        "tau_ton_int", "ki_grav_ton", "c_musc_ki_ton", "c_oto_schur", "tau_oto_schur",
        "kappa_buckle", "beta_buckle",
    ]),
    ("S4", "ObliqueCCR_Ia_JointPolish", 17, 20, [
        "c_ton_schur", "tau_ton_schur", "beta_ton_schur", "kappa_obliq_ccr", "beta_obliq_ccr",
        "c_schur_obliq_ccr", "kappa_ia_local", "kappa_ia_synergy", "tau_lead_pole",
        "p_ccr", "omega_sc", "K_renshaw",
    ]),
]

REFLEX_TRIAGE_PASS2_STAGES: List[Tuple[str, str, int, int, List[str]]] = [
    ("P2S1", "NeuralDampers_HF_Core", 1, 6, [
        "K_gamma_dyn", "K_gamma_stat", "k_act_feedback", "K_lig_protective",
        "tau_lead_pole", "p_ccr", "z_ccr", "vcr_compliant_share",
        "K_renshaw", "z_sc", "p_sc", "p_phas",
    ]),
    ("P2S2", "Fusimotor_MidBand_Oblique_Buckle", 7, 12, [
        "K_gamma_dyn", "K_gamma_stat", "Kp_mahony", "w_oto_mahony",
        "omega_sc", "c_disc_ccr", "gamma_musc_ccr", "kappa_obliq_ccr",
        "beta_obliq_ccr", "kappa_ia_local", "kappa_buckle", "beta_buckle",
    ]),
    ("P2S3", "Dampers_Tonic_JointPolish", 13, 16, [
        "K_gamma_dyn", "k_act_feedback", "alpha_grav_ton", "gamma_musc_ton",
        "c_disc_ton", "p_ton", "c_oto_schur", "tau_oto_schur",
        "tau_lead_pole", "p_ccr", "omega_sc", "K_renshaw",
    ]),
]

REFLEX_TRIAGE_PASS3_STAGES: List[Tuple[str, str, int, int, List[str]]] = [
    ("P3S1", "PostFix_MaxROI_RollNoise_HF", 1, 5, [
        "gamma_musc_ton", "c_disc_ton", "c_oto_schur", "gamma_musc_phas",
        "c_inert_sc", "omega_sc", "kappa_buckle", "beta_buckle",
        "tau_lead_pole", "p_ccr", "K_renshaw", "K_gamma_dyn",
    ]),
    ("P3S2", "TonicInt_MidBand_Mahony_Phas", 6, 10, [
        "ki_grav_ton", "c_musc_ki_ton", "alpha_grav_ton", "p_ton",
        "tau_oto_schur", "beta_musc_sc", "c_disc_phas", "alpha_inert_phas",
        "p_phas", "z_sc", "Kp_mahony", "w_oto_mahony",
    ]),
    ("P3S3", "ObliqueCCR_Dampers_Polish", 11, 14, [
        "c_disc_ccr", "gamma_musc_ccr", "kappa_obliq_ccr", "beta_obliq_ccr",
        "c_schur_obliq_ccr", "kappa_ia_local", "z_ccr", "K_gamma_stat",
        "k_act_feedback", "K_lig_protective", "tau_lead_pole", "gamma_musc_ton",
    ]),
    ("P3S4", "Exact15p8s_Bode_B27_JointPolish", 15, 20, [
        "gamma_musc_ton", "c_disc_ton", "c_oto_schur", "gamma_musc_phas",
        "c_inert_sc", "omega_sc", "kappa_buckle", "beta_buckle",
        "tau_lead_pole", "p_ccr", "K_renshaw", "K_gamma_dyn",
    ]),
]

VCR_CCR_UNIFIED_STAGES: List[Tuple[str, str, int, int, List[str]]] = [
    ("VC1", "VCR_vs_CCR_Peterka_5Axis", 1, 20, [
        "alpha_grav_ton", "gamma_musc_ton", "c_disc_ton", "p_ton", "omega_ton",
        "ki_grav_ton", "c_musc_ki_ton", "c_ton_schur", "beta_ton_schur", "c_oto_schur", "tau_oto_schur",
        "omega_sc", "beta_musc_sc", "c_disc_sc", "c_grav_sc", "p_sc", "z_sc", "c_inert_sc",
        "alpha_inert_phas", "gamma_musc_phas", "c_disc_phas", "z_phas", "p_phas",
        "c_disc_ccr", "gamma_musc_ccr", "c_grav_ccr", "z_ccr", "p_ccr",
        "kappa_obliq_ccr", "c_schur_obliq_ccr", "kappa_buckle", "beta_buckle", "tau_lead_pole",
        "rfn_reweight_tau_s", "rfn_tilt_sigma_rad", "rfn_lin_acc_weight",
        "rfn_vcr_boost_gain", "rfn_ccr_soften_frac",
        "rfn_canal_lead_add_s", "rfn_psc_boost_gain", "rfn_ccr_damp_boost",
    ]),
]

# 14-Parameter Coordinate-Free Cortical Voluntary + C1-Shift + Sled-Brace ROI (u > 0)
CORTICAL_SPEC_BOUNDS: List[Tuple[str, float, float, float]] = [
    ("k_iso_task",       1.00, 18.00, 1.00),
    ("omega_task",       1.50, 10.00, 0.55),
    ("zeta_task",        0.78,  2.00, 0.10),
    ("c_grav_task",      0.00,  2.00, 0.16),
    ("c_musc_task",      0.00,  0.80, 0.08),
    ("c_disc_task",      0.10,  2.00, 0.14),
    ("ki_task",          0.50,  4.50, 0.25),
    ("fc_voluntary",     1.80,  4.20, 0.22),
    ("beta_buckle_vol",  0.001, 0.025, 0.0022),
    ("trajectory_tau",   0.22,  0.55, 0.035),
    ("omega_shift",      0.20,  2.50, 0.16),
    ("zeta_shift",       0.04,  0.60, 0.04),
    ("ki_shift",         0.04,  1.20, 0.08),
    ("c_ff_shift",       0.80,  5.00, 0.30),
]


def build_specs_from_osim(anchor: Dict[str, float]):
    """Build normalized parameter specs centered on the persisted .osim/champion & verify Zero-RPY."""
    refl_set = {k for k, *_ in REFLEX_SPEC_BOUNDS}
    for sid, _, _, _, stage_names in REFLEX_TRIAGE_STAGES + REFLEX_TRIAGE_PASS2_STAGES + REFLEX_TRIAGE_PASS3_STAGES:
        missing = [k for k in stage_names if k not in refl_set]
        assert not missing, f"Stage {sid} names missing from REFLEX_SPEC_BOUNDS: {missing}"
    all_names = [k for k, *_ in REFLEX_SPEC_BOUNDS] + [k for k, *_ in CORTICAL_SPEC_BOUNDS]
    rpy_hits = re.findall(r"(?i)(pitch|yaw|(?<!cont)roll)", " ".join(all_names))
    assert not rpy_hits, f"RPY token forbidden in coordinate-free specs: {rpy_hits}"

    def _mk(bounds, defaults):
        out = []
        for nm, lb, ub, sig in bounds:
            x0 = float(np.clip(anchor.get(nm, defaults.get(nm, 0.5 * (lb + ub))), lb, ub))
            out.append((nm, x0, lb, ub, sig))
        return out

    reflex_defs = {"k_iso_task": 0.0}
    cort_defs = {"k_iso_task": 6.0, "beta_buckle_vol": 0.004, "fc_voluntary": 3.5, "trajectory_tau": 0.30}
    return _mk(REFLEX_SPEC_BOUNDS, reflex_defs), _mk(CORTICAL_SPEC_BOUNDS, cort_defs)


def init_kuo20_worker(overrides: Dict[str, Any], prescribed_coords=None):
    """Initialize 20-DOF HYOID-96 OpenSim model with overrides and synced spindle states."""
    import opensim as osim
    from scripts.generate_standard_plot import apply_cli_overrides_and_inspect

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
        raise RuntimeError("HeadNeckNeuralController not found")

    pairs = []
    for k, v in overrides.items():
        if not controller.hasProperty(k):
            continue
        if isinstance(v, bool):
            pairs.append((k, "true" if v else "false"))
        elif isinstance(v, (tuple, list, np.ndarray)):
            pairs.append((k, f"{float(v[0]):.15g} {float(v[1]):.15g} {float(v[2]):.15g}"))
        else:
            pairs.append((k, f"{float(v):.15g}"))
    bool_st, _, _ = apply_cli_overrides_and_inspect(controller, pairs)

    for eye_c in EYE_COORDS:
        if model.getCoordinateSet().contains(eye_c):
            c = model.updCoordinateSet().get(eye_c)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)

    zf = osim.Constant(0.0)
    for cname in BASE_COORDS:
        c = model.updCoordinateSet().get(cname)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(prescribed_coords[cname] if (prescribed_coords and cname in prescribed_coords) else zf)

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

    fus_on = bool_st["enable_fusimotor"]
    kd = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn")), 0.0), 1.0) if fus_on else 0.0
    ks = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat")), 0.0), 1.0) if fus_on else 0.0

    state = model.initSystem()
    for c in neck_coords:
        c.setIsPrescribed(state, False)
    if prescribed_coords:
        for cname in prescribed_coords:
            model.updCoordinateSet().get(cname).setSpeedValue(state, 0.0)

    model.realizePosition(state)
    skull = model.getBodySet().get("skull")
    spine = model.getBodySet().get("spine")
    R_ts0 = _mat33_np(spine.getTransformInGround(state).R()).T @ _mat33_np(skull.getTransformInGround(state).R())

    q0 = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"{CTRL_PATH}/obs_q{idx}", q0.get(idx))
    for sv in ("rot_err_int_x", "rot_err_int_y", "rot_err_int_z", "vol_filt_pos_x", "vol_filt_pos_y", "vol_filt_pos_z"):
        model.setStateVariableValue(state, f"{CTRL_PATH}/{sv}", 0.0)

    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        nm = m.getName()
        if nm.startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation"))) if m.hasProperty("default_activation") else 0.03
        m.setActivation(state, a0)
        gd0 = 100.0 * kd * (0.25 + 0.75 * a0)
        gs0 = 100.0 * ks * a0
        fd0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fs0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        m.setStateVariableValue(state, "spindle/dynamic_activation", fd0)
        m.setStateVariableValue(state, "spindle/static_activation", fs0)
        model.setStateVariableValue(state, f"{CTRL_PATH}/sp_fdyn_{nm}", fd0)
        model.setStateVariableValue(state, f"{CTRL_PATH}/sp_fstat_{nm}", fs0)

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
    return model, controller, state, mgr, skull, spine, R_ts0


def _sim_reflex_job(job: Tuple[int, str, Dict[str, float], float]) -> Dict[str, Any]:
    cid, mode, params, pert_dur = job
    if mode in ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC", "RollEC_T1"):
        ovr = [(k, str(int(v)) if k == "premotor_allocator_mode" else f"{float(v):.12g}") for k, v in params.items()]
        res = run_kuo20_axis_worker((f"c{cid}", mode, ovr, float(pert_dur)))
        return {
            "cid": cid,
            "mode": mode,
            "aborted": bool(res["aborted"]),
            "total_score": float(res["total_score"]),
            "gain_loss": float(res["gain_loss_pts"]),
            "phase_loss": float(res["phase_loss_pts"]),
            "hf_rms": float(res["hf_noise_rms"]),
            "hf_peak_hz": float(res.get("hf_peak_hz", 0.0)),
            "cross_vel_rms_degs": float(res.get("cross_vel_rms_degs", 0.0)),
        }

    if mode == "QUIET_NOISY":
        quiet_ov = dict(params)
        quiet_ov.update({
            "enable_sensor_noise": True,
            "enable_motor_noise": True,
            "noise_scale": 1.0,
            "noise_seed": 42,
        })
        m, _, st, mgr, skull, spine, R_ts0 = init_kuo20_worker(quiet_ov)
        aborted = False
        max_sway = 0.0
        t_now = 0.0
        while t_now < 1.5 - 1e-9:
            t_now = min(1.5, t_now + 0.015)
            try:
                st = mgr.integrate(t_now)
                m.realizePosition(st)
            except Exception:
                aborted = True
                break
            w = _so3_log_vec((_mat33_np(spine.getTransformInGround(st).R()).T @ _mat33_np(skull.getTransformInGround(st).R())) @ R_ts0.T)
            max_sway = max(max_sway, max(abs(math.degrees(float(w[k]))) for k in range(3)))
        return {"cid": cid, "mode": "QUIET_NOISY", "aborted": aborted, "quiet_sway_deg": max_sway}

    # Fast B27.1 + B27.2 anti-buckling gate
    import opensim as osim
    from unit_tests.common import integrate_and_sample, make_spline
    from unit_tests.test_layer7_kuo20dof import _build_kuo20_isolated

    ts_p = np.linspace(0.0, 0.80, 401)
    pulse = np.array([1.20 * 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, (t - 0.02) / 0.12)))) if t >= 0.02 else 0.0 for t in ts_p])

    def add_zig(model, _ctrl):
        pc = osim.PrescribedController()
        pc.setName("UT_ZigZag")
        for cname, sgn in [("C5_C6_pitch", +1.0), ("C4_C5_pitch", -1.0), ("C3_C4_pitch", +1.0), ("C2_C3_pitch", -1.0)]:
            act = osim.CoordinateActuator(cname)
            act.setName("zz_" + cname)
            act.setOptimalForce(1.0)
            model.addForce(act)
            pc.addActuator(act)
            pc.prescribeControlForActuator("zz_" + cname, make_spline(ts_p, sgn * pulse))
        model.addController(pc)

    m, _, st, nnames = _build_kuo20_isolated(ctrl_overrides=params, extra_setup_fn=add_zig)
    cs = m.getCoordinateSet()
    aborted = False
    try:
        tr = integrate_and_sample(
            m, st, t_end=0.65, dt=0.13,
            probe_fn=lambda t, s: {"q_rms": math.sqrt(float(np.mean([math.degrees(cs.get(cn).getValue(s)) ** 2 for cn in nnames])))},
        )
        q_rms = float(tr[-1]["q_rms"])
    except Exception:
        aborted = True
        q_rms = 99.0
    # Offline reference OFF q_rms on persisted model = 2.177 deg
    b27_pct = 100.0 * (2.177 - q_rms) / 2.177
    return {"cid": cid, "mode": "B27_1", "aborted": aborted, "q_rms": q_rms, "b27_pct": b27_pct}


def _sim_cortical_job(job: Tuple[int, str, Dict[str, float]]) -> Dict[str, Any]:
    cid, task_kind, params = job
    ov = dict(params)

    if task_kind in ("vol_pitch", "vol_roll", "vol_yaw"):
        if task_kind == "vol_pitch":
            phases = [(0.0, 2.0, 0.0, 0.0, +50.0, 1.0), (2.0, 4.2, 0.0, 0.0, -45.0, 1.0), (4.2, 5.7, 0.0, 0.0, 0.0, 0.6)]
            ax_idx, oth = 2, (0, 1)
        elif task_kind == "vol_roll":
            phases = [(0.0, 2.0, +35.0, 0.0, 0.0, 1.0), (2.0, 4.2, -35.0, 0.0, 0.0, 1.0), (4.2, 5.7, 0.0, 0.0, 0.0, 0.6)]
            ax_idx, oth = 0, (1, 2)
        else:
            phases = [(0.0, 2.0, 0.0, +50.0, 0.0, 1.0), (2.0, 4.2, 0.0, -50.0, 0.0, 1.0), (4.2, 5.7, 0.0, 0.0, 0.0, 0.6)]
            ax_idx, oth = 1, (0, 2)

        m, c, st, mgr, skull, spine, R_ts0 = init_kuo20_worker(ov)
        p_urg = c.updPropertyByName("urgency")
        t_now, cur_p, dt = 0.0, -1, 0.015
        aborted = False
        ts, rpy = [], []
        while t_now < 5.7 - 1e-9:
            for idx_p, (t0, t1, r_d, y_d, p_d, u_d) in enumerate(phases):
                if t0 - 1e-9 <= t_now < t1 - 1e-9:
                    if idx_p != cur_p:
                        cur_p = idx_p
                        import opensim as osim
                        osim.PropertyHelper.setValueDouble(float(u_d), p_urg)
                        set_ctrl_vec3(c, "desired_rotation_vec", (math.radians(r_d), math.radians(y_d), math.radians(p_d)))
                    break
            t_now = min(5.7, t_now + dt)
            try:
                st = mgr.integrate(t_now)
                m.realizePosition(st)
            except Exception:
                aborted = True
                break
            w = _so3_log_vec((_mat33_np(spine.getTransformInGround(st).R()).T @ _mat33_np(skull.getTransformInGround(st).R())) @ R_ts0.T)
            ts.append(t_now)
            rpy.append([math.degrees(float(w[0])), math.degrees(float(w[1])), math.degrees(float(w[2]))])

        if aborted or not ts:
            return {"cid": cid, "kind": task_kind, "aborted": True, "loss": 1e5}
        t_arr = np.asarray(ts)
        rpy_arr = np.asarray(rpy)
        ss_errs, ripples, xtalks = [], [], []
        tgts_map = {"vol_pitch": [+50.0, -45.0, 0.0], "vol_roll": [+35.0, -35.0, 0.0], "vol_yaw": [+50.0, -50.0, 0.0]}[task_kind]
        for (t0, t1, *_), tgt in zip(phases, tgts_map):
            msk_tail = (t_arr >= t1 - 0.40) & (t_arr <= t1)
            msk_ph = (t_arr >= t0) & (t_arr <= t1)
            main_tail = rpy_arr[msk_tail, ax_idx]
            ss_errs.append(abs(float(np.mean(main_tail)) - tgt))
            ripples.append(float(np.max(main_tail) - np.min(main_tail)))
            xtalks.append(max(float(np.max(np.abs(rpy_arr[msk_ph, o]))) for o in oth))
        roll_yaw_xt = float(np.max(np.abs(rpy_arr[:, 1]))) if task_kind == "vol_roll" else max(xtalks)
        roll_rev_yaw_vel_rms = 0.0
        rev_vel_pen = 0.0
        if task_kind == "vol_roll":
            dy_dt = np.gradient(rpy_arr[:, 1], t_arr)
            msk_rev = t_arr >= 2.0
            if np.any(msk_rev):
                roll_rev_yaw_vel_rms = float(np.sqrt(np.mean(dy_dt[msk_rev] ** 2)))
                rev_vel_pen = 0.5 * (roll_rev_yaw_vel_rms ** 2)
        err_hinge = sum(max(0.0, e - 2.0) ** 2 for e in ss_errs) * 80.0 + sum(ss_errs) * 5.0
        xt_hinge = (max(0.0, roll_yaw_xt - 3.0) ** 2) * 80.0 + roll_yaw_xt * 2.5
        rip_hinge = sum(max(0.0, r - 0.5) ** 2 for r in ripples) * 80.0 + sum(ripples) * 4.0
        return {
            "cid": cid, "kind": task_kind, "aborted": False,
            "ss_errs": ss_errs, "ripples": ripples, "roll_yaw_xt": roll_yaw_xt,
            "roll_rev_yaw_vel_rms": roll_rev_yaw_vel_rms,
            "loss": err_hinge + xt_hinge + rip_hinge + rev_vel_pen,
        }

    if task_kind in ("sh_ap_pos", "sh_ap_neg", "sh_lat_pos"):
        spec_map = {
            "sh_ap_pos":  ((+0.020, 0.0, 0.0), 0, +2.0),
            "sh_ap_neg":  ((-0.015, 0.0, 0.0), 0, -1.5),
            "sh_lat_pos": ((0.0, 0.0, +0.006), 2, +0.6),
        }
        tgt_m, c_idx, tgt_cm = spec_map[task_kind]
        ov["w_translation"] = 1.0
        ov["urgency"] = 0.55
        ov["desired_translation_vec"] = tgt_m
        m, _, st, mgr, skull, spine, R_ts0 = init_kuo20_worker(ov)
        c1 = m.getBodySet().get("cerv1")
        m.realizePosition(st)
        d0 = float(c1.getTransformInGround(st).p().get(c_idx) - spine.getTransformInGround(st).p().get(c_idx))
        aborted = False
        max_att = 0.0
        sh_cm = 0.0
        for tn in np.linspace(0.05, 1.80, 36):
            try:
                st = mgr.integrate(float(tn))
                m.realizePosition(st)
            except Exception:
                aborted = True
                break
            sh_cm = 100.0 * (float(c1.getTransformInGround(st).p().get(c_idx) - spine.getTransformInGround(st).p().get(c_idx)) - d0)
            w = _so3_log_vec((_mat33_np(spine.getTransformInGround(st).R()).T @ _mat33_np(skull.getTransformInGround(st).R())) @ R_ts0.T)
            max_att = max(max_att, max(abs(math.degrees(float(w[k]))) for k in range(3)))
        if aborted:
            return {"cid": cid, "kind": task_kind, "aborted": True, "loss": 5e4}
        err_cm = abs(sh_cm - tgt_cm)
        lvl_pen = max(0.0, max_att - 1.5) ** 2 * 25.0 + max_att * 1.5
        return {"cid": cid, "kind": task_kind, "aborted": False, "err_cm": err_cm, "max_att": max_att, "loss": 40.0 * (err_cm ** 2) + lvl_pen}

    # sled_3g_u1
    sp_sled = build_sled_spline(3.0, sign_x=-1.0)
    ov["urgency"] = 1.0
    m, _, st, mgr, skull, spine, R_ts0 = init_kuo20_worker(ov, prescribed_coords={"spine_tx": sp_sled})
    muscles = m.getMuscles()
    spl_m = [muscles.get(n) for n in SPLEN_CAP_NAMES]
    pk_flex, pk_spl = 0.0, 0.0
    aborted = False
    t_now = 0.0
    while t_now < T_TOTAL - 1e-9:
        t_now = min(T_TOTAL, t_now + 0.008)
        try:
            st = mgr.integrate(t_now)
            m.realizePosition(st)
        except Exception:
            aborted = True
            break
        if t_now >= T_SETTLE:
            w = _so3_log_vec((_mat33_np(spine.getTransformInGround(st).R()).T @ _mat33_np(skull.getTransformInGround(st).R())) @ R_ts0.T)
            pk_flex = max(pk_flex, -math.degrees(float(w[2])))
            pk_spl = max(pk_spl, float(np.mean([mu.getActivation(st) for mu in spl_m])))
    if aborted:
        return {"cid": cid, "kind": task_kind, "aborted": True, "loss": 5e4}
    spl_pen = 120.0 * ((pk_spl - 0.60) ** 2)
    return {"cid": cid, "kind": task_kind, "aborted": False, "pk_flex": pk_flex, "pk_spl": pk_spl, "loss": spl_pen}


def evaluate_reflex_population(
    pool,
    cands: List[np.ndarray],
    names: List[str],
    partner_cort: Dict[str, float],
    bode_dur: float = 15.8,
    b27_top_k: int = 10,
    base_refl: Optional[Dict[str, float]] = None,
    quiet_noisy_gate: bool = False,
    fixed_params: Optional[Dict[str, Any]] = None,
    include_pitch_roll: bool = False,
    b27_floor: float = 31.0,
    pr_weight: float = 0.50,
):
    pert_dur = max(4.0, float(bode_dur) - 0.8)
    active_bode_modes = ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC") if include_pitch_roll else ("APEO", "LatEC", "YawMA")
    cand_params: List[Dict[str, float]] = []
    cand_refl_dicts: List[Dict[str, float]] = []
    run_all_b27 = int(b27_top_k) >= len(cands)
    jobs = []
    for i, vec in enumerate(cands):
        r_full = dict(base_refl) if base_refl is not None else {}
        for k, v in zip(names, vec):
            r_full[k] = float(v)
        p = dict(partner_cort)
        p.update(r_full)
        if fixed_params:
            p.update(fixed_params)
        cand_refl_dicts.append(r_full)
        cand_params.append(p)
        for mode in active_bode_modes:
            mode_pert_dur = max(pert_dur, 20.8) if mode in ("LatEC", "RollEC", "RollEC_T1") else pert_dur
            jobs.append((i, mode, p, mode_pert_dur))
        if run_all_b27:
            jobs.append((i, "B27_1", p, pert_dur))
        if quiet_noisy_gate:
            jobs.append((i, "QUIET_NOISY", p, pert_dur))

    by_c: Dict[int, Dict[str, Any]] = {i: {} for i in range(len(cands))}
    for fut in as_completed([pool.submit(_sim_reflex_job, j) for j in jobs]):
        r = fut.result()
        by_c[r["cid"]][r["mode"]] = r

    top_ids: List[int] = []
    if not run_all_b27:
        prelim = []
        for i in range(len(cands)):
            d = by_c[i]
            s_a, s_l, s_y = d["APEO"]["total_score"], d["LatEC"]["total_score"], d["YawMA"]["total_score"]
            pr_term = float(pr_weight) * (d["PitchMA"]["total_score"] + d["RollEC"]["total_score"]) if include_pitch_roll else 0.0
            hf_osc_pen = 150.0 * sum(d[m]["hf_rms"] ** 2 for m in active_bode_modes)
            abt = any(d[m]["aborted"] for m in active_bode_modes)
            bode_obj = (s_a + s_l + s_y) + 1.2 * max(s_a, s_l, s_y) + pr_term + hf_osc_pen + (100000.0 if abt else 0.0)
            prelim.append((bode_obj, i))
        prelim.sort(key=lambda t: t[0])

        top_ids = [i for obj, i in prelim[:max(0, int(b27_top_k))] if obj < 1e5]
        if top_ids:
            b27_jobs = [(i, "B27_1", cand_params[i], pert_dur) for i in top_ids]
            for fut in as_completed([pool.submit(_sim_reflex_job, j) for j in b27_jobs]):
                r = fut.result()
                by_c[r["cid"]]["B27_1"] = r

    fallback_pen = 0.0
    if not run_all_b27 and top_ids:
        fallback_pen = max(
            ((max(0.0, float(b27_floor) - float(by_c[i]["B27_1"]["b27_pct"])) ** 2) * 800.0 for i in top_ids if "B27_1" in by_c[i]),
            default=0.0,
        )

    fit, recs = [], []
    for i, vec in enumerate(cands):
        d = by_c[i]
        s_a, s_l, s_y = d["APEO"]["total_score"], d["LatEC"]["total_score"], d["YawMA"]["total_score"]
        s_3ax = s_a + s_l + s_y
        s_pma = float(d["PitchMA"]["total_score"]) if include_pitch_roll else 0.0
        s_rec = float(d["RollEC"]["total_score"]) if include_pitch_roll else 0.0
        pr_term = float(pr_weight) * (s_pma + s_rec) if include_pitch_roll else 0.0
        hf_osc_pen = 150.0 * sum(d[m]["hf_rms"] ** 2 for m in active_bode_modes)
        max_hf_rms = max(float(d[m]["hf_rms"]) for m in active_bode_modes)
        b27_rec = d.get("B27_1")
        if b27_rec is not None:
            b27 = float(b27_rec["b27_pct"])
            b27_pen = (max(0.0, float(b27_floor) - b27) ** 2) * 800.0
        else:
            b27 = max(float(b27_floor), 31.8)
            b27_pen = fallback_pen
        abt = any(d[m]["aborted"] for m in d)
        bal = max(s_a, s_l, s_y)
        q_rec = d.get("QUIET_NOISY")
        q_sway = float(q_rec["quiet_sway_deg"]) if q_rec is not None else 0.0
        sway_pen = ((max(0.0, q_sway - 1.25) ** 2) * 1500.0) if quiet_noisy_gate else 0.0
        rank = s_3ax + 1.2 * bal + pr_term + hf_osc_pen + b27_pen + sway_pen + (100000.0 if abt else 0.0)
        fit.append(rank)
        rec_item = {
            "rank": round(rank, 2),
            "APEO": round(s_a, 2),
            "LatEC": round(s_l, 2),
            "YawMA": round(s_y, 2),
            "sum3": round(s_3ax, 2),
            "max_hf_rms": round(max_hf_rms, 3),
            "b27_pct": round(b27, 2),
            "b27_checked": b27_rec is not None,
            "quiet_sway_deg": round(q_sway, 2),
            "bode_dur_s": round(0.8 + pert_dur, 2),
            "aborted": abt,
            "params": cand_refl_dicts[i],
        }
        if include_pitch_roll:
            rec_item["PitchMA"] = round(s_pma, 2)
            rec_item["RollEC"] = round(s_rec, 2)
        recs.append(rec_item)
    return fit, recs


def evaluate_cortical_population(
    pool,
    cands: List[np.ndarray],
    names: List[str],
    partner_refl: Dict[str, float],
    fixed_params: Optional[Dict[str, Any]] = None,
):
    tasks = ("vol_pitch", "vol_roll", "vol_yaw", "sh_ap_pos", "sh_ap_neg", "sh_lat_pos", "sled_3g_u1")
    jobs = []
    for i, vec in enumerate(cands):
        p = dict(partner_refl)
        for k, v in zip(names, vec):
            p[k] = float(v)
        if fixed_params:
            p.update(fixed_params)
        for tk in tasks:
            jobs.append((i, tk, p))

    by_c: Dict[int, Dict[str, Any]] = {i: {} for i in range(len(cands))}
    futs = [pool.submit(_sim_cortical_job, j) for j in jobs]
    for fut in as_completed(futs):
        r = fut.result()
        by_c[r["cid"]][r["kind"]] = r

    fit, recs = [], []
    for i, vec in enumerate(cands):
        d = by_c[i]
        loss = sum(float(d[tk]["loss"]) for tk in tasks)
        abt = any(d[tk]["aborted"] for tk in tasks)
        fit.append(loss + (1e5 if abt else 0.0))
        recs.append({
            "rank": round(loss, 2),
            "aborted": abt,
            "max_vol_err_deg": round(max(max(d[tk].get("ss_errs", [99.0])) for tk in ("vol_pitch", "vol_roll", "vol_yaw")), 2),
            "roll_yaw_xt_deg": round(float(d["vol_roll"].get("roll_yaw_xt", 99.0)), 2),
            "roll_rev_yaw_vel_rms": round(float(d["vol_roll"].get("roll_rev_yaw_vel_rms", 0.0)), 2),
            "max_ripple_deg": round(max(max(d[tk].get("ripples", [99.0])) for tk in ("vol_pitch", "vol_roll", "vol_yaw")), 2),
            "sled_3g_splen": round(float(d["sled_3g_u1"].get("pk_spl", 0.0)), 3),
            "params": {k: float(v) for k, v in zip(names, vec)},
        })
    return fit, recs


def _make_es(specs, popsize: int, seed: int, sigma0: float = 0.35):
    x0 = np.asarray([s[1] for s in specs], dtype=float)
    lb = np.asarray([s[2] for s in specs], dtype=float)
    ub = np.asarray([s[3] for s in specs], dtype=float)
    sds = np.asarray([s[4] for s in specs], dtype=float)
    opts = {
        "bounds": [lb.tolist(), ub.tolist()],
        "CMA_stds": sds.tolist(),
        "popsize": int(popsize),
        "seed": int(seed),
        "verb_disp": 0,
        "verb_log": 0,
    }
    return cma.CMAEvolutionStrategy(x0.tolist(), float(sigma0), opts), lb, ub


def _select_triage_stage(gen: int, stages: List[Tuple[str, str, int, int, List[str]]] = REFLEX_TRIAGE_STAGES) -> Tuple[str, str, int, int, List[str]]:
    for st in stages:
        if st[2] <= gen <= st[3]:
            return st
    return stages[-1]


def sync_partners(
    best_r: Dict[str, Any],
    best_c: Dict[str, Any],
    my_role: str,
    gen: int,
    fixed_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Atomically exchange champions between reflex and cortical sub-swarms."""
    with _SharedLock(SHARED_LOCK_PATH):
        if my_role in ("reflex", "dual") and best_r:
            cur = safe_load_json(BEST_REFLEX_JSON, None)
            if cur is None:
                atomic_write_json(BEST_REFLEX_JSON, best_r)
            else:
                new_exact = float(best_r.get("bode_dur_s", 15.8)) >= 15.7
                cur_exact = float(cur.get("bode_dur_s", 0.0)) >= 15.7
                if (new_exact and not cur_exact) or (new_exact == cur_exact and float(best_r["rank"]) < float(cur.get("rank", 1e18))):
                    atomic_write_json(BEST_REFLEX_JSON, best_r)
        if my_role in ("cortical", "dual") and best_c:
            cur = safe_load_json(BEST_CORTICAL_JSON, None)
            if cur is None or float(best_c["rank"]) < float(cur.get("rank", 1e18)):
                atomic_write_json(BEST_CORTICAL_JSON, best_c)

        r_doc = safe_load_json(BEST_REFLEX_JSON, best_r) or best_r
        c_doc = safe_load_json(BEST_CORTICAL_JSON, best_c) or best_c
        merged = {}
        merged.update(r_doc.get("params", {}))
        merged.update(c_doc.get("params", {}))
        if fixed_params:
            merged.update(fixed_params)
        atomic_write_json(UNIFIED_CHAMP_JSON, {
            "synced_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "gen": gen,
            "reflex_summary": {k: v for k, v in r_doc.items() if k != "params"},
            "cortical_summary": {k: v for k, v in c_doc.items() if k != "params"},
            "params": merged,
        })
        return r_doc.get("params", {}), c_doc.get("params", {})


def main() -> int:
    global BEST_REFLEX_JSON, BEST_CORTICAL_JSON, UNIFIED_CHAMP_JSON, SHARED_LOCK_PATH
    ap = argparse.ArgumentParser(description="TRUBA Cooperative Synced Dual-CMA-ES (20-DOF HYOID-96)")
    ap.add_argument("--mode", choices=["reflex", "cortical", "dual"], default="dual")
    ap.add_argument("--tag", default="", help="Optional output tag prefix (e.g. qpfree -> logs/kuo20_coop_qpfree_*)")
    ap.add_argument("--seed-champion", default=os.path.join(LOG_DIR, "kuo20_coop_unified_champion.json"),
                    help="Fallback seed champion JSON when tagged unified champion does not exist yet")
    ap.add_argument("--premotor-mode", type=int, default=-1, help="Fixed premotor_allocator_mode (-1=model default)")
    ap.add_argument("--tau-premotor", type=float, default=0.005, help="Fixed tau_premotor_ode when --premotor-mode >= 0")
    ap.add_argument("--gamma-premotor", type=float, default=3.0, help="Fixed gamma_premotor_ode when --premotor-mode >= 0")
    ap.add_argument("--tau-gf", type=float, default=0.005, help="Fixed tau_gf_ode when --premotor-mode >= 0")
    ap.add_argument("--pop-reflex", type=int, default=32)
    ap.add_argument("--pop-cortical", type=int, default=14)
    ap.add_argument("--sigma-reflex", type=float, default=0.28, help="Initial global CMA-ES sigma for Reflex ROI (default: 0.28)")
    ap.add_argument("--sigma-cortical", type=float, default=0.45, help="Initial global CMA-ES sigma for Cortical ROI (default: 0.45)")
    ap.add_argument("--bode-duration", type=float, default=15.8, help="Reflex Bode total duration [s] (e.g. 10.5 for fast screening)")
    ap.add_argument("--exact-after-gen", type=int, default=0, help="Switch to full 15.8s exact Bode for gens > N (0=disable)")
    ap.add_argument("--b27-top-k", type=int, default=10, help="Evaluate B27_1 gate on top K Bode candidates per gen")
    ap.add_argument("--b27-floor", type=float, default=31.0, help="B27.1 zigzag damping floor %% (default: 31.0)")
    ap.add_argument("--include-pitch-roll", action="store_true", help="Include T1-pivoted PitchMA and seat-pivoted RollEC alongside APEO/LatEC/YawMA")
    ap.add_argument("--pr-weight", type=float, default=0.50, help="Weight on (PitchMA + RollEC) when --include-pitch-roll is set (default: 0.50)")
    ap.add_argument("--vcr-ccr-unified", action="store_true", help="Run focused 14D VCR vs CCR unified 5-axis stage (VC1)")
    ap.add_argument("--triage-stages", action="store_true", help="Run focused block-coordinate reflex triage stages (S1->S4)")
    ap.add_argument("--triage-pass2", action="store_true", help="Run Pass-2 triage stages with neural dampers (P2S1->P2S3)")
    ap.add_argument("--triage-pass3", action="store_true", help="Run Pass-3 noise-gated triage stages with fixed C++ (P3S1->P3S4)")
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--sync-every", type=int, default=6, help="Sync best parameters every N generations (default: 6)")
    ap.add_argument("--sync-minutes", type=float, default=60.0, help="Also force sync if elapsed >= M minutes (default: 60)")
    ap.add_argument("--workers", type=int, default=112)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-seed-champion", action="store_true", help="Do not overlay champion JSON onto .osim anchor")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    prefix = f"kuo20_coop_{args.tag.strip()}" if args.tag.strip() else "kuo20_coop"
    BEST_REFLEX_JSON = os.path.join(LOG_DIR, f"{prefix}_best_reflex.json")
    BEST_CORTICAL_JSON = os.path.join(LOG_DIR, f"{prefix}_best_cortical.json")
    UNIFIED_CHAMP_JSON = os.path.join(LOG_DIR, f"{prefix}_unified_champion.json")
    SHARED_LOCK_PATH = os.path.join(LOG_DIR, f"{prefix}_shared.lock")

    fixed_premotor: Optional[Dict[str, Any]] = None
    if int(args.premotor_mode) >= 0:
        fixed_premotor = {
            "premotor_allocator_mode": int(args.premotor_mode),
            "tau_premotor_ode": float(args.tau_premotor),
            "gamma_premotor_ode": float(args.gamma_premotor),
            "tau_gf_ode": float(args.tau_gf),
        }

    anchor = load_osim_controller_scalars()
    champ_params: Dict[str, Any] = {}
    if not args.no_seed_champion:
        seed_path = UNIFIED_CHAMP_JSON if os.path.exists(UNIFIED_CHAMP_JSON) else args.seed_champion
        champ_seed = safe_load_json(seed_path, None)
        if isinstance(champ_seed, dict) and isinstance(champ_seed.get("params"), dict):
            champ_params = champ_seed["params"]
            anchor.update({k: float(v) for k, v in champ_params.items()})
    if args.triage_pass2:
        anchor.update({
            "K_gamma_dyn": 0.35,
            "K_gamma_stat": 0.60,
            "k_act_feedback": 0.01,
            "K_lig_protective": 0.04,
        })
    elif args.triage_pass3:
        for _k, _v in (
            ("K_gamma_dyn", 0.408),
            ("K_gamma_stat", 0.620),
            ("k_act_feedback", 0.0114),
            ("K_lig_protective", 0.0444),
        ):
            if _k not in champ_params:
                anchor[_k] = _v
        anchor["kappa_buckle"] = min(float(anchor.get("kappa_buckle", 3.0)), 7.5)
    refl_specs, cort_specs = build_specs_from_osim(anchor)
    refl_names = [s[0] for s in refl_specs]
    cort_names = [s[0] for s in cort_specs]
    refl_specs_map = {s[0]: s for s in refl_specs}
    if args.vcr_ccr_unified:
        active_stages = VCR_CCR_UNIFIED_STAGES
    elif args.triage_pass3:
        active_stages = REFLEX_TRIAGE_PASS3_STAGES
    elif args.triage_pass2:
        active_stages = REFLEX_TRIAGE_PASS2_STAGES
    else:
        active_stages = REFLEX_TRIAGE_STAGES
    any_triage_flag = bool(args.vcr_ccr_unified or args.triage_stages or args.triage_pass2 or args.triage_pass3)

    if args.dry_run:
        _make_es(refl_specs, args.pop_reflex, args.seed + 11, args.sigma_reflex)
        _make_es(cort_specs, args.pop_cortical, args.seed + 29, args.sigma_cortical)
        print(
            f"[DRY-RUN OK] model={os.path.relpath(MODEL_20DOF_PATH, _ROOT)} | "
            f"reflex={len(refl_names)}D (pop={args.pop_reflex}, sigma={args.sigma_reflex:.2f}, x0[tau_lead_pole]={anchor.get('tau_lead_pole'):.4f}, x0[K_gamma_dyn]={anchor.get('K_gamma_dyn'):.3f}, x0[kappa_buckle]={np.clip(anchor.get('kappa_buckle', 3.0), 1.5, 7.5):.2f}) | "
            f"cortical={len(cort_names)}D (pop={args.pop_cortical}, sigma={args.sigma_cortical:.2f}, x0[k_iso_task]={anchor.get('k_iso_task'):.2f}, x0[zeta_task]={np.clip(anchor.get('zeta_task', 0.85), 0.78, 2.0):.2f}) | "
            f"triage_stages={bool(args.triage_stages)} triage_pass2={bool(args.triage_pass2)} triage_pass3={bool(args.triage_pass3)} | quiet_noisy_gate={bool(args.triage_pass3)} | Zero-RPY=True"
        )
        if any_triage_flag:
            for sid, slabel, g0, g1, pnames in active_stages:
                _st_specs = [(nm, refl_specs_map[nm][1], refl_specs_map[nm][2], refl_specs_map[nm][3], refl_specs_map[nm][4]) for nm in pnames]
                _make_es(_st_specs, args.pop_reflex, args.seed + 11, args.sigma_reflex)
                print(f"  [TRIAGE STAGE {sid}] Gens {g0:2d}-{g1:2d} | {len(pnames):2d}D ({slabel}): {', '.join(pnames)}")
        return 0

    full_refl_params: Dict[str, float] = {s[0]: float(s[1]) for s in refl_specs}
    use_triage = bool(any_triage_flag and args.mode == "reflex")
    use_quiet_gate = bool(args.triage_pass3 and not args.vcr_ccr_unified and args.mode == "reflex")
    ckpt_path = os.path.join(LOG_DIR, f"{prefix}_history_{args.mode}.json")
    history = safe_load_json(ckpt_path, []) if (args.resume and os.path.exists(ckpt_path)) else []
    start_gen = (int(history[-1]["gen"]) + 1) if history else 1

    disk_best_r = safe_load_json(BEST_REFLEX_JSON, None)
    if use_triage and not history:
        if (not args.triage_pass2) and (not args.triage_pass3) and disk_best_r and float(disk_best_r.get("bode_dur_s", 0.0)) >= 15.7:
            best_r = disk_best_r
            full_refl_params.update({k: float(v) for k, v in best_r.get("params", {}).items() if k in refl_specs_map})
        else:
            best_r = {"rank": 1e18, "bode_dur_s": float(args.bode_duration), "params": dict(full_refl_params)}
    else:
        best_r = disk_best_r or {"rank": 1e18, "bode_dur_s": float(args.bode_duration), "params": dict(full_refl_params)}
        full_refl_params.update({k: float(v) for k, v in best_r.get("params", {}).items() if k in refl_specs_map})
    best_c = safe_load_json(BEST_CORTICAL_JSON, None) or {"rank": 1e18, "params": {s[0]: s[1] for s in cort_specs}}
    partner_r, partner_c = sync_partners(best_r, best_c, args.mode, 0, fixed_params=fixed_premotor)

    es_r, lb_r, ub_r = _make_es(refl_specs, args.pop_reflex, args.seed + 11, args.sigma_reflex) if (args.mode in ("reflex", "dual") and not use_triage) else (None, None, None)
    es_c, lb_c, ub_c = _make_es(cort_specs, args.pop_cortical, args.seed + 29, args.sigma_cortical) if args.mode in ("cortical", "dual") else (None, None, None)

    cur_stage_id: Optional[str] = None
    active_r_names: List[str] = list(refl_names)
    stage_seeded = False
    if history:
        if use_triage:
            resume_st = _select_triage_stage(start_gen, active_stages)
            cur_stage_id, slabel, g0, g1, active_r_names = resume_st
            stage_specs = [
                (nm, float(np.clip(full_refl_params[nm], refl_specs_map[nm][2], refl_specs_map[nm][3])), refl_specs_map[nm][2], refl_specs_map[nm][3], refl_specs_map[nm][4])
                for nm in active_r_names
            ]
            es_r, lb_r, ub_r = _make_es(stage_specs, args.pop_reflex, args.seed + 11 + g0, args.sigma_reflex)
            for h in history:
                if h.get("stage") == cur_stage_id and "refl_cands" in h:
                    es_r.ask()
                    es_r.tell([np.asarray(c["vec"]) for c in h["refl_cands"]], [float(c["rank"]) for c in h["refl_cands"]])
                    stage_seeded = True
        else:
            for h in history:
                if es_r is not None and "refl_cands" in h:
                    es_r.ask()
                    es_r.tell([np.asarray(c["vec"]) for c in h["refl_cands"]], [float(c["rank"]) for c in h["refl_cands"]])
                if es_c is not None and "cort_cands" in h:
                    es_c.ask()
                    es_c.tell([np.asarray(c["vec"]) for c in h["cort_cands"]], [float(c["rank"]) for c in h["cort_cands"]])
        print(f"[RESUME] mode={args.mode} from Gen {start_gen}", flush=True)

    seeded_r = any("refl_cands" in h for h in history)
    seeded_c = any("cort_cands" in h for h in history)
    exact_switched = any(h.get("exact_bode_active") for h in history)
    print(
        f"[START] mode={args.mode} triage={use_triage} pass2={bool(args.triage_pass2)} pass3={bool(args.triage_pass3)} "
        f"quiet_noisy_gate={use_quiet_gate} workers={args.workers} pop_reflex={args.pop_reflex} "
        f"pop_cortical={args.pop_cortical} bode_dur={args.bode_duration:.1f}s exact_after={args.exact_after_gen} "
        f"b27_top_k={args.b27_top_k} gens={args.gens} sync_every={args.sync_every}gens "
        f"sync_minutes={args.sync_minutes:.0f}m champion={UNIFIED_CHAMP_JSON}",
        flush=True,
    )
    last_sync_wall = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for gen in range(start_gen, args.gens + 1):
            t_g = time.time()
            rec_g: Dict[str, Any] = {"gen": gen, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

            run_r_now = (args.mode == "reflex") or (args.mode == "dual" and ((gen - 1) // args.sync_every) % 2 == 0)
            run_c_now = (args.mode == "cortical") or (args.mode == "dual" and ((gen - 1) // args.sync_every) % 2 == 1)

            if run_r_now and (es_r is not None or use_triage):
                if use_triage:
                    sid, slabel, g0, g1, active_r_names = _select_triage_stage(gen, active_stages)
                    if sid != cur_stage_id or es_r is None:
                        cur_stage_id = sid
                        stage_specs = [
                            (nm, float(np.clip(full_refl_params[nm], refl_specs_map[nm][2], refl_specs_map[nm][3])), refl_specs_map[nm][2], refl_specs_map[nm][3], refl_specs_map[nm][4])
                            for nm in active_r_names
                        ]
                        es_r, lb_r, ub_r = _make_es(stage_specs, args.pop_reflex, args.seed + 11 + g0, args.sigma_reflex)
                        stage_seeded = False
                        print(f"  [STAGE {sid}: {slabel} | {len(active_r_names)}D | Gens {g0}-{g1}]", flush=True)
                    rec_g["stage"] = sid
                else:
                    sid = "ALL"

                is_exact_now = (args.exact_after_gen > 0 and gen > args.exact_after_gen)
                cur_bode_dur = 15.8 if is_exact_now else float(args.bode_duration)
                Xr = [np.clip(np.asarray(x, dtype=float), lb_r, ub_r) for x in es_r.ask()]
                if use_triage:
                    if not stage_seeded:
                        Xr[0] = np.asarray(
                            [float(np.clip(full_refl_params[nm], refl_specs_map[nm][2], refl_specs_map[nm][3])) for nm in active_r_names],
                            dtype=float,
                        )
                        stage_seeded = True
                elif not seeded_r:
                    Xr[0] = np.asarray([s[1] for s in refl_specs], dtype=float)
                    seeded_r = True
                if is_exact_now and not exact_switched:
                    if not use_triage:
                        Xr[0] = np.asarray([best_r["params"].get(k, s[1]) for k, s in zip(refl_names, refl_specs)], dtype=float)
                    best_r["rank"] = 1e18
                    exact_switched = True
                    rec_g["exact_bode_active"] = True
                    print(f"  [MODE SWITCH @ Gen {gen}] Switching to exact 15.8s Bode polish (seeded best fast-screen champion)", flush=True)

                fr, r_recs = evaluate_reflex_population(
                    pool, Xr, active_r_names, partner_c,
                    bode_dur=cur_bode_dur, b27_top_k=args.b27_top_k,
                    base_refl=full_refl_params, quiet_noisy_gate=use_quiet_gate,
                    fixed_params=fixed_premotor,
                    include_pitch_roll=args.include_pitch_roll,
                    b27_floor=args.b27_floor,
                    pr_weight=args.pr_weight,
                )
                es_r.tell(Xr, fr)
                top_r = min(r_recs, key=lambda x: x["rank"])
                if float(top_r["rank"]) < float(best_r["rank"]):
                    best_r = copy.deepcopy(top_r)
                    full_refl_params.update({k: float(v) for k, v in best_r["params"].items() if k in refl_specs_map})
                rec_g["refl_best"] = {k: v for k, v in top_r.items() if k != "params"}
                rec_g["refl_cands"] = [{"vec": v.tolist(), "rank": r["rank"]} for v, r in zip(Xr, r_recs)]
                stage_tag = f" {sid}" if use_triage else ""
                sway_tag = f" sway={top_r.get('quiet_sway_deg', 0.0)}d" if use_quiet_gate else ""
                pr_tag = f" PitchMA={top_r['PitchMA']} RollEC={top_r['RollEC']}" if args.include_pitch_roll else ""
                print(
                    f"[Gen {gen:3d} REFLEX{stage_tag} {cur_bode_dur:.1f}s] best_rank={top_r['rank']:.1f} sum3={top_r['sum3']} "
                    f"APEO={top_r['APEO']} LatEC={top_r['LatEC']} YawMA={top_r['YawMA']}{pr_tag} "
                    f"maxHF={top_r['max_hf_rms']} B27.1={top_r['b27_pct']}%{sway_tag} wall={time.time()-t_g:.1f}s",
                    flush=True,
                )

            if run_c_now and es_c is not None:
                Xc = [np.clip(np.asarray(x, dtype=float), lb_c, ub_c) for x in es_c.ask()]
                if not seeded_c:
                    Xc[0] = np.asarray([s[1] for s in cort_specs], dtype=float)
                    seeded_c = True
                fc, c_recs = evaluate_cortical_population(pool, Xc, cort_names, partner_r, fixed_params=fixed_premotor)
                es_c.tell(Xc, fc)
                top_c = min(c_recs, key=lambda x: x["rank"])
                if float(top_c["rank"]) < float(best_c["rank"]):
                    best_c = copy.deepcopy(top_c)
                rec_g["cort_best"] = {k: v for k, v in top_c.items() if k != "params"}
                rec_g["cort_cands"] = [{"vec": v.tolist(), "rank": r["rank"]} for v, r in zip(Xc, c_recs)]
                print(
                    f"[Gen {gen:3d} CORTICAL] best_rank={top_c['rank']:.1f} max_vol_err={top_c['max_vol_err_deg']}d "
                    f"Roll->Yaw={top_c['roll_yaw_xt_deg']}d rev_dy={top_c['roll_rev_yaw_vel_rms']}d/s ripple={top_c['max_ripple_deg']}d 3g_spl={top_c['sled_3g_splen']} wall={time.time()-t_g:.1f}s",
                    flush=True,
                )

            history.append(rec_g)
            atomic_write_json(ckpt_path, history)

            need_sync = (gen % args.sync_every == 0) or ((time.time() - last_sync_wall) >= args.sync_minutes * 60.0)
            if need_sync:
                partner_r, partner_c = sync_partners(best_r, best_c, args.mode, gen, fixed_params=fixed_premotor)
                last_sync_wall = time.time()
                print(f"  [SYNC @ Gen {gen}] Updated unified champion -> {UNIFIED_CHAMP_JSON}", flush=True)

    sync_partners(best_r, best_c, args.mode, args.gens, fixed_params=fixed_premotor)
    print(f"[DONE] Coop CMA-ES finished {args.gens} gens. Champion: {UNIFIED_CHAMP_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
