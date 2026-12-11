"""Layer 10 Functional Unit Tests (TDD): Coordinate-Free Binocular Oculomotor & Visual-Vestibular Loop.

Blocks:
  B36 - Zero-RPY / Zero-Ground-Truth Audit, Tonic Balance, Saccade Main Sequence & Listing's Law
  B37 - Hering Binocular Vergence & Online Scalar Inverse-Depth Belief (1/D_hat) Across Near/Mid/Far
  B38 - 3-Neuron aVOR (with Viirre Near Enhancement), Translational tVOR (1/D Scaling) & Spindle COR
  B39 - Corollary-Discharge Smooth Pursuit & Superior Colliculus Coordinated Eye-Head Gaze Synergy
  B40 - Closed-Loop EO vs. EC Mahony Fusion & Peterka Moving-Room Visual-Vestibular Conflict Gate
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import opensim as osim

from unit_tests.common import (
    BlockReport,
    CTRL_PATH,
    EYE_COORDS,
    KUO_MODEL_PATH,
    NECK_COORDS,
    REPO_ROOT,
    TRUNK_COORDS,
    extract_skull_zxy_deg,
    make_manager,
    make_spline,
    read_mahony_pry_deg,
    read_out_double,
    read_out_vec3,
    set_ctrl_vec3,
    smooth_step_ramp,
)
from util.cmaes_worker_p22 import PER_MUSCLE_72_U0, ensure_libraries_loaded

FIX_CTRL_PATH = "/controllerset/Binocular_Fixation_Controller"
FIX_NUCLEI_H_PATH = os.path.join(REPO_ROOT, "FixationController_plugin", "OculomotorBrainstemNuclei.h")
FIX_H_PATH = os.path.join(REPO_ROOT, "FixationController_plugin", "FixationController.h")
FIX_CPP_PATH = os.path.join(REPO_ROOT, "FixationController_plugin", "FixationController.cpp")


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


def _active_ocular_model_path(model_path: Optional[str] = None) -> str:
    return os.path.abspath(model_path or os.environ.get("OCULAR_MODEL_PATH") or KUO_MODEL_PATH)


def _init_ocular_model(
    lock_neck: bool = True,
    enable_hn_ctrl: bool = True,
    enable_fix_ctrl: bool = True,
    fix_overrides: Optional[Dict[str, Any]] = None,
    hn_overrides: Optional[Dict[str, Any]] = None,
    prescribed_splines: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    model_path: Optional[str] = None,
) -> Tuple[osim.Model, osim.State, osim.Controller, osim.Controller]:
    ensure_libraries_loaded()
    osim.Logger.setLevelString("Error")
    model = osim.Model(_active_ocular_model_path(model_path))
    model.setUseVisualizer(False)

    fix_ctrl = None
    hn_ctrl = None
    for i in range(model.getControllerSet().getSize()):
        c = model.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            fix_ctrl = c
            c.set_enabled(bool(enable_fix_ctrl))
        elif "HeadNeckNeuralController" in c.getConcreteClassName():
            hn_ctrl = c
            c.set_enabled(bool(enable_hn_ctrl))

    assert fix_ctrl is not None, "FixationController missing from model"
    assert hn_ctrl is not None, "HeadNeckNeuralController missing from model"

    cs = model.updCoordinateSet()
    is_20dof = cs.contains("C1_C2_yaw")
    skip_coords = set(TRUNK_COORDS) | set(EYE_COORDS)
    neck_names = [cs.get(ci).getName() for ci in range(cs.getSize()) if cs.get(ci).getName() not in skip_coords]

    for ec in EYE_COORDS:
        coord = cs.get(ec)
        coord.set_locked(False)
        coord.setDefaultValue(0.0)
        coord.setDefaultSpeedValue(0.0)
        coord.setDefaultLocked(False)
        coord.setDefaultIsPrescribed(False)

    zero_fn = osim.Constant(0.0)
    for cname in TRUNK_COORDS:
        c = cs.get(cname)
        c.set_locked(False)
        c.setDefaultLocked(False)
        if prescribed_splines and cname in prescribed_splines:
            ts, ys = prescribed_splines[cname]
            c.setPrescribedFunction(make_spline(ts, ys))
        else:
            c.setPrescribedFunction(zero_fn)
        c.setDefaultIsPrescribed(True)

    neck_prescribed_post: List[str] = []
    neck_locked_post: List[str] = []
    for cname in neck_names:
        c = cs.get(cname)
        c.set_locked(False)
        c.setDefaultValue(0.0)
        c.setDefaultSpeedValue(0.0)
        c.setDefaultLocked(False)
        c.setDefaultIsPrescribed(False)
        if prescribed_splines and cname in prescribed_splines:
            ts, ys = prescribed_splines[cname]
            c.setPrescribedFunction(make_spline(ts, ys))
            neck_prescribed_post.append(cname)
        elif lock_neck:
            neck_locked_post.append(cname)

    muscles = model.updMuscles()
    for mi in range(muscles.getSize()):
        m = muscles.get(mi)
        mname = m.getName()
        if mname.startswith(("r_", "l_")):
            m.set_appliesForce(True)
            if m.hasProperty("default_activation"):
                osim.PropertyHelper.setValueDouble(0.06, m.updPropertyByName("default_activation"))
            if enable_fix_ctrl:
                if m.hasProperty("enable_eye_afferents"):
                    osim.PropertyHelper.setValueBool(True, m.updPropertyByName("enable_eye_afferents"))
                try:
                    sp_comp = m.updComponent("spindle")
                    if sp_comp.hasProperty("enable_eye_afferents"):
                        osim.PropertyHelper.setValueBool(True, sp_comp.updPropertyByName("enable_eye_afferents"))
                except Exception:
                    pass
        else:
            m.set_appliesForce(True)
            if (not is_20dof) and (mname in PER_MUSCLE_72_U0) and m.hasProperty("default_activation"):
                osim.PropertyHelper.setValueDouble(float(PER_MUSCLE_72_U0[mname]), m.updPropertyByName("default_activation"))

    if fix_overrides:
        for k, v in fix_overrides.items():
            _set_prop(fix_ctrl, k, v)
    if hn_overrides:
        for k, v in hn_overrides.items():
            _set_prop(hn_ctrl, k, v)

    model.finalizeConnections()
    state = model.initSystem()

    if cs.contains("yaw1") and ("yaw1" not in neck_prescribed_post) and ("yaw1" not in neck_locked_post):
        cs.get("yaw1").setIsPrescribed(state, False)
    for cn in neck_locked_post:
        c_lk = cs.get(cn)
        c_lk.setIsPrescribed(state, False)
        c_lk.setLocked(state, True)
    for cn in neck_prescribed_post:
        cs.get(cn).setIsPrescribed(state, True)

    model.realizePosition(state)
    skull = model.getBodySet().get("skull")
    q_sk = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"{CTRL_PATH}/obs_q{idx}", q_sk.get(idx))

    fus_on = hn_ctrl.getPropertyByName("enable_fusimotor").toString().strip().lower() == "true"
    k_gdyn = min(max(float(osim.PropertyHelper.getValueDouble(hn_ctrl.getPropertyByName("K_gamma_dyn"))), 0.0), 1.0) if fus_on else 0.0
    k_gstat = min(max(float(osim.PropertyHelper.getValueDouble(hn_ctrl.getPropertyByName("K_gamma_stat"))), 0.0), 1.0) if fus_on else 0.0
    eom_fus_on = fix_ctrl.getPropertyByName("enable_eom_fusimotor").toString().strip().lower() == "true"
    k_eom_gamma = min(max(float(osim.PropertyHelper.getValueDouble(fix_ctrl.getPropertyByName("K_eom_gamma"))), 0.0), 1.0) if eom_fus_on else 0.0
    u0_eom = float(osim.PropertyHelper.getValueDouble(fix_ctrl.getPropertyByName("eom_tonus_excitation")))
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        nm = m.getName()
        if nm.startswith(("r_", "l_")):
            m.setAppliesForce(state, True)
            m.setActivation(state, u0_eom)
            if enable_fix_ctrl:
                u_exc_e = max(0.0, u0_eom - 0.02)
                gd_e = 100.0 * k_eom_gamma * (0.25 + 0.75 * u_exc_e)
                gs_e = 100.0 * k_eom_gamma * (0.15 + 0.85 * u_exc_e)
                fd_e = (gd_e * gd_e) / (gd_e * gd_e + 3600.0)
                fs_e = (gs_e * gs_e) / (gs_e * gs_e + 3600.0)
                try:
                    m.setStateVariableValue(state, "spindle/dynamic_activation", fd_e)
                    m.setStateVariableValue(state, "spindle/static_activation", fs_e)
                except Exception:
                    pass
            continue
        if is_20dof and m.hasProperty("default_activation"):
            a0 = float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation")))
        else:
            a0 = float(PER_MUSCLE_72_U0.get(nm, 0.030))
        m.setActivation(state, a0)
        gd0 = 100.0 * k_gdyn * (0.25 + 0.75 * a0)
        gs0 = 100.0 * k_gstat * a0
        fd0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fs0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        m.setStateVariableValue(state, "spindle/dynamic_activation", fd0)
        m.setStateVariableValue(state, "spindle/static_activation", fs0)
        model.setStateVariableValue(state, f"{CTRL_PATH}/sp_fdyn_{nm}", fd0)
        model.setStateVariableValue(state, f"{CTRL_PATH}/sp_fstat_{nm}", fs0)

    model.equilibrateMuscles(state)
    model.realizeDynamics(state)
    return model, state, fix_ctrl, hn_ctrl


def _cyclopean_pos_world(model: osim.Model, state: osim.State) -> np.ndarray:
    model.realizePosition(state)
    pr = model.getBodySet().get("r_eye").getTransformInGround(state).p()
    pl = model.getBodySet().get("l_eye").getTransformInGround(state).p()
    return 0.5 * np.array(
        [float(pr.get(0) + pl.get(0)), float(pr.get(1) + pl.get(1)), float(pr.get(2) + pl.get(2))],
        dtype=float,
    )


def _eye_gaze_world(model: osim.Model, state: osim.State, body_name: str) -> np.ndarray:
    model.realizePosition(state)
    R = model.getBodySet().get(body_name).getTransformInGround(state).R()
    g = R.multiply(osim.Vec3(1.0, 0.0, 0.0))
    v = np.array([float(g.get(0)), float(g.get(1)), float(g.get(2))], dtype=float)
    return v / max(1e-12, float(np.linalg.norm(v)))


def test_B36_oculomotor_zero_rpy_listing_saccade() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B36",
        layer="oculomotor",
        title="Zero-RPY / Zero-GT Audit, Tonic Balance, Saccade Main Sequence & Listing's Law",
        scenario="Source audit + dark resting tonus + oblique (+18 deg H, +12 deg V) step saccade at D=2.0 m",
    )
    try:
        # 1. Source-level Zero-RPY, Zero-Oracle & 9-Compartment Neuroanatomical Audit
        src_nuc = open(FIX_NUCLEI_H_PATH, encoding="utf-8").read()
        src_h = open(FIX_H_PATH, encoding="utf-8").read()
        src_cpp = open(FIX_CPP_PATH, encoding="utf-8").read()
        combined = src_nuc + "\n" + src_h + "\n" + src_cpp
        rpy_hits = re.findall(r"\b(roll|pitch|yaw)\b|_(roll|pitch|yaw)", combined, flags=re.IGNORECASE)
        has_factor_lu = "FactorLU" in combined
        runtime_part = src_cpp.split("FixationController::sampleHistory", 1)[-1]
        gt_eye_coord_reads = re.findall(r"coords\[[^\]]+\]->get(Speed)?Value|muscles\[[^\]]+\]->getActivation", runtime_part)
        central_compartments = re.findall(r"void\s+FixationController::evaluate\w+Compartment\s*\(([^)]*)\)", src_cpp)
        central_state_leaks = [sig for sig in central_compartments if "State" in sig]
        rep.add(
            "B36.1_zero_rpy_and_qp_free_source_audit",
            "0 RPY tokens, 0 FactorLU QP calls, 0 runtime GT reads, 7 central compartments with 0 SimTK::State args",
            f"rpy={len(rpy_hits)}, FactorLU={has_factor_lu}, runtime_gt={len(gt_eye_coord_reads)}, central_compartments={len(central_compartments)}, state_leaks={len(central_state_leaks)}",
            len(rpy_hits) == 0
            and (not has_factor_lu)
            and len(gt_eye_coord_reads) == 0
            and len(central_compartments) == 7
            and len(central_state_leaks) == 0,
        )

        # 2. Dark primary-position tonic equilibrium check (cancels -0.18 passive fiber strain!)
        model_dark, state_dark, fix_dark, _ = _init_ocular_model(
            lock_neck=True,
            fix_overrides={"eyes_open": False},
        )
        mgr_dark = make_manager(model_dark, state_dark, acc=1e-4)
        state_dark = mgr_dark.integrate(0.45)
        model_dark.realizeVelocity(state_dark)
        gR_dark = _eye_gaze_world(model_dark, state_dark, "r_eye")
        gL_dark = _eye_gaze_world(model_dark, state_dark, "l_eye")
        drift_R_deg = math.degrees(math.acos(np.clip(float(gR_dark[0]), -1.0, 1.0)))
        drift_L_deg = math.degrees(math.acos(np.clip(float(gL_dark[0]), -1.0, 1.0)))
        rep.add(
            "B36.2_dark_tonic_primary_equilibrium",
            "Dark primary gaze drift < 0.8 deg on both eyes (balanced u0_tonus)",
            f"drift_R={drift_R_deg:.3f} deg, drift_L={drift_L_deg:.3f} deg",
            drift_R_deg < 0.8 and drift_L_deg < 0.8,
        )

        # 3. Oblique 2D Step Saccade (+18 deg leftward -Z, +12 deg upward +Y at D=2.0 m):
        #    Test visual latency (~38 ms), Bahill peak speed, foveation accuracy, and Listing's plane torsion!
        D = 2.0
        az_rad = math.radians(18.0)   # leftward (-Z)
        el_rad = math.radians(12.0)   # upward (+Y)
        dir_w = np.array(
            [math.cos(el_rad) * math.cos(az_rad), math.sin(el_rad), -math.cos(el_rad) * math.sin(az_rad)],
            dtype=float,
        )
        model, state, fix_ctrl, _ = _init_ocular_model(
            lock_neck=True,
            fix_overrides={
                "eyes_open": True,
                "target_is_head_relative_offset": True,
                "target_location": (D, 0.0, 0.0),
            },
        )
        mgr = make_manager(model, state, acc=1e-4)
        state = mgr.integrate(0.15)  # settle on straight-ahead target

        # Step target at t = 0.15 s
        set_ctrl_vec3(fix_ctrl, "target_location", D * dir_w)
        model.realizeVelocity(state)

        dt = 0.002
        ts = np.arange(0.15 + dt, 0.65 + 1e-9, dt)
        ang_shift_deg: List[float] = []
        om_speeds_dps: List[float] = []
        g_start = _eye_gaze_world(model, state, "r_eye")
        for t_next in ts:
            state = mgr.integrate(float(t_next))
            model.realizeVelocity(state)
            g_now = _eye_gaze_world(model, state, "r_eye")
            ang_shift_deg.append(math.degrees(math.acos(np.clip(float(np.dot(g_start, g_now)), -1.0, 1.0))))
            om_w = model.getBodySet().get("r_eye").getVelocityInGround(state).get(0)
            om_speeds_dps.append(math.degrees(math.sqrt(om_w.get(0) ** 2 + om_w.get(1) ** 2 + om_w.get(2) ** 2)))

        # Visual latency: shift < 0.5 deg during first 26 ms after target jump
        early_idx = int(round(0.026 / dt))
        early_move_deg = max(ang_shift_deg[:early_idx])
        peak_vel_dps = max(om_speeds_dps)
        err_R_deg = read_out_double(fix_ctrl, "dbg_right_gaze_err_deg", state)
        err_L_deg = read_out_double(fix_ctrl, "dbg_left_gaze_err_deg", state)
        listing_tor_deg = read_out_double(fix_ctrl, "dbg_listing_torsion_deg", state)

        rep.add(
            "B36.3_saccade_latency_and_main_sequence_burst",
            "Onset move < 0.5 deg in first 26 ms & peak burst > 140 deg/s",
            f"move_26ms={early_move_deg:.3f} deg, peak_vel={peak_vel_dps:.1f} deg/s",
            early_move_deg < 0.5 and peak_vel_dps > 140.0,
        )
        rep.add(
            "B36.4_binocular_foveation_and_listings_law",
            "Final binocular gaze err < 1.5 deg & Listing torsion < 1.5 deg",
            f"err_R={err_R_deg:.3f} deg, err_L={err_L_deg:.3f} deg, listing_torsion={listing_tor_deg:.3f} deg",
            err_R_deg < 1.5 and err_L_deg < 1.5 and listing_tor_deg < 1.5,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


def test_B37_vergence_and_scalar_depth_belief() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B37",
        layer="oculomotor",
        title="Hering Binocular Vergence & Online Scalar Inverse-Depth Belief (1/D_hat)",
        scenario="Fixate midline world targets at D = 0.30 m (near), 1.00 m (mid), and 5.00 m (far)",
    )
    try:
        depths = [0.30, 1.00, 5.00]
        verg_deg_map: Dict[float, float] = {}
        inv_d_map: Dict[float, float] = {}
        err_map: Dict[float, float] = {}

        for D in depths:
            model, state, fix_ctrl, _ = _init_ocular_model(
                lock_neck=True,
                fix_overrides={
                    "eyes_open": True,
                    "target_is_head_relative_offset": True,
                    "target_location": (D, 0.0, 0.0),
                    "prior_fixation_distance": 1.5,
                },
            )
            mgr = make_manager(model, state, acc=1e-4)
            state = mgr.integrate(0.65)
            model.realizeVelocity(state)

            gR = _eye_gaze_world(model, state, "r_eye")
            gL = _eye_gaze_world(model, state, "l_eye")
            verg_true_deg = math.degrees(math.acos(np.clip(float(np.dot(gR, gL)), -1.0, 1.0)))
            verg_deg_map[D] = verg_true_deg
            inv_d_map[D] = read_out_double(fix_ctrl, "estimated_inv_depth", state)
            err_map[D] = 0.5 * (
                read_out_double(fix_ctrl, "dbg_right_gaze_err_deg", state)
                + read_out_double(fix_ctrl, "dbg_left_gaze_err_deg", state)
            )

        # Expected vergence for b_IPD = 0.068 m: 0.30 m -> ~12.9 deg, 1.0 m -> ~3.9 deg, 5.0 m -> ~0.78 deg
        rep.add(
            "B37.1_binocular_vergence_monotonic_geometry",
            "Vergence(0.3m) in [9.5, 16.0] deg > Vergence(1.0m) in [2.5, 5.5] deg > Vergence(5.0m) < 1.8 deg",
            f"v(0.3m)={verg_deg_map[0.30]:.2f} deg, v(1.0m)={verg_deg_map[1.00]:.2f} deg, v(5.0m)={verg_deg_map[5.00]:.2f} deg",
            (9.5 <= verg_deg_map[0.30] <= 16.0)
            and (2.5 <= verg_deg_map[1.00] <= 5.5)
            and (verg_deg_map[5.00] < 1.8)
            and (verg_deg_map[0.30] > 2.2 * verg_deg_map[1.00] > 2.2 * verg_deg_map[5.00]),
        )
        rep.add(
            "B37.2_zero_gt_scalar_inv_depth_estimator",
            "1/D_hat tracks 3.33 m^-1 (near), 1.00 m^-1 (mid), 0.20 m^-1 (far) monotonically",
            f"mu(0.3m)={inv_d_map[0.30]:.2f}, mu(1.0m)={inv_d_map[1.00]:.2f}, mu(5.0m)={inv_d_map[5.00]:.2f} m^-1",
            (2.2 <= inv_d_map[0.30] <= 4.5)
            and (0.65 <= inv_d_map[1.00] <= 1.45)
            and (inv_d_map[5.00] < 0.45)
            and (inv_d_map[0.30] > 2.0 * inv_d_map[1.00] > 2.0 * inv_d_map[5.00]),
        )
        max_err = max(err_map.values())
        rep.add(
            "B37.3_binocular_stereopsis_foveation_across_depths",
            "Mean binocular foveation error < 1.5 deg across 0.30..5.0 m",
            f"max_err={max_err:.3f} deg",
            max_err < 1.5,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


def test_B38_avor_tvor_cor_reflexes() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B38",
        layer="oculomotor",
        title="3-Neuron aVOR (Viirre Near Gain), Translational tVOR (1/D Scaling) & Spindle COR",
        scenario="Darkness (EC) 2 Hz head rotation (far vs near), 1.5 Hz lateral translation, and trunk-under-head COR",
    )
    try:
        # 1. Dark aVOR at 2.0 Hz: compare Far (D_prior = 5.0 m) vs Near (D_prior = 0.22 m, Viirre lever-arm > 1.0!)
        ts_vor = np.linspace(0.0, 1.5, 1501)
        freq_vor = 2.0
        amp_head_rad = math.radians(8.0)
        # Smooth ramp-in envelope to avoid initial impulse
        env = np.clip(ts_vor / 0.25, 0.0, 1.0)
        y_rot = env * amp_head_rad * np.sin(2.0 * math.pi * freq_vor * ts_vor)

        avor_gains: Dict[str, float] = {}
        avor_phases_deg: Dict[str, float] = {}
        for tag, d_prior in [("far_5m", 5.0), ("near_22cm", 0.22)]:
            model, state, fix_ctrl, _ = _init_ocular_model(
                lock_neck=True,
                prescribed_splines={"gndyaw": (ts_vor, y_rot)},
                fix_overrides={
                    "eyes_open": False,
                    "prior_fixation_distance": d_prior,
                    "K_avor": 0.98,
                    "K_tvor": 0.95,
                    "K_cor": 0.0,
                },
            )
            mgr = make_manager(model, state, acc=1e-4)

            dt = 0.005
            sample_t = np.arange(0.005, 1.50 + 1e-9, dt)
            head_az: List[float] = []
            eye_in_head_az: List[float] = []
            for tn in sample_t:
                state = mgr.integrate(float(tn))
                model.realizeVelocity(state)
                R_S = model.getBodySet().get("skull").getTransformInGround(state).R()
                R_E = model.getBodySet().get("r_eye").getTransformInGround(state).R()
                g_S = R_S.multiply(osim.Vec3(1.0, 0.0, 0.0))
                g_E = R_E.multiply(osim.Vec3(1.0, 0.0, 0.0))
                az_S = math.atan2(-float(g_S.get(2)), float(g_S.get(0)))
                az_E = math.atan2(-float(g_E.get(2)), float(g_E.get(0)))
                head_az.append(az_S)
                eye_in_head_az.append(az_E - az_S)

            mask = sample_t >= 0.50
            t_ss = sample_t[mask]
            h_ss = np.asarray(head_az)[mask]
            e_ss = np.asarray(eye_in_head_az)[mask]
            w = 2.0 * math.pi * freq_vor
            H_c = np.mean(h_ss * np.exp(-1j * w * t_ss))
            E_c = np.mean(e_ss * np.exp(-1j * w * t_ss))
            tf = E_c / H_c
            avor_gains[tag] = float(np.abs(tf))
            # Counter-rotation phase error relative to ideal -1.0 (180 deg)
            avor_phases_deg[tag] = float(np.degrees(np.angle(-tf)))

        rep.add(
            "B38.1_dark_avor_gain_and_phase_2hz",
            "Far aVOR gain in [0.72, 1.15] & counter-rotation phase lag within +/- 25 deg",
            f"gain_far={avor_gains['far_5m']:.3f}, phase_err={avor_phases_deg['far_5m']:.1f} deg",
            (0.72 <= avor_gains["far_5m"] <= 1.15) and (abs(avor_phases_deg["far_5m"]) <= 25.0),
        )
        rep.add(
            "B38.2_viirre_near_target_vor_enhancement",
            "Near (22 cm) rotational VOR gain > 1.08 * Far (5 m) VOR gain via orbital lever arm",
            f"gain_near={avor_gains['near_22cm']:.3f} vs gain_far={avor_gains['far_5m']:.3f} (ratio={avor_gains['near_22cm']/max(1e-6, avor_gains['far_5m']):.2f}x)",
            avor_gains["near_22cm"] > 1.08 * avor_gains["far_5m"],
        )

        # 2. Dark Translational VOR (tVOR) under 1.5 Hz lateral spine_tz translation (0.04 m amplitude):
        #    Near D_prior = 0.30 m vs Far D_prior = 5.0 m
        ts_tr = np.linspace(0.0, 1.6, 1601)
        freq_tr = 1.5
        z_tr = np.clip(ts_tr / 0.30, 0.0, 1.0) * 0.04 * np.sin(2.0 * math.pi * freq_tr * ts_tr)
        tvor_amp_deg: Dict[str, float] = {}
        for tag, d_prior in [("near_30cm", 0.30), ("far_5m", 5.0)]:
            model, state, fix_ctrl, _ = _init_ocular_model(
                lock_neck=True,
                prescribed_splines={"spine_tz": (ts_tr, z_tr)},
                fix_overrides={
                    "eyes_open": False,
                    "prior_fixation_distance": d_prior,
                    "K_tvor": 0.95,
                },
            )
            mgr = make_manager(model, state, acc=1e-4)
            sample_t = np.arange(0.005, 1.60 + 1e-9, 0.005)
            eye_az_deg: List[float] = []
            for tn in sample_t:
                state = mgr.integrate(float(tn))
                g_E = _eye_gaze_world(model, state, "r_eye")
                eye_az_deg.append(math.degrees(math.atan2(-float(g_E[2]), float(g_E[0]))))
            arr = np.asarray(eye_az_deg)[sample_t >= 0.60]
            tvor_amp_deg[tag] = 0.5 * float(np.max(arr) - np.min(arr))

        rep.add(
            "B38.3_tvor_inverse_distance_scaling",
            "tVOR amplitude at 0.30 m > 2.5x amplitude at 5.0 m & > 1.0 deg",
            f"amp_30cm={tvor_amp_deg['near_30cm']:.2f} deg vs amp_5m={tvor_amp_deg['far_5m']:.2f} deg",
            tvor_amp_deg["near_30cm"] > 1.0 and tvor_amp_deg["near_30cm"] > 2.5 * max(1e-4, tvor_amp_deg["far_5m"]),
        )

        # 3. Clinical Cervico-Ocular Reflex (COR): Trunk rotates +12 deg @ 1 Hz while skull is held space-fixed
        ts_cor = np.linspace(0.0, 1.5, 1501)
        th_cor = np.clip(ts_cor / 0.25, 0.0, 1.0) * math.radians(12.0) * np.sin(2.0 * math.pi * 1.0 * ts_cor)
        is_20_cor = "20dof" in _active_ocular_model_path().lower()
        cor_splines = {"gndyaw": (ts_cor, th_cor)}
        if is_20_cor:
            cor_splines["C1_C2_yaw"] = (ts_cor, -0.5 * th_cor)
            for lcn in ("C2_C3_yaw", "C3_C4_yaw", "C4_C5_yaw", "C5_C6_yaw", "C6_C7_yaw", "C7_T1_yaw"):
                cor_splines[lcn] = (ts_cor, (-0.5 / 6.0) * th_cor)
        else:
            cor_splines["yaw1"] = (ts_cor, -0.5 * th_cor)
            cor_splines["yaw2"] = (ts_cor, -0.5 * th_cor)
        cor_peak_dps: Dict[str, float] = {}
        for tag, k_cor in [("cor_on", 0.35), ("cor_off", 0.0)]:
            model, state, fix_ctrl, _ = _init_ocular_model(
                lock_neck=True,
                prescribed_splines=cor_splines,
                fix_overrides={
                    "eyes_open": False,
                    "K_avor": 0.98,
                    "K_tvor": 0.0,
                    "K_cor": k_cor,
                },
            )
            mgr = make_manager(model, state, acc=1e-4)
            peaks: List[float] = []
            for tn in np.arange(0.01, 1.50 + 1e-9, 0.01):
                state = mgr.integrate(float(tn))
                model.realizeVelocity(state)
                if tn >= 0.40:
                    cor_v = read_out_vec3(fix_ctrl, "dbg_cor_omega_head", state)
                    peaks.append(math.degrees(float(np.linalg.norm(cor_v))))
            cor_peak_dps[tag] = max(peaks)

        rep.add(
            "B38.4_spindle_driven_cor_isolation",
            "Space-fixed head trunk-rotation COR > 4.0 deg/s when K_cor=0.35 & == 0 when K_cor=0",
            f"peak_cor_on={cor_peak_dps['cor_on']:.2f} deg/s, peak_cor_off={cor_peak_dps['cor_off']:.4f} deg/s",
            cor_peak_dps["cor_on"] > 4.0 and cor_peak_dps["cor_off"] < 1e-6,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


def test_B39_smooth_pursuit_and_eye_head_synergy() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B39",
        layer="oculomotor",
        title="Corollary-Discharge Smooth Pursuit & Coordinated Eye-Head Gaze Synergy",
        scenario="Constant-speed moving target pursuit (D=1.5 m, 18 deg/s) + 28 deg unlocked eye-head gaze shift",
    )
    try:
        # 1. Smooth Pursuit of a moving world target (0.47 m/s lateral @ D = 1.5 m -> ~18 deg/s)
        D = 1.5
        v_lat = -0.47  # leftward (-Z)
        model_sp, state_sp, fix_sp, _ = _init_ocular_model(
            lock_neck=True,
            fix_overrides={
                "eyes_open": True,
                "target_is_head_relative_offset": True,
                "target_location": (D, 0.0, 0.0),
                "target_velocity_world": (0.0, 0.0, v_lat),
            },
        )
        mgr_sp = make_manager(model_sp, state_sp, acc=1e-4)

        dt = 0.005
        pursuit_errs: List[float] = []
        eye_vel_dps: List[float] = []
        for tn in np.arange(dt, 0.85 + 1e-9, dt):
            tgt_now = np.array([D, 0.0, v_lat * float(tn)])
            set_ctrl_vec3(fix_sp, "target_location", tgt_now)
            state_sp = mgr_sp.integrate(float(tn))
            model_sp.realizeVelocity(state_sp)
            if tn >= 0.35:
                pursuit_errs.append(read_out_double(fix_sp, "dbg_right_gaze_err_deg", state_sp))
                om_e = read_out_vec3(fix_sp, "conjugate_eye_omega_head", state_sp)
                eye_vel_dps.append(math.degrees(float(np.linalg.norm(om_e))))

        mean_sp_err = float(np.mean(pursuit_errs))
        std_sp_vel = float(np.std(eye_vel_dps[-40:]))
        mean_sp_vel = float(np.mean(eye_vel_dps[-40:]))
        rep.add(
            "B39.1_smooth_pursuit_accuracy_and_stability",
            "Steady pursuit gaze err < 2.2 deg, pursuit speed > 11 deg/s, low oscillation (std < 4.5 deg/s)",
            f"mean_err={mean_sp_err:.2f} deg, mean_vel={mean_sp_vel:.1f} deg/s, vel_std={std_sp_vel:.2f} deg/s",
            mean_sp_err < 2.2 and mean_sp_vel > 11.0 and std_sp_vel < 4.5,
        )

        # 2. Coordinated Eye-Head Gaze Shift on FREE 6-DOF neck + 6-DOF eyes (28 deg eccentric target > 10.3 deg deadzone!)
        az_shift = math.radians(28.0)
        tgt_28_rel = 2.0 * np.array([math.cos(az_shift), 0.0, -math.sin(az_shift)])
        model_eh, state_eh, fix_eh, hn_eh = _init_ocular_model(
            lock_neck=False,
            fix_overrides={
                "eyes_open": True,
                "target_is_head_relative_offset": True,
                "target_location": tgt_28_rel,
            },
            hn_overrides={
                "enable_eye_head_synergy": True,
                "eye_head_deadzone_rad": 0.16,
                "K_eye_head_synergy": 0.90,
                "urgency": 0.0,
            },
        )
        skull_eh = model_eh.getBodySet().get("skull")
        R_sk0 = skull_eh.getTransformInGround(state_eh).R()

        mgr_eh = make_manager(model_eh, state_eh, acc=1e-4)

        eye_ecc_peak_deg = 0.0
        for tn in np.arange(0.01, 1.15 + 1e-9, 0.01):
            state_eh = mgr_eh.integrate(float(tn))
            model_eh.realizeVelocity(state_eh)
            xi_eye = read_out_vec3(fix_eh, "conjugate_gaze_rotvec_head", state_eh)
            eye_ecc_peak_deg = max(eye_ecc_peak_deg, math.degrees(float(np.linalg.norm(xi_eye))))

        _, _, head_yaw_end_deg = extract_skull_zxy_deg(skull_eh, state_eh, R_sk0)
        eye_ecc_end_deg = math.degrees(float(np.linalg.norm(read_out_vec3(fix_eh, "conjugate_gaze_rotvec_head", state_eh))))
        gaze_err_end_deg = 0.5 * (
            read_out_double(fix_eh, "dbg_right_gaze_err_deg", state_eh)
            + read_out_double(fix_eh, "dbg_left_gaze_err_deg", state_eh)
        )
        rep.add(
            "B39.2_coordinated_eye_head_gaze_synergy",
            "Eye captures early (peak ecc > 14 deg), head follows (> 6 deg), VOR recenters eye (< peak - 4 deg), world gaze locked (< 2.5 deg)",
            f"eye_peak={eye_ecc_peak_deg:.1f} deg -> eye_end={eye_ecc_end_deg:.1f} deg, head_turn={abs(head_yaw_end_deg):.1f} deg, gaze_err={gaze_err_end_deg:.2f} deg",
            eye_ecc_peak_deg > 14.0
            and abs(head_yaw_end_deg) > 6.0
            and eye_ecc_end_deg < (eye_ecc_peak_deg - 4.0)
            and gaze_err_end_deg < 2.5,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


def test_B40_eo_vs_ec_mahony_and_moving_room_conflict() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B40",
        layer="oculomotor",
        title="Closed-Loop EO vs. EC Mahony Fusion & Peterka Moving-Room Conflict Gate",
        scenario="Low-freq azimuth drift EO vs. EC + stationary head under small vs. large virtual moving-room omega",
    )
    try:
        # 1. True EO vs. EC Mahony Azimuth Drift Reduction under slow whole-body/trunk rotation (0.08 Hz ramp/hold)
        #    Note: gravity is blind to horizontal rotation around world Y, and neck proprioception is zero when neck is locked,
        #    so in EC canals slowly decay via velocity-storage leak, whereas EO retinal slip locks azimuth!
        ts_slow = np.linspace(0.0, 5.0, 2501)
        y_slow = smooth_step_ramp(ts_slow, 0.10, 1.20, math.radians(15.0))
        mah_err_deg: Dict[str, float] = {}

        for tag, eo_flag in [("EO", True), ("EC", False)]:
            model, state, fix_ctrl, hn_ctrl = _init_ocular_model(
                lock_neck=True,
                prescribed_splines={"gndyaw": (ts_slow, y_slow)},
                fix_overrides={
                    "eyes_open": eo_flag,
                    "target_is_head_relative_offset": True,
                    "target_location": (2.5, 0.0, 0.0),
                },
                hn_overrides={
                    "enable_visual_fusion": True,
                    "vs_leak_rate": 0.35,  # accelerate dark canal washout so EO vs EC contrast manifests cleanly in 5 s
                    "Kp_mahony": 0.0,      # isolate horizontal canal+vision vs canal-only without locked-neck FK clamp
                },
            )
            skull = model.getBodySet().get("skull")
            R_sk0 = skull.getTransformInGround(state).R()
            mgr = make_manager(model, state, acc=1e-4)
            state = mgr.integrate(5.0)
            model.realizeDynamics(state)

            _, _, true_y = extract_skull_zxy_deg(skull, state, R_sk0)
            _, _, mah_y = read_mahony_pry_deg(model, state)
            mah_err_deg[tag] = abs(mah_y - true_y)

        rep.add(
            "B40.1_eo_vs_ec_horizontal_observer_drift_reduction",
            "Eyes-Open Mahony azimuth drift < 0.55 * Eyes-Closed drift",
            f"err_EO={mah_err_deg['EO']:.2f} deg vs err_EC={mah_err_deg['EC']:.2f} deg",
            mah_err_deg["EO"] < 0.55 * mah_err_deg["EC"] and mah_err_deg["EC"] > 2.0,
        )

        # 2. Peterka (2002) Moving-Room Bayesian Visual-Vestibular Conflict Gate:
        #    Stationary head/trunk in world, virtual surround rotates slowly (0.04 rad/s) vs violently (1.50 rad/s)
        conf_weights: Dict[str, float] = {}
        for tag, om_room in [("small_conflict", 0.04), ("large_conflict", 1.50)]:
            model, state, fix_ctrl, hn_ctrl = _init_ocular_model(
                lock_neck=True,
                fix_overrides={
                    "eyes_open": True,
                    "enable_saccades": False,
                    "K_pursuit": 0.0,
                    "K_foveal_pos": 0.0,
                    "target_is_head_relative_offset": True,
                    "target_location": (2.0, 0.0, 0.0),
                    "visual_scene_omega_world": (0.0, om_room, 0.0),
                },
                hn_overrides={
                    "enable_visual_fusion": True,
                    "visual_conflict_sigma": 0.18,
                },
            )
            mgr = make_manager(model, state, acc=1e-4)
            state = mgr.integrate(0.35)
            model.realizeDynamics(state)
            conf_weights[tag] = read_out_double(hn_ctrl, "dbg_visual_conflict_weight", state)

        rep.add(
            "B40.2_peterka_moving_room_conflict_downweighting",
            "Small moving-room weight > 0.70 vs large conflict weight < 0.10",
            f"w_small={conf_weights['small_conflict']:.3f}, w_large={conf_weights['large_conflict']:.4f}",
            conf_weights["small_conflict"] > 0.70 and conf_weights["large_conflict"] < 0.10,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


LAYER10_TESTS: List[Callable[[], BlockReport]] = [
    test_B36_oculomotor_zero_rpy_listing_saccade,
    test_B37_vergence_and_scalar_depth_belief,
    test_B38_avor_tvor_cor_reflexes,
    test_B39_smooth_pursuit_and_eye_head_synergy,
    test_B40_eo_vs_ec_mahony_and_moving_room_conflict,
]
