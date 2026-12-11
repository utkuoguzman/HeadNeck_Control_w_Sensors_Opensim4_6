"""Layer 9 Functional Unit Tests: Unified Lesionable 4-Timescale Cerebellar-Brainstem Adaptation.

Proves identical zero-overhead, boolean lesion semantics (master OFF, PF->PC plasticity OFF,
acute cortical Purkinje output lesion, and slow brainstem MF->VN consolidation) and full
SO(3)-equivariant 3x3 matrix adaptation on BOTH:
  - FixationController (Flocculus <-> MVN/SVN, 2 streams = 162 states when ON)
  - HeadNeckNeuralController (Anterior Vermis <-> Vestibulospinal VN, 3 streams = 243 states when ON)

Blocks:
  B31 - Unified Property/Output Parity, Zero-State Overhead & Bit-Identical OFF Equivalence (Eye + Neck)
  B32 - Eye Flocculus <-> MVN Adaptation, Plasticity Lesion & Two-Site Consolidation
  B33 - Neck Anterior Vermis <-> VN Adaptation, Plasticity Lesion & Two-Site Consolidation
  B34 - SO(3) 3x3 Matrix Coupling, Neck Gravity-Wrench Cancellation & Geodesic Voluntary Adaptation
"""
from __future__ import annotations

import math
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import opensim as osim

from unit_tests.common import (
    BlockReport,
    CTRL_PATH,
    EYE_COORDS,
    KUO_MODEL_PATH,
    REPO_ROOT,
    TRUNK_COORDS,
    extract_skull_zxy_deg,
    integrate_and_sample,
    make_manager,
    make_spline,
    read_out_double,
    read_out_vec3,
)
from util.cmaes_worker_p22 import PER_MUSCLE_72_U0, ensure_libraries_loaded

FIX_CTRL_PATH = "/controllerset/Binocular_Fixation_Controller"
V2P4_OSIM = os.path.join(REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim")

UNIFIED_ADAPT_PROPS = (
    "enable_cerebellar_adaptation",
    "enable_cerebellar_plasticity",
    "enable_cerebellar_output",
    "enable_brainstem_consolidation",
    "tau_adapt_eligibility",
    "tau_adapt_cortex",
    "tau_adapt_consolidation",
    "adapt_weight_limit",
    "adapt_teaching_gain",
)

UNIFIED_ADAPT_OUTPUTS = (
    "cb_adapt_w_pc_norm",
    "cb_adapt_w_bs_norm",
    "cb_adapt_pc_out",
    "cb_adapt_bs_out",
    "cb_adapt_total_out",
    "cb_adapt_cf_err",
)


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
        for i in range(3):
            osim.PropertyHelper.setValueVec3(float(val[i]), prop, i)
    else:
        raise TypeError(f"Unsupported property type '{tname}' for '{name}'")


def _apply_overrides(comp: osim.Component, overrides: Optional[Dict[str, Any]]) -> None:
    if not overrides:
        return
    for k, v in overrides.items():
        if not comp.hasProperty(k):
            raise KeyError(f"{comp.getConcreteClassName()} missing property '{k}'")
        _set_prop(comp, k, v)


def _find_ctrls(model: osim.Model) -> Tuple[osim.Controller, Optional[osim.Controller]]:
    hn, fix = None, None
    cset = model.updControllerSet()
    for i in range(cset.getSize()):
        c = cset.get(i)
        cls = c.getConcreteClassName()
        if cls == "HeadNeckNeuralController":
            hn = c
        elif cls == "FixationController":
            fix = c
    if hn is None:
        raise RuntimeError("HeadNeckNeuralController not found")
    return hn, fix


def _init_neck_sim(
    model_path: str,
    hn_overrides: Optional[Dict[str, Any]] = None,
    prescribed_waves: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    extra_setup_fn: Optional[Callable[[osim.Model, osim.Controller], None]] = None,
) -> Tuple[osim.Model, osim.Controller, osim.State]:
    ensure_libraries_loaded()
    osim.Logger.setLevelString("error")
    model = osim.Model(model_path)
    model.setUseVisualizer(False)
    hn, fix = _find_ctrls(model)
    if fix is not None:
        fix.set_enabled(False)
    _apply_overrides(hn, hn_overrides)

    cs = model.updCoordinateSet()
    is_20 = cs.contains("C1_C2_yaw")
    for ec in EYE_COORDS:
        if cs.contains(ec):
            c = cs.get(ec)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)

    zf = osim.Constant(0.0)
    for tc in TRUNK_COORDS:
        if cs.contains(tc):
            c = cs.get(tc)
            c.set_locked(False)
            c.setDefaultIsPrescribed(True)
            if prescribed_waves and tc in prescribed_waves:
                ts_w, ys_w = prescribed_waves[tc]
                c.setPrescribedFunction(make_spline(ts_w, ys_w))
            else:
                c.setPrescribedFunction(zf)

    if cs.contains("yaw1"):
        cy = cs.get("yaw1")
        cy.set_locked(False)
        cy.setDefaultIsPrescribed(False)

    muscles = model.updMuscles()
    for mi in range(muscles.getSize()):
        m = muscles.get(mi)
        mname = m.getName()
        if mname.startswith(("r_", "l_")):
            m.set_appliesForce(False)
        else:
            m.set_appliesForce(True)
            if (not is_20) and (mname in PER_MUSCLE_72_U0) and m.hasProperty("default_activation"):
                osim.PropertyHelper.setValueDouble(float(PER_MUSCLE_72_U0[mname]), m.updPropertyByName("default_activation"))

    if extra_setup_fn is not None:
        extra_setup_fn(model, hn)

    k_gdyn = min(max(osim.PropertyHelper.getValueDouble(hn.getPropertyByName("K_gamma_dyn")), 0.0), 1.0)
    k_gstat = min(max(osim.PropertyHelper.getValueDouble(hn.getPropertyByName("K_gamma_stat")), 0.0), 1.0)
    state = model.initSystem()
    if cs.contains("yaw1"):
        cs.get("yaw1").setIsPrescribed(state, False)
    if prescribed_waves:
        for tc in prescribed_waves:
            cs.get(tc).setSpeedValue(state, 0.0)

    model.realizePosition(state)
    skull = model.getBodySet().get("skull")
    q0 = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"{CTRL_PATH}/obs_q{idx}", q0.get(idx))

    for mi in range(muscles.getSize()):
        mu = muscles.get(mi)
        nm = mu.getName()
        if nm.startswith(("r_", "l_")):
            mu.setAppliesForce(state, False)
            continue
        if is_20 and mu.hasProperty("default_activation"):
            a0 = float(osim.PropertyHelper.getValueDouble(mu.getPropertyByName("default_activation")))
        else:
            a0 = float(PER_MUSCLE_72_U0.get(nm, 0.030))
        mu.setActivation(state, a0)
        gd0 = 100.0 * k_gdyn * (0.25 + 0.75 * a0)
        gs0 = 100.0 * k_gstat * a0
        fd0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fs0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        mu.setStateVariableValue(state, "spindle/dynamic_activation", fd0)
        mu.setStateVariableValue(state, "spindle/static_activation", fs0)
        model.setStateVariableValue(state, f"{CTRL_PATH}/sp_fdyn_{nm}", fd0)
        model.setStateVariableValue(state, f"{CTRL_PATH}/sp_fstat_{nm}", fs0)

    model.equilibrateMuscles(state)
    model.realizeDynamics(state)
    return model, hn, state


def _init_eye_sim(
    fix_overrides: Optional[Dict[str, Any]] = None,
    prescribed_waves: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    model_path: str = KUO_MODEL_PATH,
) -> Tuple[osim.Model, osim.Controller, osim.State]:
    from unit_tests.test_layer10_oculomotor import _init_ocular_model
    model, state, fix_ctrl, _hn = _init_ocular_model(
        lock_neck=True,
        enable_hn_ctrl=True,
        enable_fix_ctrl=True,
        fix_overrides=fix_overrides,
        prescribed_splines=prescribed_waves,
        model_path=model_path,
    )
    return model, fix_ctrl, state


def _eye_slip_dps(model: osim.Model, state: osim.State, body_name: str = "r_eye") -> float:
    model.realizeVelocity(state)
    eb = model.getBodySet().get(body_name)
    R = eb.getTransformInGround(state).R()
    g = R.multiply(osim.Vec3(1.0, 0.0, 0.0))
    gv = np.array([float(g.get(0)), float(g.get(1)), float(g.get(2))], dtype=float)
    gv /= max(1e-12, float(np.linalg.norm(gv)))
    om = eb.getVelocityInGround(state).get(0)
    ov = np.array([float(om.get(0)), float(om.get(1)), float(om.get(2))], dtype=float)
    ov_perp = ov - float(np.dot(gv, ov)) * gv
    return math.degrees(float(np.linalg.norm(ov_perp)))


def _make_manager_keep_time(
    model: osim.Model,
    state: osim.State,
    acc: float = 1e-3,
    min_step: float = 1e-4,
    max_step: float = 0.0025,
) -> osim.Manager:
    mgr = osim.Manager(model)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.setIntegratorAccuracy(acc)
    mgr.setIntegratorMinimumStepSize(min_step)
    mgr.setIntegratorMaximumStepSize(max_step)
    mgr.initialize(state)
    return mgr


def _sample_fixed_1ms(
    model: osim.Model,
    state: osim.State,
    t_end: float,
    dt: float,
    probe_fn: Callable[[float, osim.State], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    state.setTime(0.0)
    mgr = _make_manager_keep_time(model, state, acc=1e-1, min_step=0.001, max_step=0.001)
    model.realizeVelocity(state)
    samples = [probe_fn(0.0, state)]
    for tn in np.arange(dt, t_end + 1e-9, dt):
        state = mgr.integrate(float(tn))
        model.realizeVelocity(state)
        samples.append(probe_fn(float(tn), state))
    return samples


def test_B31_unified_audit_zero_overhead_and_off() -> BlockReport:
    """B31: Unified property/output parity, 0 extra states when OFF, and bit-identical OFF equivalence (Eye + Neck)."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B31",
        layer="adaptive",
        title="Unified Cerebellar Adaptation Parity, Zero-State & OFF Equivalence",
        scenario="Verify 0 RPY, identical 9 properties + 6 outputs on both controllers, 0 cb_* states when OFF, and bit-identical trajectories for master OFF vs plasticity+consolidation OFF.",
    )
    try:
        ensure_libraries_loaded()
        osim.Logger.setLevelString("error")

        # B31.1: Static Zero-RPY + Legacy Removal + Unified Properties & Outputs
        fix_files = [
            os.path.join(REPO_ROOT, "FixationController_plugin", "OculomotorBrainstemNuclei.h"),
            os.path.join(REPO_ROOT, "FixationController_plugin", "FixationController.h"),
            os.path.join(REPO_ROOT, "FixationController_plugin", "FixationController.cpp"),
        ]
        hn_h = open(os.path.join(REPO_ROOT, "HeadNeckNeuralController_plugin", "HeadNeckNeuralController.h"), encoding="utf-8").read()
        hn_cpp = open(os.path.join(REPO_ROOT, "HeadNeckNeuralController_plugin", "HeadNeckNeuralController.cpp"), encoding="utf-8").read()
        fix_txt = "\n".join(open(p, encoding="utf-8").read() for p in fix_files)
        rpy_pat = re.compile(r"\b(roll|pitch|yaw)\b|_(roll|pitch|yaw)", flags=re.IGNORECASE)
        fix_rpy = len(rpy_pat.findall(fix_txt))
        hn_adapt_txt = "\n".join([
            hn_h.split("Unified Lesionable Cerebellar-Brainstem", 1)[-1],
            hn_cpp.split("evaluateNeckCerebellarAdaptation", 1)[-1],
        ])
        hn_adp_rpy = len(rpy_pat.findall(hn_adapt_txt))
        legacy_dir_exists = os.path.exists(os.path.join(REPO_ROOT, "HeadNeckNeuralControllerAdaptive_plugin"))

        m_chk = osim.Model(V2P4_OSIM)
        hn_c, fix_c = _find_ctrls(m_chk)
        st_chk = m_chk.initSystem()
        svs = [m_chk.getStateVariableNames().get(i) for i in range(m_chk.getStateVariableNames().getSize())]
        cb_sv_off = sum(1 for s in svs if "/cb_w_pc_" in s or "/cb_grc_" in s)

        def _has_out(comp: osim.Component, nm: str) -> bool:
            try:
                comp.getOutput(nm)
                return True
            except Exception:
                return False

        props_ok = all(hn_c.hasProperty(p) and fix_c.hasProperty(p) for p in UNIFIED_ADAPT_PROPS)
        outs_ok = all(_has_out(hn_c, o) and _has_out(fix_c, o) for o in UNIFIED_ADAPT_OUTPUTS)

        m_on = osim.Model(V2P4_OSIM)
        hn_on, fix_on = _find_ctrls(m_on)
        _set_prop(hn_on, "enable_cerebellar_adaptation", True)
        _set_prop(fix_on, "enable_cerebellar_adaptation", True)
        m_on.initSystem()
        svs_on = set(m_on.getStateVariableNames().get(i) for i in range(m_on.getStateVariableNames().getSize()))
        mat_states_ok = (
            (f"{CTRL_PATH}/cb_w_pc_0_0_xy" in svs_on)
            and (f"{CTRL_PATH}/cb_w_pc_2_0_zy" in svs_on)
            and (f"{FIX_CTRL_PATH}/cb_w_pc_0_0_xy" in svs_on)
        )
        rep.add(
            "B31.1_unified_parity_zero_rpy_zero_states",
            "0 RPY, no legacy plugin dir, 9 props & 6 outputs, 0 cb_* states when OFF & 3x3 matrix/gravity states when ON",
            f"fix_rpy={fix_rpy}, hn_adp_rpy={hn_adp_rpy}, legacy_dir={legacy_dir_exists}, props={props_ok}, outs={outs_ok}, cb_sv_off={cb_sv_off}, mat_on={mat_states_ok}",
            (fix_rpy == 0) and (hn_adp_rpy == 0) and (not legacy_dir_exists) and props_ok and outs_ok and (cb_sv_off == 0) and mat_states_ok,
        )

        # B31.2: Neck OFF vs PLASTICITY+CONSOLIDATION OFF bit-identical 0.4s 3D multisine (fixed 1ms step)
        ts_n = np.linspace(0.0, 0.5, 101)
        env_n = 0.5 * (1.0 - np.cos(np.pi * np.clip(ts_n / 0.15, 0.0, 1.0)))
        waves_n = {
            "gndpitch": (ts_n, env_n * 0.03 * np.sin(2.0 * np.pi * 1.4 * ts_n)),
            "gndroll":  (ts_n, env_n * 0.025 * np.sin(2.0 * np.pi * 1.9 * ts_n + 0.4)),
            "gndyaw":   (ts_n, env_n * 0.03 * np.sin(2.0 * np.pi * 1.1 * ts_n + 0.9)),
        }
        m_n0, h_n0, s_n0 = _init_neck_sim(
            KUO_MODEL_PATH,
            hn_overrides={
                "urgency": 0.0,
                "enable_sensor_noise": False,
                "enable_motor_noise": False,
                "enable_cerebellar_adaptation": False,
            },
            prescribed_waves=waves_n,
        )
        m_n1, h_n1, s_n1 = _init_neck_sim(
            KUO_MODEL_PATH,
            hn_overrides={
                "urgency": 0.0,
                "enable_sensor_noise": False,
                "enable_motor_noise": False,
                "enable_cerebellar_adaptation": True,
                "enable_cerebellar_plasticity": False,
                "enable_brainstem_consolidation": False,
            },
            prescribed_waves=waves_n,
        )
        sk_n0, sk_n1 = m_n0.getBodySet().get("skull"), m_n1.getBodySet().get("skull")
        R0_n0 = osim.Rotation(sk_n0.getTransformInGround(s_n0).R())
        R0_n1 = osim.Rotation(sk_n1.getTransformInGround(s_n1).R())
        tr_n0 = _sample_fixed_1ms(m_n0, s_n0, t_end=0.40, dt=0.04, probe_fn=lambda t, s: {
            "att": np.array(extract_skull_zxy_deg(sk_n0, s, R0_n0), dtype=float),
            "tot": read_out_vec3(h_n0, "cb_adapt_total_out", s),
        })
        tr_n1 = _sample_fixed_1ms(m_n1, s_n1, t_end=0.40, dt=0.04, probe_fn=lambda t, s: {
            "att": np.array(extract_skull_zxy_deg(sk_n1, s, R0_n1), dtype=float),
            "tot": read_out_vec3(h_n1, "cb_adapt_total_out", s),
            "wn":  read_out_double(h_n1, "cb_adapt_w_pc_norm", s) + read_out_double(h_n1, "cb_adapt_w_bs_norm", s),
        })
        neck_att_diff = max(float(np.max(np.abs(a["att"] - b["att"]))) for a, b in zip(tr_n0, tr_n1))
        neck_out_max = max(float(np.linalg.norm(b["tot"])) for b in tr_n1)
        neck_wn_max = max(float(b["wn"]) for b in tr_n1)
        rep.add(
            "B31.2_neck_off_vs_lesioned_plasticity_equivalence",
            "max|d_att| < 1e-10 deg and ||w||==0, ||cb_adapt_total_out||==0 across 0.4s 3D perturbation",
            f"max|d_att|={neck_att_diff:.2e} deg, max||out||={neck_out_max:.2e} Nm, max||w||={neck_wn_max:.2e}",
            neck_att_diff < 1e-10 and neck_out_max == 0.0 and neck_wn_max == 0.0,
        )

        # B31.3: Eye OFF vs PLASTICITY+CONSOLIDATION OFF bit-identical 0.4s 1 Hz yaw (fixed 1ms step)
        ts_e = np.linspace(0.0, 0.5, 251)
        yaw_e = np.clip(ts_e / 0.20, 0.0, 1.0) * math.radians(6.0) * np.sin(2.0 * math.pi * 1.0 * ts_e)
        waves_e = {"gndyaw": (ts_e, yaw_e)}
        eye_ov0 = {
            "eyes_open": True, "target_is_head_relative_offset": True, "target_location": (2.0, 0.0, 0.0),
            "K_avor": 0.50, "K_pursuit": 0.0, "enable_saccades": False, "enable_sensor_noise": False,
            "enable_cerebellar_adaptation": False,
        }
        eye_ov1 = {
            "eyes_open": True, "target_is_head_relative_offset": True, "target_location": (2.0, 0.0, 0.0),
            "K_avor": 0.50, "K_pursuit": 0.0, "enable_saccades": False, "enable_sensor_noise": False,
            "enable_cerebellar_adaptation": True, "enable_cerebellar_plasticity": False, "enable_brainstem_consolidation": False,
        }
        m_e0, f_e0, s_e0 = _init_eye_sim(fix_overrides=eye_ov0, prescribed_waves=waves_e, model_path=KUO_MODEL_PATH)
        m_e1, f_e1, s_e1 = _init_eye_sim(fix_overrides=eye_ov1, prescribed_waves=waves_e, model_path=KUO_MODEL_PATH)
        tr_e0 = _sample_fixed_1ms(m_e0, s_e0, t_end=0.40, dt=0.04, probe_fn=lambda t, s: {
            "err": read_out_double(f_e0, "dbg_right_gaze_err_deg", s),
        })
        tr_e1 = _sample_fixed_1ms(m_e1, s_e1, t_end=0.40, dt=0.04, probe_fn=lambda t, s: {
            "err": read_out_double(f_e1, "dbg_right_gaze_err_deg", s),
            "tot": read_out_vec3(f_e1, "cb_adapt_total_out", s),
            "wn":  read_out_double(f_e1, "cb_adapt_w_pc_norm", s) + read_out_double(f_e1, "cb_adapt_w_bs_norm", s),
        })
        eye_err_diff = max(abs(a["err"] - b["err"]) for a, b in zip(tr_e0, tr_e1))
        eye_out_max = max(float(np.linalg.norm(b["tot"])) for b in tr_e1)
        eye_wn_max = max(float(b["wn"]) for b in tr_e1)
        rep.add(
            "B31.3_eye_off_vs_lesioned_plasticity_equivalence",
            "max|d_gaze_err| < 1e-10 deg and ||w||==0, ||cb_adapt_total_out||==0 across 0.4s 1 Hz yaw",
            f"max|d_err|={eye_err_diff:.2e} deg, max||out||={eye_out_max:.2e}, max||w||={eye_wn_max:.2e}",
            eye_err_diff < 1e-10 and eye_out_max == 0.0 and eye_wn_max == 0.0,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.time() - t0
    return rep


def test_B32_eye_flocculus_adaptation_and_lesions() -> BlockReport:
    """B32: Eye Flocculus <-> MVN adaptation, plasticity OFF lesion, and cortical flocculectomy retention."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B32",
        layer="adaptive",
        title="Eye Flocculus <-> MVN Adaptation & Boolean Lesion Proof",
        scenario="1.0 Hz +/-8 deg head yaw at D=2.0m with K_avor=0.45 hypofunction (OFF vs PLAST_OFF vs ADAPT_ON -> acute CORTEX_LESION).",
    )
    try:
        ensure_libraries_loaded()
        osim.Logger.setLevelString("error")

        ts = np.linspace(0.0, 10.2, 2041)
        env = np.clip(ts / 0.25, 0.0, 1.0)
        yaw = env * math.radians(8.0) * np.sin(2.0 * math.pi * 1.0 * ts)
        waves = {"gndyaw": (ts, yaw)}

        base_ov = {
            "eyes_open": True,
            "target_is_head_relative_offset": True,
            "target_location": (2.0, 0.0, 0.0),
            "K_avor": 0.45,
            "K_tvor": 0.90,
            "K_pursuit": 0.0,
            "K_foveal_pos": 1.5,
            "enable_saccades": False,
            "enable_sensor_noise": False,
            "tau_adapt_eligibility": 0.105,
            "tau_adapt_cortex": 1.5,
            "tau_adapt_consolidation": 6.0,
            "adapt_weight_limit": 1.5,
            "adapt_teaching_gain": 2.0,
        }

        def run_eye_case(tag: str, overrides: Dict[str, Any], do_lesion_tail: bool = False):
            ov = dict(base_ov)
            ov.update(overrides)
            m, fc, st = _init_eye_sim(fix_overrides=ov, prescribed_waves=waves, model_path=KUO_MODEL_PATH)
            st.setTime(0.0)
            mgr = _make_manager_keep_time(m, st, acc=1e-3, min_step=1e-4, max_step=0.0025)
            t_grid = np.arange(0.05, 8.00 + 1e-9, 0.05)
            ts_rec, slip_rec, gerr_rec, wpc_rec, wbs_rec, out_rec = [], [], [], [], [], []
            for tn in t_grid:
                st = mgr.integrate(float(tn))
                m.realizeVelocity(st)
                ts_rec.append(float(tn))
                slip_rec.append(_eye_slip_dps(m, st, "r_eye"))
                gerr_rec.append(read_out_double(fc, "dbg_right_gaze_err_deg", st))
                wpc_rec.append(read_out_double(fc, "cb_adapt_w_pc_norm", st))
                wbs_rec.append(read_out_double(fc, "cb_adapt_w_bs_norm", st))
                out_rec.append(float(np.linalg.norm(read_out_vec3(fc, "cb_adapt_total_out", st))))

            lesion_res = None
            if do_lesion_tail:
                # Branch two identical continuations from t=8.0s: intact vs acute cortical lesion (enable_cerebellar_output=False)
                st_8 = osim.State(st)
                les_rows = {}
                for btag, out_on in (("intact", True), ("lesion", False)):
                    st_b = osim.State(st_8)
                    _apply_overrides(fc, {
                        "enable_cerebellar_plasticity": False,
                        "enable_brainstem_consolidation": False,
                        "enable_cerebellar_output": out_on,
                    })
                    m.realizeVelocity(st_b)
                    pc_norm_0 = float(np.linalg.norm(read_out_vec3(fc, "cb_adapt_pc_out", st_b)))
                    bs_norm_0 = float(np.linalg.norm(read_out_vec3(fc, "cb_adapt_bs_out", st_b)))
                    mgr_b = _make_manager_keep_time(m, st_b, acc=1e-3, min_step=1e-4, max_step=0.0025)
                    t_tail, sl_tail, pc_tail, bs_tail = [], [], [], []
                    for tn in np.arange(8.05, 10.00 + 1e-9, 0.05):
                        st_b = mgr_b.integrate(float(tn))
                        m.realizeVelocity(st_b)
                        t_tail.append(float(tn))
                        sl_tail.append(_eye_slip_dps(m, st_b, "r_eye"))
                        pc_tail.append(float(np.linalg.norm(read_out_vec3(fc, "cb_adapt_pc_out", st_b))))
                        bs_tail.append(float(np.linalg.norm(read_out_vec3(fc, "cb_adapt_bs_out", st_b))))
                    t_tail_a = np.asarray(t_tail)
                    sl_tail_a = np.asarray(sl_tail)
                    pc_tail_a = np.asarray(pc_tail)
                    bs_tail_a = np.asarray(bs_tail)
                    mask_tail = t_tail_a >= 8.5
                    les_rows[btag] = {
                        "t": t_tail_a,
                        "slip": sl_tail_a,
                        "slip_rms": float(np.sqrt(np.mean(sl_tail_a[mask_tail] ** 2))),
                        "pc_rms": float(np.sqrt(np.mean(pc_tail_a[mask_tail] ** 2))),
                        "bs_rms": float(np.sqrt(np.mean(bs_tail_a[mask_tail] ** 2))),
                        "pc_0": pc_norm_0,
                        "bs_0": bs_norm_0,
                    }
                lesion_res = les_rows

            ts_a = np.asarray(ts_rec)
            sl_a = np.asarray(slip_rec)
            ge_a = np.asarray(gerr_rec)
            early_rms = float(np.sqrt(np.mean(sl_a[(ts_a >= 0.5) & (ts_a <= 1.5)] ** 2)))
            late_rms = float(np.sqrt(np.mean(sl_a[ts_a >= 6.0] ** 2)))
            return {
                "t": ts_a,
                "slip": sl_a,
                "gerr": ge_a,
                "w_pc": np.asarray(wpc_rec),
                "w_bs": np.asarray(wbs_rec),
                "out_max": float(np.max(out_rec)),
                "early_rms": early_rms,
                "late_rms": late_rms,
                "lesion": lesion_res,
            }

        res_off = run_eye_case("OFF", {"enable_cerebellar_adaptation": False})
        res_pl0 = run_eye_case("PLAST_OFF", {
            "enable_cerebellar_adaptation": True,
            "enable_cerebellar_plasticity": False,
            "enable_brainstem_consolidation": False,
        })
        res_on = run_eye_case("ADAPT_ON", {
            "enable_cerebellar_adaptation": True,
            "enable_cerebellar_plasticity": True,
            "enable_cerebellar_output": True,
            "enable_brainstem_consolidation": True,
        }, do_lesion_tail=True)

        w_pl0 = float(np.max(res_pl0["w_pc"]) + np.max(res_pl0["w_bs"]))
        out_pl0 = float(res_pl0["out_max"])
        d_rms_pl0 = abs(res_pl0["late_rms"] - res_off["late_rms"])
        rep.add(
            "B32.1_eye_plasticity_off_boolean_lesion",
            "||w||==0, ||cb_adapt_total_out||==0 across 8s & |RMS_PLAST_OFF - RMS_OFF| < 0.25 deg/s",
            f"max||w||={w_pl0:.2e}, max||out||={out_pl0:.2e}, |d_late_rms|={d_rms_pl0:.3f} deg/s",
            w_pl0 == 0.0 and out_pl0 == 0.0 and d_rms_pl0 < 0.25,
        )

        drop_pct = 100.0 * (1.0 - res_on["late_rms"] / max(1e-9, res_off["late_rms"]))
        w_pc_end = float(res_on["w_pc"][-1])
        w_bs_end = float(res_on["w_bs"][-1])
        rep.add(
            "B32.2_eye_flocculus_learns_and_cuts_retinal_slip",
            "ADAPT_ON grows ||w_pc||>0.15, ||w_bs||>0.15 & cuts late [6,8]s retinal slip RMS > 50%",
            f"slip RMS: OFF={res_off['late_rms']:.2f} -> ADAPT={res_on['late_rms']:.2f} deg/s (-{drop_pct:.1f}%), w_pc={w_pc_end:.3f}, w_bs={w_bs_end:.3f}",
            w_pc_end > 0.15 and w_bs_end > 0.15 and res_on["late_rms"] < 0.50 * res_off["late_rms"],
        )

        les = res_on["lesion"]["lesion"]
        intact = res_on["lesion"]["intact"]
        rep.add(
            "B32.3_eye_acute_flocculectomy_preserves_consolidated_mvn",
            "CORTEX_LESION zeroes pc_out (<1e-12), keeps MVN bs_out (>0.10 rad/s), intact+2 < lesion < OFF-2 deg/s",
            f"pc_rms={les['pc_rms']:.2e}, bs_rms={les['bs_rms']:.3f} rad/s; tail [8.5,10]s slip RMS: intact={intact['slip_rms']:.2f}, lesion={les['slip_rms']:.2f} vs OFF={res_off['late_rms']:.2f} deg/s",
            les["pc_rms"] < 1e-12 and les["bs_rms"] > 0.10 and les["slip_rms"] < res_off["late_rms"] - 2.0 and les["slip_rms"] > intact["slip_rms"] + 2.0,
        )

        # Save trace summary for comparative figure generation
        os.makedirs(os.path.join(REPO_ROOT, "unit_tests", "results"), exist_ok=True)
        np.savez(
            os.path.join(REPO_ROOT, "unit_tests", "results", "eye_adapt_proof.npz"),
            t=res_on["t"],
            slip_off=res_off["slip"],
            slip_pl0=res_pl0["slip"],
            slip_on=res_on["slip"],
            w_pc=res_on["w_pc"],
            w_bs=res_on["w_bs"],
            t_tail=les["t"],
            slip_intact_tail=intact["slip"],
            slip_lesion_tail=les["slip"],
            t_branch=8.0,
            pc_intact_rms=intact["pc_rms"],
            pc_lesion_rms=les["pc_rms"],
            bs_lesion_rms=les["bs_rms"],
            slip_off_late=res_off["late_rms"],
            slip_pl0_late=res_pl0["late_rms"],
            slip_on_late=res_on["late_rms"],
            slip_intact_tail_rms=intact["slip_rms"],
            slip_lesion_tail_rms=les["slip_rms"],
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.time() - t0
    return rep


def test_B33_neck_vermis_adaptation_and_lesions() -> BlockReport:
    """B33: Neck Anterior Vermis <-> VN adaptation, plasticity OFF lesion, and cortical lesion retention."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B33",
        layer="adaptive",
        title="Neck Anterior Vermis <-> VN Adaptation & Boolean Lesion Proof",
        scenario="1.0 Hz +/-4 deg sagittal trunk tilt with +1.0 kg helmet & 40% muscle weakness (OFF vs PLAST_OFF vs ADAPT_ON -> acute CORTEX_LESION).",
    )
    try:
        ensure_libraries_loaded()
        osim.Logger.setLevelString("error")

        ts = np.linspace(0.0, 10.2, 2041)
        env = 0.5 * (1.0 - np.cos(np.pi * np.clip(ts / 0.30, 0.0, 1.0)))
        pitch_tr = env * math.radians(4.0) * np.sin(2.0 * math.pi * 1.0 * ts)
        waves = {"gndpitch": (ts, pitch_tr)}

        def apply_helmet_and_weakness(mod: osim.Model, _ctrl: osim.Controller) -> None:
            sk = mod.updBodySet().get("skull")
            m_h = 1.0
            p_h = np.array([0.04, 0.06, 0.0], dtype=float)
            m0 = float(sk.get_mass())
            c0 = np.array([sk.get_mass_center().get(i) for i in range(3)], dtype=float)
            in0 = sk.get_inertia()
            I0 = np.array([
                [in0.get(0), in0.get(3), in0.get(4)],
                [in0.get(3), in0.get(1), in0.get(5)],
                [in0.get(4), in0.get(5), in0.get(2)],
            ], dtype=float)
            mt = m0 + m_h
            cn = (m0 * c0 + m_h * p_h) / mt
            d0, dh = c0 - cn, p_h - cn
            In = I0 + m0 * ((d0 @ d0) * np.eye(3) - np.outer(d0, d0)) + m_h * ((dh @ dh) * np.eye(3) - np.outer(dh, dh))
            sk.setMass(mt)
            sk.setMassCenter(osim.Vec3(float(cn[0]), float(cn[1]), float(cn[2])))
            sk.setInertia(osim.Inertia(
                float(In[0, 0]), float(In[1, 1]), float(In[2, 2]),
                float(In[0, 1]), float(In[0, 2]), float(In[1, 2]),
            ))
            mus = mod.updMuscles()
            for mi in range(mus.getSize()):
                mu = mus.get(mi)
                if not mu.getName().startswith(("r_", "l_")):
                    mu.setMaxIsometricForce(0.60 * float(mu.getMaxIsometricForce()))

        base_ov = {
            "urgency": 0.0,
            "enable_sensor_noise": False,
            "enable_motor_noise": False,
            "tau_adapt_eligibility": 0.050,
            "tau_adapt_cortex": 1.5,
            "tau_adapt_consolidation": 6.0,
            "adapt_weight_limit": 4.0,
            "adapt_teaching_gain": 2.5,
        }

        def run_neck_case(tag: str, overrides: Dict[str, Any], do_lesion_tail: bool = False):
            ov = dict(base_ov)
            ov.update(overrides)
            m, hn, st = _init_neck_sim(
                KUO_MODEL_PATH,
                hn_overrides=ov,
                prescribed_waves=waves,
                extra_setup_fn=apply_helmet_and_weakness,
            )
            sk = m.getBodySet().get("skull")
            m.realizePosition(st)
            R0 = osim.Rotation(sk.getTransformInGround(st).R())
            st.setTime(0.0)
            mgr = _make_manager_keep_time(m, st, acc=1e-3, min_step=1e-4, max_step=0.0025)
            t_grid = np.arange(0.05, 8.00 + 1e-9, 0.05)
            ts_rec, err_rec, wpc_rec, wbs_rec, out_rec = [], [], [], [], []
            for tn in t_grid:
                st = mgr.integrate(float(tn))
                m.realizeVelocity(st)
                att = np.array(extract_skull_zxy_deg(sk, st, R0), dtype=float)
                ts_rec.append(float(tn))
                err_rec.append(float(np.linalg.norm(att)))
                wpc_rec.append(read_out_double(hn, "cb_adapt_w_pc_norm", st))
                wbs_rec.append(read_out_double(hn, "cb_adapt_w_bs_norm", st))
                out_rec.append(float(np.linalg.norm(read_out_vec3(hn, "cb_adapt_total_out", st))))

            lesion_res = None
            if do_lesion_tail:
                st_8 = osim.State(st)
                les_rows = {}
                for btag, out_on in (("intact", True), ("lesion", False)):
                    st_b = osim.State(st_8)
                    _apply_overrides(hn, {
                        "enable_cerebellar_plasticity": False,
                        "enable_brainstem_consolidation": False,
                        "enable_cerebellar_output": out_on,
                    })
                    m.realizeVelocity(st_b)
                    mgr_b = _make_manager_keep_time(m, st_b, acc=1e-3, min_step=1e-4, max_step=0.0025)
                    t_tail, err_tail, pc_tail, bs_tail = [], [], [], []
                    for tn in np.arange(8.05, 10.00 + 1e-9, 0.05):
                        st_b = mgr_b.integrate(float(tn))
                        m.realizeVelocity(st_b)
                        att_b = np.array(extract_skull_zxy_deg(sk, st_b, R0), dtype=float)
                        t_tail.append(float(tn))
                        err_tail.append(float(np.linalg.norm(att_b)))
                        pc_tail.append(float(np.linalg.norm(read_out_vec3(hn, "cb_adapt_pc_out", st_b))))
                        bs_tail.append(float(np.linalg.norm(read_out_vec3(hn, "cb_adapt_bs_out", st_b))))
                    t_tail_a = np.asarray(t_tail)
                    err_tail_a = np.asarray(err_tail)
                    pc_tail_a = np.asarray(pc_tail)
                    bs_tail_a = np.asarray(bs_tail)
                    mask_tail = t_tail_a >= 8.5
                    les_rows[btag] = {
                        "t": t_tail_a,
                        "err": err_tail_a,
                        "err_rms": float(np.sqrt(np.mean(err_tail_a[mask_tail] ** 2))),
                        "pc_rms": float(np.sqrt(np.mean(pc_tail_a[mask_tail] ** 2))),
                        "bs_rms": float(np.sqrt(np.mean(bs_tail_a[mask_tail] ** 2))),
                    }
                lesion_res = les_rows

            ts_a = np.asarray(ts_rec)
            er_a = np.asarray(err_rec)
            late_rms = float(np.sqrt(np.mean(er_a[ts_a >= 6.0] ** 2)))
            return {
                "t": ts_a,
                "err": er_a,
                "w_pc": np.asarray(wpc_rec),
                "w_bs": np.asarray(wbs_rec),
                "out_max": float(np.max(out_rec)),
                "late_rms": late_rms,
                "lesion": lesion_res,
            }

        res_off = run_neck_case("OFF", {"enable_cerebellar_adaptation": False})
        res_pl0 = run_neck_case("PLAST_OFF", {
            "enable_cerebellar_adaptation": True,
            "enable_cerebellar_plasticity": False,
            "enable_brainstem_consolidation": False,
        })
        res_on = run_neck_case("ADAPT_ON", {
            "enable_cerebellar_adaptation": True,
            "enable_cerebellar_plasticity": True,
            "enable_cerebellar_output": True,
            "enable_brainstem_consolidation": True,
        }, do_lesion_tail=True)

        w_pl0 = float(np.max(res_pl0["w_pc"]) + np.max(res_pl0["w_bs"]))
        out_pl0 = float(res_pl0["out_max"])
        d_rms_pl0 = abs(res_pl0["late_rms"] - res_off["late_rms"])
        rep.add(
            "B33.1_neck_plasticity_off_boolean_lesion",
            "||w||==0, ||cb_adapt_total_out||==0 across 8s & |RMS_PLAST_OFF - RMS_OFF| < 0.25 deg",
            f"max||w||={w_pl0:.2e}, max||out||={out_pl0:.2e}, |d_late_rms|={d_rms_pl0:.3f} deg",
            w_pl0 == 0.0 and out_pl0 == 0.0 and d_rms_pl0 < 0.25,
        )

        drop_pct = 100.0 * (1.0 - res_on["late_rms"] / max(1e-9, res_off["late_rms"]))
        w_pc_end = float(res_on["w_pc"][-1])
        w_bs_end = float(res_on["w_bs"][-1])
        rep.add(
            "B33.2_neck_vermis_learns_and_cuts_attitude_error",
            "ADAPT_ON grows ||w_pc||>0.20, ||w_bs||>0.20 & cuts late [6,8]s head error RMS > 35%",
            f"att RMS: OFF={res_off['late_rms']:.2f} -> ADAPT={res_on['late_rms']:.2f} deg (-{drop_pct:.1f}%), w_pc={w_pc_end:.3f}, w_bs={w_bs_end:.3f}",
            w_pc_end > 0.20 and w_bs_end > 0.20 and res_on["late_rms"] < 0.65 * res_off["late_rms"],
        )

        les = res_on["lesion"]["lesion"]
        intact = res_on["lesion"]["intact"]
        rep.add(
            "B33.3_neck_acute_cortical_lesion_preserves_consolidated_vn",
            "CORTEX_LESION zeroes pc_out (<1e-12), keeps VN bs_out (>0.20 Nm), intact+1 < err < OFF-2 deg",
            f"pc_rms={les['pc_rms']:.2e}, bs_rms={les['bs_rms']:.3f} Nm; tail [8.5,10]s att RMS: intact={intact['err_rms']:.2f}, lesion={les['err_rms']:.2f} vs OFF={res_off['late_rms']:.2f} deg",
            les["pc_rms"] < 1e-12 and les["bs_rms"] > 0.20 and les["err_rms"] < res_off["late_rms"] - 2.0 and les["err_rms"] > intact["err_rms"] + 1.0,
        )

        os.makedirs(os.path.join(REPO_ROOT, "unit_tests", "results"), exist_ok=True)
        np.savez(
            os.path.join(REPO_ROOT, "unit_tests", "results", "neck_adapt_proof.npz"),
            t=res_on["t"],
            err_off=res_off["err"],
            err_pl0=res_pl0["err"],
            err_on=res_on["err"],
            w_pc=res_on["w_pc"],
            w_bs=res_on["w_bs"],
            t_tail=les["t"],
            err_intact_tail=intact["err"],
            err_lesion_tail=les["err"],
            t_branch=8.0,
            pc_intact_rms=intact["pc_rms"],
            pc_lesion_rms=les["pc_rms"],
            bs_lesion_rms=les["bs_rms"],
            err_off_late=res_off["late_rms"],
            err_pl0_late=res_pl0["late_rms"],
            err_on_late=res_on["late_rms"],
            err_intact_tail_rms=intact["err_rms"],
            err_lesion_tail_rms=les["err_rms"],
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.time() - t0
    return rep


def test_B34_so3_matrix_gravity_and_geodesic_adaptation() -> BlockReport:
    """B34: SO(3) 3x3 matrix coupling, asymmetric gravity-stream load cancellation & geodesic voluntary adaptation."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B34",
        layer="adaptive",
        title="SO(3) 3x3 Matrix Coupling, Gravity Stream & Geodesic Voluntary Adaptation",
        scenario="B34.1 static asymmetric helmet droop; B34.2 coupled 3D voluntary target; B34.3 oblique 2-axis eye slip matrix learning.",
    )
    try:
        ensure_libraries_loaded()
        osim.Logger.setLevelString("error")

        # B34.1: Static Asymmetric 3D Helmet (+1.0 kg at +0.04, +0.06, +0.05 m) + 40% Weakness (Zero Trunk Motion)
        def apply_asym_helmet(mod: osim.Model, _ctrl: osim.Controller) -> None:
            sk = mod.updBodySet().get("skull")
            m_h = 1.0
            p_h = np.array([0.04, 0.06, 0.05], dtype=float)
            m0 = float(sk.get_mass())
            c0 = np.array([sk.get_mass_center().get(i) for i in range(3)], dtype=float)
            in0 = sk.get_inertia()
            I0 = np.array([
                [in0.get(0), in0.get(3), in0.get(4)],
                [in0.get(3), in0.get(1), in0.get(5)],
                [in0.get(4), in0.get(5), in0.get(2)],
            ], dtype=float)
            mt = m0 + m_h
            cn = (m0 * c0 + m_h * p_h) / mt
            d0, dh = c0 - cn, p_h - cn
            In = I0 + m0 * ((d0 @ d0) * np.eye(3) - np.outer(d0, d0)) + m_h * ((dh @ dh) * np.eye(3) - np.outer(dh, dh))
            sk.setMass(mt)
            sk.setMassCenter(osim.Vec3(float(cn[0]), float(cn[1]), float(cn[2])))
            sk.setInertia(osim.Inertia(
                float(In[0, 0]), float(In[1, 1]), float(In[2, 2]),
                float(In[0, 1]), float(In[0, 2]), float(In[1, 2]),
            ))
            mus = mod.updMuscles()
            for mi in range(mus.getSize()):
                mu = mus.get(mi)
                if not mu.getName().startswith(("r_", "l_")):
                    mu.setMaxIsometricForce(0.60 * float(mu.getMaxIsometricForce()))

        def run_static_helmet(adapt_on: bool):
            ov = {
                "urgency": 0.0,
                "enable_sensor_noise": False,
                "enable_motor_noise": False,
                "enable_cerebellar_adaptation": adapt_on,
                "enable_cerebellar_plasticity": True,
                "enable_cerebellar_output": True,
                "enable_brainstem_consolidation": True,
                "tau_adapt_eligibility": 0.050,
                "tau_adapt_cortex": 1.2,
                "tau_adapt_consolidation": 6.0,
                "adapt_weight_limit": 4.0,
                "adapt_teaching_gain": 2.5,
            }
            m, _hn, st = _init_neck_sim(
                KUO_MODEL_PATH,
                hn_overrides=ov,
                prescribed_waves=None,
                extra_setup_fn=apply_asym_helmet,
            )
            sk = m.getBodySet().get("skull")
            m.realizePosition(st)
            R0 = osim.Rotation(sk.getTransformInGround(st).R())
            st.setTime(0.0)
            mgr = _make_manager_keep_time(m, st, acc=1e-3, min_step=1e-4, max_step=0.0025)
            errs = []
            for tn in np.arange(0.10, 6.00 + 1e-9, 0.10):
                st = mgr.integrate(float(tn))
                m.realizeVelocity(st)
                if tn >= 4.5:
                    errs.append(float(np.linalg.norm(extract_skull_zxy_deg(sk, st, R0))))
            rms = float(np.sqrt(np.mean(np.square(errs))))
            w_xy = 0.0
            w_zy = 0.0
            if adapt_on:
                w_xy = abs(float(m.getStateVariableValue(st, f"{CTRL_PATH}/cb_w_pc_2_0_xy"))) + abs(float(m.getStateVariableValue(st, f"{CTRL_PATH}/cb_w_bs_2_0_xy")))
                w_zy = abs(float(m.getStateVariableValue(st, f"{CTRL_PATH}/cb_w_pc_2_0_zy"))) + abs(float(m.getStateVariableValue(st, f"{CTRL_PATH}/cb_w_bs_2_0_zy")))
            return rms, w_xy, w_zy

        droop_off, _, _ = run_static_helmet(False)
        droop_on, g_wxy, g_wzy = run_static_helmet(True)
        droop_drop_pct = 100.0 * (1.0 - droop_on / max(1e-9, droop_off))
        rep.add(
            "B34.1_neck_static_asymmetric_helmet_gravity_stream",
            "Gravity stream off-diag |w_xy|>0.05 & |w_zy|>0.05 and steady [4.5,6]s 3D droop RMS cut > 60%",
            f"droop RMS: OFF={droop_off:.2f} -> ADAPT={droop_on:.2f} deg (-{droop_drop_pct:.1f}%), g_w_xy={g_wxy:.3f}, g_w_zy={g_wzy:.3f}",
            g_wxy > 0.05 and g_wzy > 0.05 and droop_on < 0.40 * droop_off,
        )

        # B34.2: Coupled 3D Voluntary Target with SO(3) Geodesic Climbing-Fiber Residual
        ov_vol = {
            "urgency": 0.8,
            "desired_rotation_vec": (0.25, 0.35, -0.20),
            "enable_sensor_noise": False,
            "enable_motor_noise": False,
            "enable_cerebellar_adaptation": True,
            "enable_cerebellar_plasticity": True,
            "enable_cerebellar_output": True,
            "enable_brainstem_consolidation": True,
            "tau_adapt_eligibility": 0.050,
            "tau_adapt_cortex": 1.2,
            "tau_adapt_consolidation": 6.0,
            "adapt_weight_limit": 4.0,
            "adapt_teaching_gain": 2.0,
        }
        m_v, hn_v, st_v = _init_neck_sim(KUO_MODEL_PATH, hn_overrides=ov_vol, prescribed_waves=None)
        st_v.setTime(0.0)
        mgr_v = _make_manager_keep_time(m_v, st_v, acc=1e-3, min_step=1e-4, max_step=0.0025)
        cf_hist = []
        for tn in np.arange(0.10, 2.50 + 1e-9, 0.10):
            st_v = mgr_v.integrate(float(tn))
            m_v.realizeDynamics(st_v)
            cf_hist.append(float(np.linalg.norm(read_out_vec3(hn_v, "cb_adapt_cf_err", st_v))))
        cf_end = cf_hist[-1]
        wpc_vol = read_out_double(hn_v, "cb_adapt_w_pc_norm", st_v)
        rep.add(
            "B34.2_neck_3d_voluntary_geodesic_adaptation_stability",
            "3D coupled voluntary target finite, cb_adapt_w_pc_norm > 0.01 & end cf_err < 0.15 rad",
            f"cf_err end={cf_end:.4f} rad, peak={max(cf_hist):.4f} rad, ||w_pc||={wpc_vol:.4f}",
            math.isfinite(cf_end) and math.isfinite(wpc_vol) and wpc_vol > 0.01 and cf_end < 0.15,
        )

        # B34.3: Eye Oblique Coupled 2-Axis Head Oscillation -> Cross-Axis Matrix Learning
        ts_e = np.linspace(0.0, 5.2, 1041)
        env_e = np.clip(ts_e / 0.25, 0.0, 1.0)
        sig_e = env_e * math.radians(6.0) * np.sin(2.0 * math.pi * 1.0 * ts_e)
        waves_obl = {"gndyaw": (ts_e, sig_e), "gndpitch": (ts_e, sig_e)}

        def run_eye_obl(adapt_on: bool):
            ov_e = {
                "eyes_open": True,
                "target_is_head_relative_offset": True,
                "target_location": (2.0, 0.0, 0.0),
                "K_avor": 0.45,
                "K_tvor": 0.90,
                "K_pursuit": 0.0,
                "K_foveal_pos": 1.5,
                "enable_saccades": False,
                "enable_sensor_noise": False,
                "enable_cerebellar_adaptation": adapt_on,
                "enable_cerebellar_plasticity": True,
                "enable_cerebellar_output": True,
                "enable_brainstem_consolidation": True,
                "tau_adapt_eligibility": 0.105,
                "tau_adapt_cortex": 1.2,
                "tau_adapt_consolidation": 6.0,
                "adapt_weight_limit": 1.5,
                "adapt_teaching_gain": 2.0,
            }
            m_e, _fc, st_e = _init_eye_sim(fix_overrides=ov_e, prescribed_waves=waves_obl, model_path=KUO_MODEL_PATH)
            st_e.setTime(0.0)
            mgr_e = _make_manager_keep_time(m_e, st_e, acc=1e-3, min_step=1e-4, max_step=0.0025)
            slips = []
            for tn in np.arange(0.05, 5.00 + 1e-9, 0.05):
                st_e = mgr_e.integrate(float(tn))
                m_e.realizeVelocity(st_e)
                if tn >= 3.5:
                    slips.append(_eye_slip_dps(m_e, st_e, "r_eye"))
            rms = float(np.sqrt(np.mean(np.square(slips))))
            cross_sum = 0.0
            if adapt_on:
                for sv_nm in ("cb_w_pc_0_0_yz", "cb_w_bs_0_0_yz", "cb_w_pc_0_0_zy", "cb_w_bs_0_0_zy"):
                    cross_sum += abs(float(m_e.getStateVariableValue(st_e, f"{FIX_CTRL_PATH}/{sv_nm}")))
            return rms, cross_sum

        eye_obl_off, _ = run_eye_obl(False)
        eye_obl_on, eye_cross = run_eye_obl(True)
        eye_obl_drop = 100.0 * (1.0 - eye_obl_on / max(1e-9, eye_obl_off))
        rep.add(
            "B34.3_eye_oblique_cross_axis_matrix_adaptation",
            "Cross-axis |w_yz|+|w_zy| > 0.03 & [3.5,5]s oblique retinal slip RMS cut > 50%",
            f"oblique slip RMS: OFF={eye_obl_off:.2f} -> ADAPT={eye_obl_on:.2f} deg/s (-{eye_obl_drop:.1f}%), cross_yz_zy={eye_cross:.4f}",
            eye_cross > 0.03 and eye_obl_on < 0.50 * eye_obl_off,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.time() - t0
    return rep


LAYER9_TESTS = [
    test_B31_unified_audit_zero_overhead_and_off,
    test_B32_eye_flocculus_adaptation_and_lesions,
    test_B33_neck_vermis_adaptation_and_lesions,
    test_B34_so3_matrix_gravity_and_geodesic_adaptation,
]
