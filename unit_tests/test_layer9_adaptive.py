"""Layer 9 Functional Unit Tests (TDD): 12D Coordinate-Free LIP Adaptive Controller.

Blocks:
  B31 - Zero-RPY / Zero-Freeze-Hack Audit, Exact 12D LIP Superposition & Filtered-X PE Gramian Rank-12
  B32 - Mode A: 3D so(3) Quadrature Fourier Demodulator & 12x12 Harmonic RLS Convergence
  B33 - Mode B: Continuous Unfrozen Filtered-X 12x12 RLS, Stability Cone Invariance & Helmet/Fatigue Survival
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import opensim as osim

from unit_tests.common import (
    BlockReport,
    EYE_COORDS,
    REPO_ROOT,
    TRUNK_COORDS,
    extract_skull_zxy_deg,
    integrate_and_sample,
    make_spline,
    read_out_double,
    read_out_vec,
    read_out_vec3,
)
from util.cmaes_worker_p22 import PER_MUSCLE_72_U0, ensure_libraries_loaded

ADAPTIVE_MODEL_PATH = os.path.join(REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Adaptive.osim")
ADAPTIVE_CTRL_NAME = "HeadNeckNeuralControllerAdaptive"
ADAPTIVE_H_PATH = os.path.join(REPO_ROOT, "HeadNeckNeuralControllerAdaptive_plugin", "HeadNeckNeuralControllerAdaptive.h")
ADAPTIVE_CPP_PATH = os.path.join(REPO_ROOT, "HeadNeckNeuralControllerAdaptive_plugin", "HeadNeckNeuralControllerAdaptive.cpp")

NOMINAL_THETA_12 = np.array(
    [1.20, 3.50, 0.80, 0.08, 0.62, 0.06, 0.20, 2.20, 0.15, 0.55, 0.18, 0.22],
    dtype=float,
)


def _load_adaptive_plugin() -> None:
    ensure_libraries_loaded()
    if sys.platform.startswith("win"):
        cands = [
            os.path.join(REPO_ROOT, "HeadNeckNeuralControllerAdaptive_plugin", "build", "Release", "osimHeadNeckNeuralAdaptive.dll"),
            os.path.join(REPO_ROOT, "osimHeadNeckNeuralAdaptive.dll"),
        ]
        for p in cands:
            if os.path.exists(p):
                osim.LoadOpenSimLibrary(p)
                return
    else:
        cands = [
            os.path.join(REPO_ROOT, "HeadNeckNeuralControllerAdaptive_plugin", "build", "libosimHeadNeckNeuralAdaptive.so"),
        ]
        for p in cands:
            if os.path.exists(p):
                handle = osim.LoadOpenSimLibraryExact(p)
                if not handle:
                    raise RuntimeError(f"Failed to load OpenSim Linux plugin: {p}")
                return
    raise FileNotFoundError("osimHeadNeckNeuralAdaptive plugin binary not found")


def _apply_adaptive_overrides(ctrl: osim.Controller, overrides: Dict[str, Any]) -> None:
    for k, v in overrides.items():
        if not ctrl.hasProperty(k):
            raise KeyError(f"Controller missing property '{k}'")
        prop = ctrl.updPropertyByName(k)
        ptype = prop.getTypeName()
        if ptype == "bool":
            osim.PropertyHelper.setValueBool(bool(v), prop)
        elif ptype == "int":
            osim.PropertyHelper.setValueInt(int(v), prop)
        elif ptype == "string":
            osim.PropertyHelper.setValueString(str(v), prop)
        elif ptype == "Vec3":
            for i in range(3):
                osim.PropertyHelper.setValueVec3(float(v[i]), prop, i)
        elif ptype == "double" and isinstance(v, (list, tuple, np.ndarray)):
            while prop.size() < len(v):
                osim.PropertyHelper.appendValueDouble(0.0, prop)
            for i in range(prop.size()):
                val = float(v[i]) if i < len(v) else 0.0
                osim.PropertyHelper.setValueDouble(val, prop, i)
        else:
            osim.PropertyHelper.setValueDouble(float(v), prop)


def _build_adaptive_isolated(
    ctrl_overrides: Optional[Dict[str, Any]] = None,
    extra_setup_fn: Optional[Callable[[osim.Model, osim.Controller], None]] = None,
) -> Tuple[osim.Model, osim.Controller, osim.State]:
    _load_adaptive_plugin()
    if not os.path.exists(ADAPTIVE_MODEL_PATH):
        raise FileNotFoundError(f"Missing adaptive model: {ADAPTIVE_MODEL_PATH}")

    model = osim.Model(ADAPTIVE_MODEL_PATH)
    ctrl = None
    for i in range(model.getControllerSet().getSize()):
        c = model.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif c.getConcreteClassName() == ADAPTIVE_CTRL_NAME:
            ctrl = c
    if ctrl is None:
        raise RuntimeError(f"{ADAPTIVE_CTRL_NAME} not found in {ADAPTIVE_MODEL_PATH}")

    if ctrl_overrides:
        _apply_adaptive_overrides(ctrl, ctrl_overrides)

    for ec in EYE_COORDS:
        if model.getCoordinateSet().contains(ec):
            c = model.updCoordinateSet().get(ec)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)

    zero_fn = osim.Constant(0.0)
    for tc in TRUNK_COORDS:
        if model.getCoordinateSet().contains(tc):
            c = model.updCoordinateSet().get(tc)
            c.set_locked(False)
            c.setDefaultIsPrescribed(True)
            c.setPrescribedFunction(zero_fn)

    if extra_setup_fn is not None:
        extra_setup_fn(model, ctrl)

    state = model.initSystem()
    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        u0 = PER_MUSCLE_72_U0.get(m.getName(), 0.025)
        m.setActivation(state, float(u0))
    model.equilibrateMuscles(state)
    return model, ctrl, state


def _prescribe_trunk_waves(
    model: osim.Model,
    ts: np.ndarray,
    waves: Dict[str, np.ndarray],
) -> None:
    cs = model.updCoordinateSet()
    for cname, ys in waves.items():
        c = cs.get(cname)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(make_spline(ts, ys))


def test_B31_adaptive_zero_rpy_lip_and_pe() -> BlockReport:
    """B31: Zero-RPY / Zero-Freeze-Hack audit, exact 12D LIP superposition, and Filtered-X PE rank-12 Gramian."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B31",
        layer="adaptive",
        title="Zero-RPY 12D LIP Superposition & Filtered-X PE Gramian",
        scenario="Audit adaptive plugin/XML for 0 RPY & 0 freeze/leakage hacks, verify exact 12D LIP linearity at Stage::Velocity, and prove rank-12 Filtered-X Gramian under 3D PE.",
    )
    try:
        # B31.1: Zero RPY + Zero ADAPT_FREEZE_TIME + Zero sigma_leakage + plugin class registration
        _load_adaptive_plugin()
        h_txt = open(ADAPTIVE_H_PATH, encoding="utf-8").read()
        cpp_txt = open(ADAPTIVE_CPP_PATH, encoding="utf-8").read()
        root = ET.parse(ADAPTIVE_MODEL_PATH).getroot()
        ctrl_el = root.find(f".//ControllerSet/objects/{ADAPTIVE_CTRL_NAME}")
        ctrl_xml = ET.tostring(ctrl_el, encoding="unicode") if ctrl_el is not None else ""

        rpy_pat = re.compile(r"(?i)(pitch|yaw|(?<!cont)roll)")
        hack_pat = re.compile(r"(ADAPT_FREEZE_TIME|sigma_leakage)")
        rpy_hits = rpy_pat.findall(h_txt) + rpy_pat.findall(cpp_txt) + rpy_pat.findall(ctrl_xml)
        hack_hits = hack_pat.findall(h_txt) + hack_pat.findall(cpp_txt) + hack_pat.findall(ctrl_xml)
        inst = osim.OpenSimObject.newInstanceOfType(ADAPTIVE_CTRL_NAME)
        is_registered = inst is not None and ctrl_el is not None
        rep.add(
            "B31.1_zero_rpy_and_no_legacy_hacks",
            "0 RPY matches, 0 ADAPT_FREEZE_TIME/sigma_leakage matches, and HeadNeckNeuralControllerAdaptive registered in XML & DLL",
            f"rpy_hits={len(rpy_hits)}, hack_hits={len(hack_hits)}, ctrl_xml={ctrl_el is not None}, inst={inst is not None}",
            len(rpy_hits) == 0 and len(hack_hits) == 0 and is_registered,
        )

        # B31.2: Exact 12D LIP superposition with state frozen except adapt_theta_0..11
        ts_e = np.linspace(0.0, 0.40, 81)
        win = np.clip(ts_e / 0.15, 0.0, 1.0)
        win = 0.5 * (1.0 - np.cos(np.pi * win))
        waves_e = {
            "gndpitch": 0.06 * win * np.sin(2.0 * np.pi * 1.1 * ts_e),
            "gndroll":  0.05 * win * np.sin(2.0 * np.pi * 1.5 * ts_e + 0.4),
            "gndyaw":   0.05 * win * np.sin(2.0 * np.pi * 0.9 * ts_e + 0.9),
        }
        m, ctrl, s0 = _build_adaptive_isolated(
            ctrl_overrides={"enable_adaptation": False, "use_lip_reflex_law": True, "initial_lip_theta": NOMINAL_THETA_12},
            extra_setup_fn=lambda mod, _c: _prescribe_trunk_waves(mod, ts_e, waves_e),
        )
        tr = integrate_and_sample(m, s0, t_end=0.35, dt=0.05, probe_fn=lambda t, s: {"state_copy": osim.State(s)})
        s_dyn = tr[-1]["state_copy"]

        def eval_lip(theta_vec: np.ndarray) -> np.ndarray:
            s_loc = osim.State(s_dyn)
            for idx in range(12):
                ctrl.setStateVariableValue(s_loc, f"adapt_theta_{idx}", float(theta_vec[idx]))
            m.realizeVelocity(s_loc)
            return read_out_vec3(ctrl, "dbg_lip_wrench", s_loc)

        th1 = NOMINAL_THETA_12 * np.array([1.3, 0.7, 1.1, 1.5, 0.8, 1.2, 0.9, 1.4, 0.6, 1.2, 0.8, 1.3])
        th2 = NOMINAL_THETA_12 * np.array([0.8, 1.4, 0.6, 0.7, 1.3, 0.5, 1.6, 0.7, 1.5, 0.9, 1.4, 0.7])
        th_mix = 0.4 * th1 + 0.6 * th2
        w1 = eval_lip(th1)
        w2 = eval_lip(th2)
        w_mix = eval_lip(th_mix)
        sup_err = float(np.max(np.abs(w_mix - (0.4 * w1 + 0.6 * w2))))
        rep.add(
            "B31.2_exact_lip_superposition",
            "||tau_LIP(0.4*t1+0.6*t2) - (0.4*tau1+0.6*tau2)||_inf < 1e-9 Nm and ||tau1||_2 > 0.2 Nm",
            f"superposition_err={sup_err:.3e} Nm, ||w1||={np.linalg.norm(w1):.3f} Nm",
            sup_err < 1e-9 and float(np.linalg.norm(w1)) > 0.2,
        )

        # B31.3: Rank-12 Filtered-X Gramian under 3D rotational + mild sagittal translational excitation
        ts_pe = np.linspace(0.0, 4.1, 411)
        env = 0.5 * (1.0 - np.cos(np.pi * np.clip(ts_pe / 0.25, 0.0, 1.0)))
        freqs_r = [0.53, 1.13, 2.11, 3.47]
        gp = env * sum(0.015 * np.sin(2.0 * np.pi * f * ts_pe + 0.3 * i) for i, f in enumerate(freqs_r))
        gr = env * sum(0.014 * np.sin(2.0 * np.pi * f * ts_pe + 1.1 * i + 0.5) for i, f in enumerate(freqs_r))
        gy = env * sum(0.016 * np.sin(2.0 * np.pi * f * ts_pe + 2.0 * i + 1.0) for i, f in enumerate(freqs_r))
        tx = env * (0.005 * np.sin(2.0 * np.pi * 0.79 * ts_pe) + 0.004 * np.sin(2.0 * np.pi * 2.71 * ts_pe + 0.7))

        m_pe, ctrl_pe, s0_pe = _build_adaptive_isolated(
            ctrl_overrides={"enable_adaptation": False, "use_lip_reflex_law": True, "initial_lip_theta": NOMINAL_THETA_12},
            extra_setup_fn=lambda mod, _c: _prescribe_trunk_waves(mod, ts_pe, {"gndpitch": gp, "gndroll": gr, "gndyaw": gy, "spine_tx": tx}),
        )
        tr_pe = integrate_and_sample(
            m_pe, s0_pe, t_end=4.0, dt=0.02,
            probe_fn=lambda t, s: {"t": t, "fx": read_out_vec(ctrl_pe, "dbg_fx_regressor_flat", s)},
        )
        H = np.zeros((12, 12), dtype=float)
        cnt = 0
        for row in tr_pe:
            if row["t"] >= 0.6:
                Phi = row["fx"].reshape((3, 12))
                H += Phi.T @ Phi
                cnt += 1
        H /= max(1, cnt)
        rank_H = int(np.linalg.matrix_rank(H, tol=1e-7))
        lam_min = float(np.linalg.eigvalsh(0.5 * (H + H.T)).min())
        rep.add(
            "B31.3_12d_filtered_x_gramian_full_rank",
            "rank(H_fx) == 12 and lambda_min(H_fx) > 1e-5",
            f"rank={rank_H}/12, lambda_min={lam_min:.3e}",
            rank_H == 12 and lam_min > 1e-5,
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


def test_B32_mode_a_so3_harmonic_rls() -> BlockReport:
    """B32: Mode A 3D so(3) quadrature Fourier demodulator & 12x12 Harmonic RLS convergence."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B32",
        layer="adaptive",
        title="Mode A: 3D so(3) Harmonic Demodulator & 12x12 Harmonic RLS",
        scenario="Verify 6-frequency 3D quadrature demodulator (<0.25 dB, <2.5 deg) and Mode A cyclic 12x12 Harmonic RLS from 0.55x perturbed initial theta.",
    )
    try:
        from scripts.coord_free_harmonic_rls import demodulate_so3_multisine, run_mode_a_harmonic_calibration

        # B32.1: Synthetic 6-frequency coupled 3D multisine with DC + drift & non-integer window
        freqs = np.array([0.43, 0.89, 1.41, 2.17, 3.31, 4.63], dtype=float)
        t = np.linspace(0.0, 6.0, 1201)
        rng = np.random.default_rng(7)
        Z_true = (rng.uniform(0.4, 1.2, (len(freqs), 3)) * np.exp(1j * rng.uniform(-np.pi, np.pi, (len(freqs), 3))))
        y = np.zeros((len(t), 3), dtype=float)
        for ax in range(3):
            y[:, ax] = 0.08 * (ax + 1) - 0.015 * t
            for k, f in enumerate(freqs):
                w = 2.0 * np.pi * f
                # Convention: y(t) = Re(Z_k * exp(j*w*t)) = |Z_k| cos(w*t + angle(Z_k))
                y[:, ax] += np.real(Z_true[k, ax] * np.exp(1j * w * t))

        Z_hat = demodulate_so3_multisine(t, y, freqs, t_discard=1.37)
        db_errs = 20.0 * np.log10(np.abs(Z_hat) / np.abs(Z_true))
        ang_errs = np.degrees(np.angle(Z_hat / Z_true))
        max_db = float(np.max(np.abs(db_errs)))
        max_ang = float(np.max(np.abs(ang_errs)))
        rep.add(
            "B32.1_so3_quadrature_demodulator_accuracy",
            "Max |amp err| < 0.25 dB and max |phase err| < 2.5 deg across 18 3D phasors",
            f"max_amp_err={max_db:.4f} dB, max_phase_err={max_ang:.3f} deg",
            max_db < 0.25 and max_ang < 2.5,
        )

        # B32.2: Closed-loop Mode A 12x12 Harmonic RLS convergence from 0.55x perturbed initial theta
        theta_init = 0.55 * NOMINAL_THETA_12
        res_mode_a = run_mode_a_harmonic_calibration(
            model_builder=_build_adaptive_isolated,
            theta_target=NOMINAL_THETA_12,
            theta_init=theta_init,
            max_iters=4,
            t_end=3.6,
            t_discard=1.0,
        )
        res_init = float(res_mode_a["res_init"])
        res_fin = float(res_mode_a["res_final"])
        cone_m = float(res_mode_a["cone_margin"])
        drop_pct = 100.0 * (1.0 - res_fin / max(1e-12, res_init))
        rep.add(
            "B32.2_12x12_harmonic_rls_convergence",
            "Complex multisine residual drops > 55% in <= 4 iterations with cone_margin >= 0.0",
            f"res: {res_init:.4f} -> {res_fin:.4f} (-{drop_pct:.1f}%), cone_margin={cone_m:+.4f}",
            res_fin < 0.45 * res_init and cone_m >= -1e-6,
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


def test_B33_mode_b_filtered_x_rls_helmet_fatigue() -> BlockReport:
    """B33: Mode B online Filtered-X 12x12 RLS, convex upright cone invariance, and +1.5 kg eccentric helmet + 35% fatigue."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B33",
        layer="adaptive",
        title="Mode B: Filtered-X 12x12 RLS, Stability Cone & Helmet/Fatigue",
        scenario="Verify 3.5 Hz Filtered-X SPR sign restoration, adversarial stability cone invariance, and continuous adaptation (past t=3s) under +1.5 kg eccentric helmet + 35% fatigue.",
    )
    try:
        # B33.1: 3.5 Hz Filtered-X SPR alignment check
        ts_spr = np.linspace(0.0, 1.7, 341)
        env_spr = 0.5 * (1.0 - np.cos(np.pi * np.clip(ts_spr / 0.20, 0.0, 1.0)))
        gp_spr = env_spr * (0.032 * np.sin(2.0 * np.pi * 3.5 * ts_spr))

        def run_spr(theta_vec: np.ndarray):
            m, ctrl, s0 = _build_adaptive_isolated(
                ctrl_overrides={"enable_adaptation": False, "use_lip_reflex_law": True, "initial_lip_theta": theta_vec},
                extra_setup_fn=lambda mod, _c: _prescribe_trunk_waves(mod, ts_spr, {"gndpitch": gp_spr}),
            )
            tr = integrate_and_sample(
                m, s0, t_end=1.6, dt=0.01,
                probe_fn=lambda t, s: {
                    "t": t,
                    "err": read_out_vec3(ctrl, "dbg_adapt_error_vec", s),
                    "Y": read_out_vec(ctrl, "dbg_raw_regressor_flat", s).reshape((3, 12)),
                    "Phi": read_out_vec(ctrl, "dbg_fx_regressor_flat", s).reshape((3, 12)),
                },
            )
            return tr

        th_base = NOMINAL_THETA_12.copy()
        dth = np.zeros(12, dtype=float)
        dth[[0, 1, 3, 4, 9, 10, 11]] = 0.45 * th_base[[0, 1, 3, 4, 9, 10, 11]]
        tr_b = run_spr(th_base)
        tr_p = run_spr(th_base - dth)
        raw_dots, fx_dots = [], []
        for rb, rp in zip(tr_b, tr_p):
            if rb["t"] >= 0.5:
                de = rp["err"] - rb["err"]  # response to +dth parameter deficit
                raw_dots.append(float(np.dot(rp["Y"] @ dth, de)))
                fx_dots.append(float(np.dot(rp["Phi"] @ dth, de)))
        raw_in = float(np.mean(raw_dots))
        fx_in = float(np.mean(fx_dots))
        rep.add(
            "B33.1_filtered_x_spr_phase_alignment_3p5hz",
            "Raw regressor <Y*dth, de> < 0 (3.5 Hz >90 deg lag) while Filtered-X <Phi_f*dth, de> > 0",
            f"raw_inner={raw_in:+.4e}, fx_inner={fx_in:+.4e}",
            raw_in < 0.0 and fx_in > 0.0,
        )

        # B33.2: Convex upright stability cone invariance under adversarial torque & high gain
        m_c, ctrl_c, s0_c = _build_adaptive_isolated(
            ctrl_overrides={
                "enable_adaptation": True,
                "use_lip_reflex_law": True,
                "adaptation_gain": 15.0,
                "commanded_moment_vec": (0.0, 0.0, 4.5),
                "initial_lip_theta": 0.45 * NOMINAL_THETA_12,
            }
        )
        tr_c = integrate_and_sample(
            m_c, s0_c, t_end=1.5, dt=0.05,
            probe_fn=lambda t, s: {"cone": read_out_double(ctrl_c, "dbg_upright_cone_margin", s)},
        )
        min_cone = min(row["cone"] for row in tr_c)
        rep.add(
            "B33.2_upright_stability_cone_invariance",
            "min(dbg_upright_cone_margin) >= -1e-5 throughout adversarial disturbance",
            f"min_cone_margin={min_cone:+.4e}",
            min_cone >= -1e-5,
        )

        # B33.3: +1.5 kg eccentric helmet + 35% global muscle fatigue over 8.0s 3D multisine (no freeze at 3s!)
        ts_hf = np.linspace(0.0, 8.1, 406)
        env_hf = 0.5 * (1.0 - np.cos(np.pi * np.clip(ts_hf / 0.35, 0.0, 1.0)))
        fr_hf = [0.35, 0.71, 1.25]
        waves_hf = {
            "gndpitch": env_hf * sum(0.024 * np.sin(2.0 * np.pi * f * ts_hf + 0.2 * i) for i, f in enumerate(fr_hf)),
            "gndroll":  env_hf * sum(0.020 * np.sin(2.0 * np.pi * f * ts_hf + 1.0 * i + 0.6) for i, f in enumerate(fr_hf)),
            "gndyaw":   env_hf * sum(0.022 * np.sin(2.0 * np.pi * f * ts_hf + 1.8 * i + 1.2) for i, f in enumerate(fr_hf)),
        }

        def apply_helmet_and_fatigue(mod: osim.Model, _ctrl: osim.Controller) -> None:
            _prescribe_trunk_waves(mod, ts_hf, waves_hf)
            sk = mod.updBodySet().get("skull")
            m_h = 1.5
            p_h = np.array([0.05, 0.08, 0.0], dtype=float)
            m0_sk = float(sk.get_mass())
            c0_sk = np.array([sk.get_mass_center().get(i) for i in range(3)], dtype=float)
            iner0 = sk.get_inertia()
            I0 = np.array([
                [iner0.get(0), iner0.get(3), iner0.get(4)],
                [iner0.get(3), iner0.get(1), iner0.get(5)],
                [iner0.get(4), iner0.get(5), iner0.get(2)],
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
            mus = mod.updMuscles()
            for mi in range(mus.getSize()):
                mu = mus.get(mi)
                if not mu.getName().startswith(("r_", "l_")):
                    mu.setMaxIsometricForce(0.65 * float(mu.getMaxIsometricForce()))

        def run_hf(adapt_on: bool):
            mod, ctrl_h, s0_h = _build_adaptive_isolated(
                ctrl_overrides={
                    "enable_adaptation": adapt_on,
                    "use_lip_reflex_law": True,
                    "adaptation_gain": 28.0,
                    "rls_cov_init": 5.0,
                    "rls_cov_max": 25.0,
                    "rls_forgetting_rate": 0.90,
                    "initial_lip_theta": NOMINAL_THETA_12,
                },
                extra_setup_fn=apply_helmet_and_fatigue,
            )
            sk_b = mod.getBodySet().get("skull")
            mod.realizePosition(s0_h)
            R0_h = osim.Rotation(sk_b.getTransformInGround(s0_h).R())
            tr_h = integrate_and_sample(
                mod, s0_h, t_end=8.0, dt=0.05,
                probe_fn=lambda t, s: {
                    "t": t,
                    "att": np.array(extract_skull_zxy_deg(sk_b, s, R0_h), dtype=float),
                    "theta": read_out_vec(ctrl_h, "adapt_theta", s),
                },
            )
            late_sq = [float(np.sum(r["att"] ** 2)) for r in tr_h if r["t"] >= 4.5]
            rms_late = math.sqrt(float(np.mean(late_sq)))
            th_3 = next(r["theta"] for r in tr_h if r["t"] >= 2.99)
            th_8 = tr_h[-1]["theta"]
            return rms_late, float(np.linalg.norm(th_8 - th_3))

        rms_off, _ = run_hf(False)
        rms_on, dth_post3 = run_hf(True)
        imp_pct = 100.0 * (1.0 - rms_on / max(1e-9, rms_off))
        rep.add(
            "B33.3_helmet_fatigue_continuous_adaptation_past_3s",
            "Late RMS [4.5, 8.0]s drops > 30% and ||theta(8.0)-theta(3.0)||_2 > 1e-2 (unfrozen past 3s)",
            f"RMS: fixed={rms_off:.3f}->adapt={rms_on:.3f} deg (-{imp_pct:.1f}%), ||d_theta(3->8s)||={dth_post3:.4f}",
            rms_on < 0.70 * rms_off and dth_post3 > 1e-2,
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


def test_B34_residual_17d_lip_and_sub5k_preservation() -> BlockReport:
    """B34: Residual <5,000 Delta-LIP Mode & +5 Cortical/Nullspace Columns (17D) TDD Suite."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B34",
        layer="adaptive",
        title="Residual 17D Delta-LIP & +5 Cortical/Nullspace Columns",
        scenario="Verify 0 RPY, exact <5,000 equivalence at delta_theta=0, +3 cortical columns reducing voluntary +50d axial offset, and +2 nullspace columns reducing +2.0cm station shift offset.",
    )
    try:
        from cmaes_worker_p22 import PER_MUSCLE_72_U0, ensure_libraries_loaded
        from unit_tests.common import KUO_MODEL_PATH, set_ctrl_vec3

        CTRL_PATH = "/controllerset/VCR_CCR_Controller"

        def _prep_model(use_adaptive: bool, overrides: Dict[str, Any], prescribed_waves: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None, P_init: Optional[np.ndarray] = None):
            ensure_libraries_loaded()
            if use_adaptive:
                _load_adaptive_plugin()
                model = osim.Model(ADAPTIVE_MODEL_PATH)
                target_cls = ADAPTIVE_CTRL_NAME
            else:
                model = osim.Model(KUO_MODEL_PATH)
                target_cls = "HeadNeckNeuralController"
            ctrl = None
            for i in range(model.getControllerSet().getSize()):
                c = model.updControllerSet().get(i)
                if c.getConcreteClassName() == "FixationController":
                    c.set_enabled(False)
                elif c.getConcreteClassName() == target_cls:
                    ctrl = c
            if ctrl is None:
                raise RuntimeError(f"{target_cls} not found")
            _apply_adaptive_overrides(ctrl, overrides)
            for ec in EYE_COORDS:
                if model.getCoordinateSet().contains(ec):
                    ce = model.updCoordinateSet().get(ec)
                    ce.setDefaultValue(0.0)
                    ce.setDefaultLocked(True)
            zf = osim.Constant(0.0)
            for tc in TRUNK_COORDS:
                ct = model.updCoordinateSet().get(tc)
                ct.set_locked(False)
                ct.setDefaultIsPrescribed(True)
                if prescribed_waves and tc in prescribed_waves:
                    ts_w, ys_w = prescribed_waves[tc]
                    ct.setPrescribedFunction(make_spline(ts_w, ys_w))
                else:
                    ct.setPrescribedFunction(zf)
            cy1 = model.updCoordinateSet().get("yaw1")
            cy1.set_locked(False)
            cy1.setDefaultIsPrescribed(False)

            k_gdyn = min(max(osim.PropertyHelper.getValueDouble(ctrl.getPropertyByName("K_gamma_dyn")), 0.0), 1.0)
            k_gstat = min(max(osim.PropertyHelper.getValueDouble(ctrl.getPropertyByName("K_gamma_stat")), 0.0), 1.0)
            st = model.initSystem()
            cy1.setIsPrescribed(st, False)
            if prescribed_waves:
                for tc in prescribed_waves:
                    model.updCoordinateSet().get(tc).setSpeedValue(st, 0.0)
            model.realizePosition(st)
            sk = model.getBodySet().get("skull")
            q0 = osim.Rotation(sk.getTransformInGround(st).R()).convertRotationToQuaternion()
            for idx in range(4):
                model.setStateVariableValue(st, f"{CTRL_PATH}/obs_q{idx}", q0.get(idx))
            mus = model.updMuscles()
            for i in range(mus.getSize()):
                mu = mus.get(i)
                nm = mu.getName()
                if nm.startswith(("r_", "l_")):
                    mu.setAppliesForce(st, False)
                    continue
                a0 = PER_MUSCLE_72_U0.get(nm, 0.030)
                mu.setActivation(st, a0)
                gd0 = 100.0 * k_gdyn * (0.25 + 0.75 * a0)
                gs0 = 100.0 * k_gstat * a0
                fd0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
                fs0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
                mu.setStateVariableValue(st, "spindle/dynamic_activation", fd0)
                mu.setStateVariableValue(st, "spindle/static_activation", fs0)
                model.setStateVariableValue(st, f"{CTRL_PATH}/sp_fdyn_{nm}", fd0)
                model.setStateVariableValue(st, f"{CTRL_PATH}/sp_fstat_{nm}", fs0)
            if use_adaptive and P_init is not None:
                for idx in range(len(P_init)):
                    model.setStateVariableValue(st, f"{CTRL_PATH}/adapt_P_{idx}", float(P_init[idx]))
            model.equilibrateMuscles(st)
            return model, ctrl, st

        # B34.1: Zero-RPY + 17D outputs & zero default delta_theta
        h_txt = open(ADAPTIVE_H_PATH, encoding="utf-8").read()
        cpp_txt = open(ADAPTIVE_CPP_PATH, encoding="utf-8").read()
        root = ET.parse(ADAPTIVE_MODEL_PATH).getroot()
        ctrl_el = root.find(f".//ControllerSet/objects/{ADAPTIVE_CTRL_NAME}")
        ctrl_xml = ET.tostring(ctrl_el, encoding="unicode") if ctrl_el is not None else ""
        rpy_pat = re.compile(r"(?i)(pitch|yaw|(?<!cont)roll)")
        hack_pat = re.compile(r"(ADAPT_FREEZE_TIME|sigma_leakage)")
        rpy_hits = rpy_pat.findall(h_txt) + rpy_pat.findall(cpp_txt) + rpy_pat.findall(ctrl_xml)
        hack_hits = hack_pat.findall(h_txt) + hack_pat.findall(cpp_txt) + hack_pat.findall(ctrl_xml)

        m_reg, c_reg, s_reg = _prep_model(True, {
            "use_residual_lip_law": True,
            "enable_extended_17d_lip": True,
            "enable_adaptation": False,
            "initial_lip_theta": np.zeros(17, dtype=float),
        })
        m_reg.realizeVelocity(s_reg)
        th17 = read_out_vec(c_reg, "adapt_theta", s_reg)
        raw51 = read_out_vec(c_reg, "dbg_ext17_raw_flat", s_reg)
        fx51 = read_out_vec(c_reg, "dbg_ext17_fx_flat", s_reg)
        ok_reg = (len(rpy_hits) == 0 and len(hack_hits) == 0 and len(th17) == 17 and len(raw51) == 51 and len(fx51) == 51 and float(np.max(np.abs(th17))) == 0.0)
        rep.add(
            "B34.1_zero_rpy_and_17d_registration",
            "0 RPY, 0 legacy hacks, 17D theta==0, and 51-element raw/fx regressor outputs",
            f"rpy={len(rpy_hits)}, len(th)={len(th17)}, len(raw)={len(raw51)}, max|th|={np.max(np.abs(th17)):.1e}",
            ok_reg,
        )

        # B34.2: Bit-for-bit <5,000 equivalence at delta_theta = 0 across coupled 0.6s 3D multisine
        ts_eq = np.linspace(0.0, 0.7, 141)
        env_eq = 0.5 * (1.0 - np.cos(np.pi * np.clip(ts_eq / 0.15, 0.0, 1.0)))
        waves_eq = {
            "gndpitch": (ts_eq, env_eq * 0.03 * np.sin(2.0 * np.pi * 1.4 * ts_eq)),
            "gndroll":  (ts_eq, env_eq * 0.025 * np.sin(2.0 * np.pi * 1.9 * ts_eq + 0.4)),
            "gndyaw":   (ts_eq, env_eq * 0.03 * np.sin(2.0 * np.pi * 1.1 * ts_eq + 0.9)),
            "spine_tx": (ts_eq, env_eq * 0.008 * np.sin(2.0 * np.pi * 1.6 * ts_eq)),
        }
        mb, cb, sb = _prep_model(False, {"urgency": 0.0}, prescribed_waves=waves_eq)
        ma, ca, sa = _prep_model(True, {
            "urgency": 0.0,
            "use_residual_lip_law": True,
            "enable_extended_17d_lip": True,
            "enable_adaptation": False,
            "initial_lip_theta": np.zeros(17, dtype=float),
        }, prescribed_waves=waves_eq)
        sk_b, sk_a = mb.getBodySet().get("skull"), ma.getBodySet().get("skull")
        R0_b = osim.Rotation(sk_b.getTransformInGround(sb).R())
        R0_a = osim.Rotation(sk_a.getTransformInGround(sa).R())
        tr_b = integrate_and_sample(mb, sb, t_end=0.60, dt=0.02, probe_fn=lambda t, s: {
            "qp3": read_out_vec3(cb, "dbg_qp_delivered_3dof", s),
            "att": np.array(extract_skull_zxy_deg(sk_b, s, R0_b), dtype=float),
        })
        tr_a = integrate_and_sample(ma, sa, t_end=0.60, dt=0.02, probe_fn=lambda t, s: {
            "qp3": read_out_vec3(ca, "dbg_qp_delivered_3dof", s),
            "att": np.array(extract_skull_zxy_deg(sk_a, s, R0_a), dtype=float),
        })
        max_qp_diff = max(float(np.max(np.abs(rb["qp3"] - ra["qp3"]))) for rb, ra in zip(tr_b, tr_a))
        max_att_diff = max(float(np.max(np.abs(rb["att"] - ra["att"]))) for rb, ra in zip(tr_b, tr_a))
        rep.add(
            "B34.2_exact_sub5k_equivalence_at_zero_delta_theta",
            "max|d_tau_qp| < 0.01 Nm and max|d_att| < 1e-3 deg vs baseline <5,000 HeadNeckNeuralController",
            f"max|d_tau|={max_qp_diff:.2e} Nm, max|d_att|={max_att_diff:.2e} deg",
            max_qp_diff < 0.01 and max_att_diff < 1e-3,
        )

        # B34.3: +3 Cortical columns (theta[12..14]) reduce voluntary +50 deg axial static offset across Runs 0..3
        th_rot = np.zeros(17, dtype=float)
        P_rot = None
        err_rot_runs = []
        min_cone_rot = 1e9
        for r_idx in range(4):
            mr, cr, sr = _prep_model(True, {
                "urgency": 1.0,
                "desired_rotation_vec": (0.0, math.radians(50.0), 0.0),
                "use_residual_lip_law": True,
                "enable_extended_17d_lip": True,
                "enable_adaptation": (r_idx > 0),
                "adaptation_gain": 24.0,
                "rls_cov_init": 6.0,
                "rls_cov_max": 30.0,
                "rls_forgetting_rate": 0.90,
                "initial_lip_theta": th_rot.tolist(),
            }, P_init=P_rot)
            cs_r = mr.getCoordinateSet()
            cy1, cy2 = cs_r.get("yaw1"), cs_r.get("yaw2")
            tr_r = integrate_and_sample(mr, sr, t_end=1.80, dt=0.05, probe_fn=lambda t, s: {
                "yaw": math.degrees(cy1.getValue(s) + cy2.getValue(s)),
                "cone": read_out_double(cr, "dbg_upright_cone_margin", s),
                "state": osim.State(s) if t >= 1.79 else None,
            })
            s_fin = tr_r[-1]["state"]
            mr.realizeVelocity(s_fin)
            th_rot = read_out_vec(cr, "adapt_theta", s_fin)
            P_rot = np.array([mr.getStateVariableValue(s_fin, f"{CTRL_PATH}/adapt_P_{i}") for i in range(153)], dtype=float)
            min_cone_rot = min(min_cone_rot, min(r["cone"] for r in tr_r))
            ss_y = float(np.mean([r["yaw"] for r in tr_r[-5:]]))
            err_rot_runs.append(abs(50.0 - ss_y))
        rot_drop = 1.0 - err_rot_runs[-1] / max(1e-6, err_rot_runs[0])
        rep.add(
            "B34.3_cortical_columns_reduce_voluntary_axial_offset",
            "theta[12]+theta[13] > 0.05, min_cone > 0, and +50d axial offset drops > 33% to ~41.7d muscle ceiling by Run 3",
            f"err: {err_rot_runs[0]:.2f}->{err_rot_runs[-1]:.2f} deg (-{100.0*rot_drop:.1f}%), th[12:14]=({th_rot[12]:.2f},{th_rot[13]:.2f}), cone={min_cone_rot:+.2f}",
            (th_rot[12] + th_rot[13]) > 0.05 and min_cone_rot > 0.0 and rot_drop > 0.33,
        )

        # B34.4: +2 Nullspace columns (theta[15..16]) reduce +2.0 cm AP station shift offset across Runs 0..3
        th_sh = np.zeros(17, dtype=float)
        P_sh = None
        err_sh_runs = []
        for r_idx in range(4):
            ms, cs_h, ss = _prep_model(True, {
                "urgency": 0.55,
                "w_translation": 1.0,
                "desired_translation_vec": (0.020, 0.0, 0.0),
                "use_residual_lip_law": True,
                "enable_extended_17d_lip": True,
                "enable_adaptation": (r_idx > 0),
                "adaptation_gain": 24.0,
                "rls_cov_init": 6.0,
                "rls_cov_max": 30.0,
                "rls_forgetting_rate": 0.90,
                "initial_lip_theta": th_sh.tolist(),
            }, P_init=P_sh)
            c1, sp = ms.getBodySet().get("cerv1"), ms.getBodySet().get("spine")
            ms.realizePosition(ss)
            dx0 = float(c1.getTransformInGround(ss).p().get(0) - sp.getTransformInGround(ss).p().get(0))
            tr_s = integrate_and_sample(ms, ss, t_end=1.80, dt=0.05, probe_fn=lambda t, s: {
                "ap_cm": 100.0 * (float(c1.getTransformInGround(s).p().get(0) - sp.getTransformInGround(s).p().get(0)) - dx0),
                "state": osim.State(s) if t >= 1.79 else None,
            })
            s_fin = tr_s[-1]["state"]
            ms.realizeVelocity(s_fin)
            th_sh = read_out_vec(cs_h, "adapt_theta", s_fin)
            P_sh = np.array([ms.getStateVariableValue(s_fin, f"{CTRL_PATH}/adapt_P_{i}") for i in range(153)], dtype=float)
            ss_ap = float(np.mean([r["ap_cm"] for r in tr_s[-5:]]))
            err_sh_runs.append(abs(2.0 - ss_ap))
        sh_drop = 1.0 - err_sh_runs[-1] / max(1e-6, err_sh_runs[0])
        rep.add(
            "B34.4_nullspace_columns_reduce_station_shift_offset",
            "theta[15] > 0.05 and +2.0cm AP shift error drops > 35% by Run 3",
            f"err: {err_sh_runs[0]:.3f}->{err_sh_runs[-1]:.3f} cm (-{100.0*sh_drop:.1f}%), th[15:17]=({th_sh[15]:.2f},{th_sh[16]:.2f})",
            th_sh[15] > 0.05 and sh_drop > 0.35,
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


LAYER9_TESTS = [
    test_B31_adaptive_zero_rpy_lip_and_pe,
    test_B32_mode_a_so3_harmonic_rls,
    test_B33_mode_b_filtered_x_rls_helmet_fatigue,
    test_B34_residual_17d_lip_and_sub5k_preservation,
]
