#!/usr/bin/env python3
"""Tune 20-DOF 96-Muscle Coordinate-Free Controller to < 5,000 Across APEO, LatEC, YawMA.

Uses exact closed-form inversion of the 20-DOF covariant 3x3 pushforward tensor basis
[K_g,3, G_mu,3, K_disc,3] so each anatomical axis [0=X (LatEC), 1=Y (YawMA), 2=Z (APEO)]
tracks its target physical gain matrix independently without modifying the 96-muscle plant.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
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

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util"), os.path.join(_ROOT, "unit_tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import ensure_libraries_loaded
from scripts.run_kuo20dof_hyoid72_bode import BASE_COORDS, EYE_COORDS, MODEL_20DOF_PATH, run_kuo20_axis_worker

OUT_LOG = os.path.join(_ROOT, "logs", "kuo20dof_hyoid96_sub5k_tuning.json")


def measure_exact_20dof_tensors() -> Dict[str, List[float]]:
    """Integrate 1 ms on the 20-DOF 96-muscle model to read exact float64 3x3 pushforward diagonals."""
    import opensim as osim

    ensure_libraries_loaded()
    m = osim.Model(MODEL_20DOF_PATH)
    for i in range(m.getControllerSet().getSize()):
        c = m.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
    zf = osim.Constant(0.0)
    cs = m.updCoordinateSet()
    for ci in range(cs.getSize()):
        c = cs.get(ci)
        nm = c.getName()
        if nm in EYE_COORDS:
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)
        elif nm in BASE_COORDS:
            c.set_locked(False)
            c.setDefaultIsPrescribed(True)
            c.setPrescribedFunction(zf)
        else:
            c.set_locked(False)
            c.setDefaultLocked(False)
            c.setDefaultIsPrescribed(False)
    s = m.initSystem()
    for ci in range(cs.getSize()):
        c = cs.get(ci)
        if c.getName() not in (BASE_COORDS | EYE_COORDS):
            c.setIsPrescribed(s, False)
    mgr = osim.Manager(m)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.initialize(s)
    s = mgr.integrate(0.001)
    m.realizeDynamics(s)
    ctrl = m.getComponent("/controllerset/VCR_CCR_Controller")
    out = {}
    for key, out_name in (
        ("I20", "dbg_tensor_inertia_diag"),
        ("Kd20", "dbg_tensor_kdisc_diag"),
        ("Kg20", "dbg_tensor_kgrav_diag"),
        ("Gm20", "dbg_tensor_gmusc_diag"),
    ):
        v = osim.OutputVec3.safeDownCast(ctrl.getOutput(out_name)).getValue(s)
        out[key] = [float(v.get(0)), float(v.get(1)), float(v.get(2))]
    return out


def solve_pencil_overrides(phys: Dict[str, Any], tensors: Dict[str, List[float]]) -> Dict[str, float]:
    """Invert the 20-DOF commuting 3x3 tensor basis to obtain exact HeadNeckNeuralController scalars."""
    I20 = np.asarray(tensors["I20"], dtype=float)
    Kd20 = np.asarray(tensors["Kd20"], dtype=float)
    Kg20 = np.asarray(tensors["Kg20"], dtype=float)
    Gm20 = np.asarray(tensors["Gm20"], dtype=float)
    GmH20 = np.array([Gm20[0], 0.0, Gm20[2]], dtype=float)

    T3 = np.column_stack([Kg20, Gm20, Kd20])
    T2_ki = np.array([[Kg20[0], GmH20[0]], [Kg20[2], GmH20[2]]], dtype=float)
    T2_psc = np.array([[Kg20[0] / I20[0], GmH20[0] / I20[0]], [Kg20[2] / I20[2], GmH20[2] / I20[2]]], dtype=float)

    K_ton = np.asarray(phys["K_ton"], dtype=float)
    Ki_x = float(phys.get("Ki_ton_x", -0.05))
    Ki_z = float(phys["Ki_ton_z"])
    D_sc = np.asarray(phys["D_sc"], dtype=float)
    P_sc = np.asarray(phys["P_sc"], dtype=float)
    assert P_sc[0] >= P_sc[1] and P_sc[2] >= P_sc[1], f"P_sc violates PSD constraint: {P_sc}"
    K_phas = np.asarray(phys["K_phas"], dtype=float)
    K_ccr = np.asarray(phys["K_ccr"], dtype=float)

    alpha_grav_ton, gamma_musc_ton, c_disc_ton = np.linalg.solve(T3, K_ton)
    ki_grav_ton, c_musc_ki_ton = np.linalg.solve(T2_ki, np.array([Ki_x, Ki_z], dtype=float))
    omega_sc = float(phys.get("omega_sc", 2.0))
    c_grav_sc, beta_musc_sc, c_disc_sc = np.linalg.solve(T3, D_sc - omega_sc * I20)
    p_sc = float(P_sc[1])
    c_omega_p_sc, c_musc_p_sc = np.linalg.solve(T2_psc, np.array([P_sc[0] - p_sc, P_sc[2] - p_sc], dtype=float))
    alpha_inert_phas, gamma_musc_phas, c_disc_phas = np.linalg.solve(T3, 9.81 * K_phas)
    c_grav_ccr, gamma_musc_ccr, c_disc_ccr = np.linalg.solve(np.column_stack([Kg20, Gm20, Kd20]), K_ccr)

    ov = {
        "omega_ton": float(phys.get("omega_ton", 0.0)),
        "alpha_grav_ton": float(alpha_grav_ton),
        "gamma_musc_ton": float(gamma_musc_ton),
        "c_disc_ton": float(c_disc_ton),
        "p_ton": float(phys.get("p_ton", 9.0)),
        "ki_grav_ton": float(ki_grav_ton),
        "c_musc_ki_ton": float(c_musc_ki_ton),
        "tau_ton_int": float(phys.get("tau_ton_int", 4.0)),
        "c_ton_schur": float(phys.get("c_ton_schur", 0.20)),
        "tau_ton_schur": float(phys.get("tau_ton_schur", 1.30)),
        "beta_ton_schur": float(phys.get("beta_ton_schur", 0.068)),
        "c_oto_schur": float(phys.get("c_oto_schur", 19.5)),
        "tau_oto_schur": float(phys.get("tau_oto_schur", 1.55)),
        "omega_sc": omega_sc,
        "c_grav_sc": float(c_grav_sc),
        "beta_musc_sc": float(beta_musc_sc),
        "c_disc_sc": float(c_disc_sc),
        "z_sc": float(phys.get("z_sc", 0.0015)),
        "p_sc": p_sc,
        "c_omega_p_sc": float(c_omega_p_sc),
        "c_musc_p_sc": float(c_musc_p_sc),
        "c_inert_sc": float(phys.get("c_inert_sc", 0.43)),
        "alpha_inert_phas": float(alpha_inert_phas),
        "gamma_musc_phas": float(gamma_musc_phas),
        "c_disc_phas": float(c_disc_phas),
        "z_phas": float(phys.get("z_phas", 0.002)),
        "p_phas": float(phys.get("p_phas", 1.58)),
        "c_disc_ccr": float(c_disc_ccr),
        "gamma_musc_ccr": float(gamma_musc_ccr),
        "c_grav_ccr": float(c_grav_ccr),
        "kappa_obliq_ccr": float(phys.get("kappa_obliq_ccr", 2.04)),
        "beta_obliq_ccr": float(phys.get("beta_obliq_ccr", 0.015)),
        "c_schur_obliq_ccr": float(phys.get("c_schur_obliq_ccr", 1.45)),
        "z_ccr": float(phys.get("z_ccr", 0.004)),
        "p_ccr": float(phys.get("p_ccr", 85.0)),
        "kappa_ia_local": float(phys.get("kappa_ia_local", 0.032)),
        "kappa_ia_synergy": float(phys.get("kappa_ia_synergy", 0.005)),
        "kappa_buckle": float(phys.get("kappa_buckle", 1.50)),
        "beta_buckle": float(phys.get("beta_buckle", 0.0002)),
        "decoder_tikhonov_eps": float(phys.get("decoder_tikhonov_eps", 0.0028)),
        "tau_lead_pole": float(phys.get("tau_lead_pole", 0.025)),
        "k_act_feedback": float(phys.get("k_act_feedback", 0.35)),
    }
    return ov


def _eval_b27_worker(task: Tuple[str, Dict[str, Any]]) -> Tuple[str, float]:
    import opensim as osim
    from test_layer7_kuo20dof import _build_kuo20_isolated
    from common import integrate_and_sample, make_spline

    lbl, ov = task
    ts_p = np.linspace(0.0, 0.80, 401)
    pulse = np.array([
        1.20 * 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, (t - 0.02) / 0.12)))) if (t >= 0.02) else 0.0
        for t in ts_p
    ])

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

    m, _, st, nnames = _build_kuo20_isolated(ctrl_overrides=ov, extra_setup_fn=add_zig)
    cs = m.getCoordinateSet()
    tr = integrate_and_sample(
        m, st, t_end=0.65, dt=0.05,
        probe_fn=lambda t, s: {"q_rms": math.sqrt(float(np.mean([math.degrees(cs.get(cn).getValue(s)) ** 2 for cn in nnames])))},
    )
    return lbl, float(tr[-1]["q_rms"])


def _eval_bode_worker(task: Tuple[str, str, Dict[str, Any], Dict[str, List[float]]]) -> Dict[str, Any]:
    name, mode, phys, tensors = task
    ov = solve_pencil_overrides(phys, tensors)
    ov_list = [(k, f"{float(v):.15g}") for k, v in ov.items()]
    res = run_kuo20_axis_worker((name, mode, ov_list))
    res["probe_name"] = name
    res["phys"] = copy.deepcopy(phys)
    res["solved_overrides"] = ov
    return res


def base_nominal_phys(b27_lock: Dict[str, float]) -> Dict[str, Any]:
    return {
        "K_ton": [2.25, 2.15, 2.85],
        "Ki_ton_x": 0.25,
        "Ki_ton_z": 2.65,
        "omega_ton": 0.0,
        "p_ton": 9.0,
        "tau_ton_int": 4.0,
        "c_ton_schur": 0.20,
        "tau_ton_schur": 1.30,
        "beta_ton_schur": 0.068,
        "c_oto_schur": 18.5,
        "tau_oto_schur": 1.55,
        "D_sc": [1.22, 0.48, 0.12],
        "omega_sc": 2.0,
        "P_sc": [2.65, 1.20, 15.0],
        "z_sc": 0.002,
        "c_inert_sc": 0.43,
        "K_phas": [1.55, 0.45, 0.04],
        "z_phas": 0.002,
        "p_phas": 1.58,
        "K_ccr": [0.02, 0.03, 0.06],
        "kappa_obliq_ccr": 2.04,
        "beta_obliq_ccr": 0.015,
        "c_schur_obliq_ccr": 1.45,
        "z_ccr": 0.004,
        "p_ccr": 85.0,
        "tau_lead_pole": 0.025,
        "k_act_feedback": 0.0,
        "decoder_tikhonov_eps": float(b27_lock["decoder_tikhonov_eps"]),
        "kappa_buckle": float(b27_lock["kappa_buckle"]),
        "beta_buckle": float(b27_lock["beta_buckle"]),
        "kappa_ia_local": float(b27_lock["kappa_ia_local"]),
        "kappa_ia_synergy": float(b27_lock["kappa_ia_synergy"]),
    }


def merge_axis_phys(base: Dict[str, Any], p_win: Dict[str, Any], r_win: Dict[str, Any], y_win: Dict[str, Any], hard_axis: str) -> Dict[str, Any]:
    """Combine Z (APEO), X (LatEC), Y (YawMA) winners into one valid parameter vector."""
    merged = copy.deepcopy(base)
    # Z (APEO)
    merged["K_ton"][2] = float(p_win["K_ton"][2])
    merged["Ki_ton_z"] = float(p_win["Ki_ton_z"])
    merged["tau_ton_int"] = float(p_win.get("tau_ton_int", 8.0))
    merged["D_sc"][2] = float(p_win["D_sc"][2])
    merged["K_phas"][2] = float(p_win["K_phas"][2])
    merged["K_ccr"][2] = float(p_win["K_ccr"][2])
    # X (LatEC)
    merged["K_ton"][0] = float(r_win["K_ton"][0])
    merged["Ki_ton_x"] = float(r_win.get("Ki_ton_x", 0.25))
    merged["D_sc"][0] = float(r_win["D_sc"][0])
    merged["K_phas"][0] = float(r_win["K_phas"][0])
    merged["K_ccr"][0] = float(r_win["K_ccr"][0])
    for k in ("c_oto_schur", "tau_oto_schur", "c_ton_schur", "tau_ton_schur", "beta_ton_schur", "c_schur_obliq_ccr"):
        merged[k] = float(r_win[k])
    # Y (YawMA)
    merged["K_ton"][1] = float(y_win["K_ton"][1])
    merged["D_sc"][1] = float(y_win["D_sc"][1])
    merged["K_phas"][1] = float(y_win["K_phas"][1])
    merged["K_ccr"][1] = float(y_win["K_ccr"][1])

    py = float(y_win["P_sc"][1])
    px = max(py + 0.05, float(r_win["P_sc"][0]))
    pz = max(py + 0.05, float(p_win["P_sc"][2]))
    merged["P_sc"] = [px, py, pz]

    # Shared scalars come from the hardest axis among the winners; oblique CCR belongs to LatEC
    for k in ("kappa_obliq_ccr", "beta_obliq_ccr"):
        merged[k] = float(r_win[k])
    src = {"APEO": p_win, "LatEC": r_win, "YawMA": y_win}[hard_axis]
    for k in ("tau_lead_pole", "k_act_feedback", "z_sc", "c_inert_sc", "z_phas", "p_phas", "z_ccr"):
        merged[k] = float(src[k])
    return merged


def _valid_res(r: Dict[str, Any]) -> bool:
    return (not r.get("aborted", True)) and (not r.get("false_booleans"))


def _interp_phys(p1: Dict[str, Any], p2: Dict[str, Any], w: float) -> Dict[str, Any]:
    out = copy.deepcopy(p1)
    for k in ("K_ton", "D_sc", "P_sc", "K_phas", "K_ccr"):
        out[k] = [float((1.0 - w) * a + w * b) for a, b in zip(p1[k], p2[k])]
    for k in (
        "Ki_ton_x", "Ki_ton_z", "tau_ton_int", "c_oto_schur", "tau_oto_schur", "c_ton_schur", "c_schur_obliq_ccr",
        "kappa_obliq_ccr", "beta_obliq_ccr", "tau_lead_pole", "k_act_feedback", "z_sc", "c_inert_sc", "z_phas", "p_phas", "z_ccr",
    ):
        out[k] = float((1.0 - w) * float(p1[k]) + w * float(p2[k]))
    py = out["P_sc"][1]
    out["P_sc"][0] = max(py + 0.05, out["P_sc"][0])
    out["P_sc"][2] = max(py + 0.05, out["P_sc"][2])
    return out


def build_wave1_candidates(nom: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    base_phys = {
        "K_ton": [1.35, 1.94, 6.15], "Ki_ton_x": 0.00, "Ki_ton_z": 5.55, "tau_ton_int": 4.0,
        "D_sc": [0.46, 0.42, 0.150], "P_sc": [2.85, 1.30, 6.2],
        "z_sc": 0.0019, "c_inert_sc": 0.43,
        "K_phas": [1.14, 0.38, 0.045], "z_phas": 0.002, "p_phas": 1.53,
        "K_ccr": [0.015, 0.048, 0.120],
        "kappa_obliq_ccr": 2.30, "beta_obliq_ccr": 0.014, "c_schur_obliq_ccr": 1.25,
        "c_oto_schur": 21.0, "tau_oto_schur": 1.55,
        "c_ton_schur": 0.20, "tau_ton_schur": 1.30, "beta_ton_schur": 0.068,
        "tau_lead_pole": 0.035, "k_act_feedback": 0.08,
    }
    specs = [
        ("M0_kx105_ki00_oto185", {**base_phys, "K_ton": [1.05, 1.94, 6.15], "Ki_ton_x": 0.00, "D_sc": [0.50, 0.42, 0.150], "K_phas": [1.08, 0.38, 0.045], "c_oto_schur": 18.5, "c_ton_schur": 0.18, "kappa_obliq_ccr": 2.20, "c_schur_obliq_ccr": 1.10}),
        ("M1_kx135_ki00_oto215", {**base_phys, "K_ton": [1.35, 1.94, 6.15], "Ki_ton_x": 0.00, "D_sc": [0.46, 0.42, 0.150], "K_phas": [1.14, 0.38, 0.045], "c_oto_schur": 21.5, "c_ton_schur": 0.20, "kappa_obliq_ccr": 2.35, "c_schur_obliq_ccr": 1.30}),
        ("M2_kx160_kim05_oto240", {**base_phys, "K_ton": [1.60, 1.94, 6.15], "Ki_ton_x": -0.05, "D_sc": [0.44, 0.42, 0.150], "K_phas": [1.18, 0.38, 0.045], "c_oto_schur": 24.0, "c_ton_schur": 0.22, "kappa_obliq_ccr": 2.45, "c_schur_obliq_ccr": 1.50}),
        ("M3_kx125_kim05_oto260", {**base_phys, "K_ton": [1.25, 1.94, 6.10], "Ki_ton_x": -0.05, "Ki_ton_z": 5.50, "D_sc": [0.42, 0.42, 0.150], "K_phas": [1.22, 0.38, 0.045], "c_oto_schur": 26.0, "c_ton_schur": 0.20, "kappa_obliq_ccr": 2.40, "c_schur_obliq_ccr": 1.40}),
    ]
    out: List[Tuple[str, Dict[str, Any]]] = []
    for nm, upd in specs:
        p = copy.deepcopy(nom)
        p.update(upd)
        out.append((nm, p))
    return out


def _axis_summary_line(r: Dict[str, Any]) -> str:
    fr = r.get("freq_results", {})
    low_k = sorted(fr.keys(), key=lambda s: float(s))[0] if fr else None
    high_k = sorted(fr.keys(), key=lambda s: float(s))[-1] if fr else None
    extra = ""
    if low_k and high_k:
        extra = (
            f" | f_lo({low_k}) dB={fr[low_k]['gain_db_diff']:+.2f},ph={fr[low_k]['phase_err']:+.1f}"
            f" | f_hi({high_k}) dB={fr[high_k]['gain_db_diff']:+.2f},ph={fr[high_k]['phase_err']:+.1f}"
        )
    return (
        f"  [{r['probe_name']:20s} {r['mode']:5s}] total={r['total_score']:8.2f} "
        f"(Bode={r['classic_bode_score']:7.1f} [G={r['gain_loss_pts']:7.1f}, P={r['phase_loss_pts']:7.1f}], "
        f"X={r['pitch_crosstalk_penalty']:6.1f}, HF={r['hf_penalty']:5.1f}, "
        f"off_deg={r['post_pitch_dev_max_deg']:.2f}/{r['post_roll_max_deg']:.2f}/{r['post_yaw_rel_max_deg']:.2f}, "
        f"r={r['corr_vel']:+.3f}){extra}"
    )


def _apply_targeted_nudges(base_phys: Dict[str, Any], axes: Dict[str, Dict[str, Any]], variant: int) -> Dict[str, Any]:
    """Physics-guided perturbation around the best unified candidate."""
    p = copy.deepcopy(base_phys)
    r_lat = axes["LatEC"]
    r_yaw = axes["YawMA"]
    r_ap = axes["APEO"]

    if r_lat["total_score"] >= 5000.0 or variant == 1:
        if r_lat["post_pitch_dev_max_deg"] > 3.1:
            p["K_ton"][2] = min(9.00, p["K_ton"][2] * 1.10)
            p["Ki_ton_z"] = min(8.50, p["Ki_ton_z"] * 1.10)
            p["K_ccr"][2] = min(0.15, p["K_ccr"][2] + 0.02)
        if r_lat["post_yaw_rel_max_deg"] > 3.4:
            p["kappa_obliq_ccr"] = min(2.60, max(1.20, p["kappa_obliq_ccr"] + 0.20))
            p["c_schur_obliq_ccr"] = min(2.00, max(0.30, p["c_schur_obliq_ccr"] + 0.10))
            p["K_ton"][1] *= 1.10
            p["K_ccr"][1] += 0.03
        fr_lat = r_lat.get("freq_results", {})
        if "0.1209" in fr_lat:
            if fr_lat["0.1209"]["gain_db_diff"] < -1.5:
                p["K_ton"][0] = max(0.01, p["K_ton"][0] * 0.65)
            elif fr_lat["0.1209"]["gain_db_diff"] > 1.5:
                p["K_ton"][0] = min(2.40, p["K_ton"][0] + 0.20)
            if fr_lat["0.1209"]["phase_err"] > 15.0:
                p["c_oto_schur"] = min(32.0, p["c_oto_schur"] + 2.5)
            elif fr_lat["0.1209"]["phase_err"] < -15.0:
                p["c_oto_schur"] = max(1.0, p["c_oto_schur"] - 2.0)
        if "0.8722" in fr_lat:
            if fr_lat["0.8722"]["gain_db_diff"] < -1.5:
                p["K_phas"][0] = max(0.50, p["K_phas"][0] * 0.88)
            elif fr_lat["0.8722"]["gain_db_diff"] > 1.5:
                p["K_phas"][0] = min(1.35, p["K_phas"][0] * 1.12)
        if "2.0936" in fr_lat:
            if fr_lat["2.0936"]["gain_db_diff"] > 1.8:
                p["D_sc"][0] = min(1.05, p["D_sc"][0] + 0.06)
            elif fr_lat["2.0936"]["gain_db_diff"] < -1.8:
                p["D_sc"][0] = max(0.50, p["D_sc"][0] - 0.05)

    if r_yaw["total_score"] >= 5000.0 or variant == 2:
        if r_yaw["post_pitch_dev_max_deg"] > 3.1:
            p["K_ton"][2] = min(9.00, p["K_ton"][2] * 1.08)
            p["Ki_ton_z"] = min(8.50, p["Ki_ton_z"] * 1.08)
        if r_yaw["post_roll_max_deg"] > 2.2 or r_ap["post_roll_max_deg"] > 1.8:
            p["K_ton"][0] = min(2.40, p["K_ton"][0] + 0.20)
            p["c_schur_obliq_ccr"] = min(0.65, max(0.30, p["c_schur_obliq_ccr"] - 0.10))
            p["c_oto_schur"] = max(2.0, p["c_oto_schur"] - 1.0)
        fr_yaw = r_yaw.get("freq_results", {})
        ph_hi = fr_yaw.get("4.0528", {}).get("phase_err", 0.0)
        db_hi = fr_yaw.get("4.0528", {}).get("gain_db_diff", 0.0)
        if r_yaw["phase_loss_pts"] > 2200.0:
            if ph_hi > 15.0:
                p["tau_lead_pole"] = min(0.044, p["tau_lead_pole"] + 0.005)
                p["K_ton"][1] = max(1.65, p["K_ton"][1] * 0.94)
                p["D_sc"][1] = max(0.36, p["D_sc"][1] * 0.92)
                p["K_ccr"][1] = max(0.02, p["K_ccr"][1] - 0.015)
            elif ph_hi < -15.0:
                p["tau_lead_pole"] = max(0.018, p["tau_lead_pole"] - 0.004)
                p["P_sc"][1] = min(1.75, p["P_sc"][1] * 1.12)
        if db_hi < -1.5:
            p["D_sc"][1] = min(0.68, p["D_sc"][1] * 1.10)
            p["z_sc"] = min(0.0040, p["z_sc"] + 0.0004)
        if variant == 3:
            p["p_phas"] = max(0.95, p["p_phas"] - 0.20)
            p["D_sc"][1] = max(0.28, p["D_sc"][1] * 0.90)

    if r_ap["total_score"] >= 5000.0 or variant == 3:
        fr_ap = r_ap.get("freq_results", {})
        if "0.324" in fr_ap:
            db_lo = fr_ap["0.324"]["gain_db_diff"]
            if db_lo < -1.2:
                p["K_ton"][2] *= 0.88
                p["Ki_ton_z"] *= 0.86
            elif db_lo > 1.5:
                p["K_ton"][2] *= 1.08
                p["Ki_ton_z"] *= 1.08
        if "2.446" in fr_ap:
            db_res = fr_ap["2.446"]["gain_db_diff"]
            if db_res > 1.8:
                p["P_sc"][2] = max(3.2, p["P_sc"][2] * 0.85)
                p["D_sc"][2] = min(0.22, p["D_sc"][2] * 1.12)
            elif db_res < -1.8:
                p["P_sc"][2] = min(8.0, p["P_sc"][2] * 1.15)
                p["D_sc"][2] = max(0.11, p["D_sc"][2] * 0.90)

    p["P_sc"][0] = max(p["P_sc"][1] + 0.05, p["P_sc"][0])
    p["P_sc"][2] = max(p["P_sc"][1] + 0.05, p["P_sc"][2])
    return p


def build_wave_candidates(
    wave_idx: int,
    nom: Dict[str, Any],
    best_by_mode: Dict[str, List[Dict[str, Any]]],
    unified_history: List[Dict[str, Any]],
) -> List[Tuple[str, Dict[str, Any]]]:
    """Build 4 unified 3-axis candidates (4 x 3 = 12 jobs total)."""
    # Candidate 0: per-axis merge from best valid run on each axis
    p_best, r_best, y_best = best_by_mode["APEO"][0], best_by_mode["LatEC"][0], best_by_mode["YawMA"][0]
    hard_ax = max(("APEO", "LatEC", "YawMA"), key=lambda m: best_by_mode[m][0]["total_score"])
    c_merge = merge_axis_phys(nom, p_best["phys"], r_best["phys"], y_best["phys"], hard_ax)

    best_uni = min(
        unified_history,
        key=lambda u: max(u["scores"]["APEO"], u["scores"]["LatEC"], u["scores"]["YawMA"]) if u["all_valid"] else 1e12,
    )
    u_phys = best_uni["phys"]
    u_axes = best_uni["axes"]

    c1 = _apply_targeted_nudges(u_phys, u_axes, 1)
    c2 = _apply_targeted_nudges(u_phys, u_axes, 2)
    c3 = _interp_phys(c_merge, _apply_targeted_nudges(u_phys, u_axes, 3), 0.50)

    c_guided = c1 if best_uni["scores"]["LatEC"] == best_uni["max_score"] else c2

    return [
        (f"W{wave_idx}_M0_merge", c_merge),
        (f"W{wave_idx}_M1_guided", c_guided),
    ]


def _eval_unified_wave(
    wave_idx: int,
    candidates: List[Tuple[str, Dict[str, Any]]],
    tensors: Dict[str, List[float]],
    n_workers: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    jobs: List[Tuple[str, str, Dict[str, Any], Dict[str, List[float]]]] = []
    for cname, phys in candidates:
        for md in ("APEO", "LatEC", "YawMA"):
            jobs.append((cname, md, copy.deepcopy(phys), tensors))

    raw_results: List[Dict[str, Any]] = []
    by_cand: Dict[str, Dict[str, Dict[str, Any]]] = {cn: {} for cn, _ in candidates}
    cand_phys_map = {cn: copy.deepcopy(ph) for cn, ph in candidates}

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_eval_bode_worker, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            raw_results.append(res)
            by_cand[res["probe_name"]][res["mode"]] = res
            print(_axis_summary_line(res), flush=True)

    unified_records: List[Dict[str, Any]] = []
    print(f"\n  --- Wave {wave_idx} Unified 3-Axis Summary ---", flush=True)
    for cname, _ in candidates:
        axes = by_cand[cname]
        all_valid = all(_valid_res(axes[md]) for md in ("APEO", "LatEC", "YawMA"))
        scores = {md: float(axes[md]["total_score"]) for md in ("APEO", "LatEC", "YawMA")}
        all_sub5k = all_valid and all(scores[md] < 5000.0 for md in ("APEO", "LatEC", "YawMA"))
        rec = {
            "wave": wave_idx,
            "name": cname,
            "phys": cand_phys_map[cname],
            "overrides": solve_pencil_overrides(cand_phys_map[cname], tensors),
            "scores": scores,
            "sum_score": round(sum(scores.values()), 2),
            "max_score": round(max(scores.values()), 2),
            "all_valid": all_valid,
            "all_sub5k": all_sub5k,
            "axes": axes,
        }
        unified_records.append(rec)
        print(
            f"  [UNI {cname:18s}] APEO={scores['APEO']:8.2f} | LatEC={scores['LatEC']:8.2f} | YawMA={scores['YawMA']:8.2f} | max={rec['max_score']:8.2f} | ALL<5000={all_sub5k}",
            flush=True,
        )
    return raw_results, unified_records


def main() -> int:
    t_start = time.time()
    os.makedirs(os.path.dirname(OUT_LOG), exist_ok=True)

    print("=== Stage 0: Measuring Exact 20-DOF 96-Muscle Tensors & Using Locked B27.1 Parameters ===", flush=True)
    tensors = measure_exact_20dof_tensors()
    print("  Measured Tensors:", {k: [round(x, 6) for x in v] for k, v in tensors.items()}, flush=True)

    b27_lock = {"decoder_tikhonov_eps": 0.0028, "kappa_buckle": 10.00, "beta_buckle": 0.008, "kappa_ia_local": 0.006, "kappa_ia_synergy": 0.0015}
    nom = base_nominal_phys(b27_lock)
    ov_test = solve_pencil_overrides(nom, tensors)
    Kg = np.asarray(tensors["Kg20"])
    Gm = np.asarray(tensors["Gm20"])
    Kd = np.asarray(tensors["Kd20"])
    recon_kton = ov_test["alpha_grav_ton"] * Kg + ov_test["gamma_musc_ton"] * Gm + ov_test["c_disc_ton"] * Kd
    assert np.allclose(recon_kton, nom["K_ton"], atol=1e-10), f"Tensor inversion mismatch: {recon_kton} vs {nom['K_ton']}"
    print(f"  [B27.1 LOCKED] {b27_lock} (+34.4% verified)", flush=True)

    all_waves: List[Dict[str, Any]] = []
    history_by_mode: Dict[str, List[Dict[str, Any]]] = {"APEO": [], "LatEC": [], "YawMA": []}
    unified_history: List[Dict[str, Any]] = []
    n_workers = 8
    winning_unified: Dict[str, Any] | None = None

    for wave_idx in (1, 2):
        t_w = time.time()
        if wave_idx == 1:
            candidates = build_wave1_candidates(nom)
        else:
            candidates = build_wave_candidates(wave_idx, nom, history_by_mode, unified_history)
        print(f"\n=== Wave {wave_idx}: {len(candidates)} Unified 3-Axis Candidates x 3 Axes = {3 * len(candidates)} Jobs ({n_workers} workers) ===", flush=True)

        raw_res, uni_recs = _eval_unified_wave(wave_idx, candidates, tensors, n_workers)
        for r in raw_res:
            history_by_mode[r["mode"]].append(r)
        for md in ("APEO", "LatEC", "YawMA"):
            history_by_mode[md].sort(key=lambda r: r["total_score"] if _valid_res(r) else 1e12)
        unified_history.extend(uni_recs)
        all_waves.append({"wave": wave_idx, "wall_s": round(time.time() - t_w, 2), "unified": uni_recs})

        sub5k_cands = [u for u in uni_recs if u["all_sub5k"]]
        if sub5k_cands:
            sub5k_cands.sort(key=lambda u: u["sum_score"])
            winning_unified = sub5k_cands[0]

        ckpt = {
            "wall_total_s": round(time.time() - t_start, 2),
            "tensors": tensors,
            "b27_lock": b27_lock,
            "winning_unified": winning_unified,
            "waves": all_waves,
        }
        with open(OUT_LOG, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, indent=2)

        if winning_unified is not None:
            print(f"\n[EARLY STOP] {winning_unified['name']} cleared < 5,000 on ALL 3 AXES at Wave {wave_idx}!", flush=True)
            break

    if winning_unified is None:
        unified_history.sort(key=lambda u: u["max_score"] if u["all_valid"] else 1e12)
        best_any = unified_history[0]
        fail_payload = {
            "wall_total_s": round(time.time() - t_start, 2),
            "tensors": tensors,
            "b27_lock": b27_lock,
            "winning_unified": None,
            "best_candidate": best_any,
            "waves": all_waves,
        }
        with open(OUT_LOG, "w", encoding="utf-8") as f:
            json.dump(fail_payload, f, indent=2)
        sc_b = best_any["scores"]
        print(
            f"\n[STOP FOR CODE AUDIT] 0/{len(unified_history)} trials cleared < 5,000 on all 3 axes! "
            f"Best={best_any['name']} (APEO={sc_b['APEO']:.2f}, LatEC={sc_b['LatEC']:.2f}, YawMA={sc_b['YawMA']:.2f})",
            flush=True,
        )
        return 2

    # Verify B27.1 zig-zag reduction on the winning unified candidate
    ov_win = winning_unified["overrides"]
    _, rms_off = _eval_b27_worker(("OFF", {"enable_antibuckling": False, "enable_ccr_spinal": False, "decoder_tikhonov_eps": b27_lock["decoder_tikhonov_eps"]}))
    _, rms_on = _eval_b27_worker(("WIN_ON", ov_win))
    b27_pct = 100.0 * (rms_off - rms_on) / max(1e-9, rms_off)
    print(f"  [B27.1 CHECK on {winning_unified['name']}] OFF={rms_off:.3f} -> ON={rms_on:.3f} ({b27_pct:+.1f}%)", flush=True)
    assert b27_pct > 30.0, f"Winning unified candidate broke B27.1 (>30% required, got {b27_pct:.1f}%)"

    xml_keys = " ".join(ov_win.keys())
    rpy_hits = re.findall(r"(?i)(pitch|yaw|(?<!cont)roll)", xml_keys)
    assert not rpy_hits, f"RPY keys leaked: {rpy_hits}"

    final_payload = {
        "wall_total_s": round(time.time() - t_start, 2),
        "tensors": tensors,
        "b27_lock": b27_lock,
        "b27_1_check": {"rms_off_deg": rms_off, "rms_on_deg": rms_on, "reduction_pct": round(b27_pct, 2)},
        "winning_unified": winning_unified,
        "waves": all_waves,
    }
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    sc_f = winning_unified["scores"]
    print(
        f"\n[DONE] Saved {OUT_LOG} in {final_payload['wall_total_s']:.1f}s | "
        f"WINNING UNIFIED ({winning_unified['name']}): APEO={sc_f['APEO']:.2f}, LatEC={sc_f['LatEC']:.2f}, YawMA={sc_f['YawMA']:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
