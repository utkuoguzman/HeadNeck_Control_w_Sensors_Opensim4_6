"""Mode A Coordinate-Free 3D so(3) Multisine Demodulator & 12x12 Harmonic RLS.

Provides parameter-free closed-loop harmonic identification for the 12-parameter
coordinate-free Linear-in-the-Parameters (LIP) adaptive controller without
finite-difference gradient noise.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Tuple

import numpy as np
import opensim as osim

from unit_tests.common import extract_skull_zxy_deg, integrate_and_sample, make_spline, read_out_double, read_out_vec, read_out_vec3


def demodulate_so3_multisine(
    t: np.ndarray,
    vec3_series: np.ndarray,
    freqs_hz: np.ndarray,
    t_discard: float = 0.0,
) -> np.ndarray:
    """Extract complex phasors Z[k, ax] via multi-frequency QR least squares + DC/linear detrend.

    Convention: x(t) = Re(sum_k Z_k exp(j * 2*pi*f_k * t)) + a0 + a1 * t_norm.
    """
    t_arr = np.asarray(t, dtype=float)
    y_arr = np.asarray(vec3_series, dtype=float)
    f_arr = np.asarray(freqs_hz, dtype=float)
    mask = t_arr >= float(t_discard)
    ts = t_arr[mask]
    ys = y_arr[mask]
    if ys.ndim == 1:
        ys = ys[:, None]

    t_norm = (ts - float(np.mean(ts))) / max(1e-6, float(np.std(ts)))
    cols = [np.ones_like(ts), t_norm]
    for f in f_arr:
        w = 2.0 * math.pi * float(f)
        cols.append(np.cos(w * ts))
        cols.append(np.sin(w * ts))
    design = np.column_stack(cols)
    coef, _, _, _ = np.linalg.lstsq(design, ys, rcond=None)

    K = len(f_arr)
    out = np.zeros((K, ys.shape[1]), dtype=np.complex128)
    for k in range(K):
        a_k = coef[2 + 2 * k, :]
        d_k = coef[2 + 2 * k + 1, :]
        out[k, :] = a_k - 1j * d_k
    return out


def demodulate_regressor_3x12(
    t: np.ndarray,
    reg_flat_series: np.ndarray,
    freqs_hz: np.ndarray,
    t_discard: float = 0.0,
) -> np.ndarray:
    """Demodulate a time series of flattened (3, 12) LIP regressors to shape (K, 3, 12)."""
    flat = np.asarray(reg_flat_series, dtype=float)
    Z = demodulate_so3_multisine(t, flat, freqs_hz, t_discard=t_discard)
    return Z.reshape((len(freqs_hz), 3, 12))


def _project_stability_cone(
    theta: np.ndarray,
    kg_d: np.ndarray,
    kd_d: np.ndarray,
    gm_d: np.ndarray,
    safety: float = 1.05,
) -> np.ndarray:
    """Project 12-vector onto horizontal upright stability cone C_stab and box [0, 25]."""
    th = np.clip(np.asarray(theta, dtype=float), 0.0, 25.0)
    for ax in (0, 2):
        c_vec = np.zeros(12, dtype=float)
        c_vec[0] = float(kg_d[ax])
        c_vec[1] = float(kd_d[ax])
        c_vec[9] = float(kd_d[ax])
        c_vec[10] = float(gm_d[ax])
        rhs = float(safety) * float(kg_d[ax])
        g = float(c_vec @ th) - rhs
        if g < 0.0:
            denom = float(c_vec @ c_vec) + 1e-12
            th = np.clip(th - (g / denom) * c_vec, 0.0, 25.0)
    return th


def run_mode_a_harmonic_calibration(
    model_builder: Callable[..., Tuple[osim.Model, osim.Controller, osim.State]],
    theta_target: np.ndarray,
    theta_init: np.ndarray,
    max_iters: int = 4,
    t_end: float = 3.6,
    t_discard: float = 1.0,
) -> Dict[str, Any]:
    """Run Mode A closed-loop 12x12 Harmonic RLS calibration from theta_init toward target 3D phasors."""
    freqs = np.array([0.47, 0.83, 1.31, 1.97, 2.83, 3.79], dtype=float)
    ts = np.linspace(0.0, t_end + 0.1, int((t_end + 0.1) / 0.01) + 1)
    env = 0.5 * (1.0 - np.cos(np.pi * np.clip(ts / 0.25, 0.0, 1.0)))

    gp = env * sum(0.014 * np.sin(2.0 * math.pi * f * ts + 0.25 * i) for i, f in enumerate(freqs))
    gr = env * sum(0.013 * np.sin(2.0 * math.pi * f * ts + 1.05 * i + 0.5) for i, f in enumerate(freqs))
    gy = env * sum(0.015 * np.sin(2.0 * math.pi * f * ts + 1.95 * i + 1.1) for i, f in enumerate(freqs))
    tx = env * (0.004 * np.sin(2.0 * math.pi * 0.83 * ts) + 0.004 * np.sin(2.0 * math.pi * 2.83 * ts + 0.7))

    def setup_waves(mod: osim.Model, _ctrl: osim.Controller) -> None:
        cs = mod.updCoordinateSet()
        for cn, ys in (("gndpitch", gp), ("gndroll", gr), ("gndyaw", gy), ("spine_tx", tx)):
            c = cs.get(cn)
            c.set_locked(False)
            c.setDefaultIsPrescribed(True)
            c.setPrescribedFunction(make_spline(ts, ys))

    def eval_episode(th: np.ndarray):
        mod, ctrl, s0 = model_builder(
            ctrl_overrides={"enable_adaptation": False, "use_lip_reflex_law": True, "initial_lip_theta": th},
            extra_setup_fn=setup_waves,
        )
        tr = integrate_and_sample(
            mod, s0, t_end=t_end, dt=0.02,
            probe_fn=lambda t, s: {
                "t": t,
                "err": read_out_vec3(ctrl, "dbg_adapt_error_vec", s),
                "Y": read_out_vec(ctrl, "dbg_raw_regressor_flat", s),
                "Phi": read_out_vec(ctrl, "dbg_fx_regressor_flat", s),
                "cone": read_out_double(ctrl, "dbg_upright_cone_margin", s),
                "I_d": read_out_vec3(ctrl, "dbg_tensor_inertia_diag", s),
                "Kg_d": read_out_vec3(ctrl, "dbg_tensor_kgrav_diag", s),
                "Kd_d": read_out_vec3(ctrl, "dbg_tensor_kdisc_diag", s),
                "Gm_d": read_out_vec3(ctrl, "dbg_tensor_gmusc_diag", s),
            },
        )
        t_v = np.array([r["t"] for r in tr], dtype=float)
        err_v = np.array([r["err"] for r in tr], dtype=float)
        Y_v = np.array([r["Y"] for r in tr], dtype=float)
        Phi_v = np.array([r["Phi"] for r in tr], dtype=float)
        E_hat = demodulate_so3_multisine(t_v, err_v, freqs, t_discard=t_discard)
        Y_hat = demodulate_regressor_3x12(t_v, Y_v, freqs, t_discard=t_discard)
        Phi_hat = demodulate_regressor_3x12(t_v, Phi_v, freqs, t_discard=t_discard)
        tensors = {
            "I_d": tr[0]["I_d"],
            "Kg_d": tr[0]["Kg_d"],
            "Kd_d": tr[0]["Kd_d"],
            "Gm_d": tr[0]["Gm_d"],
            "cone": min(r["cone"] for r in tr),
        }
        return E_hat, Y_hat, Phi_hat, tensors

    E_star, _, _, tensors_ref = eval_episode(np.asarray(theta_target, dtype=float))
    theta = _project_stability_cone(
        theta_init, tensors_ref["Kg_d"], tensors_ref["Kd_d"], tensors_ref["Gm_d"]
    )

    E_curr, Y_hat, Phi_hat, tensors = eval_episode(theta)
    res_curr = float(np.linalg.norm(E_curr - E_star))
    res_init = res_curr
    cone_min = float(tensors["cone"])

    c_v = 0.012
    tau_fx = 0.012
    I_d = tensors_ref["I_d"]
    Kg_d = tensors_ref["Kg_d"]
    Kd_d = tensors_ref["Kd_d"]
    Gm_d = tensors_ref["Gm_d"]

    for _it in range(max_iters):
        J_blocks = []
        r_blocks = []
        for k, f in enumerate(freqs):
            w = 2.0 * math.pi * float(f)
            jw = 1j * w
            # Analytical diagonal mechanical + postural + canal compliance impedance
            Z_diag = (
                (-w * w) * I_d
                + Kd_d
                - Kg_d
                + theta[0] * Kg_d
                + theta[1] * Kd_d
                + (theta[2] / (1.0 + 4.0 * jw)) * (Kg_d + 0.25 * Kd_d)
                + (jw * 1.65 / (1.65 + jw)) * (50.0 * theta[3] * I_d + theta[4] * Gm_d + 0.15 * theta[5] * jw * Gm_d)
                + (jw * jw * 2.0 * theta[6] * I_d / (1.0 + 0.0175 * jw))
                + (theta[9] * Kd_d + theta[10] * Gm_d + 0.15 * theta[11] * jw * Gm_d)
            )
            # Blend analytical impedance sensitivity with Filtered-X regressor phasor scale
            sens_scale = (1.0 + c_v * jw) * np.exp(-jw * tau_fx) / Z_diag
            J_c = -sens_scale[:, None] * Y_hat[k]
            res_k = E_curr[k] - E_star[k]
            J_blocks.append(np.real(J_c))
            J_blocks.append(np.imag(J_c))
            r_blocks.append(np.real(res_k))
            r_blocks.append(np.imag(res_k))

        J_mat = np.vstack(J_blocks)
        r_vec = np.concatenate(r_blocks)
        H_gn = J_mat.T @ J_mat + 1e-3 * np.eye(12)
        dth = -np.linalg.solve(H_gn, J_mat.T @ r_vec)

        accepted = False
        for alpha in (0.90, 0.50, 0.25):
            th_try = _project_stability_cone(theta + alpha * dth, Kg_d, Kd_d, Gm_d)
            E_try, Y_try, Phi_try, tens_try = eval_episode(th_try)
            res_try = float(np.linalg.norm(E_try - E_star))
            if res_try < res_curr:
                theta = th_try
                E_curr, Y_hat, Phi_hat = E_try, Y_try, Phi_try
                res_curr = res_try
                cone_min = float(tens_try["cone"])
                accepted = True
                break
        if not accepted:
            break

    return {
        "theta_final": theta,
        "res_init": res_init,
        "res_final": res_curr,
        "cone_margin": cone_min,
    }
