"""Layer 11 Functional Unit Tests (Phase 4 Standalone): Galvanic Vestibular Stimulation (GVS).

Blocks:
  B41 - GVS & Vestibular Hard Lesion Switches + Bipolar/Monopolar Montage Orthogonality
  B42 - Head-Pitch (0 deg vs 71 deg) World-Axis Shift & Reid's Plane Offset (0 deg vs 7 deg)
  B43 - 30 s DC Adaptation Time Course (Allred et al. 2024: ~4 s decay to 40% plateau, zero sign flip)
  B44 - Closed-Loop Visual Suppression Scaling (Eyes Open w/ FixationController vs Eyes Closed)
  B45 - Waveform Generators (sine, multisine, table, Function), Kwan Bode Lead & Forbes Asymmetry

NOTE: Wired standalone for Phase 4 validation after Mahony/reflex/voluntary/oculomotor rechecks.
"""
from __future__ import annotations

import math
import os
import tempfile
import time
from typing import Any, Callable, Dict, List

import numpy as np
import opensim as osim

from unit_tests.common import (
    BlockReport,
    build_isolated_model,
    extract_skull_zxy_deg,
    integrate_and_sample,
    make_manager,
    make_spline,
    read_ctrl_sv,
    read_out_vec3,
    smooth_step_ramp,
    smooth_vel_pulse_pos,
)
from unit_tests.test_layer10_oculomotor import _init_ocular_model


def _set_double_list(ctrl: Any, prop_name: str, values: List[float]) -> None:
    prop = ctrl.updPropertyByName(prop_name)
    while prop.size() > 0:
        osim.PropertyHelper.removeItem(prop, prop.size() - 1)
    for val in values:
        osim.PropertyHelper.appendValueDouble(float(val), prop)


def test_B41_gvs_lesion_and_montage_orthogonality() -> BlockReport:
    """B41: Verify hard off/lesion switches + Binaural Bipolar (Roll+Yaw) vs Monopolar (Pitch) orthogonality."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B41",
        layer="gvs",
        title="GVS Lesion Switches & Bipolar/Monopolar Montage Orthogonality",
        scenario="Test enable_gvs=False & bilateral vestibular lesions; then compare Bipolar (+1,-1 vs -1,+1) and Monopolar (+1,+1 vs -1,-1) directions.",
    )
    try:
        # 1. Hard OFF check: enable_gvs=False MUST strictly zero GVS even with +/-5 mA currents
        m_off, c_off, s_off = build_isolated_model(
            ctrl_overrides={
                "enable_vcr": False,
                "enable_ccr": False,
                "enable_task_controller": False,
                "enable_gvs": False,
                "gvs_I_left_mA": 5.0,
                "gvs_I_right_mA": -5.0,
                "gvs_t_onset": 0.05,
                "gvs_t_ramp": 0.05,
            },
            lock_neck_except=(),
        )
        tr_off = integrate_and_sample(
            m_off,
            s_off,
            t_end=0.30,
            dt=0.05,
            probe_fn=lambda t, s: {
                "curr": read_out_vec3(c_off, "dbg_gvs_currents_mA", s),
                "gvs_reg": read_out_vec3(c_off, "dbg_gvs_omega_reg_head", s),
                "gvs_irr": read_out_vec3(c_off, "dbg_gvs_omega_irr_head", s),
                "luen": np.array([read_ctrl_sv(m_off, s, f"luen_omega_{ax}") for ax in ("x", "y", "z")]),
                "fused": read_out_vec3(c_off, "fused_vestibular_omega_head", s),
            },
        )
        max_off = max(
            float(np.linalg.norm(r["curr"]))
            + float(np.linalg.norm(r["gvs_reg"]))
            + float(np.linalg.norm(r["gvs_irr"]))
            + float(np.linalg.norm(r["luen"]))
            + float(np.linalg.norm(r["fused"]))
            for r in tr_off
        )
        rep.add(
            "B41.1_enable_gvs_false_hard_zero",
            "All GVS & canal outputs strictly == 0 (< 1e-12) when enable_gvs=False",
            f"max_norm={max_off:.3e}",
            max_off < 1e-12,
        )

        # 2. Bilateral vestibular 8th-nerve lesion check: physical yaw + GVS -> strictly zero canal/fused output
        ts_y = np.linspace(0.0, 0.40, 201)
        q_y = smooth_vel_pulse_pos(ts_y, t0=0.04, t_rise=0.04, t_hold=0.25, v_peak=math.radians(25.0))
        m_les, c_les, s_les = build_isolated_model(
            ctrl_overrides={
                "enable_vcr": False,
                "enable_ccr": False,
                "enable_task_controller": False,
                "Ki_mahony": 0.0,
                "enable_left_vestibular": False,
                "enable_right_vestibular": False,
                "enable_gvs": True,
                "gvs_I_left_mA": 2.0,
                "gvs_I_right_mA": -2.0,
                "gvs_t_onset": 0.02,
                "gvs_t_ramp": 0.04,
            },
            prescribed_coords={"gndyaw": make_spline(ts_y, q_y)},
            lock_neck_except=(),
        )
        tr_les = integrate_and_sample(
            m_les,
            s_les,
            t_end=0.25,
            dt=0.05,
            probe_fn=lambda t, s: {
                "gvs_reg": read_out_vec3(c_les, "dbg_gvs_omega_reg_head", s),
                "luen": np.array([read_ctrl_sv(m_les, s, f"luen_omega_{ax}") for ax in ("x", "y", "z")]),
                "irr": read_out_vec3(c_les, "dbg_canal_irr_head", s),
                "fused": read_out_vec3(c_les, "fused_vestibular_omega_head", s),
            },
        )
        max_les = max(
            float(np.linalg.norm(r["gvs_reg"]))
            + float(np.linalg.norm(r["luen"]))
            + float(np.linalg.norm(r["irr"]))
            + float(np.linalg.norm(r["fused"]))
            for r in tr_les
        )
        rep.add(
            "B41.2_bilateral_vestibular_lesion_hard_zero",
            "All canal, GVS, and fused vestibular outputs == 0 (< 1e-12) under bilateral lesion",
            f"max_norm={max_les:.3e}",
            max_les < 1e-12,
        )

        # 3. Binaural Bipolar (+1/-1 vs -1/+1) virtual omega + closed-loop compensatory head roll/yaw toward anode
        for tag, i_l, i_r, exp_roll_sign, exp_yaw_sign in [
            ("L_cathode_R_anode", +1.0, -1.0, +1.0, -1.0),
            ("L_anode_R_cathode", -1.0, +1.0, -1.0, +1.0),
        ]:
            m_bi, c_bi, s_bi = build_isolated_model(
                ctrl_overrides={
                    "enable_vcr": True,
                    "enable_ccr": True,
                    "enable_task_controller": False,
                    "enable_gvs": True,
                    "gvs_I_left_mA": i_l,
                    "gvs_I_right_mA": i_r,
                    "gvs_t_onset": 0.05,
                    "gvs_t_ramp": 0.10,
                },
            )
            sk_bi = m_bi.getBodySet().get("skull")
            R0_bi = sk_bi.getTransformInGround(s_bi).R()
            tr_bi = integrate_and_sample(
                m_bi,
                s_bi,
                t_end=1.20,
                dt=0.10,
                probe_fn=lambda t, s: {
                    "t": t,
                    "gvs_reg": read_out_vec3(c_bi, "dbg_gvs_omega_reg_head", s),
                    "pry": extract_skull_zxy_deg(sk_bi, s, R0_bi),
                },
            )
            w_reg = tr_bi[2]["gvs_reg"]
            pitch_deg, roll_deg, yaw_deg = tr_bi[-1]["pry"]
            p_xtalk = abs(w_reg[2]) / max(1e-9, float(np.linalg.norm(w_reg[:2])))
            rep.add(
                f"B41.3_bipolar_{tag}",
                "Roll+Yaw virtual omega (<3% Forbes-asymmetry Pitch xtalk) & compensatory head tilt toward anode",
                f"w_reg={np.degrees(w_reg).round(3).tolist()} deg/s, xtalk={100*p_xtalk:.2f}%, pitch={pitch_deg:+.2f}, roll={roll_deg:+.2f}, yaw={yaw_deg:+.2f} deg",
                p_xtalk < 0.03
                and (roll_deg * exp_roll_sign > 0.05)
                and (yaw_deg * exp_yaw_sign > 0.02),
            )

        # 4. Binaural Monopolar (+1/+1 vs -1/-1 with G_p=1.38) pure pitch orthogonality
        for tag, i_both, exp_pitch_sign in [
            ("bilateral_cathode", +1.0, -1.0),
            ("bilateral_anode", -1.0, +1.0),
        ]:
            m_mo, c_mo, s_mo = build_isolated_model(
                ctrl_overrides={
                    "enable_vcr": True,
                    "enable_ccr": True,
                    "enable_task_controller": False,
                    "enable_gvs": True,
                    "gvs_I_left_mA": i_both,
                    "gvs_I_right_mA": i_both,
                    "gvs_t_onset": 0.05,
                    "gvs_t_ramp": 0.10,
                },
            )
            sk_mo = m_mo.getBodySet().get("skull")
            R0_mo = sk_mo.getTransformInGround(s_mo).R()
            tr_mo = integrate_and_sample(
                m_mo,
                s_mo,
                t_end=1.20,
                dt=0.10,
                probe_fn=lambda t, s: {
                    "t": t,
                    "gvs_reg": read_out_vec3(c_mo, "dbg_gvs_omega_reg_head", s),
                    "pry": extract_skull_zxy_deg(sk_mo, s, R0_mo),
                },
            )
            w_reg = tr_mo[2]["gvs_reg"]
            pitch_deg, roll_deg, yaw_deg = tr_mo[-1]["pry"]
            ry_xtalk = float(np.linalg.norm(w_reg[:2])) / max(1e-9, abs(w_reg[2]))
            rep.add(
                f"B41.4_monopolar_{tag}",
                "Pure Pitch virtual omega (<1% Roll/Yaw xtalk) & sagittal head pitch compensation",
                f"w_reg={np.degrees(w_reg).round(3).tolist()} deg/s, pitch={pitch_deg:+.2f}, roll={roll_deg:+.2f}, yaw={yaw_deg:+.2f} deg",
                ry_xtalk < 0.01 and (pitch_deg * exp_pitch_sign > 0.02),
            )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.time() - t0
    return rep


def test_B42_gvs_head_pitch_and_reid_plane_shift() -> BlockReport:
    """B42: 71 deg head-pitch-down aligns Bipolar GVS vector with world vertical (Roll->Yaw shift) + Reid offset check."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B42",
        layer="gvs",
        title="Head-Pitch World Axis Shift (0 deg vs 71 deg) & Reid Offset",
        scenario="Apply Bipolar GVS at neutral (0 deg) vs 71 deg nose-down head pitch; also check Reid 0 deg vs 7 deg elevation.",
    )
    try:
        ts_p = np.linspace(0.0, 0.80, 161)
        q_71 = smooth_step_ramp(ts_p, 0.02, 0.15, math.radians(-71.0))

        world_vecs: Dict[str, np.ndarray] = {}
        for tag, p_coords in [("upright_0", None), ("pitched_down_71", {"gndpitch": make_spline(ts_p, q_71)})]:
            m, c, s = build_isolated_model(
                ctrl_overrides={
                    "enable_vcr": False,
                    "enable_ccr": False,
                    "enable_task_controller": False,
                    "enable_gvs": True,
                    "gvs_I_left_mA": 1.5,
                    "gvs_I_right_mA": -1.5,
                    "gvs_t_onset": 0.25,
                    "gvs_t_ramp": 0.08,
                },
                prescribed_coords=p_coords,
                lock_neck_except=(),
            )
            sk = m.getBodySet().get("skull")
            mgr = make_manager(m, s)
            s = mgr.integrate(0.40)
            m.realizeVelocity(s)
            w_h = read_out_vec3(c, "dbg_gvs_omega_reg_head", s)
            R_hw = sk.getTransformInGround(s).R()
            w_w = np.array([
                sum(R_hw.get(r, col) * w_h[col] for col in range(3))
                for r in range(3)
            ], dtype=float)
            world_vecs[tag] = w_w

        frac_y_0 = abs(world_vecs["upright_0"][1]) / max(1e-9, float(np.linalg.norm(world_vecs["upright_0"])))
        frac_y_71 = abs(world_vecs["pitched_down_71"][1]) / max(1e-9, float(np.linalg.norm(world_vecs["pitched_down_71"])))
        rep.add(
            "B42.1_head_pitch_world_yaw_shift",
            "Vertical (world Yaw) fraction jumps from <0.35 upright to >0.92 at 71 deg pitch-down",
            f"frac_Y(0)={frac_y_0:.3f}, frac_Y(-71)={frac_y_71:.3f}",
            frac_y_0 < 0.35 and frac_y_71 > 0.92,
        )

        # Check Reid plane pitch offset 0 deg vs 7 deg
        vecs_reid: Dict[float, np.ndarray] = {}
        for rdeg in (0.0, 7.0):
            m_r, c_r, s_r = build_isolated_model(
                ctrl_overrides={
                    "enable_vcr": False,
                    "enable_ccr": False,
                    "enable_task_controller": False,
                    "enable_gvs": True,
                    "gvs_reid_pitch_offset_deg": rdeg,
                    "gvs_I_left_mA": 1.0,
                    "gvs_I_right_mA": -1.0,
                    "gvs_t_onset": 0.02,
                    "gvs_t_ramp": 0.05,
                },
                lock_neck_except=(),
            )
            mgr_r = make_manager(m_r, s_r)
            s_r = mgr_r.integrate(0.15)
            m_r.realizeVelocity(s_r)
            v = read_out_vec3(c_r, "dbg_gvs_omega_reg_head", s_r)
            vecs_reid[rdeg] = v / max(1e-12, float(np.linalg.norm(v)))

        ang_diff_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(vecs_reid[0.0], vecs_reid[7.0]))))))
        rep.add(
            "B42.2_reid_pitch_offset_rotation",
            "Reid offset 7 deg rotates virtual GVS axis by ~7.0 deg (±0.5 deg) in sagittal plane",
            f"angle_diff={ang_diff_deg:.2f} deg",
            abs(ang_diff_deg - 7.0) < 0.5,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.time() - t0
    return rep


def test_B43_gvs_dc_adaptation_timecourse() -> BlockReport:
    """B43: 30 s DC Bipolar step decays exponentially (tau=4 s) from peak (~2.4 deg/s/mA) to 40% plateau without sign flip."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B43",
        layer="gvs",
        title="30 s DC Adaptation Time Course (Allred et al. 2024)",
        scenario="Hold +1 mA / -1 mA Bipolar step for 30 s (neck locked); verify ~4 s decay to ~40% DC plateau and zero sign reversal.",
    )
    try:
        m, c, s = build_isolated_model(
            ctrl_overrides={
                "enable_vcr": False,
                "enable_ccr": False,
                "enable_task_controller": False,
                "enable_gvs": True,
                "gvs_I_left_mA": 1.0,
                "gvs_I_right_mA": -1.0,
                "gvs_t_onset": 0.20,
                "gvs_t_ramp": 0.10,
                "gvs_duration": 30.0,
            },
            lock_neck_except=(),
        )
        tr = integrate_and_sample(
            m,
            s,
            t_end=30.5,
            dt=0.25,
            probe_fn=lambda t, st: {
                "t": t,
                "w_deg_s": np.degrees(read_out_vec3(c, "dbg_gvs_omega_reg_head", st)),
            },
            max_step=0.002,
        )
        norms = [float(np.linalg.norm(r["w_deg_s"])) for r in tr]
        peak_idx = int(np.argmax(norms))
        peak_val = norms[peak_idx]
        late_val = norms[-1]
        ratio = late_val / max(1e-9, peak_val)
        same_sign = all(r["w_deg_s"][0] <= 1e-6 for r in tr if r["t"] >= 0.30)

        rep.add(
            "B43.1_peak_human_virtual_vel",
            "1 mA Bipolar virtual rotation peaks ~1.8-3.0 deg/s",
            f"peak={peak_val:.3f} deg/s at t={tr[peak_idx]['t']:.2f}s",
            1.8 <= peak_val <= 3.0,
        )
        rep.add(
            "B43.2_allred_40pct_plateau_no_reversal",
            "30 s steady ratio ~0.37-0.44 with zero spurious sign reversal",
            f"late={late_val:.3f} deg/s, ratio={ratio:.3f}, same_sign={same_sign}",
            0.36 <= ratio <= 0.45 and same_sign,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.time() - t0
    return rep


def test_B44_gvs_visual_suppression_eo_vs_ec() -> BlockReport:
    """B44: Eyes-Open FixationController + visual fusion suppresses sustained GVS roll/yaw drift vs Eyes-Closed."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B44",
        layer="gvs",
        title="Visual Suppression of GVS Drift (Eyes Open vs Eyes Closed)",
        scenario="Apply 1.5 mA Bipolar GVS for 2.5 s on free neck with eyes_open=True vs False.",
    )
    try:
        drift_deg: Dict[str, float] = {}
        for tag, eo_flag in [("EO", True), ("EC", False)]:
            model, state, fix_ctrl, hn_ctrl = _init_ocular_model(
                lock_neck=False,
                fix_overrides={
                    "eyes_open": eo_flag,
                    "target_is_head_relative_offset": False,
                    "target_location": (2.0, 1.50, 0.0),
                },
                hn_overrides={
                    "enable_visual_fusion": True,
                    "enable_gvs": True,
                    "gvs_I_left_mA": 1.5,
                    "gvs_I_right_mA": -1.5,
                    "gvs_t_onset": 0.15,
                    "gvs_t_ramp": 0.10,
                },
            )
            sk = model.getBodySet().get("skull")
            R0 = sk.getTransformInGround(state).R()
            mgr = make_manager(model, state, acc=1e-4)
            state = mgr.integrate(2.5)
            model.realizeDynamics(state)
            p, r, y = extract_skull_zxy_deg(sk, state, R0)
            drift_deg[tag] = math.hypot(r, y)

        rep.add(
            "B44.1_eo_suppresses_gvs_drift",
            "EO roll/yaw drift < 0.75 * EC drift",
            f"EO={drift_deg['EO']:.2f} deg vs EC={drift_deg['EC']:.2f} deg",
            drift_deg["EO"] < 0.75 * drift_deg["EC"] and drift_deg["EC"] > 0.10,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.time() - t0
    return rep


def test_B45_gvs_waveforms_bode_and_asymmetry() -> BlockReport:
    """B45: Test sine, multisine, table (.csv) & OpenSim::Function generators, Kwan HF lead/boost, saturation & Forbes asymmetry."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B45",
        layer="gvs",
        title="GVS Waveforms, Kwan High-Freq Boost/Lead, Saturation & Forbes Asymmetry",
        scenario="Verify 0.5 vs 20 Hz sinusoidal EVS gain ratio, multisine, CSV table, high-current tanh compression, and cathode>anode asymmetry.",
    )
    try:
        # 1. Sinusoidal gain rise 0.5 Hz -> 20 Hz (Kwan regular & irregular HF zeros exceed LP corner!)
        amps_irr: Dict[float, float] = {}
        amps_reg: Dict[float, float] = {}
        for freq in (0.5, 20.0):
            m, c, s = build_isolated_model(
                ctrl_overrides={
                    "enable_vcr": False,
                    "enable_ccr": False,
                    "enable_task_controller": False,
                    "enable_gvs": True,
                    "gvs_waveform_type": "sine",
                    "gvs_sine_freq_hz": freq,
                    "gvs_I_left_mA": 1.0,
                    "gvs_I_right_mA": -1.0,
                    "gvs_t_onset": 0.0,
                    "gvs_t_ramp": 0.02,
                },
                lock_neck_except=(),
            )
            dt_s = 0.005 if freq > 5.0 else 0.05
            t_end_s = 0.40 if freq > 5.0 else 4.0
            tr = integrate_and_sample(
                m,
                s,
                t_end=t_end_s,
                dt=dt_s,
                probe_fn=lambda t, st: {
                    "t": t,
                    "reg": float(np.linalg.norm(read_out_vec3(c, "dbg_gvs_omega_reg_head", st))),
                    "irr": float(np.linalg.norm(read_out_vec3(c, "dbg_gvs_omega_irr_head", st))),
                },
                max_step=0.0005 if freq > 5.0 else 0.002,
            )
            half = tr[len(tr) // 2 :]
            amps_reg[freq] = max(r["reg"] for r in half)
            amps_irr[freq] = max(r["irr"] for r in half)

        rep.add(
            "B45.1_kwan_hf_gain_boost",
            "20 Hz amplitude exceeds 0.5 Hz by >1.4x (reg & irr)",
            f"reg_ratio={amps_reg[20.0]/amps_reg[0.5]:.2f}, irr_ratio={amps_irr[20.0]/amps_irr[0.5]:.2f}",
            amps_reg[20.0] > 1.4 * amps_reg[0.5] and amps_irr[20.0] > 1.4 * amps_irr[0.5],
        )

        # 2. Forbes (2023) Cathode > Anode unilateral asymmetry + soft tanh bilateral saturation (+5,-5 vs +1,-1 mA)
        uni_peaks: Dict[str, float] = {}
        for tag, il, ir in [
            ("left_cath", +1.0, 0.0),
            ("left_anod", -1.0, 0.0),
            ("bilat_1mA", +1.0, -1.0),
            ("high_5mA", +5.0, -5.0),
        ]:
            m_u, c_u, s_u = build_isolated_model(
                ctrl_overrides={
                    "enable_vcr": False,
                    "enable_ccr": False,
                    "enable_task_controller": False,
                    "enable_gvs": True,
                    "gvs_I_left_mA": il,
                    "gvs_I_right_mA": ir,
                    "gvs_t_onset": 0.02,
                    "gvs_t_ramp": 0.05,
                },
                lock_neck_except=(),
            )
            tr_u = integrate_and_sample(
                m_u, s_u, t_end=0.15, dt=0.025,
                probe_fn=lambda t, st: {"w": float(np.linalg.norm(read_out_vec3(c_u, "dbg_gvs_omega_reg_head", st)))},
            )
            uni_peaks[tag] = max(r["w"] for r in tr_u)

        asym_ratio = uni_peaks["left_cath"] / max(1e-9, uni_peaks["left_anod"])
        sat_ratio = uni_peaks["high_5mA"] / max(1e-9, uni_peaks["bilat_1mA"])
        rep.add(
            "B45.2_forbes_cathode_asymmetry_and_saturation",
            "Cathode/Anode ~ 1.15-1.35 & bilateral (+5,-5)/(+1,-1) compressed (< 4.3x)",
            f"cath/anod={asym_ratio:.3f}, bilat_5mA/1mA={sat_ratio:.2f}",
            1.15 <= asym_ratio <= 1.35 and 3.0 <= sat_ratio < 4.3,
        )

        # 3. Multisine & CSV table waveform generators
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
            csv_path = tf.name
            tf.write("time,I_left_mA,I_right_mA\n")
            for k in range(21):
                tk = 0.02 * k
                val = 1.2 * math.sin(2.0 * math.pi * 2.0 * tk)
                tf.write(f"{tk:.4f},{val:.6f},{-val:.6f}\n")
        try:
            m_tb, c_tb, s_tb = build_isolated_model(
                ctrl_overrides={
                    "enable_vcr": False,
                    "enable_ccr": False,
                    "enable_task_controller": False,
                    "enable_gvs": True,
                    "gvs_waveform_type": "table",
                    "gvs_table_file": csv_path,
                },
                lock_neck_except=(),
            )
            tr_tb = integrate_and_sample(
                m_tb, s_tb, t_end=0.30, dt=0.05,
                probe_fn=lambda t, st: {"curr": read_out_vec3(c_tb, "dbg_gvs_currents_mA", st), "w": read_out_vec3(c_tb, "dbg_gvs_omega_reg_head", st)},
            )
            peak_tb = max(abs(r["curr"][0]) for r in tr_tb)
            w_tb = max(float(np.linalg.norm(r["w"])) for r in tr_tb)
        finally:
            if os.path.exists(csv_path):
                os.remove(csv_path)

        m_ms, c_ms, s_ms = build_isolated_model(
            ctrl_overrides={
                "enable_vcr": False,
                "enable_ccr": False,
                "enable_task_controller": False,
                "enable_gvs": True,
                "gvs_waveform_type": "multisine",
                "gvs_I_left_mA": 1.0,
                "gvs_I_right_mA": -1.0,
                "gvs_t_onset": 0.0,
                "gvs_t_ramp": 0.02,
            },
            lock_neck_except=(),
        )
        # Configure multisine list via property before final state integration if re-init needed:
        _set_double_list(c_ms, "gvs_multisine_freqs_hz", [1.0, 3.0, 7.0])
        tr_ms = integrate_and_sample(
            m_ms, s_ms, t_end=0.30, dt=0.05,
            probe_fn=lambda t, st: {"curr": read_out_vec3(c_ms, "dbg_gvs_currents_mA", st), "w": read_out_vec3(c_ms, "dbg_gvs_omega_reg_head", st)},
        )
        peak_ms = max(abs(r["curr"][0]) for r in tr_ms)

        # 4. In-memory / XML OpenSim::Function waveform generator check (gvs_left_function / gvs_right_function)
        from unit_tests.common import KUO_MODEL_PATH
        xml_txt = open(KUO_MODEL_PATH, "r", encoding="utf-8").read()
        fn_block = (
            '<gvs_left_function><Constant><value>1.4</value></Constant></gvs_left_function>'
            '<gvs_right_function><Constant><value>-1.4</value></Constant></gvs_right_function>'
        )
        xml_fn = xml_txt.replace("<enable_gvs>", fn_block + "<enable_gvs>", 1) if "<enable_gvs>" in xml_txt else xml_txt.replace("</HeadNeckNeuralController>", fn_block + "</HeadNeckNeuralController>", 1)
        with tempfile.NamedTemporaryFile("w", suffix=".osim", delete=False, encoding="utf-8") as tf_fn:
            fn_osim = tf_fn.name
            tf_fn.write(xml_fn)
        try:
            m_fn = osim.Model(fn_osim)
            c_fn = m_fn.updControllerSet().get("VCR_CCR_Controller")
            osim.PropertyHelper.setValueBool(True, c_fn.updPropertyByName("enable_gvs"))
            osim.PropertyHelper.setValueString("function", c_fn.updPropertyByName("gvs_waveform_type"))
            s_fn = m_fn.initSystem()
            curr_fn = read_out_vec3(c_fn, "dbg_gvs_currents_mA", s_fn)
            fn_ok = abs(float(curr_fn[0]) - 1.4) < 1e-6 and abs(float(curr_fn[1]) + 1.4) < 1e-6
        finally:
            if os.path.exists(fn_osim):
                os.remove(fn_osim)

        rep.add(
            "B45.3_table_multisine_and_function_generators",
            "CSV table peak ~1.2 mA, multisine active, and OpenSim::Function exact (+1.4/-1.4 mA)",
            f"table_I_peak={peak_tb:.3f} mA (w_max={math.degrees(w_tb):.2f} deg/s), multisine_I_peak={peak_ms:.3f} mA, fn=({curr_fn[0]:.2f},{curr_fn[1]:.2f})",
            abs(peak_tb - 1.2) < 0.08 and w_tb > 1e-3 and peak_ms > 0.3 and fn_ok,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.time() - t0
    return rep


LAYER11_TESTS: List[Callable[[], BlockReport]] = [
    test_B41_gvs_lesion_and_montage_orthogonality,
    test_B42_gvs_head_pitch_and_reid_plane_shift,
    test_B43_gvs_dc_adaptation_timecourse,
    test_B44_gvs_visual_suppression_eo_vs_ec,
    test_B45_gvs_waveforms_bode_and_asymmetry,
]
