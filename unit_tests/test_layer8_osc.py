"""Layer 8 Functional Unit Tests (TDD): 4-Priority Operational Space Control & Manifold IK.

Blocks:
  B28 - Spatial Wrench (commanded_moment_vec, commanded_force_vec) & Configurable Task Station Jacobian
  B29 - Priority-1 Gaze Ray Control on S^2 (Donders'/Listing's Zero Torsion) & Active-Set ROM Redistribution IK
  B30 - Dynamically-Consistent Khatib Nullspace Projectors & Priority-4 ker(J_l) Isometric Muscle Co-Contraction
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict

import numpy as np
import opensim as osim

from unit_tests.common import (
    BlockReport,
    build_isolated_model,
    extract_skull_zxy_deg,
    integrate_and_sample,
    read_out_double,
    read_out_vec3,
)
from unit_tests.test_layer7_kuo20dof import _build_kuo20_isolated


def test_B28_spatial_wrench_and_station() -> BlockReport:
    """B28: Direct spatial wrench interface and task_station_body/offset routing on 6-DOF & 20-DOF models."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B28",
        layer="osc",
        title="Spatial Wrench SE(3)* & Task Station Jacobian Routing",
        scenario="Apply commanded_force_vec at shifted skull task_station_offset (+8cm, +5cm, 0) and route commanded_moment_vec to cerv4 vs skull on 20-DOF spine.",
    )
    try:
        # B28.1: Skull task_station_offset lever-arm torque r_S x f_cmd = (+0.50, -0.80, 0.0) Nm
        reflex_off = dict(
            urgency=0.0,
            enable_vcr=False,
            enable_ccr=False,
            enable_task_controller=False,
            enable_antibuckling=False,
            enable_gto_reflex=False,
            enable_renshaw=False,
            enable_ligament_reflex=False,
            task_station_body="skull",
            commanded_force_vec=(0.0, 0.0, 10.0),
        )
        m0, c0, s0 = build_isolated_model({**reflex_off, "task_station_offset": (0.0, 0.0, 0.0)})
        t0_r = integrate_and_sample(m0, s0, t_end=0.02, dt=0.02, probe_fn=lambda t, s: {"qp3": read_out_vec3(c0, "dbg_qp_delivered_3dof", s)})
        m1, c1, s1 = build_isolated_model({**reflex_off, "task_station_offset": (0.08, 0.05, 0.0)})
        t1_r = integrate_and_sample(m1, s1, t_end=0.02, dt=0.02, probe_fn=lambda t, s: {"qp3": read_out_vec3(c1, "dbg_qp_delivered_3dof", s)})

        diff_tau = t1_r[-1]["qp3"] - t0_r[-1]["qp3"]
        exp_tau = np.array([0.50, -0.80, 0.0], dtype=float)
        rel_err = float(np.linalg.norm(diff_tau - exp_tau) / max(1e-6, np.linalg.norm(exp_tau)))
        rep.add(
            "B28.1_station_offset_lever_arm",
            "Delta(dbg_qp_delivered_3dof) == r_S x f_cmd = (+0.50, -0.80, 0.0) Nm within 8%",
            f"delta={diff_tau.round(4).tolist()}, exp={exp_tau.tolist()}, rel_err={100.0 * rel_err:.2f}%",
            rel_err < 0.08,
        )

        # B28.2: Body-station routing on Kuo 20-DOF spine ("cerv4" vs "skull") via flexion moment (-1.5 Nm)
        m0_20, _, s0_20, _ = _build_kuo20_isolated(ctrl_overrides=dict(
            reflex_off,
            task_station_body="skull",
            task_station_offset=(0.0, 0.0, 0.0),
            commanded_force_vec=(0.0, 0.0, 0.0),
            commanded_moment_vec=(0.0, 0.0, 0.0),
        ))
        p_names = ("C7_T1_pitch", "C6_C7_pitch", "C5_C6_pitch", "C4_C5_pitch", "C3_C4_pitch", "C0_C1_pitch")
        cs0_20 = m0_20.getCoordinateSet()
        mus0_20 = m0_20.getMuscles()
        non_eye0 = [mus0_20.get(i) for i in range(mus0_20.getSize()) if not mus0_20.get(i).getName().startswith(("r_", "l_"))]
        m0_20.realizePosition(s0_20)
        r0 = np.array([[float(mu.computeMomentArm(s0_20, cs0_20.get(cn))) for mu in non_eye0] for cn in p_names], dtype=float)
        fmax = np.array([float(mu.getMaxIsometricForce()) for mu in non_eye0], dtype=float)

        def probe_u(model, mus_list, cs_b, s):
            model.realizeDynamics(s)
            return {
                "u": np.array([float(mu.getControl(s)) for mu in mus_list], dtype=float),
                "p2": abs(math.degrees(float(cs_b.get("C7_T1_pitch").getAccelerationValue(s)))),
            }

        tr0_20 = integrate_and_sample(m0_20, s0_20, t_end=0.004, dt=0.004, probe_fn=lambda t, s: probe_u(m0_20, non_eye0, cs0_20, s))
        u_base = tr0_20[-1]["u"]

        def run_body_moment(body_name: str):
            ov20 = dict(
                reflex_off,
                task_station_body=body_name,
                task_station_offset=(0.0, 0.0, 0.0),
                commanded_force_vec=(0.0, 0.0, 0.0),
                commanded_moment_vec=(0.0, 0.0, -1.5),
            )
            m, _, st, _ = _build_kuo20_isolated(ctrl_overrides=ov20)
            cs_b = m.getCoordinateSet()
            mus_b = m.getMuscles()
            non_eye_b = [mus_b.get(i) for i in range(mus_b.getSize()) if not mus_b.get(i).getName().startswith(("r_", "l_"))]
            tr = integrate_and_sample(m, st, t_end=0.004, dt=0.004, probe_fn=lambda t, s: probe_u(m, non_eye_b, cs_b, s))
            dtau = r0 @ (fmax * (tr[-1]["u"] - u_base))
            tau_low_sum = float(np.sum(dtau[:5]))
            return float(dtau[5]), float(dtau[0]), tau_low_sum, float(tr[-1]["p2"])

        tau_a1_sk, tau_p2_sk, _, _ = run_body_moment("skull")
        tau_a1_c4, tau_p2_c4, tau_low_c4, p2_c4 = run_body_moment("cerv4")
        rep.add(
            "B28.2_cervical_body_station_routing",
            "cerv4 flexion routing isolates C0-C1: |tau_aux1(cerv4)| < 0.10*|tau_aux1(skull)|, |tau_low_sum(cerv4)| > 0.15 Nm, |tau_p2(cerv4)| > 0.04 Nm, |qdd_p2| > 5 deg/s^2",
            f"tau_aux1: cerv4={tau_a1_c4:+.4f} vs skull={tau_a1_sk:+.4f} Nm, tau_p2(cerv4)={tau_p2_c4:+.4f} Nm (low_sum={tau_low_c4:+.4f} Nm), qdd_p2={p2_c4:.2f} deg/s^2",
            abs(tau_a1_sk) > 0.15 and abs(tau_a1_c4) < 0.10 * abs(tau_a1_sk) and abs(tau_low_c4) > 0.15 and abs(tau_p2_c4) > 0.04 and p2_c4 > 5.0,
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


def test_B29_s2_gaze_and_rom_redistribution_ik() -> BlockReport:
    """B29: Priority-1 S^2 gaze ray control (zero sightline torsion) and 20-DOF active-set ROM redistribution IK."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B29",
        layer="osc",
        title="Priority-1 S^2 Gaze Ray (Donders') & 20-DOF ROM Redistribution",
        scenario="Command oblique (+18d az, +12d el) S^2 gaze ray verifying zero torsion along s_hat, then clamp C0-C1 to +-2 deg during a -18 deg 20-DOF sagittal flexion nod.",
    )
    try:
        # B29.1: S^2 Gaze Ray Control (+18 deg yaw, +12 deg elevation)
        az = math.radians(18.0)
        el = math.radians(12.0)
        s_des = np.array([math.cos(el) * math.cos(az), math.sin(el), -math.cos(el) * math.sin(az)], dtype=float)
        s_local = np.array([1.0, 0.0, 0.0], dtype=float)

        m, c, st = build_isolated_model(dict(
            urgency=0.65,
            enable_gaze_ray_priority=True,
            gaze_ray_local_dir=tuple(s_local),
            desired_gaze_dir=tuple(s_des),
        ))
        skull = m.getBodySet().get("skull")

        def probe_gaze(t, s):
            R_hw = skull.getTransformInGround(s).R()
            s_vec = np.array([float(R_hw.get(r, 0) * s_local[0] + R_hw.get(r, 1) * s_local[1] + R_hw.get(r, 2) * s_local[2]) for r in range(3)])
            s_vec /= max(1e-12, np.linalg.norm(s_vec))
            ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(s_vec, s_des))))))
            tau_vol = read_out_vec3(c, "dbg_vol_torque", s)
            torsion = abs(float(np.dot(s_vec, tau_vol)))
            return {"ang_deg": ang_deg, "torsion": torsion}

        tr = integrate_and_sample(m, st, t_end=1.5, dt=0.05, probe_fn=probe_gaze)
        end_err = tr[-1]["ang_deg"]
        max_tor = max(row["torsion"] for row in tr)
        rep.add(
            "B29.1_s2_gaze_donders_zero_torsion",
            "Final S^2 gaze error < 1.8 deg and max |s_hat . dbg_vol_torque| < 1e-6 Nm",
            f"gaze_err={end_err:.3f} deg, max_torsion={max_tor:.3e} Nm",
            end_err < 1.8 and max_tor < 1e-6,
        )

        # B29.2: Active-set ROM redistribution on 20-DOF spine with C0_C1_pitch clamped to +-0.035 rad (+-2.01 deg)
        def clamp_aux1(model, _ctrl):
            c_a1 = model.updCoordinateSet().get("C0_C1_pitch")
            c_a1.setRangeMin(-0.035)
            c_a1.setRangeMax(+0.035)
            c_a1.setDefaultClamped(True)
            clf = osim.CoordinateLimitForce("C0_C1_pitch", 2.0, 25.0, -2.0, 25.0, 0.25, 0.2)
            clf.setName("UT_aux1_clamp_limit")
            model.addForce(clf)

        m20, _, st20, _ = _build_kuo20_isolated(
            ctrl_overrides={"desired_rotation_vec": (0.0, 0.0, -0.314159), "urgency": 0.75},
            extra_setup_fn=clamp_aux1,
        )
        sk20 = m20.getBodySet().get("skull")
        m20.realizePosition(st20)
        R0_20 = osim.Rotation(sk20.getTransformInGround(st20).R())
        cs20 = m20.getCoordinateSet()
        lower_sag = ("C7_T1_pitch", "C6_C7_pitch", "C5_C6_pitch", "C4_C5_pitch", "C3_C4_pitch", "C2_C3_pitch")
        tr20 = integrate_and_sample(
            m20, st20, t_end=2.0, dt=0.05,
            probe_fn=lambda t, s: {
                "att0": extract_skull_zxy_deg(sk20, s, R0_20)[0],
                "aux1": math.degrees(float(cs20.get("C0_C1_pitch").getValue(s))),
                "low_sum": sum(math.degrees(float(cs20.get(cn).getValue(s))) for cn in lower_sag),
            },
        )
        fin = tr20[-1]
        rep.add(
            "B29.2_rom_redistribution_20dof",
            "|C0_C1_pitch| <= 2.3 deg, lower_sum < -13.5 deg, skull pitch in [-20.5, -15.5] deg",
            f"aux1={fin['aux1']:.2f} deg, lower_sum={fin['low_sum']:.2f} deg, skull={fin['att0']:.2f} deg",
            abs(fin["aux1"]) <= 2.3 and fin["low_sum"] < -13.5 and (-20.5 <= fin["att0"] <= -15.5),
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


def test_B30_dynamically_consistent_nullspace_and_muscle_coact() -> BlockReport:
    """B30: Khatib M_d^-1 dynamically-consistent nullspace decoupling & Priority-4 ker(J_l) co-contraction."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B30",
        layer="osc",
        title="Dynamically-Consistent Nullspace & ker(J_l) Co-Contraction",
        scenario="Compare kinematic vs Khatib M^-1 nullspace projectors during 20-DOF glide, then test Priority-4 isometric co-contraction preload.",
    )
    try:
        # B30.1: Khatib dynamic nullspace decoupling on 20-DOF glide
        def run_glide(dyn_on: bool) -> float:
            m, c, st, _ = _build_kuo20_isolated(ctrl_overrides={
                "desired_translation_vec": (0.015, 0.0, 0.0),
                "desired_rotation_vec": (0.0, 0.0, 0.0),
                "w_translation": 1.0,
                "urgency": 0.65,
                "use_dynamically_consistent_osc": dyn_on,
            })
            tr = integrate_and_sample(
                m, st, t_end=0.40, dt=0.05,
                probe_fn=lambda t, s: {"t": t, "leak": read_out_double(c, "dbg_osc_accel_leak", s)},
            )
            return max(row["leak"] for row in tr if row["t"] >= 0.05)

        leak_kin = run_glide(False)
        leak_dyn = run_glide(True)
        rep.add(
            "B30.1_khatib_nullspace_decoupling",
            "dbg_osc_accel_leak > 0.02 (kinematic) drops to < 1e-8 rad/s^2 (dynamically consistent)",
            f"kinematic={leak_kin:.4e}, dynamic={leak_dyn:.4e} rad/s^2",
            leak_kin > 0.02 and leak_dyn < 1e-8,
        )

        # B30.2: Priority-4 ker(J_l) isometric co-contraction preload
        def run_coact(preload: float):
            m, c, st = build_isolated_model({"coactivation_null_preload": preload})
            sk = m.getBodySet().get("skull")
            m.realizePosition(st)
            R0 = osim.Rotation(sk.getTransformInGround(st).R())
            mus = m.getMuscles()
            idx = [i for i in range(mus.getSize()) if not mus.get(i).getName().startswith(("r_", "l_"))]
            tr = integrate_and_sample(
                m, st, t_end=0.50, dt=0.10,
                probe_fn=lambda t, s: {
                    "att": extract_skull_zxy_deg(sk, s, R0),
                    "mean_act": float(np.mean([mus.get(i).getActivation(s) for i in idx])),
                    "err_nm": read_out_double(c, "dbg_null_coact_torque_err", s),
                },
            )
            return tr[-1]["mean_act"], tr[-1]["err_nm"], max(abs(v) for v in tr[-1]["att"])

        act0, _, att0 = run_coact(0.0)
        act1, err1, att1 = run_coact(0.22)
        d_act = act1 - act0
        rep.add(
            "B30.2_ker_Jl_isometric_coactivation",
            "Mean activation +>0.10, torque leak < 1e-6 Nm, skull drift < 0.25 deg",
            f"mean_act: {act0:.3f}->{act1:.3f} (+{d_act:.3f}), torque_leak={err1:.2e} Nm, drift={att1:.3f} deg",
            d_act > 0.10 and err1 < 1e-6 and att1 < 0.25,
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


LAYER8_TESTS = [
    test_B28_spatial_wrench_and_station,
    test_B29_s2_gaze_and_rom_redistribution_ik,
    test_B30_dynamically_consistent_nullspace_and_muscle_coact,
]
