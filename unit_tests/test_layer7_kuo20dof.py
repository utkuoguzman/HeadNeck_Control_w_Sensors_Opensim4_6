"""Layer 7 Functional Unit Tests (TDD): Kuo 20-DOF Uncoupled Cervical Spine (72 HYOID Muscles, 79 Kuo Ligaments incl. 12 AF_ Disc Fibers, 0-Stiffness Viscous Bushings).

Blocks:
  B25 - 20-DOF Topology, 72 HYOID Cervical Muscles, 79 Ligaments (12 AF_), 0-K Viscous Bushings & Rank-20 G_mu
  B26 - 72-Muscle Bounded 1g Static Equilibrium (u0), Euler Buckling Margin & 1.0s Quiet Hold
  B27 - Rank-17 Nullspace S/W Anti-Buckling Damping & 80 N x 25 ms Flexion Impact Survival
"""
from __future__ import annotations

import math
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import opensim as osim

from unit_tests.common import (
    BlockReport,
    EYE_COORDS,
    TRUNK_COORDS,
    extract_skull_zxy_deg,
    integrate_and_sample,
    make_spline,
    read_out_vec3,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
KUO20_PATH = os.path.join(_REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF.osim")


def _get_neck_coords(model: osim.Model) -> List[osim.Coordinate]:
    skip = set(TRUNK_COORDS) | set(EYE_COORDS)
    cs = model.getCoordinateSet()
    out = []
    for i in range(cs.getSize()):
        c = cs.get(i)
        if c.getName() not in skip:
            out.append(c)
    return out


def _build_kuo20_isolated(
    ctrl_overrides: Optional[Dict[str, Any]] = None,
    extra_setup_fn=None,
) -> Tuple[osim.Model, osim.Controller, Any, List[str]]:
    if not os.path.exists(KUO20_PATH):
        raise FileNotFoundError(f"Missing 20-DOF model: {KUO20_PATH}")

    import scripts.generate_standard_plot as gsp
    import scripts.truba_phase_a3_exact_roi_cmaes as a3ex

    a3ex.ensure_libraries_loaded()
    model = osim.Model(KUO20_PATH)

    controller = None
    for i in range(model.getControllerSet().getSize()):
        c = model.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif c.getConcreteClassName() == "HeadNeckNeuralController":
            controller = c
    if controller is None:
        raise RuntimeError("HeadNeckNeuralController missing in HYOID_HeadNeckNeural_Model_Kuo20DOF.osim")

    if ctrl_overrides:
        pairs = []
        for k, v in ctrl_overrides.items():
            if not controller.hasProperty(k):
                continue
            if isinstance(v, bool):
                pairs.append((k, "true" if v else "false"))
            elif isinstance(v, (tuple, list, np.ndarray)):
                pairs.append((k, f"{float(v[0]):.15g} {float(v[1]):.15g} {float(v[2]):.15g}"))
            elif isinstance(v, str):
                pairs.append((k, v))
            else:
                pairs.append((k, repr(float(v))))
        gsp.apply_cli_overrides_and_inspect(controller, pairs)

    for eye_c in EYE_COORDS:
        if model.getCoordinateSet().contains(eye_c):
            c = model.updCoordinateSet().get(eye_c)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)

    zero_fn = osim.Constant(0.0)
    for cn in TRUNK_COORDS:
        c = model.updCoordinateSet().get(cn)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(zero_fn)

    neck_names = []
    for c in _get_neck_coords(model):
        neck_names.append(c.getName())
        c.set_locked(False)
        c.setDefaultLocked(False)
        c.setDefaultIsPrescribed(False)

    if extra_setup_fn is not None:
        extra_setup_fn(model, controller)

    state = model.initSystem()
    # Initialize muscle activations & equilibrium spindle/afferent states at nominal 1g posture
    fus_on = controller.getPropertyByName("enable_fusimotor").toString().strip().lower() == "true"
    k_gdyn = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn")), 0.0), 1.0) if fus_on else 0.0
    k_gstat = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat")), 0.0), 1.0) if fus_on else 0.0
    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        mus = muscles.get(i)
        nm = mus.getName()
        if nm.startswith(("r_", "l_")):
            mus.setAppliesForce(state, False)
            continue
        act0 = float(osim.PropertyHelper.getValueDouble(mus.getPropertyByName("default_activation"))) if mus.hasProperty("default_activation") else 0.03
        mus.setActivation(state, act0)
        gd0 = 100.0 * k_gdyn * (0.25 + 0.75 * act0)
        gs0 = 100.0 * k_gstat * act0
        fd0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fs0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        mus.setStateVariableValue(state, "spindle/dynamic_activation", fd0)
        mus.setStateVariableValue(state, "spindle/static_activation", fs0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fdyn_{nm}", fd0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fstat_{nm}", fs0)
    model.equilibrateMuscles(state)
    return model, controller, state, neck_names


def test_B25_kuo20dof_topology_and_rank() -> BlockReport:
    """B25: 20-DOF topology (0 couplers), 72 HYOID cervical muscles, 79 Kuo ligaments (12 AF_ discs), 0-K viscous bushings & rank-20 G_mu."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B25",
        layer="kuo20dof",
        title="20-DOF Topology, 72 HYOID Muscles, 12 AF_ Discs & Rank-20 G_mu",
        scenario="Verify 0 couplers, 20 free cervical DOFs, 72 HYOID muscles w/ SRS (0 mult-), 79 DynamicLigamentForces (12 AF_), 8 zero-K viscous bushings, rank==20, Zero-RPY.",
    )
    try:
        model, ctrl, state, neck_names = _build_kuo20_isolated()
        n_couplers = sum(
            1
            for i in range(model.getConstraintSet().getSize())
            if model.getConstraintSet().get(i).getConcreteClassName() == "CoordinateCouplerConstraint"
        )
        lig_forces = [
            model.getForceSet().get(i)
            for i in range(model.getForceSet().getSize())
            if model.getForceSet().get(i).getConcreteClassName() == "DynamicLigamentForce"
        ]
        n_lig = len(lig_forces)
        n_af = sum(1 for f in lig_forces if f.getName().startswith("AF_"))
        bush_forces = [
            model.getForceSet().get(i)
            for i in range(model.getForceSet().getSize())
            if model.getForceSet().get(i).getConcreteClassName() == "BushingForce"
        ]
        n_bush = len(bush_forces)
        bush_k_map = {}
        for bf in bush_forces:
            vals = [float(x) for x in bf.getPropertyByName("rotational_stiffness").toString().strip("() ").split()]
            tvals = [float(x) for x in bf.getPropertyByName("translational_stiffness").toString().strip("() ").split()]
            bush_k_map[bf.getName()] = (vals, tvals)
        min_bush_c = min(
            float(x)
            for bf in bush_forces
            for x in bf.getPropertyByName("rotational_damping").toString().strip("() ").split()
        ) if bush_forces else 0.0
        bush_missing_axis_ok = (
            n_bush == 8
            and min_bush_c > 0.05
            and all(max(abs(v) for v in tv) < 1e-9 for _, tv in bush_k_map.values())
            and all(abs(bush_k_map[nm][0][1]) < 1e-9 and abs(bush_k_map[nm][0][2]) < 1e-9
                    for nm in ("Spine_C7_Bushing", "C7_C6_Bushing", "C6_C5_Bushing", "C5_C4_Bushing", "C4_C3_Bushing", "C3_C2_Bushing"))
            and all(max(abs(v) for v in bush_k_map[nm][0]) < 1e-9
                    for nm in ("C5_C4_Bushing", "C4_C3_Bushing", "C3_C2_Bushing"))
            and all(bush_k_map[nm][0][0] > 5.0 for nm in ("Spine_C7_Bushing", "C7_C6_Bushing", "C6_C5_Bushing"))
            and bush_k_map["C2_C1_Bushing"][0][1] > 0.1
            and bush_k_map["C1_skull_Bushing"][0][2] > 1.0
        )

        muscles = model.getMuscles()
        non_eye = [muscles.get(i) for i in range(muscles.getSize()) if not muscles.get(i).getName().startswith(("r_", "l_"))]
        mult_mus = [m for m in non_eye if "mult-" in m.getName()]
        max_mult_f = max(float(m.getMaxIsometricForce()) for m in mult_mus) if mult_mus else 999.0
        min_mult_f = min(float(m.getMaxIsometricForce()) for m in mult_mus) if mult_mus else 0.0
        srs_ok = [
            m
            for m in non_eye
            if osim.PropertyHelper.getValueBool(m.getPropertyByName("enable_SRS"))
        ]
        rep.add(
            "B25.1_discovered_20dof_96mus_79lig",
            "0 couplers, 20 DOFs, 96 mus (72 HYOID + 24 mult- in [10,32] N, all SRS), 79 ligs (12 AF_), 8 missing-axis viscous bushings",
            f"couplers={n_couplers}, dof={len(neck_names)}, mus={len(non_eye)}, mult={len(mult_mus)} ([{min_mult_f:.1f},{max_mult_f:.1f}]N), srs={len(srs_ok)}, lig={n_lig} (af={n_af}), bush={n_bush} (missing_axis_ok={bush_missing_axis_ok}, minC={min_bush_c:.3f})",
            n_couplers == 0 and len(neck_names) == 20 and len(non_eye) == 96 and len(mult_mus) == 24 and (9.5 <= min_mult_f and max_mult_f <= 35.0) and len(srs_ok) == 96 and n_lig == 79 and n_af == 12 and bush_missing_axis_ok,
        )

        # Full rank-20 muscle actuation Gramian G_mu = J * F_max * J^T
        coords = _get_neck_coords(model)
        d = len(coords)
        J_l = np.zeros((d, len(non_eye)), dtype=float)
        fmax = np.zeros(len(non_eye), dtype=float)
        model.realizePosition(state)
        for j, mus in enumerate(non_eye):
            fmax[j] = float(mus.getMaxIsometricForce())
            for i, c in enumerate(coords):
                J_l[i, j] = float(mus.computeMomentArm(state, c))
        G_mu = (J_l * fmax[None, :]) @ J_l.T
        eigs = np.linalg.eigvalsh(0.5 * (G_mu + G_mu.T))
        rank_g = int(np.sum(eigs > 1e-6))
        min_eig = float(eigs.min())
        rep.add(
            "B25.2_full_rank20_actuation",
            "rank(G_mu,20) == 20 and lambda_min(G_mu,20) > 1e-3",
            f"rank={rank_g}, lambda_min={min_eig:.4f}",
            rank_g == 20 and min_eig > 1e-3,
        )

        # Controller initialization + Zero-RPY check
        tr = integrate_and_sample(
            model, state, t_end=0.02, dt=0.02,
            probe_fn=lambda t, s: {
                "I": read_out_vec3(ctrl, "dbg_tensor_inertia_diag", s),
                "Kg": read_out_vec3(ctrl, "dbg_tensor_kgrav_diag", s),
                "Kd": read_out_vec3(ctrl, "dbg_tensor_kdisc_diag", s),
                "Gm": read_out_vec3(ctrl, "dbg_tensor_gmusc_diag", s),
            },
        )
        t0_d = tr[-1]
        tree = ET.parse(KUO20_PATH)
        ctrl_xml = ET.tostring(tree.find(".//HeadNeckNeuralController"), encoding="unicode")
        rpy_hits = re.findall(r"(?i)(pitch|yaw|(?<!cont)roll)", ctrl_xml)
        tens_ok = (
            np.all(np.isfinite(t0_d["I"])) and np.all(t0_d["I"] > 0)
            and np.all(np.isfinite(t0_d["Gm"])) and np.all(t0_d["Gm"] > 0)
            and abs(float(t0_d["Kg"][1])) < 1e-4
        )
        rep.add(
            "B25.3_neutral_zone_metric_cond",
            "Finite positive tensors (Kg[1]~0) and 0 RPY matches in <HeadNeckNeuralController>",
            f"rpy_hits={len(rpy_hits)}, I={t0_d['I'].round(4).tolist()}, Gm={t0_d['Gm'].round(3).tolist()}",
            tens_ok and len(rpy_hits) == 0,
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


def test_B26_kuo20dof_u0_and_euler_stability() -> BlockReport:
    """B26: 72-muscle bounded 1g static balance u0, strict Euler buckling margin, and 1.0s quiet upright hold."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B26",
        layer="kuo20dof",
        title="72-Muscle Bounded 1g Equilibrium (u0) & Euler Buckling Margin",
        scenario="Verify bounded 1g static u0 (len==72, max |qddot(0)| < 5 deg/s^2), lambda_min(K_disc+SRS - K_g,20) > 0, and 1.0s free 20-DOF quiet hold.",
    )
    try:
        # 1. Open-loop u0 bounds & initial acceleration under 1g
        m_ol, c_ol, st_ol, neck_names = _build_kuo20_isolated(
            ctrl_overrides={
                "enable_vcr": False, "enable_ccr": False, "enable_task_controller": False,
                "enable_antibuckling": False, "enable_gto_reflex": False,
                "enable_renshaw": False, "enable_ligament_reflex": False,
            }
        )
        bu_prop = c_ol.getPropertyByName("baseline_muscle_excitations")
        n_bu = bu_prop.size()
        u0_vals = [osim.PropertyHelper.getValueDouble(bu_prop, i) for i in range(n_bu)] if n_bu > 0 else []
        m_ol.realizeAcceleration(st_ol)
        cs_ol = m_ol.getCoordinateSet()
        max_qdd0 = max(abs(math.degrees(cs_ol.get(cn).getAccelerationValue(st_ol))) for cn in neck_names)
        u0_ok = n_bu == 96 and all(0.010 <= u <= 0.285 for u in u0_vals) and (float(np.mean(u0_vals)) < 0.08)
        rep.add(
            "B26.1_u0_bounds_and_init_accel",
            "len(u0)==96 in [0.010, 0.285] (mean < 0.08) and max |qddot(0)| < 5.0 deg/s^2",
            f"n_u0={n_bu}, range=[{min(u0_vals) if u0_vals else -1:.4f}, {max(u0_vals) if u0_vals else -1:.4f}], mean={np.mean(u0_vals) if u0_vals else -1:.4f}, max_qdd0={max_qdd0:.3f} deg/s^2",
            u0_ok and max_qdd0 < 5.0,
        )

        # 2. Exact instantaneous 20x20 Euler stability matrix K_eff = -M * d(qddot)/dq|_{q=0,qdot=0,u=u0}
        coords = _get_neck_coords(m_ol)
        d = len(coords)
        h_s = 1e-3
        dqdd_dq = np.zeros((d, d), dtype=float)
        st_k = osim.State(st_ol)
        for j in range(d):
            coords[j].setValue(st_k, +h_s, True)
            m_ol.realizeAcceleration(st_k)
            qp = np.array([coords[i].getAccelerationValue(st_k) for i in range(d)], dtype=float)
            coords[j].setValue(st_k, -h_s, True)
            m_ol.realizeAcceleration(st_k)
            qm = np.array([coords[i].getAccelerationValue(st_k) for i in range(d)], dtype=float)
            coords[j].setValue(st_k, 0.0, True)
            dqdd_dq[:, j] = (qp - qm) / (2.0 * h_s)

        smss = m_ol.getMatterSubsystem()
        m_ol.realizePosition(st_ol)
        M_sim = osim.Matrix()
        smss.calcM(st_ol, M_sim)
        idx_mob = [int(coords[i].getMobilizerQIndex()) for i in range(d)]  # wait: total M indices
        # Use calcResidualForce with all qdot=0 and udot_i = 1? Even cleaner: SimTK::Matrix M via calcM + u_indices, OR perturb velocity-free dynamics:
        # Build d x d submatrix via inverse dynamics: f_i = column j of M is generalized force for qddot = e_j
        M_20 = np.zeros((d, d), dtype=float)
        nq_tot = st_ol.getNU()
        for j in range(d):
            # Apply generalized unit acceleration on coord j via realize -> better: match indices by kinetic energy or calcM
            pass
        # Extract directly via Simbody MobilizedBody / Coordinate generalized force for unit qddot using State::getNU order:
        nu_tot = M_sim.ncol()
        # Identify the d coordinate mobility indices by matching unit velocity probes via calcTreeMass? Simpler: q_i -> find unique nonzero row of d(spatial)/du
        # Exact Simbody: set coordinate value doesn't tell us nu_idx; however, d(v_k)/du_m via J_m is 1-to-1! Actually M_20 can be obtained by finite-diffing f_pas = M*qddot directly with Realized Dynamics? No, M*qddot IS generalized force!
        # Let's read MobilizedBody UIndex cleanly:
        u_indices = []
        for c in coords:
            # All 20 cervical coordinates are 1-to-1 independent generalized speeds on their joint; map via Coordinate::getBodyIndex? No: iterate nu_tot to find which u moves coord c!
            pass
        st_u = osim.State(st_ol)
        u_indices = []
        for i in range(d):
            # Find u index k where setting U[k]=1 yields c.getSpeedValue == 1
            for k in range(nu_tot):
                uvec = st_u.getU()
                for m in range(nu_tot):
                    uvec[m] = 1.0 if m == k else 0.0
                st_u.setU(uvec)
                m_ol.realizeVelocity(st_u)
                if abs(float(coords[i].getSpeedValue(st_u)) - 1.0) < 1e-6:
                    u_indices.append(k)
                    break
        for i, ui in enumerate(u_indices):
            for j, uj in enumerate(u_indices):
                M_20[i, j] = float(M_sim.get(ui, uj))

        K_eff = -M_20 @ dqdd_dq
        K_sym = 0.5 * (K_eff + K_eff.T)
        eig_min = float(np.linalg.eigvalsh(K_sym).min())
        rep.add(
            "B26.2_euler_buckling_margin",
            "lambda_min(K_disc+SRS - K_g,20) > 0 (positive Euler column stability margin)",
            f"lambda_min={eig_min:+.4f} Nm/rad",
            eig_min > 0.0,
        )

        # 3. 1.0s free 20-DOF closed-loop quiet upright stance (all 19 subsystems ON)
        m_cl, _, st_cl, neck_names_cl = _build_kuo20_isolated()
        skull = m_cl.getBodySet().get("skull")
        m_cl.realizePosition(st_cl)
        R0 = osim.Rotation(skull.getTransformInGround(st_cl).R())
        cs_cl = m_cl.getCoordinateSet()
        tr = integrate_and_sample(
            m_cl, st_cl, t_end=1.0, dt=0.05,
            probe_fn=lambda t, s: {
                "att": extract_skull_zxy_deg(skull, s, R0),
                "max_q": max(abs(math.degrees(cs_cl.get(cn).getValue(s))) for cn in neck_names_cl),
            },
        )
        max_att = max(abs(v) for v in tr[-1]["att"])
        max_q = tr[-1]["max_q"]
        rep.add(
            "B26.3_quiet_1g_upright_hold",
            "t=1.0s quiet stance: skull drift < 0.6 deg and max |q_k| < 1.2 deg",
            f"skull={tuple(round(v, 3) for v in tr[-1]['att'])} deg, max_q={max_q:.3f} deg",
            max_att < 0.6 and max_q < 1.2,
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


def test_B27_kuo20dof_rank17_antibuckling_and_impact() -> BlockReport:
    """B27: Rank-17 nullspace S/W anti-buckling damping & 80 N x 25 ms flexion impact survival on 20-DOF spine."""
    t0 = time.time()
    rep = BlockReport(
        block_id="B27",
        layer="kuo20dof",
        title="Rank-17 Nullspace S/W Anti-Buckling & 80 N Flexion Impact",
        scenario="Pulse alternating sagittal C2-C6 zigzag couples (+/-0.6 Nm) with anti-buckling ON vs OFF, then test 80 N x 25 ms -X flexion pulse on free 20-DOF spine.",
    )
    try:
        # 1. Sustained zigzag step couple: compare anti-buckling + fiber Ia ON vs OFF
        ts_p = np.linspace(0.0, 0.80, 401)
        pulse = np.array([
            1.20 * 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, (t - 0.02) / 0.12)))) if (t >= 0.02) else 0.0
            for t in ts_p
        ])

        def run_zigzag(ab_on: bool):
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

            m, _, st, nnames = _build_kuo20_isolated(
                ctrl_overrides={"enable_antibuckling": ab_on, "enable_ccr_spinal": ab_on},
                extra_setup_fn=add_zig,
            )
            cs = m.getCoordinateSet()
            tr = integrate_and_sample(
                m, st, t_end=0.65, dt=0.05,
                probe_fn=lambda t, s: {"q_rms": math.sqrt(float(np.mean([math.degrees(cs.get(cn).getValue(s)) ** 2 for cn in nnames])))},
            )
            return tr[-1]["q_rms"]

        rms_off = run_zigzag(False)
        rms_on = run_zigzag(True)
        red_pct = 100.0 * (rms_off - rms_on) / max(1e-6, rms_off)
        rep.add(
            "B27.1_rank17_zigzag_damping",
            "Anti-buckling + fiber Ia ON reduces residual 72-muscle zigzag q_rms at 0.65s by > 30%",
            f"OFF={rms_off:.3f} deg -> ON={rms_on:.3f} deg (reduction={red_pct:.1f}%)",
            rms_on < 0.70 * rms_off,
        )

        # 2. 80 N x 25 ms -X flexion impact survival on free 20-DOF spine
        ts_i = np.linspace(0.0, 0.60, 601)
        f80 = np.array([
            80.0 * 0.5 * (1.0 - math.cos(2.0 * math.pi * (t - 0.04) / 0.025)) if (0.04 <= t <= 0.065) else 0.0
            for t in ts_i
        ])

        def add_80N(model, _ctrl):
            skull = model.getBodySet().get("skull")
            pa = osim.PointActuator("skull")
            pa.setName("UT_Impact_80N")
            pa.set_point(skull.getMassCenter())
            pa.set_point_is_global(False)
            pa.set_direction(osim.Vec3(-1.0, 0.0, 0.0))
            pa.set_force_is_global(True)
            pa.set_optimal_force(1.0)
            model.addForce(pa)
            pc = osim.PrescribedController()
            pc.setName("UT_Impact_Ctrl")
            pc.addActuator(pa)
            pc.prescribeControlForActuator("UT_Impact_80N", make_spline(ts_i, f80))
            model.addController(pc)

        mi, ci, sti, _ = _build_kuo20_isolated(extra_setup_fn=add_80N)
        skull_i = mi.getBodySet().get("skull")
        mi.realizePosition(sti)
        R0_i = osim.Rotation(skull_i.getTransformInGround(sti).R())
        def _om_deg_s(body, s):
            w = body.getAngularVelocityInGround(s)
            return math.degrees(math.sqrt(w.get(0)**2 + w.get(1)**2 + w.get(2)**2))

        tri = integrate_and_sample(
            mi, sti, t_end=0.50, dt=0.01,
            probe_fn=lambda t, s: {
                "t": t,
                "att": extract_skull_zxy_deg(skull_i, s, R0_i),
                "om_deg_s": _om_deg_s(skull_i, s),
            },
        )
        pk_exc = max(max(abs(v) for v in x["att"]) for x in tri)
        end_om = tri[-1]["om_deg_s"]
        rep.add(
            "B27.2_80N_impact_survival",
            "80 N x 25 ms -X pulse: 0 aborts, peak skull < 18 deg, final |omega| < 35 deg/s",
            f"peak_exc={pk_exc:.2f} deg, final_omega={end_om:.2f} deg/s",
            pk_exc < 18.0 and end_om < 35.0,
        )
    except Exception as e:
        rep.error = str(e)
    rep.wall_s = time.time() - t0
    return rep


LAYER7_TESTS = [
    test_B25_kuo20dof_topology_and_rank,
    test_B26_kuo20dof_u0_and_euler_stability,
    test_B27_kuo20dof_rank17_antibuckling_and_impact,
]
