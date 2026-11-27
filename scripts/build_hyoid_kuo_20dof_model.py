#!/usr/bin/env python3
"""Build HYOID_HeadNeckNeural_Model_Kuo20DOF.osim (20-DOF spine, 98 muscles, 67 Kuo ligaments).

Read-only inputs (NEVER modified):
  - osim_files/HYOID_HeadNeckNeural_Model_KuoLigaments.osim
  - Ligaments_model/Head_Neck_Model_OpenSim46.osim

Output:
  - osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF.osim
"""
from __future__ import annotations

import copy
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import lsq_linear

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KUO_LIG_IN = os.path.join(REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_KuoLigaments.osim")
KUO_46_IN = os.path.join(REPO_ROOT, "Ligaments_model", "Head_Neck_Model_OpenSim46.osim")
OUT_OSIM = os.path.join(REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF.osim")

AFF_DLL = os.path.join(REPO_ROOT, "proprioception_plugin", "build", "Release", "osimMillard12EqWithAff.dll")
CTRL_DLL = os.path.join(REPO_ROOT, "HeadNeckNeuralController_plugin", "build", "Release", "osimHeadNeckNeural.dll")
FIX_DLL = os.path.join(REPO_ROOT, "FixationController_plugin", "build", "Release", "osimFixationController.dll")

COMMON_BODIES = ["spine", "cerv7", "cerv6", "cerv5", "cerv4", "cerv3", "cerv2", "cerv1", "skull"]
BASE_COORDS = {"gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz"}
EYE_COORDS = {"r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc", "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc"}

RANGE_SAG = "-0.09599310885 0.13962634015"
RANGE_COR = "-0.09599310885 0.09599310885"
RANGE_AX  = "-0.07853981633 0.07853981633"


def load_opensim():
    for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "util"), os.path.join(REPO_ROOT, "scripts")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import opensim as osim
    from cmaes_worker_p22 import ensure_libraries_loaded

    osim.Logger.setLevelString("Error")
    ensure_libraries_loaded()
    return osim


def _vec3_np(v):
    return np.array([float(v.get(0)), float(v.get(1)), float(v.get(2))], dtype=float)


def _rot_np(R):
    return np.array([[float(R.get(r, c)) for c in range(3)] for r in range(3)], dtype=float)


def _set_el(parent, tag: str, text: str):
    el = parent.find(tag)
    if el is None:
        el = ET.SubElement(parent, tag)
    el.text = text
    return el


def _set_linear_fn(ta_el, coord_name: str):
    ce = ta_el.find("coordinates")
    if ce is None:
        ce = ET.SubElement(ta_el, "coordinates")
    ce.text = coord_name
    for ch in list(ta_el):
        if ch.attrib.get("name") == "function":
            ta_el.remove(ch)
    fn = ET.SubElement(ta_el, "LinearFunction", {"name": "function"})
    coeff = ET.SubElement(fn, "coefficients")
    coeff.text = "1 0"


def _set_constant_zero(ta_el):
    ce = ta_el.find("coordinates")
    if ce is None:
        ce = ET.SubElement(ta_el, "coordinates")
    ce.text = ""
    for ch in list(ta_el):
        if ch.attrib.get("name") == "function":
            ta_el.remove(ch)
    fn = ET.SubElement(ta_el, "Constant", {"name": "function"})
    val = ET.SubElement(fn, "value")
    val.text = "0"


def _get_neck_coords(model):
    skip = BASE_COORDS | EYE_COORDS
    cs = model.getCoordinateSet()
    return [cs.get(i) for i in range(cs.getSize()) if cs.get(i).getName() not in skip]


def _extract_M20_and_u_idx(model, state, coords):
    d = len(coords)
    smss = model.getMatterSubsystem()
    model.realizePosition(state)
    import opensim as osim

    M_sim = osim.Matrix()
    smss.calcM(state, M_sim)
    nu = M_sim.ncol()
    st_u = osim.State(state)
    u_idx = []
    for c in coords:
        for k in range(nu):
            uv = st_u.getU()
            for m in range(nu):
                uv[m] = 1.0 if m == k else 0.0
            st_u.setU(uv)
            model.realizeVelocity(st_u)
            if abs(float(c.getSpeedValue(st_u)) - 1.0) < 1e-6:
                u_idx.append(k)
                break
    assert len(u_idx) == d, f"Expected {d} u indices, got {len(u_idx)}"
    M20 = np.zeros((d, d), dtype=float)
    for i, ui in enumerate(u_idx):
        for j, uj in enumerate(u_idx):
            M20[i, j] = float(M_sim.get(ui, uj))
    return M20


def build_20dof_model(osim):
    # 1. Measure neutral body-frame offsets (HYOID - Kuo) for exact Rosetta-Stone muscle path registration
    m_kuo = osim.Model(KUO_46_IN)
    s_kuo = m_kuo.initSystem()
    m_kuo.realizePosition(s_kuo)

    m_hyo = osim.Model(KUO_LIG_IN)
    s_hyo = m_hyo.initSystem()
    m_hyo.realizePosition(s_hyo)

    kuo_tf = {bn: (_vec3_np(m_kuo.getBodySet().get(bn).getTransformInGround(s_kuo).p()),
                   _rot_np(m_kuo.getBodySet().get(bn).getTransformInGround(s_kuo).R()))
              for bn in COMMON_BODIES}
    hyo_tf = {bn: (_vec3_np(m_hyo.getBodySet().get(bn).getTransformInGround(s_hyo).p()),
                   _rot_np(m_hyo.getBodySet().get(bn).getTransformInGround(s_hyo).R()))
              for bn in COMMON_BODIES}

    # 2. Parse XML trees
    kuo_tree = ET.parse(KUO_46_IN)
    kuo_root = kuo_tree.getroot()
    tree = ET.parse(KUO_LIG_IN)
    root = tree.getroot()
    model_el = root.find("./Model")
    model_el.set("name", "HYOID_HeadNeckNeural_Model_Kuo20DOF")

    # 3. Remove all 18 CoordinateCouplerConstraints & 6 lumped CoordinateLimitForces
    con_objs = model_el.find("./ConstraintSet/objects")
    n_rem_con = 0
    for con in list(con_objs.findall("CoordinateCouplerConstraint")):
        con_objs.remove(con)
        n_rem_con += 1

    forces_objs = model_el.find("./ForceSet/objects")
    n_rem_lim = 0
    for lf in list(forces_objs.findall("CoordinateLimitForce")):
        forces_objs.remove(lf)
        n_rem_lim += 1

    # 4. Configure the 8 cervical CustomJoints to Kuo's exact d = 20 independent spinal DOFs
    joint_objs = model_el.find("./JointSet/objects")
    for cj in joint_objs.findall("CustomJoint"):
        jname = cj.attrib.get("name", "")
        if jname == "auxt1jnt":
            for c_el in cj.findall("./coordinates/Coordinate"):
                cn = c_el.attrib["name"]
                if cn == "pitch2":
                    _set_el(c_el, "range", RANGE_SAG)
                elif cn == "roll2":
                    _set_el(c_el, "range", RANGE_COR)
                elif cn == "yaw2":
                    _set_el(c_el, "range", RANGE_AX)
                _set_el(c_el, "default_value", "0")
                _set_el(c_el, "locked", "false")
                if c_el.find("default_speed_value") is not None:
                    c_el.find("default_speed_value").text = "0"
            for ta in cj.findall("./SpatialTransform/TransformAxis"):
                nm = ta.attrib["name"]
                if nm == "rotation1":
                    _set_linear_fn(ta, "pitch2")
                elif nm == "rotation2":
                    _set_linear_fn(ta, "roll2")
                elif nm == "rotation3":
                    _set_linear_fn(ta, "yaw2")
        elif jname in ("aux7jnt", "aux6jnt", "aux5jnt", "aux4jnt", "aux3jnt"):
            for c_el in cj.findall("./coordinates/Coordinate"):
                cn = c_el.attrib["name"]
                if cn.endswith("_r3"):
                    _set_el(c_el, "range", RANGE_SAG)
                elif cn.endswith("_r1"):
                    _set_el(c_el, "range", RANGE_COR)
                elif cn.endswith("_r2"):
                    _set_el(c_el, "range", RANGE_AX)
                _set_el(c_el, "default_value", "0")
                _set_el(c_el, "locked", "false")
                if c_el.find("default_speed_value") is not None:
                    c_el.find("default_speed_value").text = "0"
        elif jname == "aux2jnt":
            c_parent = cj.find("./coordinates")
            for c_el in list(c_parent.findall("Coordinate")):
                cn = c_el.attrib["name"]
                if cn in ("pitch1", "roll1"):
                    c_parent.remove(c_el)
                elif cn == "yaw1":
                    _set_el(c_el, "range", "-0.66322512 0.66322512")
                    _set_el(c_el, "default_value", "0")
                    _set_el(c_el, "locked", "false")
                    if c_el.find("default_speed_value") is not None:
                        c_el.find("default_speed_value").text = "0"
            for ta in cj.findall("./SpatialTransform/TransformAxis"):
                nm = ta.attrib["name"]
                if nm in ("rotation1", "rotation2"):
                    _set_constant_zero(ta)
                elif nm == "rotation3":
                    _set_linear_fn(ta, "yaw1")
        elif jname == "aux1jnt":
            c_parent = cj.find("./coordinates")
            for c_el in list(c_parent.findall("Coordinate")):
                cn = c_el.attrib["name"]
                if cn in ("aux1jnt_r1", "aux1jnt_r2"):
                    c_parent.remove(c_el)
                elif cn == "aux1jnt_r3":
                    _set_el(c_el, "range", "-0.27925268 0.41887902")
                    _set_el(c_el, "default_value", "0")
                    _set_el(c_el, "locked", "false")
                    if c_el.find("default_speed_value") is not None:
                        c_el.find("default_speed_value").text = "0"
            for ta in cj.findall("./SpatialTransform/TransformAxis"):
                nm = ta.attrib["name"]
                if nm == "rotation1":
                    _set_linear_fn(ta, "aux1jnt_r3")
                elif nm in ("rotation2", "rotation3"):
                    _set_constant_zero(ta)

    # 5. Rosetta-Stone import of Kuo's 26 segmental multifidus muscles as Millard12EqMuscleWithAfferents
    template_mus = None
    for m_el in forces_objs.findall("Millard12EqMuscleWithAfferents"):
        if not m_el.attrib["name"].startswith(("r_", "l_")):
            template_mus = m_el
            break
    assert template_mus is not None

    # Set physiological neck-wide SRS gain (0.45 gives +10.45 Nm/rad Euler margin while preserving intersegmental compliance)
    neck_k_srs = "0.45"
    for m_el in forces_objs.findall("Millard12EqMuscleWithAfferents"):
        if m_el.attrib["name"].startswith(("r_", "l_")):
            continue
        el = m_el.find("k_srs")
        if el is None:
            el = ET.SubElement(m_el, "k_srs")
        el.text = neck_k_srs

    # Remove any prior mult- muscles if re-run
    for old_m in list(forces_objs.findall("Millard12EqMuscleWithAfferents")):
        if "mult-" in old_m.attrib["name"]:
            forces_objs.remove(old_m)

    n_mult_added = 0
    for km in kuo_root.findall("./Model/ForceSet/objects/Millard2012EquilibriumMuscle"):
        mname = km.attrib["name"]
        if "mult-" not in mname:
            continue
        new_m = copy.deepcopy(template_mus)
        new_m.attrib["name"] = mname

        # Copy Kuo muscle architectural properties
        for tag in ("appliesForce", "max_isometric_force", "optimal_fiber_length", "tendon_slack_length", "pennation_angle_at_optimal"):
            src_el = km.find(tag)
            dst_el = new_m.find(tag)
            if src_el is not None and src_el.text is not None:
                if dst_el is None:
                    dst_el = ET.SubElement(new_m, tag)
                dst_el.text = src_el.text.strip()

        _set_el(new_m, "default_activation", "0.03")
        _set_el(new_m, "minimum_activation", "0.005")

        # Clone & transform GeometryPath PathPoints via exact neutral body-frame shift
        new_gp = copy.deepcopy(km.find("GeometryPath"))
        for pp in new_gp.findall(".//PathPointSet/objects/PathPoint"):
            spf = pp.findtext("socket_parent_frame", "").strip()
            bname = spf.split("/")[-1]
            pk_o, Rk_o = kuo_tf[bname]
            ph_o, Rh_o = hyo_tf[bname]
            loc_k = np.array([float(x) for x in pp.findtext("location").split()], dtype=float)
            p_g = pk_o + Rk_o @ loc_k
            loc_h = Rh_o.T @ (p_g - ph_o)
            pp.find("location").text = f"{loc_h[0]:.12g} {loc_h[1]:.12g} {loc_h[2]:.12g}"

        old_gp = new_m.find("GeometryPath")
        idx_gp = list(new_m).index(old_gp)
        new_m.remove(old_gp)
        new_m.insert(idx_gp, new_gp)

        for tag_k, tag_v in (
            ("enable_SRS", "true"),
            ("k_srs", neck_k_srs),
            ("delta_srs", "0.019"),
            ("tau_srs_reset", "0.11"),
            ("srs_thix_min", "0.12"),
            ("delta_srs_thix_break", "0.012"),
        ):
            el = new_m.find(tag_k)
            if el is None:
                el = ET.SubElement(new_m, tag_k)
            el.text = tag_v

        forces_objs.append(new_m)
        n_mult_added += 1

    # Write draft .osim to compute exact 20-DOF OpenSim static equilibrium u0 & Euler stability margin
    ET.indent(tree, space="\t", level=0)
    tree.write(OUT_OSIM, encoding="utf-8", xml_declaration=True)

    # 6. Solve exact 20-DOF static 1g equilibrium QP via OpenSim realizeAcceleration
    model = osim.Model(OUT_OSIM)
    for i in range(model.getControllerSet().getSize()):
        model.updControllerSet().get(i).set_enabled(False)
    for ec in EYE_COORDS:
        if model.getCoordinateSet().contains(ec):
            c = model.updCoordinateSet().get(ec)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)
    zero_fn = osim.Constant(0.0)
    for bc in BASE_COORDS:
        c = model.updCoordinateSet().get(bc)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(zero_fn)

    coords = _get_neck_coords(model)
    d = len(coords)
    assert d == 20, f"Expected 20 neck DOFs, got {d}"

    state = model.initSystem()
    M20 = _extract_M20_and_u_idx(model, state, coords)

    muscles = model.updMuscles()
    non_eye_idx = [i for i in range(muscles.getSize()) if not muscles.get(i).getName().startswith(("r_", "l_"))]
    # Active cervical muscles = those with nonzero moment arm on the 20 neck DOFs (excludes deepmult-T2-T1_r/l)
    active_idx = []
    inactive_idx = []
    model.realizePosition(state)
    for i in non_eye_idx:
        mus = muscles.get(i)
        if sum(abs(float(mus.computeMomentArm(state, c))) for c in coords) > 1e-6:
            active_idx.append(i)
        else:
            inactive_idx.append(i)
    n_act = len(active_idx)
    active_names = [muscles.get(i).getName() for i in active_idx]
    is_mult = np.array(["mult-" in nm for nm in active_names], dtype=bool)
    print(f"20-DOF discovery: d={d}, non_eye={len(non_eye_idx)}, active={n_act}, inactive_thoracic={[muscles.get(i).getName() for i in inactive_idx]}", flush=True)

    def eval_residual_torque(u_vec: np.ndarray) -> np.ndarray:
        st_e = osim.State(state)
        for k, mi in enumerate(active_idx):
            muscles.get(mi).setActivation(st_e, float(u_vec[k]))
        for mi in inactive_idx:
            muscles.get(mi).setActivation(st_e, 0.025)
        model.equilibrateMuscles(st_e)
        model.realizeAcceleration(st_e)
        qdd = np.array([float(c.getAccelerationValue(st_e)) for c in coords], dtype=float)
        return M20 @ qdd  # generalized acceleration * M20 = residual unbalanced torque [Nm]

    u_lo = np.full(n_act, 0.010)
    u_hi = np.full(n_act, 0.285)
    u_ref = np.where(is_mult, 0.025, 0.020)
    u_curr = u_ref.copy()
    M20_inv = np.linalg.inv(M20)
    best_u = u_curr.copy()
    best_qdd_deg = 1e12

    for it in range(8):
        r0 = eval_residual_torque(u_curr)
        qdd0 = M20_inv @ r0
        max_qdd_deg = float(np.max(np.abs(np.degrees(qdd0))))
        if max_qdd_deg < best_qdd_deg:
            best_qdd_deg = max_qdd_deg
            best_u = u_curr.copy()
        print(f"  [u0 QP iter {it}] ||M*qdd||={np.linalg.norm(r0):.5f} Nm, max |qdd|={max_qdd_deg:.3f} deg/s^2", flush=True)
        if max_qdd_deg < 0.20:
            break
        J_u = np.zeros((d, n_act), dtype=float)
        eps_u = 2e-3
        for k in range(n_act):
            up = u_curr.copy(); um = u_curr.copy()
            up[k] = min(u_hi[k], u_curr[k] + eps_u)
            um[k] = max(u_lo[k], u_curr[k] - eps_u)
            J_u[:, k] = (eval_residual_torque(up) - eval_residual_torque(um)) / (up[k] - um[k])
        w_reg = 1e-5 if it > 0 else 1e-4
        # Normalize torque rows slightly by vertebral inertia sqrt so tiny upper cervical joints reach < 1 deg/s^2
        row_scale = 1.0 / np.maximum(1e-3, np.sqrt(np.diag(M20)))
        A_aug = np.vstack([J_u * row_scale[:, None], w_reg * np.eye(n_act)])
        b_aug = np.concatenate([-r0 * row_scale, -w_reg * (u_curr - u_ref)])
        sol = lsq_linear(A_aug, b_aug, bounds=(u_lo - u_curr, u_hi - u_curr))
        u_curr = np.clip(u_curr + sol.x, u_lo, u_hi)

    r_fin = eval_residual_torque(u_curr)
    qdd_fin = np.degrees(np.linalg.solve(M20, r_fin))
    if float(np.max(np.abs(qdd_fin))) < best_qdd_deg:
        best_u = u_curr.copy()
    u_curr = best_u
    r_fin = eval_residual_torque(u_curr)
    qdd_fin = np.degrees(np.linalg.solve(M20, r_fin))
    print(f"  [u0 QP DONE] max |qdd(0)|={np.max(np.abs(qdd_fin)):.4f} deg/s^2, u0=[{u_curr.min():.4f}, {u_curr.max():.4f}]", flush=True)

    # Check instantaneous Euler buckling stability matrix K_eff = -M20 * d(qddot)/dq at u = u_curr
    def check_euler_eig(k_srs_scale: float = 1.0):
        st_base = osim.State(state)
        for k, mi in enumerate(active_idx):
            muscles.get(mi).setActivation(st_base, float(u_curr[k]))
        for mi in inactive_idx:
            muscles.get(mi).setActivation(st_base, 0.025)
        model.equilibrateMuscles(st_base)
        h_s = 1e-3
        dqdd_dq = np.zeros((d, d), dtype=float)
        st_k = osim.State(st_base)
        for j in range(d):
            coords[j].setValue(st_k, +h_s, True)
            model.realizeAcceleration(st_k)
            qp = np.array([float(coords[i].getAccelerationValue(st_k)) for i in range(d)])
            coords[j].setValue(st_k, -h_s, True)
            model.realizeAcceleration(st_k)
            qm = np.array([float(coords[i].getAccelerationValue(st_k)) for i in range(d)])
            coords[j].setValue(st_k, 0.0, True)
            dqdd_dq[:, j] = (qp - qm) / (2.0 * h_s)
        K_eff = -M20 @ dqdd_dq
        K_sym = 0.5 * (K_eff + K_eff.T)
        return float(np.linalg.eigvalsh(K_sym).min())

    eig_min = check_euler_eig()
    print(f"  [Euler Stability] lambda_min(K_disc+SRS - K_g,20) = {eig_min:+.4f} Nm/rad", flush=True)
    assert eig_min > 0.0, f"Euler buckling instability! lambda_min={eig_min}"

    # 7. Write solved u0, eps_musc_metric, and decoder_tikhonov_eps cleanly back into OUT_OSIM XML
    u0_map = {active_names[k]: float(u_curr[k]) for k in range(n_act)}
    for m_el in forces_objs.findall("Millard12EqMuscleWithAfferents"):
        nm = m_el.attrib["name"]
        if nm in u0_map:
            _set_el(m_el, "default_activation", f"{u0_map[nm]:.8f}")
        elif "mult-" in nm:
            _set_el(m_el, "default_activation", "0.02500000")

    ctrl_el = model_el.find(".//ControllerSet/objects/HeadNeckNeuralController")
    for pname, pval in (
        ("omega_task", "15.0"),
        ("zeta_task", "1.50"),
        ("c_musc_task", "2.40"),
        ("c_grav_task", "1.40"),
        ("ki_task", "2.50"),
        ("eps_musc_metric", "0.005"),
        ("decoder_tikhonov_eps", "0.0003"),
        ("use_tonic_nullspace_posture", "true"),
        ("kappa_buckle", "0.21"),
        ("beta_buckle", "0.0002"),
        ("kappa_ia_local", "0.075"),
        ("kappa_ia_synergy", "0.035"),
        ("z_ccr", "0.025"),
        ("baseline_muscle_excitations", " ".join(f"{float(v):.8f}" for v in u_curr)),
    ):
        el = ctrl_el.find(pname)
        if el is None:
            el = ET.SubElement(ctrl_el, pname)
        el.text = pval

    ctrl_xml = ET.tostring(ctrl_el, encoding="unicode")
    rpy_hits = re.findall(r"(?i)(pitch|yaw|(?<!cont)roll)", ctrl_xml)
    assert not rpy_hits, f"RPY leaked into 20-DOF controller XML: {rpy_hits}"

    ET.indent(tree, space="\t", level=0)
    tree.write(OUT_OSIM, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {OUT_OSIM} (removed {n_rem_con} couplers, {n_rem_lim} limit forces; added {n_mult_added} multifidus; Zero-RPY verified).", flush=True)


def main():
    osim = load_opensim()
    build_20dof_model(osim)


if __name__ == "__main__":
    main()
