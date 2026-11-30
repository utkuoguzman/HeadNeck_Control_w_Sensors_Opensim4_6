#!/usr/bin/env python3
"""Build HYOID_HeadNeckNeural_Model_Kuo20DOF.osim:
  - 20 independent spinal DOFs (C7_T1..C0_C1 vertebra-pair naming, clamped="true",
    physiological C0_C1_pitch ROM -11..+26 deg, 0 CoordinateCouplerConstraints)
  - 96 active cervical muscles (72 HYOID + 24 Anderson-2004 / Mortensen-2018 multifidus;
    + 12 eye muscles), with hyoid welded to cerv1, anatomical Mylohyoid_Ant /
    digastric_ant / SternoThyroid attachments, and SCM_wrap cylinder on cerv6
  - 79 Kuo DynamicLigamentForces (67 cervical ligaments + 12 AF_* disc annulus fibers)
  - 8 BushingForces with missing-axis rotational/translational support + light damping
  - Persisted <5,000 3-axis Bode VCR/CCR/anti-buckling gains (Zero-RPY verified)

Read-only inputs (NEVER modified):
  - osim_files/HYOID_HeadNeckNeural_Model_KuoLigaments.osim
  - Ligaments_model/Head_Neck_Model_OpenSim46.osim

Output:
  - osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF.osim
"""
from __future__ import annotations

import copy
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

RANGE_SAG = "-0.16580628 0.17453293"
RANGE_COR = "-0.13089969 0.13089969"
RANGE_AX = "-0.11344640 0.11344640"
RANGE_YAW1 = "-0.69813170 0.69813170"
RANGE_C0C1 = "-0.19198622 0.45378561"

HYOID_MUSCLE_BASES = {
    "Mylohyoid_Post", "Mylohyoid_Ant", "Geniohyoid", "digastric_ant",
    "Stylohyoid_Lat", "Stylohyoid_Med", "digastric_post",
    "Sterno_hyoid", "Omo_hyoid",
}
SCM_WRAP_MUSCLES = {
    "stern_mast", "stern_mast_L",
    "cleid_mast", "cleid_mast_L",
    "cleid_occ", "cleid_occ_L",
}

# Anderson, Hsu & Vasavada (2004, Spine 29:2770-2778) cadaveric multifidus PCSA x Mortensen et al. (2018) 49 N/cm^2 (1.40x)
MULTIFIDUS_LIT_SPEC = {
    "supmult-C4_5-C2":  (19.74, 0.0160, 0.22689280),
    "supmult-C5_6-C2":  (31.08, 0.0231, 0.22689280),
    "supmult-C6_7-C2":  (26.32, 0.0273, 0.22689280),
    "supmult-T1-C4":    (27.44, 0.0265, 0.22689280),
    "supmult-T1-C5":    (24.50, 0.0243, 0.22689280),
    "supmult-T2-C6":    (22.54, 0.0254, 0.22689280),
    "deepmult-C4_5-C2": (10.08, 0.0160, 0.27925268),
    "deepmult-C5_6-C3": (17.50, 0.0185, 0.27925268),
    "deepmult-C6_7-C4": (25.62, 0.0205, 0.27925268),
    "deepmult-T1-C5":   (26.95, 0.0245, 0.27925268),
    "deepmult-T1-C6":   (21.56, 0.0185, 0.27925268),
    "deepmult-T2-C7":   (23.52, 0.0200, 0.27925268),
}


def load_opensim():
    for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "util"), os.path.join(REPO_ROOT, "scripts")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import opensim as osim
    from cmaes_worker_p22 import PER_MUSCLE_72_U0, ensure_libraries_loaded

    osim.Logger.setLevelString("Error")
    ensure_libraries_loaded()
    return osim, PER_MUSCLE_72_U0


def _vec3_np(v) -> np.ndarray:
    return np.array([float(v.get(0)), float(v.get(1)), float(v.get(2))], dtype=float)


def _rot_np(R) -> np.ndarray:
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


def build_20dof_model(osim, per_muscle_72_u0: dict[str, float]):
    # 1. Measure neutral body-frame transforms in Kuo46 vs HYOID for exact AF_ disc registration
    m_kuo = osim.Model(KUO_46_IN)
    s_kuo = m_kuo.initSystem()
    m_kuo.realizePosition(s_kuo)

    m_hyo = osim.Model(KUO_LIG_IN)
    s_hyo = m_hyo.initSystem()
    m_hyo.realizePosition(s_hyo)

    kuo_tf = {
        bn: (_vec3_np(m_kuo.getBodySet().get(bn).getTransformInGround(s_kuo).p()),
             _rot_np(m_kuo.getBodySet().get(bn).getTransformInGround(s_kuo).R()))
        for bn in COMMON_BODIES
    }
    hyo_tf = {
        bn: (_vec3_np(m_hyo.getBodySet().get(bn).getTransformInGround(s_hyo).p()),
             _rot_np(m_hyo.getBodySet().get(bn).getTransformInGround(s_hyo).R()))
        for bn in COMMON_BODIES
    }

    kuo_root = ET.parse(KUO_46_IN).getroot()
    tree = ET.parse(KUO_LIG_IN)
    root = tree.getroot()
    model_el = root.find("./Model")
    model_el.set("name", "HYOID_HeadNeckNeural_Model_Kuo20DOF")

    # 2. Remove all 18 CoordinateCouplerConstraints & 6 lumped CoordinateLimitForces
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

    # Add 20 per-level facet CoordinateLimitForces (OpenSim units: deg and Nm/deg; 0.000 Nm inside bounds)
    facet_specs = []
    for cn in ("C7_T1_pitch", "C6_C7_pitch", "C5_C6_pitch", "C4_C5_pitch", "C3_C4_pitch", "C2_C3_pitch"):
        facet_specs.append((cn, -7.5, 8.0, 2.5, 2.5, 0.06, 1.5))
    for cn in ("C7_T1_roll", "C6_C7_roll", "C5_C6_roll", "C4_C5_roll", "C3_C4_roll", "C2_C3_roll"):
        facet_specs.append((cn, -5.5, 5.5, 2.5, 2.5, 0.06, 1.5))
    for cn in ("C7_T1_yaw", "C6_C7_yaw", "C5_C6_yaw", "C4_C5_yaw", "C3_C4_yaw", "C2_C3_yaw"):
        facet_specs.append((cn, -5.2, 5.2, 2.5, 2.5, 0.06, 1.2))
    facet_specs.append(("C1_C2_yaw", -38.0, 38.0, 2.0, 2.0, 0.05, 3.0))
    facet_specs.append(("C0_C1_pitch", -9.5, 24.0, 2.5, 2.5, 0.06, 2.0))
    n_lim_added = 0
    for cn, qlo_d, qhi_d, klo, khi, damp, trans in facet_specs:
        clf_el = ET.SubElement(forces_objs, "CoordinateLimitForce", {"name": f"{cn}_facet_limit"})
        _set_el(clf_el, "appliesForce", "true")
        _set_el(clf_el, "coordinate", cn)
        _set_el(clf_el, "upper_stiffness", f"{khi:.4f}")
        _set_el(clf_el, "upper_limit", f"{qhi_d:.4f}")
        _set_el(clf_el, "lower_stiffness", f"{klo:.4f}")
        _set_el(clf_el, "lower_limit", f"{qlo_d:.4f}")
        _set_el(clf_el, "damping", f"{damp:.4f}")
        _set_el(clf_el, "transition", f"{trans:.4f}")
        _set_el(clf_el, "compute_dissipation_energy", "false")
        n_lim_added += 1

    # 3. Set BushingForce stiffness ONLY on rotational axes missing from Kuo's AF_* discs (0 translational K; keep viscous damping)
    missing_axis_k_rot = {
        "Spine_C7_Bushing": "13.750000 0 0",
        "C7_C6_Bushing":    "13.750000 0 0",
        "C6_C5_Bushing":    "13.750000 0 0",
        "C5_C4_Bushing":    "0 0 0",
        "C4_C3_Bushing":    "0 0 0",
        "C3_C2_Bushing":    "0 0 0",
        "C2_C1_Bushing":    "0 0.600000 0",
        "C1_skull_Bushing": "0 0 3.900000",
    }
    n_bush_zero = 0
    for bf in forces_objs.findall("BushingForce"):
        bname = bf.attrib.get("name", "")
        _set_el(bf, "rotational_stiffness", missing_axis_k_rot[bname])
        _set_el(bf, "translational_stiffness", "0 0 0")
        n_bush_zero += 1

    for old_dl in list(forces_objs.findall("DynamicLigamentForce")):
        if old_dl.attrib.get("name", "").startswith("AF_"):
            forces_objs.remove(old_dl)

    n_af_added = 0
    for dl in kuo_root.findall("./Model/ForceSet/objects/DynamicLigamentForce"):
        nm = dl.attrib.get("name", "")
        if not nm.startswith("AF_"):
            continue
        new_dl = copy.deepcopy(dl)
        for pp in new_dl.findall("./GeometryPath/PathPointSet/objects/PathPoint"):
            bn = pp.findtext("socket_parent_frame", "").strip().split("/")[-1]
            pk, Rk = kuo_tf[bn]
            ph, Rh = hyo_tf[bn]
            p_k = np.array([float(x) for x in pp.findtext("location").split()], dtype=float)
            p_h = Rh.T @ (pk + Rk @ p_k - ph)
            pp.find("location").text = f"{p_h[0]:.8f} {p_h[1]:.8f} {p_h[2]:.8f}"
        forces_objs.append(new_dl)
        n_af_added += 1
    assert n_af_added == 12, f"Expected 12 AF_ disc fibers, got {n_af_added}"

    # 3b. Import 24 Anderson-2004 / Mortensen-2018 (1.40x) scaled segmental multifidus muscles (omitting spine->spine dead pair)
    tmpl_mus = None
    for m_el in forces_objs.findall("Millard12EqMuscleWithAfferents"):
        if m_el.attrib.get("name", "") == "semi_cerv_c3thx":
            tmpl_mus = m_el
            break
    assert tmpl_mus is not None, "Template muscle semi_cerv_c3thx not found"
    for old_m in list(forces_objs.findall("Millard12EqMuscleWithAfferents")):
        if "mult-" in old_m.attrib.get("name", ""):
            forces_objs.remove(old_m)

    mult_names_added = []
    kuo_mus_r = {
        m_el.attrib["name"][:-2]: m_el
        for m_el in kuo_root.findall("./Model/ForceSet/objects/Millard2012EquilibriumMuscle")
        if m_el.attrib.get("name", "").endswith("_r") and "mult-" in m_el.attrib.get("name", "")
    }
    for base_nm, (f_lit, lopt_lit, penn_rad) in MULTIFIDUS_LIT_SPEC.items():
        src_r = kuo_mus_r[base_nm]
        pts_h_r = []
        pts_w_r = []
        for pp in src_r.findall("./GeometryPath/PathPointSet/objects/PathPoint"):
            bn = pp.findtext("socket_parent_frame", "").strip().split("/")[-1]
            pk, Rk = kuo_tf[bn]
            ph, Rh = hyo_tf[bn]
            p_k = np.array([float(x) for x in pp.findtext("location").split()], dtype=float)
            p_w = pk + Rk @ p_k
            p_h = Rh.T @ (p_w - ph)
            pts_w_r.append(p_w)
            pts_h_r.append((pp.attrib.get("name", "P"), bn, p_h))
        L_mtu0 = float(sum(np.linalg.norm(pts_w_r[i + 1] - pts_w_r[i]) for i in range(len(pts_w_r) - 1)))
        l_opt = min(lopt_lit, 0.62 * L_mtu0)
        l_ts = max(0.002, L_mtu0 - l_opt * float(np.cos(penn_rad)))

        for side_sfx, z_sign in (("", 1.0), ("_L", -1.0)):
            mname = f"{base_nm}{side_sfx}"
            nm_el = copy.deepcopy(tmpl_mus)
            nm_el.set("name", mname)
            pp_objs = nm_el.find("./GeometryPath/PathPointSet/objects")
            for old_pp in list(pp_objs):
                pp_objs.remove(old_pp)
            for idx_p, (pname_orig, bn, p_h) in enumerate(pts_h_r):
                pp_new = ET.SubElement(pp_objs, "PathPoint", {"name": f"{mname}-P{idx_p+1}"})
                _set_el(pp_new, "socket_parent_frame", f"/bodyset/{bn}")
                _set_el(pp_new, "location", f"{p_h[0]:.8f} {p_h[1]:.8f} {z_sign * p_h[2]:.8f}")
            _set_el(nm_el, "max_isometric_force", f"{f_lit:.8f}")
            _set_el(nm_el, "optimal_fiber_length", f"{l_opt:.8f}")
            _set_el(nm_el, "tendon_slack_length", f"{l_ts:.8f}")
            _set_el(nm_el, "pennation_angle_at_optimal", f"{penn_rad:.8f}")
            _set_el(nm_el, "default_activation", "0.02500000")
            for ctag in (
                "ActiveForceLengthCurve",
                "ForceVelocityCurve",
                "FiberForceLengthCurve",
                "TendonForceLengthCurve",
            ):
                cel = nm_el.find(ctag)
                if cel is not None:
                    cel.set("name", f"{mname}_{ctag}")
            forces_objs.append(nm_el)
            mult_names_added.append(mname)

    mult_grp = model_el.find("./ForceSet/groups/ObjectGroup[@name='multifidus']/members")
    if mult_grp is not None:
        mult_grp.text = " " + " ".join(mult_names_added)
    ext_grp = model_el.find("./ForceSet/groups/ObjectGroup[@name='extension']/members")
    if ext_grp is not None:
        cur_ext = [tok for tok in (ext_grp.text or "").split() if "mult-" not in tok]
        ext_grp.text = " " + " ".join(cur_ext + mult_names_added)
    assert len(mult_names_added) == 24, f"Expected 24 multifidus muscles, got {len(mult_names_added)}"

    # 4. Configure the 8 cervical CustomJoints to d = 20 independent spinal DOFs with clean anatomical names & clamped=true
    jnt_rename = {
        "auxt1jnt": ("C7_T1_jnt", "C7_T1"),
        "aux7jnt":  ("C6_C7_jnt", "C6_C7"),
        "aux6jnt":  ("C5_C6_jnt", "C5_C6"),
        "aux5jnt":  ("C4_C5_jnt", "C4_C5"),
        "aux4jnt":  ("C3_C4_jnt", "C3_C4"),
        "aux3jnt":  ("C2_C3_jnt", "C2_C3"),
        "aux2jnt":  ("C1_C2_jnt", "C1_C2"),
        "aux1jnt":  ("C0_C1_jnt", "C0_C1"),
    }
    joint_objs = model_el.find("./JointSet/objects")
    for cj in joint_objs.findall("CustomJoint"):
        jname = cj.attrib.get("name", "")
        if jname not in jnt_rename:
            continue
        new_jname, lvl = jnt_rename[jname]
        cj.set("name", new_jname)
        if jname in ("auxt1jnt", "aux7jnt", "aux6jnt", "aux5jnt", "aux4jnt", "aux3jnt"):
            for c_el in cj.findall("./coordinates/Coordinate"):
                cn = c_el.attrib["name"]
                if cn.endswith("_r3") or cn == "pitch2":
                    c_el.set("name", f"{lvl}_pitch")
                    _set_el(c_el, "range", RANGE_SAG)
                elif cn.endswith("_r1") or cn == "roll2":
                    c_el.set("name", f"{lvl}_roll")
                    _set_el(c_el, "range", RANGE_COR)
                elif cn.endswith("_r2") or cn == "yaw2":
                    c_el.set("name", f"{lvl}_yaw")
                    _set_el(c_el, "range", RANGE_AX)
                _set_el(c_el, "clamped", "true")
                _set_el(c_el, "default_value", "0")
                _set_el(c_el, "locked", "false")
                if c_el.find("default_speed_value") is not None:
                    c_el.find("default_speed_value").text = "0"
            for ta in cj.findall("./SpatialTransform/TransformAxis"):
                nm = ta.attrib["name"]
                if nm == "rotation1":
                    _set_linear_fn(ta, f"{lvl}_pitch")
                elif nm == "rotation2":
                    _set_linear_fn(ta, f"{lvl}_roll")
                elif nm == "rotation3":
                    _set_linear_fn(ta, f"{lvl}_yaw")
        elif jname == "aux2jnt":
            c_parent = cj.find("./coordinates")
            for c_el in list(c_parent.findall("Coordinate")):
                cn = c_el.attrib["name"]
                if cn in ("pitch1", "roll1"):
                    c_parent.remove(c_el)
                elif cn == "yaw1":
                    c_el.set("name", "C1_C2_yaw")
                    _set_el(c_el, "range", RANGE_YAW1)
                    _set_el(c_el, "clamped", "true")
                    _set_el(c_el, "default_value", "0")
                    _set_el(c_el, "locked", "false")
                    if c_el.find("default_speed_value") is not None:
                        c_el.find("default_speed_value").text = "0"
            for ta in cj.findall("./SpatialTransform/TransformAxis"):
                nm = ta.attrib["name"]
                if nm in ("rotation1", "rotation2"):
                    _set_constant_zero(ta)
                elif nm == "rotation3":
                    _set_linear_fn(ta, "C1_C2_yaw")
        elif jname == "aux1jnt":
            c_parent = cj.find("./coordinates")
            for c_el in list(c_parent.findall("Coordinate")):
                cn = c_el.attrib["name"]
                if cn in ("aux1jnt_r1", "aux1jnt_r2"):
                    c_parent.remove(c_el)
                elif cn == "aux1jnt_r3":
                    c_el.set("name", "C0_C1_pitch")
                    _set_el(c_el, "range", RANGE_C0C1)
                    _set_el(c_el, "clamped", "true")
                    _set_el(c_el, "default_value", "0")
                    _set_el(c_el, "locked", "false")
                    if c_el.find("default_speed_value") is not None:
                        c_el.find("default_speed_value").text = "0"
            for ta in cj.findall("./SpatialTransform/TransformAxis"):
                nm = ta.attrib["name"]
                if nm == "rotation1":
                    _set_linear_fn(ta, "C0_C1_pitch")
                elif nm in ("rotation2", "rotation3"):
                    _set_constant_zero(ta)

    # 4b. Add anatomical hyoid Body (welded to cerv1) and connect all 20 hyoid-group muscles onto /bodyset/hyoid
    hyoid_world = np.array([0.006, 0.415, 0.0], dtype=float)
    p_c1, R_c1 = hyo_tf["cerv1"]
    hyoid_in_c1 = R_c1.T @ (hyoid_world - p_c1)

    body_objs = model_el.find("./BodySet/objects")
    for old_b in list(body_objs.findall("Body[@name='hyoid']")):
        body_objs.remove(old_b)
    hyoid_body = ET.Element("Body", {"name": "hyoid"})
    fg_h = ET.SubElement(hyoid_body, "FrameGeometry", {"name": "frame_geometry"})
    _set_el(fg_h, "socket_frame", "..")
    _set_el(fg_h, "scale_factors", "0.2 0.2 0.2")
    ag_h = ET.SubElement(hyoid_body, "attached_geometry")
    el_h = ET.SubElement(ag_h, "Ellipsoid", {"name": "hyoid_geom"})
    _set_el(el_h, "socket_frame", "..")
    _set_el(el_h, "scale_factors", "1 1 1")
    app_h = ET.SubElement(el_h, "Appearance")
    _set_el(app_h, "visible", "true")
    _set_el(app_h, "opacity", "1")
    _set_el(app_h, "color", "0.92 0.88 0.78")
    _set_el(el_h, "radii", "0.010 0.004 0.017")
    wos_h = ET.SubElement(hyoid_body, "WrapObjectSet", {"name": "wrapobjectset"})
    ET.SubElement(wos_h, "objects")
    ET.SubElement(wos_h, "groups")
    _set_el(hyoid_body, "mass", "0.005")
    _set_el(hyoid_body, "mass_center", "0 0 0")
    _set_el(hyoid_body, "inertia", "1e-6 1e-6 1e-6 0 0 0")
    body_objs.append(hyoid_body)

    for old_hj in list(joint_objs.findall("WeldJoint[@name='hyoid_jnt']")):
        joint_objs.remove(old_hj)
    hyoid_jnt = ET.Element("WeldJoint", {"name": "hyoid_jnt"})
    _set_el(hyoid_jnt, "socket_parent_frame", "cerv1_offset")
    _set_el(hyoid_jnt, "socket_child_frame", "hyoid_offset")
    fr_hj = ET.SubElement(hyoid_jnt, "frames")
    pof1 = ET.SubElement(fr_hj, "PhysicalOffsetFrame", {"name": "cerv1_offset"})
    _set_el(pof1, "socket_parent", "/bodyset/cerv1")
    _set_el(pof1, "translation", f"{hyoid_in_c1[0]:.8f} {hyoid_in_c1[1]:.8f} {hyoid_in_c1[2]:.8f}")
    _set_el(pof1, "orientation", "0 0 0")
    pof2 = ET.SubElement(fr_hj, "PhysicalOffsetFrame", {"name": "hyoid_offset"})
    _set_el(pof2, "socket_parent", "/bodyset/hyoid")
    _set_el(pof2, "translation", "0 0 0")
    _set_el(pof2, "orientation", "0 0 0")
    joint_objs.append(hyoid_jnt)

    n_hyo_reparent = 0
    for m_el in forces_objs.findall("Millard12EqMuscleWithAfferents"):
        nm = m_el.attrib.get("name", "")
        base_nm = nm[:-2] if nm.endswith("_L") else nm
        if base_nm in HYOID_MUSCLE_BASES:
            for pp in m_el.findall("./GeometryPath/PathPointSet/objects/PathPoint"):
                bn = pp.findtext("socket_parent_frame", "").strip().split("/")[-1]
                if bn in ("cerv1", "cerv3"):
                    pb, Rb = hyo_tf[bn]
                    p_loc = np.array([float(x) for x in pp.findtext("location").split()], dtype=float)
                    p_w = pb + Rb @ p_loc
                    p_hyo = p_w - hyoid_world
                    _set_el(pp, "socket_parent_frame", "/bodyset/hyoid")
                    _set_el(pp, "location", f"{p_hyo[0]:.8f} {p_hyo[1]:.8f} {p_hyo[2]:.8f}")
                    n_hyo_reparent += 1

    # Mirror-symmetrize any sub-mm original HYOID L/R attachment asymmetry on hyoid-group pairs (0.000 mm L/R symmetry)
    mus_by_name = {el.attrib.get("name", ""): el for el in forces_objs.findall("Millard12EqMuscleWithAfferents")}
    for base_nm in sorted(HYOID_MUSCLE_BASES):
        mr, ml = mus_by_name.get(base_nm), mus_by_name.get(f"{base_nm}_L")
        if mr is None or ml is None:
            continue
        ppr = mr.findall("./GeometryPath/PathPointSet/objects/PathPoint")
        ppl = ml.findall("./GeometryPath/PathPointSet/objects/PathPoint")
        for pr, pl in zip(ppr, ppl):
            lr = [float(x) for x in pr.findtext("location").split()]
            _set_el(pl, "location", f"{lr[0]:.8f} {lr[1]:.8f} {-lr[2]:.8f}")

    # Anatomical attachment & Van Eijden (1997) fiber-length fixes to prevent flexion sign inversions
    p_skl, R_skl = hyo_tf["skull"]
    p_c4, R_c4 = hyo_tf["cerv4"]
    for side_sfx, z_sgn in (("", 1.0), ("_L", -1.0)):
        ma = mus_by_name[f"Mylohyoid_Ant{side_sfx}"]
        pps_ma = ma.findall("./GeometryPath/PathPointSet/objects/PathPoint")
        loc_ma_h = R_c1.T @ (np.array([0.0050, 0.4135, z_sgn * 0.0035], dtype=float) - hyoid_world)
        _set_el(pps_ma[0], "socket_parent_frame", "/bodyset/hyoid")
        _set_el(pps_ma[0], "location", f"{loc_ma_h[0]:.8f} {loc_ma_h[1]:.8f} {loc_ma_h[2]:.8f}")
        _set_el(ma, "optimal_fiber_length", "0.02900000")
        _set_el(ma, "tendon_slack_length", "0.00320000")

        da = mus_by_name[f"digastric_ant{side_sfx}"]
        pps_da = da.findall("./GeometryPath/PathPointSet/objects/PathPoint")
        loc_da_s = R_skl.T @ (np.array([0.0310, 0.4155, z_sgn * 0.0085], dtype=float) - p_skl)
        loc_da_h = R_c1.T @ (np.array([0.0010, 0.4135, z_sgn * 0.0115], dtype=float) - hyoid_world)
        _set_el(pps_da[0], "socket_parent_frame", "/bodyset/skull")
        _set_el(pps_da[0], "location", f"{loc_da_s[0]:.8f} {loc_da_s[1]:.8f} {loc_da_s[2]:.8f}")
        _set_el(pps_da[1], "socket_parent_frame", "/bodyset/hyoid")
        _set_el(pps_da[1], "location", f"{loc_da_h[0]:.8f} {loc_da_h[1]:.8f} {loc_da_h[2]:.8f}")
        _set_el(da, "optimal_fiber_length", "0.03200000")
        _set_el(da, "tendon_slack_length", "0.00500000")

        st_el = mus_by_name[f"SternoThyroid{side_sfx}"]
        pps_st = st_el.findall("./GeometryPath/PathPointSet/objects/PathPoint")
        loc_st_c4 = R_c4.T @ (np.array([0.0001, 0.3927, z_sgn * 0.0133], dtype=float) - p_c4)
        _set_el(pps_st[0], "socket_parent_frame", "/bodyset/cerv4")
        _set_el(pps_st[0], "location", f"{loc_st_c4[0]:.8f} {loc_st_c4[1]:.8f} {loc_st_c4[2]:.8f}")
    for pr, pl in zip(
        mus_by_name["SternoThyroid"].findall("./GeometryPath/PathPointSet/objects/PathPoint"),
        mus_by_name["SternoThyroid_L"].findall("./GeometryPath/PathPointSet/objects/PathPoint"),
    ):
        lr = [float(x) for x in pr.findtext("location").split()]
        _set_el(pl, "location", f"{lr[0]:.8f} {lr[1]:.8f} {-lr[2]:.8f}")

    # 4c. Borrow Kuo WrapCylinder SCM_wrap on cerv6 & attach PathWrapSet to all 6 SCM muscles
    c6_body = body_objs.find("Body[@name='cerv6']")
    c6_wos = c6_body.find("./WrapObjectSet/objects")
    for old_w in list(c6_wos.findall("WrapCylinder[@name='SCM_wrap']")):
        c6_wos.remove(old_w)
    kuo_scm_wrap = kuo_root.find(".//Body[@name='cerv6']/WrapObjectSet/objects/WrapCylinder[@name='SCM_wrap']")
    assert kuo_scm_wrap is not None, "SCM_wrap not found in Kuo46 model"
    new_wrap = copy.deepcopy(kuo_scm_wrap)
    pk6, Rk6 = kuo_tf["cerv6"]
    ph6, Rh6 = hyo_tf["cerv6"]
    p_w_k = np.array([float(x) for x in new_wrap.findtext("translation").split()], dtype=float)
    p_w_h = Rh6.T @ (pk6 + Rk6 @ p_w_k - ph6)
    _set_el(new_wrap, "translation", f"{p_w_h[0]:.8f} {p_w_h[1]:.8f} {p_w_h[2]:.8f}")
    c6_wos.append(new_wrap)

    n_scm_wrapped = 0
    for m_el in forces_objs.findall("Millard12EqMuscleWithAfferents"):
        if m_el.attrib.get("name", "") in SCM_WRAP_MUSCLES:
            gp = m_el.find("GeometryPath")
            old_pws = gp.find("PathWrapSet")
            if old_pws is not None:
                gp.remove(old_pws)
            pws_el = ET.SubElement(gp, "PathWrapSet")
            objs_pw = ET.SubElement(pws_el, "objects")
            pw_el = ET.SubElement(objs_pw, "PathWrap", {"name": "pathwrap"})
            _set_el(pw_el, "wrap_object", "SCM_wrap")
            _set_el(pw_el, "method", "hybrid")
            _set_el(pw_el, "range", "-1 -1")
            ET.SubElement(pws_el, "groups")
            n_scm_wrapped += 1
    assert n_scm_wrapped == 6, f"Expected 6 SCM PathWraps, got {n_scm_wrapped}"

    # Write draft .osim to compute exact 20-DOF 72-muscle 1g static equilibrium u0 & Euler stability margin
    ET.indent(tree, space="\t", level=0)
    tree.write(OUT_OSIM, encoding="utf-8", xml_declaration=True)

    # 5. Solve exact 20-DOF static 1g equilibrium QP on the 72 HYOID muscles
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
    n_mus = len(non_eye_idx)
    assert n_mus == 96, f"Expected 96 cervical muscles (72 HYOID + 24 lit-scaled multifidus), got {n_mus}"
    non_eye = [muscles.get(i) for i in non_eye_idx]
    active_names = [m.getName() for m in non_eye]

    model.realizePosition(state)
    for m, nm in zip(non_eye, active_names):
        assert sum(abs(float(m.computeMomentArm(state, c))) for c in coords) > 1e-6, f"Inactive muscle {nm}"
    print(f"20-DOF HYOID-96 + 12 AF_ discovery: d={d}, active_cervical_muscles={n_mus} (72 HYOID + 24 lit-scaled mult-), bushings={n_bush_zero}", flush=True)

    def eval_qdd(u_vec: np.ndarray) -> np.ndarray:
        st_e = osim.State(state)
        for k, mus in enumerate(non_eye):
            mus.setActivation(st_e, float(u_vec[k]))
        model.equilibrateMuscles(st_e)
        model.realizeAcceleration(st_e)
        return np.array([float(c.getAccelerationValue(st_e)) for c in coords], dtype=float)

    name_to_idx = {nm: k for k, nm in enumerate(active_names)}
    sym_pairs = [(name_to_idx[nm], name_to_idx[nm + "_L"]) for nm in active_names if not nm.endswith("_L") and (nm + "_L") in name_to_idx]
    assert len(sym_pairs) == 48, f"Expected 48 bilateral muscle pairs, got {len(sym_pairs)}"

    def symmetrize_u(vec: np.ndarray) -> np.ndarray:
        out = vec.copy()
        for i_r, i_l in sym_pairs:
            avg = 0.5 * (out[i_r] + out[i_l])
            out[i_r] = avg
            out[i_l] = avg
        return out

    u_lo = np.full(n_mus, 0.010)
    u_hi = np.full(n_mus, 0.200)
    u_72 = np.array([float(per_muscle_72_u0.get(nm, 0.020)) for nm in active_names], dtype=float)
    u_curr = symmetrize_u(np.clip(u_72.copy(), u_lo, u_hi))
    best_u = u_curr.copy()
    best_mx = 1e12
    row_w = np.sqrt(np.maximum(1e-5, np.diag(M20)))

    for it in range(14):
        qdd0 = eval_qdd(u_curr)
        mx = float(np.max(np.abs(np.degrees(qdd0))))
        if mx < best_mx:
            best_mx = mx
            best_u = u_curr.copy()
        print(f"  [u0 QP iter {it}] max |qdd|={mx:.4f} deg/s^2, mean(u)={u_curr.mean():.4f}", flush=True)
        if mx < 0.25 and u_curr.mean() < 0.075:
            break
        J_q = np.zeros((d, n_mus), dtype=float)
        eps_u = 1e-3 if mx < 25.0 else 2e-3
        for k in range(n_mus):
            up = u_curr.copy()
            um = u_curr.copy()
            up[k] = min(u_hi[k], u_curr[k] + eps_u)
            um[k] = max(u_lo[k], u_curr[k] - eps_u)
            J_q[:, k] = (eval_qdd(up) - eval_qdd(um)) / (up[k] - um[k])
        w_reg = 0.035 if it >= 4 else (0.08 if it >= 2 else 0.15)
        u_ref = np.full(n_mus, 0.020)
        A_aug = np.vstack([row_w[:, None] * J_q, w_reg * np.eye(n_mus)])
        b_aug = np.concatenate([-(row_w * qdd0), -w_reg * (u_curr - u_ref)])
        sol = lsq_linear(A_aug, b_aug, bounds=(u_lo - u_curr, u_hi - u_curr))
        step_taken = False
        cur_cost = float(np.sum((row_w * qdd0) ** 2))
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03, 0.01):
            u_try = symmetrize_u(np.clip(u_curr + alpha * sol.x, u_lo, u_hi))
            q_try = eval_qdd(u_try)
            mx_try = float(np.max(np.abs(np.degrees(q_try))))
            if mx_try < mx or (mx < 3.5 and mx_try < 4.5 and u_try.mean() < u_curr.mean()):
                u_curr = u_try
                step_taken = True
                break
        if not step_taken:
            break

    best_u = symmetrize_u(best_u)
    qdd_fin = eval_qdd(best_u)
    best_mx = float(np.max(np.abs(np.degrees(qdd_fin))))
    print(
        f"  [u0 QP DONE] max |qdd(0)|={best_mx:.4f} deg/s^2, u0=[{best_u.min():.4f}, {best_u.max():.4f}], mean={best_u.mean():.4f} (48 sym pairs)",
        flush=True,
    )
    assert best_mx < 5.0, f"20-DOF 96-muscle equilibrium residual too high: {best_mx:.4f} deg/s^2"

    # 6. Check exact 20x20 Euler buckling stability matrix K_eff = -M20 * d(qddot)/dq at u = best_u
    st_base = osim.State(state)
    for k, mus in enumerate(non_eye):
        mus.setActivation(st_base, float(best_u[k]))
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
    eig_min = float(np.linalg.eigvalsh(0.5 * (K_eff + K_eff.T)).min())
    print(f"  [Euler Stability] lambda_min(K_af+lig+SRS - K_g,20) = {eig_min:+.4f} Nm/rad", flush=True)
    assert eig_min > 0.0, f"Euler buckling instability! lambda_min={eig_min}"

    # 7. Write solved u0, voluntary/nullspace settings, and winning <5,000 3-axis Bode VCR/CCR scalars
    u0_map = {active_names[k]: float(best_u[k]) for k in range(n_mus)}
    for m_el in forces_objs.findall("Millard12EqMuscleWithAfferents"):
        nm = m_el.attrib["name"]
        if nm in u0_map:
            _set_el(m_el, "default_activation", f"{u0_map[nm]:.8f}")

    ctrl_el = model_el.find(".//ControllerSet/objects/HeadNeckNeuralController")
    for pname, pval in (
        ("k_iso_task", "6.0"),
        ("omega_task", "4.0"),
        ("zeta_task", "0.85"),
        ("c_musc_task", "0.0"),
        ("c_grav_task", "0.20"),
        ("c_disc_task", "0.50"),
        ("ki_task", "1.80"),
        ("fc_voluntary", "3.5"),
        ("beta_buckle_vol", "0.004"),
        ("omega_shift", "0.45"),
        ("zeta_shift", "0.15"),
        ("ki_shift", "0.15"),
        ("c_ff_shift", "2.90"),
        ("use_tonic_nullspace_posture", "true"),
        ("use_dynamically_consistent_osc", "false"),
        ("eps_musc_metric", "0.005"),
        # Winning unified <5,000 3-axis Bode + B27.1 (>30%) gains (M0_kx105_ki00_oto185, kappa_buckle=10.5)
        ("omega_ton", "0.0"),
        ("alpha_grav_ton", "0.15936213442249036"),
        ("gamma_musc_ton", "-4.076746792095579"),
        ("c_disc_ton", "11.308647489866988"),
        ("p_ton", "9.0"),
        ("ki_grav_ton", "4.282777844962168"),
        ("c_musc_ki_ton", "-6.989464404751669"),
        ("tau_ton_int", "4.0"),
        ("c_ton_schur", "0.18"),
        ("tau_ton_schur", "1.3"),
        ("beta_ton_schur", "0.068"),
        ("c_oto_schur", "18.5"),
        ("tau_oto_schur", "1.55"),
        ("omega_sc", "2.0"),
        ("c_grav_sc", "-0.19387362812092576"),
        ("beta_musc_sc", "0.41576452990005847"),
        ("c_disc_sc", "-0.03654158130735978"),
        ("z_sc", "0.0019"),
        ("p_sc", "1.3"),
        ("c_omega_p_sc", "0.3141602137741242"),
        ("c_musc_p_sc", "-0.4660198118934342"),
        ("c_inert_sc", "0.43"),
        ("alpha_inert_phas", "-1.600884619532728"),
        ("gamma_musc_phas", "9.603337702935194"),
        ("c_disc_phas", "-10.670301707497703"),
        ("z_phas", "0.002"),
        ("p_phas", "1.53"),
        ("c_disc_ccr", "0.24316829884094154"),
        ("gamma_musc_ccr", "-0.08115293840479558"),
        ("c_grav_ccr", "-0.0019199841677343314"),
        ("kappa_obliq_ccr", "2.2"),
        ("beta_obliq_ccr", "0.014"),
        ("c_schur_obliq_ccr", "1.1"),
        ("z_ccr", "0.004"),
        ("p_ccr", "85.0"),
        ("kappa_ia_local", "0.006"),
        ("kappa_ia_synergy", "0.0015"),
        ("kappa_buckle", "10.5"),
        ("beta_buckle", "0.008"),
        ("decoder_tikhonov_eps", "0.0028"),
        ("tau_lead_pole", "0.035"),
        ("k_act_feedback", "0.08"),
        ("baseline_muscle_excitations", " ".join(f"{float(v):.8f}" for v in best_u)),
    ):
        _set_el(ctrl_el, pname, pval)

    ctrl_xml = ET.tostring(ctrl_el, encoding="unicode")
    rpy_hits = re.findall(r"(?i)(pitch|yaw|(?<!cont)roll)", ctrl_xml)
    assert not rpy_hits, f"RPY leaked into 20-DOF controller XML: {rpy_hits}"

    ET.indent(tree, space="\t", level=0)
    tree.write(OUT_OSIM, encoding="utf-8", xml_declaration=True)
    print(
        f"Wrote {OUT_OSIM} (removed {n_rem_con} couplers, {n_rem_lim} old limits; added {n_lim_added} facet CoordinateLimitForces, {n_af_added} AF_ discs; {n_bush_zero} missing-axis bushings; 96 muscles & Zero-RPY verified).",
        flush=True,
    )


def main():
    osim, per_muscle_72_u0 = load_opensim()
    build_20dof_model(osim, per_muscle_72_u0)


if __name__ == "__main__":
    main()
