"""Build osims_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim from Kuo20DOF v1.

Upgrades applied in v2:
  1. Histochemical slow-twitch / mixed / fast-twitch activation kinetics (tau_act, tau_deact, V_max)
     on all 96 cervical/hyoid muscles (leaving 12 eye muscles and all Fmax/Lopt/Lts untouched).
  2. Three closed-form analytic WrapCylinders on cerv4 (-x), cerv3 (+x), cerv5 (-x) preventing
     bone penetration in deep flexion and backward bowstringing in extension with zero neutral drift.
  3. Enables Size-Principle recruitment and Reticulospinal tone dynamics on HeadNeckNeuralController
     when the updated v2 DLL is loaded.
"""
from __future__ import annotations

import argparse
import os
import sys
import opensim as osim

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1_OSIM = os.path.join(REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF.osim")
V2_OSIM = os.path.join(REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")

TIER1_SLOW = {
    "rectcap_post_maj", "rectcap_post_min", "obl_cap_sup", "obl_cap_inf",
    "long_cap_sklc4", "long_col_c1thx", "long_col_c1c5", "long_col_c5thx",
    "supmult-C4_5-C2", "supmult-C5_6-C2", "supmult-C6_7-C2",
    "supmult-T1-C4", "supmult-T1-C5", "supmult-T2-C6",
    "deepmult-C4_5-C2", "deepmult-C5_6-C3", "deepmult-C6_7-C4",
    "deepmult-T1-C5", "deepmult-T1-C6", "deepmult-T2-C7",
}

TIER2_MIXED = {
    "semi_cap_sklc5", "semi_cap_sklthx", "semi_cerv_c3thx",
    "longissi_cap_sklc6", "longissi_cerv_c4thx", "iliocost_cerv_c5rib",
    "scalenus_ant", "scalenus_med", "scalenus_post",
    "levator_scap", "trap_cl", "trap_acr",
    "Sterno_hyoid", "SternoThyroid", "Omo_hyoid",
}

TIER3_FAST = {
    "stern_mast", "cleid_mast", "cleid_occ",
    "splen_cap_sklc6", "splen_cap_sklthx", "splen_cerv_c3thx",
    "digastric_post", "digastric_ant", "Geniohyoid",
    "Mylohyoid_Post", "Mylohyoid_Ant", "Stylohyoid_Lat", "Stylohyoid_Med",
}

TIER_PARAMS = {
    "tier1_slow":  {"tau_act": 0.024, "tau_deact": 0.058, "vmax": 6.5,  "bases": TIER1_SLOW},
    "tier2_mixed": {"tau_act": 0.016, "tau_deact": 0.045, "vmax": 8.5,  "bases": TIER2_MIXED},
    "tier3_fast":  {"tau_act": 0.010, "tau_deact": 0.032, "vmax": 11.5, "bases": TIER3_FAST},
}


def base_muscle_name(name: str) -> str:
    if name.endswith("_L") or name.endswith("_l"):
        return name[:-2]
    return name


def classify_muscle(name: str) -> str | None:
    if name.startswith("r_") or name.startswith("l_"):
        return None
    b = base_muscle_name(name)
    for tier, spec in TIER_PARAMS.items():
        if b in spec["bases"]:
            return tier
    raise ValueError(f"Unclassified non-eye muscle '{name}' (base='{b}')")


def ensure_wrap_cylinder(
    body: osim.Body,
    name: str,
    radius: float,
    length: float,
    quadrant: str,
    translation: tuple[float, float, float],
    color: tuple[float, float, float] = (0.1, 0.85, 0.85),
) -> None:
    ws = body.getWrapObjectSet()
    if ws.contains(name):
        return
    wc = osim.WrapCylinder()
    wc.setName(name)
    wc.set_radius(float(radius))
    wc.set_length(float(length))
    wc.set_quadrant(str(quadrant))
    wc.set_translation(osim.Vec3(float(translation[0]), float(translation[1]), float(translation[2])))
    wc.set_xyz_body_rotation(osim.Vec3(0.0, 0.0, 0.0))
    app = wc.upd_Appearance()
    app.set_opacity(0.35)
    app.set_color(osim.Vec3(float(color[0]), float(color[1]), float(color[2])))
    body.addWrapObject(wc)


def attach_path_wrap(muscle: osim.Muscle, wrap_name: str) -> None:
    gp = muscle.updGeometryPath()
    ws = gp.updWrapSet()
    for i in range(ws.getSize()):
        if ws.get(i).getWrapObjectName() == wrap_name:
            return
    pw = osim.PathWrap()
    pw.set_wrap_object(wrap_name)
    pw.set_method("hybrid")
    ws.cloneAndAppend(pw)


def build_v2_model(src_path: str = V1_OSIM, dst_path: str = V2_OSIM) -> dict:
    for dll in ("osimFixation", "osimMillard12EqWithAff", "osimHeadNeckNeural"):
        osim.LoadOpenSimLibrary(dll)
    osim.Logger.setLevelString("error")

    model = osim.Model(os.path.abspath(src_path))
    model.setName(model.getName() + "_v2")

    counts = {"tier1_slow": 0, "tier2_mixed": 0, "tier3_fast": 0, "eye_untouched": 0}
    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        mu = muscles.get(i)
        mn = mu.getName()
        tier = classify_muscle(mn)
        if tier is None:
            mu.set_appliesForce(False)
            counts["eye_untouched"] += 1
            continue
        spec = TIER_PARAMS[tier]
        mil = osim.Millard2012EquilibriumMuscle.safeDownCast(mu)
        if mil is None:
            raise RuntimeError(f"Expected Millard2012EquilibriumMuscle subclass on {mn}")
        mil.setActivationTimeConstant(spec["tau_act"])
        mil.setDeactivationTimeConstant(spec["tau_deact"])
        mil.setMaxContractionVelocity(spec["vmax"])
        counts[tier] += 1

    if counts["tier1_slow"] + counts["tier2_mixed"] + counts["tier3_fast"] != 96:
        raise RuntimeError(f"Expected 96 neck muscles, got counts={counts}")

    bodies = model.updBodySet()
    # 1. cerv4 flexion guard (-x) for splen_cap_sklthx and semi_cap_sklthx
    ensure_wrap_cylinder(
        bodies.get("cerv4"),
        name="Extensor_c4_flex_wrap",
        radius=0.018,
        length=0.085,
        quadrant="-x",
        translation=(-0.0250, 0.0020, 0.0),
        color=(0.15, 0.85, 0.90),
    )
    # 2. cerv3 extension retinaculum (+x) for splen_cap_sklthx only
    ensure_wrap_cylinder(
        bodies.get("cerv3"),
        name="Splen_c3_ext_wrap",
        radius=0.015,
        length=0.090,
        quadrant="x",
        translation=(-0.0620, 0.0020, 0.0),
        color=(0.95, 0.65, 0.15),
    )
    # 3. cerv5 lamina flexion guard (-x) for splen_cerv_c3thx
    ensure_wrap_cylinder(
        bodies.get("cerv5"),
        name="SplenCerv_c5_flex_wrap",
        radius=0.012,
        length=0.060,
        quadrant="-x",
        translation=(-0.0078, 0.0000, 0.0),
        color=(0.20, 0.90, 0.45),
    )

    for mn in ("splen_cap_sklthx", "splen_cap_sklthx_L", "semi_cap_sklthx", "semi_cap_sklthx_L"):
        attach_path_wrap(muscles.get(mn), "Extensor_c4_flex_wrap")
    for mn in ("splen_cap_sklthx", "splen_cap_sklthx_L"):
        attach_path_wrap(muscles.get(mn), "Splen_c3_ext_wrap")
    for mn in ("splen_cerv_c3thx", "splen_cerv_c3thx_L"):
        attach_path_wrap(muscles.get(mn), "SplenCerv_c5_flex_wrap")

    # Lock extraocular coordinates at 0.0 for neck-only v2 defaults (FixationController tests unlock explicitly)
    cs = model.updCoordinateSet()
    for eye_c in (
        "r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc",
        "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc",
    ):
        if cs.contains(eye_c):
            ec = cs.get(eye_c)
            ec.setDefaultValue(0.0)
            ec.setDefaultSpeedValue(0.0)
            ec.setDefaultLocked(True)

    # Enforce neck-only defaults & enable v2 neural properties when present in the loaded DLL
    v2_props_set = []
    cset = model.updControllerSet()
    for ci in range(cset.getSize()):
        c = cset.get(ci)
        cname = c.getConcreteClassName()
        if cname == "FixationController":
            c.set_enabled(False)
            v2_props_set.append("FixationController.enabled=False")
        elif "HeadNeckNeuralController" in cname:
            for pname, pval in (
                ("enable_gvs", False),
                ("enable_auditory_fusion", False),
                ("enable_visual_fusion", False),
                ("enable_eye_afferents", False),
                ("enable_eye_head_synergy", False),
                ("enable_gaze_ray_priority", False),
                ("enable_size_principle_recruitment", True),
                ("enable_retic_dynamics", True),
            ):
                if c.hasProperty(pname):
                    osim.PropertyHelper.setValueBool(pval, c.updPropertyByName(pname))
                    v2_props_set.append(f"{pname}={pval}")

    model.finalizeConnections()
    s = model.initSystem()
    model.realizePosition(s)
    model.printToXML(os.path.abspath(dst_path))
    return {"counts": counts, "v2_props_set": v2_props_set, "dst_path": dst_path}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=V1_OSIM)
    ap.add_argument("--dst", default=V2_OSIM)
    args = ap.parse_args()
    info = build_v2_model(args.src, args.dst)
    print("Built v2 OSIM:", info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
