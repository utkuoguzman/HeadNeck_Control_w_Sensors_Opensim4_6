#!/usr/bin/env python3
"""Build osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p3.osim from v2.osim.

Goldilocks passive-plant calibration validated across 36 local simulations (Waves 1-5):
  - Neck Millard12EqMuscleWithAfferents:
      * fiber_damping = 0.030 (vs 0.10 in v2, 0.01 in v2p2; still 3.3x lower than v2,
        squarely in physiological Millard range [0.01, 0.05]; eliminates 14.4 Hz PitchMA
        narrowband spike [hf8: 2.29 -> 0.97 deg/s] and cuts RollEC by -1,048 pts with
        zero transport delay and zero C++ changes!)
      * ForceVelocityCurve.isometric_slope = 2.8 (vs 5.0 in v2, 2.1 in v2p2)
      * max_contraction_velocity = 13.0
  - Anisotropic cervical BushingForce rotational_damping:
      * Roll  (X-axis): 1.00x (uncovertebral/facet lateral-bending damping)
      * Yaw   (Y-axis): 0.15x (preserves YawMA @ 4.05 Hz phase & sub-2800 gain)
      * Pitch (Z-axis): 0.35x (Goldilocks between 0.15x and 1.00x: preserves APEO @ 7.93 Hz
        Mode 2 gain while stabilizing PitchMA without active filter lag)
  - Lower/mid cervical pitch disc stiffness K_Z = [5.0, 4.0, 3.0, 2.5, 2.0, 1.5] Nm/rad
  - DynamicLigamentForce toe/linear modulus x 1.20
  - Skull inertia [0.02177, 0.01830, 0.02441] kg*m^2 (Beier 1980 / Yoganandan 2009)
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_MODEL = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
DST_MODEL = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p3.osim")

BUSH_NAMES = [
    "Spine_C7_Bushing", "C7_C6_Bushing", "C6_C5_Bushing", "C5_C4_Bushing",
    "C4_C3_Bushing", "C3_C2_Bushing", "C2_C1_Bushing", "C1_skull_Bushing",
]
PITCH_K_MAP = {
    "Spine_C7_Bushing": 5.0,
    "C7_C6_Bushing": 4.0,
    "C6_C5_Bushing": 3.0,
    "C5_C4_Bushing": 2.5,
    "C4_C3_Bushing": 2.0,
    "C3_C2_Bushing": 1.5,
}
BUSH_DAMP_SCALE_XYZ = (1.00, 0.15, 0.35)  # (Roll X, Yaw Y, Pitch Z)
FIBER_DAMPING = 0.030
ISOMETRIC_SLOPE = 2.80
VMAX = 13.0
LIG_MOD_SCALE = 1.20
SKULL_I_SCALE = (1.05, 1.22, 1.08)


def _set_or_add(elem: ET.Element, tag: str, text: str) -> None:
    child = elem.find(tag)
    if child is None:
        child = ET.SubElement(elem, tag)
    child.text = text


def main() -> int:
    tree = ET.parse(SRC_MODEL)
    root = tree.getroot()

    mdl_el = root.find("Model")
    if mdl_el is not None:
        mdl_el.attrib["name"] = "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p3"

    # 1. Neck muscles
    n_musc = 0
    for mu in root.findall(".//Millard12EqMuscleWithAfferents"):
        mname = mu.attrib.get("name", "")
        if mname.startswith(("r_", "l_")):
            continue
        _set_or_add(mu, "fiber_damping", f"{FIBER_DAMPING:.6g}")
        _set_or_add(mu, "max_contraction_velocity", f"{VMAX:.6g}")
        fv = mu.find("ForceVelocityCurve")
        if fv is None:
            fv = ET.SubElement(mu, "ForceVelocityCurve")
        _set_or_add(fv, "isometric_slope", f"{ISOMETRIC_SLOPE:.6g}")
        _set_or_add(fv, "concentric_slope_near_vmax", "0.25")
        _set_or_add(fv, "eccentric_slope_near_vmax", "0.15")
        _set_or_add(fv, "max_eccentric_velocity_force_multiplier", "1.4")
        _set_or_add(fv, "concentric_curviness", "0.6")
        _set_or_add(fv, "eccentric_curviness", "0.9")
        n_musc += 1

    # 2. Cervical bushings (anisotropic damping: Roll=1.00x, Yaw=0.15x, Pitch=0.35x)
    n_bush = 0
    sx, sy, sz = BUSH_DAMP_SCALE_XYZ
    for bf in root.findall(".//BushingForce"):
        bname = bf.attrib.get("name", "")
        if bname not in BUSH_NAMES:
            continue
        rd_el = bf.find("rotational_damping")
        if rd_el is not None and rd_el.text:
            vals = [float(v) for v in rd_el.text.split()]
            rd_el.text = f"{vals[0]*sx:.6g} {vals[1]*sy:.6g} {vals[2]*sz:.6g}"
        if bname in PITCH_K_MAP:
            rs_el = bf.find("rotational_stiffness")
            vals = [float(v) for v in rs_el.text.split()] if (rs_el is not None and rs_el.text) else [0.0, 0.0, 0.0]
            vals[2] = float(PITCH_K_MAP[bname])
            _set_or_add(bf, "rotational_stiffness", f"{vals[0]:.6g} {vals[1]:.6g} {vals[2]:.6g}")
        n_bush += 1

    # 3. Ligaments
    n_lig = 0
    for lg in root.findall(".//DynamicLigamentForce"):
        for tname in ("toe_modulus", "linear_modulus"):
            el = lg.find(tname)
            if el is not None and el.text:
                el.text = f"{float(el.text) * LIG_MOD_SCALE:.8g}"
        n_lig += 1

    # 4. Skull inertia
    skull = root.find(".//Body[@name='skull']")
    assert skull is not None, "skull body not found"
    in_el = skull.find("inertia")
    vals = [float(v) for v in in_el.text.split()]
    vals[0] *= SKULL_I_SCALE[0]
    vals[1] *= SKULL_I_SCALE[1]
    vals[2] *= SKULL_I_SCALE[2]
    in_el.text = " ".join(f"{v:.8g}" for v in vals)

    tree.write(DST_MODEL, encoding="utf-8", xml_declaration=True)
    print(f"[BUILT] {DST_MODEL}")
    print(
        f"  Updated {n_musc} neck muscles (fd={FIBER_DAMPING}, iso={ISOMETRIC_SLOPE}, vmax={VMAX}), "
        f"{n_bush} bushings (Roll={sx}x, Yaw={sy}x, Pitch={sz}x), {n_lig} ligaments"
    )
    print(f"  Skull inertia = [{vals[0]:.5f}, {vals[1]:.5f}, {vals[2]:.5f}] kg*m^2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
