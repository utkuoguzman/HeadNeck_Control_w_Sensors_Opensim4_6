#!/usr/bin/env python3
"""Build osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p1.osim from v2.osim.

Applies literature-grounded passive-plant corrections identified by the 68-sim local
HF Bode diagnostic (tools/probe_passive_plant_hf_endpoints.py + round2 + round3):
  1. Neck Millard12EqMuscleWithAfferents:
       - fiber_damping: 0.1 -> 0.01 (Millard et al. 2013 standard default)
       - ForceVelocityCurve.isometric_slope: 5.0 -> 2.1 (low-activation cervical Hill slope)
       - max_contraction_velocity: 11.5 -> 13.0 l_opt/s (Winters & Stark 1988 mixed/fast neck)
  2. Cervical BushingForce (Spine_C7 through C1_skull):
       - rotational_damping x 0.15 (~0.035-0.124 Nm*s/rad, Panjabi/Kuo/Happee in-vivo range)
       - lower/mid cervical rotational_stiffness_Z (was 0.0):
         Spine_C7=5.0, C7_C6=4.0, C6_C5=3.0, C5_C4=2.5, C4_C3=2.0, C3_C2=1.5 Nm/rad
  3. DynamicLigamentForce (79 cervical ligaments):
       - toe_modulus & linear_modulus x 1.20 (5-8 Hz dynamic viscoelastic stiffness)
  4. Skull rotational inertia (Beier 1980 / Yoganandan 2009 50th-percentile male):
       - I_xx: 0.02073 -> 0.02177 (x1.05)
       - I_yy: 0.01500 -> 0.01830 (x1.22)
       - I_zz: 0.02261 -> 0.02441 (x1.08)
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_MODEL = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
DST_MODEL = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p1.osim")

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
BUSH_DAMP_SCALE = 0.15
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

    # Rename internal Model name cleanly
    mdl_el = root.find("Model")
    if mdl_el is not None:
        mdl_el.attrib["name"] = "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p1"

    # 1. Neck muscles
    n_musc = 0
    for mu in root.findall(".//Millard12EqMuscleWithAfferents"):
        mname = mu.attrib.get("name", "")
        if mname.startswith(("r_", "l_")):
            continue
        _set_or_add(mu, "fiber_damping", "0.01")
        _set_or_add(mu, "max_contraction_velocity", "13")
        fv = mu.find("ForceVelocityCurve")
        if fv is None:
            fv = ET.SubElement(mu, "ForceVelocityCurve")
        _set_or_add(fv, "isometric_slope", "2.1")
        _set_or_add(fv, "concentric_slope_near_vmax", "0.25")
        _set_or_add(fv, "eccentric_slope_near_vmax", "0.15")
        _set_or_add(fv, "max_eccentric_velocity_force_multiplier", "1.4")
        _set_or_add(fv, "concentric_curviness", "0.6")
        _set_or_add(fv, "eccentric_curviness", "0.9")
        n_musc += 1

    # 2. Cervical bushings
    n_bush = 0
    for bf in root.findall(".//BushingForce"):
        bname = bf.attrib.get("name", "")
        if bname not in BUSH_NAMES:
            continue
        rd_el = bf.find("rotational_damping")
        if rd_el is not None and rd_el.text:
            vals = [float(v) * BUSH_DAMP_SCALE for v in rd_el.text.split()]
            rd_el.text = f"{vals[0]:.6g} {vals[1]:.6g} {vals[2]:.6g}"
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
    print(f"  Updated {n_musc} neck muscles, {n_bush} cervical bushings, {n_lig} ligaments")
    print(f"  Skull inertia = [{vals[0]:.5f}, {vals[1]:.5f}, {vals[2]:.5f}] kg*m^2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
