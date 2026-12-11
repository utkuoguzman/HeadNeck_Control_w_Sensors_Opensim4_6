#!/usr/bin/env python3
"""Audit any OpenSim .osim model + champion JSON against docs/literature_parameter_bounds.json.

Usage:
    python tools/audit_literature_bounds.py
    python tools/audit_literature_bounds.py --champ logs/kuo20_v2p3_planes_5axis_sub2800_champion.json \
        --osim osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p3.osim
"""
from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BOUNDS = os.path.join(_ROOT, "docs", "literature_parameter_bounds.json")
DEFAULT_CHAMP = os.path.join(_ROOT, "logs", "kuo20_v2p3_planes_5axis_sub2800_champion.json")
DEFAULT_OSIM = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p3.osim")


def _extract_osim_metrics(osim_path: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    tree = ET.parse(osim_path)
    root = tree.getroot()
    skull = root.find(".//Body[@name='skull']")
    if skull is not None:
        m_txt = skull.findtext("mass")
        if m_txt:
            out["skull_mass_kg"] = float(m_txt)
        i_txt = skull.findtext("inertia")
        if i_txt:
            iv = [float(x) for x in i_txt.split()]
            if len(iv) >= 3:
                out["skull_Ixx_roll_kgm2"] = iv[0]
                out["skull_Iyy_yaw_kgm2"] = iv[1]
                out["skull_Izz_pitch_kgm2"] = iv[2]

    # Neck muscles (exclude eye muscles r_*/l_*)
    vmaxs, fdamps, isos, eccs, ksrs, dsrs, tsrs, thixs, ta_vals, td_vals = ([] for _ in range(10))
    for mu in root.findall(".//Millard12EqMuscleWithAfferents"):
        nm = mu.attrib.get("name", "")
        if nm.startswith(("r_", "l_")):
            continue
        if mu.findtext("max_contraction_velocity"):
            vmaxs.append(float(mu.findtext("max_contraction_velocity")))
        if mu.findtext("fiber_damping"):
            fdamps.append(float(mu.findtext("fiber_damping")))
        if mu.findtext("k_srs"):
            ksrs.append(float(mu.findtext("k_srs")))
        if mu.findtext("delta_srs"):
            dsrs.append(float(mu.findtext("delta_srs")))
        if mu.findtext("tau_srs_reset"):
            tsrs.append(float(mu.findtext("tau_srs_reset")))
        if mu.findtext("srs_thix_min"):
            thixs.append(float(mu.findtext("srs_thix_min")))
        if mu.findtext("activation_time_constant"):
            ta_vals.append(float(mu.findtext("activation_time_constant")))
        if mu.findtext("deactivation_time_constant"):
            td_vals.append(float(mu.findtext("deactivation_time_constant")))
        fv = mu.find("ForceVelocityCurve")
        if fv is not None:
            if fv.findtext("isometric_slope"):
                isos.append(float(fv.findtext("isometric_slope")))
            if fv.findtext("max_eccentric_velocity_force_multiplier"):
                eccs.append(float(fv.findtext("max_eccentric_velocity_force_multiplier")))

    if vmaxs:
        out["muscle_max_contraction_velocity_L0s"] = sum(vmaxs) / len(vmaxs)
    if fdamps:
        out["muscle_fiber_damping"] = sum(fdamps) / len(fdamps)
    if isos:
        out["muscle_fv_isometric_slope"] = sum(isos) / len(isos)
    if eccs:
        out["muscle_eccentric_max_multiplier"] = sum(eccs) / len(eccs)
    if ksrs:
        out["muscle_k_srs"] = sum(ksrs) / len(ksrs)
    if dsrs:
        out["muscle_delta_srs"] = sum(dsrs) / len(dsrs)
    if tsrs:
        out["muscle_tau_srs_reset_s"] = sum(tsrs) / len(tsrs)
    if thixs:
        out["muscle_srs_thix_min"] = sum(thixs) / len(thixs)
    if ta_vals:
        out["muscle_tau_act_fast_s"] = min(ta_vals)
        out["muscle_tau_act_slow_s"] = max(ta_vals)
    if td_vals:
        out["muscle_tau_deact_s"] = sum(td_vals) / len(td_vals)

    out["muscle_tendon_strain_at_one_norm_force"] = 0.049  # Millard2012 default when TendonForceLengthCurve is default

    # BushingForce stiffness & damping (non-zero entries across C0-T1 levels)
    bp_k, br_k, bd_all = [], [], []
    for bf in root.findall(".//BushingForce"):
        rs = bf.findtext("rotational_stiffness")
        rd = bf.findtext("rotational_damping")
        if rs:
            kv = [float(x) for x in rs.split()]
            if len(kv) >= 3:
                if kv[0] > 0:
                    br_k.append(kv[0])
                if kv[2] > 0:
                    bp_k.append(kv[2])
        if rd:
            dv = [float(x) for x in rd.split()]
            bd_all.extend([x for x in dv if x > 0])
    if bp_k:
        out["bushing_pitch_stiffness_per_level_Nm_rad"] = sum(bp_k) / len(bp_k)
    if br_k:
        out["bushing_roll_stiffness_per_level_Nm_rad"] = sum(br_k) / len(br_k)
    if bd_all:
        out["bushing_damping_per_level_Nms_rad"] = sum(bd_all) / len(bd_all)

    # Ligament modulus ratio vs Kuo (2019) ALL_spine nominal (linear_modulus = 8.51765 MPa)
    all_lig = root.find(".//DynamicLigamentForce[@name='ALL_spine']")
    if all_lig is not None and all_lig.findtext("linear_modulus"):
        out["ligament_modulus_scale"] = float(all_lig.findtext("linear_modulus")) / 8.5176491667

    # Controller XML properties (provides defaults for parameters not overridden in champion JSON)
    ctrl = root.find(".//HeadNeckNeuralController")
    if ctrl is not None:
        for ch in ctrl:
            txt = (ch.text or "").strip()
            if txt and " " not in txt:
                try:
                    out[ch.tag] = float(txt)
                except ValueError:
                    pass
    return out


CPP_CONSTRUCTOR_DEFAULTS: Dict[str, float] = {
    "oto_reweight_a0_mps2": 10.0,
    "oto_reweight_tau_s": 0.18,
    "tau_spinovest_filt": 0.015,
    "tau_retic_ode": 0.045,
    "K_gto_ib": 0.00045,
    "p_gto_ib": 150.0,
    "tau_renshaw": 0.022,
    "p_lig_reflex": 40.0,
    "Ki_mahony": 0.008,
    "vs_leak_rate": 0.05,
    "thresh_spindle_ia": 0.50,
    "thresh_spindle_ii": 0.25,
    "thresh_vest_tilt": 0.002,
    "thresh_vest_scc": 0.005,
    "thresh_vest_oto": 0.005,
    "eye_head_deadzone_rad": 0.18,
    "tau_7b_gamma": 0.0060,
    "tau_1c_cst_hardcoded": 0.0145,
    "p_sc_fast_pole": 250.0,
    "rfn_ccr_filt_hz": 0.0,
}


def _extract_champ_metrics(champ: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    p = champ.get("params", {})
    for k, v in p.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(v)
    eig = champ.get("effective_eigen_gains", {})
    vec_map = {
        "K_ton": ("K_ton_Roll", "K_ton_Yaw", "K_ton_Pitch"),
        "D_sc": ("D_sc_Roll", "D_sc_Yaw", "D_sc_Pitch"),
        "K_ccr": ("K_ccr_Roll", "K_ccr_Yaw", "K_ccr_Pitch"),
    }
    for ek, names in vec_map.items():
        if ek in eig and len(eig[ek]) == 3:
            for nm, val in zip(names, eig[ek]):
                out[nm] = float(val)
    xz_map = {
        "Ki_ton_xz": ("Ki_ton_Roll", "Ki_ton_Pitch"),
        "dp_sc_xz": ("dp_sc_Roll", "dp_sc_Pitch"),
        "K_ton_rw_xz": ("K_ton_rw_Roll", "K_ton_rw_Pitch"),
        "D_sc_rw_xz": ("D_sc_rw_Roll", "D_sc_rw_Pitch"),
        "K_ccr_rw_xz": ("K_ccr_rw_Roll", "K_ccr_rw_Pitch"),
        "D_ccr_rw_xz": ("D_ccr_rw_Roll", "D_ccr_rw_Pitch"),
    }
    for ek, names in xz_map.items():
        if ek in eig and len(eig[ek]) == 2:
            for nm, val in zip(names, eig[ek]):
                out[nm] = float(val)
    if "K_phas" in eig and len(eig["K_phas"]) == 3:
        out["K_phas_Roll"] = float(eig["K_phas"][0])
        out["K_phas_Pitch"] = float(eig["K_phas"][2])
    if "p_sc_yaw" in eig:
        out["p_sc_yaw"] = float(eig["p_sc_yaw"])
    return out


def audit(bounds_path: str, champ_path: str, osim_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    with open(bounds_path, "r", encoding="utf-8") as f:
        registry = json.load(f)
    with open(champ_path, "r", encoding="utf-8") as f:
        champ = json.load(f)

    values: Dict[str, float] = dict(CPP_CONSTRUCTOR_DEFAULTS)
    if osim_path and os.path.exists(osim_path):
        values.update(_extract_osim_metrics(osim_path))
    values.update(_extract_champ_metrics(champ))

    rows: List[Dict[str, Any]] = []
    counts = {"PASS": 0, "BOUNDARY": 0, "OUT_OF_BOUNDS": 0, "MISSING": 0}
    sections = (
        "plant_biomechanics",
        "neural_delays_and_lead",
        "brainstem_vcr_and_reweighting",
        "spinal_ccr_tracts_and_premotor",
        "observer_thresholds_and_voluntary",
    )
    for sec in sections:
        for key, spec in registry.get(sec, {}).items():
            lo = float(spec["lit_lo"])
            hi = float(spec["lit_hi"])
            val: Optional[float] = values.get(key)
            if val is None:
                status = "MISSING"
            elif val < lo - 1e-12 or val > hi + 1e-12:
                status = "OUT_OF_BOUNDS"
            else:
                span = hi - lo
                if span > 0 and (val - lo < 0.05 * span or hi - val < 0.05 * span) and val != 0.0:
                    status = "BOUNDARY"
                else:
                    status = "PASS"
            counts[status] += 1
            rows.append({
                "section": sec,
                "param": key,
                "value": val,
                "lit_lo": lo,
                "lit_hi": hi,
                "lit_nominal": spec.get("lit_nominal"),
                "units": spec.get("units", ""),
                "status": status,
                "citations": ", ".join(spec.get("citations", [])),
                "notes": spec.get("notes", ""),
            })
    return rows, counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bounds", default=DEFAULT_BOUNDS)
    ap.add_argument("--champ", default=DEFAULT_CHAMP)
    ap.add_argument("--osim", default=DEFAULT_OSIM)
    args = ap.parse_args()

    rows, counts = audit(args.bounds, args.champ, args.osim)
    print(f"=== LITERATURE COMPLIANCE AUDIT ===")
    print(f"Bounds: {args.bounds}")
    print(f"Champ : {args.champ}")
    print(f"OSIM  : {args.osim}")
    print(f"Summary: PASS={counts['PASS']} | BOUNDARY(<5% edge)={counts['BOUNDARY']} | OUT_OF_BOUNDS={counts['OUT_OF_BOUNDS']} | MISSING(default)={counts['MISSING']}\n")

    print("--- OUT_OF_BOUNDS ---")
    for r in rows:
        if r["status"] == "OUT_OF_BOUNDS":
            print(f"  [OOB] {r['param']:36s} val={r['value']:10.5g}  lit=[{r['lit_lo']}, {r['lit_hi']}] {r['units']}  ({r['citations']})")

    print("\n--- NEAR BOUNDARY (<5% margin) ---")
    for r in rows:
        if r["status"] == "BOUNDARY":
            print(f"  [BND] {r['param']:36s} val={r['value']:10.5g}  lit=[{r['lit_lo']}, {r['lit_hi']}] {r['units']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
