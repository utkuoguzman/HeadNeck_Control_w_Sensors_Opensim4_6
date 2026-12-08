#!/usr/bin/env python3
"""Round 3 Goldilocks & 5-axis verification of 100%-physiological passive-plant fixes.

Tests Millard standard fiber_damping=0.01, physiological ForceVelocityCurve isometric_slope
(2.0-2.2 instead of steep 5.0), in-vivo cervical disc damping (0.12-0.15x), compliant
tendon (0.075), modest lower-cervical disc/ligament Mode-2 tuning, and Beier/Yoganandan
human male head I_yy (0.01875 kg*m^2) — plus realistic active VCR damping D_sc!
"""
from __future__ import annotations

import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "SIMBODY_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BASE_MODEL = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
CHAMP_JSON = os.path.join(_ROOT, "logs", "kuo20_v2_litdelay_5axis_sub2800_champion.json")
SCRATCH_OSIM_DIR = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae\scratch\passive_probe_r3"
OUT_JSON = os.path.join(_ROOT, "logs", "v2_passive_plant_hf_probe_r3.json")

BUSH_NAMES = [
    "Spine_C7_Bushing", "C7_C6_Bushing", "C6_C5_Bushing", "C5_C4_Bushing",
    "C4_C3_Bushing", "C3_C2_Bushing", "C2_C1_Bushing", "C1_skull_Bushing",
]


def _set_or_add(elem: ET.Element, tag: str, text: str) -> None:
    child = elem.find(tag)
    if child is None:
        child = ET.SubElement(elem, tag)
    child.text = text


def build_patched_osim(tag: str, spec: Dict[str, Any]) -> str:
    os.makedirs(SCRATCH_OSIM_DIR, exist_ok=True)
    out_path = os.path.join(SCRATCH_OSIM_DIR, f"v2_{tag}.osim")
    tree = ET.parse(BASE_MODEL)
    root = tree.getroot()

    for mu in root.findall(".//Millard12EqMuscleWithAfferents"):
        mname = mu.attrib.get("name", "")
        if mname.startswith(("r_", "l_")):
            continue
        if "fiber_damping" in spec:
            _set_or_add(mu, "fiber_damping", f"{float(spec['fiber_damping']):.6g}")
        if "vmax" in spec:
            _set_or_add(mu, "max_contraction_velocity", f"{float(spec['vmax']):.6g}")
        if "isometric_slope" in spec:
            fv = mu.find("ForceVelocityCurve")
            if fv is None:
                fv = ET.SubElement(mu, "ForceVelocityCurve")
            _set_or_add(fv, "isometric_slope", f"{float(spec['isometric_slope']):.6g}")
            # Keep Millard defaults explicitly valid for slope < 5
            _set_or_add(fv, "concentric_slope_near_vmax", "0.25")
            _set_or_add(fv, "eccentric_slope_near_vmax", "0.15")
            _set_or_add(fv, "max_eccentric_velocity_force_multiplier", "1.4")
            _set_or_add(fv, "concentric_curviness", "0.6")
            _set_or_add(fv, "eccentric_curviness", "0.9")
        if "tendon_strain" in spec:
            tf = mu.find("TendonForceLengthCurve")
            if tf is None:
                tf = ET.SubElement(mu, "TendonForceLengthCurve")
            _set_or_add(tf, "strain_at_one_norm_force", f"{float(spec['tendon_strain']):.6g}")

    bush_d_scale = spec.get("bush_damp_scale", None)
    pitch_k_map = spec.get("pitch_stiff_map", {})
    for bf in root.findall(".//BushingForce"):
        bname = bf.attrib.get("name", "")
        if bname not in BUSH_NAMES:
            continue
        if bush_d_scale is not None:
            rd_el = bf.find("rotational_damping")
            if rd_el is not None and rd_el.text:
                vals = [float(v) for v in rd_el.text.split()]
                sx, sy, sz = bush_d_scale if isinstance(bush_d_scale, (tuple, list)) else (bush_d_scale,) * 3
                rd_el.text = f"{vals[0]*sx:.6g} {vals[1]*sy:.6g} {vals[2]*sz:.6g}"
        if bname in pitch_k_map:
            rs_el = bf.find("rotational_stiffness")
            vals = [float(v) for v in rs_el.text.split()] if (rs_el is not None and rs_el.text) else [0.0, 0.0, 0.0]
            vals[2] = float(pitch_k_map[bname])
            _set_or_add(bf, "rotational_stiffness", f"{vals[0]:.6g} {vals[1]:.6g} {vals[2]:.6g}")

    if "lig_mod_scale" in spec:
        s = float(spec["lig_mod_scale"])
        for lg in root.findall(".//DynamicLigamentForce"):
            for tname in ("toe_modulus", "linear_modulus"):
                el = lg.find(tname)
                if el is not None and el.text:
                    el.text = f"{float(el.text) * s:.6g}"

    if "skull_I_scale" in spec:
        skull = root.find(".//Body[@name='skull']")
        if skull is not None:
            sx, sy, sz = spec["skull_I_scale"]
            in_el = skull.find("inertia")
            vals = [float(v) for v in in_el.text.split()]
            vals[0] *= sx; vals[1] *= sy; vals[2] *= sz
            in_el.text = " ".join(f"{v:.8g}" for v in vals)

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def to_overrides(params: Dict[str, Any]) -> List[Tuple[str, str]]:
    out = []
    for k, v in params.items():
        if isinstance(v, bool):
            out.append((k, "true" if v else "false"))
        elif k == "premotor_allocator_mode":
            out.append((k, str(int(v))))
        else:
            out.append((k, f"{float(v):.12g}"))
    return out


def _eval_one(args: Tuple[str, str, str, List[Tuple[str, str]], str]) -> Dict[str, Any]:
    tag, mode, osim_path, overrides, pert_dur = args
    os.environ["KUO20_MODEL_PATH"] = osim_path
    os.environ["KUO20_INTEGRATOR_ACC"] = "1e-3"
    os.environ["KUO20_INTEGRATOR_DTMAX"] = "0.001"
    from scripts.run_kuo20dof_hyoid72_bode import run_kuo20_axis_worker
    t0 = time.time()
    res = run_kuo20_axis_worker((tag, mode, overrides, pert_dur))
    res["wall_s"] = round(time.time() - t0, 2)
    return res


def main() -> int:
    t_all = time.time()
    champ = json.load(open(CHAMP_JSON, encoding="utf-8"))
    base_params = dict(champ["params"])
    base_params["tau_emd_s"] = 0.012
    base_params["alpha_lead_vestib"] = 0.20
    base_params["alpha_lead_mvst"] = 0.20
    base_params["alpha_lead_cb"] = 0.20
    base_params["alpha_lead_motor"] = 0.05
    base_params["z_sc"] = 0.015
    base_params["c_inert_sc"] = 0.25

    # Active VCR damping boost (using TensorBasisMapper on base model) so underdamped plant stays well-damped!
    from scripts.optimize_5axis_bode_local import TensorBasisMapper
    mapper = TensorBasisMapper(model_path=BASE_MODEL)
    vcr_params = dict(base_params)
    eig = mapper.read_eigen_from_params(vcr_params)
    # Lift D_sc on [Roll, Yaw, Pitch] from [0.255, 0.033, 0.020] to physiological [0.40, 0.25, 0.30]
    mapper.solve_weights_into_params(vcr_params, d_sc=[0.40, 0.25, 0.30])
    # Slightly lift Yaw K_ton to match I_yy x 1.25
    vcr_yaw_params = dict(vcr_params)
    k_ton_new = [float(eig["K_ton"][0]), float(eig["K_ton"][1]) * 1.22, float(eig["K_ton"][2])]
    mapper.solve_weights_into_params(vcr_yaw_params, k_ton=k_ton_new, d_sc=[0.40, 0.28, 0.32])

    cases: List[Tuple[str, Dict[str, Any], Dict[str, Any], Tuple[str, ...]]] = [
        ("G01_fd01_iso2p2_bD15", {
            "fiber_damping": 0.01, "isometric_slope": 2.2, "bush_damp_scale": 0.15,
        }, base_params, ("APEO", "YawMA")),
        ("G02_fd01_iso2p2_bD15_ten075", {
            "fiber_damping": 0.01, "isometric_slope": 2.2, "bush_damp_scale": 0.15, "tendon_strain": 0.075,
        }, base_params, ("APEO", "YawMA")),
        ("G03_fd01_iso2p0_bD15_lig1p6", {
            "fiber_damping": 0.01, "isometric_slope": 2.0, "bush_damp_scale": 0.15, "lig_mod_scale": 1.6,
        }, vcr_params, ("APEO", "YawMA")),
        ("G04_fd01_iso2p0_bD15_discK", {
            "fiber_damping": 0.01, "isometric_slope": 2.0, "bush_damp_scale": 0.15,
            "pitch_stiff_map": {
                "Spine_C7_Bushing": 6.0, "C7_C6_Bushing": 5.0, "C6_C5_Bushing": 4.0,
                "C5_C4_Bushing": 3.0, "C4_C3_Bushing": 2.0, "C3_C2_Bushing": 1.0,
            },
        }, vcr_params, ("APEO", "YawMA")),
        ("G05_goldilocks_v1", {
            "fiber_damping": 0.01, "isometric_slope": 2.2, "vmax": 13.0,
            "bush_damp_scale": 0.15, "skull_I_scale": (1.05, 1.25, 1.08),
            "lig_mod_scale": 1.25,
            "pitch_stiff_map": {
                "Spine_C7_Bushing": 5.0, "C7_C6_Bushing": 4.0, "C6_C5_Bushing": 3.0,
                "C5_C4_Bushing": 2.5, "C4_C3_Bushing": 2.0, "C3_C2_Bushing": 1.5,
            },
        }, vcr_yaw_params, ("APEO", "YawMA", "LatEC", "PitchMA", "RollEC")),
        ("G06_goldilocks_v2", {
            "fiber_damping": 0.01, "isometric_slope": 2.0, "vmax": 14.0, "tendon_strain": 0.075,
            "bush_damp_scale": 0.12, "skull_I_scale": (1.05, 1.25, 1.08),
            "lig_mod_scale": 1.50,
        }, vcr_yaw_params, ("APEO", "YawMA", "LatEC", "PitchMA", "RollEC")),
        ("G07_fd01_iso2p2_bD15_VCR", {
            "fiber_damping": 0.01, "isometric_slope": 2.2, "bush_damp_scale": 0.15,
        }, vcr_params, ("APEO", "YawMA")),
    ]

    tasks = []
    for tag, spec, p_dict, modes in cases:
        osim_path = build_patched_osim(tag, spec)
        ovr = to_overrides(p_dict)
        for mode in modes:
            tasks.append((tag, mode, osim_path, ovr, "fast"))

    workers = min(20, len(tasks))
    print(f"[PROBE R3] Running {len(tasks)} sims across {workers} workers (single wave)...", flush=True)
    results: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_eval_one, t): (t[0], t[1]) for t in tasks}
        done = 0
        for fut in as_completed(futs):
            tag, mode = futs[fut]
            res = fut.result()
            results.setdefault(tag, {})[mode] = res
            done += 1
            fr = res.get("freq_results", {})
            fk = sorted(fr.keys(), key=float) if fr else []
            if mode == "APEO" and fk:
                f7, f5 = fr[fk[-1]], fr[fk[-2]]
                extra = f"5.58Hz G={f5['sim_gain']:.0f} P={f5['sim_phase']:.1f} | 7.93Hz G={f7['sim_gain']:.0f}/573 P={f7['sim_phase']:.1f}/-248 ({f7['phase_err']:+.1f})"
            elif mode == "YawMA" and fk:
                f4, f28 = fr[fk[-1]], fr[fk[-2]]
                extra = f"2.87Hz G={f28['sim_gain']:.2f} P={f28['sim_phase']:.1f}/-65 | 4.05Hz G={f4['sim_gain']:.2f}/1.22 P={f4['sim_phase']:.1f}/-100 ({f4['phase_err']:+.1f})"
            elif fk:
                extra = f"G={res['gain_loss_pts']:.0f}/P={res['phase_loss_pts']:.0f}/XT={res['pitch_crosstalk_penalty']:.0f}"
            else:
                extra = f"ABORT={res.get('abort_reason', '?')}"
            print(f"  [{done:2d}/{len(tasks)}] {tag:28s} {mode:7s} ({res['wall_s']:5.1f}s) tot={res['total_score']:7.1f} | {extra}", flush=True)

    payload = {
        "elapsed_s": round(time.time() - t_all, 2),
        "cases": {tag: {m: {k: v for k, v in r.items() if k != "traces"} for m, r in mdict.items()} for tag, mdict in results.items()},
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[DONE R3] Saved {OUT_JSON} in {payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
