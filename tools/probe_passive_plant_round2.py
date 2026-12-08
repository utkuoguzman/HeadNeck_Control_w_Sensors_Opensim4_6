#!/usr/bin/env python3
"""Round 2 surgical passive-plant probe (10 cases x 2 modes = 20 sims on 20 cores).

Targets the two remaining physical questions from Round 1:
  1. YawMA @ 4.05 Hz: Is the residual +13 deg hook-up caused by Hill Force-Velocity
     muscle damping (tested via vmax=25 & low u0) or C1-C2/C2-C7 yaw stiffness ratio?
     Can Yoganandan 2009 human I_yy (0.0195) + matched K_ton[Yaw] + low damping hit
     BOTH 2.87 Hz (-65 deg) AND 4.05 Hz (-100 deg) simultaneously?
  2. APEO @ 7.93 Hz: Can shifting the 2nd sagittal mode frequency (lig_mod_scale 1.8x,
     soft C0-C1, skull CoM offset, tendon strain, or thoracic/T1 compliance) push
     7.93 Hz past -210 deg toward -248 deg AND raise gain toward 573 deg/m?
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
SCRATCH_OSIM_DIR = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae\scratch\passive_probe_r2"
OUT_JSON = os.path.join(_ROOT, "logs", "v2_passive_plant_hf_probe_r2.json")

BUSH_NAMES = [
    "Spine_C7_Bushing",
    "C7_C6_Bushing",
    "C6_C5_Bushing",
    "C5_C4_Bushing",
    "C4_C3_Bushing",
    "C3_C2_Bushing",
    "C2_C1_Bushing",
    "C1_skull_Bushing",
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

    # 1. Muscle properties (neck muscles only)
    for mu in root.findall(".//Millard12EqMuscleWithAfferents"):
        mname = mu.attrib.get("name", "")
        if mname.startswith(("r_", "l_")):
            continue
        if "fiber_damping" in spec:
            _set_or_add(mu, "fiber_damping", f"{float(spec['fiber_damping']):.6g}")
        if "vmax" in spec:
            _set_or_add(mu, "max_contraction_velocity", f"{float(spec['vmax']):.6g}")
        if "tendon_strain" in spec:
            _set_or_add(mu, "tendon_strain_at_one_norm_force", f"{float(spec['tendon_strain']):.6g}")
        if "u0_scale" in spec:
            el = mu.find("default_activation")
            if el is not None and el.text:
                v = max(0.01, float(el.text) * float(spec["u0_scale"]))
                el.text = f"{v:.6g}"
        if spec.get("disable_muscles", False):
            _set_or_add(mu, "appliesForce", "false")

    # 2. Bushing rotational damping & stiffness
    bush_d_scale = spec.get("bush_damp_scale", None)
    pitch_k_map = spec.get("pitch_stiff_map", {})
    yaw_k_map = spec.get("yaw_stiff_map", {})
    for bf in root.findall(".//BushingForce"):
        bname = bf.attrib.get("name", "")
        if bname not in BUSH_NAMES:
            continue
        if bush_d_scale is not None:
            rd_el = bf.find("rotational_damping")
            if rd_el is not None and rd_el.text:
                vals = [float(v) for v in rd_el.text.split()]
                sx, sy, sz = bush_d_scale if isinstance(bush_d_scale, (tuple, list)) else (bush_d_scale,)*3
                rd_el.text = f"{vals[0]*sx:.6g} {vals[1]*sy:.6g} {vals[2]*sz:.6g}"
        if bname in pitch_k_map or bname in yaw_k_map:
            rs_el = bf.find("rotational_stiffness")
            vals = [float(v) for v in rs_el.text.split()] if (rs_el is not None and rs_el.text) else [0.0, 0.0, 0.0]
            if bname in yaw_k_map:
                vals[1] = float(yaw_k_map[bname])
            if bname in pitch_k_map:
                vals[2] = float(pitch_k_map[bname])
            _set_or_add(bf, "rotational_stiffness", f"{vals[0]:.6g} {vals[1]:.6g} {vals[2]:.6g}")

    # 3. Ligament modulus & rate
    if "lig_mod_scale" in spec:
        s = float(spec["lig_mod_scale"])
        for lg in root.findall(".//DynamicLigamentForce"):
            for tname in ("toe_modulus", "linear_modulus"):
                el = lg.find(tname)
                if el is not None and el.text:
                    el.text = f"{float(el.text) * s:.6g}"
    if "lig_rate_scale" in spec:
        for lg in root.findall(".//DynamicLigamentForce"):
            el = lg.find("rate_scale")
            if el is not None and el.text:
                el.text = f"{float(spec['lig_rate_scale']):.6g}"

    # 4. Skull inertia, mass, & mass_center
    skull = root.find(".//Body[@name='skull']")
    if skull is not None:
        if "skull_I_scale" in spec:
            sx, sy, sz = spec["skull_I_scale"]
            in_el = skull.find("inertia")
            vals = [float(v) for v in in_el.text.split()]
            vals[0] *= sx; vals[1] *= sy; vals[2] *= sz
            in_el.text = " ".join(f"{v:.8g}" for v in vals)
        if "skull_mass_scale" in spec:
            m_el = skull.find("mass")
            m_el.text = f"{float(m_el.text) * float(spec['skull_mass_scale']):.8g}"
        if "skull_com" in spec:
            cx, cy, cz = spec["skull_com"]
            mc_el = skull.find("mass_center")
            mc_el.text = f"{cx:.6g} {cy:.6g} {cz:.6g}"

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

    # Higher yaw tonic stiffness variant (matching I_yy x 1.30 so f_n stays at 2.87 Hz)
    yaw_stiff_params = dict(base_params)
    # Increase omega_ton^2 (scales I3, which lifts Yaw K_ton without upsetting Pitch/Roll much)
    yaw_stiff_params["omega_ton"] = float(base_params.get("omega_ton", 0.0)) * 1.18 + 3.5

    # Zero-CCR-damping variant (test if CCR velocity zero z_ccr pulls YawMA 4.05Hz up)
    low_ccr_params = dict(base_params)
    low_ccr_params["z_ccr"] = 0.0005
    low_ccr_params["c_grav_ccr"] = 0.0
    low_ccr_params["c_disc_ccr"] = 0.0
    low_ccr_params["gamma_musc_ccr"] = 0.0

    cases: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = [
        ("R01_vmax25_fd0_bD02", {
            "fiber_damping": 0.0, "vmax": 25.0, "bush_damp_scale": 0.02,
        }, base_params),
        ("R02_vmax40_fd0_bD02_noCCR", {
            "fiber_damping": 0.0, "vmax": 40.0, "bush_damp_scale": 0.02,
        }, low_ccr_params),
        ("R03_lowU0_0p35_fd0_bD02", {
            "fiber_damping": 0.0, "u0_scale": 0.35, "bush_damp_scale": 0.02,
        }, base_params),
        ("R04_tendonStrain_0p10_lowD", {
            "fiber_damping": 0.01, "tendon_strain": 0.10, "bush_damp_scale": 0.05,
        }, base_params),
        ("R05_C1C2_yawK0p05_lowD", {
            "fiber_damping": 0.01, "bush_damp_scale": 0.05,
            "yaw_stiff_map": {"C2_C1_Bushing": 0.05},
        }, base_params),
        ("R06_C1C2_yawK3p0_lowD", {
            "fiber_damping": 0.01, "bush_damp_scale": 0.05,
            "yaw_stiff_map": {"C2_C1_Bushing": 3.0},
        }, base_params),
        ("R07_softC01_0p3_lowD", {
            "fiber_damping": 0.01, "bush_damp_scale": 0.05,
            "pitch_stiff_map": {"C1_skull_Bushing": 0.3},
        }, base_params),
        ("R08_lig1p8x_lowD", {
            "fiber_damping": 0.01, "bush_damp_scale": 0.05, "lig_mod_scale": 1.8,
        }, base_params),
        ("R09_skullCoM_0_0p085_lowD", {
            "fiber_damping": 0.01, "bush_damp_scale": 0.05,
            "skull_com": (0.000, 0.085, 0.0),
        }, base_params),
        ("R10_YoganandanIyy1p3_vmax22_Kton", {
            "fiber_damping": 0.01, "vmax": 22.0, "bush_damp_scale": 0.05,
            "skull_I_scale": (1.05, 1.30, 1.10),
        }, yaw_stiff_params),
    ]

    tasks = []
    for tag, spec, p_dict in cases:
        osim_path = build_patched_osim(tag, spec)
        ovr = to_overrides(p_dict)
        for mode in ("APEO", "YawMA"):
            tasks.append((tag, mode, osim_path, ovr, "fast"))

    workers = min(20, len(tasks))
    print(f"[PROBE R2] Running {len(tasks)} sims across {workers} workers (single wave)...", flush=True)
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
                f7 = fr[fk[-1]]
                f5 = fr[fk[-2]]
                extra = f"5.58Hz G={f5['sim_gain']:.0f} P={f5['sim_phase']:.1f} | 7.93Hz G={f7['sim_gain']:.0f}/573 P={f7['sim_phase']:.1f}/-248 ({f7['phase_err']:+.1f})"
            elif mode == "YawMA" and fk:
                f4 = fr[fk[-1]]
                f28 = fr[fk[-2]]
                extra = f"2.87Hz G={f28['sim_gain']:.2f} P={f28['sim_phase']:.1f}/-65 | 4.05Hz G={f4['sim_gain']:.2f}/1.22 P={f4['sim_phase']:.1f}/-100 ({f4['phase_err']:+.1f})"
            else:
                extra = f"ABORT={res.get('abort_reason', '?')}"
            print(f"  [{done:2d}/{len(tasks)}] {tag:32s} {mode:5s} ({res['wall_s']:5.1f}s) tot={res['total_score']:7.1f} | {extra}", flush=True)

    payload = {
        "elapsed_s": round(time.time() - t_all, 2),
        "cases": {tag: {m: {k: v for k, v in r.items() if k != "traces"} for m, r in mdict.items()} for tag, mdict in results.items()},
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[DONE R2] Saved {OUT_JSON} in {payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
