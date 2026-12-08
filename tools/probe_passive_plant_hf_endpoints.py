#!/usr/bin/env python3
"""Parallel local passive-plant probe for cracking APEO @ 7.93 Hz and YawMA @ 4.05 Hz.

Generates patched copies of HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim in a scratch
directory and runs APEO + YawMA in parallel (acc=1e-3, pert_dur='fast') using the
exact 20-DOF Bode evaluator (scripts/run_kuo20dof_hyoid72_bode.py).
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
SCRATCH_OSIM_DIR = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae\scratch\passive_probe_osim"
OUT_JSON = os.path.join(_ROOT, "logs", "v2_passive_plant_hf_probe.json")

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

    # 1. Muscle fiber_damping override (neck muscles only; keep eyes untouched)
    if "fiber_damping" in spec:
        fd_val = f"{float(spec['fiber_damping']):.6g}"
        for mu in root.findall(".//Millard12EqMuscleWithAfferents"):
            mname = mu.attrib.get("name", "")
            if mname.startswith(("r_", "l_")):
                continue
            _set_or_add(mu, "fiber_damping", fd_val)

    # 2. Bushing rotational damping & stiffness overrides
    bush_d_scale = spec.get("bush_damp_scale", None)  # float or (sx, sy, sz)
    pitch_k_map = spec.get("pitch_stiff_map", {})     # bushing_name -> K_z
    yaw_k_map = spec.get("yaw_stiff_map", {})         # bushing_name -> K_y
    for bf in root.findall(".//BushingForce"):
        bname = bf.attrib.get("name", "")
        if bname not in BUSH_NAMES:
            continue
        if bush_d_scale is not None:
            rd_el = bf.find("rotational_damping")
            if rd_el is not None and rd_el.text:
                vals = [float(v) for v in rd_el.text.split()]
                if isinstance(bush_d_scale, (tuple, list)):
                    sx, sy, sz = bush_d_scale
                else:
                    sx = sy = sz = float(bush_d_scale)
                rd_el.text = f"{vals[0]*sx:.6g} {vals[1]*sy:.6g} {vals[2]*sz:.6g}"
        if bname in pitch_k_map or bname in yaw_k_map:
            rs_el = bf.find("rotational_stiffness")
            vals = [float(v) for v in rs_el.text.split()] if (rs_el is not None and rs_el.text) else [0.0, 0.0, 0.0]
            if bname in yaw_k_map:
                vals[1] = float(yaw_k_map[bname])
            if bname in pitch_k_map:
                vals[2] = float(pitch_k_map[bname])
            _set_or_add(bf, "rotational_stiffness", f"{vals[0]:.6g} {vals[1]:.6g} {vals[2]:.6g}")

    # 3. Ligament modulus / viscoelastic rate_scale overrides
    lig_mod_scale = spec.get("lig_mod_scale", None)
    lig_rate_scale = spec.get("lig_rate_scale", None)
    if lig_mod_scale is not None or lig_rate_scale is not None:
        for lg in root.findall(".//DynamicLigamentForce"):
            if lig_mod_scale is not None:
                for tname in ("toe_modulus", "linear_modulus"):
                    el = lg.find(tname)
                    if el is not None and el.text:
                        el.text = f"{float(el.text) * float(lig_mod_scale):.6g}"
            if lig_rate_scale is not None:
                el = lg.find("rate_scale")
                if el is not None and el.text:
                    el.text = f"{float(lig_rate_scale):.6g}"

    # 4. Skull inertia & mass_center scaling
    if any(k in spec for k in ("skull_I_scale", "skull_com_y_scale")):
        skull = root.find(".//Body[@name='skull']")
        if skull is not None:
            if "skull_I_scale" in spec:
                sx, sy, sz = spec["skull_I_scale"]
                in_el = skull.find("inertia")
                vals = [float(v) for v in in_el.text.split()]
                vals[0] *= sx
                vals[1] *= sy
                vals[2] *= sz
                in_el.text = " ".join(f"{v:.8g}" for v in vals)
            if "skull_com_y_scale" in spec:
                mc_el = skull.find("mass_center")
                vals = [float(v) for v in mc_el.text.split()]
                vals[1] *= float(spec["skull_com_y_scale"])
                mc_el.text = " ".join(f"{v:.8g}" for v in vals)

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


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


def make_passive_params(base_p: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(base_p)
    for k in (
        "omega_ton", "alpha_grav_ton", "c_disc_ton", "gamma_musc_ton",
        "ki_grav_ton", "c_musc_ki_ton",
        "omega_sc", "c_grav_sc", "c_disc_sc", "beta_musc_sc",
        "alpha_inert_phas", "c_disc_phas", "gamma_musc_phas",
        "c_grav_ccr", "c_disc_ccr", "gamma_musc_ccr",
        "k_spinovest_pos", "d_spinovest_vel", "d_retic_postural",
    ):
        if k in p:
            p[k] = 0.0
    return p


def main() -> int:
    t_all = time.time()
    champ = json.load(open(CHAMP_JSON, encoding="utf-8"))
    base_params = dict(champ["params"])
    # Enforce physiological delay/lead baseline for fair test
    base_params["tau_emd_s"] = 0.012
    base_params["alpha_lead_vestib"] = 0.20
    base_params["alpha_lead_mvst"] = 0.20
    base_params["alpha_lead_cb"] = 0.20
    base_params["alpha_lead_motor"] = 0.05
    base_params["z_sc"] = 0.015
    base_params["c_inert_sc"] = 0.25

    active_ovr = to_overrides(base_params)
    passive_ovr = to_overrides(make_passive_params(base_params))

    cases: List[Tuple[str, Dict[str, Any], bool]] = [
        ("P00_baseline", {}, False),
        ("P01_fd_0p01", {"fiber_damping": 0.01}, False),
        ("P02_fd_0p00", {"fiber_damping": 0.00}, False),
        ("P03_bushD_0p20", {"bush_damp_scale": 0.20}, False),
        ("P04_bushD_0p05_fd01", {"bush_damp_scale": 0.05, "fiber_damping": 0.01}, False),
        ("P05_lowPitchK15", {
            "pitch_stiff_map": {
                "Spine_C7_Bushing": 15.0, "C7_C6_Bushing": 12.0, "C6_C5_Bushing": 10.0,
                "C5_C4_Bushing": 6.0, "C4_C3_Bushing": 4.0, "C3_C2_Bushing": 2.0,
            }
        }, False),
        ("P06_lowPitchK30_softC01", {
            "pitch_stiff_map": {
                "Spine_C7_Bushing": 30.0, "C7_C6_Bushing": 25.0, "C6_C5_Bushing": 20.0,
                "C5_C4_Bushing": 12.0, "C4_C3_Bushing": 8.0, "C3_C2_Bushing": 4.0,
                "C1_skull_Bushing": 1.5,
            }
        }, False),
        ("P07_lowPitchK30_lowD", {
            "fiber_damping": 0.01,
            "bush_damp_scale": 0.15,
            "pitch_stiff_map": {
                "Spine_C7_Bushing": 30.0, "C7_C6_Bushing": 25.0, "C6_C5_Bushing": 20.0,
                "C5_C4_Bushing": 12.0, "C4_C3_Bushing": 8.0, "C3_C2_Bushing": 4.0,
                "C1_skull_Bushing": 1.5,
            }
        }, False),
        ("P08_softLig0p5_lowD", {
            "fiber_damping": 0.01,
            "bush_damp_scale": 0.15,
            "lig_mod_scale": 0.50,
        }, False),
        ("P09_Iyy1p4_lowYawD", {
            "fiber_damping": 0.01,
            "bush_damp_scale": (0.20, 0.10, 0.20),
            "skull_I_scale": (1.0, 1.40, 1.0),
        }, False),
        ("P10_Iyz1p35_lowD", {
            "fiber_damping": 0.01,
            "bush_damp_scale": 0.15,
            "skull_I_scale": (1.0, 1.35, 1.35),
        }, False),
        ("P11_noLigRate_lowD", {
            "fiber_damping": 0.01,
            "bush_damp_scale": 0.15,
            "lig_rate_scale": 0.0,
        }, False),
        ("P12_passive_lowD", {
            "fiber_damping": 0.01,
            "bush_damp_scale": 0.05,
        }, True),
        ("P13_combo_stiffLow_Iyz_lowD", {
            "fiber_damping": 0.01,
            "bush_damp_scale": (0.15, 0.10, 0.15),
            "skull_I_scale": (1.0, 1.35, 1.25),
            "pitch_stiff_map": {
                "Spine_C7_Bushing": 25.0, "C7_C6_Bushing": 20.0, "C6_C5_Bushing": 15.0,
                "C5_C4_Bushing": 8.0, "C4_C3_Bushing": 5.0, "C3_C2_Bushing": 2.0,
                "C1_skull_Bushing": 1.5,
            }
        }, False),
    ]

    tasks = []
    for tag, spec, is_passive in cases:
        osim_path = build_patched_osim(tag, spec)
        ovr = passive_ovr if is_passive else active_ovr
        for mode in ("APEO", "YawMA"):
            tasks.append((tag, mode, osim_path, ovr, "fast"))

    workers = min(18, len(tasks))
    print(f"[PROBE] Running {len(tasks)} sims across {workers} workers...", flush=True)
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
            if mode == "APEO" and "7.927" in fr:
                f7 = fr["7.927"]
                extra = f"7.93Hz G={f7['sim_gain']:.1f}/573 P={f7['sim_phase']:.1f}/-248 ({f7['phase_err']:+.1f})"
            elif mode == "YawMA" and "4.053" in fr:
                f4 = fr["4.053"]
                f28 = fr["2.874"]
                extra = f"2.87Hz P={f28['sim_phase']:.1f}/-65 | 4.05Hz G={f4['sim_gain']:.2f}/1.22 P={f4['sim_phase']:.1f}/-100 ({f4['phase_err']:+.1f})"
            else:
                extra = f"ABORT={res.get('abort_reason', '?')}"
            print(f"  [{done:2d}/{len(tasks)}] {tag:26s} {mode:5s} ({res['wall_s']:5.1f}s) tot={res['total_score']:7.1f} | {extra}", flush=True)

    payload = {
        "elapsed_s": round(time.time() - t_all, 2),
        "cases": {tag: {m: {k: v for k, v in r.items() if k != "traces"} for m, r in mdict.items()} for tag, mdict in results.items()},
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[DONE] Saved {OUT_JSON} in {payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
