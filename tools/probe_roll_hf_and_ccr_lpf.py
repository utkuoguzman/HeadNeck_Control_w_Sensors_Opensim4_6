#!/usr/bin/env python3
"""1-wave 20-sim local probe testing Roll-only bushing damping + tau_rfn_ccr_filt_s LPF.

Uses TRUBA v2p1 gen 09 champion as baseline and pert_dur='fast' (12.5s) across 20 cores.
Tests PitchMA + RollEC across 8 combinations plus APEO/YawMA/LatEC cross-axis safety.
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

MODEL_V2P1 = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p1.osim")
MODEL_V2 = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
SEED_JSON = os.path.join(_ROOT, "logs", "kuo20_v2p1_truba_gen09_snapshot.json")
SCRATCH_DIR = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae\scratch\roll_hf_probe"
OUT_JSON = os.path.join(_ROOT, "logs", "v2p1_roll_hf_and_ccr_lpf_probe.json")

BUSH_NAMES = [
    "Spine_C7_Bushing", "C7_C6_Bushing", "C6_C5_Bushing", "C5_C4_Bushing",
    "C4_C3_Bushing", "C3_C2_Bushing", "C2_C1_Bushing", "C1_skull_Bushing",
]


def build_roll_bd_osim(roll_scale_vs_v2: float) -> str:
    """Copy v2p1.osim and set ONLY Roll (X-axis) bushing damping to roll_scale_vs_v2 * v2_damping."""
    if abs(roll_scale_vs_v2 - 0.15) < 1e-9:
        return MODEL_V2P1
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    out_path = os.path.join(SCRATCH_DIR, f"v2p1_rollBD_{int(round(roll_scale_vs_v2*100)):03d}.osim")
    # Read original v2 Roll damping values
    v2_root = ET.parse(MODEL_V2).getroot()
    v2_roll_d: Dict[str, float] = {}
    for bf in v2_root.findall(".//BushingForce"):
        bn = bf.attrib.get("name", "")
        if bn in BUSH_NAMES:
            rd = bf.find("rotational_damping")
            v2_roll_d[bn] = float(rd.text.split()[0])

    tree = ET.parse(MODEL_V2P1)
    root = tree.getroot()
    for bf in root.findall(".//BushingForce"):
        bn = bf.attrib.get("name", "")
        if bn in v2_roll_d:
            rd = bf.find("rotational_damping")
            vals = [float(v) for v in rd.text.split()]
            vals[0] = v2_roll_d[bn] * roll_scale_vs_v2
            rd.text = f"{vals[0]:.6g} {vals[1]:.6g} {vals[2]:.6g}"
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
    os.environ["KUO20_MODEL_PATH"] = MODEL_V2P1
    from scripts.optimize_5axis_bode_local import TensorBasisMapper
    mapper = TensorBasisMapper(model_path=MODEL_V2P1)

    seed = json.load(open(SEED_JSON, encoding="utf-8"))
    base_p = dict(seed["params"])

    def mk(tau_lpf: float = 0.0, k_ccr_rw=None, d_ccr_rw=None) -> Dict[str, Any]:
        p = dict(base_p)
        p["tau_rfn_ccr_filt_s"] = float(tau_lpf)
        if k_ccr_rw is not None or d_ccr_rw is not None:
            mapper.solve_weights_into_params(p, k_ccr_rw_xz=k_ccr_rw, d_ccr_rw_xz=d_ccr_rw)
        return p

    m_015 = build_roll_bd_osim(0.15)
    m_060 = build_roll_bd_osim(0.60)
    m_075 = build_roll_bd_osim(0.75)
    m_100 = build_roll_bd_osim(1.00)

    cases: List[Tuple[str, str, Dict[str, Any], Tuple[str, ...]]] = [
        ("L00_gen09_v2p1_base",           m_015, mk(0.0),                                         ("PitchMA", "RollEC")),
        ("L01_rollBD_0p60",               m_060, mk(0.0),                                         ("PitchMA", "RollEC")),
        ("L02_rollBD_1p00",               m_100, mk(0.0),                                         ("PitchMA", "RollEC", "APEO", "YawMA", "LatEC")),
        ("L03_ccrLPF_0p010",              m_015, mk(0.010),                                       ("PitchMA", "RollEC")),
        ("L04_ccrLPF_0p016",              m_015, mk(0.016),                                       ("PitchMA", "RollEC")),
        ("L05_rollBD0p75_LPF010",         m_075, mk(0.010),                                       ("PitchMA", "RollEC", "LatEC")),
        ("L06_rollBD0p75_LPF010_Kccr25",  m_075, mk(0.010, k_ccr_rw=[25.0, 4.0], d_ccr_rw=[1.8, 2.0]), ("PitchMA", "RollEC")),
        ("L07_rollBD1p00_LPF014_Kccr32",  m_100, mk(0.014, k_ccr_rw=[32.0, 5.0], d_ccr_rw=[2.2, 2.2]), ("PitchMA", "RollEC")),
    ]

    tasks = []
    for tag, osim_path, p, modes in cases:
        ovr = to_overrides(p)
        for mode in modes:
            tasks.append((tag, mode, osim_path, ovr, "fast"))

    workers = min(20, len(tasks))
    print(f"[ROLL-HF / CCR-LPF PROBE] Running {len(tasks)} sims across {workers} workers...", flush=True)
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
            if fk:
                last = fr[fk[-1]]
                extra = f"G={res['gain_loss_pts']:.0f}/P={res['phase_loss_pts']:.0f}/hf8={res['hf_gt8p5_rms_degs']:.2f}({res.get('hf_gt8p5_rel_pct',0):.0f}%) | topF({float(fk[-1]):.2f}Hz) G={last['sim_gain']:.2f}/{last['target_gain']:.2f} P={last['sim_phase']:.1f}/{last['target_phase']:.1f}"
            else:
                extra = f"ABORT={res.get('abort_reason','?')}"
            print(f"  [{done:2d}/{len(tasks)}] {tag:30s} {mode:7s} ({res['wall_s']:5.1f}s) tot={res['total_score']:7.1f} | {extra}", flush=True)

    payload = {
        "elapsed_s": round(time.time() - t_all, 2),
        "cases": {tag: {m: {k: v for k, v in r.items() if k != "traces"} for m, r in mdict.items()} for tag, mdict in results.items()},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[DONE] Saved {OUT_JSON} in {payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
