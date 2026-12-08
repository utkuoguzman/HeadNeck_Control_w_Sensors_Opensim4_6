#!/usr/bin/env python3
"""1-wave local PitchMA + RollEC probe for bidirectional rFN D_sc softening on v2p1."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "SIMBODY_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODEL_V2P1 = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p1.osim")
SEED_JSON = os.path.join(_ROOT, "logs", "kuo20_v2p1_truba_gen02_snapshot.json")
OUT_JSON = os.path.join(_ROOT, "logs", "v2p1_rfn_tilt_reweighting_probe.json")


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


def _eval_one(args: Tuple[str, str, List[Tuple[str, str]], str]) -> Dict[str, Any]:
    tag, mode, overrides, pert_dur = args
    os.environ["KUO20_MODEL_PATH"] = MODEL_V2P1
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

    def mk(
        soft_dsc: float = 0.0,
        k_ton_rw=None,
        d_sc_rw=None,
        k_ccr_rw=None,
        d_ccr_rw=None,
        can_lead=None,
        tau_pm=None,
    ) -> Dict[str, Any]:
        p = dict(base_p)
        p["rfn_dsc_soften_frac"] = float(soft_dsc)
        if any(x is not None for x in (k_ton_rw, d_sc_rw, k_ccr_rw, d_ccr_rw)):
            mapper.solve_weights_into_params(
                p,
                k_ton_rw_xz=k_ton_rw,
                d_sc_rw_xz=d_sc_rw,
                k_ccr_rw_xz=k_ccr_rw,
                d_ccr_rw_xz=d_ccr_rw,
            )
        if can_lead is not None:
            p["rfn_canal_lead_add_s"] = float(can_lead)
        if tau_pm is not None:
            p["tau_premotor_ode"] = float(tau_pm)
        return p

    cases: List[Tuple[str, Dict[str, Any]]] = [
        ("T00_gen02_baseline",                mk(0.0)),
        ("T01_softDsc_0p50",                  mk(0.50)),
        ("T02_softDsc_0p80",                  mk(0.80)),
        ("T03_softDsc70_lowDscRw",            mk(0.70, d_sc_rw=[0.20, 0.80])),
        ("T04_softDsc70_zeroCanLead",         mk(0.70, d_sc_rw=[0.20, 1.50], can_lead=0.0)),
        ("T05_softDsc70_hiCCR_k25_8",         mk(0.70, d_sc_rw=[0.20, 1.50], k_ccr_rw=[25.0, 8.0], d_ccr_rw=[2.2, 2.0], can_lead=0.02)),
        ("T06_softDsc85_hiCCR_k35_12",        mk(0.85, d_sc_rw=[0.15, 0.80], k_ccr_rw=[35.0, 12.0], d_ccr_rw=[3.0, 2.5], can_lead=0.0)),
        ("T07_softDsc85_hiCCR45_lowDccr",     mk(0.85, d_sc_rw=[0.15, 0.50], k_ccr_rw=[45.0, 18.0], d_ccr_rw=[0.5, 0.5], can_lead=0.0)),
        ("T08_softDsc70_lowKton_hiCCR30",     mk(0.70, k_ton_rw=[1.0, 4.0], d_sc_rw=[0.20, 1.20], k_ccr_rw=[30.0, 10.0], d_ccr_rw=[1.5, 1.2], can_lead=0.0)),
        ("T09_softDsc80_hiCCR28_pm14ms",      mk(0.80, d_sc_rw=[0.15, 1.00], k_ccr_rw=[28.0, 10.0], d_ccr_rw=[2.0, 1.8], can_lead=0.0, tau_pm=0.014)),
    ]

    tasks = []
    for tag, p in cases:
        ovr = to_overrides(p)
        for mode in ("PitchMA", "RollEC"):
            tasks.append((tag, mode, ovr, "auto"))

    workers = min(20, len(tasks))
    print(f"[TILT PROBE] Running {len(tasks)} sims across {workers} workers...", flush=True)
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
            extra = ""
            if fk:
                last = fr[fk[-1]]
                extra = f"G={res['gain_loss_pts']:.0f}/P={res['phase_loss_pts']:.0f}/hf8={res['hf_gt8p5_rms_degs']:.2f} | topF({float(fk[-1]):.2f}Hz) G={last['sim_gain']:.2f}/{last['target_gain']:.2f} P={last['sim_phase']:.1f}/{last['target_phase']:.1f}"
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
