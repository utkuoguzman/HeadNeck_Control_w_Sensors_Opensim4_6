#!/usr/bin/env python3
"""Parallel 5-Seed Complex Ensemble FRF (EnsFRF) & Coherence Diagnostic on TRUBA.

Runs 1 noiseless + 5 noisy (seeds 42, 101, 202, 303, 404, scale=1.0) exact 15.8s
Bode simulations for APEO and LatEC (12 parallel sims total) using the latest
champion JSON, and computes:
  - Per-seed classic/total Bode scores
  - 5-seed complex Ensemble FRF H_ens(f_k) = mean_m H_m(f_k)
  - Trial-to-trial coherence gamma^2(f_k) = |mean_m H_m|^2 / mean_m |H_m|^2
"""
from __future__ import annotations

import argparse
import cmath
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util"), os.path.join(_ROOT, "unit_tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.run_kuo20dof_hyoid72_bode import run_kuo20_axis_worker

DEFAULT_CHAMP = os.path.join(_ROOT, "logs", "kuo20_coop_unified_champion.json")
OUT_JSON = os.path.join(_ROOT, "logs", "kuo20dof_ensfrf_5seed_summary.json")
SEEDS = (42, 101, 202, 303, 404)


def _to_pairs(params: Dict[str, Any]) -> List[Tuple[str, str]]:
    pairs = []
    for k, v in params.items():
        if isinstance(v, bool):
            pairs.append((k, "true" if v else "false"))
        elif isinstance(v, int):
            pairs.append((k, str(v)))
        else:
            pairs.append((k, f"{float(v):.15g}"))
    return pairs


def _compute_ens_frf(noiseless_res: Dict[str, Any], seed_res_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    freq_keys = list(noiseless_res["freq_results"].keys())
    per_freq: Dict[str, Any] = {}
    ens_gain_loss = 0.0
    ens_phase_loss = 0.0

    for fk in freq_keys:
        ref_f = noiseless_res["freq_results"][fk]
        tgt_g = float(ref_f["target_gain"])
        tgt_p = float(ref_f["target_phase"])

        hs: List[complex] = []
        for r in seed_res_list:
            fr = r["freq_results"][fk]
            hs.append(cmath.rect(float(fr["sim_gain"]), math.radians(float(fr["sim_phase"]))))

        h_ens = sum(hs) / float(len(hs))
        ens_gain = abs(h_ens)
        raw_ph = math.degrees(cmath.phase(h_ens))
        ph_err = ((raw_ph - tgt_p + 180.0) % 360.0) - 180.0
        db_err = 20.0 * math.log10(max(ens_gain, 1e-6) / tgt_g)
        g_pts = 100.0 * (db_err ** 2)
        p_pts = 1.0 * (ph_err ** 2)
        ens_gain_loss += g_pts
        ens_phase_loss += p_pts

        mean_pow = float(np.mean([abs(h) ** 2 for h in hs]))
        gamma2 = (ens_gain ** 2) / max(mean_pow, 1e-18)

        per_freq[fk] = {
            "freq_hz": float(ref_f["freq_hz"]),
            "noiseless_gain": float(ref_f["sim_gain"]),
            "noiseless_phase": float(ref_f["sim_phase"]),
            "target_gain": tgt_g,
            "target_phase": tgt_p,
            "ens_gain": round(ens_gain, 3),
            "ens_phase": round(tgt_p + ph_err, 2),
            "ens_gain_db_diff": round(db_err, 3),
            "ens_phase_err": round(ph_err, 2),
            "ens_gain_loss_pts": round(g_pts, 2),
            "ens_phase_loss_pts": round(p_pts, 2),
            "coherence_gamma2": round(gamma2, 4),
        }

    nl_classic = float(noiseless_res["classic_bode_score"])
    ens_classic = ens_gain_loss + ens_phase_loss
    seed_classics = [float(r["classic_bode_score"]) for r in seed_res_list]
    seed_totals = [float(r["total_score"]) for r in seed_res_list]

    return {
        "noiseless_classic": round(nl_classic, 2),
        "noiseless_total": round(float(noiseless_res["total_score"]), 2),
        "single_seed_classic_mean": round(float(np.mean(seed_classics)), 2),
        "single_seed_classic_min": round(float(np.min(seed_classics)), 2),
        "single_seed_classic_max": round(float(np.max(seed_classics)), 2),
        "single_seed_total_mean": round(float(np.mean(seed_totals)), 2),
        "single_seed_total_max": round(float(np.max(seed_totals)), 2),
        "single_seed_pct_vs_noiseless": round(100.0 * (float(np.mean(seed_classics)) - nl_classic) / max(nl_classic, 1e-9), 2),
        "ens5_classic": round(ens_classic, 2),
        "ens5_gain_loss_pts": round(ens_gain_loss, 2),
        "ens5_phase_loss_pts": round(ens_phase_loss, 2),
        "ens5_pct_vs_noiseless": round(100.0 * (ens_classic - nl_classic) / max(nl_classic, 1e-9), 2),
        "mean_coherence_gamma2": round(float(np.mean([v["coherence_gamma2"] for v in per_freq.values()])), 4),
        "per_freq": per_freq,
        "seeds": {
            str(s): {
                "classic": round(float(r["classic_bode_score"]), 2),
                "total": round(float(r["total_score"]), 2),
                "aborted": bool(r["aborted"]),
                "hf_noise_rms": float(r["hf_noise_rms"]),
            }
            for s, r in zip(SEEDS, seed_res_list)
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="TRUBA 5-Seed Complex EnsFRF (APEO + LatEC)")
    ap.add_argument("--champion-json", default=DEFAULT_CHAMP)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.champion_json, "r", encoding="utf-8") as f:
        champ = json.load(f)
    base_params = dict(champ.get("params", champ))

    jobs: List[Tuple[str, str, int, List[Tuple[str, str]], float]] = []
    for axis in ("APEO", "LatEC"):
        p_off = {**base_params, "enable_sensor_noise": False, "enable_motor_noise": False, "noise_scale": 1.0, "noise_seed": 42}
        jobs.append((f"{axis}_noiseless", axis, 0, _to_pairs(p_off), 15.0))
        for sd in SEEDS:
            p_on = {**base_params, "enable_sensor_noise": True, "enable_motor_noise": True, "noise_scale": 1.0, "noise_seed": int(sd)}
            jobs.append((f"{axis}_seed{sd}", axis, int(sd), _to_pairs(p_on), 15.0))

    if args.dry_run:
        print(
            f"[DRY-RUN OK] champion={args.champion_json} | jobs={len(jobs)} (APEO + LatEC x 1 noiseless + 5 seeds={SEEDS}) | "
            f"workers={args.workers} | tau_lead_pole={base_params.get('tau_lead_pole'):.4f}, Kp_mahony={base_params.get('Kp_mahony')}, c_oto_schur={base_params.get('c_oto_schur')}"
        )
        return 0

    t0 = time.time()
    print(f"[START EnsFRF5] champion={args.champion_json} jobs={len(jobs)} workers={args.workers}", flush=True)
    res_map: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(run_kuo20_axis_worker, (tag, axis, pairs, dur)): (tag, axis, sd)
            for tag, axis, sd, pairs, dur in jobs
        }
        for fut in as_completed(futs):
            tag, axis, sd = futs[fut]
            r = fut.result()
            res_map[tag] = r
            print(
                f"  [{tag:16s}] classic={r['classic_bode_score']:.2f} total={r['total_score']:.2f} "
                f"hf={r['hf_noise_rms']:.3f} aborted={r['aborted']} wall={r['wall_s']:.1f}s",
                flush=True,
            )

    axes_summary = {}
    for axis in ("APEO", "LatEC"):
        nl = res_map[f"{axis}_noiseless"]
        slist = [res_map[f"{axis}_seed{sd}"] for sd in SEEDS]
        s_sum = _compute_ens_frf(nl, slist)
        axes_summary[axis] = s_sum
        print(
            f"\n[ENSFRF SUMMARY {axis}] Noiseless={s_sum['noiseless_classic']:.2f} | "
            f"SingleSeedMean={s_sum['single_seed_classic_mean']:.2f} ({s_sum['single_seed_pct_vs_noiseless']:+.2f}%) | "
            f"EnsFRF5={s_sum['ens5_classic']:.2f} ({s_sum['ens5_pct_vs_noiseless']:+.2f}%) | "
            f"mean_gamma2={s_sum['mean_coherence_gamma2']:.4f}",
            flush=True,
        )
        for fk, vf in s_sum["per_freq"].items():
            print(
                f"  f={vf['freq_hz']:.4f}Hz: nl={vf['noiseless_gain']:.2f}/{vf['noiseless_phase']:.1f}d -> "
                f"ens5={vf['ens_gain']:.2f}/{vf['ens_phase']:.1f}d (db={vf['ens_gain_db_diff']:+.2f}, ph={vf['ens_phase_err']:+.1f}d) "
                f"gamma2={vf['coherence_gamma2']:.4f}",
                flush=True,
            )

    payload = {
        "champion_json": args.champion_json,
        "reflex_summary": champ.get("reflex_summary"),
        "cortical_summary": champ.get("cortical_summary"),
        "seeds": list(SEEDS),
        "wall_s": round(time.time() - t0, 2),
        "axes": axes_summary,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[DONE EnsFRF5] Saved {OUT_JSON} in {payload['wall_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
