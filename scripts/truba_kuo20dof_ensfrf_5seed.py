#!/usr/bin/env python3
"""Parallel 5-Seed Complex Ensemble FRF (EnsFRF) & Voluntary 3D Ensemble Diagnostic on TRUBA.

Runs 1 noiseless + 5 noisy (seeds 42, 101, 202, 303, 404, scale=1.0) exact 15.8s
Bode simulations for all 3 axes (APEO, LatEC, YawMA) plus 18.0s 10-phase Voluntary 3D
attitude tracking (24 parallel sims total) using the latest champion JSON, and computes:
  - Per-seed classic/total Bode scores across all 3 axes
  - 5-seed complex Ensemble FRF H_ens(f_k) = mean_m H_m(f_k) & coherence gamma^2(f_k)
  - Per-seed & 5-seed ensemble-averaged Voluntary 3D steady-state error (SS EE) & crosstalk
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
from scripts.run_kuo20dof_hyoid96_full_suites import VOL_PHASES, run_voluntary_worker

DEFAULT_CHAMP = os.path.join(_ROOT, "logs", "kuo20_coop_unified_champion.json")
OUT_JSON = os.path.join(_ROOT, "logs", "kuo20dof_ensfrf_5seed_summary.json")
BODE_AXES = ("APEO", "LatEC", "YawMA")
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


def _dispatch_worker(job: Tuple[str, str, int, Dict[str, Any], float]) -> Dict[str, Any]:
    tag, suite, _sd, params_dict, dur = job
    if suite in BODE_AXES:
        return run_kuo20_axis_worker((tag, suite, _to_pairs(params_dict), dur))
    if suite == "VOL3D":
        return run_voluntary_worker({"ctrl_overrides": params_dict})
    raise ValueError(f"Unknown suite: {suite}")


def _vol_active_stats(res: Dict[str, Any]) -> Dict[str, float]:
    active = [p for p in res.get("phase_summaries", []) if int(p.get("id", -1)) >= 1]
    quiet = [p for p in res.get("phase_summaries", []) if int(p.get("id", -1)) == 0]
    if not active:
        return {"mean_ss_err_deg": float("nan"), "max_ss_err_deg": float("nan"), "max_xtalk_deg": float("nan"), "quiet_ss_err_deg": float("nan")}
    return {
        "mean_ss_err_deg": round(float(np.mean([float(p["ss_err_deg"]) for p in active])), 3),
        "max_ss_err_deg": round(float(np.max([float(p["ss_err_deg"]) for p in active])), 3),
        "max_xtalk_deg": round(float(np.max([float(p["max_xtalk_deg"]) for p in active])), 3),
        "quiet_ss_err_deg": round(float(quiet[0]["ss_err_deg"]), 3) if quiet else 0.0,
    }


def _compute_vol3d_ens(noiseless_res: Dict[str, Any], seed_res_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    nl_stats = _vol_active_stats(noiseless_res)
    seed_stats = [_vol_active_stats(r) for r in seed_res_list]
    nl_by_id = {int(p["id"]): p for p in noiseless_res.get("phase_summaries", [])}

    t_ref = np.asarray(noiseless_res["trace"]["t"], dtype=float)
    avg_seeds = [r for r in seed_res_list if not r.get("aborted") and len(r.get("trace", {}).get("t", [])) > 10]
    used_seeds = avg_seeds if avg_seeds else [r for r in seed_res_list if len(r.get("trace", {}).get("t", [])) > 10]

    ens_tr: Dict[str, np.ndarray] = {}
    sd_tr: Dict[str, np.ndarray] = {}
    for ax in ("pitch", "roll", "yaw"):
        rows = [
            np.interp(t_ref, np.asarray(r["trace"]["t"], dtype=float), np.asarray(r["trace"][ax], dtype=float))
            for r in used_seeds
        ]
        mat = np.vstack(rows)
        ens_tr[ax] = np.mean(mat, axis=0)
        sd_tr[ax] = np.std(mat, axis=0, ddof=1) if mat.shape[0] >= 2 else np.zeros_like(t_ref)

    per_phase: Dict[str, Any] = {}
    ens_active_errs: List[float] = []
    ens_active_xts: List[float] = []
    ens_active_sds: List[float] = []
    per_axis_errs: Dict[str, List[float]] = {"pitch": [], "roll": [], "yaw": []}
    nl_axis_errs: Dict[str, List[float]] = {"pitch": [], "roll": [], "yaw": []}
    ens_quiet_ss_err = 0.0

    for ph in VOL_PHASES:
        mask = (t_ref >= ph["t_start"]) & (t_ref <= ph["t_end"])
        if not np.any(mask):
            continue
        idx_mask = np.where(mask)[0]
        n_tail = max(1, min(25, len(idx_mask)))
        idx_tail = idx_mask[-n_tail:]
        ss_ens = {ax: round(float(np.mean(ens_tr[ax][idx_tail])), 2) for ax in ("pitch", "roll", "yaw")}
        tail_sd = {ax: round(float(np.mean(sd_tr[ax][idx_tail])), 3) for ax in ("pitch", "roll", "yaw")}

        pid = int(ph["id"])
        ax = ph["axis"]
        if ax:
            tgt = float(ph[f"{ax}_deg"])
            ens_err = round(abs(ss_ens[ax] - tgt), 2)
            ens_xt = round(max(
                abs(float(np.max(np.abs(ens_tr[other][mask]))))
                for other in ("pitch", "roll", "yaw") if other != ax
            ), 2)
            seed_errs_ph = []
            for r in seed_res_list:
                s_map = {int(p["id"]): p for p in r.get("phase_summaries", [])}
                if pid in s_map:
                    seed_errs_ph.append(float(s_map[pid]["ss_err_deg"]))
            nl_p = nl_by_id.get(pid, {})
            nl_err = float(nl_p.get("ss_err_deg", float("nan")))
            nl_xt = float(nl_p.get("max_xtalk_deg", float("nan")))

            ens_active_errs.append(ens_err)
            ens_active_xts.append(ens_xt)
            ens_active_sds.append(tail_sd[ax])
            per_axis_errs[ax].append(ens_err)
            if not math.isnan(nl_err):
                nl_axis_errs[ax].append(nl_err)

            per_phase[ph["name"]] = {
                "id": pid,
                "axis": ax,
                "target_deg": tgt,
                "noiseless_ss_deg": float(nl_p.get("ss_deg", float("nan"))),
                "noiseless_ss_err_deg": nl_err,
                "noiseless_max_xtalk_deg": nl_xt,
                "single_seed_ss_err_mean_deg": round(float(np.mean(seed_errs_ph)), 2) if seed_errs_ph else float("nan"),
                "single_seed_ss_err_max_deg": round(float(np.max(seed_errs_ph)), 2) if seed_errs_ph else float("nan"),
                "ens5_ss_deg": ss_ens[ax],
                "ens5_ss_err_deg": ens_err,
                "ens5_max_xtalk_deg": ens_xt,
                "intertrial_ss_sd_deg": tail_sd[ax],
            }
        else:
            ens_quiet_ss_err = round(max(abs(ss_ens[k]) for k in ss_ens), 3)

    nl_mean = nl_stats["mean_ss_err_deg"]
    single_means = [s["mean_ss_err_deg"] for s in seed_stats if not math.isnan(s["mean_ss_err_deg"])]
    ens_mean = round(float(np.mean(ens_active_errs)), 3) if ens_active_errs else float("nan")
    ens_max = round(float(np.max(ens_active_errs)), 3) if ens_active_errs else float("nan")

    return {
        "n_seeds_averaged": len(avg_seeds),
        "n_seeds_aborted": sum(1 for r in seed_res_list if r.get("aborted")),
        "noiseless_mean_ss_err_deg": nl_mean,
        "noiseless_max_ss_err_deg": nl_stats["max_ss_err_deg"],
        "noiseless_max_xtalk_deg": nl_stats["max_xtalk_deg"],
        "noiseless_quiet_ss_err_deg": nl_stats["quiet_ss_err_deg"],
        "single_seed_mean_ss_err_mean_deg": round(float(np.mean(single_means)), 3) if single_means else float("nan"),
        "single_seed_mean_ss_err_min_deg": round(float(np.min(single_means)), 3) if single_means else float("nan"),
        "single_seed_mean_ss_err_max_deg": round(float(np.max(single_means)), 3) if single_means else float("nan"),
        "single_seed_pct_vs_noiseless": round(100.0 * (float(np.mean(single_means)) - nl_mean) / max(nl_mean, 1e-9), 2) if single_means else float("nan"),
        "ens5_mean_ss_err_deg": ens_mean,
        "ens5_max_ss_err_deg": ens_max,
        "ens5_max_xtalk_deg": round(float(np.max(ens_active_xts)), 2) if ens_active_xts else float("nan"),
        "ens5_quiet_ss_err_deg": ens_quiet_ss_err,
        "ens5_pct_vs_noiseless": round(100.0 * (ens_mean - nl_mean) / max(nl_mean, 1e-9), 2),
        "ens5_mean_intertrial_ss_sd_deg": round(float(np.mean(ens_active_sds)), 3) if ens_active_sds else float("nan"),
        "per_axis_mean_ss_err_deg": {
            ax: {
                "noiseless": round(float(np.mean(nl_axis_errs[ax])), 3) if nl_axis_errs[ax] else float("nan"),
                "ens5": round(float(np.mean(per_axis_errs[ax])), 3) if per_axis_errs[ax] else float("nan"),
            }
            for ax in ("pitch", "roll", "yaw")
        },
        "per_phase": per_phase,
        "seeds": {
            str(s): {
                "mean_ss_err_deg": st["mean_ss_err_deg"],
                "max_ss_err_deg": st["max_ss_err_deg"],
                "max_xtalk_deg": st["max_xtalk_deg"],
                "quiet_ss_err_deg": st["quiet_ss_err_deg"],
                "aborted": bool(r.get("aborted", False)),
                "abort_reason": str(r.get("abort_reason", "")),
                "wall_s": float(r.get("wall_s", 0.0)),
            }
            for s, r, st in zip(SEEDS, seed_res_list, seed_stats)
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="TRUBA 5-Seed Complex EnsFRF (APEO, LatEC, YawMA) + Voluntary 3D Ensemble")
    ap.add_argument("--champion-json", default=DEFAULT_CHAMP)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.champion_json, "r", encoding="utf-8") as f:
        champ = json.load(f)
    base_params = dict(champ.get("params", champ))

    jobs: List[Tuple[str, str, int, Dict[str, Any], float]] = []
    for suite in BODE_AXES + ("VOL3D",):
        dur = 15.0 if suite in BODE_AXES else 18.0
        p_off = {**base_params, "enable_sensor_noise": False, "enable_motor_noise": False, "noise_scale": 1.0, "noise_seed": 42}
        jobs.append((f"{suite}_noiseless", suite, 0, p_off, dur))
        for sd in SEEDS:
            p_on = {**base_params, "enable_sensor_noise": True, "enable_motor_noise": True, "noise_scale": 1.0, "noise_seed": int(sd)}
            jobs.append((f"{suite}_seed{sd}", suite, int(sd), p_on, dur))

    if args.dry_run:
        print(
            f"[DRY-RUN OK] champion={args.champion_json} | jobs={len(jobs)} "
            f"((APEO, LatEC, YawMA, VOL3D) x 1 noiseless + 5 seeds={SEEDS}) | "
            f"workers={args.workers} | tau_lead_pole={base_params.get('tau_lead_pole'):.4f}, Kp_mahony={base_params.get('Kp_mahony')}, c_oto_schur={base_params.get('c_oto_schur')}"
        )
        return 0

    t0 = time.time()
    print(f"[START EnsFRF5+VOL3D] champion={args.champion_json} jobs={len(jobs)} workers={args.workers}", flush=True)
    res_map: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_dispatch_worker, job): job[:3] for job in jobs}
        for fut in as_completed(futs):
            tag, suite, _sd = futs[fut]
            r = fut.result()
            res_map[tag] = r
            if suite in BODE_AXES:
                print(
                    f"  [{tag:16s}] classic={r['classic_bode_score']:.2f} total={r['total_score']:.2f} "
                    f"hf={r['hf_noise_rms']:.3f} aborted={r['aborted']} wall={r['wall_s']:.1f}s",
                    flush=True,
                )
            else:
                vs = _vol_active_stats(r)
                print(
                    f"  [{tag:16s}] mean_ss_err={vs['mean_ss_err_deg']:.2f}d max_ss_err={vs['max_ss_err_deg']:.2f}d "
                    f"xtalk={vs['max_xtalk_deg']:.2f}d aborted={r['aborted']} wall={r['wall_s']:.1f}s",
                    flush=True,
                )

    axes_summary = {}
    for axis in BODE_AXES:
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
        for _fk, vf in s_sum["per_freq"].items():
            print(
                f"  f={vf['freq_hz']:.4f}Hz: nl={vf['noiseless_gain']:.2f}/{vf['noiseless_phase']:.1f}d -> "
                f"ens5={vf['ens_gain']:.2f}/{vf['ens_phase']:.1f}d (db={vf['ens_gain_db_diff']:+.2f}, ph={vf['ens_phase_err']:+.1f}d) "
                f"gamma2={vf['coherence_gamma2']:.4f}",
                flush=True,
            )

    vol_summary = _compute_vol3d_ens(
        res_map["VOL3D_noiseless"],
        [res_map[f"VOL3D_seed{sd}"] for sd in SEEDS],
    )
    print(
        f"\n[VOL3D ENSEMBLE SUMMARY] NoiselessMeanSS={vol_summary['noiseless_mean_ss_err_deg']:.2f}d | "
        f"SingleSeedMeanSS={vol_summary['single_seed_mean_ss_err_mean_deg']:.2f}d ({vol_summary['single_seed_pct_vs_noiseless']:+.2f}%) | "
        f"Ens5MeanSS={vol_summary['ens5_mean_ss_err_deg']:.2f}d ({vol_summary['ens5_pct_vs_noiseless']:+.2f}%) | "
        f"Ens5MaxSS={vol_summary['ens5_max_ss_err_deg']:.2f}d | "
        f"Ens5MaxXtalk={vol_summary['ens5_max_xtalk_deg']:.2f}d | "
        f"InterTrialSD={vol_summary['ens5_mean_intertrial_ss_sd_deg']:.2f}d",
        flush=True,
    )
    for ax_name, ax_d in vol_summary["per_axis_mean_ss_err_deg"].items():
        print(f"  axis={ax_name:5s}: nl_mean={ax_d['noiseless']:.2f}d -> ens5_mean={ax_d['ens5']:.2f}d", flush=True)
    for p_name, pv in vol_summary["per_phase"].items():
        print(
            f"  {p_name:24s} tgt={pv['target_deg']:+5.1f}d | nl_err={pv['noiseless_ss_err_deg']:4.2f}d | "
            f"seed_mean={pv['single_seed_ss_err_mean_deg']:4.2f}d | ens5_err={pv['ens5_ss_err_deg']:4.2f}d "
            f"(sd={pv['intertrial_ss_sd_deg']:.2f}d, xtalk={pv['ens5_max_xtalk_deg']:.2f}d)",
            flush=True,
        )

    payload = {
        "champion_json": args.champion_json,
        "reflex_summary": champ.get("reflex_summary"),
        "cortical_summary": champ.get("cortical_summary"),
        "seeds": list(SEEDS),
        "wall_s": round(time.time() - t0, 2),
        "axes": axes_summary,
        "voluntary_3d": vol_summary,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[DONE EnsFRF5] Saved {OUT_JSON} in {payload['wall_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
