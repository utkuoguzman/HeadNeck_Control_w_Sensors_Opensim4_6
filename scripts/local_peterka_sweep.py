#!/usr/bin/env python3
"""Local 5-axis Bode diagnosis, 2D Peterka sweep, and 1D sensitivity analysis.

Runs locally in Mode 4 (premotor_allocator_mode=4) using `run_kuo20_axis_worker`
across three sequential phases (default pert_dur=9.7s, matching bode_dur_s=10.5s):
  --phase baseline : 5-axis OFF vs ON_default comparison + per-frequency breakdown
  --phase grid     : 3x3 grid over (rfn_vcr_boost_gain, rfn_ccr_soften_frac)
  --phase sens     : Lean 1D sensitivity sweep (20 jobs) around best grid point
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.run_kuo20dof_hyoid72_bode import run_kuo20_axis_worker

DEFAULT_CHAMP = Path(_ROOT) / "logs" / "kuo20_coop_m4night_final_champion.json"
BASELINE_JSON = Path(_ROOT) / "logs" / "local_peterka_sweep_baseline.json"
GRID_JSON = Path(_ROOT) / "logs" / "local_peterka_sweep_grid.json"
SENS_JSON = Path(_ROOT) / "logs" / "local_peterka_sweep_sens.json"
QUICK_V2_JSON = Path(_ROOT) / "logs" / "local_peterka_sweep_quick_v2.json"
CANAL_LEAD_JSON = Path(_ROOT) / "logs" / "local_peterka_sweep_canal_lead.json"
CCR_DAMP_JSON = Path(_ROOT) / "logs" / "local_peterka_sweep_ccr_damp.json"
DECOUPLED_V3_JSON = Path(_ROOT) / "logs" / "local_peterka_sweep_decoupled_v3.json"
V4_PSC_JSON = Path(_ROOT) / "logs" / "local_peterka_sweep_v4_psc.json"
V5_CLEAN_JSON = Path(_ROOT) / "logs" / "local_peterka_sweep_v5_clean.json"

ALL_AXES = ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC")

MODE4_DEFAULTS = {
    "premotor_allocator_mode": 4,
    "tau_premotor_ode": 0.005,
    "gamma_premotor_ode": 3.0,
    "tau_gf_ode": 0.005,
}

OPTION2_DEFAULTS = {
    "rfn_reweight_tau_s": 0.60,
    "rfn_tilt_sigma_rad": 0.022,
    "rfn_lin_acc_weight": 0.0040,
    "rfn_vcr_boost_gain": 2.0,
    "rfn_ccr_soften_frac": 0.35,
}


def _load_base_params(champ_path: Path) -> Dict[str, Any]:
    data = json.loads(champ_path.read_text(encoding="utf-8"))
    params = dict(data.get("params", data))
    params.update(MODE4_DEFAULTS)
    return params


def _dict_to_cli_ovr(params: Dict[str, Any]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for k, v in params.items():
        if isinstance(v, bool):
            out.append((k, "true" if v else "false"))
        elif k == "premotor_allocator_mode":
            out.append((k, str(int(v))))
        elif isinstance(v, (int, float)):
            out.append((k, f"{float(v):.12g}"))
    return out


def _eval_worker(job: Tuple[str, str, Dict[str, Any], float]) -> Dict[str, Any]:
    tag, mode, params, pert_dur = job
    ovr = _dict_to_cli_ovr(params)
    return run_kuo20_axis_worker((tag, mode, ovr, float(pert_dur)))


def _run_pool_logged(
    jobs: List[Tuple[str, str, Dict[str, Any], float]],
    workers: int,
    label: str,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    n_tot = len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_eval_worker, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            results.append(r)
            print(
                f"  [{label} {done:>2}/{n_tot}] {r['tag']:<28} "
                f"score={r['total_score']:>8.1f} (G={r['gain_loss_pts']:>7.1f}/P={r['phase_loss_pts']:>6.1f}) "
                f"wall={r['wall_s']:>5.1f}s{' ABRT' if r['aborted'] else ''}",
                flush=True,
            )
    return results


def _print_freq_breakdown(title: str, res: Dict[str, Any]) -> None:
    print(f"\n--- {title} (total={res['total_score']:.2f}, gain={res['gain_loss_pts']:.2f}, "
          f"phase={res['phase_loss_pts']:.2f}, hf_rms={res['hf_noise_rms']:.3f}, "
          f"xt={res['pitch_crosstalk_penalty']:.2f}, aborted={res['aborted']}) ---")
    fdict = res.get("freq_results", {})
    if not fdict:
        print("  (no freq_results; abort reason:", res.get("abort_reason", ""), ")")
        return
    print(f"  {'f(Hz)':>7} {'simG':>8} {'tgtG':>8} {'G_pts':>9} {'simPh':>8} {'tgtPh':>8} {'phErr':>8} {'P_pts':>9}")
    for fk in sorted(fdict.keys(), key=lambda x: float(x)):
        row = fdict[fk]
        print(
            f"  {row['freq_hz']:>7.3f} {row['sim_gain']:>8.3f} {row['target_gain']:>8.3f} "
            f"{row['gain_loss_pts']:>9.2f} {row['sim_phase']:>8.2f} {row['target_phase']:>8.2f} "
            f"{row['phase_err']:>8.2f} {row['phase_loss_pts']:>9.2f}"
        )


def _top_freq_contributors(res: Dict[str, Any], n: int = 3) -> List[Tuple[float, str, float, str]]:
    fdict = res.get("freq_results", {})
    items = []
    for _, row in fdict.items():
        g = float(row["gain_loss_pts"])
        p = float(row["phase_loss_pts"])
        tot = g + p
        items.append((tot, float(row["freq_hz"]), g, p, float(row["sim_gain"]), float(row["target_gain"]), float(row["phase_err"])))
    items.sort(reverse=True)
    out = []
    for tot, fhz, g, p, sg, tg, pe in items[:n]:
        dom = "G" if g >= p else "P"
        detail = f"G={g:.0f} ({sg:.2f} vs {tg:.2f}), P={p:.0f} (err={pe:+.1f}deg)"
        out.append((fhz, dom, tot, detail))
    return out


def run_baseline(base_params: Dict[str, Any], workers: int, pert_dur: float) -> int:
    t0 = time.time()
    p_off = dict(base_params)
    p_off.update(OPTION2_DEFAULTS)
    p_off["rfn_vcr_boost_gain"] = 0.0
    p_off["rfn_ccr_soften_frac"] = 0.0

    p_on = dict(base_params)
    p_on.update(OPTION2_DEFAULTS)

    jobs: List[Tuple[str, str, Dict[str, Any], float]] = []
    for label, prm in (("OFF", p_off), ("ON_default", p_on)):
        for md in ALL_AXES:
            jobs.append((f"{label}_{md}", md, prm, pert_dur))

    print(f"[BASELINE] Launching {len(jobs)} jobs (pert_dur={pert_dur}s, workers={workers})...", flush=True)
    results = _run_pool_logged(jobs, workers, "BASE")
    by_tag = {r["tag"]: r for r in results}

    print(f"\n=== BASELINE 5-AXIS COMPARISON (pert_dur={pert_dur}s, dur={0.8 + pert_dur:.1f}s) ===")
    print(f"{'Tag':<10} {'Axis':<9} {'Total':>10} {'GainPts':>10} {'PhasePts':>10} {'HF_rms':>8} {'XT_pen':>9} {'Abrt':>6}")
    for label in ("OFF", "ON_default"):
        for md in ALL_AXES:
            r = by_tag[f"{label}_{md}"]
            print(
                f"{label:<10} {md:<9} {r['total_score']:>10.2f} {r['gain_loss_pts']:>10.2f} "
                f"{r['phase_loss_pts']:>10.2f} {r['hf_noise_rms']:>8.3f} "
                f"{r['pitch_crosstalk_penalty']:>9.2f} {str(r['aborted']):>6}"
            )

    for md in ("PitchMA", "RollEC", "APEO"):
        _print_freq_breakdown(f"ON_default {md}", by_tag[f"ON_default_{md}"])

    payload = {
        "phase": "baseline",
        "pert_dur": pert_dur,
        "wall_s": round(time.time() - t0, 2),
        "by_tag": by_tag,
    }
    BASELINE_JSON.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE baseline] Saved {BASELINE_JSON} (wall={time.time() - t0:.1f}s)")
    return 0


def run_grid(base_params: Dict[str, Any], workers: int, pert_dur: float) -> int:
    t0 = time.time()
    boosts = [1.0, 2.5, 4.0]
    softens = [0.15, 0.45, 0.70]
    jobs: List[Tuple[str, str, Dict[str, Any], float]] = []
    grid_meta: Dict[str, Tuple[float, float]] = {}

    for g_vcr in boosts:
        for f_ccr in softens:
            prm = dict(base_params)
            prm.update(OPTION2_DEFAULTS)
            prm["rfn_vcr_boost_gain"] = float(g_vcr)
            prm["rfn_ccr_soften_frac"] = float(f_ccr)
            key = f"g{g_vcr:.1f}_f{f_ccr:.2f}"
            grid_meta[key] = (g_vcr, f_ccr)
            for md in ("PitchMA", "RollEC"):
                jobs.append((f"{key}__{md}", md, prm, pert_dur))

    print(f"[GRID] Launching {len(jobs)} jobs (3x3 PitchMA+RollEC, pert_dur={pert_dur}s, workers={workers})...", flush=True)
    results = _run_pool_logged(jobs, workers, "GRID")
    by_tag = {r["tag"]: r for r in results}

    rows = []
    for key, (g_vcr, f_ccr) in grid_meta.items():
        rp = by_tag[f"{key}__PitchMA"]
        rr = by_tag[f"{key}__RollEC"]
        p_tot = float(rp["total_score"])
        r_tot = float(rr["total_score"])
        rows.append({
            "key": key,
            "rfn_vcr_boost_gain": g_vcr,
            "rfn_ccr_soften_frac": f_ccr,
            "PitchMA_total": p_tot,
            "PitchMA_gain": float(rp["gain_loss_pts"]),
            "PitchMA_phase": float(rp["phase_loss_pts"]),
            "PitchMA_hf": float(rp["hf_noise_rms"]),
            "PitchMA_aborted": bool(rp["aborted"]),
            "RollEC_total": r_tot,
            "RollEC_gain": float(rr["gain_loss_pts"]),
            "RollEC_phase": float(rr["phase_loss_pts"]),
            "RollEC_hf": float(rr["hf_noise_rms"]),
            "RollEC_aborted": bool(rr["aborted"]),
            "sum_PR": round(p_tot + r_tot, 2),
            "max_hf": round(max(float(rp["hf_noise_rms"]), float(rr["hf_noise_rms"])), 3),
        })
    rows.sort(key=lambda r: r["sum_PR"])

    print(f"\n=== 3x3 PETERKA BOOST x SOFTEN GRID (pert_dur={pert_dur}s) ===")
    print(f"{'g_vcr':>6} {'f_ccr':>6} {'PitchMA [G/P]':>24} {'RollEC [G/P]':>24} {'Sum(P+R)':>10} {'maxHF':>7} {'Abrt':>5}")
    for row in rows:
        p_str = f"{row['PitchMA_total']:8.1f} [{row['PitchMA_gain']:.0f}/{row['PitchMA_phase']:.0f}]"
        r_str = f"{row['RollEC_total']:8.1f} [{row['RollEC_gain']:.0f}/{row['RollEC_phase']:.0f}]"
        abrt = row["PitchMA_aborted"] or row["RollEC_aborted"]
        print(f"{row['rfn_vcr_boost_gain']:>6.1f} {row['rfn_ccr_soften_frac']:>6.2f} {p_str:>24} {r_str:>24} {row['sum_PR']:>10.1f} {row['max_hf']:>7.3f} {str(abrt):>5}")

    best = rows[0]
    payload = {
        "phase": "grid",
        "pert_dur": pert_dur,
        "wall_s": round(time.time() - t0, 2),
        "best_g_vcr": best["rfn_vcr_boost_gain"],
        "best_f_ccr": best["rfn_ccr_soften_frac"],
        "rows_sorted": rows,
        "by_tag": by_tag,
    }
    GRID_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE grid] Best=(g_vcr={best['rfn_vcr_boost_gain']}, f_ccr={best['rfn_ccr_soften_frac']}), "
          f"Sum={best['sum_PR']:.1f} | Saved {GRID_JSON} (wall={time.time() - t0:.1f}s)")
    return 0


def run_sens(base_params: Dict[str, Any], workers: int, pert_dur: float) -> int:
    t0 = time.time()
    center_prm = dict(base_params)
    center_prm.update(OPTION2_DEFAULTS)
    if GRID_JSON.exists():
        grid = json.loads(GRID_JSON.read_text(encoding="utf-8"))
        center_prm["rfn_vcr_boost_gain"] = float(grid["best_g_vcr"])
        center_prm["rfn_ccr_soften_frac"] = float(grid["best_f_ccr"])
        print(f"[SENS] Center loaded from grid best: g_vcr={center_prm['rfn_vcr_boost_gain']}, "
              f"f_ccr={center_prm['rfn_ccr_soften_frac']}", flush=True)
    else:
        print("[SENS] Warning: GRID_JSON missing, using OPTION2_DEFAULTS center.", flush=True)

    def _clamp(v: float, lo: float, hi: float) -> float:
        return min(hi, max(lo, v))

    specs: List[Tuple[str, str, float]] = [
        ("rfn_tilt_sigma_rad__low",  "rfn_tilt_sigma_rad", 0.014),
        ("rfn_reweight_tau_s__low",  "rfn_reweight_tau_s", 0.25),
        ("rfn_reweight_tau_s__high", "rfn_reweight_tau_s", 1.20),
        ("rfn_lin_acc_weight__low",  "rfn_lin_acc_weight", 0.0015),
        ("omega_sc__high",           "omega_sc",           _clamp(float(center_prm["omega_sc"]) * 1.45, 0.05, 8.0)),
        ("beta_musc_sc__high",       "beta_musc_sc",       _clamp(float(center_prm["beta_musc_sc"]) * 1.45, -1.0, 4.0)),
        ("alpha_grav_ton__high",     "alpha_grav_ton",     float(center_prm["alpha_grav_ton"]) * 1.35),
        ("ki_grav_ton__high",        "ki_grav_ton",        float(center_prm["ki_grav_ton"]) * 1.50),
        ("c_disc_ccr__low",          "c_disc_ccr",         float(center_prm["c_disc_ccr"]) * 0.65),
    ]

    variants: List[Tuple[str, str, float, float, Dict[str, Any]]] = [("base", "center", 0.0, 0.0, center_prm)]
    for vtag, pname, val in specs:
        cval = float(center_prm[pname])
        vp = dict(center_prm)
        vp[pname] = float(val)
        variants.append((vtag, pname, cval, float(val), vp))

    jobs: List[Tuple[str, str, Dict[str, Any], float]] = []
    for vtag, _, _, _, vp in variants:
        for md in ("PitchMA", "RollEC"):
            jobs.append((f"{vtag}__{md}", md, vp, pert_dur))
    # Plus base & omega_sc__high on APEO (20 jobs total = 2 waves on 10 workers)
    jobs.append(("base__APEO", "APEO", center_prm, pert_dur))
    omega_vp = next(vp for vtag, _, _, _, vp in variants if vtag == "omega_sc__high")
    jobs.append(("omega_sc__high__APEO", "APEO", omega_vp, pert_dur))

    print(f"[SENS] Launching {len(jobs)} jobs (lean 1D sensitivity, pert_dur={pert_dur}s, workers={workers})...", flush=True)
    results = _run_pool_logged(jobs, workers, "SENS")
    by_tag = {r["tag"]: r for r in results}

    base_p = float(by_tag["base__PitchMA"]["total_score"])
    base_r = float(by_tag["base__RollEC"]["total_score"])
    base_a = float(by_tag["base__APEO"]["total_score"])

    print(f"\n=== LEAN 1D SENSITIVITY AROUND (g_vcr={center_prm['rfn_vcr_boost_gain']}, f_ccr={center_prm['rfn_ccr_soften_frac']}) ===")
    print(f"Base: PitchMA={base_p:.1f} [G={by_tag['base__PitchMA']['gain_loss_pts']:.0f}/P={by_tag['base__PitchMA']['phase_loss_pts']:.0f}], "
          f"RollEC={base_r:.1f} [G={by_tag['base__RollEC']['gain_loss_pts']:.0f}/P={by_tag['base__RollEC']['phase_loss_pts']:.0f}], "
          f"APEO={base_a:.1f} [G={by_tag['base__APEO']['gain_loss_pts']:.0f}/P={by_tag['base__APEO']['phase_loss_pts']:.0f}]")
    print(f"\n{'Param & Side':<26} {'Val':>9} {'PitchMA':>9} {'dPitch':>9} {'RollEC':>9} {'dRoll':>9} {'APEO':>9} {'dAPEO':>9} {'Abrt':>5}")

    best_tag = "base"
    best_sum_pr = base_p + base_r
    sens_rows = []
    for vtag, pname, cval, val, _ in variants[1:]:
        rp = by_tag[f"{vtag}__PitchMA"]
        rr = by_tag[f"{vtag}__RollEC"]
        ra = by_tag.get(f"{vtag}__APEO")
        pt, rt = float(rp["total_score"]), float(rr["total_score"])
        dp, dr = pt - base_p, rt - base_r
        if ra is not None:
            at = float(ra["total_score"])
            da_s = f"{at - base_a:>+9.1f}"
            at_s = f"{at:>9.1f}"
            da_v = round(at - base_a, 2)
        else:
            at = None
            da_s = f"{'--':>9}"
            at_s = f"{'--':>9}"
            da_v = None
        abrt = bool(rp["aborted"] or rr["aborted"] or (ra["aborted"] if ra else False))
        print(f"{vtag:<26} {val:>9.4g} {pt:>9.1f} {dp:>+9.1f} {rt:>9.1f} {dr:>+9.1f} {at_s} {da_s} {str(abrt):>5}")
        if (not abrt) and (pt + rt < best_sum_pr):
            best_sum_pr = pt + rt
            best_tag = vtag
        sens_rows.append({
            "tag": vtag, "param": pname, "center_val": cval, "val": val,
            "PitchMA": pt, "dPitch": round(dp, 2),
            "RollEC": rt, "dRoll": round(dr, 2),
            "APEO": at, "dAPEO": da_v,
            "aborted": abrt,
        })

    print(f"\n=== TOP-3 FREQUENCY ERROR CONTRIBUTORS FOR BEST POINT ({best_tag}) ===")
    for md in ("PitchMA", "RollEC"):
        r = by_tag[f"{best_tag}__{md}"]
        print(f"  {md} (total={r['total_score']:.1f}, gain={r['gain_loss_pts']:.1f}, phase={r['phase_loss_pts']:.1f}, hf={r['hf_noise_rms']:.3f}):")
        for fhz, dom, tot, detail in _top_freq_contributors(r, n=3):
            print(f"    f={fhz:.4f} Hz ({dom}): {tot:8.1f} pts | {detail}")
    ra_best = by_tag.get(f"{best_tag}__APEO") or by_tag["base__APEO"]
    print(f"  {ra_best['tag']} (total={ra_best['total_score']:.1f}, gain={ra_best['gain_loss_pts']:.1f}, phase={ra_best['phase_loss_pts']:.1f}, hf={ra_best['hf_noise_rms']:.3f}):")
    for fhz, dom, tot, detail in _top_freq_contributors(ra_best, n=3):
        print(f"    f={fhz:.4f} Hz ({dom}): {tot:8.1f} pts | {detail}")

    payload = {
        "phase": "sens",
        "pert_dur": pert_dur,
        "wall_s": round(time.time() - t0, 2),
        "center": {
            "rfn_vcr_boost_gain": center_prm["rfn_vcr_boost_gain"],
            "rfn_ccr_soften_frac": center_prm["rfn_ccr_soften_frac"],
            "base_PitchMA": base_p,
            "base_RollEC": base_r,
            "base_APEO": base_a,
        },
        "best_tag": best_tag,
        "sens_rows": sens_rows,
        "by_tag": by_tag,
    }
    SENS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE sens] Saved {SENS_JSON} (wall={time.time() - t0:.1f}s)")
    return 0


def run_quick_v2(base_params: Dict[str, Any], workers: int, pert_dur: float) -> int:
    t0 = time.time()
    configs = [
        ("v2_def",        2.0, 0.35, ("APEO", "LatEC", "PitchMA", "RollEC")),
        ("v2_g1.2_f0.55", 1.2, 0.55, ("PitchMA", "RollEC")),
        ("v2_g3.5_f0.55", 3.5, 0.55, ("PitchMA", "RollEC")),
        ("v2_g3.5_f0.70", 3.5, 0.70, ("PitchMA", "RollEC")),
    ]
    jobs: List[Tuple[str, str, Dict[str, Any], float]] = []
    for cfg_name, g_vcr, f_ccr, axes in configs:
        prm = dict(base_params)
        prm.update(OPTION2_DEFAULTS)
        prm["rfn_vcr_boost_gain"] = g_vcr
        prm["rfn_ccr_soften_frac"] = f_ccr
        for md in axes:
            jobs.append((f"{cfg_name}__{md}", md, prm, pert_dur))

    print(f"[QUICK_V2] Launching {len(jobs)} jobs (pert_dur={pert_dur}s, workers={workers})...", flush=True)
    results = _run_pool_logged(jobs, workers, "QV2")
    by_tag = {r["tag"]: r for r in results}

    print(f"\n=== QUICK_V2 VESTIBULAR DAMPING + UNBOOSTED INTEGRAL (pert_dur={pert_dur}s) ===")
    print(f"{'Config':<16} {'Axis':<9} {'Total':>10} {'GainPts':>10} {'PhasePts':>10} {'HF_rms':>8} {'XT_pen':>9} {'Abrt':>6}")
    for cfg_name, g_vcr, f_ccr, axes in configs:
        for md in axes:
            r = by_tag[f"{cfg_name}__{md}"]
            print(
                f"{cfg_name:<16} {md:<9} {r['total_score']:>10.2f} {r['gain_loss_pts']:>10.2f} "
                f"{r['phase_loss_pts']:>10.2f} {r['hf_noise_rms']:>8.3f} "
                f"{r['pitch_crosstalk_penalty']:>9.2f} {str(r['aborted']):>6}"
            )

    best_p_tag = min((f"{c[0]}__PitchMA" for c in configs if "PitchMA" in c[3]), key=lambda k: float(by_tag[k]["total_score"]))
    best_r_tag = min((f"{c[0]}__RollEC" for c in configs if "RollEC" in c[3]), key=lambda k: float(by_tag[k]["total_score"]))
    _print_freq_breakdown(f"Best PitchMA ({best_p_tag})", by_tag[best_p_tag])
    _print_freq_breakdown(f"Best RollEC ({best_r_tag})", by_tag[best_r_tag])

    payload = {
        "phase": "quick_v2",
        "pert_dur": pert_dur,
        "wall_s": round(time.time() - t0, 2),
        "best_pitchma_tag": best_p_tag,
        "best_rollec_tag": best_r_tag,
        "by_tag": by_tag,
    }
    QUICK_V2_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE quick_v2] Saved {QUICK_V2_JSON} (wall={time.time() - t0:.1f}s)")
    return 0


def run_canal_lead(base_params: Dict[str, Any], workers: int, pert_dur: float) -> int:
    t0 = time.time()
    configs: List[Tuple[str, Dict[str, float]]] = [
        ("cl_z015",         {"z_sc": 0.15}),
        ("cl_z035",         {"z_sc": 0.35}),
        ("cl_p6_z015",      {"p_sc": 6.0, "z_sc": 0.15}),
        ("cl_p3_z025_zccr", {"p_sc": 3.0, "z_sc": 0.25, "z_ccr": 0.08}),
        ("cl_p3_z025_cin",  {"p_sc": 3.0, "z_sc": 0.25, "c_inert_sc": 0.55}),
    ]
    jobs: List[Tuple[str, str, Dict[str, Any], float]] = []
    for cfg_name, ov in configs:
        prm = dict(base_params)
        prm.update(OPTION2_DEFAULTS)
        prm["rfn_vcr_boost_gain"] = 1.2
        prm["rfn_ccr_soften_frac"] = 0.55
        prm.update(ov)
        for md in ("PitchMA", "RollEC"):
            jobs.append((f"{cfg_name}__{md}", md, prm, pert_dur))

    print(f"[CANAL_LEAD] Launching {len(jobs)} jobs (anchored g_vcr=1.2, f_ccr=0.55, pert_dur={pert_dur}s, workers={workers})...", flush=True)
    results = _run_pool_logged(jobs, workers, "CL")
    by_tag = {r["tag"]: r for r in results}

    print(f"\n=== CANAL LEAD SWEEP (pert_dur={pert_dur}s) ===")
    print(f"{'Config':<18} {'Axis':<9} {'Total':>10} {'GainPts':>10} {'PhasePts':>10} {'HF_rms':>8} {'XT_pen':>9} {'Abrt':>6}")
    for cfg_name, _ in configs:
        for md in ("PitchMA", "RollEC"):
            r = by_tag[f"{cfg_name}__{md}"]
            print(
                f"{cfg_name:<18} {md:<9} {r['total_score']:>10.2f} {r['gain_loss_pts']:>10.2f} "
                f"{r['phase_loss_pts']:>10.2f} {r['hf_noise_rms']:>8.3f} "
                f"{r['pitch_crosstalk_penalty']:>9.2f} {str(r['aborted']):>6}"
            )

    non_aborted_p = [f"{c[0]}__PitchMA" for c in configs if not by_tag[f"{c[0]}__PitchMA"]["aborted"]]
    non_aborted_r = [f"{c[0]}__RollEC" for c in configs if not by_tag[f"{c[0]}__RollEC"]["aborted"]]
    best_p_tag = min(non_aborted_p or [f"{configs[0][0]}__PitchMA"], key=lambda k: float(by_tag[k]["total_score"]))
    best_r_tag = min(non_aborted_r or [f"{configs[0][0]}__RollEC"], key=lambda k: float(by_tag[k]["total_score"]))
    _print_freq_breakdown(f"Best PitchMA ({best_p_tag})", by_tag[best_p_tag])
    _print_freq_breakdown(f"Best RollEC ({best_r_tag})", by_tag[best_r_tag])

    payload = {
        "phase": "canal_lead",
        "pert_dur": pert_dur,
        "wall_s": round(time.time() - t0, 2),
        "best_pitchma_tag": best_p_tag,
        "best_rollec_tag": best_r_tag,
        "by_tag": by_tag,
    }
    CANAL_LEAD_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE canal_lead] Saved {CANAL_LEAD_JSON} (wall={time.time() - t0:.1f}s)")
    return 0


def run_ccr_damp(base_params: Dict[str, Any], workers: int, pert_dur: float) -> int:
    t0 = time.time()
    configs: List[Tuple[str, Dict[str, float], Tuple[str, ...]]] = [
        ("cd_zccr030", {
            "p_sc": 3.0, "z_sc": 0.25, "z_ccr": 0.30, "c_disc_ccr": 0.45,
            "rfn_vcr_boost_gain": 2.0, "rfn_ccr_soften_frac": 0.45,
        }, ALL_AXES),
        ("cd_zccr050", {
            "p_sc": 3.0, "z_sc": 0.25, "z_ccr": 0.50, "c_disc_ccr": 0.70,
            "rfn_vcr_boost_gain": 2.2, "rfn_ccr_soften_frac": 0.35,
        }, ("PitchMA", "RollEC", "APEO")),
        ("cd_strong", {
            "p_sc": 3.0, "z_sc": 0.35, "z_ccr": 0.40, "c_disc_ccr": 0.90,
            "rfn_vcr_boost_gain": 2.5, "rfn_ccr_soften_frac": 0.25, "c_inert_sc": 0.45,
        }, ("PitchMA", "RollEC")),
    ]
    jobs: List[Tuple[str, str, Dict[str, Any], float]] = []
    for cfg_name, ov, axes in configs:
        prm = dict(base_params)
        prm.update(OPTION2_DEFAULTS)
        prm.update(ov)
        for md in axes:
            jobs.append((f"{cfg_name}__{md}", md, prm, pert_dur))

    print(f"[CCR_DAMP] Launching {len(jobs)} jobs (pert_dur={pert_dur}s, workers={workers})...", flush=True)
    results = _run_pool_logged(jobs, workers, "CD")
    by_tag = {r["tag"]: r for r in results}

    print(f"\n=== CCR VELOCITY DAMPING ZERO SWEEP (pert_dur={pert_dur}s) ===")
    print(f"{'Config':<14} {'Axis':<9} {'Total':>10} {'GainPts':>10} {'PhasePts':>10} {'HF_rms':>8} {'XT_pen':>9} {'Abrt':>6}")
    for cfg_name, _, axes in configs:
        for md in axes:
            r = by_tag[f"{cfg_name}__{md}"]
            print(
                f"{cfg_name:<14} {md:<9} {r['total_score']:>10.2f} {r['gain_loss_pts']:>10.2f} "
                f"{r['phase_loss_pts']:>10.2f} {r['hf_noise_rms']:>8.3f} "
                f"{r['pitch_crosstalk_penalty']:>9.2f} {str(r['aborted']):>6}"
            )

    non_aborted_p = [f"{c[0]}__PitchMA" for c in configs if not by_tag[f"{c[0]}__PitchMA"]["aborted"]]
    non_aborted_r = [f"{c[0]}__RollEC" for c in configs if not by_tag[f"{c[0]}__RollEC"]["aborted"]]
    best_p_tag = min(non_aborted_p or ["cd_zccr030__PitchMA"], key=lambda k: float(by_tag[k]["total_score"]))
    best_r_tag = min(non_aborted_r or ["cd_zccr030__RollEC"], key=lambda k: float(by_tag[k]["total_score"]))
    _print_freq_breakdown(f"Best PitchMA ({best_p_tag})", by_tag[best_p_tag])
    _print_freq_breakdown(f"Best RollEC ({best_r_tag})", by_tag[best_r_tag])
    _print_freq_breakdown("cd_zccr030 APEO", by_tag["cd_zccr030__APEO"])

    payload = {
        "phase": "ccr_damp",
        "pert_dur": pert_dur,
        "wall_s": round(time.time() - t0, 2),
        "best_pitchma_tag": best_p_tag,
        "best_rollec_tag": best_r_tag,
        "by_tag": by_tag,
    }
    CCR_DAMP_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE ccr_damp] Saved {CCR_DAMP_JSON} (wall={time.time() - t0:.1f}s)")
    return 0


def run_decoupled_v3(base_params: Dict[str, Any], workers: int, pert_dur: float) -> int:
    t0 = time.time()
    configs: List[Tuple[str, Dict[str, float], Tuple[str, ...]]] = [
        ("v3_a", {
            "rfn_vcr_boost_gain": 2.0, "rfn_ccr_soften_frac": 0.50,
            "rfn_canal_lead_add_s": 0.35, "rfn_ccr_damp_boost": 1.5,
        }, ALL_AXES),
        ("v3_b", {
            "rfn_vcr_boost_gain": 2.5, "rfn_ccr_soften_frac": 0.60,
            "rfn_canal_lead_add_s": 0.45, "rfn_ccr_damp_boost": 2.2,
        }, ("PitchMA", "RollEC")),
        ("v3_c", {
            "rfn_vcr_boost_gain": 3.0, "rfn_ccr_soften_frac": 0.65,
            "rfn_canal_lead_add_s": 0.45, "rfn_ccr_damp_boost": 3.0,
        }, ("PitchMA", "RollEC")),
        ("v3_d", {
            "rfn_vcr_boost_gain": 1.5, "rfn_ccr_soften_frac": 0.60,
            "rfn_canal_lead_add_s": 0.45, "rfn_ccr_damp_boost": 2.5,
        }, ("PitchMA",)),
    ]
    jobs: List[Tuple[str, str, Dict[str, Any], float]] = []
    for cfg_name, ov, axes in configs:
        prm = dict(base_params)
        prm.update(OPTION2_DEFAULTS)
        prm.update(ov)
        for md in axes:
            jobs.append((f"{cfg_name}__{md}", md, prm, pert_dur))

    print(f"[DECOUPLED_V3] Launching {len(jobs)} jobs (pert_dur={pert_dur}s, workers={workers})...", flush=True)
    results = _run_pool_logged(jobs, workers, "DV3")
    by_tag = {r["tag"]: r for r in results}

    print(f"\n=== DECOUPLED S_RW DAMPING & CANAL LEAD (pert_dur={pert_dur}s) ===")
    print(f"{'Config':<8} {'Axis':<9} {'Total':>10} {'GainPts':>10} {'PhasePts':>10} {'HF_rms':>8} {'XT_pen':>9} {'Abrt':>6}")
    for cfg_name, _, axes in configs:
        for md in axes:
            r = by_tag[f"{cfg_name}__{md}"]
            print(
                f"{cfg_name:<8} {md:<9} {r['total_score']:>10.2f} {r['gain_loss_pts']:>10.2f} "
                f"{r['phase_loss_pts']:>10.2f} {r['hf_noise_rms']:>8.3f} "
                f"{r['pitch_crosstalk_penalty']:>9.2f} {str(r['aborted']):>6}"
            )

    non_aborted_p = [f"{c[0]}__PitchMA" for c in configs if "PitchMA" in c[2] and not by_tag[f"{c[0]}__PitchMA"]["aborted"]]
    non_aborted_r = [f"{c[0]}__RollEC" for c in configs if "RollEC" in c[2] and not by_tag[f"{c[0]}__RollEC"]["aborted"]]
    best_p_tag = min(non_aborted_p or ["v3_a__PitchMA"], key=lambda k: float(by_tag[k]["total_score"]))
    best_r_tag = min(non_aborted_r or ["v3_a__RollEC"], key=lambda k: float(by_tag[k]["total_score"]))
    _print_freq_breakdown(f"Best PitchMA ({best_p_tag})", by_tag[best_p_tag])
    _print_freq_breakdown(f"Best RollEC ({best_r_tag})", by_tag[best_r_tag])
    _print_freq_breakdown("v3_a APEO", by_tag["v3_a__APEO"])

    payload = {
        "phase": "decoupled_v3",
        "pert_dur": pert_dur,
        "wall_s": round(time.time() - t0, 2),
        "best_pitchma_tag": best_p_tag,
        "best_rollec_tag": best_r_tag,
        "by_tag": by_tag,
    }
    DECOUPLED_V3_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE decoupled_v3] Saved {DECOUPLED_V3_JSON} (wall={time.time() - t0:.1f}s)")
    return 0


def run_v4_psc(base_params: Dict[str, Any], workers: int, pert_dur: float) -> int:
    t0 = time.time()
    configs: List[Tuple[str, Dict[str, float], Tuple[str, ...]]] = [
        ("v4_a", {
            "rfn_tilt_sigma_rad": 0.016, "rfn_vcr_boost_gain": 1.8, "rfn_ccr_soften_frac": 0.55,
            "rfn_canal_lead_add_s": 0.35, "rfn_ccr_damp_boost": 2.5,
        }, ALL_AXES),
        ("v4_b", {
            "rfn_tilt_sigma_rad": 0.016, "rfn_vcr_boost_gain": 1.5, "rfn_ccr_soften_frac": 0.60,
            "rfn_canal_lead_add_s": 0.35, "rfn_ccr_damp_boost": 4.0,
        }, ("PitchMA", "RollEC")),
        ("v4_c", {
            "rfn_tilt_sigma_rad": 0.016, "rfn_vcr_boost_gain": 2.2, "rfn_ccr_soften_frac": 0.65,
            "rfn_canal_lead_add_s": 0.25, "rfn_ccr_damp_boost": 5.0,
        }, ("PitchMA", "RollEC")),
        ("v4_d", {
            "rfn_tilt_sigma_rad": 0.016, "rfn_vcr_boost_gain": 1.2, "rfn_ccr_soften_frac": 0.65,
            "rfn_canal_lead_add_s": 0.30, "rfn_ccr_damp_boost": 4.0, "ki_grav_ton": 2.0,
        }, ("PitchMA",)),
    ]
    jobs: List[Tuple[str, str, Dict[str, Any], float]] = []
    for cfg_name, ov, axes in configs:
        prm = dict(base_params)
        prm.update(OPTION2_DEFAULTS)
        prm.update(ov)
        for md in axes:
            jobs.append((f"{cfg_name}__{md}", md, prm, pert_dur))

    print(f"[V4_PSC] Launching {len(jobs)} jobs (pert_dur={pert_dur}s, workers={workers})...", flush=True)
    results = _run_pool_logged(jobs, workers, "V4P")
    by_tag = {r["tag"]: r for r in results}

    print(f"\n=== V4_PSC S_RW-COUPLED CANAL POLE & B_CCR SWEEP (pert_dur={pert_dur}s) ===")
    print(f"{'Config':<8} {'Axis':<9} {'Total':>10} {'GainPts':>10} {'PhasePts':>10} {'HF_rms':>8} {'XT_pen':>9} {'Abrt':>6}")
    for cfg_name, _, axes in configs:
        for md in axes:
            r = by_tag[f"{cfg_name}__{md}"]
            print(
                f"{cfg_name:<8} {md:<9} {r['total_score']:>10.2f} {r['gain_loss_pts']:>10.2f} "
                f"{r['phase_loss_pts']:>10.2f} {r['hf_noise_rms']:>8.3f} "
                f"{r['pitch_crosstalk_penalty']:>9.2f} {str(r['aborted']):>6}"
            )

    non_aborted_p = [f"{c[0]}__PitchMA" for c in configs if "PitchMA" in c[2] and not by_tag[f"{c[0]}__PitchMA"]["aborted"]]
    non_aborted_r = [f"{c[0]}__RollEC" for c in configs if "RollEC" in c[2] and not by_tag[f"{c[0]}__RollEC"]["aborted"]]
    best_p_tag = min(non_aborted_p or ["v4_a__PitchMA"], key=lambda k: float(by_tag[k]["total_score"]))
    best_r_tag = min(non_aborted_r or ["v4_a__RollEC"], key=lambda k: float(by_tag[k]["total_score"]))
    _print_freq_breakdown(f"Best PitchMA ({best_p_tag})", by_tag[best_p_tag])
    _print_freq_breakdown(f"Best RollEC ({best_r_tag})", by_tag[best_r_tag])
    _print_freq_breakdown("v4_a APEO", by_tag["v4_a__APEO"])

    payload = {
        "phase": "v4_psc",
        "pert_dur": pert_dur,
        "wall_s": round(time.time() - t0, 2),
        "best_pitchma_tag": best_p_tag,
        "best_rollec_tag": best_r_tag,
        "by_tag": by_tag,
    }
    V4_PSC_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE v4_psc] Saved {V4_PSC_JSON} (wall={time.time() - t0:.1f}s)")
    return 0


def run_v5_clean(base_params: Dict[str, Any], workers: int, pert_dur: float) -> int:
    t0 = time.time()
    configs: List[Tuple[str, Dict[str, float], Tuple[str, ...]]] = [
        ("v5_a", {
            "rfn_tilt_sigma_rad": 0.018, "rfn_vcr_boost_gain": 1.5, "rfn_ccr_soften_frac": 0.60,
            "rfn_canal_lead_add_s": 0.35, "rfn_ccr_damp_boost": 3.5,
        }, ALL_AXES),
        ("v5_b", {
            "rfn_tilt_sigma_rad": 0.018, "rfn_vcr_boost_gain": 2.0, "rfn_ccr_soften_frac": 0.60,
            "rfn_canal_lead_add_s": 0.35, "rfn_ccr_damp_boost": 5.0,
        }, ("PitchMA", "RollEC")),
        ("v5_c", {
            "rfn_tilt_sigma_rad": 0.018, "rfn_vcr_boost_gain": 1.2, "rfn_ccr_soften_frac": 0.65,
            "rfn_canal_lead_add_s": 0.30, "rfn_ccr_damp_boost": 4.0, "ki_grav_ton": 2.0,
        }, ("PitchMA", "RollEC")),
        ("v5_d", {
            "rfn_tilt_sigma_rad": 0.018, "rfn_vcr_boost_gain": 2.5, "rfn_ccr_soften_frac": 0.65,
            "rfn_canal_lead_add_s": 0.35, "rfn_ccr_damp_boost": 6.0, "ki_grav_ton": 2.0,
        }, ("RollEC",)),
    ]
    jobs: List[Tuple[str, str, Dict[str, Any], float]] = []
    for cfg_name, ov, axes in configs:
        prm = dict(base_params)
        prm.update(OPTION2_DEFAULTS)
        prm.update(ov)
        for md in axes:
            jobs.append((f"{cfg_name}__{md}", md, prm, pert_dur))

    print(f"[V5_CLEAN] Launching {len(jobs)} jobs (pert_dur={pert_dur}s, workers={workers})...", flush=True)
    results = _run_pool_logged(jobs, workers, "V5C")
    by_tag = {r["tag"]: r for r in results}

    print(f"\n=== V5_CLEAN ISOLATED B_CCR DAMPING SWEEP (pert_dur={pert_dur}s) ===")
    print(f"{'Config':<8} {'Axis':<9} {'Total':>10} {'GainPts':>10} {'PhasePts':>10} {'HF_rms':>8} {'XT_pen':>9} {'Abrt':>6}")
    for cfg_name, _, axes in configs:
        for md in axes:
            r = by_tag[f"{cfg_name}__{md}"]
            print(
                f"{cfg_name:<8} {md:<9} {r['total_score']:>10.2f} {r['gain_loss_pts']:>10.2f} "
                f"{r['phase_loss_pts']:>10.2f} {r['hf_noise_rms']:>8.3f} "
                f"{r['pitch_crosstalk_penalty']:>9.2f} {str(r['aborted']):>6}"
            )

    non_aborted_p = [f"{c[0]}__PitchMA" for c in configs if "PitchMA" in c[2] and not by_tag[f"{c[0]}__PitchMA"]["aborted"]]
    non_aborted_r = [f"{c[0]}__RollEC" for c in configs if "RollEC" in c[2] and not by_tag[f"{c[0]}__RollEC"]["aborted"]]
    best_p_tag = min(non_aborted_p or ["v5_a__PitchMA"], key=lambda k: float(by_tag[k]["total_score"]))
    best_r_tag = min(non_aborted_r or ["v5_a__RollEC"], key=lambda k: float(by_tag[k]["total_score"]))
    _print_freq_breakdown(f"Best PitchMA ({best_p_tag})", by_tag[best_p_tag])
    _print_freq_breakdown(f"Best RollEC ({best_r_tag})", by_tag[best_r_tag])
    _print_freq_breakdown("v5_a APEO", by_tag["v5_a__APEO"])

    payload = {
        "phase": "v5_clean",
        "pert_dur": pert_dur,
        "wall_s": round(time.time() - t0, 2),
        "best_pitchma_tag": best_p_tag,
        "best_rollec_tag": best_r_tag,
        "by_tag": by_tag,
    }
    V5_CLEAN_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE v5_clean] Saved {V5_CLEAN_JSON} (wall={time.time() - t0:.1f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Local 5-axis Bode diagnosis, 2D Peterka sweep, and 1D sensitivity")
    ap.add_argument("--phase", choices=("baseline", "grid", "sens", "quick_v2", "canal_lead", "ccr_damp", "decoupled_v3", "v4_psc", "v5_clean"), required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--pert-dur", type=float, default=9.7)
    ap.add_argument("--champion", default=str(DEFAULT_CHAMP))
    args = ap.parse_args()

    base_params = _load_base_params(Path(args.champion))
    if args.phase == "baseline":
        return run_baseline(base_params, int(args.workers), float(args.pert_dur))
    if args.phase == "grid":
        return run_grid(base_params, int(args.workers), float(args.pert_dur))
    if args.phase == "quick_v2":
        return run_quick_v2(base_params, int(args.workers), float(args.pert_dur))
    if args.phase == "canal_lead":
        return run_canal_lead(base_params, int(args.workers), float(args.pert_dur))
    if args.phase == "ccr_damp":
        return run_ccr_damp(base_params, int(args.workers), float(args.pert_dur))
    if args.phase == "decoupled_v3":
        return run_decoupled_v3(base_params, int(args.workers), float(args.pert_dur))
    if args.phase == "v4_psc":
        return run_v4_psc(base_params, int(args.workers), float(args.pert_dur))
    if args.phase == "v5_clean":
        return run_v5_clean(base_params, int(args.workers), float(args.pert_dur))
    return run_sens(base_params, int(args.workers), float(args.pert_dur))


if __name__ == "__main__":
    raise SystemExit(main())
