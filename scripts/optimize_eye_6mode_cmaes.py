#!/usr/bin/env python3
"""Literature-Bounded 26D Multi-Objective 6-Mode Eye CMA-ES Optimizer (TRUBA).

Optimizes all 26 active control, reflex, pursuit, saccade, vergence, lead,
neural-integrator, pulse-slide feedforward, depth-estimator, fusimotor, and
observer parameters of FixationController strictly within [lit_lo, lit_hi] from:
    docs/eye_literature_parameter_bounds.json

While freezing:
  - Physical axonal, visual, VOR, tVOR, COR, proprioceptive, motor, and EMD delays
    at Nominal_Lit (optionally unlocked with --opt-delays).
  - Converged 20-DOF v2p4 HeadNeckNeuralController at logs/kuo20_v2p4_vol6_champion.json
    (with enable_visual_fusion=False, enable_eye_afferents=False,
     enable_eye_head_synergy=False, enable_gaze_ray_priority=False).

Evaluates all 6 D = 2.0 m fixation modes in parallel across each CMA-ES generation:
  - 5 Eye Bode Fixation Tests: Eye_APEO, Eye_LatEC, Eye_YawMA, Eye_PitchMA, Eye_RollEC
  - 1 Voluntary 3D Head-Turn Fixation Test: Eye_Vol3D
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import cma
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.run_eye_fixation_2m_benchmarks import (
    ALL_EYE_MODES,
    EYE_BOUNDS_JSON,
    NECK_CHAMP_JSON,
    SAMPLED_SETS_JSON,
    load_eye_bounds_flat,
    run_single_eye_test_worker,
)

OPT_PARAMS_26D: Tuple[str, ...] = (
    # Group: ocular_reflex_pursuit_saccade_vergence_gains (12)
    "K_avor",
    "avor_torsion_gain",
    "K_tvor",
    "K_cor",
    "K_pursuit",
    "K_foveal_pos",
    "saccade_vmax",
    "saccade_theta0",
    "saccade_deadzone_rad",
    "K_vergence",
    "listing_L2_vergence_tilt",
    "K_listing_plane",
    # Group: ocular_delays_and_fractional_leads (4 leads; 10 delays frozen unless --opt-delays)
    "tau_ocular_lead_pole",
    "alpha_lead_avor",
    "alpha_lead_tvor",
    "alpha_lead_eom_motor",
    # Group: neural_integrator_depth_and_motoneuron_pool (10)
    "tau_neural_integrator",
    "tau_slide",
    "K_ocular_pulse",
    "K_ocular_slide",
    "tau_depth_est",
    "w_parallax_depth",
    "eom_tonus_excitation",
    "tau_motoneuron_ode",
    "K_eom_gamma",
    "w_eom_spindle_obs",
)

PHYSICAL_DELAY_PARAMS_10D: Tuple[str, ...] = (
    "tau_retinal_filter",
    "tau_visual_delay",
    "tau_saccade_extra_delay",
    "tau_avor_delay",
    "tau_tvor_delay",
    "tau_cor_delay",
    "tau_eom_prop_delay",
    "tau_eom_motor_delay",
    "tau_eom_emd",
    "tau_eom_gamma_delay",
)


def encode_params(params: Dict[str, float], active_keys: List[str], bounds: Dict[str, Dict[str, Any]]) -> np.ndarray:
    u = np.zeros(len(active_keys), dtype=float)
    for i, k in enumerate(active_keys):
        lo = float(bounds[k]["lit_lo"])
        hi = float(bounds[k]["lit_hi"])
        u[i] = np.clip((float(params[k]) - lo) / max(1e-12, hi - lo), 0.0, 1.0)
    return u


def decode_params(
    u: np.ndarray,
    active_keys: List[str],
    base_params: Dict[str, float],
    bounds: Dict[str, Dict[str, Any]],
) -> Dict[str, float]:
    out = dict(base_params)
    for i, k in enumerate(active_keys):
        lo = float(bounds[k]["lit_lo"])
        hi = float(bounds[k]["lit_hi"])
        v = lo + float(np.clip(u[i], 0.0, 1.0)) * (hi - lo)
        out[k] = round(v, 7)
    return out


SOTA_BODE_CFG: Dict[str, Dict[str, float]] = {
    "Eye_YawMA":   {"G": 0.60, "P": 8.0,  "E": 0.30, "S": 3.0, "HF": 1.0},
    "Eye_PitchMA": {"G": 0.60, "P": 8.0,  "E": 0.20, "S": 2.0, "HF": 1.0},
    "Eye_APEO":    {"G": 0.80, "P": 12.0, "E": 0.45, "S": 6.0, "HF": 1.5},
    "Eye_LatEC":   {"G": 0.80, "P": 10.0, "E": 0.30, "S": 3.5, "HF": 1.0},
}


def compute_mode_loss_with_pillars(mode: str, res: Dict[str, Any]) -> Tuple[float, List[float]]:
    if res.get("aborted", True):
        abort_pen = 5000.0 + max(0.0, 22.0 - float(res.get("abort_time_s", 0.0))) * 100.0
        return abort_pen, [abort_pen * 0.25] * 4

    if mode == "Eye_Vol3D":
        p1 = 25.0 * (0.60 * (float(res["gaze_err_hold_rms_deg"]) / 0.35) + 0.40 * (float(res["retinal_slip_hold_rms_dps"]) / 2.0))
        p2 = 25.0 * (0.60 * (float(res["gaze_err_rms_deg"]) / 0.75) + 0.40 * (float(res["retinal_slip_rms_dps"]) / 5.0))
        p3 = 25.0 * (0.50 * (float(res["vergence_err_rms_deg"]) / 0.15) + 0.50 * (abs(float(res["inv_depth_end_m_inv"]) - 0.50) / 0.05))
        p4 = 25.0 * (float(res["listing_torsion_rms_deg"]) / 0.70) + 50.0 * (max(0.0, float(res["max_eye_hv_coord_deg"]) - 38.0) ** 2)
        return p1 + p2 + p3 + p4, [round(p1, 2), round(p2, 2), round(p3, 2), round(p4, 2)]

    gaze_rms = float(res["gaze_err_rms_deg"])
    slip_rms = float(res["retinal_slip_rms_dps"])
    hf_rms = float(res["hf_gt8p5_rms_degs"])
    inv_d_err = abs(float(res["inv_depth_mean_m_inv"]) - 0.50)
    verg_err = float(res["vergence_err_rms_deg"])
    list_tor = float(res["listing_torsion_rms_deg"])
    phase_mae = float(res["mean_abs_phase_err_deg"])

    if mode == "Eye_RollEC":
        tor_freqs = res.get("torsion_freq_results", {})
        g_hf = [float(fd["fix_gain"]) for k_f, fd in tor_freqs.items() if float(fd.get("freq_hz", k_f)) >= 1.5]
        p1 = 25.0 * float(np.mean([abs(g - 0.52) / 0.12 for g in g_hf])) if g_hf else 0.0
        p2 = 25.0 * (0.50 * (gaze_rms / 0.25) + 0.50 * (phase_mae / 10.0))
        p3 = 25.0 * (0.75 * (slip_rms / 3.5) + 0.25 * (hf_rms / 1.0))
        p4 = 25.0 * (0.50 * (verg_err / 0.08) + 0.50 * (inv_d_err / 0.05)) + 15.0 * max(0.0, list_tor - 1.2)
        return p1 + p2 + p3 + p4, [round(p1, 2), round(p2, 2), round(p3, 2), round(p4, 2)]

    c = SOTA_BODE_CFG[mode]
    gain_mae = float(res["mean_abs_gain_db_err"])
    p1 = 25.0 * (0.50 * (gain_mae / c["G"]) + 0.50 * (phase_mae / c["P"]))
    p2 = 25.0 * (gaze_rms / c["E"])
    p3 = 25.0 * (0.75 * (slip_rms / c["S"]) + 0.25 * (hf_rms / c["HF"]))
    p4 = 25.0 * (0.50 * (verg_err / 0.08) + 0.50 * (inv_d_err / 0.05)) + 15.0 * max(0.0, list_tor - 1.2)
    return p1 + p2 + p3 + p4, [round(p1, 2), round(p2, 2), round(p3, 2), round(p4, 2)]


def compute_mode_loss(mode: str, res: Dict[str, Any]) -> float:
    val, _ = compute_mode_loss_with_pillars(mode, res)
    return val


def score_candidate(mode_results: Dict[str, Dict[str, Any]]) -> Tuple[float, Dict[str, float], Dict[str, List[float]]]:
    losses: Dict[str, float] = {}
    pillars: Dict[str, List[float]] = {}
    for m in ALL_EYE_MODES:
        val, pil = compute_mode_loss_with_pillars(m, mode_results[m])
        losses[m] = round(val, 2)
        pillars[m] = pil
    vals = [losses[m] for m in ALL_EYE_MODES]
    total = float(np.mean(vals) + 0.20 * np.max(vals))
    return round(total, 3), losses, pillars


def main() -> None:
    ap = argparse.ArgumentParser(description="Literature-Bounded 26D 6-Mode Eye Fixation CMA-ES")
    ap.add_argument("--popsize", type=int, default=9)
    ap.add_argument("--max-gens", type=int, default=45)
    ap.add_argument("--sigma0", type=float, default=0.22)
    ap.add_argument("--acc", type=float, default=5e-4)
    ap.add_argument("--pert-dur", type=str, default="fast", choices=("fast", "full"))
    ap.add_argument("--workers", type=int, default=max(1, min(54, os.cpu_count() or 6)))
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--seed-sample", type=str, default="Sample_4")
    ap.add_argument("--seed-json", type=str, default="", help="Optional champion JSON whose params warm-start active_keys")
    ap.add_argument("--run-prefix", type=str, default="eye_6mode_cmaes")
    ap.add_argument("--opt-delays", action="store_true", help="Also optimize the 10 axonal/EMD delays within [lit_lo, lit_hi]")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_ROOT, "logs"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    hist_path = os.path.join(args.out_dir, f"{args.run_prefix}_history.jsonl")
    champ_path = os.path.join(args.out_dir, f"{args.run_prefix}_champion.json")
    ckpt_path = os.path.join(args.out_dir, f"{args.run_prefix}_ckpt.pkl")

    bounds = load_eye_bounds_flat(EYE_BOUNDS_JSON)
    neck_params = json.load(open(NECK_CHAMP_JSON, encoding="utf-8"))["params"]
    samples_payload = json.load(open(SAMPLED_SETS_JSON, encoding="utf-8"))["samples"]

    # Freeze delays at Nominal_Lit (and merge seed control parameters from seed_json or seed_sample)
    base_params = dict(samples_payload["Nominal_Lit"])
    for k, b_info in bounds.items():
        base_params.setdefault(k, float(b_info["lit_nominal"]))

    active_keys = list(OPT_PARAMS_26D) + (list(PHYSICAL_DELAY_PARAMS_10D) if args.opt_delays else [])
    if args.seed_json:
        seed_payload = json.load(open(args.seed_json, encoding="utf-8"))
        seed_params = dict(seed_payload.get("params", seed_payload))
        seed_label = args.seed_json
    else:
        seed_params = dict(samples_payload[args.seed_sample])
        seed_label = args.seed_sample

    for k in active_keys:
        base_params[k] = float(seed_params.get(k, bounds[k]["lit_nominal"]))

    x0 = encode_params(base_params, active_keys, bounds)
    dim = len(active_keys)

    if args.resume and os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as fh:
            ckpt = pickle.load(fh)
        es = ckpt["es"]
        gen_start = int(ckpt["gen"]) + 1
        best_score = float(ckpt["best_score"])
        best_payload = ckpt["best_payload"]
        print(f"[CMA-ES RESUME] gen_start={gen_start}, best_score={best_score:.3f}", flush=True)
    else:
        es = cma.CMAEvolutionStrategy(
            x0,
            float(args.sigma0),
            {
                "bounds": [0.0, 1.0],
                "popsize": int(args.popsize),
                "seed": int(args.seed),
                "maxiter": int(args.max_gens),
                "verb_disp": 0,
            },
        )
        gen_start = 1
        best_score = float("inf")
        best_payload = None
        print(
            f"[CMA-ES START] dim={dim}, popsize={args.popsize}, workers={args.workers}, "
            f"seed={seed_label}, prefix={args.run_prefix}, sigma0={args.sigma0}, acc={args.acc:.1e}, pert={args.pert_dur}",
            flush=True,
        )

    with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        for gen in range(gen_start, int(args.max_gens) + 1):
            t_gen0 = time.time()
            solutions = es.ask()
            tasks: List[Tuple[Any, ...]] = []
            cand_params_list: List[Dict[str, float]] = []

            for ci, u in enumerate(solutions):
                c_params = decode_params(u, active_keys, base_params, bounds)
                cand_params_list.append(c_params)
                label = f"g{gen:02d}_c{ci:02d}"
                for mode in ALL_EYE_MODES:
                    tasks.append((label, mode, c_params, neck_params, float(args.acc), False, "", args.pert_dur))

            flat_results = list(pool.map(run_single_eye_test_worker, tasks))
            n_modes = len(ALL_EYE_MODES)
            cand_scores: List[float] = []
            cand_details: List[Tuple[float, Dict[str, float], Dict[str, List[float]], Dict[str, Any]]] = []

            for ci in range(len(solutions)):
                chunk = flat_results[ci * n_modes : (ci + 1) * n_modes]
                mode_map = {r["mode"]: r for r in chunk}
                tot_loss, sub_losses, sub_pillars = score_candidate(mode_map)
                cand_scores.append(tot_loss)
                cand_details.append((tot_loss, sub_losses, sub_pillars, mode_map))

            es.tell(solutions, cand_scores)
            wall_gen = round(time.time() - t_gen0, 2)

            gen_best_idx = int(np.argmin(cand_scores))
            gen_best_loss, gen_best_sub, gen_best_pillars, gen_best_modes = cand_details[gen_best_idx]
            improved = gen_best_loss < best_score
            if improved:
                best_score = gen_best_loss
                best_payload = {
                    "schema_version": "1.1",
                    "scoring": "equal_pillar_sota_normalized_100_per_mode_120_composite",
                    "gen": gen,
                    "score": best_score,
                    "sub_losses": gen_best_sub,
                    "sub_pillars": gen_best_pillars,
                    "integrator_acc": float(args.acc),
                    "pert_dur": args.pert_dur,
                    "seed_sample": seed_label,
                    "opt_delays": bool(args.opt_delays),
                    "active_keys": active_keys,
                    "params": cand_params_list[gen_best_idx],
                    "mode_metrics": gen_best_modes,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                with open(champ_path, "w", encoding="utf-8") as fh:
                    json.dump(best_payload, fh, indent=2)

            n_aborts = sum(1 for r in flat_results if r.get("aborted", True))
            sub_vals = list(gen_best_sub.values())
            gen_best_mean = round(float(np.mean(sub_vals)), 2)
            gen_best_max = round(float(np.max(sub_vals)), 2)
            rec_line = {
                "gen": gen,
                "wall_s": wall_gen,
                "sigma": round(float(es.sigma), 4),
                "n_aborts": n_aborts,
                "gen_best": gen_best_loss,
                "gen_best_mean": gen_best_mean,
                "gen_best_max": gen_best_max,
                "gen_mean": round(float(np.mean(cand_scores)), 3),
                "global_best": best_score,
                "gen_best_sub": gen_best_sub,
                "gen_best_pillars": gen_best_pillars,
                "gen_best_gaze_rms": {
                    m: gen_best_modes[m].get("gaze_err_rms_deg", -1.0) for m in ALL_EYE_MODES
                },
                "gen_best_gain_mae_db": {
                    m: gen_best_modes[m].get("mean_abs_gain_db_err", -1.0)
                    for m in ("Eye_APEO", "Eye_LatEC", "Eye_YawMA", "Eye_PitchMA", "Eye_RollEC")
                },
                "gen_best_inv_d": {
                    m: gen_best_modes[m].get(
                        "inv_depth_end_m_inv" if m == "Eye_Vol3D" else "inv_depth_mean_m_inv", -1.0
                    )
                    for m in ALL_EYE_MODES
                },
            }
            with open(hist_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec_line) + "\n")

            with open(ckpt_path, "wb") as fh:
                pickle.dump(
                    {"es": es, "gen": gen, "best_score": best_score, "best_payload": best_payload},
                    fh,
                )

            inv_d_vals = [
                float(gen_best_modes[m].get("inv_depth_end_m_inv" if m == "Eye_Vol3D" else "inv_depth_mean_m_inv", -1.0))
                for m in ALL_EYE_MODES
            ]
            mode_str = " ".join(f"{m[4:]}={gen_best_sub[m]:.1f}" for m in ALL_EYE_MODES)
            print(
                f"Gen {gen:02d}/{args.max_gens:02d} ({wall_gen:.1f}s) | sigma={es.sigma:.3f} | aborts={n_aborts} | "
                f"mean={gen_best_mean:.1f} max={gen_best_max:.1f} COMP={gen_best_loss:.1f} | CHAMP={best_score:.1f} {'*' if improved else ''} | "
                f"1/D=[{min(inv_d_vals):.2f}..{max(inv_d_vals):.2f}] | {mode_str}",
                flush=True,
            )

            if es.stop():
                print(f"[CMA-ES STOP] Termination criterion met at gen {gen}: {es.stop()}", flush=True)
                break


if __name__ == "__main__":
    main()
