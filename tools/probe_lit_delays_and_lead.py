#!/usr/bin/env python3
"""4-condition x 5-axis local verification probe for physiological neural delays & alpha_lead scaling."""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

os.environ.setdefault("KUO20_INTEGRATOR_ACC", "1e-3")
os.environ.setdefault("KUO20_INTEGRATOR_DTMAX", "0.001")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.optimize_5axis_bode_local import ALL_5_MODES, to_overrides
from scripts.run_kuo20dof_hyoid72_bode import run_kuo20_axis_worker

V2_MODEL_PATH = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
os.environ["KUO20_MODEL_PATH"] = V2_MODEL_PATH

ART_DIR = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae"
OUT_JSON = os.path.join(_ROOT, "logs", "v2_lit_delay_lead_probe.json")
OUT_PNG = os.path.join(_ROOT, "results", "v2_lit_delay_lead_probe.png")

LIT_NOMINAL_DELAYS: Dict[str, float] = {
    "tau_2a_vn": 0.0025,
    "tau_2b_cb": 0.0035,
    "tau_3b_cun": 0.0045,
    "tau_4a_unc": 0.0020,
    "tau_4b_thal": 0.0130,
    "tau_5_mvst": 0.0050,
    "tau_spindle_ia": 0.0025,
    "tau_spindle_ii": 0.0060,
    "tau_7a_alpha": 0.0025,
    "tau_emd_s": 0.0120,
}

LEGACY_DELAYS: Dict[str, float] = {
    "tau_2a_vn": 0.0020,
    "tau_2b_cb": 0.0030,
    "tau_3b_cun": 0.0030,
    "tau_4a_unc": 0.0015,
    "tau_4b_thal": 0.0130,
    "tau_5_mvst": 0.0025,
    "tau_spindle_ia": 0.0010,
    "tau_spindle_ii": 0.0025,
    "tau_7a_alpha": 0.0025,
    "tau_emd_s": 0.0000,
}

CONDITIONS: List[Tuple[str, str, Dict[str, float], str]] = [
    (
        "A_legacy_baseline",
        "A: Legacy Delays + 100% Lead",
        {
            **LEGACY_DELAYS,
            "alpha_lead_vestib": 1.0,
            "alpha_lead_mvst": 1.0,
            "alpha_lead_cb": 1.0,
            "alpha_lead_motor": 1.0,
        },
        "#1f77b4",
    ),
    (
        "B_lit_nom_full_lead",
        "B: Lit Nom Delays + 100% Lead",
        {
            **LIT_NOMINAL_DELAYS,
            "alpha_lead_vestib": 1.0,
            "alpha_lead_mvst": 1.0,
            "alpha_lead_cb": 1.0,
            "alpha_lead_motor": 1.0,
        },
        "#ff7f0e",
    ),
    (
        "C_lit_nom_gentle_lead",
        "C: Lit Nom Delays + Gentle Lead (0.35 / motor=0)",
        {
            **LIT_NOMINAL_DELAYS,
            "alpha_lead_vestib": 0.35,
            "alpha_lead_mvst": 0.35,
            "alpha_lead_cb": 0.35,
            "alpha_lead_motor": 0.0,
        },
        "#2ca02c",
    ),
    (
        "D_lit_nom_zero_lead",
        "D: Lit Nom Delays + Zero Lead (alpha=0)",
        {
            **LIT_NOMINAL_DELAYS,
            "alpha_lead_vestib": 0.0,
            "alpha_lead_mvst": 0.0,
            "alpha_lead_cb": 0.0,
            "alpha_lead_motor": 0.0,
        },
        "#d62728",
    ),
]


def load_seed_params() -> Tuple[str, Dict[str, Any]]:
    candidates = [
        os.path.join(_ROOT, "logs", "kuo20_v2_truba_latest_snapshot.json"),
        os.path.join(_ROOT, "logs", "kuo20_v2_5axis_sub2800_champion.json"),
        os.path.join(_ROOT, "logs", "kuo20_5axis_clean_sub5k_champion_v1_gen24.json"),
    ]
    src = next((p for p in candidates if os.path.exists(p)), None)
    if src is None:
        raise FileNotFoundError(f"No seed JSON found in {candidates}")
    with open(src, "r", encoding="utf-8") as f:
        p = dict(json.load(f)["params"])
    p["premotor_allocator_mode"] = 4
    p["enable_gvs"] = False
    p["enable_auditory_fusion"] = False
    p["enable_visual_fusion"] = False
    p["enable_eye_afferents"] = False
    p["enable_eye_head_synergy"] = False
    p["enable_gaze_ray_priority"] = False
    return src, p


def _pick_freq_entry(freq_results: Dict[str, Any], target_hz: float) -> Dict[str, Any]:
    if not freq_results:
        return {}
    best_k = min(freq_results.keys(), key=lambda k: abs(float(freq_results[k]["freq_hz"]) - target_hz))
    if abs(float(freq_results[best_k]["freq_hz"]) - target_hz) > 0.15:
        return {}
    return freq_results[best_k]


def plot_probe_comparison(all_res: Dict[str, Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(23, 8.2), sharex="col")
    for col, mode in enumerate(ALL_5_MODES):
        ax_g = axes[0, col]
        ax_p = axes[1, col]

        # Plot experimental targets from first non-aborted condition
        ref_fr = None
        for tag, _, _, _ in CONDITIONS:
            fr = all_res[tag][mode].get("freq_results", {})
            if fr:
                ref_fr = fr
                break
        if ref_fr:
            pts = sorted(ref_fr.values(), key=lambda d: float(d["freq_hz"]))
            fx = [d["freq_hz"] for d in pts]
            tg = [d["target_gain"] for d in pts]
            tp = [d["target_phase"] for d in pts]
            ax_g.plot(fx, tg, "k--o", lw=1.8, ms=5, label="Target (Exp)", zorder=5)
            ax_p.plot(fx, tp, "k--o", lw=1.8, ms=5, label="Target (Exp)", zorder=5)

        for tag, label, _, color in CONDITIONS:
            r = all_res[tag][mode]
            if r.get("aborted") or not r.get("freq_results"):
                continue
            pts = sorted(r["freq_results"].values(), key=lambda d: float(d["freq_hz"]))
            fx = [d["freq_hz"] for d in pts]
            sg = [d["sim_gain"] for d in pts]
            sp = [d["sim_phase"] for d in pts]
            ax_g.plot(fx, sg, "-o", color=color, lw=1.6, ms=4, label=f"{tag.split('_')[0]} ({r['total_score']:.0f})")
            ax_p.plot(fx, sp, "-o", color=color, lw=1.6, ms=4)

        ax_g.set_xscale("log")
        ax_p.set_xscale("log")
        ax_g.grid(True, which="both", alpha=0.3)
        ax_p.grid(True, which="both", alpha=0.3)
        unit = "deg/m" if mode in ("APEO", "LatEC") else "deg/deg"
        ax_g.set_title(f"{mode} [{unit}]", fontsize=11, fontweight="bold")
        if col == 0:
            ax_g.set_ylabel("Gain")
            ax_p.set_ylabel("Phase [deg]")
        ax_p.set_xlabel("Frequency [Hz]")
        ax_g.legend(fontsize=7.5, loc="best")

    fig.suptitle(
        "Kuo20DOF v2: Legacy vs Lit-Nominal Delays & Non-Aggressive Lead Compensators (acc=1e-3, auto)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=170)
    plt.close(fig)
    if os.path.isdir(ART_DIR):
        shutil.copy2(OUT_PNG, os.path.join(ART_DIR, os.path.basename(OUT_PNG)))


def main() -> int:
    src_path, base_params = load_seed_params()
    print(f"[PROBE] Seed={src_path}", flush=True)
    print(f"[PROBE] Model={V2_MODEL_PATH} ACC={os.environ['KUO20_INTEGRATOR_ACC']} DTMAX={os.environ['KUO20_INTEGRATOR_DTMAX']}", flush=True)

    tasks = []
    for tag, _lbl, ov_map, _clr in CONDITIONS:
        p = copy.deepcopy(base_params)
        p.update(ov_map)
        ovr = to_overrides(p)
        for mode in ALL_5_MODES:
            tasks.append((tag, mode, ovr, "auto"))

    t0 = time.time()
    all_res: Dict[str, Dict[str, Any]] = {tag: {} for tag, _, _, _ in CONDITIONS}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for res in pool.map(run_kuo20_axis_worker, tasks):
            all_res[res["tag"]][res["mode"]] = res
    elapsed = time.time() - t0
    print(f"[PROBE] Completed {len(tasks)} sims in {elapsed:.1f}s\n", flush=True)

    summary: Dict[str, Any] = {"seed": src_path, "elapsed_s": round(elapsed, 2), "conditions": {}}
    for tag, lbl, ov_map, _ in CONDITIONS:
        print(f"=== {lbl} ===")
        tot_sum = 0.0
        cond_d: Dict[str, Any] = {"overrides": ov_map, "modes": {}}
        for mode in ALL_5_MODES:
            r = all_res[tag][mode]
            tot_sum += float(r["total_score"])
            print(
                f"  {mode:7s}: total={r['total_score']:8.1f} (gain={r['gain_loss_pts']:7.1f}, phase={r['phase_loss_pts']:7.1f}, "
                f"hf8p5={r['hf_gt8p5_rms_degs']:5.2f} deg/s, abt={r['aborted']} {r['abort_reason']})"
            )
            cond_d["modes"][mode] = {k: v for k, v in r.items() if k != "traces"}
        apeo_r = all_res[tag]["APEO"]
        yaw_r = all_res[tag]["YawMA"]
        print("  Key APEO freqs (target Gain / Phase):")
        for f_hz in (2.446, 5.583, 7.927):
            e = _pick_freq_entry(apeo_r.get("freq_results", {}), f_hz)
            if e:
                print(
                    f"    APEO @ {e['freq_hz']:.3f} Hz: Gain={e['sim_gain']:.1f}/{e['target_gain']:.1f} ({e['gain_db_diff']:+.2f} dB) | "
                    f"Phase={e['sim_phase']:+.1f}/{e['target_phase']:+.1f} (err={e['phase_err']:+.1f} deg)"
                )
        print("  Key YawMA freqs (target Gain / Phase):")
        for f_hz in (2.04, 2.91, 4.05):
            e = _pick_freq_entry(yaw_r.get("freq_results", {}), f_hz)
            if e:
                print(
                    f"    YawMA @ {e['freq_hz']:.2f} Hz: Gain={e['sim_gain']:.3f}/{e['target_gain']:.3f} ({e['gain_db_diff']:+.2f} dB) | "
                    f"Phase={e['sim_phase']:+.1f}/{e['target_phase']:+.1f} (err={e['phase_err']:+.1f} deg)"
                )
        print(f"  5-Axis Total Sum = {tot_sum:.1f}\n")
        cond_d["sum_5axis_total_score"] = round(tot_sum, 2)
        summary["conditions"][tag] = cond_d

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    plot_probe_comparison(all_res)
    print(f"[SAVED] {OUT_JSON}")
    print(f"[SAVED] {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
