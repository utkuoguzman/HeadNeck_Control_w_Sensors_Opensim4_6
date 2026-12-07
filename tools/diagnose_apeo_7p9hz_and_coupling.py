#!/usr/bin/env python3
"""Causal APEO @ 7.927 Hz decomposition & Per-Vertebra (C7-T1 -> C0-C1) Coupling Audit on Kuo20DOF v2."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
    "SIMB_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import opensim as osim

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import CANONICAL_TARGETS, ensure_libraries_loaded
from scripts.generate_standard_plot import apply_cli_overrides_and_inspect
from scripts.run_kuo20dof_hyoid72_bode import (
    BASE_COORDS,
    EYE_COORDS,
    _mat33_np,
    _so3_log_vec,
)
from scripts.run_roll_yaw_baseline import (
    _read_csv_cols,
    build_c2_multisine_spline,
    get_latec_amplitudes,
    get_yawma_amplitudes_deg,
    load_aligned_data,
)
from scripts.tune_roll_and_yaw import build_c2_zero_offset_spline_yaw

V2_OSIM = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
CHAMP_JSON = os.path.join(_ROOT, "logs", "kuo20_5axis_clean_sub5k_champion.json")
OUT_JSON = os.path.join(_ROOT, "logs", "v2_apeo_7p9hz_and_coupling_audit.json")
OUT_PNG = os.path.join(_ROOT, "results", "v2_apeo_7p9hz_diagnostic.png")
ART_PNG = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae\v2_apeo_7p9hz_diagnostic.png"

PITCH_CHAIN = [
    "C7_T1_pitch", "C6_C7_pitch", "C5_C6_pitch", "C4_C5_pitch",
    "C3_C4_pitch", "C2_C3_pitch", "C0_C1_pitch",
]
SEG_LEVELS = ["C7_T1", "C6_C7", "C5_C6", "C4_C5", "C3_C4", "C2_C3", "C1_C2", "C0_C1"]


def _load_base_overrides() -> Dict[str, Any]:
    ov: Dict[str, Any] = {}
    if os.path.exists(CHAMP_JSON):
        with open(CHAMP_JSON, encoding="utf-8") as f:
            data = json.load(f)
        ov = dict(data.get("params", data))
    for k in (
        "enable_gvs", "enable_auditory_fusion", "enable_visual_fusion",
        "enable_eye_afferents", "enable_eye_head_synergy", "enable_gaze_ray_priority",
    ):
        ov[k] = False
    ov["enable_size_principle_recruitment"] = True
    ov["enable_retic_dynamics"] = True
    return ov


def _fit_harmonics(
    t_fit: np.ndarray,
    y_deg: np.ndarray,
    freqs: np.ndarray,
    phases: np.ndarray,
    amps_in: np.ndarray,
    delay: float,
    eval_start: float,
    tgt_gains: Optional[np.ndarray] = None,
    tgt_phases: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    t_rel = t_fit - delay
    cols = [np.ones_like(t_fit), t_fit - eval_start]
    for k in range(len(freqs)):
        psi = 2.0 * math.pi * float(freqs[k]) * t_rel + float(phases[k])
        cols.append(np.sin(psi))
        cols.append(np.cos(psi))
    coeffs, _, _, _ = np.linalg.lstsq(np.column_stack(cols), y_deg, rcond=None)
    out: Dict[str, Dict[str, float]] = {}
    for k, fk in enumerate(freqs):
        a_s = float(coeffs[2 + 2 * k])
        b_c = float(coeffs[2 + 2 * k + 1])
        amp = math.hypot(a_s, b_c)
        g = amp / float(amps_in[k])
        ph = math.degrees(math.atan2(b_c, a_s))
        # Unwrap smoothly into negative Bode phase convention relative to target if available
        if tgt_phases is not None:
            tp = float(tgt_phases[k])
            ph = tp + (((ph - tp + 180.0) % 360.0) - 180.0)
        entry: Dict[str, float] = {"freq_hz": float(fk), "sim_gain": round(g, 3), "sim_phase": round(ph, 2)}
        if tgt_gains is not None and tgt_phases is not None:
            tg = float(tgt_gains[k])
            tp = float(tgt_phases[k])
            db = 20.0 * math.log10(max(g, 1e-6) / tg)
            pe = ((ph - tp + 180.0) % 360.0) - 180.0
            entry.update({
                "target_gain": tg,
                "target_phase": tp,
                "gain_db_diff": round(db, 3),
                "phase_err": round(pe, 2),
                "gain_pts": round(100.0 * db * db, 2),
                "phase_pts": round(pe * pe, 2),
            })
        out[f"{float(fk):.3f}"] = entry
    return out


def _run_diag_worker(task: Tuple[str, str, Dict[str, Any]]) -> Dict[str, Any]:
    tag, mode, extra_ov = task
    t0 = time.perf_counter()
    ensure_libraries_loaded()

    ov = _load_base_overrides()
    ov.update(extra_ov)

    model = osim.Model(V2_OSIM)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        ctrl = model.updControllerSet().get(i)
        if ctrl.getConcreteClassName() == "FixationController":
            ctrl.set_enabled(False)
        elif ctrl.getConcreteClassName() == "HeadNeckNeuralController":
            controller = ctrl
    if controller is None:
        raise RuntimeError("HeadNeckNeuralController not found")

    bool_state, _, _ = apply_cli_overrides_and_inspect(controller, list(ov.items()))
    k_gd = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn")), 0.0), 1.0) if bool_state["enable_fusimotor"] else 0.0
    k_gs = min(max(osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat")), 0.0), 1.0) if bool_state["enable_fusimotor"] else 0.0

    for eye_c in EYE_COORDS:
        if model.getCoordinateSet().contains(eye_c):
            c = model.updCoordinateSet().get(eye_c)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)

    zero_func = osim.Constant(0.0)
    for cname in BASE_COORDS:
        c = model.updCoordinateSet().get(cname)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(zero_func)

    skip = BASE_COORDS | EYE_COORDS
    neck_coords: List[osim.Coordinate] = []
    cs = model.updCoordinateSet()
    for ci in range(cs.getSize()):
        c = cs.get(ci)
        if c.getName() not in skip:
            c.set_locked(False)
            c.setDefaultLocked(False)
            c.setDefaultIsPrescribed(False)
            neck_coords.append(c)

    delay = 0.8
    ramp_duration = 1.5
    pert_duration = 20.8 if mode == "LatEC" else 15.0
    target_time = delay + pert_duration

    if mode == "APEO":
        ordered = sorted(CANONICAL_TARGETS, key=lambda x: x[0])
        freqs = np.array([t[0] for t in ordered], dtype=float)
        tgt_gains = np.array([t[1] for t in ordered], dtype=float)
        tgt_phases = np.array([t[2] for t in ordered], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array([0.0215 * (0.835 / f) / math.sqrt(K) for f in freqs], dtype=float)
        sp, _ = build_c2_multisine_spline(freqs, amps_in, phases, delay, ramp_duration, target_time)
        prescribed = {"spine_tx": sp}
    elif mode == "LatEC":
        df_lat, _ = load_aligned_data()
        freqs = np.array(df_lat["Frequency_Hz"], dtype=float)
        tgt_gains = np.array(df_lat["Exp_Roll_Gain_deg_per_m"], dtype=float)
        tgt_phases = np.array(df_lat["Exp_Roll_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array(get_latec_amplitudes(freqs), dtype=float)
        sp, _ = build_c2_multisine_spline(freqs, amps_in, phases, delay, ramp_duration, target_time)
        prescribed = {"spine_tz": sp}
    elif mode == "YawMA":
        _, df_yaw = load_aligned_data()
        freqs = np.array(df_yaw["Frequency_Hz"], dtype=float)
        tgt_gains = np.array(df_yaw["Exp_Yaw_Gain_deg_per_deg"], dtype=float)
        tgt_phases = np.array(df_yaw["Exp_Yaw_Phase_deg"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_in = np.array(get_yawma_amplitudes_deg(freqs), dtype=float)
        sp, _ = build_c2_zero_offset_spline_yaw(freqs, np.radians(amps_in), phases, delay, ramp_duration, target_time)
        prescribed = {"gndyaw": sp}
    else:
        raise ValueError(mode)

    pert_coords: List[osim.Coordinate] = []
    for cname, sp in prescribed.items():
        cp = model.updCoordinateSet().get(cname)
        cp.set_locked(False)
        cp.setDefaultIsPrescribed(True)
        cp.setPrescribedFunction(sp)
        pert_coords.append(cp)

    state = model.initSystem()
    for c in neck_coords:
        c.setIsPrescribed(state, False)
    for cp in pert_coords:
        cp.setSpeedValue(state, 0.0)

    model.realizePosition(state)
    spine = model.getBodySet().get("spine")
    skull = model.getBodySet().get("skull")
    R_ts0 = _mat33_np(spine.getTransformInGround(state).R()).T @ _mat33_np(skull.getTransformInGround(state).R())

    q = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
    for idx in range(4):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/obs_q{idx}", q.get(idx))
    for sv in ("rot_err_int_x", "rot_err_int_y", "rot_err_int_z", "vol_filt_pos_x", "vol_filt_pos_y", "vol_filt_pos_z"):
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/{sv}", 0.0)

    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        name = m.getName()
        if name.startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation"))) if m.hasProperty("default_activation") else 0.030
        m.setActivation(state, a0)
        gd0 = 100.0 * k_gd * (0.25 + 0.75 * a0)
        gs0 = 100.0 * k_gs * a0
        fdyn0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fstat0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        m.setStateVariableValue(state, "spindle/dynamic_activation", fdyn0)
        m.setStateVariableValue(state, "spindle/static_activation", fstat0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fdyn_{name}", fdyn0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fstat_{name}", fstat0)

    model.equilibrateMuscles(state)

    manager = osim.Manager(model)
    manager.setWriteToStorage(False)
    manager.setPerformAnalyses(False)
    manager.setIntegratorMethod(5)  # SemiExplicitEuler2
    manager.setIntegratorAccuracy(1e-3)
    manager.setIntegratorMinimumStepSize(1e-4)
    manager.setIntegratorMaximumStepSize(0.001)
    state.setTime(0.0)
    manager.initialize(state)

    coord_map = {c.getName(): c for c in neck_coords}
    coord_q0 = {nm: float(c.getValue(state)) for nm, c in coord_map.items()}
    coord_hist: Dict[str, List[float]] = {nm: [] for nm in coord_map}
    t_list: List[float] = []
    p_rel_list: List[float] = []
    r_rel_list: List[float] = []
    y_rel_list: List[float] = []

    step = 0.005
    cur_t = 0.0
    aborted = False
    abort_reason = ""
    while cur_t < target_time - 1e-12:
        cur_t = min(cur_t + step, target_time)
        try:
            state = manager.integrate(cur_t)
            model.realizePosition(state)
        except Exception as e:
            aborted = True
            abort_reason = str(e).splitlines()[0]
            break
        R_sp = _mat33_np(spine.getTransformInGround(state).R())
        R_sk = _mat33_np(skull.getTransformInGround(state).R())
        w_vec = _so3_log_vec((R_sp.T @ R_sk) @ R_ts0.T)
        t_list.append(cur_t)
        r_rel_list.append(math.degrees(float(w_vec[0])))
        y_rel_list.append(math.degrees(float(w_vec[1])))
        p_rel_list.append(math.degrees(float(w_vec[2])))
        for nm, c in coord_map.items():
            coord_hist[nm].append(math.degrees(float(c.getValue(state)) - coord_q0[nm]))

    t_arr = np.asarray(t_list, dtype=float)
    eval_start = 5.0
    m_post = t_arr >= eval_start
    result: Dict[str, Any] = {
        "tag": tag,
        "mode": mode,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    if np.sum(m_post) >= 50 and not aborted:
        t_fit = t_arr[m_post]
        p_arr = np.asarray(p_rel_list, dtype=float)
        r_arr = np.asarray(r_rel_list, dtype=float)
        y_arr = np.asarray(y_rel_list, dtype=float)

        if mode == "APEO":
            main_arr = -p_arr[m_post]
            fr = _fit_harmonics(t_fit, main_arr, freqs, phases, amps_in, delay, eval_start, tgt_gains, tgt_phases)
            result["freq_results"] = fr
            # Per-vertebra pitch harmonic extraction at 7.927 Hz (using -theta so extension sign matches APEO!)
            seg_7p9: Dict[str, Dict[str, float]] = {}
            for cname in PITCH_CHAIN:
                y_seg = -np.asarray(coord_hist[cname], dtype=float)[m_post]
                s_fr = _fit_harmonics(t_fit, y_seg, freqs, phases, amps_in, delay, eval_start)
                k_top = f"{float(freqs[-1]):.3f}"
                seg_7p9[cname] = {
                    "gain_deg_per_m": s_fr[k_top]["sim_gain"],
                    "raw_phase_deg": round(s_fr[k_top]["sim_phase"], 2),
                    "peak_deg": round(float(np.max(np.abs(y_seg))), 3),
                }
            result["seg_pitch_7p927hz"] = seg_7p9
        else:
            # Coupling audit across all 8 cervical levels + skull-to-spine net
            prim_arr = y_arr[m_post] if mode == "YawMA" else r_arr[m_post]
            seg_summary: Dict[str, Any] = {}
            for lvl in SEG_LEVELS:
                lvl_out: Dict[str, Any] = {}
                for ax in ("pitch", "roll", "yaw"):
                    cn = f"{lvl}_{ax}"
                    if cn in coord_hist:
                        arr = np.asarray(coord_hist[cn], dtype=float)[m_post]
                        lvl_out[f"{ax}_max_deg"] = round(float(np.max(np.abs(arr))), 3)
                        lvl_out[f"{ax}_rms_deg"] = round(float(np.sqrt(np.mean(arr ** 2))), 3)
                        if ax in ("roll", "yaw"):
                            # Correlation sign with same-segment primary motion (if present) or net primary
                            p_col = coord_hist.get(f"{lvl}_yaw" if mode == "YawMA" else f"{lvl}_roll")
                            if p_col is not None:
                                pa = np.asarray(p_col, dtype=float)[m_post]
                                if np.std(pa) > 1e-6 and np.std(arr) > 1e-6:
                                    lvl_out[f"{ax}_corr_with_prim"] = round(float(np.corrcoef(pa, arr)[0, 1]), 3)
                # Coupled ratio within level (coupled / primary)
                if mode == "YawMA" and "yaw_max_deg" in lvl_out and "roll_max_deg" in lvl_out and lvl_out["yaw_max_deg"] > 1e-4:
                    lvl_out["roll_over_yaw_ratio"] = round(lvl_out["roll_max_deg"] / lvl_out["yaw_max_deg"], 3)
                if mode == "LatEC" and "roll_max_deg" in lvl_out and "yaw_max_deg" in lvl_out and lvl_out["roll_max_deg"] > 1e-4:
                    lvl_out["yaw_over_roll_ratio"] = round(lvl_out["yaw_max_deg"] / lvl_out["roll_max_deg"], 3)
                seg_summary[lvl] = lvl_out

            result["skull_rel_max_deg"] = {
                "pitch": round(float(np.max(np.abs(p_arr[m_post]))), 3),
                "roll": round(float(np.max(np.abs(r_arr[m_post]))), 3),
                "yaw": round(float(np.max(np.abs(y_arr[m_post]))), 3),
            }
            result["by_vertebra"] = seg_summary

    return result


def _plot_diagnostic(apeo_rows: List[Dict[str, Any]], coupling_rows: Dict[str, Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.suptitle("Kuo20DOF v2: APEO 7.927 Hz Root-Cause Decomposition & Per-Vertebra Coupling Audit", fontsize=13.5, fontweight="bold")
    ax_g, ax_p = axes[0]
    ax_seg, ax_cpl = axes[1]

    colors = {
        "D0_full_v2": ("#1d4ed8", "-", "Full Closed-Loop"),
        "D1_passive_u0": ("#64748b", "--", "Passive (u0, VCR/CCR OFF)"),
        "D2_ccr_only": ("#059669", "-.", "CCR Only (VCR OFF)"),
        "D3_vcr_only": ("#dc2626", ":", "VCR Only (CCR OFF)"),
        "D4_low_pccr_slow_ode": ("#d97706", "-", "Low p_ccr=18, slow ODE"),
        "D5_no_lead_comp": ("#7c3aed", "--", "No Lead Compensators"),
    }

    plotted_tgt = False
    for r in apeo_rows:
        if r.get("aborted") or "freq_results" not in r:
            continue
        pts = sorted(r["freq_results"].values(), key=lambda x: x["freq_hz"])
        f_hz = [x["freq_hz"] for x in pts]
        if not plotted_tgt:
            ax_g.loglog(f_hz, [x["target_gain"] for x in pts], "ko-", lw=1.4, ms=5, label="Human Target")
            ax_p.semilogx(f_hz, [x["target_phase"] for x in pts], "ko-", lw=1.4, ms=5, label="Human Target")
            plotted_tgt = True
        col, ls, lbl = colors[r["tag"]]
        ax_g.loglog(f_hz, [x["sim_gain"] for x in pts], color=col, ls=ls, marker=".", lw=1.7, label=lbl)
        ax_p.semilogx(f_hz, [x["sim_phase"] for x in pts], color=col, ls=ls, marker=".", lw=1.7, label=lbl)

    ax_g.axvline(7.927, color="#ef4444", alpha=0.4, ls="--")
    ax_p.axvline(7.927, color="#ef4444", alpha=0.4, ls="--")
    ax_g.set_title("APEO Gain (deg/m) across Causal Ablations")
    ax_p.set_title("APEO Phase (deg) — Why 7.927 Hz Leads by +47°")
    ax_g.set_xlabel("Frequency (Hz)")
    ax_p.set_xlabel("Frequency (Hz)")
    ax_g.set_ylabel("Gain (deg/m)")
    ax_p.set_ylabel("Phase (deg)")
    ax_g.grid(True, which="both", alpha=0.25)
    ax_p.grid(True, which="both", alpha=0.25)
    ax_g.legend(fontsize=8, loc="lower right")
    ax_p.legend(fontsize=8, loc="lower left")

    # Bottom-Left: Per-vertebra 7.927 Hz pitch amplitude across C7-T1 -> C0-C1
    x_idx = np.arange(len(PITCH_CHAIN))
    short_lbl = [s.replace("_pitch", "").replace("_", "-") for s in PITCH_CHAIN]
    for tag_k in ("D0_full_v2", "D1_passive_u0", "D2_ccr_only", "D3_vcr_only"):
        row = next((x for x in apeo_rows if x["tag"] == tag_k), None)
        if row and "seg_pitch_7p927hz" in row:
            gains = [row["seg_pitch_7p927hz"][c]["gain_deg_per_m"] for c in PITCH_CHAIN]
            col, ls, lbl = colors[tag_k]
            ax_seg.plot(x_idx, gains, color=col, ls=ls, marker="o", lw=1.7, label=lbl)
    ax_seg.set_xticks(x_idx)
    ax_seg.set_xticklabels(short_lbl)
    ax_seg.set_title("Per-Vertebra Pitch Gain at 7.927 Hz (deg/m)")
    ax_seg.set_ylabel("Segment 7.927 Hz Gain (deg/m)")
    ax_seg.grid(True, alpha=0.25)
    ax_seg.legend(fontsize=8)

    # Bottom-Right: Coupled Motion Profile (Roll in YawMA & Yaw in LatEC)
    s_lvls = [s.replace("_", "-") for s in SEG_LEVELS]
    xi = np.arange(len(SEG_LEVELS))
    w = 0.36
    yaw_r = coupling_rows.get("C_YawMA_full", {}).get("by_vertebra", {})
    lat_r = coupling_rows.get("C_LatEC_full", {}).get("by_vertebra", {})
    yawma_coupled_roll = [yaw_r.get(l, {}).get("roll_max_deg", 0.0) for l in SEG_LEVELS]
    latec_coupled_yaw = [lat_r.get(l, {}).get("yaw_max_deg", 0.0) for l in SEG_LEVELS]
    ax_cpl.bar(xi - w / 2, yawma_coupled_roll, width=w, color="#2563eb", alpha=0.85, label="YawMA: Coupled |Roll| (deg)")
    ax_cpl.bar(xi + w / 2, latec_coupled_yaw, width=w, color="#059669", alpha=0.85, label="LatEC: Coupled |Yaw| (deg)")
    ax_cpl.set_xticks(xi)
    ax_cpl.set_xticklabels(s_lvls)
    ax_cpl.set_title("20-DOF v2 Segmental Roll–Yaw Coupling Peak Amplitude")
    ax_cpl.set_ylabel("Peak Coupled Angle (deg)")
    ax_cpl.grid(True, axis="y", alpha=0.25)
    ax_cpl.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    shutil.copy2(OUT_PNG, ART_PNG)
    print(f"[PLOT] Saved {OUT_PNG} and copied to artifact.", flush=True)


def main() -> int:
    tasks = [
        ("D0_full_v2", "APEO", {}),
        ("D1_passive_u0", "APEO", {"enable_vcr": False, "enable_ccr": False}),
        ("D2_ccr_only", "APEO", {"enable_vcr": False, "enable_ccr": True}),
        ("D3_vcr_only", "APEO", {"enable_vcr": True, "enable_ccr": False}),
        ("D4_low_pccr_slow_ode", "APEO", {"p_ccr": 18.0, "tau_premotor_ode": 0.022}),
        ("D5_no_lead_comp", "APEO", {"enable_lead_compensators": False}),
        ("C_YawMA_full", "YawMA", {}),
        ("C_LatEC_full", "LatEC", {}),
    ]
    print(f"[DIAG] Launching 8 runs (6 APEO ablations + 2 coupling audits) at acc=1e-3 on 8 workers...", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_run_diag_worker, tasks))
    print(f"[DIAG] Finished all 8 runs in {time.perf_counter()-t0:.1f}s.", flush=True)

    apeo_rows = [r for r in rows if r["mode"] == "APEO"]
    coupling_rows = {r["tag"]: r for r in rows if r["mode"] in ("YawMA", "LatEC")}

    print("\n=== APEO @ 7.927 Hz CAUSAL DECOMPOSITION (Target: Gain=572.69, Phase=-247.6°) ===", flush=True)
    for r in apeo_rows:
        if r.get("aborted") or "freq_results" not in r:
            print(f"  {r['tag']:22s} | ABORTED ({r.get('abort_reason')})", flush=True)
            continue
        p79 = r["freq_results"]["7.927"]
        print(
            f"  {r['tag']:22s} | G={p79['sim_gain']:6.1f} ({p79['gain_db_diff']:+5.2f}dB, {p79['gain_pts']:6.1f}pt) "
            f"| Ph={p79['sim_phase']:6.1f}° ({p79['phase_err']:+5.1f}°, {p79['phase_pts']:6.1f}pt) | wall={r['wall_s']}s",
            flush=True,
        )

    for cname, r in coupling_rows.items():
        print(f"\n=== COUPLING AUDIT: {cname} (skull rel max: {r.get('skull_rel_max_deg')}) ===", flush=True)
        for lvl in SEG_LEVELS:
            d = r.get("by_vertebra", {}).get(lvl, {})
            print(f"  {lvl:6s}: {d}", flush=True)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"apeo_ablations": apeo_rows, "coupling_audit": coupling_rows}, f, indent=2)
    print(f"[SAVED] {OUT_JSON}", flush=True)
    _plot_diagnostic(apeo_rows, coupling_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
