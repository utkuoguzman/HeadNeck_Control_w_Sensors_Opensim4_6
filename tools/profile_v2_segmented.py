#!/usr/bin/env python3
"""3-window segmented Bode breakdown profile (Quiet / Ramp / Steady Full-Amplitude) for Kuo20DOF v2."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
    "SIMB_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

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
    _build_t1_pivot_splines,
    _mat33_np,
    _so3_log_vec,
)
from scripts.run_roll_yaw_baseline import (
    _read_csv_cols,
    build_c2_multisine_spline,
    get_latec_amplitudes,
    load_aligned_data,
)
from scripts.tune_roll_and_yaw import build_c2_zero_offset_spline_yaw

V1_OSIM = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF.osim")
V2_OSIM = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
CHAMP_JSON = os.path.join(_ROOT, "logs", "kuo20_5axis_clean_sub5k_champion.json")
TMP_DIR = os.path.join(_ROOT, "logs", "_profile_seg_tmp")
OUT_JSON = os.path.join(_ROOT, "logs", "v2_segmented_breakdown_profile.json")


def _load_overrides() -> Dict[str, Any]:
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


def _make_xml_variant(
    src_path: str,
    dst_path: str,
    *,
    strip_wraps: bool = False,
    disable_ligaments: bool = False,
    rigid_all: bool = False,
) -> None:
    tree = ET.parse(src_path)
    root = tree.getroot()
    if strip_wraps:
        for pws in root.findall(".//PathWrapSet"):
            objs = pws.find("objects")
            if objs is not None:
                for ch in list(objs):
                    objs.remove(ch)
    f_objs = root.find(".//ForceSet/objects")
    if f_objs is not None:
        for frc in list(f_objs):
            if frc.tag == "DynamicLigamentForce" and disable_ligaments:
                af = frc.find("appliesForce")
                if af is None:
                    af = ET.SubElement(frc, "appliesForce")
                af.text = "false"
            if rigid_all and "Muscle" in frc.tag:
                itc = frc.find("ignore_tendon_compliance")
                if itc is None:
                    itc = ET.SubElement(frc, "ignore_tendon_compliance")
                itc.text = "true"
    tree.write(dst_path, encoding="utf-8", xml_declaration=True)


def _build_prescribed_mode(mode: str) -> Dict[str, Any]:
    delay = 0.8
    ramp_duration = 1.5
    pert_duration = 20.8 if mode in ("LatEC", "RollEC", "RollEC_T1") else 15.0
    prod_target_time = delay + pert_duration  # Exact production spline length!

    if mode == "APEO":
        ordered_targets = sorted(CANONICAL_TARGETS, key=lambda x: x[0])
        freqs = np.array([t[0] for t in ordered_targets], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps = np.array([0.0215 * (0.835 / f) / math.sqrt(K) for f in freqs], dtype=float)
        sp, _ = build_c2_multisine_spline(freqs, amps, phases, delay, ramp_duration, prod_target_time)
        return {"spine_tx": sp}
    if mode == "LatEC":
        df_lat, _ = load_aligned_data()
        freqs = np.array(df_lat["Frequency_Hz"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps = np.array(get_latec_amplitudes(freqs), dtype=float)
        sp, _ = build_c2_multisine_spline(freqs, amps, phases, delay, ramp_duration, prod_target_time)
        return {"spine_tz": sp}
    if mode == "PitchMA":
        df_pitch = _read_csv_cols(
            os.path.join(_ROOT, "extracted_data", "Happee_2023", "PitchMA_Fig8", "aligned_PitchMA_Pitch_data.csv")
        )
        freqs = np.array(df_pitch["Frequency_Hz"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_rad = np.radians(np.array([3.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float))
        return _build_t1_pivot_splines("pitch", freqs, amps_rad, phases, delay, ramp_duration, prod_target_time)
    if mode == "RollEC":
        df_roll = _read_csv_cols(
            os.path.join(_ROOT, "extracted_data", "Happee_2023", "RollEC_Fig7", "aligned_RollEC_Roll_data.csv")
        )
        freqs = np.array(df_roll["Frequency_Hz"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_rad = np.radians(np.array([2.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float))
        sp, _ = build_c2_zero_offset_spline_yaw(freqs, amps_rad, phases, delay, ramp_duration, prod_target_time)
        return {"gndroll": sp}
    raise ValueError(f"Unsupported mode: {mode}")


def _run_segmented_worker(task: Tuple[str, str, str, Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    case_tag, mode, osim_path, overrides, opts = task
    ensure_libraries_loaded()

    model = osim.Model(osim_path)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        ctrl = model.updControllerSet().get(i)
        if ctrl.getConcreteClassName() == "FixationController":
            ctrl.set_enabled(False)
        elif ctrl.getConcreteClassName() == "HeadNeckNeuralController":
            controller = ctrl
    if controller is None:
        raise RuntimeError(f"HeadNeckNeuralController not found in {osim_path}")

    bool_state, _, _ = apply_cli_overrides_and_inspect(controller, list(overrides.items()))
    for _off_prop in (
        "enable_gvs", "enable_auditory_fusion", "enable_visual_fusion",
        "enable_eye_afferents", "enable_eye_head_synergy", "enable_gaze_ray_priority",
    ):
        if controller.hasProperty(_off_prop):
            osim.PropertyHelper.setValueBool(False, controller.updPropertyByName(_off_prop))
            bool_state[_off_prop] = False

    k_gamma_dyn_raw = osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn"))
    k_gamma_stat_raw = osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat"))
    fusimotor_on = bool_state["enable_fusimotor"]
    k_gdyn_eff = min(max(k_gamma_dyn_raw, 0.0), 1.0) if fusimotor_on else 0.0
    k_gstat_eff = min(max(k_gamma_stat_raw, 0.0), 1.0) if fusimotor_on else 0.0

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

    prescribed = _build_prescribed_mode(mode)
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
        gd0 = 100.0 * k_gdyn_eff * (0.25 + 0.75 * a0)
        gs0 = 100.0 * k_gstat_eff * a0
        fdyn0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fstat0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        m.setStateVariableValue(state, "spindle/dynamic_activation", fdyn0)
        m.setStateVariableValue(state, "spindle/static_activation", fstat0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fdyn_{name}", fdyn0)
        model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fstat_{name}", fstat0)

    model.equilibrateMuscles(state)
    q0_neck = [float(c.getValue(state)) for c in neck_coords]

    manager = osim.Manager(model)
    manager.setWriteToStorage(False)
    manager.setPerformAnalyses(False)
    manager.setIntegratorMethod(5)  # SemiExplicitEuler2
    manager.setIntegratorAccuracy(float(opts.get("accuracy", 1e-4)))
    manager.setIntegratorMinimumStepSize(1e-4)
    manager.setIntegratorMaximumStepSize(float(opts.get("dt_max", 0.001)))

    state.setTime(0.0)
    manager.initialize(state)

    # 3 windows: Quiet [0.0, 0.8], Ramp [0.8, 2.3], Steady Full-Amplitude [2.3, 6.3]
    windows = [("quiet", 0.8), ("ramp", 2.3), ("steady", 6.3)]
    step = 0.005
    cur_t = 0.0
    aborted = False
    abort_reason = ""
    win_wall: Dict[str, float] = {}
    win_dur = {"quiet": 0.8, "ramp": 1.5, "steady": 4.0}
    max_head_deg_steady = 0.0
    max_abs_dq_steady = 0.0

    for wname, w_end in windows:
        wt0 = time.perf_counter()
        while cur_t < w_end - 1e-12:
            cur_t = min(cur_t + step, w_end)
            try:
                state = manager.integrate(cur_t)
                model.realizePosition(state)
            except Exception as e:
                aborted = True
                abort_reason = str(e).splitlines()[0]
                break
            if wname == "steady":
                R_sp = _mat33_np(spine.getTransformInGround(state).R())
                R_sk = _mat33_np(skull.getTransformInGround(state).R())
                w_vec = _so3_log_vec((R_sp.T @ R_sk) @ R_ts0.T)
                prim_idx = 0 if mode == "RollEC" else 2  # Roll (X) vs Pitch (Z)
                ang_deg = abs(math.degrees(float(w_vec[prim_idx])))
                if ang_deg > max_head_deg_steady:
                    max_head_deg_steady = ang_deg
                dq_max = max(abs(float(c.getValue(state)) - q0) for c, q0 in zip(neck_coords, q0_neck))
                if dq_max > max_abs_dq_steady:
                    max_abs_dq_steady = dq_max
        win_wall[wname] = time.perf_counter() - wt0
        if aborted:
            break

    total_wall = sum(win_wall.values())
    return {
        "case": case_tag,
        "mode": mode,
        "quiet_wall_s": round(win_wall.get("quiet", 0.0), 3),
        "ramp_wall_s": round(win_wall.get("ramp", 0.0), 3),
        "steady_wall_s": round(win_wall.get("steady", 0.0), 3),
        "total_wall_s": round(total_wall, 3),
        "quiet_s_per_sim_s": round(win_wall.get("quiet", 0.0) / win_dur["quiet"], 3),
        "ramp_s_per_sim_s": round(win_wall.get("ramp", 0.0) / win_dur["ramp"], 3),
        "steady_s_per_sim_s": round(win_wall.get("steady", 0.0) / win_dur["steady"], 3),
        "max_head_deg_steady": round(max_head_deg_steady, 3),
        "max_abs_dq_rad_steady": round(max_abs_dq_steady, 4),
        "aborted": aborted,
        "abort_reason": abort_reason,
    }


def main() -> int:
    overrides = _load_overrides()
    os.makedirs(TMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    try:
        p_no_wraps = os.path.join(TMP_DIR, "v2_no_wraps.osim")
        p_no_ligs = os.path.join(TMP_DIR, "v2_no_ligs.osim")
        p_all_rigid = os.path.join(TMP_DIR, "v2_all_rigid.osim")
        _make_xml_variant(V2_OSIM, p_no_wraps, strip_wraps=True)
        _make_xml_variant(V2_OSIM, p_no_ligs, disable_ligaments=True)
        _make_xml_variant(V2_OSIM, p_all_rigid, rigid_all=True)

        cases: List[Tuple[str, str, Dict[str, Any]]] = [
            ("S0_v1_exact", V1_OSIM, {}),
            ("S1_v2_exact", V2_OSIM, {}),
            ("S2_v2_no_wraps", p_no_wraps, {}),
            ("S3_v2_no_ligaments", p_no_ligs, {}),
            ("S4_v2_all_rigid_tendon", p_all_rigid, {}),
            ("S5_v2_acc_1e3", V2_OSIM, {"accuracy": 1e-3, "dt_max": 0.002}),
        ]
        modes = ["APEO", "PitchMA", "RollEC"]
        tasks = [
            (case_tag, mode, osim_path, overrides, opts)
            for case_tag, osim_path, opts in cases
            for mode in modes
        ]

        n_workers = min(6, max(1, (os.cpu_count() or 6) // 2))
        print(
            f"[PROFILE SEG] Launching {len(tasks)} segmented runs (Quiet 0-0.8s, Ramp 0.8-2.3s, Steady 2.3-6.3s) "
            f"across {n_workers} workers (cpu_count={os.cpu_count()})...",
            flush=True,
        )
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            rows = list(pool.map(_run_segmented_worker, tasks))
        elapsed = time.perf_counter() - t0
        print(f"[PROFILE SEG] All {len(rows)} runs finished in {elapsed:.1f}s.", flush=True)

        # Compute steady speedup relative to S1_v2_exact per mode
        by_mode_case: Dict[Tuple[str, str], Dict[str, Any]] = {(r["mode"], r["case"]): r for r in rows}
        for r in rows:
            ref = by_mode_case[(r["mode"], "S1_v2_exact")]
            rs = ref["steady_s_per_sim_s"]
            cs = r["steady_s_per_sim_s"]
            r["steady_speedup_vs_v2"] = round(rs / cs, 3) if (rs > 0 and cs > 0) else 0.0

        for mode in modes:
            print(f"\n=== MODE: {mode} ===", flush=True)
            print(
                f"  {'Case':24s} | {'Quiet':>7s} | {'Ramp':>7s} | {'Steady':>7s} | {'SpdUp':>6s} | {'MaxAng':>7s} | {'Max|dq|':>7s} | Abrt",
                flush=True,
            )
            print("  " + "-" * 92, flush=True)
            for case_tag, _, _ in cases:
                r = by_mode_case[(mode, case_tag)]
                print(
                    f"  {case_tag:24s} | {r['quiet_s_per_sim_s']:6.2f}s | {r['ramp_s_per_sim_s']:6.2f}s | "
                    f"{r['steady_s_per_sim_s']:6.2f}s | {r['steady_speedup_vs_v2']:5.2f}x | "
                    f"{r['max_head_deg_steady']:5.2f}° | {r['max_abs_dq_rad_steady']:7.4f} | {r['aborted']}",
                    flush=True,
                )

        payload = {
            "meta": {"n_workers": n_workers, "total_wall_s": round(elapsed, 2), "windows_s": {"quiet": [0.0, 0.8], "ramp": [0.8, 2.3], "steady": [2.3, 6.3]}},
            "results": rows,
        }
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[SAVED] {OUT_JSON}", flush=True)
        return 0
    finally:
        shutil.rmtree(TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
