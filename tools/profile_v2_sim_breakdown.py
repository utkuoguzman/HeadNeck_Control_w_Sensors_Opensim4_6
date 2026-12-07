#!/usr/bin/env python3
"""Quantitative CPU breakdown profile & OpenSim 4.6 FunctionBasedPath probe for Kuo20DOF v2."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "SIMBODY_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import opensim as osim

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import ensure_libraries_loaded
from scripts.generate_standard_plot import apply_cli_overrides_and_inspect
from scripts.run_kuo20dof_hyoid72_bode import BASE_COORDS, EYE_COORDS, _build_t1_pivot_splines, _so3_log_vec, _mat33_np
from scripts.run_roll_yaw_baseline import _read_csv_cols


V1_OSIM = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF.osim")
V2_OSIM = os.path.join(_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
CHAMP_JSON = os.path.join(_ROOT, "logs", "kuo20_5axis_clean_sub5k_champion.json")
TMP_DIR = os.path.join(_ROOT, "logs", "_profile_tmp")
OUT_JSON = os.path.join(_ROOT, "logs", "v2_sim_breakdown_profile.json")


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
    delete_eoms: bool = False,
    rigid_hyoids: bool = False,
    rigid_all: bool = False,
    delete_controllers: bool = False,
    delete_all_muscles: bool = False,
) -> None:
    tree = ET.parse(src_path)
    root = tree.getroot()
    if strip_wraps:
        for pws in root.findall(".//PathWrapSet"):
            objs = pws.find("objects")
            if objs is not None:
                for ch in list(objs):
                    objs.remove(ch)

    if delete_controllers:
        c_objs = root.find(".//ControllerSet/objects")
        if c_objs is not None:
            for ch in list(c_objs):
                c_objs.remove(ch)

    f_objs = root.find(".//ForceSet/objects")
    if f_objs is not None:
        hyoid_re = re.compile(r"(hyoid|digastric|mylohyoid|geniohyoid|stylohyoid)", re.I)
        for frc in list(f_objs):
            if frc.tag == "DynamicLigamentForce" and disable_ligaments:
                af = frc.find("appliesForce")
                if af is None:
                    af = ET.SubElement(frc, "appliesForce")
                af.text = "false"
            if "Muscle" in frc.tag:
                name = frc.attrib.get("name", "")
                if delete_all_muscles:
                    f_objs.remove(frc)
                    continue
                if delete_eoms and (name.startswith("r_") or name.startswith("l_")):
                    f_objs.remove(frc)
                    continue
                make_rigid = rigid_all
                if rigid_hyoids and hyoid_re.search(name):
                    lo = float(frc.findtext("optimal_fiber_length") or 1.0)
                    lt = float(frc.findtext("tendon_slack_length") or 0.0)
                    if lo > 0 and (lt / lo) < 0.25:
                        make_rigid = True
                if make_rigid:
                    itc = frc.find("ignore_tendon_compliance")
                    if itc is None:
                        itc = ET.SubElement(frc, "ignore_tendon_compliance")
                    itc.text = "true"

    if delete_eoms:
        c_objs = root.find(".//ControllerSet/objects")
        if c_objs is not None:
            for ch in list(c_objs):
                if ch.tag == "FixationController":
                    c_objs.remove(ch)

    tree.write(dst_path, encoding="utf-8", xml_declaration=True)


def _setup_model_and_state(
    osim_path: str,
    overrides: Dict[str, Any],
    *,
    disable_controller: bool = False,
    setup_pitchma: bool = False,
    target_time: float = 2.0,
) -> Tuple[osim.Model, osim.SimTKState, List[osim.Coordinate], List[int], Any]:
    model = osim.Model(osim_path)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        ctrl = model.updControllerSet().get(i)
        if ctrl.getConcreteClassName() == "FixationController":
            ctrl.set_enabled(False)
        elif ctrl.getConcreteClassName() == "HeadNeckNeuralController":
            controller = ctrl
    if controller is None and not disable_controller:
        raise RuntimeError(f"HeadNeckNeuralController not found in {osim_path}")

    if controller is not None:
        bool_state, _, _ = apply_cli_overrides_and_inspect(controller, list(overrides.items()))
        for _off_prop in (
            "enable_gvs", "enable_auditory_fusion", "enable_visual_fusion",
            "enable_eye_afferents", "enable_eye_head_synergy", "enable_gaze_ray_priority",
        ):
            if controller.hasProperty(_off_prop):
                osim.PropertyHelper.setValueBool(False, controller.updPropertyByName(_off_prop))
                bool_state[_off_prop] = False

        if disable_controller:
            controller.set_enabled(False)

        k_gamma_dyn_raw = osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_dyn"))
        k_gamma_stat_raw = osim.PropertyHelper.getValueDouble(controller.getPropertyByName("K_gamma_stat"))
        fusimotor_on = bool_state["enable_fusimotor"]
        k_gdyn_eff = min(max(k_gamma_dyn_raw, 0.0), 1.0) if fusimotor_on else 0.0
        k_gstat_eff = min(max(k_gamma_stat_raw, 0.0), 1.0) if fusimotor_on else 0.0
    else:
        k_gdyn_eff = 0.0
        k_gstat_eff = 0.0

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

    pert_coords: List[osim.Coordinate] = []
    if setup_pitchma:
        df_pitch = _read_csv_cols(
            os.path.join(_ROOT, "extracted_data", "Happee_2023", "PitchMA_Fig8", "aligned_PitchMA_Pitch_data.csv")
        )
        freqs = np.array(df_pitch["Frequency_Hz"], dtype=float)
        K = len(freqs)
        phases = np.array([math.pi * k * (k - 1) / K for k in range(K)], dtype=float)
        amps_deg = np.array([3.5 * (0.50 / f) / math.sqrt(K) for f in freqs], dtype=float)
        prescribed = _build_t1_pivot_splines("pitch", freqs, np.radians(amps_deg), phases, 0.8, 1.5, target_time)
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
    if controller is not None:
        skull = model.getBodySet().get("skull")
        q = osim.Rotation(skull.getTransformInGround(state).R()).convertRotationToQuaternion()
        for idx in range(4):
            model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/obs_q{idx}", q.get(idx))
        for sv in ("rot_err_int_x", "rot_err_int_y", "rot_err_int_z", "vol_filt_pos_x", "vol_filt_pos_y", "vol_filt_pos_z"):
            model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/{sv}", 0.0)

    muscles = model.updMuscles()
    active_muscle_indices: List[int] = []
    for i in range(muscles.getSize()):
        m = muscles.get(i)
        name = m.getName()
        if name.startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        active_muscle_indices.append(i)
        a0 = float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation"))) if m.hasProperty("default_activation") else 0.030
        m.setActivation(state, a0)
        gd0 = 100.0 * k_gdyn_eff * (0.25 + 0.75 * a0)
        gs0 = 100.0 * k_gstat_eff * a0
        fdyn0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0)
        fstat0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0)
        m.setStateVariableValue(state, "spindle/dynamic_activation", fdyn0)
        m.setStateVariableValue(state, "spindle/static_activation", fstat0)
        if controller is not None:
            model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fdyn_{name}", fdyn0)
            model.setStateVariableValue(state, f"/controllerset/VCR_CCR_Controller/sp_fstat_{name}", fstat0)

    model.equilibrateMuscles(state)
    return model, state, neck_coords, active_muscle_indices, controller


def run_part_a(overrides: Dict[str, Any], variants: Dict[str, Tuple[str, bool]]) -> Dict[str, Any]:
    print("\n=== PART A: NON-CACHED PER-STAGE MICRO-BENCHMARKS (N=100, perturbed posture) ===", flush=True)
    res: Dict[str, Any] = {}
    N = 100
    for tag, (path, dis_ctrl) in variants.items():
        model, state, neck_coords, act_idx, _ = _setup_model_and_state(
            path, overrides, disable_controller=dis_ctrl, setup_pitchma=True, target_time=1.0
        )
        # Advance briefly past t=0 so controller history / initialization reflect steady stepping
        mgr = osim.Manager(model)
        mgr.setWriteToStorage(False)
        mgr.setPerformAnalyses(False)
        mgr.setIntegratorMethod(5)
        mgr.setIntegratorAccuracy(1e-4)
        mgr.setIntegratorMinimumStepSize(1e-4)
        mgr.setIntegratorMaximumStepSize(0.001)
        state.setTime(0.0)
        mgr.initialize(state)
        state = mgr.integrate(0.95)
        model.realizePosition(state)
        q_coord = neck_coords[0]
        q0 = q_coord.getValue(state)
        t_pos = t_vel = t_dyn = t_acc = 0.0
        for it in range(N):
            q_coord.setValue(state, q0 + (1e-6 if (it % 2 == 0) else -1e-6))
            t0 = time.perf_counter()
            model.realizePosition(state)
            t1 = time.perf_counter()
            model.realizeVelocity(state)
            t2 = time.perf_counter()
            model.realizeDynamics(state)
            t3 = time.perf_counter()
            model.realizeAcceleration(state)
            t4 = time.perf_counter()
            t_pos += (t1 - t0)
            t_vel += (t2 - t1)
            t_dyn += (t3 - t2)
            t_acc += (t4 - t3)

        # Jacobian sweep across active neck muscles x 20 neck DOFs (representative of >0.10 rad controller sweep)
        muscles = model.getMuscles()
        t_j0 = time.perf_counter()
        n_jac_sweeps = 5
        for it in range(n_jac_sweeps):
            q_coord.setValue(state, q0 + (1e-6 if (it % 2 == 0) else -1e-6))
            model.realizePosition(state)
            for mi in act_idx:
                mus = muscles.get(mi)
                for c in neck_coords:
                    _ = mus.computeMomentArm(state, c)
        t_jac = (time.perf_counter() - t_j0) / n_jac_sweeps

        pos_ms = 1000.0 * t_pos / N
        vel_ms = 1000.0 * t_vel / N
        dyn_ms = 1000.0 * t_dyn / N
        acc_ms = 1000.0 * t_acc / N
        tot_ms = pos_ms + vel_ms + dyn_ms + acc_ms
        jac_ms = 1000.0 * t_jac
        res[tag] = {
            "pos_ms": round(pos_ms, 4),
            "vel_ms": round(vel_ms, 4),
            "dyn_ms": round(dyn_ms, 4),
            "acc_ms": round(acc_ms, 4),
            "total_step_ms": round(tot_ms, 4),
            "jac_sweep_ms": round(jac_ms, 3),
            "n_active_muscles": len(act_idx),
            "n_neck_dofs": len(neck_coords),
        }
        print(
            f"  {tag:22s} | pos={pos_ms:6.3f}ms vel={vel_ms:6.3f}ms dyn={dyn_ms:6.3f}ms acc={acc_ms:6.3f}ms "
            f"| total={tot_ms:6.3f}ms | jac_sweep({len(act_idx)}x{len(neck_coords)})={jac_ms:6.2f}ms",
            flush=True,
        )
    return res


def run_part_b(
    overrides: Dict[str, Any],
    cases: List[Tuple[str, str, Dict[str, Any]]],
    target_time: float = 2.0,
    ref_wall_in: Optional[float] = None,
) -> Tuple[Dict[str, Any], Optional[osim.TimeSeriesTable]]:
    print(f"\n=== PART B: END-TO-END FORWARD INTEGRATION ABLATIONS (PitchMA, T={target_time:.1f}s) ===", flush=True)
    res: Dict[str, Any] = {}
    ref_wall: Optional[float] = ref_wall_in
    b1_coord_table: Optional[osim.TimeSeriesTable] = None

    for tag, path, opts in cases:
        dis_ctrl = bool(opts.get("disable_controller", False))
        integ_method = int(opts.get("method", 5))
        dt_max = float(opts.get("dt_max", 0.001))
        acc = float(opts.get("accuracy", 1e-4))
        record_coords = bool(opts.get("record_coords", False))

        model, state, _, _, _ = _setup_model_and_state(
            path, overrides, disable_controller=dis_ctrl, setup_pitchma=True, target_time=target_time
        )
        manager = osim.Manager(model)
        manager.setWriteToStorage(False)
        manager.setPerformAnalyses(False)
        manager.setIntegratorMethod(integ_method)
        manager.setIntegratorAccuracy(acc)
        manager.setIntegratorMinimumStepSize(1e-4)
        manager.setIntegratorMaximumStepSize(dt_max)

        state.setTime(0.0)
        manager.initialize(state)

        spine = model.getBodySet().get("spine")
        skull = model.getBodySet().get("skull")
        model.realizePosition(state)
        R_ts0 = _mat33_np(spine.getTransformInGround(state).R()).T @ _mat33_np(skull.getTransformInGround(state).R())

        all_coords = [model.getCoordinateSet().get(i) for i in range(model.getCoordinateSet().getSize())]
        coord_labels = [c.getName() for c in all_coords]
        rec_times: List[float] = []
        rec_rows: List[List[float]] = []

        t0 = time.perf_counter()
        step = 0.005
        cur_t = 0.0
        max_pitch_deg = 0.0
        aborted = False
        abort_reason = ""
        n_outer = 0

        while cur_t < target_time - 1e-12:
            cur_t = min(cur_t + step, target_time)
            try:
                state = manager.integrate(cur_t)
                model.realizePosition(state)
                n_outer += 1
            except Exception as e:
                aborted = True
                abort_reason = str(e).splitlines()[0]
                break
            R_sp = _mat33_np(spine.getTransformInGround(state).R())
            R_sk = _mat33_np(skull.getTransformInGround(state).R())
            p_deg = abs(math.degrees(float(_so3_log_vec((R_sp.T @ R_sk) @ R_ts0.T)[2])))
            if p_deg > max_pitch_deg:
                max_pitch_deg = p_deg
            if record_coords and (n_outer % 10 == 0 or cur_t >= target_time - 1e-12):
                rec_times.append(float(state.getTime()))
                rec_rows.append([float(c.getValue(state)) for c in all_coords])

        wall_s = time.perf_counter() - t0
        if tag == "B1_v2_exact":
            ref_wall = wall_s
        speedup = (ref_wall / wall_s) if (ref_wall and wall_s > 0) else 1.0
        sec_per_sim_s = wall_s / max(cur_t, 1e-6)

        if record_coords and rec_times:
            tbl = osim.TimeSeriesTable()
            tbl.setColumnLabels(coord_labels)
            tbl.addTableMetaDataString("inDegrees", "no")
            for t_val, row in zip(rec_times, rec_rows):
                tbl.appendRow(t_val, osim.RowVector(row))
            b1_coord_table = tbl

        res[tag] = {
            "wall_s": round(wall_s, 3),
            "sec_per_sim_s": round(sec_per_sim_s, 3),
            "speedup_vs_v2": round(speedup, 3),
            "max_pitch_deg": round(max_pitch_deg, 3),
            "aborted": aborted,
            "abort_reason": abort_reason,
        }
        print(
            f"  {tag:24s} | wall={wall_s:6.2f}s | {sec_per_sim_s:5.2f} s/sim_s | speedup={speedup:4.2f}x "
            f"| max_pitch={max_pitch_deg:5.2f} deg | aborted={aborted}",
            flush=True,
        )
    return res, b1_coord_table


def run_part_c(
    overrides: Dict[str, Any],
    b1_coord_table: Optional[osim.TimeSeriesTable],
    ref_wall: Optional[float] = None,
) -> Dict[str, Any]:
    print("\n=== PART C: OPENSIM 4.6 FunctionBasedPath & PolynomialPathFitter COMPATIBILITY PROBE ===", flush=True)
    model, state, neck_coords, act_idx, _ = _setup_model_and_state(V2_OSIM, overrides)
    for k, c in enumerate(neck_coords):
        c.setValue(state, 0.03 * ((-1.0) ** k))
    model.realizePosition(state)

    muscles = model.getMuscles()
    span_counts: List[Tuple[int, str]] = []
    for mi in act_idx:
        mus = muscles.get(mi)
        cnt = sum(1 for c in neck_coords if abs(mus.computeMomentArm(state, c)) > 1e-7)
        span_counts.append((cnt, mus.getName()))
    span_counts.sort(reverse=True)
    counts_only = [x[0] for x in span_counts]
    gt6 = sum(1 for x in counts_only if x > 6)
    print(
        f"  Active muscles ({len(span_counts)}): DOF span min={min(counts_only)}, "
        f"median={int(np.median(counts_only))}, max={max(counts_only)}, >6 DOFs={gt6}",
        flush=True,
    )
    print(f"  Top 5 longest-span muscles: {span_counts[:5]}", flush=True)

    probe: Dict[str, Any] = {
        "n_active_muscles": len(span_counts),
        "dof_span_min": int(min(counts_only)),
        "dof_span_median": int(np.median(counts_only)),
        "dof_span_max": int(max(counts_only)),
        "dof_span_gt6": int(gt6),
        "top5_muscles": span_counts[:5],
    }

    # Probe PolynomialPathFitter on a minimal cleaned v2 copy (without DynamicLigamentForce/Controller blocking? Wait: test directly on v2 first!)
    fit_dir = os.path.join(TMP_DIR, "poly_fit_out")
    os.makedirs(fit_dir, exist_ok=True)
    probe_osim = os.path.join(TMP_DIR, "v2_for_fitter.osim")
    # Unlock non-neck coordinates or leave v2 as-is; PolynomialPathFitter replaces locked coords without data with WeldJoints
    shutil.copy2(V2_OSIM, probe_osim)

    try:
        t0 = time.perf_counter()
        fitter = osim.PolynomialPathFitter()
        proc = osim.ModelProcessor(probe_osim)
        fitter.setModel(proc)
        if b1_coord_table is None:
            raise RuntimeError("No coordinate table recorded from B1")
        # Include only free neck coordinates + base coords in coordinate table? Test full coord table first.
        coord_path = os.path.join(TMP_DIR, "b1_coords.sto")
        osim.STOFileAdapter.write(b1_coord_table, coord_path)
        fitter.setCoordinateValues(osim.TableProcessor(coord_path))
        fitter.setOutputDirectory(fit_dir)
        fitter.setMinimumPolynomialOrder(2)
        fitter.setMaximumPolynomialOrder(3)
        fitter.setUseStepwiseRegression(True)
        fitter.setNumSamplesPerFrame(3)
        fitter.setIncludeMomentArmFunctions(True)
        fitter.setIncludeLengtheningSpeedFunction(True)
        fitter.setNumParallelThreads(4)
        fitter.run()
        fit_s = time.perf_counter() - t0
        out_files = sorted(os.listdir(fit_dir))
        print(f"  [PASS] PolynomialPathFitter.run() succeeded in {fit_s:.2f}s! Outputs: {out_files}", flush=True)

        fbp_xml = [f for f in out_files if f.endswith("FunctionBasedPaths.xml") or "FunctionBasedPath" in f]
        if not fbp_xml:
            raise RuntimeError(f"Expected FunctionBasedPaths XML not found in {out_files}")
        fbp_path = os.path.join(fit_dir, fbp_xml[0])

        # Apply ModOpReplacePathsWithFunctionBasedPaths onto v2 and verify Millard12EqMuscleWithAfferents + HeadNeckNeuralController!
        poly_model_path = os.path.join(TMP_DIR, "v2_polypath.osim")
        proc2 = osim.ModelProcessor(V2_OSIM)
        proc2.append(osim.ModOpReplacePathsWithFunctionBasedPaths(fbp_path))
        poly_model = proc2.process()
        poly_model.printToXML(poly_model_path)

        m_test, st_test, nc_test, ai_test, _ = _setup_model_and_state(
            poly_model_path, overrides, setup_pitchma=True, target_time=0.5
        )
        m_test.realizePosition(st_test)
        sample_m = m_test.getMuscles().get(ai_test[0])
        sample_l = sample_m.getLength(st_test)
        sample_ma = sample_m.computeMomentArm(st_test, nc_test[0])
        path_cls = sample_m.getPath().getConcreteClassName()

        # Quick 2.0s benchmark on poly_model_path to measure actual speedup!
        b_poly, _ = run_part_b(overrides, [("C_v2_poly_actual", poly_model_path, {})], target_time=2.0, ref_wall_in=ref_wall)

        probe.update({
            "fitter_success": True,
            "fitter_wall_s": round(fit_s, 3),
            "sample_muscle_path_class": path_cls,
            "sample_length": round(float(sample_l), 6),
            "sample_moment_arm": round(float(sample_ma), 6),
            "poly_2s_bench": b_poly["C_v2_poly_actual"],
        })
        print(
            f"  [PASS] Loaded Millard12EqMuscleWithAfferents with path='{path_cls}', "
            f"L={sample_l:.5f} m, r={sample_ma:.5f} m/rad",
            flush=True,
        )
    except Exception as e:
        probe["fitter_success"] = False
        probe["fitter_error"] = str(e)
        print(f"  [WARN] PolynomialPathFitter probe hit error: {e}", flush=True)

    return probe


def main() -> int:
    ensure_libraries_loaded()
    overrides = _load_overrides()
    os.makedirs(TMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    try:
        p_no_wraps = os.path.join(TMP_DIR, "v2_no_wraps.osim")
        p_no_wraps_no_ligs = os.path.join(TMP_DIR, "v2_no_wraps_no_ligs.osim")
        p_no_wraps_no_eoms = os.path.join(TMP_DIR, "v2_no_wraps_no_eoms.osim")
        p_no_wraps_rigid = os.path.join(TMP_DIR, "v2_no_wraps_rigid.osim")
        p_rigid_hyoids = os.path.join(TMP_DIR, "v2_rigid_hyoids.osim")
        p_all_rigid = os.path.join(TMP_DIR, "v2_all_rigid.osim")
        p_no_ligs = os.path.join(TMP_DIR, "v2_no_ligs.osim")
        p_no_ctrl_xml = os.path.join(TMP_DIR, "v2_no_ctrl_xml.osim")
        p_no_musc_xml = os.path.join(TMP_DIR, "v2_no_musc_xml.osim")

        _make_xml_variant(V2_OSIM, p_no_wraps, strip_wraps=True)
        _make_xml_variant(V2_OSIM, p_no_wraps_no_ligs, strip_wraps=True, disable_ligaments=True)
        _make_xml_variant(V2_OSIM, p_no_wraps_no_eoms, strip_wraps=True, delete_eoms=True)
        _make_xml_variant(V2_OSIM, p_no_wraps_rigid, strip_wraps=True, rigid_all=True)
        _make_xml_variant(V2_OSIM, p_rigid_hyoids, rigid_hyoids=True)
        _make_xml_variant(V2_OSIM, p_all_rigid, rigid_all=True)
        _make_xml_variant(V2_OSIM, p_no_ligs, disable_ligaments=True)
        _make_xml_variant(V2_OSIM, p_no_ctrl_xml, delete_controllers=True)
        _make_xml_variant(V2_OSIM, p_no_musc_xml, delete_controllers=True, delete_all_muscles=True, disable_ligaments=True)

        part_a = run_part_a(overrides, {
            "v1_exact": (V1_OSIM, False),
            "v2_exact": (V2_OSIM, False),
            "v2_no_wraps": (p_no_wraps, False),
            "v2_no_wraps_no_ligs": (p_no_wraps_no_ligs, False),
            "v2_no_ctrl_xml": (p_no_ctrl_xml, True),
            "v2_no_musc_xml": (p_no_musc_xml, True),
            "v2_no_wraps_rigid": (p_no_wraps_rigid, False),
        })

        part_b, b1_tbl = run_part_b(overrides, [
            ("B0_v1_exact", V1_OSIM, {}),
            ("B1_v2_exact", V2_OSIM, {"record_coords": True}),
            ("B2_v2_no_wraps", p_no_wraps, {}),
            ("B3_v2_no_wraps_no_eoms", p_no_wraps_no_eoms, {}),
            ("B4_v2_rigid_hyoids", p_rigid_hyoids, {}),
            ("B5_v2_all_rigid_tendon", p_all_rigid, {}),
            ("B6_v2_no_controller", V2_OSIM, {"disable_controller": True}),
            ("B6b_v2_no_ctrl_xml", p_no_ctrl_xml, {"disable_controller": True}),
            ("B7_v2_no_ligaments", p_no_ligs, {}),
            ("B8_v2_dtmax_2ms", V2_OSIM, {"dt_max": 0.002}),
            ("B9_v2_rkm_1e4", V2_OSIM, {"method": 3, "dt_max": 0.002, "accuracy": 1e-4}),
            ("B10_v2_acc_1e3", V2_OSIM, {"dt_max": 0.002, "accuracy": 1e-3}),
        ], target_time=2.0)

        part_c = run_part_c(overrides, b1_tbl, ref_wall=part_b["B1_v2_exact"]["wall_s"])

        payload = {
            "part_a_microbenchmarks": part_a,
            "part_b_forward_ablations": part_b,
            "part_c_polypath_probe": part_c,
        }
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[SAVED] {OUT_JSON}", flush=True)
        return 0
    finally:
        shutil.rmtree(TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
