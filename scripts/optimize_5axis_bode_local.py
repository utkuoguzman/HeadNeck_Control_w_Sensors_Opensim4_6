#!/usr/bin/env python3
"""Local Decoupled 3-Plane + Joint 5-Axis Optimization on HYOID_HeadNeckNeural_Model_Kuo20DOF.osim.

Maps effective 3-axis eigenvalues (K_ton, D_sc, K_phas, K_ccr) on [Roll(X), Yaw(Y), Pitch(Z)]
bijectively onto the coordinate-free physical tensor weights {I3, Kg3, Kdisc3, Gmu3} via
bounded linear least squares (scipy.optimize.lsq_linear), ensuring zero artificial
pitch/roll anisotropy cancellation while preserving strict Zero-RPY C++ invariance.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
import opensim as osim
from scipy.optimize import lsq_linear

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
for _p in (_ROOT, _SCRIPT_DIR, os.path.join(_ROOT, "util")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cmaes_worker_p22 import ensure_libraries_loaded
from scripts.run_kuo20dof_hyoid72_bode import MODEL_20DOF_PATH, run_kuo20_axis_worker
from unit_tests.common import read_out_vec3

ALL_5_MODES = ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC")
ALL_6_MODES = ("APEO", "LatEC", "YawMA", "PitchMA", "RollEC", "Vol3D")
CHAMP_IN = os.path.join(_ROOT, "logs", "kuo20_coop_m4night_final_champion.json")
STATE_OUT = os.path.join(_ROOT, "logs", "kuo20_5axis_local_opt_state.json")
CHAMP_OUT = os.path.join(_ROOT, "logs", "kuo20_5axis_clean_sub5k_champion.json")


class TensorBasisMapper:
    """Exact bijection between 3-axis eigen-gains [Roll(X), Yaw(Y), Pitch(Z)] and tensor weights."""

    def __init__(self, basis_4x3: Optional[np.ndarray] = None, model_path: Optional[str] = None) -> None:
        if basis_4x3 is None:
            basis_4x3 = self.measure_live_basis(model_path=model_path)
        # M rows = [Roll(X), Yaw(Y), Pitch(Z)], cols = [I3, Kg3, Kdisc3, Gmu3]
        self.M = np.asarray(basis_4x3, dtype=float)
        assert self.M.shape == (3, 4)

    @staticmethod
    def measure_live_basis(model_path: Optional[str] = None) -> np.ndarray:
        ensure_libraries_loaded()
        m = osim.Model(model_path or os.environ.get("KUO20_MODEL_PATH") or MODEL_20DOF_PATH)
        for ec in (
            "r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc",
            "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc",
        ):
            if m.getCoordinateSet().contains(ec):
                m.updCoordinateSet().get(ec).setDefaultLocked(True)
        zf = osim.Constant(0.0)
        for bc in ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz"):
            c = m.updCoordinateSet().get(bc)
            c.set_locked(False)
            c.setDefaultIsPrescribed(True)
            c.setPrescribedFunction(zf)
        for ctrl_idx in range(m.getControllerSet().getSize()):
            c_it = m.updControllerSet().get(ctrl_idx)
            if c_it.getConcreteClassName() == "FixationController":
                c_it.set_enabled(False)
        ctrl = next(
            m.updControllerSet().get(i)
            for i in range(m.getControllerSet().getSize())
            if m.getControllerSet().get(i).getConcreteClassName() == "HeadNeckNeuralController"
        )
        for _off_prop in (
            "enable_gvs",
            "enable_auditory_fusion",
            "enable_visual_fusion",
            "enable_eye_afferents",
            "enable_eye_head_synergy",
            "enable_gaze_ray_priority",
        ):
            if ctrl.hasProperty(_off_prop):
                osim.PropertyHelper.setValueBool(False, ctrl.updPropertyByName(_off_prop))
        st = m.initSystem()
        m.realizeDynamics(st)
        m.computeStateVariableDerivatives(st)
        cols = []
        for out_name in (
            "dbg_tensor_inertia_diag",
            "dbg_tensor_kgrav_diag",
            "dbg_tensor_kdisc_diag",
            "dbg_tensor_gmusc_diag",
        ):
            v = read_out_vec3(ctrl, out_name, st)
            cols.append([float(v[0]), float(v[1]), float(v[2])])
        return np.column_stack(cols)

    def _hz_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return M_hz ([Kg3, Gmu3] on Roll, Pitch) and Omega_hz ([Kg3/I3, Gmu3/I3] on Roll, Pitch)."""
        M_hz = self.M[np.ix_([0, 2], [1, 3])]
        Omega_hz = M_hz / self.M[[0, 2], 0:1]
        return M_hz, Omega_hz

    def read_eigen_from_params(self, p: Dict[str, float]) -> Dict[str, Any]:
        M_hz, Omega_hz = self._hz_matrices()
        w_ton = np.array([
            float(p.get("omega_ton", 0.0)) ** 2,
            float(p["alpha_grav_ton"]),
            float(p["c_disc_ton"]),
            float(p["gamma_musc_ton"]),
        ])
        w_ki = np.array([
            float(p["ki_grav_ton"]),
            float(p["c_musc_ki_ton"]),
        ])
        w_sc = np.array([
            max(0.0, float(p["omega_sc"])),
            float(p["c_grav_sc"]),
            float(p["c_disc_sc"]),
            float(p["beta_musc_sc"]),
        ])
        w_dpsc = np.array([
            float(p["c_omega_p_sc"]),
            float(p["c_musc_p_sc"]),
        ])
        w_ph = np.array([
            float(p["alpha_inert_phas"]),
            float(p["c_disc_phas"]),
            float(p["gamma_musc_phas"]),
        ])
        w_ccr = np.array([
            float(p["c_grav_ccr"]),
            float(p["c_disc_ccr"]),
            float(p["gamma_musc_ccr"]),
        ])
        w_kton_rw = np.array([float(p.get("rfn_kton_grav_gain", 0.0)), float(p.get("rfn_kton_musc_gain", 0.0))])
        w_dsc_rw  = np.array([float(p.get("rfn_dsc_grav_gain", 0.0)),  float(p.get("rfn_dsc_musc_gain", 0.0))])
        w_kccr_rw = np.array([float(p.get("rfn_ccr_grav_gain", 0.0)),  float(p.get("rfn_ccr_musc_gain", 0.0))])
        w_dccr_rw = np.array([float(p.get("rfn_dccr_grav_gain", 0.0)), float(p.get("rfn_dccr_musc_gain", 0.0))])
        return {
            "K_ton": np.maximum(0.0, self.M @ w_ton),
            "Ki_ton_xz": np.maximum(0.0, M_hz @ w_ki),
            "D_sc": np.maximum(0.0, self.M @ w_sc),
            "p_sc_yaw": max(0.5, float(p["p_sc"])),
            "dp_sc_xz": np.maximum(0.0, Omega_hz @ w_dpsc),
            "K_phas": np.maximum(0.0, self.M[:, 1:] @ w_ph),
            "K_ccr": np.maximum(0.0, self.M[:, 1:] @ w_ccr),
            "K_ton_rw_xz": np.maximum(0.0, M_hz @ w_kton_rw),
            "D_sc_rw_xz": np.maximum(0.0, M_hz @ w_dsc_rw),
            "K_ccr_rw_xz": np.maximum(0.0, M_hz @ w_kccr_rw),
            "D_ccr_rw_xz": np.maximum(0.0, M_hz @ w_dccr_rw),
        }

    def solve_weights_into_params(
        self,
        p_out: Dict[str, float],
        k_ton: Optional[np.ndarray] = None,
        ki_ton_xz: Optional[np.ndarray] = None,
        d_sc: Optional[np.ndarray] = None,
        p_sc_yaw: Optional[float] = None,
        dp_sc_xz: Optional[np.ndarray] = None,
        k_phas_xz: Optional[np.ndarray] = None,
        k_ccr: Optional[np.ndarray] = None,
        k_ton_rw_xz: Optional[np.ndarray] = None,
        d_sc_rw_xz: Optional[np.ndarray] = None,
        k_ccr_rw_xz: Optional[np.ndarray] = None,
        d_ccr_rw_xz: Optional[np.ndarray] = None,
    ) -> None:
        reg = 1e-5
        M_hz, Omega_hz = self._hz_matrices()
        if k_ton is not None:
            A = np.vstack([self.M, reg * np.eye(4)])
            b = np.concatenate([np.asarray(k_ton, dtype=float), np.zeros(4)])
            res = lsq_linear(A, b, bounds=([0.0, -30.0, -80.0, -45.0], [225.0, 30.0, 100.0, 45.0]))
            x = res.x
            p_out["omega_ton"] = float(math.sqrt(max(0.0, x[0])))
            p_out["alpha_grav_ton"] = float(x[1])
            p_out["c_disc_ton"] = float(x[2])
            p_out["gamma_musc_ton"] = float(x[3])
        if ki_ton_xz is not None:
            A = np.vstack([M_hz, reg * np.eye(2)])
            b = np.concatenate([np.asarray(ki_ton_xz, dtype=float), np.zeros(2)])
            res = lsq_linear(A, b, bounds=([-25.0, -40.0], [25.0, 40.0]))
            x = res.x
            p_out["ki_grav_ton"] = float(x[0])
            p_out["c_musc_ki_ton"] = float(x[1])
        if d_sc is not None:
            A = np.vstack([self.M, reg * np.eye(4)])
            b = np.concatenate([np.asarray(d_sc, dtype=float), np.zeros(4)])
            res = lsq_linear(A, b, bounds=([0.0, -18.0, -35.0, -25.0], [80.0, 18.0, 45.0, 25.0]))
            x = res.x
            p_out["omega_sc"] = float(x[0])
            p_out["c_grav_sc"] = float(x[1])
            p_out["c_disc_sc"] = float(x[2])
            p_out["beta_musc_sc"] = float(x[3])
        if p_sc_yaw is not None:
            p_out["p_sc"] = float(max(0.5, float(p_sc_yaw)))
        if dp_sc_xz is not None:
            A = np.vstack([Omega_hz, reg * np.eye(2)])
            b = np.concatenate([np.asarray(dp_sc_xz, dtype=float), np.zeros(2)])
            res = lsq_linear(A, b, bounds=([-12.0, -20.0], [12.0, 20.0]))
            x = res.x
            p_out["c_omega_p_sc"] = float(x[0])
            p_out["c_musc_p_sc"] = float(x[1])
        if k_phas_xz is not None:
            kp_xz = np.asarray(k_phas_xz, dtype=float)
            k_phas_3 = np.array([kp_xz[0], 2.0, kp_xz[1]], dtype=float)
            A = np.vstack([self.M[:, 1:], reg * np.eye(3)])
            b = np.concatenate([k_phas_3, np.zeros(3)])
            res = lsq_linear(A, b, bounds=([-50.0, -140.0, -90.0], [50.0, 140.0, 110.0]))
            x = res.x
            p_out["alpha_inert_phas"] = float(x[0])
            p_out["c_disc_phas"] = float(x[1])
            p_out["gamma_musc_phas"] = float(x[2])
        if k_ccr is not None:
            A = np.vstack([self.M[:, 1:], reg * np.eye(3)])
            b = np.concatenate([np.asarray(k_ccr, dtype=float), np.zeros(3)])
            res = lsq_linear(A, b, bounds=([-25.0, -55.0, -35.0], [25.0, 65.0, 45.0]))
            x = res.x
            p_out["c_grav_ccr"] = float(x[0])
            p_out["c_disc_ccr"] = float(x[1])
            p_out["gamma_musc_ccr"] = float(x[2])
        for target_vec, g_key, m_key in (
            (k_ton_rw_xz, "rfn_kton_grav_gain", "rfn_kton_musc_gain"),
            (d_sc_rw_xz,  "rfn_dsc_grav_gain",  "rfn_dsc_musc_gain"),
            (k_ccr_rw_xz, "rfn_ccr_grav_gain",  "rfn_ccr_musc_gain"),
            (d_ccr_rw_xz, "rfn_dccr_grav_gain", "rfn_dccr_musc_gain"),
        ):
            if target_vec is not None:
                A = np.vstack([M_hz, reg * np.eye(2)])
                b = np.concatenate([np.asarray(target_vec, dtype=float), np.zeros(2)])
                res = lsq_linear(A, b, bounds=([-35.0, -55.0], [35.0, 55.0]))
                p_out[g_key] = float(res.x[0])
                p_out[m_key] = float(res.x[1])


def _atomic_write_json(path: str, payload: Any) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


class IpcBatchPool:
    """Multi-node SLURM batch executor over shared filesystem via atomic JSON files."""

    def __init__(self, ipc_dir: str, world_size: int) -> None:
        self.ipc_dir = os.path.abspath(ipc_dir)
        self.world_size = max(1, int(world_size))
        self.batch_id = 0
        os.makedirs(self.ipc_dir, exist_ok=True)
        stop_file = os.path.join(self.ipc_dir, "STOP")
        if os.path.exists(stop_file):
            os.remove(stop_file)

    def eval_tasks(self, tasks: List[Tuple[str, str, List[Tuple[str, str]], Any]]) -> List[Dict[str, Any]]:
        bid = self.batch_id
        self.batch_id += 1
        indexed = [
            {"idx": i, "tag": t[0], "mode": t[1], "ovr": t[2], "pert_dur": t[3]}
            for i, t in enumerate(tasks)
        ]
        batch_path = os.path.join(self.ipc_dir, f"batch_{bid:04d}.json")
        if self.world_size > 1:
            _atomic_write_json(batch_path, {"bid": bid, "tasks": indexed})

        results: Dict[int, Dict[str, Any]] = {}
        # Rank 0 executes its own strided slice immediately
        for item in indexed:
            if item["idx"] % self.world_size == 0:
                res = run_kuo20_axis_worker((item["tag"], item["mode"], item["ovr"], item["pert_dur"]))
                results[item["idx"]] = res

        # Collect results from peer ranks
        pending = {item["idx"] for item in indexed if item["idx"] % self.world_size != 0}
        while pending:
            done_now = []
            for idx in pending:
                rpath = os.path.join(self.ipc_dir, f"res_{bid:04d}_{idx:04d}.json")
                if os.path.exists(rpath):
                    try:
                        with open(rpath, "r", encoding="utf-8") as f:
                            results[idx] = json.load(f)
                        os.remove(rpath)
                        done_now.append(idx)
                    except (json.JSONDecodeError, OSError):
                        pass
            for idx in done_now:
                pending.remove(idx)
            if pending:
                time.sleep(0.25)

        if self.world_size > 1 and os.path.exists(batch_path):
            try:
                os.remove(batch_path)
            except OSError:
                pass

        return [results[i] for i in range(len(indexed))]

    def close(self) -> None:
        if self.world_size > 1:
            _atomic_write_json(os.path.join(self.ipc_dir, "STOP"), {"stop": True})


def slurm_worker_loop(ipc_dir: str, rank: int, world_size: int) -> int:
    ipc_dir = os.path.abspath(ipc_dir)
    os.makedirs(ipc_dir, exist_ok=True)
    last_bid = -1
    stop_path = os.path.join(ipc_dir, "STOP")
    while True:
        if os.path.exists(stop_path):
            return 0
        next_bid = last_bid + 1
        batch_path = os.path.join(ipc_dir, f"batch_{next_bid:04d}.json")
        if os.path.exists(batch_path):
            try:
                with open(batch_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (json.JSONDecodeError, OSError):
                time.sleep(0.25)
                continue
            bid = int(payload["bid"])
            last_bid = bid
            for item in payload["tasks"]:
                idx = int(item["idx"])
                if idx % world_size == rank:
                    res = run_kuo20_axis_worker((item["tag"], item["mode"], item["ovr"], item["pert_dur"]))
                    rpath = os.path.join(ipc_dir, f"res_{bid:04d}_{idx:04d}.json")
                    _atomic_write_json(rpath, res)
        else:
            time.sleep(0.25)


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


def _synthetic_aborted_result(tag: str, mode: str, reason: str, elapsed_s: float) -> Dict[str, Any]:
    return {
        "tag": tag,
        "mode": mode,
        "aborted": True,
        "abort_time_s": 0.0,
        "abort_reason": reason,
        "false_booleans": [],
        "bool_banner": "SYNTHETIC_STRAGGLER_KILL",
        "classic_bode_score": 1500000.0,
        "pitch_crosstalk_penalty": 0.0,
        "total_score": 1500000.0,
        "gain_loss_pts": 750000.0,
        "phase_loss_pts": 750000.0,
        "hf_penalty": 0.0,
        "hf_noise_rms": 50.0,
        "hf_peak_hz": 0.0,
        "hf_peak_amp_degs": 0.0,
        "hf_gt8p5_rms_degs": 50.0,
        "hf_gt8p5_early3s_degs": 50.0,
        "hf_gt8p5_last3s_degs": 50.0,
        "hf_gt8p5_end_peak_degs": 50.0,
        "end_vel_resid_rms_degs": 50.0,
        "cross_vel_rms_degs": 0.0,
        "end_crosstalk_vel_rms_degs": 0.0,
        "corr_vel": 0.0,
        "quiet_main_max_deg": 0.0,
        "post_pitch_dev_max_deg": 0.0,
        "post_roll_max_deg": 0.0,
        "post_yaw_rel_max_deg": 0.0,
        "max_joint_q_deg": 0.0,
        "freq_results": {},
        "wall_s": round(elapsed_s, 2),
    }


def eval_batch_modes(
    pool_or_workers: Any,
    candidates: List[Tuple[str, Dict[str, Any]]],
    modes: Tuple[str, ...],
    pert_dur: Any = "auto",
) -> Dict[str, Dict[str, Any]]:
    by_tag: Dict[str, Dict[str, Any]] = {tag: {} for tag, _ in candidates}
    if hasattr(pool_or_workers, "eval_tasks"):
        tasks = []
        for tag, params in candidates:
            ovr = to_overrides(params)
            for md in modes:
                tasks.append((tag, md, ovr, pert_dur))
        for res in pool_or_workers.eval_tasks(tasks):
            by_tag[res["tag"]][res["mode"]] = res
        return by_tag

    max_workers = int(pool_or_workers) if isinstance(pool_or_workers, int) else 10
    is_short = (isinstance(pert_dur, str) and pert_dur.lower() == "fast") or (
        isinstance(pert_dur, (int, float)) and float(pert_dur) <= 14.5
    )
    max_wall_s = 1600.0 if is_short else 2500.0
    hard_cap_s = max_wall_s + 240.0

    t0 = time.time()
    pool = ProcessPoolExecutor(max_workers=max_workers)
    futs: Dict[Any, Tuple[str, str]] = {}
    for tag, params in candidates:
        ovr = to_overrides(params)
        for md in modes:
            fut = pool.submit(run_kuo20_axis_worker, (tag, md, ovr, pert_dur, False, max_wall_s))
            futs[fut] = (tag, md)

    n_total = len(futs)
    pending = set(futs.keys())
    p88_count = max(1, int(0.88 * n_total))
    adaptive_deadline = t0 + hard_cap_s
    p88_triggered = False
    next_pct = 25

    try:
        while pending:
            done_now = [f for f in pending if f.done()]
            for f in done_now:
                pending.remove(f)
                tag, md = futs[f]
                try:
                    res = f.result()
                except Exception as exc:
                    res = _synthetic_aborted_result(tag, md, f"worker_exc:{exc}", time.time() - t0)
                by_tag[tag][md] = res

            done_cnt = n_total - len(pending)
            pct = int(100.0 * done_cnt / max(1, n_total))
            while pct >= next_pct and next_pct <= 100:
                print(f"    [batch {done_cnt}/{n_total} ({next_pct}%) @ {time.time()-t0:.1f}s]", flush=True)
                next_pct += 25 if next_pct < 75 else (15 if next_pct == 75 else 10)

            if not pending:
                break

            now = time.time()
            if (not p88_triggered) and done_cnt >= p88_count:
                p88_triggered = True
                t_p88 = now - t0
                adaptive_deadline = min(t0 + hard_cap_s, now + max(180.0, 0.40 * t_p88))
                print(
                    f"    [P88 reached ({done_cnt}/{n_total}) in {t_p88:.1f}s -> straggler deadline +{adaptive_deadline - now:.1f}s]",
                    flush=True,
                )

            if now > min(t0 + hard_cap_s, adaptive_deadline):
                elapsed = now - t0
                print(
                    f"    [STRAGGLER KILL] Killing {len(pending)} remaining worker(s) at {elapsed:.1f}s!",
                    flush=True,
                )
                for f in list(pending):
                    tag, md = futs[f]
                    by_tag[tag][md] = _synthetic_aborted_result(tag, md, f"straggler_kill_{elapsed:.0f}s", elapsed)
                    f.cancel()
                for pr in (getattr(pool, "_processes", None) or {}).values():
                    try:
                        pr.kill()
                    except Exception:
                        pass
                pool.shutdown(wait=False, cancel_futures=True)
                return by_tag

            time.sleep(0.5)
    finally:
        if not pending:
            pool.shutdown(wait=True)

    return by_tag


def score_candidate(
    by_mode: Dict[str, Any],
    modes: Tuple[str, ...],
    target_hinge: float = 4500.0,
    hf_thresh: float = 0.8,
    hf_rel_thresh_pct: float = 6.0,
    hf_rel_weight: float = 35.0,
    w_vol: float = 1.0,
    vol_hinge: float = 2200.0,
) -> Tuple[float, Dict[str, float]]:
    bode_modes = tuple(m for m in modes if m != "Vol3D")
    totals = {}
    hfs = {}
    end_hfs = {}
    hf_rels = {}
    aborted = False
    for md in bode_modes:
        r = by_mode[md]
        aborted = aborted or bool(r["aborted"])
        totals[md] = float(r["total_score"])
        hfs[md] = float(r.get("hf_gt8p5_rms_degs", r["hf_noise_rms"]))
        end_hfs[md] = float(r.get("hf_gt8p5_last3s_degs", hfs[md]))
        hf_rels[md] = float(
            r.get(
                "hf_gt8p5_rel_pct",
                100.0 * hfs[md] / max(float(r.get("sig_vel_rms_degs", 10.0)), 0.5),
            )
        )
    vals = list(totals.values())
    s_sum = float(sum(vals)) if vals else 0.0
    s_max = float(max(vals)) if vals else 0.0
    if target_hinge < 3500.0:
        hf_pen = (
            250.0 * sum(max(0.0, h - hf_thresh) ** 2 for h in hfs.values())
            + 40.0 * sum(h ** 2 for h in hfs.values())
            + 120.0 * sum(max(0.0, eh - hf_thresh) ** 2 for eh in end_hfs.values())
            + float(hf_rel_weight) * sum(max(0.0, rel - hf_rel_thresh_pct) ** 2 for rel in hf_rels.values())
            + 4.0 * sum(rel ** 2 for rel in hf_rels.values())
        )
        hinge = sum(12.0 * max(0.0, v - target_hinge) + 0.004 * (max(0.0, v - target_hinge) ** 2) for v in vals)
    else:
        hf_pen = (
            800.0 * sum(max(0.0, h - hf_thresh) ** 2 for h in hfs.values())
            + 150.0 * sum(h ** 2 for h in hfs.values())
            + 150.0 * sum(max(0.0, eh - 0.7) ** 2 for eh in end_hfs.values())
        )
        hinge = sum(8.0 * max(0.0, v - target_hinge) + 0.002 * (max(0.0, v - target_hinge) ** 2) for v in vals)

    vol_pen = 0.0
    vol_score = 0.0
    if "Vol3D" in modes and "Vol3D" in by_mode:
        rv = by_mode["Vol3D"]
        aborted = aborted or bool(rv["aborted"])
        vol_score = float(rv["total_score"])
        s_max = max(s_max, float(w_vol) * vol_score)
        vol_ex = max(0.0, vol_score - vol_hinge)
        vol_pen = float(w_vol) * (
            vol_score
            + 0.5 * max(0.0, vol_score - 1500.0)
            + 10.0 * vol_ex
            + 0.004 * (vol_ex ** 2)
        )

    obj = s_sum + 2.0 * s_max + hf_pen + hinge + vol_pen + (500000.0 if aborted else 0.0)
    return obj, {
        "sum": s_sum + vol_score,
        "max": s_max,
        "vol_score": vol_score,
        "hf_max": max(hfs.values()) if hfs else 0.0,
        "end_hf_max": max(end_hfs.values()) if end_hfs else 0.0,
        "hf_rel_max": max(hf_rels.values()) if hf_rels else 0.0,
    }


def format_mode_line(tag: str, by_mode: Dict[str, Any], modes: Tuple[str, ...], obj: float) -> str:
    parts = []
    for md in modes:
        r = by_mode[md]
        if md == "Vol3D":
            vm = r.get("vol_metrics", {})
            ss = vm.get("sub_scores", {})
            parts.append(
                f"Vol3D={r['total_score']:.0f}(SS={ss.get('steady_err_pts',0):.0f}/OSC={ss.get('osc_settle_pts',0):.0f}/TRJ={ss.get('traj_track_pts',0):.0f}/OV={ss.get('overshoot_windup_pts',0):.0f}/KIN={ss.get('kin_buckle_pts',0):.0f}"
                f"|e=[{vm.get('e_wp1_deg',0):.1f},{vm.get('e_wp2_deg',0):.1f},{vm.get('e_neut_deg',0):.1f}] p2p=[{vm.get('p2p_wp1_deg',0):.1f},{vm.get('p2p_wp2_deg',0):.1f}])"
            )
            continue
        hf = r.get("hf_gt8p5_rms_degs", r["hf_noise_rms"])
        hf_e = r.get("hf_gt8p5_early3s_degs", 0.0)
        hf_l = r.get("hf_gt8p5_last3s_degs", 0.0)
        hf_rel = r.get("hf_gt8p5_rel_pct", 100.0 * hf / max(float(r.get("sig_vel_rms_degs", 10.0)), 0.5))
        xt = r.get("pitch_crosstalk_penalty", 0.0)
        parts.append(
            f"{md}={r['total_score']:.0f}(G={r['gain_loss_pts']:.0f}/P={r['phase_loss_pts']:.0f}/XT={xt:.0f}/hf8={hf:.2f}({hf_rel:.0f}%)[{hf_e:.2f}->{hf_l:.2f}])"
        )
    return f"  {tag:16s} | obj={obj:9.1f} | " + " | ".join(parts)


def run_plane_cma(
    pool: Any,
    mapper: TensorBasisMapper,
    base_params: Dict[str, Any],
    spec: List[Tuple[float, float, float, float]],
    modes: Tuple[str, ...],
    apply_fn,
    max_gens: int,
    popsize: int,
    seed_samples: Optional[List[np.ndarray]] = None,
    pert_dur: Any = "auto",
    sigma_mult: float = 1.0,
    phase_label: str = "CMA",
    save_fn=None,
    early_stop_fn=None,
    score_fn=None,
    es_ckpt_path: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    _score = score_fn if score_fn is not None else (lambda bm, mds: score_candidate(bm, mds))
    lo = np.array([s[1] for s in spec], dtype=float)
    hi = np.array([s[2] for s in spec], dtype=float)
    sig0 = np.array([s[3] for s in spec], dtype=float) * sigma_mult
    x0 = np.array([s[0] for s in spec], dtype=float)
    base_eig = mapper.read_eigen_from_params(base_params)

    # Normalize coordinates onto [0, 10] so CMA uses isotropic sigma ~ 1.0 scaled by sig0 / span
    span = np.maximum(1e-6, hi - lo)
    stds = np.clip(sig0 / span * 10.0, 0.08, 3.0)
    to_u = lambda x: 10.0 * (np.asarray(x, dtype=float) - lo) / span
    to_x = lambda u: np.clip(lo + (np.asarray(u, dtype=float) / 10.0) * span, lo, hi)

    def _save_ckpt(es_obj, b_obj, b_x, b_params, b_res, g_done: int) -> None:
        if not es_ckpt_path:
            return
        os.makedirs(os.path.dirname(es_ckpt_path), exist_ok=True)
        tmp = f"{es_ckpt_path}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(
                {
                    "dim": len(spec),
                    "es": es_obj,
                    "best_obj": float(b_obj),
                    "best_x": np.asarray(b_x, dtype=float),
                    "best_params": dict(b_params),
                    "best_res": b_res,
                    "gens_done": int(g_done),
                },
                f,
            )
        os.replace(tmp, es_ckpt_path)

    resumed = False
    es = None
    gens_done = 0
    best_obj = float("inf")
    best_params = dict(base_params)
    best_res: Dict[str, Any] = {}
    best_x = x0.copy()

    if es_ckpt_path and os.path.exists(es_ckpt_path):
        try:
            with open(es_ckpt_path, "rb") as f:
                ckpt = pickle.load(f)
            if int(ckpt.get("dim", -1)) == len(spec):
                es = ckpt["es"]
                best_obj = float(ckpt["best_obj"])
                best_x = np.asarray(ckpt["best_x"], dtype=float)
                best_params = dict(ckpt["best_params"])
                best_res = ckpt["best_res"]
                gens_done = int(ckpt.get("gens_done", 0))
                resumed = True
                print(
                    f"[{phase_label}] Resumed CMA-ES checkpoint {es_ckpt_path} "
                    f"(gens_done={gens_done}, best_obj={best_obj:.1f})",
                    flush=True,
                )
                print(format_mode_line("  resumed_best", best_res, modes, best_obj), flush=True)
            else:
                print(
                    f"[{phase_label}] Ignoring ES checkpoint {es_ckpt_path}: "
                    f"dim={ckpt.get('dim')} != {len(spec)}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[{phase_label}] Warning: failed to load ES checkpoint {es_ckpt_path}: {exc}", flush=True)

    if resumed:
        if early_stop_fn is not None and early_stop_fn(best_res):
            print(f"[{phase_label}] Early-stop threshold already met in resumed checkpoint.", flush=True)
            return best_params, best_res, best_obj
        if max_gens <= 0:
            return best_params, best_res, best_obj
    else:
        # Optional seeded exploration wave(s) including x0
        eval_vecs = [np.clip(x0, lo, hi)]
        if seed_samples:
            for v in seed_samples:
                eval_vecs.append(np.clip(v, lo, hi))

        cands = []
        vec_map = {}
        for idx, x in enumerate(eval_vecs):
            p = dict(base_params)
            apply_fn(p, x, mapper, base_eig)
            tag = f"{phase_label}_init_{idx}"
            cands.append((tag, p))
            vec_map[tag] = (x, p)

        t0 = time.time()
        by_tag = eval_batch_modes(pool, cands, modes, pert_dur=pert_dur)
        print(f"[{phase_label}] Initial batch ({len(cands)} cands x {len(modes)} modes) in {time.time()-t0:.1f}s:", flush=True)
        for tag, _ in cands:
            obj, _ = _score(by_tag[tag], modes)
            print(format_mode_line(tag, by_tag[tag], modes, obj), flush=True)
            if obj < best_obj:
                best_obj = obj
                best_x, best_params = vec_map[tag]
                best_res = by_tag[tag]

        if save_fn is not None:
            save_fn(best_params, best_res, best_obj, 0)
        if early_stop_fn is not None and early_stop_fn(best_res):
            print(f"[{phase_label}] Early-stop threshold met after initial batch.", flush=True)
            return best_params, best_res, best_obj
        if max_gens <= 0:
            return best_params, best_res, best_obj

        es = cma.CMAEvolutionStrategy(
            to_u(best_x).tolist(),
            1.0,
            {
                "bounds": [[0.0] * len(spec), [10.0] * len(spec)],
                "CMA_stds": stds.tolist(),
                "popsize": int(popsize),
                "verb_disp": 0,
                "seed": 20261204,
            },
        )
        _save_ckpt(es, best_obj, best_x, best_params, best_res, 0)

    for gen in range(1, max_gens + 1):
        total_gen = gens_done + gen
        tg = time.time()
        U = es.ask()
        xs = [to_x(u) for u in U]
        cands = []
        p_list = []
        for idx, x in enumerate(xs):
            p = dict(base_params)
            apply_fn(p, x, mapper, base_eig)
            cands.append((f"{phase_label}_g{total_gen}_{idx}", p))
            p_list.append(p)
        res_map = eval_batch_modes(pool, cands, modes, pert_dur=pert_dur)
        fits = []
        for idx, (tag, _) in enumerate(cands):
            obj, _ = _score(res_map[tag], modes)
            fits.append(obj)
            if obj < best_obj:
                best_obj = obj
                best_x = xs[idx].copy()
                best_params = p_list[idx]
                best_res = res_map[tag]
        es.tell(U, fits)
        i_min = int(np.argmin(fits))
        print(
            f"[{phase_label} gen {total_gen:02d} (chunk {gen:02d}/{max_gens})] {time.time()-tg:.1f}s | gen_best={fits[i_min]:.1f} | "
            f"global_best={best_obj:.1f}",
            flush=True,
        )
        print(format_mode_line("  global_best", best_res, modes, best_obj), flush=True)
        if save_fn is not None:
            save_fn(best_params, best_res, best_obj, total_gen)
        _save_ckpt(es, best_obj, best_x, best_params, best_res, total_gen)
        if early_stop_fn is not None and early_stop_fn(best_res):
            print(f"[{phase_label}] Early-stop threshold met at gen {total_gen}.", flush=True)
            break

    return best_params, best_res, best_obj


def _serialize_eig(eig: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: ([round(float(x), 4) for x in v] if np.ndim(v) > 0 else round(float(v), 4))
        for k, v in eig.items()
    }


def save_state(
    params: Dict[str, Any],
    summary: Dict[str, Any],
    mapper: TensorBasisMapper,
    state_out: str = STATE_OUT,
) -> None:
    eig = mapper.read_eigen_from_params(params)
    payload = {
        "basis_4x3_Roll_Yaw_Pitch": mapper.M.tolist(),
        "effective_eigen_gains": _serialize_eig(eig),
        "summary": summary,
        "params": params,
    }
    os.makedirs(os.path.dirname(state_out), exist_ok=True)
    _atomic_write_json(state_out, payload)


def save_champion(
    params: Dict[str, Any],
    final_res: Dict[str, Any],
    mapper: TensorBasisMapper,
    pert_dur_s: Any,
    champ_out: str = CHAMP_OUT,
) -> None:
    eig = mapper.read_eigen_from_params(params)
    if str(pert_dur_s).lower() == "auto":
        tdur = 20.8
    elif str(pert_dur_s).lower() == "fast":
        tdur = 12.5
    else:
        tdur = float(pert_dur_s)
    champ_payload = {
        "model": os.path.basename(os.environ.get("KUO20_MODEL_PATH") or MODEL_20DOF_PATH),
        "pert_duration_s": pert_dur_s,
        "target_time_s": round(0.8 + tdur, 2),
        "effective_eigen_gains": _serialize_eig(eig),
        "modes": {md: {k: v for k, v in final_res[md].items() if k != "traces"} for md in ALL_6_MODES if md in final_res},
        "params": params,
    }
    os.makedirs(os.path.dirname(champ_out), exist_ok=True)
    _atomic_write_json(champ_out, champ_payload)
    print(f"[SAVED] {champ_out}", flush=True)


def load_starting_params(
    fresh_seed: bool = False,
    seed_json: str = "",
    state_out: str = STATE_OUT,
) -> Dict[str, Any]:
    if not fresh_seed and os.path.exists(state_out):
        d = json.load(open(state_out, encoding="utf-8"))
        print(f"[INIT] Resuming params from {state_out}", flush=True)
        p = dict(d["params"])
    elif seed_json and os.path.exists(seed_json):
        d = json.load(open(seed_json, encoding="utf-8"))
        print(f"[INIT] Loaded seed params from {seed_json}", flush=True)
        p = dict(d["params"])
    else:
        cand_paths = [
            CHAMP_IN,
            os.path.join(_ROOT, "logs", "kuo20_coop_m4_vcrccr_unified_champion.json"),
            os.path.join(_ROOT, "logs", "kuo20_coop_unified_champion.json"),
        ]
        src = next((c for c in cand_paths if os.path.exists(c)), None)
        if src is None:
            raise FileNotFoundError(f"No starting champion found in {cand_paths}")
        d = json.load(open(src, encoding="utf-8"))
        print(f"[INIT] Loaded seed params from {src}", flush=True)
        p = dict(d["params"])
    # Enforce Layer-9 rFN sensory reweighting invariants and neck-only isolation defaults
    p["premotor_allocator_mode"] = 4
    p.setdefault("tau_premotor_ode", 0.005)
    p.setdefault("gamma_premotor_ode", 3.0)
    p.setdefault("tau_gf_ode", 0.005)
    p["rfn_tilt_sigma_rad"] = 0.019
    p["rfn_lin_acc_weight"] = 0.00085
    p["rfn_reweight_tau_s"] = 0.45
    p["tau_oto_acc_filt"] = 0.0040
    p["enable_gvs"] = False
    p["enable_auditory_fusion"] = False
    p["enable_visual_fusion"] = False
    p["enable_eye_afferents"] = False
    p["enable_eye_head_synergy"] = False
    p["enable_gaze_ray_priority"] = False
    p.setdefault("rfn_vcr_boost_gain", 0.0)
    p["rfn_ccr_soften_frac"] = float(np.clip(p.get("rfn_ccr_soften_frac", 0.05), 0.0, 0.55))
    p.setdefault("rfn_canal_lead_add_s", 0.15)
    p.setdefault("rfn_ccr_damp_boost", 0.0)
    p.setdefault("rfn_psc_boost_gain", 0.0)
    for k_rw in (
        "rfn_kton_grav_gain", "rfn_kton_musc_gain",
        "rfn_dsc_grav_gain",  "rfn_dsc_musc_gain",
        "rfn_ccr_grav_gain",  "rfn_ccr_musc_gain",
        "rfn_dccr_grav_gain", "rfn_dccr_musc_gain",
    ):
        p.setdefault(k_rw, 0.0)
    return p


def build_wave0_seeds(base_params: Dict[str, Any], mapper: TensorBasisMapper) -> List[Tuple[str, Dict[str, Any]]]:
    """11 seeds pairing m4champ compliant translational baseline with orthogonal tilt-tensor fits."""
    # (k_ton[R,Y,P], ki_xz[R,P], d_sc[R,Y,P], p_sc_y, dp_xz[R,P], k_ph_xz[R,P], k_ccr[R,Y,P],
    #  kap_bkl, kton_rw[R,P], dsc_rw[R,P], kccr_rw[R,P], dccr_rw[R,P], z_c, z_s, c_in, tau_ld, r_lead, r_psc)
    configs = [
        ([1.6, 2.3, 6.4], [0.0, 4.8], [0.78, 0.64, 0.35], 0.60, [4.6, 7.4], [12.2, 0.5], [0.6, 0.4, 0.6], 0.42, [0.5, 16.0], [0.2, 3.8], [38.0,  6.0], [5.5, 2.2], 0.015, 0.005, 0.29, 0.036, 0.15, 0.0),
        ([2.0, 2.5, 7.0], [0.2, 3.5], [0.85, 0.70, 0.45], 0.75, [4.2, 8.2], [13.0, 2.0], [1.0, 0.6, 0.9], 0.48, [1.5, 20.0], [0.4, 4.2], [44.0,  8.0], [6.5, 2.8], 0.025, 0.010, 0.32, 0.033, 0.20, 0.5),
        ([1.5, 2.1, 6.0], [0.0, 2.5], [0.70, 0.60, 0.30], 0.65, [5.0, 7.0], [11.0, 0.0], [0.5, 0.3, 0.5], 0.38, [0.0, 24.0], [0.0, 4.8], [34.0, 10.0], [4.5, 3.2], 0.010, 0.003, 0.28, 0.037, 0.12, 0.0),
        ([2.4, 2.8, 8.0], [0.4, 4.0], [0.95, 0.78, 0.55], 0.85, [4.8, 8.5], [14.0, 4.0], [1.4, 0.8, 1.2], 0.55, [2.0, 14.0], [0.6, 3.2], [48.0,  5.0], [7.2, 1.8], 0.030, 0.015, 0.35, 0.031, 0.25, 1.0),
        ([1.8, 2.4, 6.8], [0.1, 3.0], [0.80, 0.65, 0.65], 0.70, [4.0, 7.8], [12.0, 3.0], [0.8, 0.5, 1.0], 0.45, [1.0, 22.0], [0.3, 5.2], [40.0, 12.0], [5.8, 3.6], 0.020, 0.008, 0.30, 0.034, 0.18, 0.3),
        ([2.8, 3.0, 8.5], [0.5, 2.0], [1.00, 0.85, 0.75], 0.95, [5.5, 9.0], [15.0, 5.5], [1.6, 1.0, 1.5], 0.62, [2.5, 18.0], [0.5, 3.6], [36.0,  7.0], [4.8, 2.5], 0.035, 0.020, 0.36, 0.030, 0.10, 0.8),
        ([1.6, 2.2, 7.5], [0.0, 4.5], [0.75, 0.62, 0.40], 0.60, [4.5, 6.5], [11.5, 1.5], [0.7, 0.4, 0.8], 0.40, [0.5, 26.0], [0.1, 4.5], [50.0, 14.0], [8.0, 3.8], 0.018, 0.006, 0.29, 0.035, 0.28, 0.2),
        ([3.0, 3.3, 9.2], [0.7, 1.8], [1.05, 0.90, 0.85], 1.10, [3.8, 9.5], [15.5, 7.0], [2.0, 1.4, 1.8], 0.75, [3.0, 12.0], [0.7, 2.8], [42.0,  4.0], [6.0, 1.5], 0.045, 0.025, 0.38, 0.028, 0.08, 1.2),
        ([2.1, 2.6, 6.5], [0.3, 3.8], [0.88, 0.72, 0.50], 0.80, [5.2, 7.2], [13.5, 2.5], [1.2, 0.7, 1.1], 0.52, [1.2, 19.0], [0.4, 4.0], [32.0,  9.0], [4.2, 2.0], 0.022, 0.012, 0.33, 0.032, 0.22, 0.6),
        ([1.7, 2.0, 7.2], [0.1, 4.2], [0.68, 0.58, 0.38], 0.62, [4.4, 6.8], [10.5, 1.0], [0.9, 0.5, 0.7], 0.44, [0.8, 25.0], [0.2, 5.0], [46.0, 11.0], [7.0, 3.0], 0.016, 0.004, 0.27, 0.036, 0.16, 0.0),
        ([2.5, 2.9, 8.8], [0.6, 2.2], [0.92, 0.80, 0.70], 1.00, [5.8, 8.8], [14.5, 6.0], [1.8, 1.2, 1.6], 0.68, [2.2, 15.0], [0.8, 3.4], [52.0,  6.5], [8.4, 2.6], 0.040, 0.018, 0.34, 0.029, 0.14, 0.9),
    ]
    out: List[Tuple[str, Dict[str, Any]]] = []
    for i, cfg in enumerate(configs):
        (k_ton, ki_xz, d_sc, p_sc_y, dp_xz, k_ph_xz, k_ccr,
         kap_bkl, kton_rw, dsc_rw, kccr_rw, dccr_rw,
         z_c, z_s, c_in, tau_ld, r_lead, r_psc) = cfg
        p = dict(base_params)
        mapper.solve_weights_into_params(
            p, k_ton=k_ton, ki_ton_xz=ki_xz, d_sc=d_sc,
            p_sc_yaw=p_sc_y, dp_sc_xz=dp_xz, k_phas_xz=k_ph_xz, k_ccr=k_ccr,
            k_ton_rw_xz=kton_rw, d_sc_rw_xz=dsc_rw, k_ccr_rw_xz=kccr_rw, d_ccr_rw_xz=dccr_rw,
        )
        p["kappa_buckle"] = float(kap_bkl)
        p["z_ccr"] = float(z_c)
        p["z_sc"] = float(z_s)
        p["c_inert_sc"] = float(c_in)
        p["tau_lead_pole"] = float(tau_ld)
        p["rfn_vcr_boost_gain"] = 0.0
        p["rfn_ccr_soften_frac"] = 0.05
        p["rfn_canal_lead_add_s"] = float(r_lead)
        p["rfn_ccr_damp_boost"] = 0.0
        p["rfn_psc_boost_gain"] = float(r_psc)
        p["rfn_tilt_sigma_rad"] = 0.022
        p["rfn_lin_acc_weight"] = 0.0012
        p["rfn_reweight_tau_s"] = 0.45
        p["tau_oto_acc_filt"] = 0.0040
        out.append((f"w0_seed_{i:02d}", p))
    return out


def run_stage_trans(
    pool: Any, mapper: TensorBasisMapper, params: Dict[str, Any],
    state_summary: Dict[str, Any], pert_dur: Any = 13.5, max_gens: int = 4, popsize: int = 18,
) -> Dict[str, Any]:
    """Stage 1A: Optimize compliant baseline (s_rw ~ 0) for APEO, LatEC, YawMA (22D)."""
    eig = mapper.read_eigen_from_params(params)
    trans_spec = [
        (float(np.clip(eig["K_ton"][0], 0.8, 8.0)), 0.8, 8.0, 1.0),
        (float(np.clip(eig["K_ton"][1], 0.8, 8.0)), 0.8, 8.0, 1.0),
        (float(np.clip(eig["K_ton"][2], 3.0, 16.0)), 3.0, 16.0, 1.8),
        (float(np.clip(eig["Ki_ton_xz"][0], 0.0, 3.0)), 0.0, 4.0, 0.6),
        (float(np.clip(eig["Ki_ton_xz"][1], 0.0, 8.0)), 0.0, 9.0, 1.2),
        (float(np.clip(eig["D_sc"][0], 0.25, 2.2)), 0.20, 2.5, 0.30),
        (float(np.clip(eig["D_sc"][1], 0.20, 2.2)), 0.15, 2.5, 0.30),
        (float(np.clip(eig["D_sc"][2], 0.10, 2.5)), 0.10, 2.8, 0.35),
        (float(np.clip(eig["p_sc_yaw"], 0.4, 3.0)), 0.4, 3.5, 0.4),
        (float(np.clip(eig["dp_sc_xz"][0], 0.5, 12.0)), 0.0, 14.0, 1.8),
        (float(np.clip(eig["dp_sc_xz"][1], 1.0, 16.0)), 0.0, 18.0, 2.2),
        (float(np.clip(eig["K_phas"][0], 2.0, 30.0)), 2.0, 30.0, 4.0),
        (float(np.clip(eig["K_phas"][2], 0.0, 25.0)), 0.0, 25.0, 3.5),
        (float(np.clip(eig["K_ccr"][0], 0.2, 5.0)), 0.2, 5.0, 0.7),
        (float(np.clip(eig["K_ccr"][1], 0.1, 5.0)), 0.1, 5.0, 0.7),
        (float(np.clip(eig["K_ccr"][2], 0.2, 5.0)), 0.2, 5.0, 0.7),
        (float(np.clip(params.get("z_sc", 0.005), 0.0, 0.12)), 0.0, 0.15, 0.02),
        (float(np.clip(params.get("z_ccr", 0.015), 0.001, 0.15)), 0.001, 0.18, 0.025),
        (float(np.clip(params.get("c_inert_sc", 0.30), 0.0, 1.0)), 0.0, 1.1, 0.12),
        (float(np.clip(params.get("tau_lead_pole", 0.034), 0.014, 0.055)), 0.014, 0.055, 0.005),
        (float(np.clip(params.get("c_oto_schur", 18.0), -2.0, 24.0)), -2.0, 24.0, 3.0),
        (float(np.clip(params.get("kappa_buckle", 0.45), 0.15, 3.0)), 0.15, 3.0, 0.35),
    ]
    tail_keys = ("z_sc", "z_ccr", "c_inert_sc", "tau_lead_pole", "c_oto_schur", "kappa_buckle")

    def apply_trans(p, x, mp, _be):
        mp.solve_weights_into_params(
            p, k_ton=x[0:3], ki_ton_xz=x[3:5], d_sc=x[5:8],
            p_sc_yaw=x[8], dp_sc_xz=x[9:11], k_phas_xz=x[11:13], k_ccr=x[13:16],
        )
        for k_nm, val in zip(tail_keys, x[16:]):
            p[k_nm] = float(val)

    rng = np.random.default_rng(101)
    lo_t = np.array([s[1] for s in trans_spec])
    hi_t = np.array([s[2] for s in trans_spec])
    x_cur = np.array([s[0] for s in trans_spec])
    sigs = np.array([s[3] for s in trans_spec])
    seeds = [np.clip(x_cur + rng.normal(0.0, sigs), lo_t, hi_t) for _ in range(17)]

    def _on_save(bp, bres, _obj, _g):
        state_summary["trans_3axis"] = {m: bres[m]["total_score"] for m in ("APEO", "LatEC", "YawMA") if m in bres}
        save_state(bp, state_summary, mapper)

    def _early_trans(bres) -> bool:
        mds = ("APEO", "LatEC", "YawMA")
        return all(m in bres and (not bres[m]["aborted"]) and bres[m]["total_score"] < 3800.0 for m in mds)

    params, _, _ = run_plane_cma(
        pool, mapper, params, trans_spec, ("APEO", "LatEC", "YawMA"), apply_trans,
        max_gens=max_gens, popsize=popsize, seed_samples=seeds, pert_dur=pert_dur,
        phase_label="TRANS3", save_fn=_on_save, early_stop_fn=_early_trans,
    )
    return params


def run_stage_tilt(
    pool: Any, mapper: TensorBasisMapper, params: Dict[str, Any],
    state_summary: Dict[str, Any], pert_dur: Any = 13.5, max_gens: int = 5, popsize: int = 28,
) -> Dict[str, Any]:
    """Stage 1B: Freeze translational baseline and optimize orthogonal s_rw tilt operators (12D)."""
    eig = mapper.read_eigen_from_params(params)
    tilt_spec = [
        (float(np.clip(eig["K_ton_rw_xz"][0], 0.0, 14.0)), 0.0, 15.0, 2.2),
        (float(np.clip(eig["K_ton_rw_xz"][1], 2.0, 40.0)), 2.0, 45.0, 6.0),
        (float(np.clip(eig["D_sc_rw_xz"][0], 0.0, 3.0)), 0.0, 3.5, 0.6),
        (float(np.clip(eig["D_sc_rw_xz"][1], 0.5, 8.5)), 0.5, 9.0, 1.3),
        (float(np.clip(eig["K_ccr_rw_xz"][0], 10.0, 70.0)), 10.0, 75.0, 10.0),
        (float(np.clip(eig["K_ccr_rw_xz"][1], 0.5, 28.0)), 0.5, 30.0, 4.5),
        (float(np.clip(eig["D_ccr_rw_xz"][0], 1.0, 13.0)), 1.0, 14.0, 2.0),
        (float(np.clip(eig["D_ccr_rw_xz"][1], 0.2, 7.5)), 0.2, 8.0, 1.2),
        (float(np.clip(params.get("rfn_vcr_boost_gain", 0.0), 0.0, 3.0)), 0.0, 3.0, 0.5),
        (float(np.clip(params.get("rfn_ccr_soften_frac", 0.05), 0.0, 0.55)), 0.0, 0.55, 0.12),
        (float(np.clip(params.get("rfn_canal_lead_add_s", 0.15), 0.0, 0.45)), 0.0, 0.45, 0.08),
        (float(np.clip(params.get("rfn_psc_boost_gain", 0.0), 0.0, 5.0)), 0.0, 5.0, 0.9),
    ]

    def apply_tilt(p, x, mp, _be):
        mp.solve_weights_into_params(
            p, k_ton_rw_xz=x[0:2], d_sc_rw_xz=x[2:4], k_ccr_rw_xz=x[4:6], d_ccr_rw_xz=x[6:8],
        )
        p["rfn_vcr_boost_gain"] = float(x[8])
        p["rfn_ccr_soften_frac"] = float(x[9])
        p["rfn_canal_lead_add_s"] = float(x[10])
        p["rfn_psc_boost_gain"] = float(x[11])

    rng = np.random.default_rng(202)
    lo_r = np.array([s[1] for s in tilt_spec])
    hi_r = np.array([s[2] for s in tilt_spec])
    x_cur = np.array([s[0] for s in tilt_spec])
    sigs = np.array([s[3] for s in tilt_spec])
    seeds = []
    for k_idx in range(27):
        if k_idx < 10:
            seeds.append(np.clip(x_cur + rng.normal(0.0, sigs), lo_r, hi_r))
        else:
            seeds.append(lo_r + rng.random(len(tilt_spec)) * (hi_r - lo_r))

    def _on_save(bp, bres, _obj, _g):
        state_summary["tilt_2axis"] = {m: bres[m]["total_score"] for m in ("PitchMA", "RollEC") if m in bres}
        save_state(bp, state_summary, mapper)

    def _early_tilt(bres) -> bool:
        mds = ("PitchMA", "RollEC")
        return all(m in bres and (not bres[m]["aborted"]) and bres[m]["total_score"] < 3800.0 for m in mds)

    params, _, _ = run_plane_cma(
        pool, mapper, params, tilt_spec, ("PitchMA", "RollEC"), apply_tilt,
        max_gens=max_gens, popsize=popsize, seed_samples=seeds, pert_dur=pert_dur,
        phase_label="TILT2", save_fn=_on_save, early_stop_fn=_early_tilt,
    )
    return params


def run_joint_5axis_polish(
    pool: Any, mapper: TensorBasisMapper, params: Dict[str, Any],
    state_summary: Dict[str, Any], pert_dur: Any = "auto", max_gens: int = 5,
    popsize: int = 11, phase_label: str = "JOINT", early_stop: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Stage 2/3: Joint 5-axis polish over 24 baseline + orthogonal tilt parameters."""
    eig = mapper.read_eigen_from_params(params)
    joint_spec = [
        (float(np.clip(eig["K_ton"][0], 0.8, 8.0)), 0.8, 8.0, 0.8),
        (float(np.clip(eig["K_ton"][1], 0.8, 8.0)), 0.8, 8.0, 0.8),
        (float(np.clip(eig["K_ton"][2], 3.0, 16.0)), 3.0, 16.0, 1.5),
        (float(np.clip(eig["D_sc"][0], 0.2, 2.5)), 0.2, 2.5, 0.25),
        (float(np.clip(eig["D_sc"][1], 0.15, 2.5)), 0.15, 2.5, 0.25),
        (float(np.clip(eig["D_sc"][2], 0.1, 2.8)), 0.1, 2.8, 0.30),
        (float(np.clip(eig["K_phas"][0], 2.0, 30.0)), 2.0, 30.0, 3.0),
        (float(np.clip(eig["K_phas"][2], 0.0, 25.0)), 0.0, 25.0, 3.0),
        (float(np.clip(eig["K_ccr"][0], 0.2, 5.0)), 0.2, 5.0, 0.6),
        (float(np.clip(eig["K_ccr"][1], 0.1, 5.0)), 0.1, 5.0, 0.6),
        (float(np.clip(eig["K_ccr"][2], 0.2, 5.0)), 0.2, 5.0, 0.6),
        (float(np.clip(params.get("kappa_buckle", 0.45), 0.15, 3.0)), 0.15, 3.0, 0.30),
        (float(np.clip(params.get("tau_lead_pole", 0.034), 0.014, 0.055)), 0.014, 0.055, 0.004),
        (float(np.clip(params.get("c_inert_sc", 0.30), 0.0, 1.1)), 0.0, 1.1, 0.10),
        (float(np.clip(eig["K_ton_rw_xz"][0], 0.0, 15.0)), 0.0, 15.0, 1.8),
        (float(np.clip(eig["K_ton_rw_xz"][1], 2.0, 45.0)), 2.0, 45.0, 4.5),
        (float(np.clip(eig["D_sc_rw_xz"][0], 0.0, 3.5)), 0.0, 3.5, 0.5),
        (float(np.clip(eig["D_sc_rw_xz"][1], 0.5, 9.0)), 0.5, 9.0, 1.0),
        (float(np.clip(eig["K_ccr_rw_xz"][0], 10.0, 75.0)), 10.0, 75.0, 7.0),
        (float(np.clip(eig["K_ccr_rw_xz"][1], 0.5, 30.0)), 0.5, 30.0, 3.5),
        (float(np.clip(eig["D_ccr_rw_xz"][0], 1.0, 14.0)), 1.0, 14.0, 1.5),
        (float(np.clip(eig["D_ccr_rw_xz"][1], 0.2, 8.0)), 0.2, 8.0, 1.0),
        (float(np.clip(params.get("rfn_canal_lead_add_s", 0.15), 0.0, 0.45)), 0.0, 0.45, 0.05),
        (float(np.clip(params.get("rfn_psc_boost_gain", 0.0), 0.0, 5.0)), 0.0, 5.0, 0.7),
        (float(np.clip(eig["Ki_ton_xz"][1], 0.0, 9.0)), 0.0, 9.0, 1.0),
        (float(np.clip(eig["p_sc_yaw"], 0.4, 3.5)), 0.4, 3.5, 0.35),
        (float(np.clip(eig["dp_sc_xz"][1], 0.0, 18.0)), 0.0, 18.0, 1.8),
        (float(np.clip(params.get("z_sc", 0.005), 0.0, 0.15)), 0.0, 0.15, 0.015),
        (float(np.clip(params.get("z_ccr", 0.015), 0.001, 0.18)), 0.001, 0.18, 0.020),
    ]

    def apply_joint(p, x, mp, be):
        mp.solve_weights_into_params(
            p, k_ton=x[0:3], ki_ton_xz=[be["Ki_ton_xz"][0], x[24]],
            d_sc=x[3:6], p_sc_yaw=x[25], dp_sc_xz=[be["dp_sc_xz"][0], x[26]],
            k_phas_xz=x[6:8], k_ccr=x[8:11],
            k_ton_rw_xz=x[14:16], d_sc_rw_xz=x[16:18], k_ccr_rw_xz=x[18:20], d_ccr_rw_xz=x[20:22],
        )
        p["kappa_buckle"] = float(x[11])
        p["tau_lead_pole"] = float(x[12])
        p["c_inert_sc"] = float(x[13])
        p["rfn_canal_lead_add_s"] = float(x[22])
        p["rfn_psc_boost_gain"] = float(x[23])
        p["z_sc"] = float(x[27])
        p["z_ccr"] = float(x[28])

    def _on_save(bp, bres, _obj, _g):
        state_summary[phase_label.lower()] = {m: bres[m]["total_score"] for m in ALL_5_MODES if m in bres}
        save_state(bp, state_summary, mapper)
        if all(m in bres for m in ALL_5_MODES):
            save_champion(bp, bres, mapper, pert_dur)

    def _check_done(bres) -> bool:
        if not early_stop or not all(m in bres for m in ALL_5_MODES):
            return False
        return (
            all((not bres[m]["aborted"]) for m in ALL_5_MODES)
            and max(bres[m]["total_score"] for m in ALL_5_MODES) < 4300.0
        )

    params, j_res, _ = run_plane_cma(
        pool, mapper, params, joint_spec, ALL_5_MODES, apply_joint,
        max_gens=max_gens, popsize=popsize, pert_dur=pert_dur, sigma_mult=0.55,
        phase_label=phase_label, save_fn=_on_save, early_stop_fn=_check_done,
    )
    return params, j_res


V2_TRACT_KEYS = (
    "k_spinovest_pos",
    "d_spinovest_vel",
    "c_spinovest_rfn",
    "retic_ccr_compliant_share",
    "d_retic_postural",
    "k_size_principle",
)

# Human physiological inter-block neural latencies & non-aggressive lead fractions
# Format: (property_name, lit_nominal, lo_bound, hi_bound, cma_sigma)
LIT_DELAY_LEAD_SPEC = [
    ("tau_2a_vn",         0.0025, 0.0015, 0.0045, 0.00035),
    ("tau_2b_cb",         0.0035, 0.0020, 0.0060, 0.00045),
    ("tau_3b_cun",        0.0045, 0.0025, 0.0080, 0.00060),
    ("tau_4a_unc",        0.0020, 0.0010, 0.0040, 0.00035),
    ("tau_4b_thal",       0.0130, 0.0100, 0.0180, 0.00090),
    ("tau_5_mvst",        0.0050, 0.0020, 0.0120, 0.00110),
    ("tau_spindle_ia",    0.0025, 0.0010, 0.0080, 0.00075),
    ("tau_spindle_ii",    0.0060, 0.0020, 0.0150, 0.00140),
    ("tau_7a_alpha",      0.0025, 0.0020, 0.0045, 0.00030),
    ("tau_7b_gamma",      0.0060, 0.0040, 0.0100, 0.00065),
    ("tau_emd_s",         0.0120, 0.0080, 0.0220, 0.00220),
    ("alpha_lead_vestib", 0.20,   0.00,   0.35,   0.06),
    ("alpha_lead_mvst",   0.20,   0.00,   0.35,   0.06),
    ("alpha_lead_cb",     0.20,   0.00,   0.35,   0.06),
    ("alpha_lead_motor",  0.05,   0.00,   0.25,   0.05),
]


def _sub2800_trans_block(
    params: Dict[str, Any],
    mapper: TensorBasisMapper,
    enable_v2_tracts: bool = False,
    enable_lit_delays: bool = False,
    freeze_delays_tracts: bool = False,
    freeze_delays_only: bool = False,
):
    """29D (35D w/ v2 tracts, 49D w/ lit delays & alpha_lead, 39D w/ freeze_delays_only, 33D w/ freeze_delays_tracts)."""
    eig = mapper.read_eigen_from_params(params)
    scalar_spec = [
        ("p_ton",               2.0,   28.0,  1.8),
        ("p_phas",              0.08,   3.5,  0.22),
        ("z_phas",              0.0,    0.08, 0.007),
        ("c_oto_schur",         4.0,   45.0,  2.5),
        ("tau_oto_schur",       0.50,   2.8,  0.18),
        ("kappa_obliq_ccr",     0.0,    4.0,  0.28),
        ("kappa_buckle",        0.35,   2.0,  0.10),
        ("tau_lead_pole",       0.015,  0.095, 0.0050),
        ("tau_premotor_ode",    0.005,  0.028, 0.0020),
        ("p_ccr",               15.0,  95.0,  6.0),
        ("c_inert_sc",          0.0,    0.35 if enable_lit_delays else 0.85, 0.045 if enable_lit_delays else 0.06),
        ("z_sc",                0.0,    0.025 if enable_lit_delays else 0.12, 0.004 if enable_lit_delays else 0.009),
        ("z_ccr",               0.002,  0.15, 0.012),
        ("vcr_compliant_share", 0.0,    0.25, 0.018),
    ]
    default_init: Dict[str, float] = {}
    if enable_v2_tracts and not freeze_delays_tracts:
        scalar_spec += [
            ("k_spinovest_pos",           0.0,    2.5,  0.16),
            ("d_spinovest_vel",           0.0,   12.0,  0.75),
            ("c_spinovest_rfn",           0.0,    0.12, 0.009),
            ("retic_ccr_compliant_share", 0.0,    0.85, 0.06),
            ("d_retic_postural",          0.0,    0.08, 0.006),
            ("k_size_principle",          0.0,    0.75, 0.055),
        ]
    if enable_lit_delays:
        for k, nom, lo, hi, sig in LIT_DELAY_LEAD_SPEC:
            if (freeze_delays_tracts or freeze_delays_only) and k.startswith("tau_"):
                continue
            scalar_spec.append((k, lo, hi, sig))
            default_init[k] = nom
    spec = [
        (float(np.clip(eig["K_ton"][0],       1.0,  7.0)),  1.0,  7.0,  0.45),
        (float(np.clip(eig["K_ton"][1],       0.0,  7.0)),  0.0,  7.0,  0.55),
        (float(np.clip(eig["K_ton"][2],       1.5, 14.0)),  1.5, 14.0,  0.80),
        (float(np.clip(eig["Ki_ton_xz"][1],   0.0,  9.0)),  0.0,  9.0,  0.70),
        (float(np.clip(eig["D_sc"][0],        0.20, 2.4)),  0.20, 2.4,  0.16),
        (float(np.clip(eig["D_sc"][1],        0.05, 2.4)),  0.05, 2.4,  0.12),
        (float(np.clip(eig["D_sc"][2],        0.05, 2.4)),  0.05, 2.4,  0.12),
        (float(np.clip(eig["p_sc_yaw"],       0.35, 3.0)),  0.35, 3.0,  0.20),
        (float(np.clip(eig["dp_sc_xz"][0],    1.0, 15.0)),  1.0, 15.0,  1.0),
        (float(np.clip(eig["dp_sc_xz"][1],    1.0, 15.0)),  1.0, 15.0,  1.0),
        (float(np.clip(eig["K_phas"][0],      1.0, 28.0)),  1.0, 28.0,  1.8),
        (float(np.clip(eig["K_phas"][2],      0.0, 18.0)),  0.0, 18.0,  1.3),
        (float(np.clip(eig["K_ccr"][0],       0.10, 4.0)),  0.10, 4.0,  0.25),
        (float(np.clip(eig["K_ccr"][1],       0.10, 4.0)),  0.10, 4.0,  0.25),
        (float(np.clip(eig["K_ccr"][2],       0.10, 4.0)),  0.10, 4.0,  0.25),
    ] + [
        (float(np.clip(params.get(k, default_init.get(k, lo)), lo, hi)), lo, hi, sig)
        for k, lo, hi, sig in scalar_spec
    ]
    s_keys = [k for k, _, _, _ in scalar_spec]

    def apply_fn(p, x, mp, be):
        mp.solve_weights_into_params(
            p, k_ton=x[0:3], ki_ton_xz=[be["Ki_ton_xz"][0], x[3]],
            d_sc=x[4:7], p_sc_yaw=x[7], dp_sc_xz=[x[8], x[9]],
            k_phas_xz=x[10:12], k_ccr=x[12:15],
        )
        for nm, val in zip(s_keys, x[15:15 + len(s_keys)]):
            p[nm] = float(val)

    apply_fn.scalar_keys = s_keys
    return spec, apply_fn


def _sub2800_tilt_block(params: Dict[str, Any], mapper: TensorBasisMapper):
    """12D literature-validated orthogonal s_rw tilt tensor & global gain parameters."""
    eig = mapper.read_eigen_from_params(params)
    scalar_spec = [
        ("rfn_vcr_boost_gain",   0.0, 2.5,  0.18),
        ("rfn_ccr_soften_frac",  0.0, 0.55, 0.042),
        ("rfn_canal_lead_add_s", 0.0, 0.085, 0.012),
        ("rfn_psc_boost_gain",   0.0, 2.5,  0.20),
    ]
    spec = [
        (float(np.clip(eig["K_ton_rw_xz"][0],  0.0, 12.0)),  0.0, 12.0, 0.85),
        (float(np.clip(eig["K_ton_rw_xz"][1],  0.5, 30.0)),  0.5, 30.0, 2.0),
        (float(np.clip(eig["D_sc_rw_xz"][0],   0.0,  2.5)),  0.0,  2.5, 0.18),
        (float(np.clip(eig["D_sc_rw_xz"][1],   0.5,  5.5)),  0.5,  5.5, 0.35),
        (float(np.clip(eig["K_ccr_rw_xz"][0],  1.0, 35.0)),  1.0, 35.0, 3.0),
        (float(np.clip(eig["K_ccr_rw_xz"][1],  0.5, 24.0)),  0.5, 24.0, 1.7),
        (float(np.clip(eig["D_ccr_rw_xz"][0],  0.0,  5.0)),  0.0,  5.0, 0.45),
        (float(np.clip(eig["D_ccr_rw_xz"][1],  0.2,  5.0)),  0.2,  5.0, 0.42),
    ] + [
        (float(np.clip(params.get(k, lo), lo, hi)), lo, hi, sig)
        for k, lo, hi, sig in scalar_spec
    ]
    s_keys = [k for k, _, _, _ in scalar_spec]

    def apply_fn(p, x, mp, _be):
        mp.solve_weights_into_params(
            p, k_ton_rw_xz=x[0:2], d_sc_rw_xz=x[2:4], k_ccr_rw_xz=x[4:6], d_ccr_rw_xz=x[6:8],
        )
        for nm, val in zip(s_keys, x[8:12]):
            p[nm] = float(val)

    return spec, apply_fn


def _sub2800_sagittal_block(
    params: Dict[str, Any],
    mapper: TensorBasisMapper,
    enable_v2_tracts: bool = True,
):
    """19D Sagittal block (APEO + PitchMA): 10 pure-Pitch eigen-gains + 9 sagittal-dominant scalars.
    Holds all Roll(X) and Yaw(Y) eigenvalues exactly constant via TensorBasisMapper.
    """
    eig = mapper.read_eigen_from_params(params)
    scalar_spec = [
        ("p_ton",                2.0,  28.0, 1.5),
        ("kappa_buckle",         0.35,  2.0, 0.10),
        ("z_ccr",                0.002, 0.12, 0.010),
        ("rfn_canal_lead_add_s", 0.0,   0.085, 0.012),
        ("rfn_psc_boost_gain",   0.0,   2.5,  0.20),
        ("rfn_vcr_boost_gain",   0.0,   2.5,  0.18),
        ("rfn_ccr_soften_frac",  0.0,   0.55, 0.042),
    ]
    if enable_v2_tracts:
        scalar_spec += [
            ("d_spinovest_vel",  0.0,  12.0, 0.75),
            ("k_spinovest_pos",  0.0,   2.5, 0.16),
        ]
    spec = [
        (float(np.clip(eig["K_ton"][2],        1.5, 14.0)), 1.5, 14.0, 0.80),  # 0: K_ton[Pitch]
        (float(np.clip(eig["Ki_ton_xz"][1],    0.0,  9.0)), 0.0,  9.0, 0.70),  # 1: Ki_ton[Pitch]
        (float(np.clip(eig["D_sc"][2],         0.05, 2.4)), 0.05, 2.4, 0.14),  # 2: D_sc[Pitch]
        (float(np.clip(eig["dp_sc_xz"][1],     1.0, 15.0)), 1.0, 15.0, 1.10),  # 3: dp_sc[Pitch]
        (float(np.clip(eig["K_phas"][2],       0.0, 18.0)), 0.0, 18.0, 1.30),  # 4: K_phas[Pitch]
        (float(np.clip(eig["K_ccr"][2],        0.10, 4.0)), 0.10, 4.0, 0.25),  # 5: K_ccr[Pitch]
        (float(np.clip(eig["K_ton_rw_xz"][1],  0.5, 30.0)), 0.5, 30.0, 1.80),  # 6: K_ton_rw[Pitch]
        (float(np.clip(eig["D_sc_rw_xz"][1],   0.5,  5.5)), 0.5,  5.5, 0.35),  # 7: D_sc_rw[Pitch]
        (float(np.clip(eig["K_ccr_rw_xz"][1],  0.5, 24.0)), 0.5, 24.0, 1.50),  # 8: K_ccr_rw[Pitch]
        (float(np.clip(eig["D_ccr_rw_xz"][1],  0.2,  5.0)), 0.2,  5.0, 0.40),  # 9: D_ccr_rw[Pitch]
    ] + [
        (float(np.clip(params.get(k, lo), lo, hi)), lo, hi, sig)
        for k, lo, hi, sig in scalar_spec
    ]
    s_keys = [k for k, _, _, _ in scalar_spec]

    def apply_fn(p, x, mp, be):
        mp.solve_weights_into_params(
            p,
            k_ton=[be["K_ton"][0], be["K_ton"][1], x[0]],
            ki_ton_xz=[be["Ki_ton_xz"][0], x[1]],
            d_sc=[be["D_sc"][0], be["D_sc"][1], x[2]],
            dp_sc_xz=[be["dp_sc_xz"][0], x[3]],
            k_phas_xz=[be["K_phas"][0], x[4]],
            k_ccr=[be["K_ccr"][0], be["K_ccr"][1], x[5]],
            k_ton_rw_xz=[be["K_ton_rw_xz"][0], x[6]],
            d_sc_rw_xz=[be["D_sc_rw_xz"][0], x[7]],
            k_ccr_rw_xz=[be["K_ccr_rw_xz"][0], x[8]],
            d_ccr_rw_xz=[be["D_ccr_rw_xz"][0], x[9]],
        )
        for nm, val in zip(s_keys, x[10:10 + len(s_keys)]):
            p[nm] = float(val)

    apply_fn.scalar_keys = s_keys
    return spec, apply_fn


def _sub2800_coronal_block(params: Dict[str, Any], mapper: TensorBasisMapper):
    """10D 100% pure-Roll Coronal block (LatEC + RollEC). Zero collateral effect on Pitch or Yaw."""
    eig = mapper.read_eigen_from_params(params)
    spec = [
        (float(np.clip(eig["K_ton"][0],        1.0,  7.0)), 1.0,  7.0, 0.45),  # 0: K_ton[Roll]
        (float(np.clip(eig["Ki_ton_xz"][0],    0.0,  4.0)), 0.0,  4.0, 0.35),  # 1: Ki_ton[Roll]
        (float(np.clip(eig["D_sc"][0],         0.20, 2.4)), 0.20, 2.4, 0.18),  # 2: D_sc[Roll]
        (float(np.clip(eig["dp_sc_xz"][0],     1.0, 15.0)), 1.0, 15.0, 1.10),  # 3: dp_sc[Roll]
        (float(np.clip(eig["K_phas"][0],       1.0, 28.0)), 1.0, 28.0, 2.00),  # 4: K_phas[Roll]
        (float(np.clip(eig["K_ccr"][0],        0.10, 4.0)), 0.10, 4.0, 0.25),  # 5: K_ccr[Roll]
        (float(np.clip(eig["K_ton_rw_xz"][0],  0.0, 12.0)), 0.0, 12.0, 0.85),  # 6: K_ton_rw[Roll]
        (float(np.clip(eig["D_sc_rw_xz"][0],   0.0,  2.5)), 0.0,  2.5, 0.22),  # 7: D_sc_rw[Roll]
        (float(np.clip(eig["K_ccr_rw_xz"][0],  1.0, 35.0)), 1.0, 35.0, 2.50),  # 8: K_ccr_rw[Roll]
        (float(np.clip(eig["D_ccr_rw_xz"][0],  0.0,  5.0)), 0.0,  5.0, 0.50),  # 9: D_ccr_rw[Roll]
    ]

    def apply_fn(p, x, mp, be):
        mp.solve_weights_into_params(
            p,
            k_ton=[x[0], be["K_ton"][1], be["K_ton"][2]],
            ki_ton_xz=[x[1], be["Ki_ton_xz"][1]],
            d_sc=[x[2], be["D_sc"][1], be["D_sc"][2]],
            dp_sc_xz=[x[3], be["dp_sc_xz"][1]],
            k_phas_xz=[x[4], be["K_phas"][2]],
            k_ccr=[x[5], be["K_ccr"][1], be["K_ccr"][2]],
            k_ton_rw_xz=[x[6], be["K_ton_rw_xz"][1]],
            d_sc_rw_xz=[x[7], be["D_sc_rw_xz"][1]],
            k_ccr_rw_xz=[x[8], be["K_ccr_rw_xz"][1]],
            d_ccr_rw_xz=[x[9], be["D_ccr_rw_xz"][1]],
        )

    return spec, apply_fn


def _sub2800_axial_block(params: Dict[str, Any], mapper: TensorBasisMapper):
    """4D 100% pure-Yaw Axial block (YawMA). Zero collateral effect on Pitch or Roll."""
    eig = mapper.read_eigen_from_params(params)
    spec = [
        (float(np.clip(eig["K_ton"][1], 0.5, 7.0)),  0.5,  7.0, 0.50),  # 0: K_ton[Yaw]
        (float(np.clip(eig["D_sc"][1],  0.05, 2.4)), 0.05, 2.4, 0.14),  # 1: D_sc[Yaw]
        (float(np.clip(eig["p_sc_yaw"], 0.35, 3.0)), 0.35, 3.0, 0.22),  # 2: p_sc_yaw
        (float(np.clip(eig["K_ccr"][1], 0.10, 4.0)), 0.10, 4.0, 0.25),  # 3: K_ccr[Yaw]
    ]

    def apply_fn(p, x, mp, be):
        mp.solve_weights_into_params(
            p,
            k_ton=[be["K_ton"][0], x[0], be["K_ton"][2]],
            d_sc=[be["D_sc"][0], x[1], be["D_sc"][2]],
            p_sc_yaw=x[2],
            k_ccr=[be["K_ccr"][0], x[3], be["K_ccr"][2]],
        )

    return spec, apply_fn


def _sub2800_vol_block(params: Dict[str, Any]):
    """8D literature-bounded cortical voluntary impedance block (zero effect when urgency == 0)."""
    vol_spec_raw = [
        ("omega_task",      2.5,   5.5,   0.35,  4.0),
        ("zeta_task",       0.75,  1.28,  0.07,  1.05),
        ("ki_task",         0.50,  2.80,  0.25,  1.30),
        ("c_grav_task",     0.15,  0.70,  0.08,  0.35),
        ("c_musc_task",     0.10,  0.65,  0.08,  0.30),
        ("c_disc_task",     0.10,  0.65,  0.08,  0.32),
        ("fc_voluntary",    2.00,  4.80,  0.35,  3.82),
        ("beta_buckle_vol", 0.001, 0.015, 0.002, 0.0042),
    ]
    spec = []
    keys = []
    for k, lo, hi, sig, nom in vol_spec_raw:
        v0 = float(np.clip(params.get(k, nom), lo, hi))
        spec.append((v0, lo, hi, sig))
        keys.append(k)

    def apply_v(p, x, _mp, _be):
        for idx, k in enumerate(keys):
            p[k] = float(x[idx])

    apply_v.scalar_keys = tuple(keys)
    return spec, apply_v


SUB2800_ES_CKPT = os.path.join(_ROOT, "logs", "sub2800_joint_es.pkl")


def run_sub2800_curriculum(
    pool: Any,
    mapper: TensorBasisMapper,
    params: Dict[str, Any],
    state_summary: Dict[str, Any],
    script_t0: float,
    workers: int = 56,
    step: str = "all",
    joint_gens: int = 5,
    reset_es: bool = False,
    enable_v2_tracts: bool = False,
    enable_lit_delays: bool = False,
    state_out: str = STATE_OUT,
    champ_out: str = CHAMP_OUT,
    es_ckpt: str = SUB2800_ES_CKPT,
    ab_gens: int = 3,
    ab_pert_dur: Any = "auto",
    pop_a_override: int = 0,
    freeze_delays_tracts: bool = False,
    freeze_delays_only: bool = False,
    joint_sigma: float = 0.45,
    with_vol3d: bool = False,
    w_vol: float = 1.0,
    opt_vol_params: bool = False,
    hf_rel_weight: float = 35.0,
) -> Dict[str, Any]:
    """Checkpointed multi-stage curriculum targeting <2800 across all 5 Bode axes (+ optional Vol3D)."""
    active_modes = ALL_6_MODES if with_vol3d else ALL_5_MODES
    sc_sub = lambda bm, mds: score_candidate(
        bm, mds, target_hinge=2600.0, hf_thresh=0.75, hf_rel_thresh_pct=7.0,
        hf_rel_weight=float(hf_rel_weight), w_vol=float(w_vol), vol_hinge=2600.0,
    )
    pop_a = int(pop_a_override) if int(pop_a_override) > 0 else max(12, int(workers) // 3)
    pop_b = max(18, int(workers) // 2)
    pop_c = int(pop_a_override) if (int(pop_a_override) > 0 and step == "joint") else max(9, int(workers) // len(active_modes))
    pop_ax = min(36, max(18, int(workers)))

    if step in ("sagittal", "coronal", "axial", "corax"):
        if os.path.exists(es_ckpt):
            os.remove(es_ckpt)
            print(f"[SUB2800_PLANES] Cleared stale ES checkpoint {es_ckpt}", flush=True)

        if step == "sagittal":
            spec_s, apply_s = _sub2800_sagittal_block(params, mapper, enable_v2_tracts=enable_v2_tracts)
            sk_s = getattr(apply_s, "scalar_keys", ())
            seeds_s = []
            # Physics-informed seeds keeping D_sc_tot * z_s <= 0.26 kg*m^2 (strictly below 16 Hz acceleration-loop threshold)
            for dsc_p, kton_p, ktrw_p, dsrw_p, kcrw_p, dcrw_p, rlead, zc in (
                (0.42, 2.9, 6.2, 2.5, 2.2, 0.95, 0.068, 0.020),
                (0.35, 2.7, 7.4, 2.3, 2.5, 0.85, 0.060, 0.022),
                (0.48, 3.1, 5.4, 2.8, 1.9, 1.05, 0.072, 0.018),
                (0.38, 2.8, 8.5, 2.1, 2.8, 0.80, 0.052, 0.025),
            ):
                xs = np.array([s[0] for s in spec_s], dtype=float)
                xs[0] = kton_p
                xs[2] = dsc_p
                xs[6] = ktrw_p
                xs[7] = dsrw_p
                xs[8] = kcrw_p
                xs[9] = dcrw_p
                for k_i, k_n in enumerate(sk_s):
                    if k_n == "rfn_canal_lead_add_s":
                        xs[10 + k_i] = rlead
                    elif k_n == "z_ccr":
                        xs[10 + k_i] = zc
                seeds_s.append(xs)
            params, _, _ = run_plane_cma(
                pool, mapper, params, spec_s, ("APEO", "PitchMA"), apply_s,
                max_gens=int(ab_gens), popsize=pop_b, seed_samples=seeds_s, pert_dur=ab_pert_dur, sigma_mult=0.85,
                phase_label="SUB2800_SAG", score_fn=sc_sub,
                save_fn=lambda bp, bres, _o, _g: (state_summary.update({"sub2800_sagittal": {m: bres[m]["total_score"] for m in ("APEO", "PitchMA") if m in bres}}), save_state(bp, state_summary, mapper, state_out=state_out)),
                early_stop_fn=lambda bres: all((m in bres and (not bres[m]["aborted"]) and bres[m]["total_score"] < 2300.0 and float(bres[m].get("hf_gt8p5_rms_degs", 0.0)) < 1.25) for m in ("APEO", "PitchMA")),
            )

        if step in ("coronal", "corax"):
            spec_r, apply_r = _sub2800_coronal_block(params, mapper)
            seeds_r = []
            # Low-HF coronal seeds: shift Roll tilt stiffness from delayed K_ccr_rw (8.5 -> 2.5-6.0)
            # toward clean vestibular K_ton_rw (0.03 -> 1.5-5.0) + stronger D_sc_rw / D_ccr_rw damping
            for dsc_r, kph_r, ktrw_r, dsrw_r, kcrw_r, dcrw_r in (
                (0.55, 15.5, 2.0, 0.85,  5.5, 1.80),
                (0.65, 15.0, 3.5, 1.15,  4.0, 2.00),
                (0.50, 15.8, 4.8, 1.40,  2.8, 2.20),
                (0.75, 14.5, 1.8, 0.75,  6.2, 1.60),
                (0.45, 16.0, 2.8, 1.00,  4.8, 1.50),
                (0.85, 13.5, 1.2, 0.45,  6.8, 1.45),
            ):
                xr = np.array([s[0] for s in spec_r], dtype=float)
                xr[2] = dsc_r
                xr[4] = kph_r
                xr[6] = ktrw_r
                xr[7] = dsrw_r
                xr[8] = kcrw_r
                xr[9] = dcrw_r
                seeds_r.append(xr)
            pop_cor = int(pop_a_override) if int(pop_a_override) > 0 else pop_b
            sig_cor = float(joint_sigma) if step == "coronal" else 0.90
            params, _, _ = run_plane_cma(
                pool, mapper, params, spec_r, ("LatEC", "RollEC"), apply_r,
                max_gens=int(ab_gens), popsize=pop_cor, seed_samples=seeds_r, pert_dur=ab_pert_dur, sigma_mult=sig_cor,
                phase_label="SUB2800_COR", score_fn=sc_sub,
                save_fn=lambda bp, bres, _o, _g: (state_summary.update({"sub2800_coronal": {m: bres[m]["total_score"] for m in ("LatEC", "RollEC") if m in bres}}), save_state(bp, state_summary, mapper, state_out=state_out)),
                early_stop_fn=lambda bres: all((m in bres and (not bres[m]["aborted"]) and bres[m]["total_score"] < 2400.0 and float(bres[m].get("hf_gt8p5_rms_degs", 0.0)) < 1.15) for m in ("LatEC", "RollEC")),
            )

        if step in ("axial", "corax"):
            spec_y, apply_y = _sub2800_axial_block(params, mapper)
            ax_gens = 3 if step == "corax" else int(ab_gens)
            params, _, _ = run_plane_cma(
                pool, mapper, params, spec_y, ("YawMA",), apply_y,
                max_gens=ax_gens, popsize=pop_ax, pert_dur=ab_pert_dur, sigma_mult=0.80,
                phase_label="SUB2800_AX", score_fn=sc_sub,
                save_fn=lambda bp, bres, _o, _g: (state_summary.update({"sub2800_axial": {m: bres[m]["total_score"] for m in ("YawMA",) if m in bres}}), save_state(bp, state_summary, mapper, state_out=state_out)),
                early_stop_fn=lambda bres: ("YawMA" in bres and (not bres["YawMA"]["aborted"]) and bres["YawMA"]["total_score"] < 1900.0),
            )

        t0 = time.time()
        pl_res = eval_batch_modes(pool, [(f"{step}_snap", params)], active_modes, pert_dur="auto")[f"{step}_snap"]
        obj, _ = sc_sub(pl_res, active_modes)
        print(f"\n[SUB2800_{step.upper()} {len(active_modes)}-MODE SNAPSHOT] ({time.time()-t0:.1f}s):", flush=True)
        print(format_mode_line(f"{step}_snap", pl_res, active_modes, obj), flush=True)
        state_summary[f"sub2800_{step}_snap"] = {m: pl_res[m]["total_score"] for m in active_modes if m in pl_res}
        save_state(params, state_summary, mapper, state_out=state_out)
        save_champion(params, pl_res, mapper, "auto", champ_out=champ_out)
        return params

    if step in ("all", "ab", "trans", "b"):
        if os.path.exists(es_ckpt):
            os.remove(es_ckpt)
            print(f"[SUB2800_AB] Cleared stale ES checkpoint {es_ckpt}", flush=True)

        if step in ("all", "ab", "trans"):
            # Stage A: translational/yaw HF & phase parameters
            spec_a, apply_a = _sub2800_trans_block(
                params, mapper, enable_v2_tracts=enable_v2_tracts, enable_lit_delays=enable_lit_delays
            )
            seed_a = []
            s_keys_a = getattr(apply_a, "scalar_keys", ())
            if enable_v2_tracts:
                x0_zero_tracts = np.array([s[0] for s in spec_a], dtype=float)
                for k_idx, k_nm in enumerate(s_keys_a):
                    if k_nm in V2_TRACT_KEYS:
                        x0_zero_tracts[15 + k_idx] = 0.0
                seed_a.append(x0_zero_tracts)
            if enable_lit_delays:
                x0_zero_lead = np.array([s[0] for s in spec_a], dtype=float)
                for k_idx, k_nm in enumerate(s_keys_a):
                    if k_nm.startswith("alpha_lead_"):
                        x0_zero_lead[15 + k_idx] = 0.0
                    elif k_nm == "tau_emd_s":
                        x0_zero_lead[15 + k_idx] = 0.0140
                    elif k_nm == "z_sc":
                        x0_zero_lead[15 + k_idx] = 0.0050
                seed_a.append(x0_zero_lead)
                # Active VCR-damped seeds for low-passive-damping v2p1/v2p2 plant (D_sc in denominator only)
                for d_sc_seed, k_ton_seed, lead_seed, zsc_seed in (
                    ((0.75, 0.45, 0.65), (3.5, 4.8, 5.2), 0.20, 0.010),
                    ((1.05, 0.65, 0.95), (3.8, 5.2, 5.8), 0.10, 0.005),
                ):
                    x0_vcr = np.array([s[0] for s in spec_a], dtype=float)
                    x0_vcr[0], x0_vcr[1], x0_vcr[2] = k_ton_seed
                    x0_vcr[4], x0_vcr[5], x0_vcr[6] = d_sc_seed
                    x0_vcr[12], x0_vcr[13], x0_vcr[14] = (0.35, 0.30, 0.25)
                    for k_idx, k_nm in enumerate(s_keys_a):
                        if k_nm in ("alpha_lead_vestib", "alpha_lead_mvst", "alpha_lead_cb"):
                            x0_vcr[15 + k_idx] = lead_seed
                        elif k_nm == "alpha_lead_motor":
                            x0_vcr[15 + k_idx] = 0.05
                        elif k_nm == "tau_emd_s":
                            x0_vcr[15 + k_idx] = 0.0120
                        elif k_nm == "z_sc":
                            x0_vcr[15 + k_idx] = zsc_seed
                        elif k_nm == "c_inert_sc":
                            x0_vcr[15 + k_idx] = 0.20
                    seed_a.append(x0_vcr)
            seed_a = seed_a or None
            params, _, _ = run_plane_cma(
                pool, mapper, params, spec_a, ("APEO", "LatEC", "YawMA"), apply_a,
                max_gens=int(ab_gens), popsize=pop_a, seed_samples=seed_a, pert_dur=ab_pert_dur, sigma_mult=1.0,
                phase_label="SUB2800_TRANS", score_fn=sc_sub,
                save_fn=lambda bp, bres, _o, _g: (state_summary.update({"sub2800_trans": {m: bres[m]["total_score"] for m in ("APEO", "LatEC", "YawMA") if m in bres}}), save_state(bp, state_summary, mapper, state_out=state_out)),
                early_stop_fn=lambda bres: all((m in bres and (not bres[m]["aborted"]) and bres[m]["total_score"] < 2500.0 and float(bres[m].get("hf_gt8p5_rms_degs", 0.0)) < 2.2) for m in ("APEO", "LatEC", "YawMA")),
            )

            if step == "trans":
                t0 = time.time()
                tr_res = eval_batch_modes(pool, [("trans_5mode", params)], ALL_5_MODES, pert_dur=ab_pert_dur)["trans_5mode"]
                obj, _ = sc_sub(tr_res, ALL_5_MODES)
                print(f"\n[SUB2800_TRANS 5-MODE SNAPSHOT] ({time.time()-t0:.1f}s):", flush=True)
                print(format_mode_line("trans_5mode", tr_res, ALL_5_MODES, obj), flush=True)
                state_summary["sub2800_trans_5mode"] = {m: tr_res[m]["total_score"] for m in ALL_5_MODES if m in tr_res}
                save_state(params, state_summary, mapper, state_out=state_out)
                save_champion(params, tr_res, mapper, ab_pert_dur, champ_out=champ_out)
                return params

        # Stage B: 12D orthogonal s_rw tilt operators
        spec_b, apply_b = _sub2800_tilt_block(params, mapper)
        params, _, _ = run_plane_cma(
            pool, mapper, params, spec_b, ("PitchMA", "RollEC"), apply_b,
            max_gens=int(ab_gens), popsize=pop_b, pert_dur=ab_pert_dur, sigma_mult=1.0,
            phase_label="SUB2800_TILT", score_fn=sc_sub,
            save_fn=lambda bp, bres, _o, _g: (state_summary.update({"sub2800_tilt": {m: bres[m]["total_score"] for m in ("PitchMA", "RollEC") if m in bres}}), save_state(bp, state_summary, mapper, state_out=state_out)),
            early_stop_fn=lambda bres: all((m in bres and (not bres[m]["aborted"]) and bres[m]["total_score"] < 2400.0 and float(bres[m].get("hf_gt8p5_rms_degs", 0.0)) < 2.2) for m in ("PitchMA", "RollEC")),
        )

        if step in ("ab", "b"):
            t0 = time.time()
            ab_res = eval_batch_modes(pool, [("ab_5mode", params)], ALL_5_MODES, pert_dur="auto")["ab_5mode"]
            obj, _ = sc_sub(ab_res, ALL_5_MODES)
            print(f"\n[SUB2800_AB 5-MODE SNAPSHOT] ({time.time()-t0:.1f}s):", flush=True)
            print(format_mode_line("ab_5mode", ab_res, ALL_5_MODES, obj), flush=True)
            state_summary["sub2800_ab"] = {m: ab_res[m]["total_score"] for m in ALL_5_MODES if m in ab_res}
            save_state(params, state_summary, mapper, state_out=state_out)
            save_champion(params, ab_res, mapper, "auto", champ_out=champ_out)
            return params

    # Stage C: Joint 5-axis (+ optional Vol3D 6th mode) minimax polish ("auto")
    def _run_joint_c(
        cur_params: Dict[str, Any],
        dur_arg: Any,
        gens: int,
        smult: float,
        lbl: str,
        es_ckpt_path: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        sa, aa = _sub2800_trans_block(
            cur_params, mapper, enable_v2_tracts=enable_v2_tracts, enable_lit_delays=enable_lit_delays,
            freeze_delays_tracts=freeze_delays_tracts, freeze_delays_only=freeze_delays_only,
        )
        sb, ab = _sub2800_tilt_block(cur_params, mapper)
        sv, av = _sub2800_vol_block(cur_params) if (with_vol3d and opt_vol_params) else ([], None)
        spec_c = sa + sb + sv
        n_a, n_b = len(sa), len(sb)

        def apply_c(p, x, mp, be):
            aa(p, x[:n_a], mp, be)
            ab(p, x[n_a:n_a + n_b], mp, be)
            if av is not None:
                av(p, x[n_a + n_b:], mp, be)

        def _on_save_c(bp, bres, _o, _g):
            state_summary[lbl.lower()] = {m: bres[m]["total_score"] for m in active_modes if m in bres}
            save_state(bp, state_summary, mapper, state_out=state_out)
            if all(m in bres for m in active_modes):
                save_champion(bp, bres, mapper, dur_arg, champ_out=champ_out)

        def _done_c(bres) -> bool:
            bode_ok = (
                all((m in bres and (not bres[m]["aborted"])) for m in ALL_5_MODES)
                and max(bres[m]["total_score"] for m in ALL_5_MODES) < 2700.0
                and max(float(bres[m].get("hf_gt8p5_rms_degs", 0.0)) for m in ALL_5_MODES) < 1.00
                and max(float(bres[m].get("hf_gt8p5_rel_pct", 100.0)) for m in ALL_5_MODES) < 8.0
            )
            if not with_vol3d:
                return bode_ok
            return bode_ok and ("Vol3D" in bres) and (not bres["Vol3D"]["aborted"]) and (bres["Vol3D"]["total_score"] < 1400.0)

        out_p, out_res, _ = run_plane_cma(
            pool, mapper, cur_params, spec_c, active_modes, apply_c,
            max_gens=gens, popsize=pop_c, pert_dur=dur_arg, sigma_mult=smult,
            phase_label=lbl, score_fn=sc_sub, save_fn=_on_save_c, early_stop_fn=_done_c,
            es_ckpt_path=es_ckpt_path,
        )
        return out_p, out_res

    if step == "vol_only":
        spec_v, apply_v = _sub2800_vol_block(params)
        pop_v = int(pop_a_override) if int(pop_a_override) > 0 else min(36, max(18, int(workers)))
        params, vol_res, _ = run_plane_cma(
            pool, mapper, params, spec_v, ("Vol3D",), apply_v,
            max_gens=int(joint_gens), popsize=pop_v, pert_dur="auto", sigma_mult=float(joint_sigma),
            phase_label="SUB2800_VOL8D", score_fn=sc_sub,
            save_fn=lambda bp, bres, _o, _g: (
                state_summary.update({"sub2800_vol_only": {"Vol3D": bres["Vol3D"]["total_score"]}}),
                save_state(bp, state_summary, mapper, state_out=state_out),
            ),
            early_stop_fn=lambda bres: ("Vol3D" in bres and (not bres["Vol3D"]["aborted"]) and bres["Vol3D"]["total_score"] < 1100.0),
        )
        t0 = time.time()
        v6_res = eval_batch_modes(pool, [("vol8d_6mode", params)], ALL_6_MODES, pert_dur="auto")["vol8d_6mode"]
        obj, _ = sc_sub(v6_res, ALL_6_MODES)
        print(f"\n[SUB2800_VOL8D 6-MODE SNAPSHOT] ({time.time()-t0:.1f}s):", flush=True)
        print(format_mode_line("vol8d_6mode", v6_res, ALL_6_MODES, obj), flush=True)
        state_summary["sub2800_vol_only_6mode"] = {m: v6_res[m]["total_score"] for m in ALL_6_MODES if m in v6_res}
        save_state(params, state_summary, mapper, state_out=state_out)
        save_champion(params, v6_res, mapper, "auto", champ_out=champ_out)
        return params

    if step in ("all", "joint"):
        if reset_es and os.path.exists(es_ckpt):
            os.remove(es_ckpt)
            print(f"[SUB2800_JOINT] Reset ES checkpoint {es_ckpt}", flush=True)
        g_run = 20 if step == "all" else int(joint_gens)
        params, _ = _run_joint_c(
            params, "auto", g_run, float(joint_sigma), "SUB2800_JOINT", es_ckpt_path=es_ckpt
        )
        if step == "joint":
            return params

    if step in ("all", "final"):
        # Stage D: Canonical uniform 20.8 s verification + up to 3 polish gens if max >= 2790
        t0 = time.time()
        final_res = eval_batch_modes(pool, [("final_20p8s", params)], active_modes, pert_dur=20.8)["final_20p8s"]
        obj, _ = sc_sub(final_res, active_modes)
        print(f"\n[FINAL CANONICAL 20.8s (target_time=21.6s)] ({time.time()-t0:.1f}s):", flush=True)
        print(format_mode_line("final_20p8s", final_res, active_modes, obj), flush=True)

        wall_budget_s = 64800.0 if step == "all" else 9000.0
        if (time.time() - script_t0) < wall_budget_s and (
            any(final_res[m]["aborted"] for m in active_modes)
            or max(final_res[m]["total_score"] for m in ALL_5_MODES) >= 2790.0
            or (with_vol3d and final_res["Vol3D"]["total_score"] >= 2200.0)
        ):
            print("[STAGE D] Uniform 20.8s polish triggered (target < 2790 on all 5 Bode modes & < 2200 on Vol3D)...", flush=True)
            params, final_res = _run_joint_c(params, 20.8, 3, 0.32, "FINAL20P8_SUB2800")

        state_summary["sub2800_final"] = {m: final_res[m]["total_score"] for m in active_modes if m in final_res}
        save_state(params, state_summary, mapper, state_out=state_out)
        save_champion(params, final_res, mapper, 20.8, champ_out=champ_out)

    return params


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        choices=[
            "baseline", "wave0", "trans", "tilt", "polish", "final",
            "search_all", "sub2800", "sub2800_trans", "sub2800_b", "sub2800_ab",
            "sub2800_sagittal", "sub2800_coronal", "sub2800_axial", "sub2800_corax",
            "sub2800_joint", "sub2800_vol_only", "sub2800_final",
        ],
        default="search_all",
    )
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--ab-gens", type=int, default=3)
    ap.add_argument("--ab-pert-dur", default="auto")
    ap.add_argument("--pop-a", type=int, default=0)
    ap.add_argument("--reset-es", action="store_true")
    ap.add_argument("--slurm-ipc-dir", default="")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--skip-wave0", action="store_true")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--seed-json", default="")
    ap.add_argument("--state-out", default=STATE_OUT)
    ap.add_argument("--champ-out", default=CHAMP_OUT)
    ap.add_argument("--es-ckpt", default=SUB2800_ES_CKPT)
    ap.add_argument("--v2-tracts", action="store_true")
    ap.add_argument("--lit-delays", action="store_true")
    ap.add_argument("--freeze-delays-tracts", action="store_true")
    ap.add_argument("--freeze-delays-only", action="store_true")
    ap.add_argument("--joint-sigma", type=float, default=0.45)
    ap.add_argument("--merge-corax-state", default="")
    ap.add_argument("--with-vol3d", action="store_true")
    ap.add_argument("--w-vol", type=float, default=1.0)
    ap.add_argument("--hf-rel-weight", type=float, default=35.0)
    ap.add_argument("--opt-vol-params", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    state_out = os.path.abspath(args.state_out)
    champ_out = os.path.abspath(args.champ_out)
    es_ckpt = os.path.abspath(args.es_ckpt)
    seed_json = os.path.abspath(args.seed_json) if args.seed_json else ""

    if args.model_path:
        os.environ["KUO20_MODEL_PATH"] = os.path.abspath(args.model_path)

    rank = int(os.environ.get("SLURM_PROCID", "0"))
    world_size = int(os.environ.get("SLURM_NTASKS", "1"))
    if args.slurm_ipc_dir and rank > 0:
        return slurm_worker_loop(args.slurm_ipc_dir, rank, world_size)

    active_model = os.environ.get("KUO20_MODEL_PATH") or MODEL_20DOF_PATH
    mapper = TensorBasisMapper(model_path=active_model)
    print(f"[BASIS] Live 20-DOF ({os.path.basename(active_model)}) [I3, Kg3, Kdisc3, Gmu3] for [Roll(X), Yaw(Y), Pitch(Z)]:", flush=True)
    for row_nm, row in zip(("Roll(X) ", "Yaw(Y)  ", "Pitch(Z)"), mapper.M):
        print(f"  {row_nm}: [{row[0]:.4f}, {row[1]:.4f}, {row[2]:.4f}, {row[3]:.4f}]", flush=True)

    use_fresh_seed = bool(args.fresh or (args.phase == "search_all" and not args.skip_wave0))
    params = load_starting_params(fresh_seed=use_fresh_seed, seed_json=seed_json, state_out=state_out)
    if use_fresh_seed and seed_json and os.path.exists(seed_json):
        _sdoc = json.load(open(seed_json, encoding="utf-8"))
        _seig = _sdoc.get("effective_eigen_gains")
        if _seig and _sdoc.get("model") and _sdoc.get("model") != os.path.basename(active_model):
            mapper.solve_weights_into_params(
                params,
                k_ton=_seig.get("K_ton"),
                ki_ton_xz=_seig.get("Ki_ton_xz"),
                d_sc=_seig.get("D_sc"),
                p_sc_yaw=_seig.get("p_sc_yaw"),
                dp_sc_xz=_seig.get("dp_sc_xz"),
                k_phas_xz=[_seig["K_phas"][0], _seig["K_phas"][2]] if "K_phas" in _seig else None,
                k_ccr=_seig.get("K_ccr"),
                k_ton_rw_xz=_seig.get("K_ton_rw_xz"),
                d_sc_rw_xz=_seig.get("D_sc_rw_xz"),
                k_ccr_rw_xz=_seig.get("K_ccr_rw_xz"),
                d_ccr_rw_xz=_seig.get("D_ccr_rw_xz"),
            )
            print(f"[BASIS_REMAP] Projected effective_eigen_gains from {_sdoc.get('model')} -> {os.path.basename(active_model)}", flush=True)
    if args.merge_corax_state and os.path.exists(args.merge_corax_state):
        corax_p = dict(json.load(open(os.path.abspath(args.merge_corax_state), encoding="utf-8"))["params"])
        esag = mapper.read_eigen_from_params(params)
        ecor = mapper.read_eigen_from_params(corax_p)
        mapper.solve_weights_into_params(
            params,
            k_ton=[ecor["K_ton"][0], ecor["K_ton"][1], esag["K_ton"][2]],
            ki_ton_xz=[ecor["Ki_ton_xz"][0], esag["Ki_ton_xz"][1]],
            d_sc=[ecor["D_sc"][0], ecor["D_sc"][1], esag["D_sc"][2]],
            p_sc_yaw=ecor["p_sc_yaw"],
            dp_sc_xz=[ecor["dp_sc_xz"][0], esag["dp_sc_xz"][1]],
            k_phas_xz=[ecor["K_phas"][0], esag["K_phas"][2]],
            k_ccr=[ecor["K_ccr"][0], ecor["K_ccr"][1], esag["K_ccr"][2]],
            k_ton_rw_xz=[ecor["K_ton_rw_xz"][0], esag["K_ton_rw_xz"][1]],
            d_sc_rw_xz=[ecor["D_sc_rw_xz"][0], esag["D_sc_rw_xz"][1]],
            k_ccr_rw_xz=[ecor["K_ccr_rw_xz"][0], esag["K_ccr_rw_xz"][1]],
            d_ccr_rw_xz=[ecor["D_ccr_rw_xz"][0], esag["D_ccr_rw_xz"][1]],
        )
        print(f"[MERGE_CORAX] Merged orthogonal Roll+Yaw eigen-gains from {args.merge_corax_state} into Sagittal state!", flush=True)
    if args.v2_tracts:
        params["enable_size_principle_recruitment"] = True
        params["enable_retic_dynamics"] = True
        params.setdefault("k_size_principle", 0.25)
        params.setdefault("k_spinovest_pos", 0.15)
        params.setdefault("d_spinovest_vel", 1.20)
        params.setdefault("c_spinovest_rfn", 0.015)
        params.setdefault("retic_ccr_compliant_share", 0.15)
        params.setdefault("d_retic_postural", 0.008)
    if args.lit_delays:
        for _k, _nom, _lo, _hi, _sig in LIT_DELAY_LEAD_SPEC:
            params[_k] = float(np.clip(params.get(_k, _nom), _lo, _hi))
        params["k_act_feedback"] = 0.0
        params["rfn_ccr_filt_hz"] = 0.0
        params["p_sc_fast_pole"] = 250.0
        params["rfn_lin_acc_weight"] = float(np.clip(params.get("rfn_lin_acc_weight", 0.0011), 0.0009, 0.0030))

    if args.dry_run:
        sa_d, _ = _sub2800_trans_block(
            params, mapper, enable_v2_tracts=args.v2_tracts, enable_lit_delays=args.lit_delays,
            freeze_delays_tracts=args.freeze_delays_tracts, freeze_delays_only=args.freeze_delays_only,
        )
        sb_d, _ = _sub2800_tilt_block(params, mapper)
        sv_d, _ = _sub2800_vol_block(params) if (args.with_vol3d and args.opt_vol_params) else ([], None)
        ss_d, _ = _sub2800_sagittal_block(params, mapper, enable_v2_tracts=args.v2_tracts)
        sc_d, _ = _sub2800_coronal_block(params, mapper)
        sy_d, _ = _sub2800_axial_block(params, mapper)
        print(
            f"[DRY_RUN] model={active_model} v2_tracts={args.v2_tracts} lit_delays={args.lit_delays} "
            f"freeze_dt={args.freeze_delays_tracts} freeze_d={args.freeze_delays_only} "
            f"with_vol3d={args.with_vol3d} w_vol={args.w_vol} opt_vol={args.opt_vol_params} "
            f"trans_dim={len(sa_d)} tilt_dim={len(sb_d)} vol_dim={len(sv_d)} joint_dim={len(sa_d)+len(sb_d)+len(sv_d)} "
            f"sag_dim={len(ss_d)} cor_dim={len(sc_d)} ax_dim={len(sy_d)}",
            flush=True,
        )
        return 0
    eig0 = mapper.read_eigen_from_params(params)
    print(
        f"[SEED EIGEN] K_ton={np.round(eig0['K_ton'],2)} D_sc={np.round(eig0['D_sc'],3)} "
        f"K_ccr={np.round(eig0['K_ccr'],2)} K_ton_rw={np.round(eig0['K_ton_rw_xz'],2)} K_ccr_rw={np.round(eig0['K_ccr_rw_xz'],2)}",
        flush=True,
    )

    state_summary: Dict[str, Any] = {}
    if not use_fresh_seed and os.path.exists(state_out):
        state_summary = dict(json.load(open(state_out, encoding="utf-8")).get("summary", {}))

    pool: Any = IpcBatchPool(args.slurm_ipc_dir, world_size) if args.slurm_ipc_dir else int(args.workers)
    script_t0 = time.time()

    try:
        if args.phase == "baseline":
            t0 = time.time()
            by_tag = eval_batch_modes(pool, [("baseline", params)], ALL_5_MODES, pert_dur="auto")
            obj, _ = score_candidate(by_tag["baseline"], ALL_5_MODES)
            print(f"\n[BASELINE] ({time.time()-t0:.1f}s):", flush=True)
            print(format_mode_line("baseline", by_tag["baseline"], ALL_5_MODES, obj), flush=True)
            state_summary["baseline"] = {m: {k: by_tag["baseline"][m][k] for k in ("total_score", "classic_bode_score", "gain_loss_pts", "phase_loss_pts", "hf_noise_rms", "hf_gt8p5_rms_degs", "hf_gt8p5_early3s_degs", "hf_gt8p5_last3s_degs", "hf_gt8p5_end_peak_degs", "aborted")} for m in ALL_5_MODES}
            save_state(params, state_summary, mapper)

        if (args.phase in ("wave0", "search_all")) and not args.skip_wave0:
            t0 = time.time()
            seeds_w0 = build_wave0_seeds(params, mapper)
            by_tag = eval_batch_modes(pool, seeds_w0, ALL_5_MODES, pert_dur="fast")
            print(f"\n[WAVE 0 SEED SWEEP] ({len(seeds_w0)} cands x 5 modes @ fast) in {time.time()-t0:.1f}s:", flush=True)
            best_obj = float("inf")
            best_w0_res = {}
            for tag, p_cand in seeds_w0:
                obj, _ = score_candidate(by_tag[tag], ALL_5_MODES)
                print(format_mode_line(tag, by_tag[tag], ALL_5_MODES, obj), flush=True)
                if obj < best_obj:
                    best_obj = obj
                    params = dict(p_cand)
                    best_w0_res = by_tag[tag]
            state_summary["wave0"] = {m: best_w0_res[m]["total_score"] for m in ALL_5_MODES}
            save_state(params, state_summary, mapper)
            save_champion(params, best_w0_res, mapper, "fast")

        if args.phase in ("trans", "search_all"):
            pdur = "fast" if args.phase == "search_all" else "auto"
            params = run_stage_trans(pool, mapper, params, state_summary, pert_dur=pdur, max_gens=(3 if args.skip_wave0 else 2), popsize=18)

        if args.phase in ("tilt", "search_all"):
            pdur = "fast" if args.phase == "search_all" else "auto"
            params = run_stage_tilt(pool, mapper, params, state_summary, pert_dur=pdur, max_gens=(2 if args.skip_wave0 else 3), popsize=28)

        if args.phase in ("polish", "search_all"):
            j_gens = 5 if args.phase == "polish" else 2
            params, _ = run_joint_5axis_polish(
                pool, mapper, params, state_summary, pert_dur="auto", max_gens=j_gens, popsize=11,
                phase_label="JOINT", early_stop=True,
            )

        if args.phase in ("final", "search_all"):
            t0 = time.time()
            final_res = eval_batch_modes(pool, [("final_20p8s", params)], ALL_5_MODES, pert_dur=20.8)["final_20p8s"]
            obj, _ = score_candidate(final_res, ALL_5_MODES)
            print(f"\n[FINAL CANONICAL 20.8s (target_time=21.6s)] ({time.time()-t0:.1f}s):", flush=True)
            print(format_mode_line("final_20p8s", final_res, ALL_5_MODES, obj), flush=True)

            if (
                args.phase == "search_all"
                and (time.time() - script_t0) < 9600.0
                and (any(final_res[m]["aborted"] for m in ALL_5_MODES) or max(final_res[m]["total_score"] for m in ALL_5_MODES) >= 4950.0)
            ):
                print("[STAGE 3] Uniform 20.8s polish triggered (target < 4950 on all 5 modes)...", flush=True)
                params, final_res = run_joint_5axis_polish(
                    pool, mapper, params, state_summary, pert_dur=20.8, max_gens=1, popsize=11,
                    phase_label="FINAL20P8", early_stop=True,
                )

            save_champion(params, final_res, mapper, 20.8)

        if args.phase in (
            "sub2800", "sub2800_trans", "sub2800_b", "sub2800_ab",
            "sub2800_sagittal", "sub2800_coronal", "sub2800_axial", "sub2800_corax",
            "sub2800_joint", "sub2800_vol_only", "sub2800_final",
        ):
            sub_step = "all" if args.phase == "sub2800" else args.phase.split("_", 1)[1]
            params = run_sub2800_curriculum(
                pool,
                mapper,
                params,
                state_summary,
                script_t0,
                workers=args.workers,
                step=sub_step,
                joint_gens=args.gens,
                reset_es=args.reset_es,
                enable_v2_tracts=args.v2_tracts,
                enable_lit_delays=args.lit_delays,
                state_out=state_out,
                champ_out=champ_out,
                es_ckpt=es_ckpt,
                ab_gens=args.ab_gens,
                ab_pert_dur=args.ab_pert_dur,
                pop_a_override=args.pop_a,
                freeze_delays_tracts=args.freeze_delays_tracts,
                freeze_delays_only=args.freeze_delays_only,
                joint_sigma=args.joint_sigma,
                with_vol3d=args.with_vol3d,
                w_vol=args.w_vol,
                opt_vol_params=args.opt_vol_params,
                hf_rel_weight=args.hf_rel_weight,
            )
    finally:
        if hasattr(pool, "close"):
            pool.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
