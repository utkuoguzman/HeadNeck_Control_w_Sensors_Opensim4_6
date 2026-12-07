"""Layer 12: Functional Unit Tests for Native C++ Binaural Auditory & Orientation-Anchor Pipeline.

Blocks:
  B46 - Zero-RPY Source Audit, Due-Left/Right ITD & ILD, +2.92 Hz Doppler, Near-Field ILD, Torso Comb
  B47 - 64-ch CARFAC v2 Chunk Continuity (<1e-12), IHC Phase-Locking (500 vs 4000 Hz), OHC Compression & Ear Lesions
  B48 - Precedence Effect (+30/-30 deg @ +5 ms) & HUTUBS Matched vs. BEM Simulated vs. Cross-Subject HRTF
  B49 - Simbody Rollback Safety, Wallach Passive-Motion Disambiguation & 1 vs. 6 Speaker Certainty
  B50 - Closed-Loop Kuo20DOF_v2 Pathway-1 Anchor, 0.0 ULP Parity, Moving-Speaker Conflict, Audiogyral Shift & Speed
"""
from __future__ import annotations

import glob
import math
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import opensim as osim

from unit_tests.common import (
    BlockReport,
    EYE_COORDS,
    REPO_ROOT,
    TRUNK_COORDS,
    ensure_libraries_loaded,
    extract_skull_zxy_deg,
    make_manager,
    make_spline,
    read_mahony_pry_deg,
    read_out_double,
    read_out_vec3,
    smooth_step_ramp,
)

KUO20_V2_PATH = os.path.join(REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
AUD_PLUGIN_DIR = os.path.join(REPO_ROOT, "auditory_plugin")
HRTF_PP1_MEAS = os.path.join(REPO_ROOT, "osim_files", "hrtf", "hutubs_pp1_meas_sh.bin")
HRTF_PP1_SIM = os.path.join(REPO_ROOT, "osim_files", "hrtf", "hutubs_pp1_sim_sh.bin")
HRTF_PP2_MEAS = os.path.join(REPO_ROOT, "osim_files", "hrtf", "hutubs_pp2_meas_sh.bin")


def _set_prop(comp: osim.Component, name: str, val: Any) -> None:
    prop = comp.updPropertyByName(name)
    if isinstance(val, bool):
        osim.PropertyHelper.setValueBool(bool(val), prop)
    elif isinstance(val, int):
        osim.PropertyHelper.setValueInt(int(val), prop)
    elif isinstance(val, float):
        osim.PropertyHelper.setValueDouble(float(val), prop)
    elif isinstance(val, str):
        osim.PropertyHelper.setValueString(str(val), prop)
    elif isinstance(val, (tuple, list)) and len(val) == 3:
        osim.PropertyHelper.setValueVec3(float(val[0]), prop, 0)
        osim.PropertyHelper.setValueVec3(float(val[1]), prop, 1)
        osim.PropertyHelper.setValueVec3(float(val[2]), prop, 2)
    else:
        raise TypeError(f"Unsupported property type for {name}: {type(val)}")


def _make_auditory_sensor(aud_overrides: Optional[Dict[str, Any]] = None) -> osim.ModelComponent:
    aud_obj = osim.OpenSimObject.newInstanceOfType("BinauralAuditorySensor")
    if aud_obj is None:
        raise RuntimeError("BinauralAuditorySensor is not registered; ensure osimAuditory is loaded.")
    aud = osim.ModelComponent.safeDownCast(aud_obj)
    aud.setName("BinauralAuditorySensor")
    _set_prop(aud, "hrtf_bank_path", HRTF_PP1_MEAS)
    if aud_overrides:
        for k, v in aud_overrides.items():
            _set_prop(aud, k, v)
    return aud


def _safe_prescribe_constant(coord: osim.Coordinate, val: float = 0.0) -> None:
    fn = osim.Constant(float(val))
    fn.thisown = False
    coord.setPrescribedFunction(fn)
    coord.setDefaultIsPrescribed(True)


def _safe_prescribe_spline(coord: osim.Coordinate, ts: np.ndarray, ys: np.ndarray) -> None:
    ts = np.asarray(ts, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if ts.size < 11:
        t_dense = np.linspace(float(ts[0]), float(ts[-1]), 25)
        y_dense = np.interp(t_dense, ts, ys)
        ts, ys = t_dense, y_dense
    fn = make_spline(ts, ys)
    fn.thisown = False
    coord.setPrescribedFunction(fn)
    coord.setDefaultIsPrescribed(True)


def _init_lightweight_aud_model(
    prescribed_splines: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    aud_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[osim.Model, osim.State, osim.ModelComponent, osim.Body]:
    """Minimal 2-body (torso + skull) OpenSim rig isolating BinauralAuditorySensor DSP."""
    ensure_libraries_loaded()
    model = osim.Model()
    model.setName("SkullAuditoryRig")
    torso = osim.Body("torso", 30.0, osim.Vec3(0), osim.Inertia(1.0))
    skull = osim.Body("skull", 4.5, osim.Vec3(0), osim.Inertia(0.02))
    torso.thisown = False
    skull.thisown = False
    model.addBody(torso)
    model.addBody(skull)

    st_j = osim.SpatialTransform()
    arr_y = osim.ArrayStr(); arr_y.append("gndyaw")
    st_j.upd_rotation1().setCoordinateNames(arr_y)
    st_j.upd_rotation1().setAxis(osim.Vec3(0, 1, 0))
    st_j.upd_rotation1().set_function(osim.LinearFunction())
    st_j.upd_rotation2().setAxis(osim.Vec3(0, 0, 1))
    st_j.upd_rotation3().setAxis(osim.Vec3(1, 0, 0))

    arr_tx = osim.ArrayStr(); arr_tx.append("spine_tx")
    st_j.upd_translation1().setCoordinateNames(arr_tx)
    st_j.upd_translation1().setAxis(osim.Vec3(1, 0, 0))
    st_j.upd_translation1().set_function(osim.LinearFunction())
    st_j.upd_translation2().setAxis(osim.Vec3(0, 1, 0))
    st_j.upd_translation3().setAxis(osim.Vec3(0, 0, 1))

    j_gnd = osim.CustomJoint("gnd_torso", model.getGround(), osim.Vec3(0), osim.Vec3(0), torso, osim.Vec3(0), osim.Vec3(0), st_j)
    j_neck = osim.WeldJoint("torso_skull", torso, osim.Vec3(-0.0327, 0.4848, 0), osim.Vec3(0), skull, osim.Vec3(0), osim.Vec3(0))
    j_gnd.thisown = False
    j_neck.thisown = False
    model.addJoint(j_gnd)
    model.addJoint(j_neck)

    aud = _make_auditory_sensor(aud_overrides)
    aud.thisown = False
    model.addComponent(aud)

    for cname in ("gndyaw", "spine_tx"):
        c = model.updCoordinateSet().get(cname)
        if prescribed_splines and cname in prescribed_splines:
            _safe_prescribe_spline(c, *prescribed_splines[cname])
        else:
            _safe_prescribe_constant(c, 0.0)

    state = model.initSystem()
    model.realizeVelocity(state)
    return model, state, aud, skull


def _init_closed_loop_aud_model(
    prescribed_splines: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    lock_neck: bool = True,
    hn_overrides: Optional[Dict[str, Any]] = None,
    fix_overrides: Optional[Dict[str, Any]] = None,
    aud_overrides: Optional[Dict[str, Any]] = None,
    attach_sensor: bool = True,
) -> Tuple[osim.Model, osim.State, osim.Controller, Optional[osim.Controller], Optional[osim.ModelComponent]]:
    ensure_libraries_loaded()
    model = osim.Model(KUO20_V2_PATH)

    aud: Optional[osim.ModelComponent] = None
    if attach_sensor:
        aud = _make_auditory_sensor(aud_overrides)
        aud.thisown = False
        model.addComponent(aud)

    hn_ctrl = osim.Controller.safeDownCast(model.updControllerSet().get("VCR_CCR_Controller"))
    fix_ctrl: Optional[osim.Controller] = None
    for i in range(model.updControllerSet().getSize()):
        c = model.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            fix_ctrl = c
            break

    if fix_overrides and fix_ctrl is not None:
        for k, v in fix_overrides.items():
            _set_prop(fix_ctrl, k, v)
    if hn_overrides:
        for k, v in hn_overrides.items():
            _set_prop(hn_ctrl, k, v)

    cs = model.updCoordinateSet()
    skip = set(TRUNK_COORDS) | set(EYE_COORDS)
    neck_to_lock: List[str] = []
    for ci in range(cs.getSize()):
        c = cs.get(ci)
        cname = c.getName()
        c.set_locked(False)
        c.setDefaultValue(0.0)
        c.setDefaultSpeedValue(0.0)
        c.setDefaultLocked(False)
        c.setDefaultIsPrescribed(False)
        if cname in TRUNK_COORDS:
            if prescribed_splines and cname in prescribed_splines:
                _safe_prescribe_spline(c, *prescribed_splines[cname])
            else:
                _safe_prescribe_constant(c, 0.0)
        elif lock_neck and (cname not in skip):
            neck_to_lock.append(cname)

    state = model.initSystem()
    if lock_neck:
        for cname in neck_to_lock:
            c = model.updCoordinateSet().get(cname)
            if not c.isDependent(state):
                c.setLocked(state, True)
    model.realizeDynamics(state)
    return model, state, hn_ctrl, fix_ctrl, aud


def _run_aud(aud_overrides: Dict[str, Any], t_end: float = 0.16, splines=None) -> Dict[str, Any]:
    """Run lightweight sensor simulation and extract outputs before Model teardown."""
    model, state, aud, _ = _init_lightweight_aud_model(prescribed_splines=splines, aud_overrides=aud_overrides)
    mgr = make_manager(model, state, acc=1e-4)
    state = mgr.integrate(t_end)
    model.realizeVelocity(state)
    return {
        "dir_head": read_out_vec3(aud, "auditory_dir_head", state),
        "anchor_world": read_out_vec3(aud, "auditory_anchor_world", state),
        "certainty": read_out_double(aud, "auditory_certainty", state),
        "itd_sec": read_out_double(aud, "auditory_itd_sec", state),
        "ild_db": read_out_double(aud, "auditory_ild_db", state),
        "committed_chunks": read_out_double(aud, "auditory_committed_chunks", state),
        "ihc_vs": read_out_double(aud, "auditory_ihc_vector_strength", state),
        "cochlea_db": read_out_double(aud, "auditory_cochlea_out_db", state),
        "ear_freq_L_hz": read_out_double(aud, "auditory_ear_freq_L_hz", state),
        "comb_contrast_db": read_out_double(aud, "auditory_comb_contrast_db", state),
        "bm_probe_L": read_out_double(aud, "auditory_bm_probe_L", state),
        "ear_rms_L": read_out_double(aud, "auditory_ear_rms_L", state),
        "ear_rms_R": read_out_double(aud, "auditory_ear_rms_R", state),
    }


# ---------------------------------------------------------------------------
# B46: Zero-RPY Audit, Due-Left/Right ITD & ILD, +2.92 Hz Doppler, Near-Field & Torso Comb
# ---------------------------------------------------------------------------
def test_B46_acoustics_and_zero_rpy() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B46",
        layer="auditory",
        title="Zero-RPY Audit, Due-Left/Right ITD & ILD, +2.92 Hz Doppler, Near-Field ILD & Torso Comb",
        scenario="Source audit + due-left/right broadband + 1.0 m/s forward 1 kHz Doppler + 0.25m/3m ILD + torso reflection",
    )
    try:
        # 1. Strict Zero-RPY audit across auditory_plugin/
        pat = re.compile(r"\b(roll|pitch|yaw|azimuth|elevation)\b|_(roll|pitch|yaw|azimuth|elevation)", re.IGNORECASE)
        rpy_hits: List[str] = []
        for path in sorted(glob.glob(os.path.join(AUD_PLUGIN_DIR, "*.*"))):
            if path.endswith((".h", ".cpp")):
                txt = open(path, encoding="utf-8").read()
                for m in pat.finditer(txt):
                    rpy_hits.append(f"{os.path.basename(path)}:{m.group(0)}")
        rep.add(
            "B46.1_zero_rpy_auditory_plugin_audit",
            "0 RPY/Euler/az/el tokens across auditory_plugin/*.{h,cpp}",
            f"hits={len(rpy_hits)} {rpy_hits[:4]}",
            len(rpy_hits) == 0,
        )

        # 2. Due-left (0,0,-1) vs due-right (0,0,+1) ITD & ILD polarity in anechoic field
        out_L = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (-0.0327, 0.4848, -2.0),
            "speaker0_gain": 0.6,
            "speaker0_signal_mode": 0,
        }, t_end=0.14)
        itd_L, ild_L = out_L["itd_sec"], out_L["ild_db"]

        out_R = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (-0.0327, 0.4848, +2.0),
            "speaker0_gain": 0.6,
            "speaker0_signal_mode": 0,
        }, t_end=0.14)
        itd_R, ild_R = out_R["itd_sec"], out_R["ild_db"]

        rep.add(
            "B46.2_due_left_right_itd_ild_polarity",
            "Due-left ITD>+500us & ILD>+10dB; due-right ITD<-500us & ILD<-10dB",
            f"L=(itd={1e6*itd_L:+.0f}us, ild={ild_L:+.1f}dB), R=(itd={1e6*itd_R:+.0f}us, ild={ild_R:+.1f}dB)",
            (itd_L > 500e-6) and (ild_L > 10.0) and (itd_R < -500e-6) and (ild_R < -10.0),
        )

        # 3. Sample-interpolated Doppler shift: 1000 Hz tone, head advancing at v=+1.0 m/s (+2.92 Hz)
        out_stat = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (15.0, 0.4848, 0.0),
            "speaker0_gain": 0.5,
            "speaker0_signal_mode": 1,
            "speaker0_freq_hz": 1000.0,
        }, t_end=0.20)
        f_stat = out_stat["ear_freq_L_hz"]

        ts_dop = np.linspace(0.0, 0.40, 25)
        out_mov = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (15.0, 0.4848, 0.0),
            "speaker0_gain": 0.5,
            "speaker0_signal_mode": 1,
            "speaker0_freq_hz": 1000.0,
        }, t_end=0.20, splines={"spine_tx": (ts_dop, ts_dop)})
        f_mov = out_mov["ear_freq_L_hz"]
        df = f_mov - f_stat

        rep.add(
            "B46.3_sample_interpolated_doppler_1000hz_1mps",
            "df = f_mov - f_stat in [+2.45, +3.40] Hz (exact +2.92 Hz)",
            f"f_stat={f_stat:.3f} Hz, f_mov={f_mov:.3f} Hz, df={df:+.3f} Hz",
            2.45 <= df <= 3.40,
        )

        # 4. Near-field 1/r DVF: 0.25 m due-left yields >4 dB extra ILD vs 3.0 m far-field
        ild_nf = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (-0.0327, 0.4848, -0.25),
            "speaker0_gain": 0.4,
            "speaker0_signal_mode": 0,
        }, t_end=0.14)["ild_db"]

        ild_ff = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (-0.0327, 0.4848, -3.0),
            "speaker0_gain": 0.8,
            "speaker0_signal_mode": 0,
        }, t_end=0.14)["ild_db"]

        rep.add(
            "B46.4_near_field_dvf_ild_boost",
            "ILD(0.25m) - ILD(3.0m) > +4.0 dB",
            f"ILD_0.25m={ild_nf:+.2f} dB vs ILD_3.0m={ild_ff:+.2f} dB (delta={ild_nf - ild_ff:+.2f} dB)",
            (ild_nf - ild_ff) > 4.0,
        )

        # 5. Torso ellipsoid reflection comb filter
        c_on = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": True,
            "speaker0_pos_world": (1.5, 0.90, 0.0),
            "speaker0_gain": 0.5,
            "speaker0_signal_mode": 0,
        }, t_end=0.14)["comb_contrast_db"]

        c_off = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (1.5, 0.90, 0.0),
            "speaker0_gain": 0.5,
            "speaker0_signal_mode": 0,
        }, t_end=0.14)["comb_contrast_db"]

        rep.add(
            "B46.5_torso_ellipsoid_comb_reflection",
            "Torso reflection alters 250-1500 Hz comb contrast (|diff| > 0.5 dB)",
            f"comb_on={c_on:.2f} dB vs comb_off={c_off:.2f} dB (diff={c_on - c_off:+.2f} dB)",
            abs(c_on - c_off) > 0.5,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


# ---------------------------------------------------------------------------
# B47: 64-ch CARFAC v2 Chunk Continuity (<1e-12), IHC Phase-Locking, OHC Compression & Lesions
# ---------------------------------------------------------------------------
def test_B47_carfac_cochlea_and_lesions() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B47",
        layer="auditory",
        title="CARFAC v2 Chunk Continuity, IHC Phase-Locking, OHC Compression & Ear Lesions",
        scenario="500 Hz periodic chunk continuity, 500 vs 4000 Hz VS, 30 dB OHC slope, unilateral deafness",
    )
    try:
        # 1. Chunk-boundary continuity (< 1e-12 at exact 2.0 ms = 1 cycle @ 500 Hz steady state)
        model, state, aud, _ = _init_lightweight_aud_model(aud_overrides={
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (2.0, 0.4848, 0.0),
            "speaker0_gain": 0.25,
            "speaker0_signal_mode": 1,
            "speaker0_freq_hz": 500.0,
        })
        mgr = make_manager(model, state, acc=1e-4)
        state = mgr.integrate(0.5005)
        probes: List[float] = []
        for k in range(1, 21):
            state = mgr.integrate(0.5005 + 0.002 * k)
            model.realizeVelocity(state)
            probes.append(read_out_double(aud, "auditory_bm_probe_L", state))
        max_chunk_jump = float(np.max(np.abs(np.diff(probes))))
        rep.add(
            "B47.1_carfac_chunk_continuity",
            "500 Hz steady-state chunk boundary max |delta| < 1e-12",
            f"max_jump={max_chunk_jump:.3e}",
            max_chunk_jump < 1e-12,
        )

        # 2. IHC phase-locking (500 Hz high VS vs 4000 Hz low VS)
        vs_500 = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (2.0, 0.4848, 0.0),
            "speaker0_gain": 0.25,
            "speaker0_signal_mode": 1,
            "speaker0_freq_hz": 500.0,
        }, t_end=0.14)["ihc_vs"]

        vs_4k = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "speaker0_pos_world": (2.0, 0.4848, 0.0),
            "speaker0_gain": 0.25,
            "speaker0_signal_mode": 1,
            "speaker0_freq_hz": 4000.0,
        }, t_end=0.14)["ihc_vs"]

        rep.add(
            "B47.2_ihc_phase_locking_500_vs_4000hz",
            "VS(500 Hz) > 0.55 and VS(4000 Hz) < 0.15",
            f"VS(500Hz)={vs_500:.3f}, VS(4000Hz)={vs_4k:.3f}",
            (vs_500 > 0.55) and (vs_4k < 0.15),
        )

        # 3. OHC active compression (intact < 0.65 dB/dB vs OHC ablation > 0.85 dB/dB over 30 dB input step)
        slopes: Dict[str, float] = {}
        in_delta_db = 20.0 * math.log10(0.32 / 0.01)  # 30.10 dB
        for tag, ohc_val in [("intact", 1.0), ("lesion", 0.0)]:
            out_dbs: List[float] = []
            for g in (0.01, 0.32):
                out_dbs.append(_run_aud({
                    "enable_room_reverb": False,
                    "enable_torso_reflection": False,
                    "ohc_health_L": ohc_val,
                    "ohc_health_R": ohc_val,
                    "speaker0_pos_world": (2.0, 0.4848, 0.0),
                    "speaker0_gain": g,
                    "speaker0_signal_mode": 1,
                    "speaker0_freq_hz": 1000.0,
                }, t_end=0.14)["cochlea_db"])
            slopes[tag] = (out_dbs[1] - out_dbs[0]) / in_delta_db

        rep.add(
            "B47.3_ohc_compression_vs_passive_ablation",
            "OHC intact slope < 0.65 dB/dB vs OHC lesion > 0.85 dB/dB",
            f"slope_intact={slopes['intact']:.3f} dB/dB, slope_lesion={slopes['lesion']:.3f} dB/dB",
            (slopes["intact"] < 0.65) and (slopes["lesion"] > 0.85),
        )

        # 4. Unilateral ear lesion (right_ear_gain = 0.0 -> strong left ILD & leftward bias)
        out_uni = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "right_ear_gain": 0.0,
            "speaker0_pos_world": (2.0, 0.4848, +1.0),  # physically right, deaf right ear
            "speaker0_gain": 0.5,
            "speaker0_signal_mode": 0,
        }, t_end=0.16)
        ild_uni = out_uni["ild_db"]
        dir_uni = out_uni["dir_head"]
        rep.add(
            "B47.4_unilateral_ear_lesion_left_bias",
            "right_ear_gain=0 -> ILD > +25 dB and dir_H[2] < -0.45",
            f"ILD={ild_uni:+.1f} dB, dir_H=({dir_uni[0]:+.2f}, {dir_uni[1]:+.2f}, {dir_uni[2]:+.2f})",
            (ild_uni > 25.0) and (dir_uni[2] < -0.45),
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


# ---------------------------------------------------------------------------
# B48: Precedence Effect & HUTUBS Matched vs BEM Simulated vs Cross-Subject
# ---------------------------------------------------------------------------
def test_B48_precedence_and_hutubs_banks() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B48",
        layer="auditory",
        title="Precedence Effect (+30/-30 @ +5ms) & HUTUBS Matched vs. BEM vs. Cross-Subject",
        scenario="Lead-lag broadband click pairs + 4 off-horizontal directions across pp1_meas / pp1_sim / pp2_meas",
    )
    try:
        # 1. Law of the First Wavefront (Precedence Effect)
        cx = 2.0 * math.cos(math.radians(30.0))
        sz = 2.0 * math.sin(math.radians(30.0))
        y0 = 0.4848

        dL = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "num_speakers": 2,
            "speaker0_pos_world": (cx, y0, -sz), "speaker0_gain": 0.9, "speaker0_onset_s": 0.020, "speaker0_duration_s": 0.0025, "speaker0_signal_mode": 2,
            "speaker1_pos_world": (cx, y0, +sz), "speaker1_gain": 0.9, "speaker1_onset_s": 0.025, "speaker1_duration_s": 0.0025, "speaker1_signal_mode": 2,
        }, t_end=0.050)["dir_head"]

        dR = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "num_speakers": 2,
            "speaker0_pos_world": (cx, y0, -sz), "speaker0_gain": 0.9, "speaker0_onset_s": 0.025, "speaker0_duration_s": 0.0025, "speaker0_signal_mode": 2,
            "speaker1_pos_world": (cx, y0, +sz), "speaker1_gain": 0.9, "speaker1_onset_s": 0.020, "speaker1_duration_s": 0.0025, "speaker1_signal_mode": 2,
        }, t_end=0.050)["dir_head"]

        rep.add(
            "B48.1_precedence_effect_5ms_click_pair",
            "Left-lead dir_H[2] < -0.18 vs Right-lead dir_H[2] > +0.18",
            f"L_lead z={dL[2]:+.3f}, R_lead z={dR[2]:+.3f}",
            (dL[2] < -0.18) and (dR[2] > +0.18),
        )

        # 2. HUTUBS Matched vs BEM Simulated vs Cross-Subject HRTF localization (5 directions incl. frontal cone-of-confusion)
        probes = [
            np.array([1.0, 0.0, 0.0]),
            np.array([1.2, +0.8, -0.7]),
            np.array([-1.2, +0.6, -0.6]),
            np.array([1.1, -0.4, +0.9]),
            np.array([-1.0, +0.9, +0.6]),
        ]
        bank_errs: Dict[str, float] = {}
        for label, dec_path in [
            ("matched_pp1_meas", HRTF_PP1_MEAS),
            ("bem_pp1_sim", HRTF_PP1_SIM),
            ("cross_pp2_meas", HRTF_PP2_MEAS),
        ]:
            errs: List[float] = []
            for p_rel in probes:
                u_true = p_rel / np.linalg.norm(p_rel)
                p_w = np.array([-0.0327, 0.4848, 0.0]) + 2.0 * u_true
                d_est = _run_aud({
                    "enable_room_reverb": False,
                    "enable_torso_reflection": False,
                    "hrtf_bank_path": HRTF_PP1_MEAS,
                    "decoder_hrtf_bank_path": dec_path,
                    "speaker0_pos_world": tuple(p_w.tolist()),
                    "speaker0_gain": 0.6,
                    "speaker0_signal_mode": 0,
                }, t_end=0.22)["dir_head"]
                d_est = d_est / max(float(np.linalg.norm(d_est)), 1e-12)
                ang_err = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u_true, d_est))))))
                errs.append(ang_err)
            bank_errs[label] = float(np.mean(errs))

        rep.add(
            "B48.2_hutubs_matched_vs_bem_vs_cross_subject",
            "Matched err < 18 deg and <= Cross-Subject + 0.5 deg",
            f"matched={bank_errs['matched_pp1_meas']:.1f} deg, bem={bank_errs['bem_pp1_sim']:.1f} deg, cross={bank_errs['cross_pp2_meas']:.1f} deg",
            (bank_errs["matched_pp1_meas"] < 18.0) and (bank_errs["matched_pp1_meas"] <= bank_errs["cross_pp2_meas"] + 0.5),
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


# ---------------------------------------------------------------------------
# B49: Rollback Safety, Wallach Disambiguation & 1 vs. 6 Speaker Certainty
# ---------------------------------------------------------------------------
def test_B49_rollback_wallach_and_certainty() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B49",
        layer="auditory",
        title="Simbody Rollback Safety, Wallach Passive-Motion Disambiguation & Multi-Speaker Certainty",
        scenario="State checkpoint rollback exactness, dcn=0 front/rear sweep, 1 vs. 6 speakers",
    )
    try:
        # 1. Exact Simbody rollback safety (integrate to 0.1005 -> checkpoint -> 0.2005 -> restore -> 0.2005)
        model_rb, state_rb, aud_rb, _ = _init_lightweight_aud_model(aud_overrides={
            "enable_room_reverb": True,
            "speaker0_pos_world": (1.8, 0.4848, -1.2),
            "speaker0_gain": 0.5,
            "speaker0_signal_mode": 3,
        })
        mgr1 = make_manager(model_rb, state_rb, acc=1e-4)
        state_mid = mgr1.integrate(0.1005)
        ckpt_state = osim.State(state_mid)
        state_end1 = mgr1.integrate(0.2005)
        model_rb.realizeVelocity(state_end1)
        ch1 = read_out_double(aud_rb, "auditory_committed_chunks", state_end1)
        dir1 = read_out_vec3(aud_rb, "auditory_dir_head", state_end1)
        cert1 = read_out_double(aud_rb, "auditory_certainty", state_end1)

        mgr2 = osim.Manager(model_rb)
        mgr2.setWriteToStorage(False)
        mgr2.setPerformAnalyses(False)
        mgr2.setIntegratorMethod(5)
        mgr2.setIntegratorAccuracy(1e-4)
        mgr2.setIntegratorMaximumStepSize(0.001)
        mgr2.initialize(ckpt_state)
        state_end2 = mgr2.integrate(0.2005)
        model_rb.realizeVelocity(state_end2)
        ch2 = read_out_double(aud_rb, "auditory_committed_chunks", state_end2)
        dir2 = read_out_vec3(aud_rb, "auditory_dir_head", state_end2)
        cert2 = read_out_double(aud_rb, "auditory_certainty", state_end2)

        rb_diff = abs(ch1 - ch2) + float(np.max(np.abs(dir1 - dir2))) + abs(cert1 - cert2)
        rep.add(
            "B49.1_simbody_state_rollback_determinism",
            "0.0 exact diff on chunks/dir/certainty after rollback",
            f"ch1={ch1:.0f}, ch2={ch2:.0f}, max_diff={rb_diff:.3e}",
            (ch1 == 100.0) and (rb_diff == 0.0),
        )

        # 2. Wallach passive-motion front/back disambiguation with ZERO pinna spectral cues (dcn=0)
        ts_w = np.linspace(0.0, 0.50, 25)
        ys_w = np.linspace(0.0, math.radians(40.0), 25)  # +80 deg/s rotation around +Y
        anch_res: Dict[str, np.ndarray] = {}
        for tag, x_spk in [("front", +2.0), ("rear", -2.0)]:
            anch_res[tag] = _run_aud({
                "enable_room_reverb": False,
                "enable_torso_reflection": False,
                "dcn_spectral_weight": 0.0,
                "use_wallach_advection": True,
                "speaker0_pos_world": (x_spk, 0.4848, 0.0),
                "speaker0_gain": 0.6,
                "speaker0_signal_mode": 0,
            }, t_end=0.45, splines={"gndyaw": (ts_w, ys_w)})["anchor_world"]

        rep.add(
            "B49.2_wallach_passive_rotation_front_back_split",
            "Front anchor_W[0] > +0.55 vs Rear anchor_W[0] < -0.55 with dcn=0",
            f"front_X={anch_res['front'][0]:+.3f}, rear_X={anch_res['rear'][0]:+.3f}",
            (anch_res["front"][0] > 0.55) and (anch_res["rear"][0] < -0.55),
        )

        # 3. Multi-speaker certainty: 1 directional speaker vs 6 diffuse surrounding speakers
        cert_1 = _run_aud({
            "enable_room_reverb": False,
            "num_speakers": 1,
            "speaker0_pos_world": (2.0, 0.4848, -1.0), "speaker0_gain": 0.6, "speaker0_signal_mode": 0,
        }, t_end=0.20)["certainty"]

        ang6 = [math.radians(60.0 * k) for k in range(6)]
        cert_6 = _run_aud({
            "enable_room_reverb": False,
            "num_speakers": 6,
            "speaker0_pos_world": (-0.0327 + 2.0 * math.cos(ang6[0]), 0.4848, 2.0 * math.sin(ang6[0])), "speaker0_gain": 0.5, "speaker0_signal_mode": 0,
            "speaker1_pos_world": (-0.0327 + 2.0 * math.cos(ang6[1]), 0.4848, 2.0 * math.sin(ang6[1])), "speaker1_gain": 0.5, "speaker1_signal_mode": 0,
            "speaker2_pos_world": (-0.0327 + 2.0 * math.cos(ang6[2]), 0.4848, 2.0 * math.sin(ang6[2])), "speaker2_gain": 0.5, "speaker2_signal_mode": 0,
            "speaker3_pos_world": (-0.0327 + 2.0 * math.cos(ang6[3]), 0.4848, 2.0 * math.sin(ang6[3])), "speaker3_gain": 0.5, "speaker3_signal_mode": 0,
            "speaker4_pos_world": (-0.0327 + 2.0 * math.cos(ang6[4]), 0.4848, 2.0 * math.sin(ang6[4])), "speaker4_gain": 0.5, "speaker4_signal_mode": 0,
            "speaker5_pos_world": (-0.0327 + 2.0 * math.cos(ang6[5]), 0.4848, 2.0 * math.sin(ang6[5])), "speaker5_gain": 0.5, "speaker5_signal_mode": 0,
        }, t_end=0.20)["certainty"]

        rep.add(
            "B49.3_single_vs_six_speaker_certainty",
            "cert(1 speaker) > 0.65 and cert(6 speakers) < 0.42",
            f"cert_1={cert_1:.3f} vs cert_6={cert_6:.3f}",
            (cert_1 > 0.65) and (cert_6 < 0.42),
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


# ---------------------------------------------------------------------------
# B50: Closed-Loop Kuo20DOF_v2 Pathway-1 Anchor, 0.0 ULP Parity, Conflict, Audiogyral & Speed
# ---------------------------------------------------------------------------
def test_B50_closed_loop_anchor_and_speed() -> BlockReport:
    t0 = time.perf_counter()
    rep = BlockReport(
        block_id="B50",
        layer="auditory",
        title="Closed-Loop Kuo20DOF_v2 Pathway-1 Anchor, 0.0 ULP Parity, Conflict, Audiogyral & Speed",
        scenario="5x4x10m reverberant dark-room slow ramp, enable=false 0 ULP, moving-speaker conflict, audiogyral, speed",
    )
    try:
        # 1. Exact 0.0 ULP parity when enable_auditory_fusion = False
        ulp_res: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for tag, spk_g in [("silent", 0.0), ("loud", 0.8)]:
            model, state, hn_ctrl, _, _ = _init_closed_loop_aud_model(
                lock_neck=False,
                hn_overrides={"enable_auditory_fusion": False, "enable_visual_fusion": False},
                fix_overrides={"eyes_open": False},
                aud_overrides={"speaker0_pos_world": (2.0, 0.4848, -1.8), "speaker0_gain": spk_g},
            )
            mgr = make_manager(model, state, acc=1e-4)
            state = mgr.integrate(0.25)
            model.realizeDynamics(state)
            mah = read_out_vec3(hn_ctrl, "mahony_rotvec", state)
            cs_u = model.getCoordinateSet()
            skip = set(TRUNK_COORDS) | set(EYE_COORDS)
            qs = np.array([cs_u.get(ci).getValue(state) for ci in range(cs_u.getSize()) if cs_u.get(ci).getName() not in skip], dtype=float)
            ulp_res[tag] = (mah, qs)
        ulp_diff = float(np.max(np.abs(ulp_res["silent"][0] - ulp_res["loud"][0]))) + float(np.max(np.abs(ulp_res["silent"][1] - ulp_res["loud"][1])))
        rep.add(
            "B50.1_zero_ulp_parity_when_disabled",
            "enable_auditory_fusion=False gives exact 0.0 difference across silent vs loud speaker",
            f"max_diff={ulp_diff:.3e}",
            ulp_diff == 0.0,
        )

        # 2. Dark-room 5x4x10m reverberant orientation anchor reduces drift under slow horizontal turn
        ts_slow = np.linspace(0.0, 4.0, 2001)
        y_slow = smooth_step_ramp(ts_slow, 0.15, 1.30, math.radians(15.0))
        mah_err_deg: Dict[str, float] = {}
        for tag, af_flag in [("AUD_ON", True), ("DARK_SILENT", False)]:
            model, state, hn_ctrl, _, _ = _init_closed_loop_aud_model(
                prescribed_splines={"gndyaw": (ts_slow, y_slow)},
                lock_neck=True,
                fix_overrides={"eyes_open": False},
                hn_overrides={
                    "enable_visual_fusion": False,
                    "enable_auditory_fusion": af_flag,
                    "w_prop_mahony": 0.0,
                    "Kp_mahony": 0.65,
                    "vs_leak_rate": 0.35,
                    "w_auditory_mahony": 0.80,
                },
                aud_overrides={
                    "room_dimensions_m": (5.0, 4.0, 10.0),
                    "room_rt60_s": 0.45,
                    "enable_room_reverb": True,
                    "speaker0_pos_world": (2.0, 0.4848, -1.5),
                    "speaker0_gain": 0.6,
                    "speaker0_signal_mode": 0,
                },
            )
            skull = model.getBodySet().get("skull")
            R_sk0 = skull.getTransformInGround(state).R()
            mgr = make_manager(model, state, acc=1e-4)
            state = mgr.integrate(4.0)
            model.realizeDynamics(state)
            _, _, true_y = extract_skull_zxy_deg(skull, state, R_sk0)
            _, _, mah_y = read_mahony_pry_deg(model, state)
            mah_err_deg[tag] = abs(mah_y - true_y)

        rep.add(
            "B50.2_dark_room_anchor_drift_reduction",
            "Auditory anchor drift < 0.60 * dark silent drift (with dark err > 2.0 deg)",
            f"err_AUD={mah_err_deg['AUD_ON']:.2f} deg vs err_SILENT={mah_err_deg['DARK_SILENT']:.2f} deg",
            (mah_err_deg["AUD_ON"] < 0.60 * mah_err_deg["DARK_SILENT"]) and (mah_err_deg["DARK_SILENT"] > 2.0),
        )

        # 3a. Moving-speaker Bayesian conflict gate: anchor locks onto front (0..0.14s), then conflicting side speaker turns on
        model_cg, state_cg, hn_cg, _, _ = _init_closed_loop_aud_model(
            lock_neck=True,
            fix_overrides={"eyes_open": False},
            hn_overrides={
                "enable_visual_fusion": False,
                "enable_auditory_fusion": True,
                "auditory_conflict_sigma": 0.30,
            },
            aud_overrides={
                "enable_room_reverb": False,
                "num_speakers": 2,
                "speaker0_pos_world": (2.0, 0.4848, 0.0),   "speaker0_gain": 0.6, "speaker0_onset_s": 0.0,  "speaker0_duration_s": 0.14, "speaker0_signal_mode": 0,
                "speaker1_pos_world": (0.0, 0.4848, -2.0),  "speaker1_gain": 0.6, "speaker1_onset_s": 0.14, "speaker1_duration_s": -1.0, "speaker1_signal_mode": 0,
            },
        )
        mgr_cg = make_manager(model_cg, state_cg, acc=1e-4)
        state_aligned = mgr_cg.integrate(0.12)
        model_cg.realizeDynamics(state_aligned)
        w_aligned = read_out_double(hn_cg, "dbg_auditory_conflict_weight", state_aligned)

        state_conf = mgr_cg.integrate(0.40)
        model_cg.realizeDynamics(state_conf)
        w_conf = read_out_double(hn_cg, "dbg_auditory_conflict_weight", state_conf)

        # 3b. Audiogyral illusion shift via vestibular angular-velocity bias (with intact pinna cues)
        d_ag0 = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "dcn_spectral_weight": 1.0,
            "wallach_omega_bias_head": (0.0, 0.0, 0.0),
            "speaker0_pos_world": (2.0, 0.4848, 0.0), "speaker0_gain": 0.5, "speaker0_signal_mode": 0,
        }, t_end=0.25)["dir_head"]

        d_ag_pos = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "dcn_spectral_weight": 1.0,
            "wallach_omega_bias_head": (0.0, +1.35, 0.0),
            "speaker0_pos_world": (2.0, 0.4848, 0.0), "speaker0_gain": 0.5, "speaker0_signal_mode": 0,
        }, t_end=0.25)["dir_head"]

        d_ag_neg = _run_aud({
            "enable_room_reverb": False,
            "enable_torso_reflection": False,
            "dcn_spectral_weight": 1.0,
            "wallach_omega_bias_head": (0.0, -1.35, 0.0),
            "speaker0_pos_world": (2.0, 0.4848, 0.0), "speaker0_gain": 0.5, "speaker0_signal_mode": 0,
        }, t_end=0.25)["dir_head"]

        rep.add(
            "B50.3_conflict_gate_and_audiogyral_shift",
            "w_conf < 0.35 * w_aligned and symmetric audiogyral shift > 0.03",
            f"w_aligned={w_aligned:.3f}, w_conf={w_conf:.3f}, dz_pos={d_ag_pos[2] - d_ag0[2]:+.3f}, dz_neg={d_ag0[2] - d_ag_neg[2]:+.3f}",
            (w_aligned > 0.60) and (w_conf < 0.35 * w_aligned) and (d_ag_pos[2] - d_ag0[2] > 0.03) and (d_ag0[2] - d_ag_neg[2] > 0.03),
        )

        # 4. DSP real-time speed benchmark (< 0.15 s / sim-s on 2.0 s full reverberant 5x4x10m run)
        model_sp, state_sp, aud_sp, _ = _init_lightweight_aud_model(aud_overrides={
            "room_dimensions_m": (5.0, 4.0, 10.0),
            "enable_room_reverb": True,
            "enable_torso_reflection": True,
            "speaker0_pos_world": (1.8, 0.4848, -1.2),
            "speaker0_gain": 0.5,
            "speaker0_signal_mode": 3,
        })
        mgr_sp = make_manager(model_sp, state_sp, acc=1e-4)
        t_bench0 = time.perf_counter()
        state_sp = mgr_sp.integrate(2.0)
        wall_2s = time.perf_counter() - t_bench0
        sec_per_sim = wall_2s / 2.0
        rep.add(
            "B50.4_sensor_dsp_runtime_speed",
            "< 0.15 s / sim-s in full 5x4x10m reverberant room",
            f"{sec_per_sim:.4f} s / sim-s ({wall_2s:.3f} s for 2.0 sim-s)",
            sec_per_sim < 0.15,
        )
    except Exception as exc:
        rep.error = f"{type(exc).__name__}: {exc}"
    rep.wall_s = time.perf_counter() - t0
    return rep


LAYER12_TESTS: List[Callable[[], BlockReport]] = [
    test_B46_acoustics_and_zero_rpy,
    test_B47_carfac_cochlea_and_lesions,
    test_B48_precedence_and_hutubs_banks,
    test_B49_rollback_wallach_and_certainty,
    test_B50_closed_loop_anchor_and_speed,
]
