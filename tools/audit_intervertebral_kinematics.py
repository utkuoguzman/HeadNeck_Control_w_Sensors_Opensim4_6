"""Audit per-vertebra angles, sharing ratios, coupling, facet hits, and angular velocities
in HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim against cervical spine literature
(White & Panjabi 1990; Panjabi et al. 2001; Ishii et al. 2004; Swartz et al. 2005).

Visual input is strictly OFF. Runs on 1 core.
"""
import json
import math
import os
import sys
import numpy as np
import opensim as osim
from scipy.spatial.transform import Rotation as Rot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.run_kuo20dof_hyoid72_bode import (
    BASE_COORDS,
    EYE_COORDS,
    apply_cli_overrides_and_inspect,
    ensure_libraries_loaded,
    _mat33_np,
    _set_des_rot_deg_vol,
)
from scripts.optimize_5axis_bode_local import to_overrides

MODEL_PATH = os.path.join(ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim")
CHAMP_PATH = os.path.join(ROOT, "logs", "kuo20_v2p4_vol6_champion.json")

# Literature segmental ROM (one-sided / full F+E) from White & Panjabi (1990) & Panjabi et al. (2001)
LIT_ROM_DEG = {
    "C0_C1_pitch": (-10.0, 25.0),   # ~25 deg total (10-14 flex, 14-21 ext depending on sign)
    "C1_C2_yaw":   (-40.0, 40.0),   # ~35-45 deg each side (mean ~40 deg, ~50% of total yaw)
    "C2_C3_pitch": (-7.0,  8.0),    # ~10-15 deg total F+E
    "C3_C4_pitch": (-8.5,  8.5),    # ~15 deg total
    "C4_C5_pitch": (-10.0, 10.0),   # ~20 deg total (most mobile lower level)
    "C5_C6_pitch": (-10.0, 10.0),   # ~20 deg total
    "C6_C7_pitch": (-8.5,  8.5),    # ~17 deg total
    "C7_T1_pitch": (-5.0,  5.0),    # ~9 deg total
    "C2_C3_roll":  (-10.0, 10.0),   # ~10 deg each side
    "C3_C4_roll":  (-11.0, 11.0),   # ~11 deg each side
    "C4_C5_roll":  (-11.0, 11.0),   # ~11 deg each side
    "C5_C6_roll":  (-8.0,  8.0),    # ~8 deg each side
    "C6_C7_roll":  (-7.0,  7.0),    # ~7 deg each side
    "C7_T1_roll":  (-4.0,  4.0),    # ~4 deg each side
    "C2_C3_yaw":   (-3.0,  3.0),    # ~3-5 deg each side
    "C3_C4_yaw":   (-7.0,  7.0),    # ~7 deg each side
    "C4_C5_yaw":   (-7.0,  7.0),    # ~7 deg each side
    "C5_C6_yaw":   (-7.0,  7.0),    # ~7 deg each side
    "C6_C7_yaw":   (-6.0,  6.0),    # ~6 deg each side
    "C7_T1_yaw":   (-2.0,  2.0),    # ~2-3 deg each side
}


def run_case(name: str, waypoints, overrides, t_end: float = 2.4):
    model = osim.Model(MODEL_PATH)
    controller = None
    for i in range(model.getControllerSet().getSize()):
        c = model.updControllerSet().get(i)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif "HeadNeckNeuralController" in c.getConcreteClassName():
            controller = c
    apply_cli_overrides_and_inspect(controller, overrides)

    # Strict visual-off
    for prop in (
        "enable_gvs", "enable_auditory_fusion", "enable_visual_fusion",
        "enable_eye_afferents", "enable_eye_head_synergy", "enable_gaze_ray_priority",
    ):
        if controller.hasProperty(prop):
            osim.PropertyHelper.setValueBool(False, controller.updPropertyByName(prop))
    osim.PropertyHelper.setValueBool(True, controller.updPropertyByName("enable_task_controller"))
    osim.PropertyHelper.setValueDouble(0.65, controller.updPropertyByName("urgency"))
    _set_des_rot_deg_vol(controller, 0.0, 0.0, 0.0)

    cs = model.updCoordinateSet()
    for ec in EYE_COORDS:
        if cs.contains(ec):
            c = cs.get(ec)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)
    zf = osim.Constant(0.0)
    for bc in BASE_COORDS:
        c = cs.get(bc)
        c.set_locked(False)
        c.setDefaultIsPrescribed(True)
        c.setPrescribedFunction(zf)

    skip = BASE_COORDS | EYE_COORDS
    neck_coords = []
    for ci in range(cs.getSize()):
        c = cs.get(ci)
        if c.getName() not in skip:
            c.set_locked(False)
            c.setDefaultLocked(False)
            c.setDefaultIsPrescribed(False)
            neck_coords.append(c)

    state = model.initSystem()
    mus = model.updMuscles()
    for i in range(mus.getSize()):
        m = mus.get(i)
        if m.getName().startswith(("r_", "l_")):
            m.setAppliesForce(state, False)
            continue
        a0 = float(osim.PropertyHelper.getValueDouble(m.getPropertyByName("default_activation"))) if m.hasProperty("default_activation") else 0.03
        m.setActivation(state, a0)
    model.equilibrateMuscles(state)

    skull = model.getBodySet().get("skull")
    R0 = _mat33_np(skull.getTransformInGround(state).R())

    mgr = osim.Manager(model)
    mgr.setWriteToStorage(False)
    mgr.setPerformAnalyses(False)
    mgr.setIntegratorMethod(5)
    mgr.setIntegratorAccuracy(1e-3)
    mgr.setIntegratorMaximumStepSize(0.002)
    mgr.initialize(state)

    cnames = [c.getName() for c in neck_coords]
    q_hist = []
    u_hist = []
    xi_hist = []
    om_head = []
    ts = []
    last_wp = None
    for t_next in np.arange(0.02, t_end + 1e-9, 0.02):
        wp = waypoints[0][1]
        for tw, val in waypoints:
            if t_next >= tw:
                wp = val
        if wp != last_wp:
            _set_des_rot_deg_vol(controller, *wp)
            last_wp = wp
        state = mgr.integrate(float(t_next))
        model.realizeVelocity(state)
        R = _mat33_np(skull.getTransformInGround(state).R())
        xi = np.rad2deg(Rot.from_matrix(R @ R0.T).as_rotvec())
        om_g = skull.getVelocityInGround(state).get(0)
        om_n = math.degrees(math.sqrt(om_g.get(0)**2 + om_g.get(1)**2 + om_g.get(2)**2))
        ts.append(float(t_next))
        xi_hist.append(xi)
        om_head.append(om_n)
        q_hist.append([math.degrees(float(c.getValue(state))) for c in neck_coords])
        u_hist.append([math.degrees(float(c.getSpeedValue(state))) for c in neck_coords])

    Q = np.array(q_hist)
    U = np.array(u_hist)
    XI = np.array(xi_hist)
    ts = np.array(ts)

    print(f"\n================ {name} ================")
    print(f"Final skull 3D [R,Y,P] = [{XI[-1,0]:+6.2f}, {XI[-1,1]:+6.2f}, {XI[-1,2]:+6.2f}] deg | peak head |omega| = {max(om_head):.1f} deg/s")
    print(f"{'Coord':14s} | {'Final(deg)':>10s} | {'Peak|q|':>8s} | {'Peak|qd|':>9s} | {'FacetLim':>10s} | {'LitROM':>11s} | {'Flag'}")
    print("-" * 82)
    summary = {}
    for i, cn in enumerate(cnames):
        qf = float(Q[-1, i])
        qp = float(np.max(np.abs(Q[:, i])))
        up = float(np.max(np.abs(U[:, i])))
        flim = 38.0 if cn == "C1_C2_yaw" else (24.0 if cn == "C0_C1_pitch" else (7.5 if "pitch" in cn else (5.5 if "roll" in cn else 5.2)))
        l_lo, l_hi = LIT_ROM_DEG.get(cn, (-10, 10))
        q_min, q_max = float(np.min(Q[:, i])), float(np.max(Q[:, i]))
        flags = []
        if q_max > flim or q_min < (-9.5 if cn == "C0_C1_pitch" else -flim):
            flags.append("FACET_HIT")
        if q_max > l_hi * 1.05 or q_min < l_lo * 1.05:
            flags.append("EXCEEDS_LIT")
        if up > 250.0:
            flags.append("HIGH_VEL")
        print(f"{cn:14s} | {qf:+10.2f} | {qp:8.2f} | {up:9.1f} | {flim:10.1f} | [{l_lo:+.0f},{l_hi:+.0f}] | {','.join(flags) or 'OK'}")
        summary[cn] = {"final": round(qf, 2), "peak_q": round(qp, 2), "peak_qd": round(up, 1)}

    # Sharing sums at final steady state
    p_sub = sum(summary[f"C{k}_C{k+1}_pitch"]["final"] for k in range(2, 7)) + summary["C7_T1_pitch"]["final"]
    p_c01 = summary["C0_C1_pitch"]["final"]
    r_sub = sum(summary[f"C{k}_C{k+1}_roll"]["final"] for k in range(2, 7)) + summary["C7_T1_roll"]["final"]
    y_sub = sum(summary[f"C{k}_C{k+1}_yaw"]["final"] for k in range(2, 7)) + summary["C7_T1_yaw"]["final"]
    y_c12 = summary["C1_C2_yaw"]["final"]
    print(f"  SUMS @ final: Pitch C0-C1={p_c01:+.2f} + C2-T1={p_sub:+.2f} (tot={p_c01+p_sub:+.2f}) | Roll C2-T1={r_sub:+.2f} | Yaw C1-C2={y_c12:+.2f} ({100*abs(y_c12)/max(abs(y_c12+y_sub),1e-3):.1f}%) + C2-T1={y_sub:+.2f}")
    return summary


def main():
    ensure_libraries_loaded()
    champ = json.load(open(CHAMP_PATH, encoding="utf-8"))
    overrides = to_overrides(champ["params"])

    run_case("Pure Pitch +20 deg", [(0.0, (0, 0, 0)), (0.2, (0, 0, 20))], overrides, t_end=2.0)
    run_case("Pure Roll +15 deg", [(0.0, (0, 0, 0)), (0.2, (15, 0, 0))], overrides, t_end=2.0)
    run_case("Pure Yaw +30 deg", [(0.0, (0, 0, 0)), (0.2, (0, 30, 0))], overrides, t_end=2.0)
    run_case("Combined 3D (+12,+30,+18) -> (-10,-26,-14)", [(0.0, (0, 0, 0)), (0.2, (12, 30, 18)), (2.4, (-10, -26, -14))], overrides, t_end=4.6)


if __name__ == "__main__":
    main()
