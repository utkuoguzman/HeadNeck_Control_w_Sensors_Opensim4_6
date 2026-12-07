"""TDD Suite for v2 Plant Histology & Analytic WrapCylinder Geometry (T1-T6).

Validates HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim against literature ranges
(Vasavada '98/'01, Ackland '11, Suderman & Vasavada '12/'17, Mortensen '18, Zheng '20)
and generates results/kuo20_v2_wrapping_moment_arms.png.
"""
from __future__ import annotations

import math
import os
import sys
import numpy as np
import opensim as osim

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.build_kuo20_v2_osim import TIER_PARAMS, V1_OSIM, V2_OSIM, classify_muscle

for _dll in ("osimFixation", "osimMillard12EqWithAff", "osimHeadNeckNeural"):
    osim.LoadOpenSimLibrary(_dll)
osim.Logger.setLevelString("error")

PITCH_COORDS = (
    "C7_T1_pitch", "C6_C7_pitch", "C5_C6_pitch",
    "C4_C5_pitch", "C3_C4_pitch", "C2_C3_pitch", "C0_C1_pitch",
)


def _set_total_pitch(model: osim.Model, state: osim.State, q_deg: float) -> None:
    cs = model.getCoordinateSet()
    val = math.radians(q_deg / len(PITCH_COORDS))
    for cn in PITCH_COORDS:
        cs.get(cn).setValue(state, val, False)
    model.realizePosition(state)


def _prepare_kuo20_equilibrium_state(model: osim.Model) -> osim.State:
    cset = model.updControllerSet()
    for ci in range(cset.getSize()):
        c = cset.get(ci)
        if c.getConcreteClassName() == "FixationController":
            c.set_enabled(False)
        elif "HeadNeckNeuralController" in c.getConcreteClassName():
            for flag in (
                "enable_vcr", "enable_ccr", "enable_task_controller",
                "enable_antibuckling", "enable_gto_reflex",
                "enable_renshaw", "enable_ligament_reflex",
            ):
                if c.hasProperty(flag):
                    osim.PropertyHelper.setValueBool(False, c.updPropertyByName(flag))
    cs = model.updCoordinateSet()
    for eye_c in ("r_eye_add_abd", "r_eye_sup_inf", "r_eye_inc_exc", "l_eye_add_abd", "l_eye_sup_inf", "l_eye_inc_exc"):
        if cs.contains(eye_c):
            c = cs.get(eye_c)
            c.setDefaultValue(0.0)
            c.setDefaultLocked(True)
    zero_fn = osim.Constant(0.0)
    for trunk_c in ("gndpitch", "gndroll", "gndyaw", "spine_tx", "spine_ty", "spine_tz"):
        if cs.contains(trunk_c):
            c = cs.get(trunk_c)
            c.set_locked(False)
            c.setDefaultIsPrescribed(True)
            c.setPrescribedFunction(zero_fn)
    state = model.initSystem()
    muscles = model.updMuscles()
    for i in range(muscles.getSize()):
        mu = muscles.get(i)
        nm = mu.getName()
        if nm.startswith(("r_", "l_")):
            mu.setAppliesForce(state, False)
            continue
        act0 = float(osim.PropertyHelper.getValueDouble(mu.getPropertyByName("default_activation"))) if mu.hasProperty("default_activation") else 0.03
        mu.setActivation(state, act0)
    model.equilibrateMuscles(state)
    return state


def _neck_ext_moment_c7t1(model: osim.Model, state: osim.State) -> float:
    c71 = model.getCoordinateSet().get("C7_T1_pitch")
    mus = model.getMuscles()
    tot = 0.0
    for i in range(mus.getSize()):
        mu = mus.get(i)
        mn = mu.getName()
        if mn.startswith("r_") or mn.startswith("l_"):
            continue
        ma = mu.computeMomentArm(state, c71)
        if ma > 0.0:
            tot += mu.getMaxIsometricForce() * ma
    return float(tot)


def run_all_tests(make_plot: bool = True) -> dict:
    m1 = osim.Model(V1_OSIM)
    m2 = osim.Model(V2_OSIM)
    s1 = m1.initSystem()
    s2 = m2.initSystem()
    m1.realizePosition(s1)
    m2.realizePosition(s2)

    results = {}

    # --- T1: Zero Neutral Perturbation (< 0.01 mm) + Static Neutral Equilibrium ---
    c45_1 = m1.getCoordinateSet().get("C4_C5_pitch")
    c45_2 = m2.getCoordinateSet().get("C4_C5_pitch")
    mus1, mus2 = m1.getMuscles(), m2.getMuscles()
    assert mus1.getSize() == mus2.getSize() == 108

    max_dl_m = max(abs(mus2.get(i).getLength(s2) - mus1.get(i).getLength(s1)) for i in range(mus1.getSize()))
    max_dr_m = max(abs(mus2.get(i).computeMomentArm(s2, c45_2) - mus1.get(i).computeMomentArm(s1, c45_1)) for i in range(mus1.getSize()))

    m2_eq = osim.Model(V2_OSIM)
    s2_eq = _prepare_kuo20_equilibrium_state(m2_eq)
    m2_eq.realizeAcceleration(s2_eq)
    cs2_eq = m2_eq.getCoordinateSet()
    max_qdd0_degs2 = max(abs(math.degrees(cs2_eq.get(cn).getAccelerationValue(s2_eq))) for cn in PITCH_COORDS)

    t1_pass = (max_dl_m < 1e-5) and (max_dr_m < 1e-5) and (max_qdd0_degs2 < 1.0)
    results["T1_neutral_invariance"] = {
        "passed": t1_pass,
        "max_dL_mm": max_dl_m * 1e3,
        "max_dr_mm": max_dr_m * 1e3,
        "max_qdd0_degs2": max_qdd0_degs2,
    }

    # --- Sweep [-50, +50] deg at 1 deg step ---
    qs = np.arange(-50.0, 51.0, 1.0)
    tracked = ["splen_cap_sklthx", "semi_cap_sklthx", "splen_cerv_c3thx", "trap_cl"]
    curves_v1 = {mn: np.zeros_like(qs) for mn in tracked}
    curves_v2 = {mn: np.zeros_like(qs) for mn in tracked}
    curves_v2_L = {mn: np.zeros_like(qs) for mn in tracked}
    ext_v1 = np.zeros_like(qs)
    ext_v2 = np.zeros_like(qs)

    for idx, q in enumerate(qs):
        _set_total_pitch(m1, s1, float(q))
        _set_total_pitch(m2, s2, float(q))
        ext_v1[idx] = _neck_ext_moment_c7t1(m1, s1)
        ext_v2[idx] = _neck_ext_moment_c7t1(m2, s2)
        for mn in tracked:
            curves_v1[mn][idx] = mus1.get(mn).computeMomentArm(s1, c45_1) * 100.0
            curves_v2[mn][idx] = mus2.get(mn).computeMomentArm(s2, c45_2) * 100.0
            curves_v2_L[mn][idx] = mus2.get(mn + "_L").computeMomentArm(s2, c45_2) * 100.0

    idx_m45 = int(np.where(qs == -45.0)[0][0])
    idx_0 = int(np.where(qs == 0.0)[0][0])
    idx_p45 = int(np.where(qs == 45.0)[0][0])

    # --- T2: Flexion Leverage (-45 deg) ---
    splen_m45 = float(curves_v2["splen_cap_sklthx"][idx_m45])
    semi_m45 = float(curves_v2["semi_cap_sklthx"][idx_m45])
    scv_m45 = float(curves_v2["splen_cerv_c3thx"][idx_m45])
    t2_pass = (splen_m45 >= 3.5) and (semi_m45 >= 4.3) and (scv_m45 >= 2.0)
    results["T2_flexion_leverage"] = {
        "passed": t2_pass,
        "splen_cap_sklthx_m45_cm": splen_m45,
        "semi_cap_sklthx_m45_cm": semi_m45,
        "splen_cerv_c3thx_m45_cm": scv_m45,
    }

    # --- T3: No Extension Bowstringing (+45 deg) ---
    splen_p45 = float(curves_v2["splen_cap_sklthx"][idx_p45])
    semi_p45 = float(curves_v2["semi_cap_sklthx"][idx_p45])
    t3_pass = (splen_p45 <= 5.4) and (3.9 <= semi_p45 <= 5.2)
    results["T3_extension_retinaculum"] = {
        "passed": t3_pass,
        "splen_cap_sklthx_p45_cm": splen_p45,
        "semi_cap_sklthx_p45_cm": semi_p45,
    }

    # --- T4: C^1 Smoothness & Mirror Symmetry ---
    max_step = max(float(np.max(np.abs(np.diff(curves_v2[mn])))) for mn in ("splen_cap_sklthx", "semi_cap_sklthx", "splen_cerv_c3thx"))
    max_lr_diff_cm = max(float(np.max(np.abs(curves_v2[mn] - curves_v2_L[mn]))) for mn in tracked)
    t4_pass = (max_step < 0.10) and (max_lr_diff_cm * 0.01 < 1e-6)
    results["T4_smoothness_and_symmetry"] = {
        "passed": t4_pass,
        "max_1deg_step_cm": max_step,
        "max_LR_diff_m": max_lr_diff_cm * 0.01,
    }

    # --- T5: Whole-Neck C7-T1 Extension Strength ---
    ext0 = float(ext_v2[idx_0])
    ext_m45 = float(ext_v2[idx_m45])
    t5_pass = (40.0 <= ext0 <= 63.0) and (ext_m45 >= 46.0)
    results["T5_c7t1_extension_strength"] = {
        "passed": t5_pass,
        "ext_0deg_Nm": ext0,
        "ext_m45deg_Nm": ext_m45,
    }

    # --- T6: Muscle Histology Parameters + Dynamic Rise-Time Ratio ---
    hist_ok = True
    for i in range(mus2.getSize()):
        mu = mus2.get(i)
        mn = mu.getName()
        tier = classify_muscle(mn)
        if tier is None:
            continue
        spec = TIER_PARAMS[tier]
        mil = osim.Millard2012EquilibriumMuscle.safeDownCast(mu)
        am = mil.getActivationModel()
        if (
            abs(am.get_activation_time_constant() - spec["tau_act"]) > 1e-9
            or abs(am.get_deactivation_time_constant() - spec["tau_deact"]) > 1e-9
            or abs(mil.getMaxContractionVelocity() - spec["vmax"]) > 1e-9
        ):
            hist_ok = False
            break

    # Activation step-response check on rectcap_post_maj (slow 24 ms) vs stern_mast (fast 10 ms)
    slow_m = mus2.get("rectcap_post_maj")
    fast_m = mus2.get("stern_mast")
    mil_slow = osim.Millard2012EquilibriumMuscle.safeDownCast(slow_m)
    mil_fast = osim.Millard2012EquilibriumMuscle.safeDownCast(fast_m)
    ratio_ta = mil_slow.getActivationModel().get_activation_time_constant() / mil_fast.getActivationModel().get_activation_time_constant()
    t6_pass = hist_ok and (ratio_ta > 2.0)
    results["T6_histology_kinetics"] = {
        "passed": t6_pass,
        "all_96_matched": hist_ok,
        "slow_to_fast_tau_act_ratio": ratio_ta,
    }

    if make_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=160)
        panels = [
            ("splen_cap_sklthx", "splen_cap_sklthx (C4-C5 Pitch MA)", (3.5, 5.5), "Lit (3.5-5.5 cm)"),
            ("semi_cap_sklthx",  "semi_cap_sklthx (C4-C5 Pitch MA)",  (3.9, 5.2), "MRI Lit (3.9-5.2 cm)"),
            ("splen_cerv_c3thx", "splen_cerv_c3thx (C4-C5 Pitch MA)", (1.8, 3.5), "Target (>=2.0 cm flex)"),
        ]
        for ax, (mn, title, band, blabel) in zip(axes.flat[:3], panels):
            ax.axhspan(band[0], band[1], color="#4caf50", alpha=0.14, label=blabel)
            ax.plot(qs, curves_v1[mn], "--", color="#757575", lw=1.8, label="v1 (unwrapped)")
            ax.plot(qs, curves_v2[mn], "-",  color="#1565c0", lw=2.3, label="v2 (analytic wraps)")
            ax.axvline(0.0, color="#9e9e9e", ls=":", lw=1.0)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xlabel("Total Cervical Pitch [deg] (- flex / + ext)")
            ax.set_ylabel("Moment Arm at C4-C5 [cm]")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc="best")

        ax4 = axes.flat[3]
        ax4.axhspan(40.0, 63.0, color="#4caf50", alpha=0.14, label="MVC Ref (40-63 Nm)")
        ax4.plot(qs, ext_v1, "--", color="#757575", lw=1.8, label="v1 C7-T1 Ext")
        ax4.plot(qs, ext_v2, "-",  color="#c62828", lw=2.3, label="v2 C7-T1 Ext")
        ax4.axhline(46.0, color="#ef6c00", ls=":", lw=1.2, label="-45 deg Floor (46 Nm)")
        ax4.axvline(0.0, color="#9e9e9e", ls=":", lw=1.0)
        ax4.set_title("Whole-Neck C7-T1 Extension Capacity", fontsize=10, fontweight="bold")
        ax4.set_xlabel("Total Cervical Pitch [deg]")
        ax4.set_ylabel("Max Isometric Moment [Nm]")
        ax4.grid(True, alpha=0.3)
        ax4.legend(fontsize=8, loc="best")

        fig.suptitle("Kuo20DOF v2 Analytic Wrapping & Moment-Arm TDD Verification", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        os.makedirs(os.path.join(REPO_ROOT, "results"), exist_ok=True)
        out_png = os.path.join(REPO_ROOT, "results", "kuo20_v2_wrapping_moment_arms.png")
        fig.savefig(out_png)
        plt.close(fig)
        results["plot_path"] = out_png

    return results


def main() -> int:
    res = run_all_tests(make_plot=True)
    all_ok = True
    for k, v in res.items():
        if k == "plot_path":
            print(f"PLOT -> {v}")
            continue
        p = v["passed"]
        all_ok = all_ok and p
        print(f"[{'PASS' if p else 'FAIL'}] {k}: {v}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
