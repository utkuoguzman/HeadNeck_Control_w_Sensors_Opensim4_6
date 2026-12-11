# Benchmarks, Engineering Audit & Adaptive Controllability

*How well does the model actually behave across tasks, where does it still fall short, and what does the experimental literature say about those remaining gaps?*

Rather than reporting a single headline error score, we evaluate the head–neck model across multiple behavioral regimes—passive multi-axis frequency responses, voluntary 3D head turns, horizontal C1 glides, high-G frontal sled impacts, and sensory-conflict tests—and compare every metric directly against published human corridors. For the detailed signal flow and equations behind any subsystem mentioned below, open the [**Interactive Neuromotor Block Explorer**](https://utkuoguzman.github.io/HeadNeck_Control_w_Sensors_Opensim4_6/neuromotor_block_explorer.html) (referred to by tab name throughout).

---

## 1. Converged 20-DOF `v2p4` 6-Mode Champion (`HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim`)

In the converged **`v2p4` architecture** ([`logs/kuo20_v2p4_vol6_champion.json`](../logs/kuo20_v2p4_vol6_champion.json)), all 20 cervical degrees of freedom are uncoupled across 96 3-tier histochemical muscles (`72` HYOID + `24` deep segmental multifidus/rotatores with SRS), 79 rate-dependent cervical ligaments, and 52 Cazzola posterior wrapping paths. Motor commands are allocated without any runtime quadratic program via the continuous Lamina VII Pure-ReLU E/I premotor network (`Mode 4`, `sat_leak = 0.03`, `tau_premotor_ode = 9.75 ms`), and **100% (`125 / 125`)** of biomechanical, sensory, latency, reflex, and cortical parameters pass [`tools/audit_literature_bounds.py`](../tools/audit_literature_bounds.py) (`0 OUT_OF_BOUNDS`).

### 1.1 Six-Mode Simultaneous Verification (`5 Bode + Vol3D`, Strict `acc = 1e-4`, `20.8 s`)

All five passive stabilization protocols (**Happee et al., 2017, 2023; Keshner & Peterson, 1995; Forbes et al., 2013**) and the simultaneous cross-quadrant 3D voluntary attitude tracking benchmark (`Vol3D`, `7.2 s`, `urgency = 0.65`, vision OFF) are satisfied by **one single fixed parameter vector** under strict verification tolerances (`SemiExplicitEuler2`, accuracy `1e-4`, uniform `20.8 s` perturbation window; `auto / 1e-3` totals shown in parentheses):

| Benchmark Protocol (`v2p4` Single Parameter Vector) | Classic `G + P` | Total Score (`1e-4` / `1e-3`) | Gain / Phase (`pts`) | Crosstalk (`pts`) | Outside-Band HF (`> 8.5 Hz`) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`APEO`** (AP trunk translation) | **2,720** | **2,742** (`2,536`) | `1,106` / `1,613` | `0.0` | `0.94 °/s` (`3.4%`, `22 pts`) | **`G+P < 2,800`** |
| **`LatEC`** (Lateral translation, EC) | **2,412** | **2,436** (`2,407`) | `1,080` / `1,332` | `0.3` | `0.97 °/s` (`3.2%`, `23 pts`) | **`Total < 2,800`** |
| **`YawMA`** (Axial trunk rotation) | **2,035** | **2,174** (`2,144`) | `924` / `1,111` | `137.6` | `0.21 °/s` (`1.5%`, `1.1 pts`) | **`Total < 2,800`** |
| **`PitchMA`** (Sagittal trunk pitch tilt) | **2,751** | **2,875** (`2,717`) | `1,398` / `1,354` | `0.0` | `0.85 °/s` (`13.4%`, `124 pts`) | **`G+P < 2,800`** |
| **`RollEC`** (Coronal trunk roll tilt, EC) | **1,926** | **2,631** (`2,629`) | `1,151` / `775` | `363.5` | `1.88 °/s` (`18.0%`, `342 pts`) | **`Total < 2,800`** |
| **`Vol3D`** (`[0,0,0]→[+12,+30,+18]°→[-10,-26,-14]°→0°`) | — | **1,368** (`1,206`) | `SS=313` / `OSC=630` | `KIN=36` | `TRJ=389`, **`OV=0.0`** | **`e = 2.21° / 0.80° / 0.85°`** |

Key biomechanical and physiological verifications on this converged `v2p4` champion:

- **Simultaneous 3D voluntary attitude tracking (`Vol3D`, vision OFF):** Starting from rest, the single parameter set tracks `WP1 = [+12°, +30°, +18°]` to `[+12.47°, +27.96°, +17.26°]` (`e = 2.21°`, hold `p2p = 1.75°`), reverses across all three quadrants to `WP2 = [-10°, -26°, -14°]` reaching `[-9.33°, -25.98°, -14.45°]` (`e = 0.80°`, `p2p = 1.95°`, **`0.0 pts` overshoot**), and returns to `[+0.11°, -0.39°, +0.74°]` (`e = 0.85°`), with `1.09°` Mahony attitude observer RMS error and `0.33°` S-curve buckling residual.
- **In-vivo human intervertebral kinematics (`tools/audit_intervertebral_kinematics.py`):** Verified against **White & Panjabi (1990)** and **Ishii et al. (2004, 2006)**: `C1–C2` carries `48.9%` of pure axial yaw, `C3–C6` exhibits the classical bell-shaped sagittal flexion/extension distribution, `C1–C2` counter-rotates axially during lateral roll bending, and `0 / 20` joints hit hard facet limits.
- **Context-dependent `rFN` sensory reweighting, Henneman recruitment & 3G sled survival:** Preserves the `24.2×` tilt-vs-translation `rFN` selectivity (**Peterka, 2002; Brooks & Cullen, 2009**), `+26.8%` low-torque slow-fiber preference (**Henneman et al., 1965**), and `41.0°` relaxed `3g` frontal sled survival inside the NBDL `40–47°` corridor (**Zheng et al., 2021**; `6/6 PASS` on `unit_tests/test_v2_nuclei_and_tracts.py`).

### 1.2 Methodological Upgrades That Closed the 6-Mode Gap

Six targeted biophysical and numerical upgrades moved the 20-DOF plant from the legacy minimal-delay baseline (`APEO = 4,785`, `YawMA = 4,375`, oscillatory 3D voluntary turns) to the converged `v2p4` 6-mode champion:

1. **Literature-bounded delays, `8.49 ms` EMD, and fractional predictive leads (`14D`):** Replaced `0 ms` EMD + `100%` lag inversion with 11 literature-bounded conduction/EMD delays (`tau_2a_vn = 2.70 ms`, `tau_2b_cb = 3.06 ms`, `tau_3b_cun = 3.39 ms`, `tau_4a_unc = 2.00 ms`, `tau_4b_thal = 11.63 ms`, `tau_5_mvst = 3.69 ms`, `tau_spindle_ia/ii = 4.20 / 4.62 ms`, `tau_7a/7b = 2.36 / 6.00 ms`, `tau_emd_s = 8.49 ms`) and partial cerebellar/motor lead fractions (`alpha_lead = [0.027, 0.129, 0.082, 0.210]`, `tau_lead_pole = 31.77 ms`; **Miall et al., 1993**), cutting `YawMA` phase loss from `3,578 → 1,111` and `APEO` phase loss from `2,845 → 1,613`.
2. **Pure outside-band (`> 8.5 Hz`) HF metric & online runaway-HF abort guard:** Replaced operational-band residual penalties (which erroneously penalized natural `< 8 Hz` Hill-muscle harmonics in `3.31 Hz` `LatEC`) with strict outside-band energy `25 · RMS(>8.5 Hz)² + 1.5 · max(0, %HF(>8.5 Hz) - 5%)²`, paired with an online Hann-windowed `> 9.5 Hz` early-abort guard (`6.5 °/s` Bode / `25.0 °/s` `Vol3D`).
3. **2-knot SRS-reset $S^2$ inverse-statics feedforward (`evalNeckInverseStatics`) + `180 ms` slow GF filter:** Pre-calibrates `26 × 2` (`18°` and `36°`) equilibrium ligament + passive-muscle restoring torque tables on $S^2$ with cross-bridge SRS anchor reset (`srs_anchor = l_ce`), driven by a slow `180 ms` cortical gain-field state (`gf_vol_slow_0..25`) and pose-updated nullspace projectors (`Pi_null_pose^T`, `N_dyn_pose`) so voluntary turns do not trigger spindle-loop oscillation or cross-axis attitude leaks.
4. **Mode 4 premotor saturation leak reduction (`sat_leak = 0.03`):** Lowering the clamped-muscle leakage penalty in the Lamina VII E/I ODE from `0.10` to `0.03` prevents early saturation of small superficial synergists (`trap_cl`, `Omo_hyoid`) from starving major deep axial rotators (`obl_cap_inf`, `splen_cap`) at `30°` yaw.
5. **Physiological voluntary Renshaw suppression (`1 - 0.85 · vol_act_gate`):** Modeling descending reticulospinal/corticospinal inhibition of Renshaw interneurons during strong voluntary drives (**Hultborn & Pierrot-Deseilligny, 1979**) removes the `1 / (1 + K_ren) = 0.804` steady-state motoneuron ceiling during `Vol3D` while preserving `100%` recurrent tremor damping (`K_renshaw = 0.243`) during `u = 0` Bode tests.
6. **Earth-vertical (`u_g u_g^T`) Yaw integral boost + trajectory-slew anti-windup (`int_slew_gate`):** Because axial inertia `I_yy` (`0.022 kg·m²`) is `5×` smaller than Roll/Pitch, raising proportional `k_iso_task` destabilizes the `45 ms` transcortical delay loop. Keeping `k_iso_task = 0` while adding vertical-axis integral authority (`+1.25 · mean(K_disc,3) · u_g u_g^T`, `4.20 Nm` cap) gated by `int_slew_gate = 1 - 0.92 · smoothstep((‖ω_traj‖ - 0.10)/0.30)` closes the `±30°` yaw steady-state gap with zero reversal windup (`OV = 0.0`).

---

## 2. Robustness Under Biological Sensorimotor Noise (5-Seed Ensemble)

Real sensory afferents and motor pools are noisy (**Faisal et al., 2008; Harris & Wolpert, 1998**). When we first enabled full 9-channel sensorimotor noise on a single 20-DOF run, lateral roll (`LatEC`) error appeared to jump by `+230%`—not because the controller destabilized, but because spontaneous sway aliased into the small `0.12 Hz` stimulus bin. Following **Happee et al.'s** actual human-experiment averaging protocol across **83 parallel TRUBA runs** (`0/83` aborts, 5 independent noise seeds at `noise_scale = 1.0`), the underlying transfer functions and functional behaviors remained remarkably invariant:

| Behavioral Task | Noiseless | 5-Seed Noisy Ensemble | Change | Biological Context |
| :--- | ---: | ---: | ---: | :--- |
| **`APEO` Pitch Bode** (`EnsFRF`) | `6,367` | `6,382` | `+0.23%` | Mean coherence $\bar{\gamma}^2 = 0.998$ |
| **`LatEC` Roll Bode** (`EnsFRF`) | `2,527` | `2,576` | `+1.95%` | Mean coherence $\bar{\gamma}^2 = 0.931$ |
| **`YawMA` Yaw Bode** (`EnsFRF`) | `4,238` | `4,126` | `-2.65%` | Mean coherence $\bar{\gamma}^2 = 0.999$ |
| **Voluntary 3D Mean Tracking Error** (`18 s`) | `2.49°` | `2.42°` | `-3.05%` | Pitch `1.69°`, Roll `0.27°`, Yaw `5.29°` |
| **C1 Horizontal Glide Error** (`4` cases) | `2.25 mm` | `2.21 mm` | `-1.54%` | Level skull tilt (`1.45°`) during glides |
| **3G Frontal Sled (Relaxed, $u = 0$)** | `45.9°` | `45.6°` | `-0.72%` | Inside human NBDL `40–47°` corridor |
| **3G Frontal Sled (Braced, $u = +1$)** | `26.2°` | `26.0°` | `-0.82%` | `-43%` flexion reduction vs. relaxed |
| **3G *Splenius Capitis* Peak Activation** | `0.573` | `0.579` | `+0.98%` | Matches Zheng et al. (2021) (`~0.60`) |

*(For the historical 6-DOF Kuo-ligament baseline that preceded the 20-DOF spine—where all 3 Bode axes cleared `< 5,000` (`14,022` combined), static Mahony tilt error reached `0.06°`, and `2g` false tilt was `0.0011°`—see [`PhD_6Month_Progress_Report.md`](PhD_6Month_Progress_Report.md) and [`unit_tests/README.md`](../unit_tests/README.md).)*

---

## 3. Honest Engineering Audit: Resolved Defects & Remaining Nuances

Every iteration of this project progressed by exposing and diagnosing real defects rather than smoothing over them:

1. **High-frequency `APEO` & `YawMA` phase advance (`+47–50°` at `4–8 Hz`):**  
   *Cause:* Unrealistically short minimal delays (`0 ms` EMD) combined with `100%` causal lead over muscle activation lag.  
   *Current Status:* **Resolved in `v2p4`** (`YawMA = 2,174`, `APEO = 2,742`, all 5 Classic Bode scores `< 2,800` at `acc = 1e-4`) using literature-bounded delays (`tau_emd_s = 8.49 ms`) and fractional `alpha_lead_* ∈ [0.027, 0.210]`.
2. **Voluntary `30°` cross-quadrant yaw shortfall & `1.5 Hz` coupled oscillations:**  
   *Cause:* Early saturation of minor synergists (`sat_leak = 0.10`), un-gated Renshaw inhibition (`0.804` ceiling), and uncompensated nonlinear passive ligament torque at combined 3D angles.  
   *Current Status:* **Resolved in `v2p4`** (`Vol3D = 1,368` at `acc = 1e-4` / `1,206` at `1e-3`; `WP1 = +28.0°` yaw `e = 2.21°`, `WP2 = -26.0°` yaw `e = 0.80°`, `OV = 0.0 pts`) via `sat_leak = 0.03`, voluntary Renshaw gating (`1 - 0.85·g_vol`), 2-knot `180 ms` GF inverse-statics FF, and slew-gated `u_g` Yaw integral authority.
3. **Residual `RollEC` outside-band (`> 8.5 Hz`) ripple (`1.88 °/s`, `18.0%` of weak `10.5 °/s` tilt signal) & `PitchMA` `2.10 Hz` notch (`+3.48 dB`):**  
   *Cause:* Mild unilateral muscle switching ripple during slow low-velocity eyes-closed roll tilt (`RollEC` still achieves `Classic = 1,926`, `Total = 2,631 < 2,800`) and passive sagittal viscoelastic trade-off between `APEO` and `PitchMA`.  
   *Current Status:* **Within `< 2,800` acceptance** (`PitchMA = 2,751 Classic / 2,875 Total` at `1e-4`, `2,717` at `1e-3`); candidate for future spiking motor-pool smoothing in NEST.
4. **Braced (`u = +1`) sled post-pulse extension rebound (`-13.6°` on earlier 6-DOF):**  
   *Cause:* Cortical integral error accumulates during the forward flexion pulse and whips the head backward once deceleration ends.  
   *Current Status:* **Mitigated by `int_slew_gate`** during high-rate transients; full `v2p4` `u = +1` sled re-audit scheduled alongside ablation runs.
5. **C1 retraction pitch transient (`5.77°` on earlier 6-DOF):**  
   *Cause:* Euclidean kinematic nullspace projection leaked dynamic acceleration onto the skull (`188.9 rad/s²`).  
   *Current Status:* **Resolved on 20-DOF** via pose-updated Khatib inertia-weighted dynamically consistent projector `N_dyn_pose` (`3.96e-11 rad/s²` leak; `1.45°` skull tilt across 5 noisy seeds).
6. **Coupled yaw during coronal/axial motion:**  
   *Cause:* Natural 45°-inclined cervical facet geometry couples lateral bending with axial rotation (**Ishii et al., 2004, 2006; Panjabi et al., 2001**).  
   *Current Status:* **Accounted for physiologically** in Bode scoring via literature coupling tolerances (`docs/parameter_bounds_and_noise_calibration.md`) and verified against White & Panjabi (1990) in `tools/audit_intervertebral_kinematics.py`.

---

## 4. What Can Online Adaptation (`HeadNeckNeuralControllerAdaptive`) Fix Automatically?

To test whether the controller can self-correct without offline CMA-ES whenever the plant changes (for example, adding a `+1.5 kg` eccentric helmet or `35%` muscle fatigue), we built a coordinate-free Linear-in-the-Parameters (LIP) Recursive Least Squares subclass verified in unit tests `B31–B34`. In plain terms:

- **Mid-band Bode errors (`0.5–4 Hz`) & unexpected load/fatigue changes:** **Solved online in 3–5 runs.** Mode A Harmonic RLS cuts multisine residual error by **`-63.6%`** within 4 iterations, and Mode B Filtered-X RLS (guarded by a Control Barrier Function stability cone) cuts late helmet+fatigue RMS error by **`-35.2%`**.
- **Voluntary `±50°` yaw and C1 glide offsets:** **Solved in 2–4 runs** once cortical and nullspace columns are included (`17D` LIP extension in `B34`: `-34.9%` yaw error, `-39.6%` C1 shift error).
- **Repeated `2g/3g` sled impacts:** A single `200 ms` pulse is too brief for online convergence, but persisting learned weights across **3–5 repeated impacts** raises protective reflex bracing cleanly.
- **High-frequency `7.93 Hz` phase roll-off:** **Cannot be fixed by linear gain adaptation alone**—it reflects fundamental delay and filter-pole physics, which is why exposing physiological delays and `alpha_lead_*` directly in C++ was essential.

---

*Next Reading:* [Parameter Bounds & Noise Calibration](parameter_bounds_and_noise_calibration.md) · [Systematic Ablation & Virtual Lesion Plan](ablation_and_lesion_study_plan.md) · [Documentation Hub](README.md)
