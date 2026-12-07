# Coordinate-Free Geometric & Tensor-Network Head-Neck-Eye Neuromotor System in OpenSim 4.6
### Zero-RPY $\mathrm{SO}(3)/\mathrm{SE}_2(3)$ Lie-Group Estimation, Covariant Tensor Reflex Pencils, 20-DOF Khatib OSC & 12D LIP Adaptive RLS

[![OpenSim](https://img.shields.io/badge/OpenSim-4.6-blue.svg)](https://opensim.stanford.edu/)
[![C++](https://img.shields.io/badge/C%2B%2B-17%20(AVX2%20%2B%20LTCG)-00599C.svg?logo=c%2B%2B)](https://isocpp.org/)
[![Coordinate-Free](https://img.shields.io/badge/Controller-Zero--RPY%20SO(3)%2FSE2(3)-059669.svg)](coordinate_free_master_report.html)
[![3-Axis Bode](https://img.shields.io/badge/3--Axis%20Bode-ALL%20%3C%205%2C000%20(14%2C022%20pts)-brightgreen.svg)](coordinate_free_master_report.html)
[![TDD Suite](https://img.shields.io/badge/Functional%20TDD-33%2F33%20Blocks%20(98%2F98%20PASS)-brightgreen.svg)](unit_tests/README.md)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

---

## 🧭 Documentation & Interactive Reports (Start Here)

1. 📊 **[Master Multi-Tab Evaluation Report (`coordinate_free_master_report.html`)](coordinate_free_master_report.html)** *(self-contained HTML, 9 clickable tabs + stacked view)*  
   Consolidates all freshly verified benchmarks on `HYOID_HeadNeckNeural_Model_KuoLigaments.osim` (**ALL 19 subsystems `true`, Zero-RPY**): **Mahony $\mathrm{SE}_2(3)$ Observer**, **All-Under-5,000 3-Axis Bode (`APEO` / `LatEC` / `YawMA`)**, **18.0 s Voluntary 3D Attitude Tracking**, **C1 Horizontal Shift Command**, **Zheng `2g/3g` Frontal Sled Urgency Sweep**, and **`33/33` TDD Phases 1–3**.
2. 🖼️ **[ORD 2026 Print Poster (`docs/open_research_day_2026_poster.html`)](docs/open_research_day_2026_poster.html)**  
   Exact `90 × 110 cm` (`1800 × 2200 px`) self-contained conference poster updated with the Coordinate-Free Tensor-Network architecture, `< 5,000` 3-Axis Bode plots, Voluntary 3D, C1 Shift, `2g/3g` Sled, Mahony KPIs, and Phases 1–3 highlights.
3. 🖥️ **[Interactive Neuromotor Block Explorer (`neuromotor_block_explorer.html`)](https://raw.githack.com/utkuoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/main/neuromotor_block_explorer.html)** *(synced with [`docs/neuromotor_block_explorer.html`](https://raw.githack.com/utkuoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/main/docs/neuromotor_block_explorer.html))*  
   Interactive Simulink-style diagrams, sagittal brain region highlighting, KaTeX equations, `[Derivation]` proofs, and coordinate-free pseudocode across all subsystems—including `Sub7: Binocular Vision & Oculomotor` (`118` documented blocks total)—and all axonal delay branches.
4. 📘 **[Engineering, Neurophysiological & Geometric Control Design Rationale (`docs/neuromotor_control_architecture_c4.md`)](docs/neuromotor_control_architecture_c4.md)**  
   Detailed derivation of the Zero-Ground-Truth rule, 5-delay decomposition, Per-Sensor Luenberger Observers, `SO(3)/SE_2(3)` covariant tensor formulation (`§12`), **Phases 1–3** (`§13`: 20-DOF Kuo, 4-Priority OSC, 12D LIP Adaptive RLS), and the engineering audit (`§14`).
5. 🧪 **[33-Block Neurobiomechanical Unit Test Suite (`unit_tests/README.md`)](unit_tests/README.md)**  
   Pre-specified biophysical & geometric tests (`33/33` blocks, `98/98` assertions PASS).
6. 📈 **[Must-Have Publication Analyses (`docs/must_have_publication_analyses.md`)](docs/must_have_publication_analyses.md)**  
   Publication validation protocols: 19-block ablation & FIM identifiability, held-out human EMG validation, OOD 3D/sled generalization, and EO/EC retinal-slip + scene-depth ($\hat{D}$) state estimation.

---

## 📌 Coordinate-Free Control Architecture Overview

This repository implements a biophysically grounded **3D musculoskeletal head-neck-eye neuromotor model** in **OpenSim 4.6**, operating seamlessly on both the canonical **6-DOF / 72-muscle Kuo-ligament model** ([`HYOID_HeadNeckNeural_Model_KuoLigaments.osim`](osim_files/HYOID_HeadNeckNeural_Model_KuoLigaments.osim), with **67 Kuo et al. 2019 rate-dependent ligaments** + `B_k50_c30` disc bushings + **Plan 2 cross-bridge SRS/thixotropy** + **Lin & Crago GTO `Ib`** + **Renshaw cells** + **articular capsule reflex**) and the uncoupled **20-DOF / 98-muscle spine** ([`HYOID_HeadNeckNeural_Model_Kuo20DOF.osim`](osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF.osim)).

Under the **`coordinate_free`** architecture:
- **Zero Euler/Cardan Suffixes in Control Laws:** `roll` / `pitch` / `yaw` property names, state variables, and `if (axis == ...)` branches are completely eliminated from `HeadNeckNeuralController` and `HeadNeckNeuralControllerAdaptive`.
- **Commuting Covariant Tensor Pencils in Triad $A$:** Reflexes and cortical impedances are parameterized as scalar invariants multiplying four physical pulled-back Simbody `(0,2)` tensors: inertia $\mathbf{I}_3(q)$, gravitational Hessian $\mathbf{K}_{g,3}(q)$, osteoligamentous stiffness $\mathbf{K}_{\text{disc},3}(q)$, and muscle capacity $\mathbf{G}_{\mu,3}(q)$, plus horizontal Schur complements $\mathbf{G}_{\mu,H\leftarrow g}\mathbf{G}_{\mu,gg}^+\mathbf{G}_{\mu,g\leftarrow H}$ and oblique cross-coupling $\mathbf{G}_{\mu,\text{off}}$.
- **4-Priority Operational Space Control (`§13.2`):** Supports direct $\mathrm{SE}(3)^*$ anatomical body/station wrench routing (`task_station_body`, `commanded_moment_vec`, `commanded_force_vec`), Priority-1 $S^2$ Donders' zero-torsion gaze ray (`desired_gaze_dir`), disc-metric or Khatib $\mathbf{M}_d^{-1}$ dynamically consistent nullspace projection ($\mathbf{N}_1^\top$), and Priority-4 $\ker(\mathbf{J}_l)$ isometric co-contraction preload.
- **Coordinate-Free 12D LIP Adaptive RLS (`§13.3`):** Subclass [`HeadNeckNeuralControllerAdaptive`](HeadNeckNeuralControllerAdaptive_plugin/HeadNeckNeuralControllerAdaptive.h) learns 12 tensor weights via Mode A (`3D so(3)` Quadrature Demodulator + `12×12` Harmonic RLS) and Mode B (Continuous Filtered-X SPR RLS with Control Barrier Function upright stability cone invariance).

---

## 📂 Repository Directory Layout

```text
HeadNeck_Control_w_Sensors_Opensim4_6/
├── coordinate_free_master_report.html          # Master 9-tab self-contained benchmark report
├── neuromotor_block_explorer.html              # Interactive Simulink diagram & equation explorer
├── docs/
│   ├── open_research_day_2026_poster.html      # 90×110 cm print-ready poster (updated)
│   ├── neuromotor_block_explorer.html          # Synced explorer HTML
│   ├── neuromotor_control_architecture_c4.md   # Architecture rationale, Phases 1-3 & audit (§1-§14)
│   ├── must_have_publication_analyses.md       # Ablation, EMG, OOD & EO/EC visual-depth protocols
│   └── nest_future_spiking_phenomena.md        # Deferred Tier-C SNN plasticity & OpenSim-NEST bridge
├── osim_files/
│   ├── HYOID_HeadNeckNeural_Model_KuoLigaments.osim  # Active 6-DOF / 72-muscle full model (<5,000 Bode)
│   ├── HYOID_HeadNeckNeural_Model_Kuo20DOF.osim      # Uncoupled 20-DOF / 98-muscle model (Phase 1)
│   └── HYOID_HeadNeckNeural_Model_Adaptive.osim      # 12D LIP Adaptive RLS model (Phase 3)
├── HeadNeckNeuralController_plugin/            # Base Zero-RPY covariant tensor CNS plugin (AVX2)
├── HeadNeckNeuralControllerAdaptive_plugin/    # Subclass: 12D LIP Filtered-X RLS & stability cone
├── proprioception_plugin/                      # Mileusnic (2006) spindle + Plan 2 SRS + Lin02 GTO Ib
├── ligament_plugin/                            # Kuo (2019) bilinear rate-dependent ligament plugin
├── vestibular_plugin/                          # Schneider (2015) semicircular canal & otolith plugin
├── FixationController_plugin/                  # Binocular gaze & VOR/COR controller
├── unit_tests/                                 # 33-Block functional TDD suite (98/98 PASS)
└── scripts/
    ├── generate_standard_plot.py               # 3-Axis 15.8s Bode & self-contained viewer
    ├── generate_coord_free_master_report.py    # Fresh Voluntary, C1 Shift, 2g/3g Sled & HTML master report
    ├── coord_free_harmonic_rls.py              # Mode A so(3) quadrature demodulator & 12×12 Harmonic RLS
    ├── build_hyoid_kuo_20dof_model.py          # Phase 1 20-DOF/98-muscle Rosetta-Stone model builder
    └── update_poster_and_explorer.py           # Synced updater for poster & explorer HTML
```

---

## 🛠️ Quick Start & Verification Commands

```powershell
# 1. Build all C++ OpenSim plugins (Release, AVX2 + LTCG)
cmake --build proprioception_plugin/build --config Release
cmake --build vestibular_plugin/build --config Release
cmake --build ligament_plugin/build --config Release
cmake --build HeadNeckNeuralController_plugin/build --config Release
cmake --build HeadNeckNeuralControllerAdaptive_plugin/build --config Release
cmake --build FixationController_plugin/build --config Release

# 2. Run all 33 Functional Unit Tests (98/98 assertions PASS)
C:\Users\User\miniforge3\envs\opensim_env\python.exe unit_tests/run_all.py --workers 8

# 3. Generate fresh 3-Axis Passive Bode plots & summary JSON (all 3 < 5,000)
C:\Users\User\miniforge3\envs\opensim_env\python.exe scripts/generate_standard_plot.py

# 4. Run Voluntary 3D, C1 Shift & 2g/3g Sled suites + assemble coordinate_free_master_report.html
C:\Users\User\miniforge3\envs\opensim_env\python.exe scripts/generate_coord_free_master_report.py
```

---

## 📊 Verified Coordinate-Free Master Benchmarks (`ALL 19 SUBSYSTEMS TRUE`, Zero-RPY)

| Benchmark Suite | Model / Command Interface | Key Verified Metrics | Interactive Tab / Artifact |
| :--- | :--- | :--- | :--- |
| **Mahony `SE_2(3)` Observer (`B12`–`B13`)** | 3D coupled tilt (`+15°P, -15°R, +20°Y`) & pure `+20 m/s²` (`2g`) AP/Lat linear pulses | **`0.06°`** 3D tilt error (both `w_oto=5.0` & `0.0`); **`0.0011°`** false tilt under `+20 m/s²`; **`99.49%` / `99.48%`** gravity cancellation | [Master Report Tab 1](coordinate_free_master_report.html) · [`B12 PNG`](unit_tests/results/B12_mahony_detailed.png) |
| **3-Axis Passive Bode (`15.8 s`)** | `u = 0` (`e = 0`), `APEO` (`spine_tx`), `LatEC` (`spine_tz`), `YawMA` (`gndyaw`) | **ALL 3 &lt; 5,000:** `APEO = 4,789.55` (`r=+0.857`), `LatEC = 4,695.36` (`r=+0.945`), `YawMA = 4,536.80` (`r=+0.938`), **Combined = `14,021.71 pts`**, Quiet `0.000°` | [Bode JSON](logs/standard_plot_summary.json) · [Standard Viewer](standard_plot_viewer.html) |
| **Voluntary 3D Attitude Tracking (`18.0 s`)** | 10-phase sweep via `desired_rotation_vec` (`±50°P/-45°P`, `±35°R`, `±50°Y`) | `0` aborts; **Roll** `+33.90° / -34.23°` (`0.77°–1.10°` err, `T95=1.1–1.8 s`); **Pitch** `+50.09° / -40.01°` (`~5.7 Hz` hold ringing); **Yaw** `+36.96° / -32.61°` (`13°–17°` static lag) | [Master Metrics JSON](logs/coord_free_master_metrics.json) · [`Voluntary PNG`](results/coord_free_voluntary_tracking.png) |
| **C1 Horizontal Shift Command (`4` Cases)** | `desired_translation_vec` + `w_translation = 1.0`, `urgency = 0.55` | **AP Protraction (`+2.0 cm`):** `+1.681 cm` (`p1=+12.5° / p2=-13.6°`, `max|P|=2.34°`); **Retraction (`-1.5 cm`):** `-1.135 cm` (`5.77°` trans.); **Lat Glide (`±0.6 cm`):** `±0.511 cm` (`max|R|=1.52°`) | [`C1 Shift PNG`](results/coord_free_c1_shift_command.png) |
| **Zheng (2021) / NBDL `2g & 3g` Sled (`14` Runs)** | `u ∈ [-1.00 .. +1.00]` under `2g` & `3g` `-X` $C^2$-haversine pulses | `14/14` survived (`0` aborts); **`max |vol_torque| = 0.000 Nm`** for `u <= 0`; **`2g`**: `39.57° → 37.17° (u=0) → 27.35° (u=+1, -26.4%)`; **`3g`**: `49.64° → 47.98° (u=0) → 37.99° (u=+1, -20.8%)`; `w_oto_rw ≈ 0.012–0.020` | [`2g/3g Sled PNG`](results/coord_free_sled_2g_3g_urgency.png) |
| **Phases 1–3 Functional TDD (`33/33`, `98/98 PASS`)** | **Kuo 20-DOF** (`B25–27`), **4-Priority OSC** (`B28–30`), **12D Adaptive RLS** (`B31–33`) | `20-DOF/98-mus` `rank=20`, `+11.41 Nm/rad` buckling margin, `-37.3%` zigzag, `6.50°` 80 N impact; $S^2$ torsion `1.11e-16 Nm`, Khatib `4.79e-11 rad/s²`; **Mode A `-63.6%`**, **Helmet+Fatigue `-35.2%`** | [Unit Test Report](unit_tests/results/unit_test_report.json) · [Scorecard](unit_tests/results/unit_test_scorecard_33of33.png) |

---

## 🔍 Engineering Audit: What Could Be Better & Multi-Run Adaptive Controllability

Even though every subsystem runs together cleanly under `< 5,000` (with zero aborts and zero RPY code), inspecting the raw time-series exposes **6 honest limitations** where performance fell short of ideal targets:

1. **Voluntary Pitch `~5.7 Hz` Oscillatory Ringing at `+50°` (`14.3%` overshoot, peaking to `57.2°`):**  
   *Cause:* Current controller defaults were tuned locally for passive Bode transparency (`omega_task = 7.2`, `zeta_task = 0.95`, `c_musc_task = 0.0`, `K_recip_inhib = 0.0`). Holding extreme `+50°` extension compresses hyper-elastic passive ligaments + active SRS while cortical command saturation & delayed CCR stretch feedback create a `~5.7 Hz` limit cycle.
2. **Voluntary Yaw Steady-State Shortfall (`+36.96°` / `-32.61°` vs `±50°` target, `-13°` to `-17°` offset):**  
   *Cause:* Without `c_musc_task > 0` or adaptive cortical integral windup boost on weak axial muscle leverage at large yaw (`G_mu,3[1,1]` small + `C2_C1_Bushing` + ligament restoring stiffness), cortical steady-state torque stalls short of `±50°`.
3. **C1 Shift `-16% to -24%` Static Offset (`+1.68 / +2.0 cm`, `-1.14 / -1.5 cm`, `±0.51 / ±0.6 cm`) & `5.77°` Retraction Pitch Transient:**  
   *Cause:* `c_ff_shift = 2.70` and `ki_shift = 34.0` were not yet re-calibrated for Kuo's stiffened passive ligaments (`u = 0.55`), and the default kinematic projector (`use_dynamically_consistent_osc = false`) injects transient pitch inertia coupling during fast chin-tuck acceleration.
4. **3-Axis Passive Bode High-Frequency & Cross-Talk Gaps (`14,021.71` vs TRUBA prior `5,514 pts`):**  
   *Cause:* Local sub-`5,000` coordinate-free checkpoint stopped before full TRUBA global CMA-ES refinement: `APEO` loses `-2.89 dB` & lags `+52.3°` at `7.93 Hz` (`2,733 pts` out of `4,790`), `LatEC` carries `+1,460.47 pts` sagittal pitch cross-talk (`full_pitch_dev_max = 1.60°`), and `YawMA` dips at `1.99–2.87 Hz` (`-3.30 dB` / `+33.1°`, `1,743 pts`).
5. **Zheng `2g / 3g` Impact `u = 0` Excursion (`37.2° / 48.0°` vs earlier `5.6° / 11.6°`) & `u = +1` `-13.6°` Extension Rebound:**  
   *Cause:* On `coordinate_free`, `highg_oto_knee_mps2` is `0.0` with softened `phasic_oto_tanh_mps2 = 16.0`, letting Hill-4 `w_oto_rw` drop to `0.012` at `3g` peak while passive/reflex `u=0` reaches `48.0°`; meanwhile, `ki_task` builds up during flexed sled impact and whips back to `-13.6°` post-pulse at `u = +1.0`.
6. **Voluntary Roll-to-Yaw Biomechanical Coupling (`max_xtalk = 10.99°–14.96°` during `±35°` Roll):**  
   *Cause:* Cervical facet geometry naturally couples lateral bending with axial rotation, and pure cortical `SO(3)` error with modest yaw task gain allows coupled yaw drift during rapid `±35°` roll reversals.

### Can `HeadNeckNeuralControllerAdaptive` Fix These Within a Few Runs?

| Issue | Fixable by Current 12D LIP (`B31–33`) Within 2–5 Runs? | Minimal Extension Needed & Expected Result |
| :--- | :--- | :--- |
| **Mid-Band 3-Axis Bode Gain/Phase (`0.5–4 Hz` YawMA & APEO/LatEC)** | **YES (Now, `3–5` runs)** | **Mode A 12×12 Harmonic RLS** (`coord_free_harmonic_rls.py`) directly optimizes all 12 covariant reflex tensor weights on complex `so(3)` phasors (`-63.6%` error in `<= 4` iterations verified in `B32.2`). |
| **`5.7 Hz` Pitch Hold Ringing** | **PARTIAL (`2–3` runs)** | Mode B adapts damping weights ($\theta_{3..5}, \theta_{11}$) to add velocity damping, **provided** `fx_omega_ref` is raised from `14.5 rad/s` (`2.3 Hz`) to `35–45 rad/s` (`~6–7 Hz`) so Filtered-X covers `5.7 Hz`. |
| **Voluntary `±50°` Yaw Offset (`-13°/-17°`) & C1 Shift Offset (`-16% to -24%`)** | **NO (current 12D regressor only covers reflexes)** | Add **3 cortical LIP columns** ($\{I_3, G_{\mu,3}, K_{\text{disc},3}\}\mathbf{e}_{\text{rot}}$) + **2 nullspace shift columns** ($\mathbf{K}_{\text{disc},d}\mathbf{q}_{\text{null}}$) and persist `adapt_theta` across runs → eliminates steady-state shortfall within **`2–4` runs**. (Enabling `use_dynamically_consistent_osc = true` immediately cures the `5.77°` retraction transient in 0 runs). |
| **Repeated `2g/3g` Sled Impact Peak & `-13.6°` Rebound** | **PARTIAL (within-pulse `0.2 s` too short; YES across `3–5` repeated sled runs)** | A `200 ms` sled pulse is faster than online convergence in 1 run, but **persisting `adapt_theta` across repeated impacts** learns higher brace/reflex weights in `3–5` runs; resetting `rot_err_int` on zero-crossing prevents the `-13.6°` post-pulse rebound. |
| **APEO `7.93 Hz` Roll-Off (`+52°` lag) & LatEC Fine Joint Cross-Talk** | **NO (fixed filter pole bottleneck)** | Caused by fixed `tau_lead_pole = 21 ms` and muscle excitation-contraction lag rather than linear gains; requires adding multi-pole Laguerre/GOBF basis filters (adaptive poles) or global TRUBA CMA-ES (`tau_lead_pole`, `P_sc`, Schur terms). |

---

## 🗺️ Future Plan & Roadmap

The next development milestones follow a strict staged sequence from numerical 20-DOF convergence toward a noise-validated, QP-free, neuron-compatible baseline ready for publication analyses and spiking co-simulation:

1. **Stage 1 — 20-DOF / 96-Muscle Baseline Convergence *(In Progress)*:**
   - Achieve **`< 5,000` per axis** in local optimization and **`< 2,800` per axis** in TRUBA global CMA-ES on [`HYOID_HeadNeckNeural_Model_Kuo20DOF.osim`](osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF.osim).
   - Run **Analysis 1** ([19-block ablation & FIM identifiability](docs/must_have_publication_analyses.md#1-parameter-identifiability-parsimony--19-block-subsystem-ablation)) to identify redundant terms ahead of QP removal.
2. **Stage 2 — Targeted Plant Fidelity & Controllability Upgrades *(v2 Plant)*:**
   - **Posterior Wrapping & Pulleys:** Add cervical wrapping cylinders/via-points for long posterior extensors (`semi_cap`, `splen_cap`, `longissi_cap`, `trap_cl`) and the clavicular fascial pulley for `Omo_hyoid` to eliminate extreme-ROM bowstringing and smooth $J(q)$.
   - **Muscle Fiber-Type Heterogeneity & Fatigue:** Differentiate slow-twitch deep postural stabilizers vs. fast-twitch superficial movers in `Millard12EqMuscleWithAfferents` (per-muscle activation/deactivation time constants $\tau_a, \tau_d$, $V_{\max}$, and optional fatigue), paired with per-muscle controller lag scaling (`k_act_feedback` / `evalProperLead`) and slow/fast frequency-split recruitment.
   - **Missing Deep Segmental Stabilizers:** Add `rectus capitis anterior/lateralis` and `rotatores` / segmental `cervicis` fascicles to strengthen intrinsic C0–C7 nullspace stability and raise $\lambda_{\min}$.
   - *Conditional (`C1_C2_pitch`):* Only add sagittal C1–C2 nod (21st DOF) if upper-cervical chin-tuck/nod ROM limits require relieving `C0_C1_pitch`, balancing against `cerv1` serial-hinge double-pendulum dynamics.
   - *Explicitly Out of Scope:* Translational intervertebral shear/axial compression DOFs and 3D facet-contact geometry are excluded.
3. **Stage 3 — Enable Biological Sensor & Motor Noise *(Immediately Pre-QP Removal)*:**
   - Activate the already-implemented `BiologicalNoiseBank` (`enable_sensor_noise = true`, `enable_motor_noise = true` in [`HeadNeckNeuralController`](HeadNeckNeuralController_plugin/HeadNeckNeuralController.h)) right before removing the 20-DOF QP solver to benchmark natural postural sway and noise robustness.
4. **Stage 4 — Remove 20-DOF QP Solver:**
   - As soon as Stage 1 (`< 5,000` local / `< 2,800` TRUBA CMA-ES) and Stage 3 (noise active) are cleared, replace the semismooth-Newton bounded 20-DOF QP with a neuron-compatible adaptive rate-based / synergy recruitment controller (e.g., Chklovskii-style local-plasticity / recurrent lateral-inhibition dynamics).
5. **Stage 5 — Post-QP Sensorimotor Upgrades:**
   - **Full Large-Angle Nonlinear Proprioception:** Upgrade `proprioceptive_decoder_d` and nullspace projectors from neutral `q = 0` linearization to full configuration-dependent decoding across extreme voluntary ROM.
   - **Visual / Oculomotor Loop (EO vs. EC):** Couple [`FixationController`](FixationController_plugin/FixationController.h) retinal slip and binocular vergence (plus scalar target-depth belief $\hat{D}$ and stationary-scene prior) into the $\mathrm{SE}_2(3)$ Mahony observer for true Eyes-Open stabilization.
6. **Stage 6 — Publication Validation Suite & NEST SNN Co-Simulation:**
   - Execute all four zero-retuning studies in [`docs/must_have_publication_analyses.md`](docs/must_have_publication_analyses.md) (19-block ablation & FIM, held-out human EMG validation, OOD 3D/sled perturbations, EO/EC visual-depth tests).
   - Transition Tier-C spiking plasticity and startle/reafference circuits ([`docs/nest_future_spiking_phenomena.md`](docs/nest_future_spiking_phenomena.md)) into closed-loop OpenSim ↔ NEST co-simulation.

---

## 📄 Literature References & License

### Biological Sensorimotor Noise Calibration (`BiologicalNoiseBank`)

Complete 9-channel Ornstein-Uhlenbeck + 5 ms Cubic B-Spline noise calibration:

| Sensor / Motor Channel (Bank Index) | $\tau$ [ms] | Base Floor & Signal-Dependent CV | Literature Calibration |
| :--- | :---: | :--- | :--- |
| Regular Semicircular Canal (`0–5`) | `15` | `base 0.010 rad/s, 2.5% CV` | Karmali 2016; Sadeghi 2007 |
| Irregular Semicircular Canal (`6–11`) | `12` | `base 0.020 rad/s, 5.0% CV` | Sadeghi 2007 (high-CV calyx) |
| Regular Otolith (`12–17`, averaged) | `20` | `base 0.030 m/s², 0.4% CV` | Fernandez & Goldberg 1976 |
| Irregular Otolith (`18–23`, averaged) | `15` | `base 0.055 m/s², 1.5% CV` | Yu et al. 2012 |
| Spindle Group Ia (`24 .. 24+M-1`) | `20` | `0.35 pps·env, 2.5% CV` | Ribot-Ciscar 2000; Edin 1990 |
| Spindle Group II / Cuneate (`24+M .. +2M-1`) | `30` | `0.20 pps·env, 1.5% CV` | Burke 1978; Prochazka 1999 |
| GTO Group Ib (`+3M .. +4M-1`, if enabled) | `20` | `0.25 pps·env, 1.5% CV` | Mileusnic & Loeb 2009 |
| Ligament Mechanoreceptors (`4 ch at tail`) | `25` | `0.005·env, 4.0% CV` | Solomonow 2004; Grigg 1994 |
| Motor Signal-Dependent Noise (`+2M .. +3M-1`) | `60` | `(0.0015 ⊕ 3.5% CV)·mot_sz` | Harris & Wolpert 1998; Faisal 2008 |

### Literature-Validated Reflex, Vestibular & Sensory Reweighting Bounds (20-DOF Sub-2,800 Calibration)

All 38 controller parameters used for unified 5-axis optimization (`APEO`, `LatEC`, `YawMA`, `PitchMA`, `RollEC` in [`scripts/optimize_5axis_bode_local.py`](scripts/optimize_5axis_bode_local.py)) are strictly constrained to physiological ranges anchored in experimental neurophysiology and human cervical biomechanics:

#### 1. Baseline, Translation & Yaw Control Parameters (`27D`)
| Parameter | Audited `[lo, hi]` | Units | Supporting Literature & Physiological Rationale |
| :--- | :--- | :--- | :--- |
| `K_ton[0, 1, 2]` (`Roll, Yaw, Pitch`) | `[1.0, 7.0]`, `[1.0, 7.0]`, `[3.0, 14.0]` | $\mathrm{Nm/rad}$ | McGill et al. 1994 (`0.57–17.76 Nm/rad` *in-vivo* passive pitch/roll); Peng et al. 1996 (`2.08 Nm/rad` passive yaw); Happee et al. 2017 |
| `Ki_ton_xz[1]` (`Pitch`) | `[0.0, 9.0]` | $\mathrm{Nm/(rad\cdot s)}$ | Low-frequency graviceptive pitch drift compensation (Happee et al. 2017) |
| `D_sc[0, 1, 2]` (`Roll, Yaw, Pitch`) | `[0.20, 2.4]`, `[0.01, 2.4]`, `[0.04, 2.4]` | $\mathrm{Nms/rad}$ | Winters & Stark 1985 & Peng et al. 1996 (relaxed HF yaw/pitch canal damping floor); Forbes et al. 2013 (`0.1–5.0`); Simoneau et al. 2008 (`1.8–2.4`) |
| `p_sc_yaw` / `dp_sc_xz[1]` | `[0.35, 3.0]` / `[1.0, 15.0]` | $\mathrm{rad/s}$ | Raphan et al. 1979 (`0.175 rad/s` yaw VSM) & Peng et al. 1996 (`1/\tau_{CNS1}=2.5 rad/s`); Dai et al. 1999 & Laurens & Angelaki 2011 (faster gravity-coupled vertical decay) |
| `K_phas[0, 2]` (`Roll, Pitch`) | `[1.0, 26.0]`, `[0.0, 18.0]` | $\mathrm{Nms/m}$ | Fernández & Goldberg 1976 irregular otolith sensitivity; Schor et al. 1988 phasic otolith VCR |
| `K_ccr[0, 1, 2]` | `[0.10, 4.0]` each | $\mathrm{Nm/rad}$ | Peng et al. 1996 (`K_{CCR} = 0.10 kg\cdot m^2/s^2` floor); Forbes et al. 2013 high-bandwidth CCR modulation |
| `p_ton` / `p_phas` | `[4.0, 28.0]` / `[0.08, 3.5]` | $\mathrm{rad/s}$ | Fernández & Goldberg 1976 (`1/T_1 \approx 20–67 rad/s` otolith mechanics, irregular adaptation extended to `0.08–3.5`); Peng et al. 1996 (`1/\tau_{TC}=10 rad/s`) |
| `z_phas` | `[0.0, 0.08]` | $\mathrm{s}$ | Fernández & Goldberg 1976 (`T_A \approx 0.01–0.05 s` otolith lead zero); Schor et al. 1988 (`<= 0.08 s`) |
| `c_oto_schur` / `tau_oto_schur` | `[4.0, 45.0]` / `[0.50, 2.8]` | `–` / $\mathrm{s}$ | Angelaki et al. 1999, 2004 (`~0.1–0.3 Hz` tilt-translation crossover); Bos & Bles 2002 (`5 s` SVC LPF; 3-pole cascade `1.5–8.4 s`) |
| `kappa_obliq_ccr` / `kappa_buckle` | `[0.0, 4.0]` / `[0.85, 2.0]` | `–` | Vasavada et al. 1998 oblique capitis / SCM Roll-to-Yaw synergy; Happee et al. 2017 & Kuo et al. 2019, 2024 intersegmental anti-buckling (`>= 0.85` for `B27.1`) |
| `tau_lead_pole` / `tau_premotor_ode` | `[0.015, 0.095]` / `[0.005, 0.028]` | $\mathrm{s}$ / $\mathrm{s}$ | Happee et al. 2017, 2023 & Peng et al. 1996 (`15–95 ms` synaptic lag); Forbes et al. 2013 (`5–28 ms` premotor/excitation-contraction latency) |
| `c_inert_sc` | `[0.0, 0.85]` | `–` | Fernández & Goldberg 1971 irregular calyx inertial lead (`< 1.0`) |
| `z_sc` / `z_ccr` / `vcr_compliant_share` | `[0.0, 0.12]` / `[0.002, 0.18]` / `[0.0, 0.25]` | $\mathrm{s}$ / $\mathrm{s}$ / `–` | Fernández & Goldberg 1971 (`T_L \approx 0.02–0.12 s`); Mileusnic et al. 2006 / Forbes et al. 2013 (`>= 0.002 s` relaxed HF spindle lead floor, Peng 1996 `0.10 s`); Kuo et al. 2019 |

#### 2. Continuous `s_rw` Tilt Reweighting Increments (`12D`, `s_rw ≈ 0.72–0.78`)
| Parameter | Audited `[lo, hi]` | Units | Supporting Literature & Physiological Rationale |
| :--- | :--- | :--- | :--- |
| `K_ton_rw_xz[0, 1]` | `[0.0, 12.0]`, `[0.5, 30.0]` | $\mathrm{Nm/rad}$ | Peterka 2002 (`W_g` vestibular up-weighting); Keshner & Peterson 1995; Happee et al. 2017 (`<= 40 Nm/rad` effective total) |
| `D_sc_rw_xz[0, 1]` | `[0.0, 2.5]`, `[0.5, 3.2]` | $\mathrm{Nms/rad}$ | Forbes et al. 2013 (`0.1–5.0 Nms/rad` effective canal damping, capped at `3.2` to prevent 25–42 Hz HF chatter); Simoneau et al. 2008 |
| `K_ccr_rw_xz[0, 1]` | `[6.0, 50.0]`, `[0.5, 24.0]` | $\mathrm{Nm/rad}$ | Happee et al. 2023 (`RollEC` head-on-trunk stiffness `<= 38 Nm/rad` effective); Kuo et al. 2019 (`24 \pm 6 Nm/rad`); McGill et al. 1994 |
| `D_ccr_rw_xz[0, 1]` | `[0.5, 6.5]`, `[0.2, 6.0]` | $\mathrm{Nms/rad}$ | Forbes et al. 2013 (`<= 5.0 Nms/rad` effective reflex damping); Simoneau et al. 2008 |
| `rfn_vcr_boost_gain` / `rfn_ccr_soften_frac` | `[0.0, 2.5]` / `[0.0, 0.55]` | `–` | Brooks & Cullen 2009, 2013, 2014 rFN bimodal gating; Peterka 2002 (`W_g` ~2.5x boost, `W_p` `0.70 -> 0.24`, keeping `w_{CCR} >= 0.45 > 0.30`) |
| `rfn_canal_lead_add_s` / `rfn_psc_boost_gain` | `[0.0, 0.12]` / `[0.0, 2.5]` | $\mathrm{s}$ / `–` | Baker et al. 1985 & Wilson et al. 1995 central VCR tilt phase advance (`<= 0.12 s` to avoid 25–42 Hz accel-lead resonance); Dai et al. 1999 & Laurens & Angelaki 2011 vertical VSM decay |

**Key Calibration References Added:**
1. Winters, J. M., & Stark, L. (1985). Analysis of fundamental human movement patterns through the use of in-depth antagonistic muscle models. *IEEE Trans. Biomed. Eng.*, 32(10), 826–839.
2. McGill, S. M., Jones, K., Bennett, G., & Bishop, P. J. (1994). Passive stiffness of the human neck in flexion, extension, and lateral bending. *Clin. Biomech.*, 9(3), 193–198.
3. Keshner, E. A., & Peterson, B. W. (1995). Mechanisms controlling human head stabilization. I & II. *J. Neurophysiol.*, 73(6), 2293–2312.
4. Peng, G. C. Y., Hain, T. C., & Peterson, B. W. (1996). A dynamical model for reflex activated head movements in the horizontal plane. *Biol. Cybern.*, 75(4), 309–319; & *IEEE Trans. Biomed. Eng.* (1999), 46(11), 1269–1280.
5. Fernández, C., & Goldberg, J. M. (1971, 1976). Physiology of peripheral neurons innervating semicircular canals / otolith organs of the squirrel monkey. *J. Neurophysiol.*, 34(4) & 39(5).
6. Raphan, T., Matsuo, V., & Cohen, B. (1979). Velocity storage in the vestibulo-ocular reflex arc (VOR). *Exp. Brain Res.*, 35(2), 229–248; Dai, M., et al. (1999), *Exp. Brain Res.*, 126; Laurens, J., & Angelaki, D. E. (2011), *Front. Syst. Neurosci.*, 5, 88.
7. Baker, J., Goldberg, J., & Peterson, B. (1985), *J. Neurosci.*, 5(7); Schor, R. H., et al. (1988), *Ann. N. Y. Acad. Sci.*, 545; Wilson, V. J., et al. (1995), *J. Vestib. Res.*, 5(3), 147–170.
8. Angelaki, D. E., et al. (1999), *J. Neurosci.*, 19(1); Angelaki, D. E., et al. (2004), *Nature*, 430; Bos, J. E., & Bles, W. (2002), *Biol. Cybern.*, 86(3), 191–207.
9. Peterka, R. J. (2002). Sensorimotor integration in human postural control. *J. Neurophysiol.*, 88(3), 1097–1118; & *Handb. Clin. Neurol.* (2018).
10. Brooks, J. X., & Cullen, K. E. (2009, 2013, 2014). Multimodal integration in rostral fastigial nucleus / vestibular-proprioceptive cancellation. *J. Neurosci.* & *J. Neurophysiol.*
11. Panjabi, M. M., et al. (2001), *Spine*, 26(24); Simoneau, M., Denninger, M., & Hain, T. C. (2008), *J. Biomech.*, 41(10), 2097–2104; Forbes, P. A., et al. (2013), *Exp. Brain Res.*, 226(1), 1–14.
12. Happee, R., et al. (2017), *J. Biomech.*, 58, 203–211; Happee, R., Kotian, V., & de Winkel, K. N. (2023), *Front. Neurol.*, 14, 1266345; Kuo, C., et al. (2019, 2024), *J. R. Soc. Interface*.

Licensed under **GNU GPL v3.0** ([LICENSE](LICENSE)). Full bibliography (Happee 2017/2023, Schneider 2015, Kuo 2019, Mileusnic 2006, Lin & Crago 2002, Mahony 2008, Cullen 2012, Mortensen 2018, Vasavada 1998, Zheng 2021) is detailed in [`docs/neuromotor_control_architecture_c4.md`](docs/neuromotor_control_architecture_c4.md).
