# Must-Have Publication Analyses: Identifiability, EMG Validation, OOD Generalization & Visual-Depth State Estimation

> [!NOTE]
> **Purpose & Scope**  
> This document defines the four **non-negotiable validation and ablation analyses** required to elevate the 20-DOF / 96-muscle coordinate-free neuro-biomechanical head-neck model ([`HYOID_HeadNeckNeural_Model_Kuo20DOF.osim`](../osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF.osim) + [`HeadNeckNeuralController`](../HeadNeckNeuralController_plugin/HeadNeckNeuralController.h)) from a calibrated engineering model to a **publishable, independently falsifiable human neuromotor benchmark** — and to cleanly guide parameter pruning ahead of QP removal and future **NEST spiking neural network (SNN)** co-simulation ([`nest_future_spiking_phenomena.md`](nest_future_spiking_phenomena.md)).

---

## 1. Parameter Identifiability, Parsimony & 19-Block Subsystem Ablation

### Motivation
With **19 active neural/biomechanical subsystems** and coupled scalar gains (e.g., `c_oto_schur`, `c_ton_schur`, `beta_ton_schur`, `c_schur_obliq_ccr`, `kappa_obliq_ccr`, `k_act_feedback`), a peer reviewer will naturally challenge **parameter identifiability and parsimony**: *Which subsystems genuinely carry explanatory variance across tasks, and which gains merely compensate for one another on the 3-axis Bode curves?*

### Required Protocols
1. **Leave-One-Out (LOO) 19-Subsystem Ablation Matrix:**
   - Toggle each of the 19 subsystems off individually (recomputing static baseline equilibrium $u_0$ where required, **without** retuning remaining gains) and evaluate across all 4 core suites:
     - 3-Axis Passive Bode (`APEO`, `LatEC`, `YawMA`),
     - Voluntary 3D Attitude Tracking (`18.0 s` multi-axis sweep),
     - C1 Horizontal Shift (`desired_translation_vec`),
     - Zheng `2g / 3g` Frontal Sled Pulse (`u ∈ [-1, +1]`).
   - Record $\Delta$Bode score (per-axis and combined), $\Delta$tracking RMSE, $\Delta$peak impact excursion, $\Delta$cross-talk, and buckling eigenvalue margin ($\lambda_{\min}$).
2. **Cumulative Layer-by-Layer Build-Up Curve:**
   - Measure marginal variance explained ($R^2$ / Bode cost reduction) as biological layers are stacked incrementally:
     1. Passive osteoligamentous plant (`DynamicLigamentForce` + `AF_*` + missing-axis bushings + `SCM_wrap`),
     2. `+` Spinal proprioception (`Mileusnic06Spindle` `Ia`/`II` + SRS thixotropy + CCR),
     3. `+` Vestibulocollic loop (3D canals + velocity storage + $\mathrm{SE}_2(3)$ Mahony),
     4. `+` Otoliths + Hill-4 somatogravic reweighting + cerebellar gravity adaptation,
     5. `+` Spinal interneurons (`Lin02GolgiTendonOrgan` `Ib`, Renshaw recurrent inhibition, 4-cluster capsular reflex),
     6. `+` Cortical OSC (`S²` Donders' gaze, active-set ROM redistribution, C1 shift nullspace, `bkl_null`).
3. **Local & Global Sensitivity / Identifiability Analysis:**
   - Compute the **Fisher Information Matrix (FIM)** $\mathbf{F} = \mathbf{J}_{\theta}^\top \mathbf{W} \mathbf{J}_{\theta}$ over the tuned scalar gain vector $\theta$ across Bode + Voluntary + Sled residuals; report FIM **eigenvalue spectrum**, **condition number**, and collinearity indices (Brun et al. 2001) to expose weakly identifiable parameter pairs.
   - Perform global **Morris elementary-effects / Sobol variance-based screening** over physiological gain bounds to rank total-order sensitivity indices ($S_{Ti}$).

### Deliverables
- `19 × 4` **Ablation Heatmap & Delta Table** (identifying essential vs. low-impact subsystems).
- **FIM Eigenvalue Spectrum & Pairwise Collinearity Matrix** justifying which redundant terms can be frozen or pruned prior to removing the 20-DOF QP solver.
- **Pruned Minimal Parameter Set** comparison (full 19-block model vs. parsimonious reduced model).

---

## 2. Held-Out Human EMG Validation (Zero Retuning)

### Motivation
Matching head kinematics (Bode gain/phase and sled head excursion) does not guarantee internal muscle recruitment realism — especially in an over-actuated **96-muscle / 20-DOF** system. Comparing uncalibrated ("zero-retuning") model muscle activations against published human surface and fine-wire **EMG** validates the spinal/cortical recruitment law, agonist-antagonist co-contraction, and hyoid/deep-neck partitioning.

### Target Muscle Groups
- **Superficial Prime Movers:** `SCM` (`stern_mast`, `cleid_mast`, `cleid_occ`), `splenius capitis`, `semispinalis capitis`, `upper trapezius`.
- **Anterior Hyoid Strap & Suprahyoid Group:** `Sterno_hyoid`, `SternoThyroid`, `Omo_hyoid`, `Mylohyoid_Ant/Post`, `digastric_ant/post`, `Geniohyoid`.
- **Deep Segmental Stabilizers:** `longus colli`, `multifidus`, suboccipitals (`rectcap_post_maj/min`, `obl_cap_inf/sup`).

### Required Protocols & Metrics
1. **Voluntary 3D Isometric / Quasi-Static Directional Tuning Curves:**
   - Command 360° horizontal/sagittal/combined moment directions and static head postures; compare **preferred pulling directions (polar EMG tuning centroids)**, on/off directional bandwidths, and `%MVC` recruitment ratios against **Vasavada et al. (2002)**, **Blouin et al. (2007)**, and **Keshner et al. (1989)**.
2. **Perturbation & Sled EMG Timing and Envelope Validation:**
   - Under `2g / 3g` frontal and multi-axis sled pulses, compare simulated muscle activations against human EMG envelopes from **Siegmund et al. (2003, 2007)**, **Blouin et al. (2006)**, and **Zheng et al. (2021)**:
     - Reflex onset latency (`~50–90 ms` early vestibular/reticular vs. `~130–180 ms` main postural burst),
     - Peak-normalized cross-correlation ($r_{\max}$, lag $\Delta t$),
     - Agonist–antagonist **Co-Contraction Index (CCI)** across relaxed (`u < 0`) vs. braced (`u > 0`) urgencies.
3. **Frequency-Domain EMG-to-Kinematics Coherence:**
   - Extract per-muscle activation Bode transfer functions and EMG-head velocity coherence across `0.2–8 Hz` during `APEO` / `LatEC` / `YawMA`, comparing resonance/phase lead patterns against **Happee et al. (2017)** and **Forbes et al. (2013)**.

### Deliverables
- 360° **Polar EMG Tuning Comparison Plots** (Model vs. Vasavada 2002 / Blouin 2007).
- **Time-Aligned `2g/3g` Activation Envelopes & Onset Latency Table** across superficial, hyoid, and deep muscles.

---

## 3. Out-of-Distribution (OOD) Perturbation & Generalization Suite (Zero Retuning)

### Motivation
All baseline tuning targets three orthogonal Bode protocols (`APEO`, `LatEC`, `YawMA`) and frontal `-X` sled pulses. To prove true generalization rather than curve-fitting, the locked parameter set must survive and behave physiologically under **unseen directions, amplitudes, and combined tasks** with zero retuning.

### Required Protocols
1. **3D Oblique & Combined-Axis Trunk Perturbations:**
   - Apply simultaneous **AP + Lateral (`45°` oblique)** and **translation + trunk yaw** multi-sine excitations.
   - Verify coordinate-free $\mathrm{SO}(3)/\mathrm{SE}_2(3)$ tensor invariance (no axis-dependent phase jumps or diagonal bias) and bound off-axis parasitic head roll/yaw coupling.
2. **Unseen Lateral & Rear-End Sled Impacts (`2g–4g`):**
   - Test pure **lateral (`+Z / -Z`)** and **rear-end (`+X`, extension-first whiplash)** sled pulses against NBDL lateral/rear human corridors and **Siegmund et al. (2003)** rear-impact kinematics.
   - *Scope boundary:* Since translational intervertebral shear/compression DOFs are excluded, evaluate **rotational C0–C7 kinematics, ligament/capsule strain envelopes, and protective reflex latencies** rather than shear S-curve translation.
3. **Superimposed Voluntary Head-Turn + Unexpected Trunk Perturbation:**
   - Command an active `±35°–45°` voluntary yaw or pitch maneuver and inject an unexpected `AP` or `Lateral` trunk impulse mid-trajectory.
   - Tests **fusimotor efference-copy cancellation**, cortical-vs-reflex blending without conflict lockup, and active-set ROM redistribution near physiological joint stops.
4. **Multi-Amplitude Perturbation Sweep (`0.5×`, `1.0×`, `2.0×`):**
   - Sweep Bode excitation amplitude across a `4×` dynamic range to confirm **Peterka (2002)**-consistent amplitude-dependent sensory reweighting (vestibular vs. proprioceptive dominance shift) and absence of unphysiological limit cycles.

### Deliverables
- **OOD Kinematic Corridor Overlay Plots** (Oblique Bode, Lateral/Rear Sled, Voluntary+Perturbation superposition).
- **Amplitude-Reweighting Gain/Phase Curve (`0.5×`–`2.0×`)** & zero-abort stability verification log.

---

## 4. Visual / Oculomotor Loop (EO vs. EC) & Scene-Depth State Estimation

### Motivation
Currently, only vestibular (`Schneider15VestibularAfferent`) and proprioceptive (`Ia`/`II`/`Ib`, capsules) streams drive head stabilization (`FixationController` is disabled during Bode/sled benchmarks). In real humans, **Eyes-Open (`APEO`, visual fixation)** versus **Eyes-Closed (`LatEC`)** stabilization differs specifically because **retinal slip / optic flow** and **eye-in-head efference copy** provide a low-frequency, drift-free inertial reference and modulate vestibulo-ocular / vestibulo-collic gains.

### Retinal Slip & Scene-Depth State Estimation Theory
For a stationary world fixation point at distance $D$ along the unit gaze direction $\hat{\mathbf{g}}$ in eye/world coordinates, the instantaneous angular **retinal slip** velocity $\dot{\mathbf{u}}$ (orthogonal to $\hat{\mathbf{g}}$) satisfies:

$$\dot{\mathbf{u}} \approx -\boldsymbol{\omega}_{\text{eye,world}} \times \hat{\mathbf{g}} - \frac{1}{D}\,\mathbf{v}_{\text{eye,world}}^{\perp}$$

where $\boldsymbol{\omega}_{\text{eye,world}} = \boldsymbol{\omega}_{\text{head,world}} + \boldsymbol{\omega}_{\text{eye,head}}$ and $\mathbf{v}_{\text{eye,world}}^{\perp} = (\mathbf{I}_3 - \hat{\mathbf{g}}\hat{\mathbf{g}}^\top)\,\mathbf{v}_{\text{eye,world}}$ is the linear translation velocity of the eye orthogonal to the line of sight.

This induces a fundamental architectural split for state estimation:
1. **Rotational Retinal Slip is Depth-Independent:** For pure head/trunk yaw or tilt (`YawMA`, pitch/roll), $-\boldsymbol{\omega}_{\text{eye,world}} \times \hat{\mathbf{g}}$ does **not** depend on target distance $D$ — only on the known eye-in-head velocity efference copy $\boldsymbol{\omega}_{\text{eye,head}}$ (from [`FixationController`](../FixationController_plugin/FixationController.h)).
2. **Translational Retinal Slip Scales as $1/D$ (Motion Parallax):** During `APEO` / `LatEC` trunk translations, $\mathbf{v}_{\text{eye,world}}^{\perp}$ enters weighted by $1/D$. Thus, **full 3D SLAM / environment mapping is NOT required**; the state estimator only needs a **minimal scalar fixation-depth belief $\hat{D}$** (plus a quasi-stationary scene prior) fused into the $\mathrm{SE}_2(3)$ Mahony observer innovation!

#### Three Complementary Sources for Scalar Depth Belief $\hat{D}$
- **Binocular Vergence Geometry (`FixationController`):** Vergence angle $\theta_v$ between left/right eye optical axes directly observes $D \approx b / (2 \tan(\theta_v/2))$ for interpupillary baseline $b$ at near-to-mid distances (`0.3–4 m`).
- **Task / Experimental Context Prior:** Known viewing distance (e.g., laboratory visual target at $D = 1.5\text{ m}$, or optical infinity $\hat{D} \to \infty$ for horizon fixation).
- **Online Otolith–Visual Cross-Calibration:** Discrepancy between high-pass otolith linear velocity estimate $\hat{\mathbf{v}}_{\text{oto}}^{\perp}$ and translational retinal slip continuously updates $1/\hat{D}$ (while detecting non-stationary visual scenes when otolith and visual innovations conflict).

### Required Protocols & Tests
1. **True EO vs. EC Bode Comparison (`APEO` vs. `EC`):**
   - Enable visual retinal-slip fusion in $\mathrm{SE}_2(3)$ Mahony + [`FixationController`](../FixationController_plugin/FixationController.h) and quantify low-frequency (`0.15–1.5 Hz`) `APEO` gain/phase improvement under Eyes-Open fixation compared directly against identical Eyes-Closed trials.
2. **Viewing-Distance Scaling ($D = 0.5\text{ m}$ vs. $2.0\text{ m}$ vs. $\infty$):**
   - Verify automatic $1/\hat{D}$ modulation of translational VOR/VCR stabilization during linear seat perturbations without manual gain switching.
3. **Moving-Room / Visual-Vestibular Conflict Falsification Test:**
   - Oscillate the virtual visual target / surround while the trunk remains stationary; confirm realistic low-frequency postural entrainment at small amplitudes followed by graceful **Peterka (2002)** inverse-variance down-weighting of vision as conflict magnitude grows (avoiding runaway visual pursuit).

### Deliverables
- **EO vs. EC Bode & Retinal-Slip Error Curves** quantifying visual stabilization contribution.
- **Depth-Scaling ($1/\hat{D}$) & Moving-Room Conflict Response Plots**.

---

## 5. Recommended Execution Order Across Project Milestones

| Milestone Stage | Analyses Executed | Primary Purpose |
| :--- | :--- | :--- |
| **Post-TRUBA `< 2,800` (Pre-QP Removal)** | **Analysis 1** (19-block LOO ablation & FIM) | Identify redundant subsystems/parameters to prune before removing the 20-DOF QP solver. |
| **Post-QP Removal & Post-Visual Fusion** | **Analysis 4** (EO/EC visual-depth loop) | Validate retinal-slip + scalar depth belief $\hat{D}$ fusion on `APEO` vs. `EC`. |
| **Frozen Continuous Publication Baseline** | **Analyses 1, 2, 3, 4** (Full zero-retuning suite) | Complete peer-review validation package (Parsimony, Human EMG, OOD Sled/3D, EO/EC Vision). |
| **NEST SNN Co-Simulation** | Re-run **Analyses 2 & 3** on SNN controller | Verify spiking implementation ([`nest_future_spiking_phenomena.md`](nest_future_spiking_phenomena.md)) matches continuous EMG & OOD generalization. |
