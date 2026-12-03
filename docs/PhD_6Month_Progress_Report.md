# Six-Month PhD Progress Report
## Neuromuscular Control of a 3D Musculoskeletal Head–Neck System: Iterative Development, Lessons Learned, and Current Benchmarks

**Student:** Utku Oğuzman  
**Date:** November 30, 2026  

---

## 1. Executive Summary

Over the past six months, this research progressed from an initial 6-DOF, coordinate-coupled OpenSim neck model driven by per-axis Euler-angle (`pitch`/`roll`/`yaw`) control loops to a **coordinate-free ($\mathrm{SO}(3)$), 20-DOF, 96-muscle, 79-ligament neuro-biomechanical head–neck control system**. Throughout this development, the controller has operated under a strict **zero-ground-truth rule**: all internal beliefs about head orientation, velocity, and posture are inferred exclusively from simulated semicircular canals, otoliths, muscle spindles, Golgi tendon organs, and articular ligaments across realistic axonal conduction delays.

Rather than proceeding purely through parameter optimization, progress was driven by repeatedly testing the model across new behavioral tasks, diagnosing where it broke, and—equally importantly—**replacing earlier solutions even after they appeared to work** whenever closer neurophysiological, perceptual, or biomechanical inspection exposed an unrealistic shortcut. This report summarizes that step-by-step progression, beginning briefly with the early foundations and gradually adding technical and quantitative detail for the more recent musculoskeletal, control, and robustness milestones.

---

## 2. Early Foundations: Stable Simulation, Honest Sensing, and First Sagittal Results

### 2.1 Getting the Plant and Sensors Running Reliably
The initial phase focused on assembling a numerically stable 72-muscle, 6-DOF musculoskeletal neck plant in OpenSim 4.6 together with custom C++ sensory plugins (semicircular canals, otoliths, and Mileusnic muscle spindles). Early attempts using standard explicit integration and rational Padé delay approximations repeatedly diverged or produced high-frequency ringing on sharp inputs due to fast vestibular poles and stiff muscle–tendon dynamics. Moving the vestibular and muscle models to implicit/semi-implicit integration and replacing Padé delays with an exact continuous interpolation buffer resolved these instabilities and established a clean foundation for closed-loop testing.

### 2.2 The Zero-Ground-Truth Commitment and 3D State Estimation
A central modeling choice made early in the project was to forbid the controller from accessing simulator ground-truth kinematics. This immediately exposed an instructive estimation challenge: raw biological mechanoreceptors do not report clean angles or velocities—they naturally carry phase lead to help fast reflexes overcome axonal (`10–40 ms`) and muscle (`30–50 ms`) delays. Feeding raw phase-leading vestibular firing straight into an attitude estimator caused substantial drift and phase distortion.

To resolve this, each sensory organ was separated into two functional streams:
- **A fast reflex stream** preserving raw phase-leading irregular vestibular and primary (`Ia`) spindle dynamics;
- **A central estimation stream** inverting regular canal, regular otolith, and fusimotor-compensated spindle dynamics before fusing them in a 3D orientation observer on $\mathrm{SO}(3)$ (Mahony complementary filter).

Three further estimation lessons emerged during this stage:
1. **Asynchronous sensory delays:** Vestibular cues reach the brainstem (`~2 ms`) earlier than cervical proprioceptive cues (`~7 ms`). Aligning both streams to a common present time via short-horizon prediction removed inter-modal phase conflict.
2. **Somatogravic ambiguity ($\mathbf{f} = \mathbf{a} - \mathbf{g}$):** Because otoliths cannot separate tilt from linear acceleration, horizontal trunk motion was initially misread as head tilt. Smoothly down-weighting otolith reliability whenever specific force deviated from $1g$—relying more heavily on proprioception and canals during acceleration—suppressed false tilt under a $2g$ linear pulse to `0.0011°` while keeping static 3D tilt error at `0.06°`.
3. **Removing a working but redundant observer:** An Extended State Observer (ESO) was initially added to track gravity and external disturbances, but testing showed it duplicated and fought the cortical integral term; it was removed cleanly.

### 2.3 First Sagittal Pitch Calibration and the Pull-Only Muscle Trap
When calibrating sagittal pitch stabilization against human anterior–posterior (`APEO`) frequency-response data (`0.3–8 Hz`, Happee et al., 2017), two physical mechanisms surfaced that governed every later design choice:

- **Pull-only rectification of high-frequency spikes:** Early delay compensators used second-order derivatives that amplified `5–8 Hz` noise. Because muscles are unidirectional (pull-only), high-frequency bipolar torque spikes were half-wave rectified into a large DC co-contraction bias and head whip. Requiring every reflex filter to be **strictly proper** (rolling off at high frequencies with zero direct feedthrough) eliminated this blow-up immediately.
- **Tonic resting EMG vs. cortical gravity preload:** Initially, the head's resting forward weight (`+4.24 N·m`) was supported by preloading the cortical integrator. Because descending commands acted through averaged upper/lower neck moment arms, this left the upper and lower cervical joints unbalanced and prone to S-buckling. Replacing the cortical preload with individualized per-muscle resting activations constrained inside published human upright-sitting EMG bands (`1.0–2.5% MVC` superficial flexors/infrahyoids, `2.0–4.0%` deep flexors/suprahyoids, `2.0–5.0%` superficial extensors, and `3.0–7.0%` deep extensors and spindle-rich suboccipitals) held all resting joint accelerations near zero while allowing the cortex to initialize cleanly at zero.

This phase also clarified how the nervous system partitions stabilization across frequency: cortical and tonic otolith control below `0.6 Hz`, phasic otoliths near `0.75 Hz`, spinal cervico-collic stretch reflexes (`CCR`) shaping the `1–2 Hz` mid-band knee, semicircular canals damping `2–5 Hz`, and proper lead zeros governing `5–8 Hz` phase.

---

## 3. Expanding to 3D Stabilization, Voluntary Motion, and High-G Impacts

### 3.1 What Failed in Roll and Yaw — and Why Two Working Shortcuts Were Abandoned
Applying lateral (`LatEC`, coronal roll) and axial (`YawMA`, yaw) perturbations (Happee et al., 2023) to the pitch-calibrated controller immediately revealed cross-axis failures: low-frequency roll was overly rigid (`+114°` phase error at `0.12 Hz`), high-frequency yaw response collapsed, and uniform stretch-reflex weights triggered a **`13.5 Hz` lateral clonus**.

Inspection of the muscle activation traces showed that the clonus was driven by Hill-type **activation–deactivation asymmetry** ($\tau_{\text{act}} \approx 10\text{–}15\,\text{ms}$ vs. $\tau_{\text{deact}} \approx 40\,\text{ms}$) interacting with the `3:1` sagittal strength advantage of posterior extensors over anterior flexors: rapid oscillatory input (`~50 Hz`) produced a tetanic ratchet. Introducing physiological sensory recruitment thresholds (taming the steep near-zero slope of Mileusnic spindles) and decoupling directional extensor/flexor dominance eliminated the clonus.

During this stage, two working engineering approaches were deliberately retired:
1. **Regime-gated per-axis switching:** Early 3-axis tuning achieved strong scores by detecting whether a perturbation was lateral or axial and toggling parameter overrides. Because a real human neck must handle simultaneous 3D perturbations and voluntary turns with one neural circuit, all regime gating was removed.
2. **Linearized 6-DOF frequency-domain surrogate optimization:** An analytical 6-DOF, 72-muscle linearized surrogate (`surrogacy/`) was built to accelerate parameter search (`~5 s` per run). However, pull-only muscle rectification and nonlinear spindle viscosity repeatedly caused the nonlinear OpenSim model to diverge from linearized predictions. Instead of adding heuristic patches to the surrogate, we accelerated the C++ controller directly (`AVX2` vectorization, zero-heap hot loop) and moved to physics-in-the-loop parallel optimization on the TRUBA HPC cluster.

### 3.2 Unifying Passive Posture, Voluntary Sweeps, C1 Shift, and Frontal Sled Impacts
To eliminate discrete mode switches across behaviors, we introduced a single continuous **urgency / alertness scalar** ($u \in [-1, +1]$): $u = -1$ yields pure passive biomechanics, $u = -0.75$ reproduces relaxed/unaware human sled posture, $u = 0$ represents alert reflex-only posture (identically zero voluntary torque for passive Bode benchmarks), and $u > 0$ smoothly engages voluntary tracking and impact bracing.

- **Voluntary 3D (`±50°` Pitch/Yaw, `±35–40°` Roll) & C1 Horizontal Glide:** Adding a smooth 3rd-order trajectory planner and referencing spinal stretch reflexes to the delayed planned trajectory prevented stretch reflexes from opposing voluntary turns and enabled pure horizontal head protraction/retraction (`±1.5–2 cm`) with level gaze. Pushing voluntary yaw to `±50°` also exposed a mechanical artifact in the base OpenSim anatomy (excessive passive tethering in the posterior digastric muscle and overly tight artificial joint stops), which was corrected alongside Panjabi `C1–C2` neutral-zone compliance.
- **Zheng et al. (2021) / NBDL `2g` and `3g` Frontal Sleds:** Testing the Bode-calibrated model under `2g–3g` frontal pulses exposed an immediate nonlinear failure: linear small-signal otolith gains flung the head backward (`-45° to -56°`). Adding smooth high-G reweighting and linear-below-knee torque saturation aligned relaxed flexion cleanly inside human NBDL corridors (`37.5°` at `2g`, `45.9°` at `3g`) while preserving an unconditional 3-axis Bode score of **`5,514 pts`** (`APEO 2,270`, `LatEC 2,401`, `YawMA 843`).

---

## 4. Discovering Missing Spinal & Osteoligamentous Physiology

Although the `5,514`-point Bode score and NBDL sled kinematics appeared strong, closer examination of *splenius capitis* activation during alert `2g/3g` impacts exposed an artificial **two-peak burst separated by a `128 ms` cleft**, rather than the smooth unimodal activation reported by Zheng et al. (2021). Torque decomposition revealed that the ad-hoc high-G threshold cliff (`7.80 m/s²`) shut down phasic otolith drive too abruptly before semicircular canals and stretch reflexes rose, and removing an accompanying high-G pole clamp uncovered a `28 Hz` motor-pool ringing mode. A 40-generation TRUBA CMA-ES campaign confirmed that pure gain re-tuning could not resolve this cleanly without degrading lateral roll stability.

This diagnosis drove a targeted biophysical upgrade (Tier B) replacing ad-hoc clamps with established musculoskeletal and spinal mechanisms:

1. **Tendon-Equilibrated Cross-Bridge Short-Range Stiffness (SRS) & Thixotropy:** Following De Groote et al. (2017), actin–myosin cross-bridge elasticity was added inside every neck muscle. During small `3–8 Hz` postural perturbations (`< 1–2%` fiber strain), SRS provides **zero-delay elastic stabilization**, relieving excessive brainstem derivative gain demands; during large voluntary turns or `2g/3g` impacts, cross-bridges detach smoothly ($C^\infty$ yield) without impeding physiological range of motion.
2. **Repaired Derivative-Free Golgi Tendon Organ (`Ib`) Reflex:** Auditing the dormant Lin & Crago (2002) GTO code uncovered six defects (stale cached values, negative-log numerical risk, and a stiff 4-state differentiator). It was rewritten as an exact derivative-free 2-state realization (`0.05%` analytical match) scaled to each muscle's peak isometric force.
   - *Anatomical course correction:* Initially, we implemented a 216-state spinal "Reference GTO" mirroring the reference muscle spindle to subtract voluntary tendon force. Reviewing spinal neuroanatomy (Fournier et al., 1983; Pierrot-Deseilligny & Burke, 2012) highlighted a key distinction: unlike muscle spindles ($\gamma$-fusimotor control), **GTOs have zero efferent innervation** and no spinal forward-model subtraction. We therefore removed all 216 spinal reference states and replaced them with textbook descending voluntary presynaptic gating (PAD), deferring ascending `Ib` force reafference cancellation to cerebellar pathways.
3. **Renshaw Cell Recurrent Inhibition:** Adding a strictly proper `2 ms` disynaptic Renshaw loop (`15–35 ms` decay) naturally damped `15–35 Hz` motor-pool ringing without ad-hoc brainstem clamps.
4. **67 Kuo et al. (2019) Bilinear Rate-Dependent Ligaments & Capsular Reflexes:** Replaced purely linear intervertebral bushings with anatomically routed nonlinear cervical ligaments featuring physiological toe regions and `15 ms` protective ligamento-muscular reflexes.
5. **Tier-1 Biological Sensorimotor Noise Bank:** Implemented a smooth `200 Hz` $C^2$ cubic B-spline Ornstein–Uhlenbeck noise bank across every sensory channel (regular/irregular canals and otoliths, `Ia`/`II` spindles, `Ib` GTOs, and 4-channel ligament mechanoreceptors) plus Harris–Wolpert **Signal-Dependent Motor Noise (`SDN`)** (`3.5% CV` scaled inversely with $\sqrt{F_{\max}}$ to reflect smaller motor-unit pools in deep neck muscles). Multi-seed testing on TRUBA (`110` runs) completed with `0` aborts.

---

## 5. Two Major Architectural Redesigns: Coordinate-Free Control & the 20-DOF Spine

Even after the 6-DOF, 19-subsystem model performed reliably across all suites, two deeper structural limitations remained:
1. Controller gains were still indexed by arbitrary Euler axes (`roll`, `pitch`, `yaw`), limiting anatomical generality;
2. OpenSim kinematic couplers (`CoordinateCouplerConstraint`) rigidly tied the seven cervical vertebrae together into 6 effective DOFs, hiding real segmental instability and intervertebral load sharing.

Both were replaced directly from first principles.

### 5.1 Zero-RPY Intrinsic $\mathrm{SO}(3)$ Covariant Tensor Control
Every `roll`, `pitch`, and `yaw` gain name and axis branch was eliminated from the C++ controller and XML definitions. At initialization, the controller performs automatic kinematic topology discovery and pulls back four **covariant physical tensors** directly from Simbody in the neutral anatomical frame:
$$\mathcal{B} = \bigl\{\mathbf{I}_3(q),\;\mathbf{K}_{g,3}(q),\;\mathbf{K}_{\text{disc},3}(q),\;\mathbf{G}_{\mu,3}(q)\bigr\}$$
representing skull inertia, gravitational load stiffness, passive osteoligamentous stiffness, and muscle leverage capacity. All brainstem (`VCR`), spinal (`CCR`), and cortical impedance laws are formulated intrinsically as scalar invariants multiplying $\mathcal{B}$—augmented by horizontal Schur complements separating vertical gravity stabilization from lateral/axial axes, coordinate-invariant Tucker/SVD muscle synergy projections, and Riemannian critical damping via Denman–Beavers matrix square roots. On the 6-DOF Kuo-ligament plant with all 19 subsystems active, this coordinate-free formulation achieved `< 5,000` on all three Bode axes (`APEO 4,790`, `LatEC 4,695`, `YawMA 4,537`) with zero per-axis code paths.

### 5.2 Uncoupling All 20 Cervical DOFs and Fixing Dynamic Nullspace Leaks
Removing all kinematic couplers produced an uncoupled **20-DOF cervical spine** (`HYOID_HeadNeckNeural_Model_Kuo20DOF.osim`) equipped with **96 neck muscles** (`72` HYOID + `24` deep segmental multifidus fascicles, all carrying SRS), **79 ligaments** (`67` Kuo ligaments + `12` annulus fibrosus discs), and `8` missing-axis bushings.

Much like moving from a single-rigid-body foot model to a true multi-segment osteoligamentous foot arch, uncoupling the vertebrae immediately exposed real segmental mechanics—intervertebral S-buckling, `C2–C6` zigzag modes, and multi-joint load redistribution—and revealed a subtle mathematical bug in our earlier controller:
- Our nullspace anti-buckling and C1-shift projector had been using an unweighted Euclidean pseudoinverse, which leaked **`188.9 rad/s²`** of dynamic angular acceleration onto the skull whenever lower vertebrae accelerated.
- Upgrading to **Khatib's inertia-weighted dynamically consistent nullspace projector** ($\mathbf{N}_1^\top = \mathbf{I}_d - \mathbf{J}_\omega^\top \boldsymbol{\Lambda}_1 \mathbf{J}_\omega \mathbf{M}_d^{-1}$) reduced attitude acceleration leak from `188.9 rad/s²` to **`3.96e-11 rad/s²`**, establishing a clean **4-priority Operational Space Control hierarchy**:
  1. **Priority 1 — 3D Attitude or Torsion-Free $S^2$ Gaze:** Tracks 3D skull orientation or sightline direction with zero axial torsion (`1.11e-16 N·m`, Donders' law).
  2. **Priority 2 — Nullspace C1 Shift & Active-Set ROM Sharing:** Executes horizontal protraction/glide and joint-limit load redistribution inside $\ker(\mathbf{J}_1)$ (e.g., clamping `C0–C1` automatically shifts `-18.35°` smoothly onto `C2–C7`).
  3. **Priority 3 — Intersegmental Anti-Buckling:** Restores internal spinal curvature toward minimum passive elastic energy ($\mathbf{K}_{\text{disc}}$), maintaining a positive static Euler column buckling margin ($\lambda_{\min} = +13.27\,\text{N}\cdot\text{m/rad}$) and suppressing `C2–C6` zigzag collapse by `~30–32%`.
  4. **Priority 4 — Isometric Co-Contraction:** Elevates antagonist preload (`+0.147` mean activation, boosting SRS) inside the zero-torque muscle nullspace with `2.14e-16 N·m` net torque leak.

To guarantee every layer behaves according to analytical or biophysical specifications in isolation, we also built a **34-block functional unit-test suite** (`unit_tests/`, currently **`34/34` blocks and `102/102` assertions passing**), including a coordinate-free **12D/17D Linear-in-the-Parameters Adaptive RLS** subclass verified to reduce multisine error by `-63.6%` within 4 iterations and compensate an unexpected `+1.5 kg` eccentric helmet plus `35%` muscle fatigue (`-35.2%` late RMS drop) while remaining inside a certified stability cone.

---

## 6. Biological Noise Investigation, 5-Seed Verification, and Current Benchmarks

When full biological sensor and motor noise (including 4-channel ligament mechanoreceptor noise) was turned on for the 20-DOF model on a single random seed, lateral roll (`LatEC`) Bode error spiked **`+230.5%`** (`2,297 → 7,592 pts`). Rather than artificially raising stimulus amplitude—which would distort nonlinear ligament and spindle responses—spectral inspection revealed that the controller itself was stable: at `0.12 Hz`, Happee's lateral trunk excitation is small enough that spontaneous single-trial sway aliases into the `0.12 Hz` Fourier bin, inflating single-trial variance without biasing the underlying transfer function.

Following Happee et al.'s actual human-experiment averaging protocol, we ran a complete **83-simulation 5-seed benchmark on TRUBA (`job 7109206`, 40 CPUs, `22.3 min`, `0/83` aborts)** using the latest cooperative 20-DOF champion (`kuo20_coop_unified_champion.json`, `2026-11-30`), pairing every noiseless benchmark with 5 independent noisy seeds (`42, 101, 202, 303, 404`, `noise_scale = 1.0`) and computing the **5-seed complex Ensemble FRF** ($H_{\text{ens}}$) and **5-seed ensemble trajectories**:

| Benchmark Element | Evaluation Method | Noiseless | 5-Seed Noisy | % Change | Verified Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **APEO Pitch Bode** (`15.8 s`) | 5-seed complex `EnsFRF` | `6,367.33` | `6,381.85` | **`+0.23%`** | Coherence $\bar{\gamma}^2 = 0.9975$, `r_v = 0.854` (`total = 6,396.86`) |
| **LatEC Roll Bode** (`15.8 s`) | 5-seed complex `EnsFRF` | `2,527.15` | `2,576.43` | **`+1.95%`** | Coherence $\bar{\gamma}^2 = 0.9307$, `r_v = 0.954` (single-seed mean `6,911.6`) |
| **YawMA Yaw Bode** (`15.8 s`) | 5-seed complex `EnsFRF` | `4,238.36` | `4,125.90` | **`-2.65%`** | Coherence $\bar{\gamma}^2 = 0.9989$, `r_v = 0.945` (`total = 4,313.53`) |
| **C2–C6 Anti-Buckling** (`0.65 s`) | 5-seed mean | `30.07%` | `26.95%` | **`-10.38%`** | `-3.12` percentage points on single short zigzag pulse |
| **Voluntary 3D Mean SS Err.** (`18 s`) | 5-seed ensemble trace | `2.494°` | `2.418°` | **`-3.05%`** | Pitch `1.69°`, Roll `0.27°`, Yaw `5.29°`; inter-trial SD `0.336°` |
| **Voluntary Max Crosstalk** | 5-seed ensemble trace | `11.72°` | `9.90°` | **`-15.53%`** | Coupled yaw during rapid `±35°` roll reversals |
| **C1 Shift Mean Error** (`4` cases) | 5-seed mean | `0.2245 cm` | `0.2210 cm` | **`-1.54%`** | Skull tilt remains `1.45°` (`+4.78%`) across AP/Lat glides |
| **2G Sled ($u=+1$) Peak Flex.** | 5-seed mean | `18.11°` | `17.88°` | **`-1.25%`** | Braced frontal impact |
| **3G Sled ($u=0$) Peak Flex.** | 5-seed mean | `45.93°` | `45.60°` | **`-0.72%`** | Reflex-only flexion **inside NBDL `40–47°` human corridor** |
| **3G Sled ($u=+1$) Peak Flex.** | 5-seed mean | `26.18°` | `25.97°` | **`-0.82%`** | Braced frontal impact (`-43%` reduction vs. `u = 0`) |
| **3G *Splenius Capitis* Peak** | 5-seed mean | `0.573` | `0.579` | **`+0.98%`** | Matches Zheng et al. (2021) human `3g` peak (`~0.60`) |

All regenerated vector figures and these 5-seed benchmarks were assembled into the `90 × 110 cm` conference poster ([open_research_day_2026_poster_v2.html](open_research_day_2026_poster_v2.html) / [ORD2026_Poster_90x110cm.pdf](ORD2026_Poster_90x110cm.pdf)), which has now been presented.

### Summary of Working Solutions Deliberately Replaced Along the Way

| Earlier Working Approach | Reason for Replacing It | Replacement Implemented |
| :--- | :--- | :--- |
| Cortical gravity preload & ESO | Averaged upper/lower moment arms invited S-buckling; contradicted resting EMG | Per-muscle resting co-contraction within 4 human cervical `%MVC` EMG bands |
| Regime-gated axis tuning | Artificial mode switching incompatible with simultaneous 3D motion | Single unconditional parameter set across all tasks |
| Linearized 6-DOF MIMO surrogate | Pull-only muscle rectification and nonlinear spindles diverged from linearization | AVX2 C++ acceleration + direct TRUBA HPC evaluation + online LIP RLS |
| High-G threshold cliffs & 216-state spinal Reference-GTO | Cliffs caused `128 ms` *splenius* cleft; GTOs lack efferent innervation in spinal anatomy | Peripheral LN saturation + Hill-4 reweighting + SRS + Renshaw + descending PAD GTO gating |
| Per-axis RPY controller (`5,514 pts`) | Euler-labeled gains lack geometric invariance across anatomies | Zero-RPY intrinsic $\mathrm{SO}(3)$ covariant tensor network |
| 6-DOF coupled spine (`< 5,000` all axes) | Kinematic couplers masked real segmental buckling and load sharing | Uncoupled 20-DOF / 96-muscle / 79-ligament spine + Khatib $\mathbf{N}_1^\top$ OSC |
| Single-seed noise evaluation | Stochastic low-frequency sway inflated single-trial variance (`+230%`) | Happee-consistent 5-seed complex `EnsFRF` & ensemble trajectory averaging (`+1.95%`) |

---

## 7. Next Six Months & Interdisciplinary Alignment

Four concrete gaps remain open from the 20-DOF transition and define the next stage of the thesis:

1. **Replacing the Runtime QP Solver (Immediate Next Step):** Mapping 20-DOF cervical wrenches onto 96 pull-only muscles currently relies on a 35-iteration Semismooth-Newton Cholesky QP at every timestep. While accurate as an engineering oracle (`0.00%` torque error), it is not spinal neurobiology. Because the dual QP objective is smooth and strictly convex, its exact KKT optimum is the stable equilibrium of a **preconditioned continuous spinal premotor ODE** (Lamina VII propriospinal interneurons driven by recurrent Renshaw + GTO `Ib` feedback, using resting muscle leverage normalization computed once at initialization—zero loops and zero runtime inversions). We will implement this behind an A/B toggle, benchmark it directly against the QP across all 34 unit tests and 5-seed suites (adding 3D directional feedforward or Goldfarb's inner activation loop only if high-frequency `7.93 Hz` phase requires it), and then remove the runtime QP permanently.
2. **Targeted Plant v2 Biomechanical Refinements:** `APEO` on the uncoupled 20-DOF spine currently stands at `6,397 pts` (vs. our `< 2,800` goal) and `±50°` voluntary yaw retains a `~5.3°–7.8°` steady-state offset. Adding posterior cervical muscle wrapping surfaces/pulleys (preventing long extensor bowstringing at extreme angles), differentiating slow-twitch deep stabilizers from fast-twitch superficial movers, and adding missing deep rotators (`rotatores`, `rectus capitis anterior/lateralis`) will address these gaps mechanically before final optimization.
3. **Four Zero-Retuning Publication Validation Studies (`must_have_publication_analyses.md`):**
   - **Parsimony & Identifiability:** A `19 × 4` leave-one-out subsystem ablation matrix and Fisher Information collinearity analysis to prune redundant parameters.
   - **Held-Out Human EMG Validation:** Zero-retuning evaluation of 360° polar directional EMG tuning (Vasavada et al., 2002; Blouin et al., 2007), sled EMG onset latencies (`50–90 ms` vs. `130–180 ms`; Siegmund et al., 2003, 2007), and EMG-to-head coherence across superficial, hyoid, and deep neck muscles.
   - **Out-of-Distribution Generalization:** Unseen `45°` oblique Bode perturbations, lateral and rear-end `2g–4g` sleds, active voluntary turns with unexpected impulses, and a `4×` amplitude sweep (`0.5×–2.0×`) to test Peterka-style sensory reweighting.
   - **Closed-Loop Visual–Vestibular Integration (`EO` vs. `EC`):** Fusing retinal slip and binocular vergence (via a minimal scalar fixation-depth belief $\hat{D}$) into the state estimator to reproduce Eyes-Open stabilization and moving-room visual–vestibular conflict down-weighting.
4. **OpenSim ↔ NEST Spiking Co-Simulation (`nest_future_spiking_phenomena.md`):** Once the continuous QP-free model passes these validations, transfer the deferred Tier-C plastic and contextual circuits (vestibular short-term synaptic depression, granule/Golgi divisive-shunting Bayesian reweighting, cerebellar Purkinje→fastigial reafference cancellation, and reticulospinal startle habituation) into closed-loop spiking co-simulation in NEST.

### Key Points for Committee Guidance
- **Neurophysiology & EMG:** Prioritizing which held-out cervical EMG signatures (polar tuning bandwidths, deep-vs-superficial co-contraction ratios, or multi-phase sled onset latencies) provide the strongest test as we transition from the runtime QP to continuous spinal premotor + Renshaw/`Ib` dynamics and slow/fast fiber heterogeneity.
- **Cognitive Science & Bayesian Integration:** Evaluating whether the upcoming closed-loop visual–vestibular ($\hat{D}$) and amplitude-reweighting (`0.5×–2.0×`) studies are best served by our lightweight precision-weighted $\mathrm{SO}(3)$ observer or by explicit online uncertainty/covariance propagation (and divisive-shunting normalization in NEST).
- **Multibody Biomechanics:** Reviewing the Plant v2 scope boundaries—adding posterior muscle wrapping and deep segmental rotators to the 20-DOF osteoligamentous chain while keeping translational intervertebral disc shear and 3D facet contact out of scope—for oblique and unseen lateral/rear impact benchmarks.

---

### Supporting Documentation
- Architecture & derivations: [neuromotor_control_architecture_c4.md](neuromotor_control_architecture_c4.md) · [control_loop_graduate_guide.md](control_loop_graduate_guide.md)
- Tuning diagnostics & Tier-A/B physiology: [Learned_Lessons_Along_the_Way.md](Learned_Lessons_Along_the_Way.md) · [tier_a_b_neurobiomechanical_plan.md](tier_a_b_neurobiomechanical_plan.md)
- Testing, validation & NEST roadmap: [unit_tests/README.md](../unit_tests/README.md) · [must_have_publication_analyses.md](must_have_publication_analyses.md) · [nest_future_spiking_phenomena.md](nest_future_spiking_phenomena.md)
- ORD 2026 Poster & 5-seed metrics: [open_research_day_2026_poster_v2.html](open_research_day_2026_poster_v2.html) · [ORD2026_Poster_90x110cm.pdf](ORD2026_Poster_90x110cm.pdf) · [kuo20_poster_5seed_metrics.json](../logs/kuo20_poster_5seed_metrics.json)
