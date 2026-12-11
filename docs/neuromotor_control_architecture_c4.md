# Engineering, Neurophysiological & Geometric Control Design Rationale

> [!IMPORTANT]
> **Interactive Explorers, Master Report & Print Poster (`coordinate_free` Branch)**  
> - 📊 **[Master Multi-Tab Report (`coordinate_free_master_report.html`)](../coordinate_free_master_report.html)** — Fresh Mahony $\mathrm{SE}_2(3)$, `< 5,000` 3-Axis Bode, Voluntary 3D, C1 Shift, `2g/3g` Sled & `33/33` TDD.  
> - 🖥️ **[Interactive Block Explorer (`neuromotor_block_explorer.html`)](../neuromotor_block_explorer.html)** — Updated Zero-RPY block diagrams, KaTeX equations & `[Derivation]` proofs.  
> - 🖼️ **[ORD 2026 Print Poster (`open_research_day_2026_poster.html`)](open_research_day_2026_poster.html)** — Self-contained `90 × 110 cm` poster.  
>
> *Reading Guide:* **Sections 1–8** cover the foundational biophysical receptors, delays, and C++ infrastructure; **Sections 9–11** document the pre-coordinate-free `C11` RPY-suffixed evolution; **Sections 12–14** document the finalized **Coordinate-Free (`Zero-RPY`) `< 5,000` Full Model, Phases 1–3 (`Kuo 20-DOF`, `4-Priority OSC`, `12D Adaptive RLS`), and Honest Diagnostic / Adaptive Controllability Audit**.

---

## 1. The Zero-Ground-Truth Rule & Dual-Stream Sensory Split

### 1.1 Strict Zero-Ground-Truth Constraint
Standard musculoskeletal controllers query the physics engine directly for joint coordinates (`q`), joint speeds (`u`), skull orientation in ground, or muscle lengths (`m.getLength(s)`). In our architecture, the Central Nervous System (CNS) operates under a **strict zero-ground-truth rule**:
- The controller, observers, and decoders have **zero access** to Simbody ground-truth joint angles (`pitch1..yaw2`), joint velocities, or muscle fiber kinematics.
- Every internal belief about 3D head orientation, angular velocity, linear acceleration, and neck posture is reconstructed strictly from peripheral biological mechanoreceptors:
  1. **6 Non-Orthogonal Semicircular Canals** (Regular & Irregular afferents; *Schneider et al., 2015*).
  2. **3D Otolith Maculae** (Utricle & Saccule Regular & Irregular afferents; *Schneider et al., 2015; Fernández et al., 1972; Happee et al., 2017*).
  3. **72 Intrafusal Muscle Spindles** (Primary `Ia` & Secondary `II` afferents with $\alpha\text{–}\gamma$ coactivation; *Mileusnic et al., 2006*).

### 1.2 Why Every Sensory Organ Splits into Reflex vs. Observer Streams
Biological mechanoreceptors are **not** pure kinematic sensors—evolution tuned their hair cells and intrafusal fibers to generate **phase lead** (velocity and acceleration sensitivity) so fast brainstem and spinal reflexes can compensate for axonal conduction delays ($10\text{–}15\,\text{ms}$) and Hill-type muscle excitation-contraction lag ($\sim 30\text{–}50\,\text{ms}$):
- **Fast Reflex Pathways (Subsystems 5 & 6):** Require the raw, phase-leading **Irregular** vestibular and **Primary `Ia`** spindle signals unaltered.
- **Central State Estimation (Subsystems 2, 3 & 4):** Feeding phase-leading, adaptation-distorted, or $\gamma$-biased signals into a kinematic observer corrupts 3D attitude integration. Therefore, **per-sensor Luenberger Observers** invert the peripheral dynamics of the **Regular** vestibular afferents and all **72 muscle spindles** *before* central multisensory fusion in the Mahony `SE_2(3)` Observer.

*(See **Top-Level Architecture**, **Subsystem 2**, and **Subsystem 3** in [`docs/neuromotor_simulink_explorer.html`](https://raw.githack.com/utkuoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/Harpee2017/docs/neuromotor_simulink_explorer.html) for the interactive signal routing).*

---

## 2. Qualitative & Quantitative Verification of the Mahony Observer & Its Augmentations Against Ground Truth

To validate that the CNS can accurately reconstruct 3D skull kinematics without simulator ground truth, each stage of the estimation pipeline was benchmarked against Simbody ground truth under seated harmonic horizontal perturbations ($1.11\,\text{Hz}$, steady-state window $2.40\text{–}4.20\,\text{s}$):

### 2.1 Progressive Augmentation Rationale
1. **Canal Luenberger Augmentation (`s2_luen_scc`):** Raw semicircular canal firing exhibits a $+15^\circ\text{ to }+35^\circ$ phase lead ($r = +0.5589$, $\text{RMSE} = 10.41\,\text{deg/s}$ vs. true $\boldsymbol{\omega}_{\text{head}}$). Passing the mid-band normalized Regular canal signal through its exact biproper pole-zero inverse reduces velocity RMSE by **$6.8\times$** (to $1.53\,\text{deg/s}$, $r = +0.9897$, amplitude ratio $0.999$).
2. **72-Spindle Luenberger + $6\times 72$ Cervical Jacobian Augmentation (`s3_luen` & `s3_dec`):**
   - Subtracting the descending fusimotor ($\gamma_{\text{dyn}}, \gamma_{\text{stat}}$) efference copy per muscle prevents voluntary/reflex contractions from being misinterpreted as external neck stretch.
   - Decoding across all **6 independent cervical coordinates** (`[pitch1, pitch2, roll1, roll2, yaw1, yaw2]`) via $\mathbf{K}_{6\text{DOF}} = -(J_6 J_6^\top + \lambda I_6)^{-1} J_6$ before summing upper + lower pairs eliminates **intervertebral S-shape buckling cross-talk** (where horizontal seat acceleration flexes the lower neck `pitch1` while extending the upper neck `pitch2`), achieving $r = +0.9982$ ($\text{RMSE} = 0.916^\circ$).
3. **Two-Stage Multisensory Smith Predictor (`s4_smith`) + Sync-to-Now Innovation Blocks (`s4_oto` & `s4_prop`):**
   - Vestibular afferents arrive at the brainstem at $\tau_{\text{vest}} = 2\,\text{ms}$ (CN VIII), whereas cervical proprioceptive afferents arrive at $\tau_{\text{prop}} = 7\,\text{ms}$ (dorsal columns).
   - **Stage 1 — Multisensory Smith Predictor (`s4_smith`, immediately after Inputs `1:`, `2:`, and `3:`):** Forward-predicts all three delayed sensory streams across their respective nerve delays to **present time ($t$)** using each stream's derivative-free rate/speed estimate:
     1. **Channel 1 (Canal Angular Velocity, $2\,\text{ms} \to \text{NOW } t$):** $\tilde{\boldsymbol{\omega}}_{\text{Luen}}(t) = \hat{\boldsymbol{\omega}}_{\text{Luen}}(t - 2\,\text{ms}) + \tau_{\text{vest}}\,\hat{\boldsymbol{\alpha}}_{\text{Luen}}(t - 2\,\text{ms})$, where $\hat{\boldsymbol{\alpha}}_{\text{Luen}} = \dot{\mathbf{x}}_{\text{Luen,scc}}$ is the exact state derivative of the Subsystem 2 Canal Luenberger Observer.
     2. **Channel 2 (Otolith Gravity UP Unit Vector, $2\,\text{ms} \to \text{NOW } t$):** $\tilde{\mathbf{u}}_{\text{meas}}(t) = \text{normalize}\bigl(\mathbf{u}_{\text{meas}}(t - 2\,\text{ms}) - \tau_{\text{vest}}(\boldsymbol{\omega}_{\text{head}}(t - 2\,\text{ms}) \times \mathbf{u}_{\text{meas}}(t - 2\,\text{ms}))\bigr)$ via Poisson's rotating-frame kinematic equation.
     3. **Channel 3 (Proprioceptive Head-in-Space Posture, $7\,\text{ms} \to \text{NOW } t$):** $\tilde{\boldsymbol{\theta}}_{\text{prop}}(t) = \boldsymbol{\theta}_{\text{prop}}(t - 7\,\text{ms}) + \tau_{\text{prop}}\,\hat{\boldsymbol{\omega}}_{\text{prop}}(t - 7\,\text{ms})$ using $\hat{\boldsymbol{\omega}}_{\text{prop}} = \boldsymbol{\omega}_{\text{trunk}} + \hat{\boldsymbol{\omega}}_{\text{neck}}$ (`est_neck_speed` from Subsystem 3).
   - **Stage 2 — Pure Innovation Blocks at NOW ($t$) (`s4_oto` & `s4_prop`):**
     - **Otolith Gravity Innovation (`s4_oto`):** $\mathbf{e}_{\text{oto}}(t) = \tilde{\mathbf{u}}_{\text{meas}}(t) \times \bigl(\hat{R}^\top(t)\,\mathbf{e}_y\bigr)$.
     - **Proprioceptive Attitude Innovation (`s4_prop`):** $\mathbf{e}_{\text{prop}}(t) = \hat{R}^\top(t)\bigl(\tilde{\boldsymbol{\theta}}_{\text{prop}}(t) - \hat{\boldsymbol{\theta}}_{\text{Mahony}}(t)\bigr)$.

### 2.2 Quantitative Benchmark Table (Pre-Otolith Upgrade Baseline)

| Estimator / Augmentation Stage | Simbody Ground Truth Range | CNS Reconstructed Range | RMSE | Correlation ($r$) | Amplitude Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw Semicircular Canal Velocity (`deg/s`)** | `[-29.84, +19.75]` | `[-28.67, +19.17]` | `10.409 deg/s` | `+0.5589` | `1.078` |
| **+ Canal Luenberger Inverse (`deg/s`)** | `[-29.84, +19.75]` | `[-29.13, +20.16]` | **`1.530 deg/s`** | **`+0.9897`** | **`0.999`** |
| **+ 72-Spindle Luenberger & 6-DOF Decoder (`deg`)** | `[-3.94°, +11.03°]` | `[-5.57°, +10.60°]` | **`0.916°`** | **`+0.9982`** | **`1.043`** |
| **+ Full Smith-Compensated Mahony Fusion (`deg`)** | `[-3.94°, +11.03°]` | `[-4.31°, +10.13°]` | **`0.719°`** | **`+0.9997`** | **`0.963`** |

> [!NOTE]
> **Scheduled Verification Update:** Following the upgrade of the Subsystem 2 Otolith organs to the 2-stage **Schneider et al. (2015) / Happee et al. (2017)** model and its exact **2-Stage Minimum-Phase Otolith Luenberger Observer** (Section 3.1 below), we will re-run the standalone ground-truth verification suite to log the updated steady-state and transient metrics across all 6 perturbation frequencies.

---

## 3. Sensory Transfer Function Modifications & Realizations

Directly implementing published transfer functions from frequency-domain neurophysiology papers in a stiff, time-delayed multibody ODE solver (`SemiExplicitEuler2`) can cause severe numerical instability if the transfer functions are improper or lack passband calibration. Below are the exact modifications we made and why.

### 3.1 Otolith Organs: Why Schneider (2015) / Happee (2017) Over Zheng (2021) & Our Biproper Realization
In the literature, two primary macaque otolith transfer function families appear in head-neck models:
1. **Zheng et al. (2021) / Fernández & Goldberg (1976 Part III):** Fitted only over $0\text{–}2\,\text{Hz}$ centrifugal force rotations using a $10\,\text{s}$ adaptation time constant ($\tau_A = 10\,\text{s}$) and a $16\,\text{ms}$ macular lag pole ($\tau_M = 0.016\,\text{s}$). Above $1.6\,\text{Hz}$, the Regular otolith transfer function acts as a low-pass filter ($\tau_B = 9\,\text{ms} < \tau_M = 16\,\text{ms}$), attenuating high-frequency head perturbations ($2.45\text{–}7.93\,\text{Hz}$).
2. **Happee et al. (2017, Appendix Eq. 3 & Fig. 9):** Fitted simultaneously to **Schneider, Jamali, Carriot, Chacron & Cullen (2015)** naturalistic macaque recordings across **$0.5\text{–}20\,\text{Hz}$** and **Fernández, Goldberg & Abend (1972)** static tilt at **$0\,\text{Hz}$**—the exact same experimental lab and frequency band ($0.3\text{–}8\,\text{Hz}$) as our semicircular canal model (*Schneider et al., 2015*).

However, Happee et al. (2017, Eq. 3) wrote the high-frequency hair-cell lead as $\dfrac{(1 + a s)^2}{1 + b s}$, which is **improper** (numerator degree 3 over denominator degree 2) and requires differentiating noisy finite-difference linear acceleration to compute linear jerk $\dot{\mathbf{a}}_{\text{lin}}$. To make this model 100% safe for time-domain ODE integration and Luenberger inversion, we formulate the otolith pathway in three stages (detailed interactively in **Subsystem 2** of [`docs/neuromotor_simulink_explorer.html`](https://raw.githack.com/utkuoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/Harpee2017/docs/neuromotor_simulink_explorer.html)):

- **1st-Order Taylor/Padé Biproper Macular Realization (Zero Jerk Differentiation):**  
  We replace the improper quadratic numerator $(1 + a s)^2 = 1 + 2a s + a^2 s^2$ with its first-order Taylor/Padé phase-matched linear lead $(1 + \tau_1 s)$ where $\tau_1 = 2a$, yielding a strictly **biproper 2-stage cascade** (degree 2 over degree 2):
  $$H_{\text{oto}}(s) = G_{\text{pass,oto}}\,\underbrace{\left(\frac{\alpha + c s}{1 + c s}\right)}_{\text{Stage 1: Adaptation }(\alpha = k_0/k)}\,\underbrace{\left(\frac{1 + \tau_1 s}{1 + b s}\right)}_{\text{Stage 2: Biproper Lead-Lag }(\tau_1 = 2a)}$$
  - **Regular Otoliths (`s2_otolith_reg`):** $k_0 = 37.4\,\text{spk/s/g}$, $k_{\text{reg}} = 66.0\,\text{spk/s/g}$ ($\alpha_{\text{reg}} = 0.5667$), $c_{\text{reg}} = 1.0\,\text{s}$, $\tau_{1,\text{reg}} = 2a_{\text{reg}} = 27.6\,\text{ms}$, $b_{\text{reg}} = 17.5\,\text{ms}$.
  - **Irregular Otoliths (`s2_otolith_irr`):** $k_0 = 37.4\,\text{spk/s/g}$, $k_{\text{irr}} = 245.0\,\text{spk/s/g}$ ($\alpha_{\text{irr}} = 0.1527$), $c_{\text{irr}} = 0.25\,\text{s}$, $\tau_{1,\text{irr}} = 2a_{\text{irr}} = 27.2\,\text{ms}$, $b_{\text{irr}} = 7.0\,\text{ms}$.
- **Mid-Frequency Passband Normalization (`1 / G_pass,oto`, No $B^{-1}$ Required):**  
  Unlike the 6 non-orthogonal semicircular canals, the utricular and saccular maculae already span the 3 orthogonal skull axes ($X_H, Y_H, Z_H$), so $R_W^H(t) = (R_H^W(t))^\top$ requires **no $3\times 3$ spatial matrix inverse $B^{-1}$**. Instead, the Vestibular Nuclei divide the CN VIII spike rates ($\text{imp/s}$) by their SI mid-frequency passband sensitivities ($G_{\text{pass,oto,reg}} = 66.0 / 9.81 = 6.7278\,\text{(imp/s)/(m/s}^2\text{)}$ and $G_{\text{pass,oto,irr}} = 245.0 / 9.81 = 24.9745\,\text{(imp/s)/(m/s}^2\text{)}$) to recover unit-gain physical specific force ($\text{m/s}^2$) in the physiological passband.
- **Exact 2-Stage Minimum-Phase Otolith Luenberger Observer (`s2_luen_oto`):**  
  Because both zeros of $H_{\text{oto,reg}}(s)$ lie strictly in the open left-half plane ($s = -1/\tau_{1,\text{reg}} = -36.23\,\text{rad/s}$ and $s = -\alpha_{\text{reg}}/c_{\text{reg}} = -0.5667\,\text{rad/s}$), the Regular otolith is **minimum-phase**. Our 2-stage Luenberger observer inverts *both* the macular lead-lag and the adaptation operator:
  $$H_{\text{Luen,oto}}(s) = \left(\frac{1 + c_{\text{reg}} s}{\alpha_{\text{reg}} + c_{\text{reg}} s}\right)\left(\frac{1 + b_{\text{reg}} s}{1 + \tau_{1,\text{reg}} s}\right) \implies \tilde{H}_{\text{oto,reg}}(s)\,H_{\text{Luen,oto}}(s) \equiv 1$$
  This restores the full unattenuated **$1.0g$ ($9.81\,\text{m/s}^2$) static gravity vector at DC ($\omega = 0$)** for the Mahony Observer, with all 18 otolith + observer states initialized at their exact $+1g$ upright equilibrium at $t = 0$ ($\dot{\mathbf{x}}(0) = \mathbf{0}$).

### 3.2 Semicircular Canals: Derivative-Free Partial Fractions & Passband Calibration
The 2nd-order *Schneider et al. (2015)* canal transfer function $H(s) = k \frac{s(1 + \tau_1 s)}{(1 + \tau_c s)(1 + \tau_2 s)}$ is biproper (degree 2 over degree 2). To evaluate it in C++ without differentiating angular velocity $\boldsymbol{\omega}_{\text{head}}$, we decompose $H(s)$ via partial fractions into a direct feedthrough $d = \frac{k \tau_1}{\tau_c \tau_2}$ plus two strictly-proper first-order low-pass states (`s2_scc_irr` and `s2_scc_reg` in [`docs/neuromotor_simulink_explorer.html`](https://raw.githack.com/utkuoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/Harpee2017/docs/neuromotor_simulink_explorer.html)). After $B^{-1}$ spatial reconstruction, each stream is divided by its mid-frequency passband gain $G_{\text{pass}} = \frac{k \tau_1}{\tau_c}$ ($0.436629$ for Regular, $0.950526$ for Irregular) before the Regular stream enters the biproper Canal Luenberger inverse $H_{\text{Luen,scc}}(s) = \frac{1 + \tau_{2,\text{reg}} s}{1 + \tau_{1,\text{reg}} s}$.

### 3.3 Why We Use an Exact Continuous Ring Buffer Instead of a Padé Delay Approximation
Rational Padé approximations of transport delays $e^{-s\tau}$ introduce non-minimum-phase right-half-plane zeros that cause artificial phase distortion and high-frequency ringing on discontinuous or high-bandwidth signals.
- **In Time-Domain Simulation (`HeadNeckNeuralController.cpp`):** We avoid Padé delay approximations entirely by maintaining a continuous sliding `std::deque<std::pair<double, HistoryRecord>>` ring buffer (`top_hist` in [`docs/neuromotor_simulink_explorer.html`](https://raw.githack.com/utkuoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/Harpee2017/docs/neuromotor_simulink_explorer.html)) and reconstructing any delayed signal $s(t - \tau)$ via exact bracketed linear interpolation (`std::lower_bound`).
- **In Offline Pre-Screening (`surrogacy/optimize_surrogate.py`):** We evaluate exact frequency-domain complex exponentials $e^{-j\omega\tau}$ directly at the 6 test frequencies, likewise avoiding Padé approximation error.

---

## 4. Neurophysiological Rationale for the 5-Delay Causal Decomposition

Every delay parameter in the controller is anchored to human neuroanatomical path lengths and myelinated axonal conduction velocities, decomposed into **5 physical segment delays** whose sums reproduce the three experimental closed-loop reflex latencies ($\text{VCR} = 10\,\text{ms}$, $\text{CCR} = 15\,\text{ms}$, $\text{Cortical} = 40\,\text{ms}$):

| Delay Symbol | Value | Anatomical Pathway & Myelinated Fiber Type | Literature Basis |
| :--- | :---: | :--- | :--- |
| **`τ_vest`** | **`2.0 ms`** | **CN VIII Vestibular Afferent (Scarpa's Ganglion $\to$ Vestibular Nuclei & Nodulus, Input to Sub 4 & Sub 5):** ~1.5–2 cm intracranial path along thick myelinated bipolar vestibular fibers + 1 synaptic delay. | *Goldberg et al. (2012); Cullen (2012)* |
| **`τ_prop`** | **`7.0 ms`** | **Shared Cervical Proprioceptive Afferent (`C1–C8` Spindles/DRG $\to$ Sub 4 Cuneocerebellar & Sub 6 Dorsal Horn CCR):** Fast Group Ia/II ($80\text{–}120\,\text{m/s}$) afferent entry into the C1–C8 dorsal horn (`Sub 6` CCR filters with $0\,\text{ms}$ extra internal delay) and dorsal-column ascent to the External Cuneate Nucleus / Cerebellar Nodulus (`Sub 4`). | *Gandevia & Burke (1992); Peterson et al. (1985)* |
| **`τ_asc`** | **`20.0 ms`** | **Ascending Cerebellothalamocortical Delay (Sub 4 $\to$ VL/VA Thalamus $\to$ M1 Cortex, Input 2 to Sub 1):** First half of the $40\,\text{ms}$ transcortical loop conducting the fused 3D head attitude and angular velocity estimate to Primary Motor Cortex M1. | *Pruszynski & Scott (2012); Happee et al. (2017)* |
| **`τ_desc` & `+10 ms` Forward Model** | **`12.0 ms`** (`-12 ms → -2 ms` at Sub 5) | **Unified Descending Pyramidal Delay (M1 $\to$ Sub 5 Brainstem VN & Sub 7 Spinal QP):** Because the final $8\,\text{ms}$ execution latency is credited to Subsystem 7 (`τ_spinal = 8 ms`), M1 uses a single unified descending delay $\tau_{\text{desc}} = 20 - 8 = 12\,\text{ms}$ for both `voluntary_torque[3]` to `Sub 7` ($12 + 8 = 20\,\text{ms}$ total descending) and the efference copy to `Sub 5` (where a $+10\,\text{ms}$ **Cerebellar Forward Predictor** advances $t - 12\,\text{ms}$ to $t - 2\,\text{ms}$ so all three VCR comparators match $\tau_{\text{vest}} = 2\,\text{ms}$). | *Cullen (2012, Trends Neurosci.); Roy & Cullen (2004, J. Neurosci.); Brooks & Cullen (2013, 2014, Curr. Biol.)* |
| **`τ_spinal`** | **`8.0 ms`** (`τ_vcr - τ_vest`) | **Shared Spinal QP/Pool & Ventral Root Execution Delay (Output of Sub 7 $\to$ 72 Muscles):** Placed inside Subsystem 7 after the Active-Set QP Synergy Solver and Lamina IX Motoneuron Pool Sum, $\tau_{\text{spinal}} = 8.0\,\text{ms}$ accounts for C1–C8 premotor interneuron recruitment, $\alpha/\gamma$-motoneuron integration, and ventral-root axonal conduction to the 72 muscle endplates—simultaneously completing the **VCR loop** ($2 + 8 = 10\,\text{ms}$), **CCR loop** ($7 + 0 + 8 = 15\,\text{ms}$), and **Cortical loop** ($20 + 12 + 8 = 40\,\text{ms}$). | *Watson & Colebatch (1998); Forbes et al. (2013, 2018); Happee et al. (2017)* |

---

## 5. Why the VCR & CCR Reflex Transfer Functions Are Formulated This Way

*(Click **Subsystem 5 (VCR)**, **Subsystem 6 (Spinal CCR Filters)**, and **Subsystem 7 (Active-Set QP & Motoneuron Pool)** in [`docs/neuromotor_simulink_explorer.html`](https://raw.githack.com/utkuoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/Harpee2017/docs/neuromotor_simulink_explorer.html) to inspect the state-space realizations and `[Derivation]` cards).*

### 5.1 Center-Frequency Normalized Lead-Lag (`H_sc(s)` and `H_ccr(s)`)
Both the Semicircular Canal VCR filter (`H_sc`) and the Spinal CCR stretch reflex filter (`H_ccr`) must provide a phase-lead zero $z < p$ around $1\text{–}8\,\text{Hz}$ to cancel the $\sim 35\,\text{ms}$ phase lag of Hill-type muscle activation dynamics (*Peng, Hain & Peterson, 1996*).
- **Problem with Standard Parameterization $K\frac{s+z}{s+p}$:** Changing the lead ratio $r_{\text{lead}} = z / p$ shifts the DC gain by $r_{\text{lead}}$, strongly coupling gain and phase in the optimizer.
- **Our Solution (Geometric Center-Frequency Normalization):** We parameterize both filters by $r_{\text{lead}} = z/p \in (0, 1]$ and divide by $\sqrt{r_{\text{lead}}}$:
  $$H_{\text{sc}}(s) = \frac{K_{\text{sc}}}{\sqrt{r_{\text{lead,sc}}}}\,\frac{s + z_{\text{sc}}}{s + p_{\text{sc}}}, \qquad H_{\text{ccr}}(s) = \frac{k_p}{\sqrt{r_{\text{lead,ccr}}}}\,\frac{s + z_{\text{ccr}}}{s + p_{\text{ccr}}}$$
  At the geometric center frequency $\omega_m = \sqrt{z p}$ (where maximum phase lead occurs), the magnitude is **identically $|H(j\omega_m)| = K$**, completely decoupling reflex gain $K$ from phase lead $r_{\text{lead}}$ during CMA-ES search.

### 5.2 Matched-Adaptation Gravity Cancellation & 1-State Strictly-Proper Phasic Otolith LPF (`H_phas(s)`, $D = 0$)
Unlike `H_sc` (driven by smooth $C^1$ canal angular velocity) and `H_ccr` (driven by smooth $C^1$ spindle firing), the Phasic Otolith VCR pathway (`s5_phas`) is driven by the Irregular Otolith gravitoinertial force $\hat{\mathbf{f}}_{\text{oto,irr}}(t - 2\,\text{ms})$ (`s2_otolith_irr`, *Schneider et al., 2015; Happee et al., 2017*):
1. **Why Gravity Cancellation Uses the Matched Irregular Adaptation Operator $H_{\text{adapt,irr}}(s)$ (`s5_eff_phas`):** Because Subsystem 2's Irregular Otolith passes $\mathbf{f}_{\text{GIF}} = \mathbf{a}_{\text{lin},H} - \mathbf{g}_H$ through Stage 1 Adaptation $H_{\text{adapt,irr}}(s) = \frac{\alpha_{\text{irr}} + c_{\text{irr}} s}{1 + c_{\text{irr}} s}$ ($\alpha_{\text{irr}} = 37.4/245.0 = 0.152653$, $c_{\text{irr}} = 0.25\,\text{s}$), its steady-state gravity component is $-\alpha_{\text{irr}}\mathbf{g}_H$ ($1.498\,\text{m/s}^2$) rather than $-1.000\,\mathbf{g}_H$ ($9.81\,\text{m/s}^2$). Filtering the delayed gravity projection $\hat{\mathbf{g}}_H(t - 2\,\text{ms}) = \bigl(\hat{R}_H^W(t - 2\,\text{ms})\bigr)^\top\mathbf{g}_W$ through the exact same adaptation operator $H_{\text{adapt,irr}}(s)$ ensures that static and dynamic head tilts cancel identically to $0.0\,\text{m/s}^2$ across all frequencies, while preserving the Irregular Otolith's adaptation zero ($c_{\text{irr}} = 0.25\,\text{s}$) and $27.2\,\text{ms}$ hair-cell phase lead ($\tau_{1,\text{irr}} = 27.2\,\text{ms}, b_{\text{irr}} = 7.0\,\text{ms}$) on true linear acceleration $\mathbf{a}_{\text{lin},H}$.
2. **Why `H_phas(s)` Is a 1-State Strictly-Proper Central LPF ($D = 0$):** Because Subsystem 2 (`s2_otolith_irr`) already embeds the biological irregular otolith adaptation zero and $27.2\,\text{ms}$ hair-cell phase lead, adding a second central lead zero in Subsystem 5 would double-count peripheral adaptation/lead. Instead, `H_phas(s)` is formulated as a clean 1-state strictly-proper central low-pass filter ($D = 0$, identical in form to `H_ton(s)`):
   $$H_{\text{phas}}(s) = \frac{K_{\text{phas}}\,p_{\text{phas}}}{s + p_{\text{phas}}}, \qquad \dot{\mathbf{x}}_{\text{phas}} = -p_{\text{phas}}\,\mathbf{x}_{\text{phas}} + \mathbf{u}_{\text{phas}}, \qquad \boldsymbol{\tau}_{\text{phas}} = K_{\text{phas}}\,p_{\text{phas}}\,\mathbf{x}_{\text{phas}}$$
   Keeping $D = 0$ prevents $1\,\text{ms}$ piecewise-constant finite-difference acceleration steps from feeding directly into `computeControls` and guarantees unconditional high-frequency stability across the $10\,\text{ms}$ VCR loop delay.

### 5.3 Voluntary-Gated Sherrington Reciprocal Inhibition & Intervertebral S-Buckling
Because the 3-DOF descending QP torque allocator (`s7_qp` in Subsystem 7) averages upper and lower cervical moment arms ($r_{\text{pitch},i} = \tfrac{1}{2}(r_{\text{p1},i} + r_{\text{p2},i})$), descending cortical and VCR torques control only total head-on-trunk angle ($\text{pitch}_1 + \text{pitch}_2$) and have **zero controllability** over the internal intervertebral S-buckling mode ($\text{pitch}_1 - \text{pitch}_2$).
- Per-muscle spinal stretch reflexes (CCR, `s6_ccr` & `s6_rect` in Subsystem 6) across all 72 muscles provide the sole active stabilization of individual cervical joints (`pitch1` vs. `pitch2`).
- Therefore, presynaptic Sherrington reciprocal inhibition (`s7_recip` in Subsystem 7 of [`docs/neuromotor_simulink_explorer.html`](https://raw.githack.com/utkuoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/Harpee2017/docs/neuromotor_simulink_explorer.html)) is gated by the voluntary trajectory activity gate ($g_{\text{vol}} \in [0, 1]$): during quiet posture or external seat perturbations ($g_{\text{vol}} = 0$), all 72 muscles retain $100\%$ bilateral anti-buckling CCR stiffness; during active voluntary head turns ($g_{\text{vol}} \to 1$), antagonist stretch reflexes are smoothly suppressed so they do not resist the movement.

### 5.4 Physiological Sensory & Synaptic Recruitment Thresholds (Soft Deadzones)
Biological mechanoreceptors and central reflex synapses do not transmit arbitrarily small micro-fluctuations; they exhibit well-characterized perceptual and synaptic recruitment thresholds. In [`HeadNeckNeuralController.cpp`](../HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp), each reflex and observer afferent channel passes through a continuous soft deadzone operator $\mathcal{D}_{\text{th}}(v) = \operatorname{sign}(v)\max\bigl(0,\,|v| - v_{\min}\bigr)$ (preserving $100\%$ of the marginal sensitivity slope $\partial\mathcal{D}_{\text{th}}/\partial v = 1$ above threshold):
1. **Semicircular Canal Angular Velocity Threshold ($\omega_{\min,\text{scc}} = 0.005\,\text{rad/s} \approx 0.29^\circ/\text{s}$):** Matches human rotational velocity perception and Vestibulo-Ocular / Vestibulo-Collic Reflex recruitment thresholds (*Benson et al., 1989; Grabherr et al., 2008; Valko et al., 2012*).
2. **Otolith Linear Acceleration Threshold ($a_{\min,\text{oto}} = 0.020\,\text{m/s}^2 \approx 2.0\,\text{cm/s}^2 \approx 0.002\,g$):** Matches human utricular and saccular linear oscillation detection thresholds (*Benson et al., 1986; Gianna et al., 1996*).
3. **Tonic Spatial Tilt Threshold ($\theta_{\min,\text{tilt}} = 0.002\,\text{rad} \approx 0.11^\circ$):** Matches static graviceptive tilt discrimination sensitivity (*Fernández et al., 1972*).
4. **Primary Spindle Stretch & Spinal Ia Synaptic Recruitment Threshold ($\Delta\text{Ia}_{\min} = 0.5\,\text{imp/s}$):** Matches mammalian spinal Ia-motoneuron EPSP recruitment thresholds (*Matthews, 1972; Burke et al., 1983; Hasan, 1983*). Because the *Mileusnic et al. (2006)* intrafusal $\text{bag}_1$ fiber has fractional power-law viscosity $|\dot{\tilde{L}}|^{0.3}$ whose small-signal slope is $\sim 25\times$ steeper near zero velocity ($\epsilon = 10^{-4}$), this $0.5\,\text{imp/s}$ threshold prevents sub-threshold micro-tremor from exciting high-gain spinal stretch reflex loops during quiet standing.

---

## 6. Per-Muscle Literature-Centered 6-DOF Equilibrium Co-Contraction & Incremental Active-Set QP

### 6.1 Why Each of the 72 Muscles Has a Unique Literature-Centered Co-Contraction Floor ($u_{\min,i}$) & How Resting Equilibrium Is Initialized
In upright human sitting, the skull's center of mass lies anterior to the upper (`C0–C2`) and lower (`C2–T1`) cervical pivots, creating a continuous forward gravitational flexion moment ($\approx +1.47\,\text{Nm}$ at `pitch1` and $+2.77\,\text{Nm}$ at `pitch2`, totaling $+4.24\,\text{Nm}$).
- **Why Gravity Trim Is Embedded in Per-Muscle Co-Contraction Rather Than a Cortical PID Preload ($I_\theta(0) = 0$):** Pre-loading an artificial $t = 0$ torque into the cortical PID integrator ($I_\theta(0) \ne 0$) forces the 3-DOF QP solver to distribute static gravity support using an averaged sagittal moment arm $r_{\text{pitch},i} = \tfrac{1}{2}(r_{\text{p1},i} + r_{\text{p2},i})$, which cannot simultaneously balance `pitch1` and `pitch2` and leaves the intervertebral column prone to S-buckling. Instead, the biological CNS supports the resting weight of the head through **tonic postural co-contraction** across all 72 neck muscles, allowing the cortical task integrator and voluntary filter states to initialize cleanly at zero ($I_\theta(0) = 0$, $\boldsymbol{\tau}_{\text{vol}}(0) = \mathbf{0}$).
- **Why Co-Contraction Is Computed Per Muscle Inside Human EMG `%MVC` Literature Ranges:** Human cervical EMG studies during relaxed upright sitting (*Keshner et al., 1989; Mayoux-Benhamou et al., 1994; Boyd-Clark et al., 2001, 2002; Falla et al., 2004*) establish four functional resting activation bands:
  1. **Group 1 — Superficial Flexors & Infrahyoid Straps (`1.0% – 2.5% MVC`, center `1.75%`):** Sternocleidomastoid (`stern_mast`, `cleid_mast`, `cleid_occ`), anterior scalene (`scalenus_ant`), and infrahyoids (`Sterno_hyoid`, `SternoThyroid`, `Omo_hyoid`). Kept near EMG silence so their long anterior moment arms do not pull the head into flexion or compress the airway.
  2. **Group 2 — Deep Cervical Flexors, Middle/Posterior Scalenes & Suprahyoids (`2.0% – 4.0% MVC`, center `3.00%`):** Longus capitis (`long_cap_sklc4`), longus colli (`long_col_c1c5`, `long_col_c1thx`, `long_col_c5thx`), middle/posterior scalenes (`scalenus_med`, `scalenus_post`), and suprahyoids (`digastric_ant`, `digastric_post`, `Geniohyoid`, `Mylohyoid_Ant`, `Mylohyoid_Post`, `Stylohyoid_Lat`, `Stylohyoid_Med`). Form an active prevertebral guy-wire sleeve that flattens cervical lordosis and stabilizes individual vertebral segments.
  3. **Group 3 — Superficial Multi-Articular Extensors (`2.0% – 5.0% MVC`, center `3.50%`):** Upper trapezius (`trap_cl`, `trap_acr`), splenius capitis & cervicis (`splen_cap_sklc6`, `splen_cap_sklthx`, `splen_cerv_c3thx`), semispinalis capitis (`semi_cap_sklc5`, `semi_cap_sklthx`), and levator scapulae (`levator_scap`). Share the anti-gravity extension moment across the full cervical column while leaving $\ge 95\%$ capacity for dynamic reflexes.
  4. **Group 4 — Deep Cervical Extensors & Suboccipital Triangle (`3.0% – 7.0% MVC`, center `5.00%`):** Semispinalis cervicis (`semi_cerv_c3thx`), cervical erector spinae (`longissi_cap_sklc6`, `longissi_cerv_c4thx`, `iliocost_cerv_c5rib`), and the `C0–C2` suboccipital triangle (`rectcap_post_maj`, `rectcap_post_min`, `obl_cap_sup`, `obl_cap_inf`). Possess the highest muscle-spindle density in the human body ($190\text{–}242\,\text{spindles/g}$; *Kulkarni et al., 2001*) and slow-twitch Type I fibers to provide the primary continuous anti-gravity extension trim.
- **6-DOF Multibody Equilibrium Centering Across All 72 Individual Muscles:** Because every muscle has a distinct 3D line of action, physiological cross-sectional area ($F_{\max,i}$), and force-length operating point—and because detailed anatomical models exhibit subtle sub-millimeter left/right attachment asymmetries (e.g., $0.96\,\text{mm}$ in the hyoid musculature of [`HYOID_HeadNeckNeural_Model_Detailed.osim`](../osim_files/HYOID_HeadNeckNeural_Model_Detailed.osim))—each of the 72 muscles is assigned its own unique baseline excitation $u_{\min,i}$ inside its literature `%MVC` band by solving the bounded minimum-norm centering problem:
  $$\min_{\mathbf{u}_{\min}} \sum_{i=1}^{72} \bigl(u_{\min,i} - u_{\text{center},i}\bigr)^2 \quad \text{s.t.} \quad \ddot{\mathbf{q}}_{6\text{DOF}}(\mathbf{u}_{\min}) = \begin{bmatrix}\ddot{q}_{\text{pitch1}} & \ddot{q}_{\text{pitch2}} & \ddot{q}_{\text{roll1}} & \ddot{q}_{\text{roll2}} & \ddot{q}_{\text{yaw1}} & \ddot{q}_{\text{yaw2}}\end{bmatrix}^\top = \mathbf{0}, \quad u_{\text{low},i} \le u_{\min,i} \le u_{\text{high},i}$$
  This places every muscle well inside its human EMG literature interval while zeroing all 6 cervical joint accelerations at $t = 0$ to machine precision ($|\ddot{q}_k(0)| < 10^{-11}\,\text{rad/s}^2$).

| Literature Group & `%MVC` Range | Muscle Pair (`R` / `_L`) | Right $u_{\min,i}$ (`%MVC`) | Left $u_{\min,i}$ (`%MVC`) | Anatomical Role at Upright Equilibrium |
| :--- | :--- | :---: | :---: | :--- |
| **Group 1: Superficial Flexors & Infrahyoids**<br>Literature: **`1.0% – 2.5% MVC`**<br>*(Center: `1.75%`)* | `stern_mast` / `stern_mast_L`<br>`cleid_mast` / `cleid_mast_L`<br>`cleid_occ` / `cleid_occ_L`<br>`scalenus_ant` / `scalenus_ant_L`<br>`Sterno_hyoid` / `Sterno_hyoid_L`<br>`SternoThyroid` / `SternoThyroid_L`<br>`Omo_hyoid` / `Omo_hyoid_L` | `1.376%`<br>`1.402%`<br>`1.411%`<br>`1.454%`<br>`1.391%`<br>`1.396%`<br>`1.404%` | `1.389%`<br>`1.406%`<br>`1.418%`<br>`1.443%`<br>`1.389%`<br>`1.391%`<br>`1.405%` | Minimal anterior flexion pull (`~1.4% MVC`) prevents downward head nod while maintaining gentle bilateral coronal/axial guy-wire tension. |
| **Group 2: Deep Cervical & Suprahyoid Flexors**<br>Literature: **`2.0% – 4.0% MVC`**<br>*(Center: `3.00%`)* | `long_cap_sklc4` / `long_cap_sklc4_L`<br>`long_col_c1thx` / `long_col_c1thx_L`<br>`long_col_c1c5` / `long_col_c1c5_L`<br>`long_col_c5thx` / `long_col_c5thx_L`<br>`scalenus_med` / `scalenus_med_L`<br>`scalenus_post` / `scalenus_post_L`<br>`digastric_post` / `digastric_post_L`<br>`digastric_ant` / `digastric_ant_L`<br>`Geniohyoid` / `Geniohyoid_L`<br>`Mylohyoid_Post` / `Mylohyoid_Post_L`<br>`Mylohyoid_Ant` / `Mylohyoid_Ant_L`<br>`Stylohyoid_Lat` / `Stylohyoid_Lat_L`<br>`Stylohyoid_Med` / `Stylohyoid_Med_L` | `3.540%`<br>`2.955%`<br>`3.349%`<br>`2.987%`<br>`3.268%`<br>`3.174%`<br>`2.577%`<br>`3.511%`<br>`3.584%`<br>`3.534%`<br>`3.570%`<br>`3.267%`<br>`3.271%` | `3.540%`<br>`2.950%`<br>`3.344%`<br>`2.982%`<br>`3.252%`<br>`3.165%`<br>`2.603%`<br>`3.522%`<br>`3.579%`<br>`3.542%`<br>`3.592%`<br>`3.272%`<br>`3.276%` | Centered right around `2.6%–3.5% MVC`; stabilizes the anterior vertebral column against `pitch1`/`pitch2` S-buckling and compensates sub-millimeter L/R hyoid path asymmetries (`roll1=roll2=yaw1=yaw2=0`). |
| **Group 3: Superficial Extensors**<br>Literature: **`2.0% – 5.0% MVC`**<br>*(Center: `3.50%`)* | `trap_cl` / `trap_cl_L`<br>`trap_acr` / `trap_acr_L`<br>`splen_cap_sklc6` / `splen_cap_sklc6_L`<br>`splen_cap_sklthx` / `splen_cap_sklthx_L`<br>`splen_cerv_c3thx` / `splen_cerv_c3thx_L`<br>`semi_cap_sklc5` / `semi_cap_sklc5_L`<br>`semi_cap_sklthx` / `semi_cap_sklthx_L`<br>`levator_scap` / `levator_scap_L` | `2.220%`<br>`3.914%`<br>`2.328%`<br>`2.565%`<br>`4.870%`<br>`2.211%`<br>`2.310%`<br>`4.949%` | `2.216%`<br>`3.897%`<br>`2.331%`<br>`2.568%`<br>`4.864%`<br>`2.223%`<br>`2.316%`<br>`4.942%` | Upper-neck capitis extensors (`2.2%–2.6% MVC`) avoid over-extending `pitch2`, while lower-neck cervicis & scapular extensors (`3.9%–4.9% MVC`) support the heavier lower-cervical `pitch1` pivot. |
| **Group 4: Deep Cervical Extensors & Suboccipitals**<br>Literature: **`3.0% – 7.0% MVC`**<br>*(Center: `5.00%`)* | `semi_cerv_c3thx` / `semi_cerv_c3thx_L`<br>`longissi_cap_sklc6` / `longissi_cap_sklc6_L`<br>`longissi_cerv_c4thx` / `longissi_cerv_c4thx_L`<br>`iliocost_cerv_c5rib` / `iliocost_cerv_c5rib_L`<br>`rectcap_post_maj` / `rectcap_post_maj_L`<br>`rectcap_post_min` / `rectcap_post_min_L`<br>`obl_cap_sup` / `obl_cap_sup_L`<br>`obl_cap_inf` / `obl_cap_inf_L` | `6.950%`<br>`3.052%`<br>`6.877%`<br>`6.656%`<br>`3.052%`<br>`3.074%`<br>`3.201%`<br>`3.585%` | `6.942%`<br>`3.058%`<br>`6.869%`<br>`6.647%`<br>`3.054%`<br>`3.082%`<br>`3.212%`<br>`3.581%` | Deep lower-neck extensors (`semi_cerv`, `longissi_cerv`, `iliocost_cerv` at `6.6%–6.95% MVC`) carry the primary `C2–T1` (`pitch1`) anti-gravity load, while upper `C0–C2` suboccipitals (`3.05%–3.58% MVC`) finely trim `pitch2`. |

- **Why Extrafusal Muscle & Intrafusal Spindle States Are Initialized at Coactivation Equilibrium Before `equilibrateMuscles(state)`:**  
  At $t = 0$, every muscle $i$ receives baseline extrafusal command $u_{\min,i}$ and baseline fusimotor drive $\gamma_{\text{dyn},0,i} = 100\,K_{\gamma,\text{dyn}}\,u_{\min,i}$, $\gamma_{\text{stat},0,i} = 100\,K_{\gamma,\text{stat}}\,u_{\min,i}$. Before calling `model.equilibrateMuscles(state)`, we initialize:
  1. Each muscle's activation state $a_i(0) = u_{\min,i}$ so `equilibrateMuscles(state)` solves the exact Hill-type tendon-fiber force equilibrium ($\dot{l}_{M,i}(0) = 0$) at the upright posture.
  2. Both the peripheral spindle states (`spindle/dynamic_activation`, `spindle/static_activation`) and the CNS internal efference-copy states (`sp_fdyn_`, `sp_fstat_`) to their resting Hill saturation values:
     $$f_{\text{dyn},0,i} = \frac{\gamma_{\text{dyn},0,i}^2}{\gamma_{\text{dyn},0,i}^2 + 60^2}, \qquad f_{\text{stat},0,i} = \frac{\gamma_{\text{stat},0,i}^2}{\gamma_{\text{stat},0,i}^2 + 60^2}, \qquad f_{\text{chain},0,i} = \frac{\gamma_{\text{stat},0,i}^2}{\gamma_{\text{stat},0,i}^2 + 90^2} = \frac{4\,f_{\text{stat},0,i}}{9 - 5\,f_{\text{stat},0,i}}$$
     When `equilibrateMuscles(state)` invokes `Mileusnic06Spindle::computeInitialSpindleEquilibrium`, all three intrafusal fibers ($\text{bag}_1, \text{bag}_2, \text{chain}$) equilibrate their series sensory-polar tensions $T_j(0)$ at this exact coactivated resting state ($\dot{f}_j(0) = \dot{T}_j(0) = 0$), and the CNS efference copy subtracts only the **incremental** fusimotor bias $\Delta f_j(t) = \max(0, f_j(t) - f_{j,0})$ above the resting baseline rates $\text{Ia}_{0,i}, \text{II}_{0,i}$.

### 6.2 Incremental Active-Set Cholesky/LU QP Synergy Allocator ($\Delta u_i = u_{\alpha,i} - u_{\min,i}$)
Because the 72-muscle baseline co-contraction vector $\mathbf{u}_{\min}$ already supplies the exact 6-DOF static anti-gravity torque ($\sum_{i=1}^{72} A_{:,i} u_{\min,i} = \boldsymbol{\tau}_{\text{grav}}$), the descending task torque $\boldsymbol{\tau}_{\text{total}} = \text{clamp}(\boldsymbol{\tau}_{\text{vol}} + \boldsymbol{\tau}_{\text{vcr}}, -\boldsymbol{\tau}_{\max}, +\boldsymbol{\tau}_{\max})$ ($\boldsymbol{\tau}_{\max} = [150, 100, 100]^\top\,\text{N}\cdot\text{m}$) represents the **active corrective torque above upright equilibrium** ($\boldsymbol{\tau}_{\text{total}}(0) = \mathbf{0}$).
- Therefore, in [`HeadNeckNeuralController.cpp`](../HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2091-L2150), the Active-Set QP solves for the **incremental motor excitation** $\Delta u_i = u_{\alpha,i} - u_{\min,i} \in [0,\; 1 - u_{\min,i}]$ on top of the resting postural baseline:
  $$\min_{\Delta\mathbf{u}} \frac{1}{2}\|\Delta\mathbf{u}\|_2^2 \quad \text{s.t.} \quad A\,\Delta\mathbf{u} = \boldsymbol{\tau}_{\text{total}}, \quad 0 \le \Delta u_i \le 1 - u_{\min,i}, \qquad u_{\alpha,i} = u_{\min,i} + \Delta u_i$$
  where $A_{:,i} = J_{3,i}\,F_{\max,i} \in \mathbb{R}^{3\times 72}$.
- **Why Incremental Allocation Is Essential:** At rest ($\boldsymbol{\tau}_{\text{total}} = \mathbf{0}$), the unconstrained minimum-norm solution is identically $\Delta\mathbf{u} = \mathbf{0} \implies \mathbf{u}_\alpha = \mathbf{u}_{\min}$, preserving exact 6-DOF static equilibrium. When a perturbation demands corrective torque $\boldsymbol{\tau}_{\text{total}} \ne \mathbf{0}$, muscles whose moment arms oppose $\boldsymbol{\tau}_{\text{total}}$ clamp cleanly at $\Delta u_i = 0$ ($u_{\alpha,i} = u_{\min,i}$, contributing $0\,\text{Nm}$ to the incremental fixed torque $\boldsymbol{\tau}_{\text{fixed}}$), while synergistic agonists are recruited smoothly above $u_{\min,i}$ via the $3\times 3$ active-set Gram matrix $G_{\text{free}} = A_{\text{free}} A_{\text{free}}^\top + \lambda_{\text{QP}} I_3$ ($\lambda_{\text{QP}} = 10^{-3}$) in $\le 15$ micro-iterations.

### 6.3 Supraspinal-Only $\alpha\text{–}\gamma$ Coactivation (Why Segmental `Ia` CCR Bypasses $\gamma$-Motoneurons)
In Subsystem 7, the delayed extrafusal $\alpha$-motoneuron command (`ctrl_0`) sums both the supraspinal QP synergy excitation $u_{\alpha,i}$ and the segmental stretch reflex excitation $\gamma_{\text{inhib},i}\,u_{\text{ccr},i}$, whereas the dynamic and static fusimotor drives ($\gamma_{\text{dyn},i}, \gamma_{\text{stat},i}$) are computed **strictly from the delayed supraspinal QP excitation $u_{\alpha,\text{del},i}$**:
$$\text{ctrl}_{0,i}(t) = u_{\text{final},i}(t) = \text{clamp}\!\bigl(u_{\alpha,i}(t - \tau_{\text{spinal}}) + \gamma_{\text{inhib},i}(t - \tau_{\text{spinal}})\,u_{\text{ccr},i}(t - \tau_{\text{spinal}}),\; u_{\min,i},\; 1\bigr), \qquad \gamma_{\text{dyn/stat},i}(t) = 100\,K_{\gamma,\text{dyn/stat}}\,u_{\alpha,i}(t - \tau_{\text{spinal}})$$
As established in mammalian neurophysiology (*Hulliger, 1984; Burke et al., 1979*), monosynaptic `Ia` muscle spindle afferents project exclusively to homonymous $\alpha$-motoneurons and **never** make excitatory autogenetic connections onto $\gamma$-motoneurons. Driving $\gamma_{\text{dyn}}$ and $\gamma_{\text{stat}}$ solely from the supraspinal synergy $u_{\alpha,\text{del}}$ prevents a runaway positive-feedback loop ($\text{Ia} \uparrow \implies u_{\text{ccr}} \uparrow \implies \gamma \uparrow \implies \text{intrafusal tension} \uparrow \implies \text{Ia} \uparrow$).

---

## 7. Paradigm A 4-Zone Cervical Range of Motion (ROM) & Early-Abort Guard

### 7.1 The 4 Biomechanical Joint Zones
Calibrated against human cervical spine biomechanics (*White & Panjabi 1990; Dvorak et al. 1993; Vasavada et al. 1998; Nightingale et al. 2002, 2007*), passive joint resistance in [`HYOID_HeadNeckNeural_Model_Detailed.osim`](../osim_files/HYOID_HeadNeckNeural_Model_Detailed.osim) is structured into 4 zones:
1. **Zone I — Neutral Deadband ($0 \to 75\%$ Voluntary ROM):** Zero passive limit force ($F_{\text{limit}} = 0$). All physiological seated perturbation responses occur strictly inside this zone, governed purely by active neuromuscular control and intervertebral bushing elasticity.
2. **Zone II — $C^1$ Cubic Hermite Transition Zone ($75\% \to 100\%$ Voluntary ROM):** Smooth $C^1$ polynomial ramp where facet capsules and ligaments begin to engage.
3. **Zone III — Elastic Capsular Penetration Zone ($100\% \to 120\%$ Voluntary ROM):** High linear ligamentous stiffness ($K = 50\,\text{Nm/rad}$, damping $2.0$).
4. **Zone IV — Hard Bony Stop ($120\%$ Voluntary ROM):** Anatomical bony impingement and ligament failure threshold (*Nightingale et al., 2007*).

| Coordinate | Anatomical Segment | 100% Voluntary ROM | Zone I Deadband ($0 \to 75\%$ ROM) | Zone II Transition ($75\% \to 100\%$) | Zone IV Hard Stop ($120\%$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`pitch1`** | Lower Neck (`C2–T1`) | `[-16.0°, +24.0°]` | **`[-12.0°, +18.0°]`** | `5.0°` (`0.0873 rad`) | `[-19.2°, +28.8°]` |
| **`pitch2`** | Upper Neck (`C0–C2`) | `[-33.0°, +48.0°]` | **`[-24.75°, +36.0°]`** | `10.0°` (`0.1745 rad`) | `[-39.6°, +57.6°]` |
| **`roll1`** | Lower Neck (`C2–T1`) | `[-6.0°, +6.0°]` | **`[-4.5°, +4.5°]`** | `1.5°` (`0.0262 rad`) | `[-7.2°, +7.2°]` |
| **`roll2`** | Upper Neck (`C0–C2`) | `[-33.0°, +33.0°]` | **`[-24.75°, +24.75°]`** | `8.25°` (`0.1440 rad`) | `[-39.6°, +39.6°]` |
| **`yaw1`** | Upper Pivot (`C1–C2`) | `[-38.0°, +38.0°]` | **`[-28.5°, +28.5°]`** | `9.5°` (`0.1658 rad`) | `[-45.6°, +45.6°]` |
| **`yaw2`** | Lower Neck (`C2–T1`) | `[-27.0°, +27.0°]` | **`[-20.25°, +20.25°]`** | `6.75°` (`0.1178 rad`) | `[-32.4°, +32.4°]` |

### 7.2 Why CMA-ES Aborts Immediately at the $75\%$ Deadband Boundary
In *Happee et al. (2017)* seated perturbations, human head pitch excursions peak at $12.36^\circ$ at $0.324\,\text{Hz}$ ($\sim 30\%$ of the deadband) and $< 6^\circ$ above $0.78\,\text{Hz}$. If an optimizer were allowed to enter Zone II ($>75\%$ ROM), a weak neural controller could "cheat" by letting the head fall onto passive ligamentous limit stops to bound its gain error. Therefore, [`cmaes_worker_p22.py`](../cmaes_worker_p22.py#L219-L228) monitors all 6 coordinates at every integration step and **immediately aborts** any simulation that crosses the $75\%$ deadband boundary, assigning a heavy penalty score.

---

## 8. C++ Hardware Vectorization (`Intel AVX2`) & CMA-ES Acceleration Architecture

Evaluating a 72-muscle, 330+ ODE-state closed-loop OpenSim model across 6 perturbation frequencies is computationally intensive. We combine low-level C++ SIMD/compiler optimizations with 6 algorithmic CMA-ES accelerators in [`run_phase2_4_campaign.py`](../scripts/run_phase2_4_campaign.py) and [`cmaes_worker_p22.py`](../cmaes_worker_p22.py):

### 8.1 Intel AVX2 SIMD Vectorization & Link-Time Code Generation (`CMakeLists.txt`)
Both performance-critical C++ plugins ([`HeadNeckNeuralController_plugin/CMakeLists.txt`](../HeadNeckNeuralController_plugin/CMakeLists.txt#L35-L38) and [`proprioception_plugin/CMakeLists.txt`](../proprioception_plugin/CMakeLists.txt#L53-L56)) are compiled under MSVC with:
```cmake
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /O2 /Ob3 /arch:AVX2 /GL)
    target_link_options(${PROJECT_NAME} PRIVATE /LTCG)
endif()
```
- **`/arch:AVX2` (256-bit Intel Advanced Vector Extensions 2 + FMA3):** Vectorizes the tight contiguous `std::vector<double>` loops over all 72 muscles (4-double wide SIMD lanes with fused multiply-add), including the 72-muscle spindle Luenberger updates, the $3\times 72$ and $6\times 72$ Jacobian matrix-vector products, and the $3\times 3$ active-set QP Gram matrix accumulations.
- **`/Ob3` + `/GL` + `/LTCG` (Aggressive Inlining & Whole-Program Link-Time Code Generation):** Inlines helper methods across translation units (`HeadNeckNeuralController.cpp` $\leftrightarrow$ `Mileusnic06Spindle.cpp`).
- **`O(1)` Cached State & Output Pointers:** All 330+ `SimTK::Stage::Velocity` state variable pointers (`traverseToStateVariable`) and 144 spindle output pointers (`primary_Ia`, `secondary_II`) are resolved once in `initializeGeometryAndBaseline` and accessed via raw pointer dereferences (`->getValue(state)`, `->setDerivative(state, ...)`), completely eliminating string hash-map lookups during numerical integration.

### 8.2 The 7 Algorithmic & Multibody Accelerators in the CMA-ES Campaign
1. **Single-Threaded Worker Isolation across 14 Physical Cores (`popsize = 28 = 2 × 14 Waves`):**  
   Each worker sets `SIMB_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to eliminate OpenMP thread-pool contention, running 14 independent processes in parallel across all 14 physical CPU cores (`28` candidates per generation = exactly `2` full waves of `14` cores with zero idle tail cores).
2. **Oculomotor Coordinate Locking & Extraocular Muscle Isolation (`cmaes_worker_p22.py`):**  
   During cervical perturbation campaigns where binocular gaze fixation (`FixationController`) is inactive, the 6 eyeball coordinates (`gaze_r_x/y/z`, `gaze_l_x/y/z`) are locked at neutral (`c.setDefaultLocked(True)`) and the 12 extraocular muscles (`r_*`, `l_*` recti and obliques, which have tiny masses and millisecond fiber time constants) have force application disabled (`m.setAppliesForce(state, False)`). Isolating the 72-muscle cervical system eliminates stiff oculomotor ODE steps and nearly doubles `SemiExplicitEuler2` integration speed (`~45 s` vs. `~85 s` per 6-frequency evaluation) with zero effect on cervical mechanics.
3. **Subprocess-Per-Frequency Memory Reclamation & Disk Caching:**  
   [`evaluate_candidate()`](../scripts/run_phase2_4_campaign.py#L162-L183) spawns a fresh Python/OpenSim subprocess for each individual frequency and caches per-frequency JSON results in `logs/candidates/`. This forces the OS to reclaim 100% of Simbody's C++ heap memory after every frequency (preventing multi-gigabyte RAM bloat) and allows instant crash/resume recovery.
4. **Fastest-First Frequency Ordering & Early Pruning Cascade:**  
   The 6 canonical frequencies are evaluated in order of ascending simulation duration and high instability sensitivity:  
   `[2.446 Hz, 5.583 Hz, 7.927 Hz, 1.099 Hz, 0.783 Hz, 0.324 Hz]`.  
   Because $2.446\,\text{Hz}$ requires only $2.73\,\text{s}$ of simulated time (vs. $7.67\,\text{s}$ at $0.324\,\text{Hz}$), unstable or deadband-violating candidates are caught and pruned on the first frequency in seconds—saving $>75\%$ of wasted CPU time—and assigned a graduated early-stop penalty `(6 - t_idx) * 200,000 pts`.
5. **TPA + Block-Orthogonal Antipodal Sampling (`sample_candidates_tpa_orthogonal`):**  
   Standard random Gaussian sampling in 15D/16D suffers from directional clumping and variance in finite-sample covariance updates. Each generation of 28 candidates is structured as:
   - **Candidates 0 & 1:** 1 Two-Point Step-Size Adaptation (**TPA**) mirror pair along the mean evolution path $\mathbf{p}_c$ (`CMAAdaptSigmaTPA`), adapting global step size $\sigma$ without extra function evaluations.
   - **Candidates 2–27:** 13 mutually **QR-orthogonal antipodal pairs** ($\boldsymbol{\mu} \pm \Delta\mathbf{x}_k$) in the $(N-1)$-dimensional subspace perpendicular to $\mathbf{p}_c$, cycling through a full orthogonal basis so $>85\%$ of all search dimensions are probed uniformly every single generation.
6. **Local Gaussian Process (GP) Direction-Pair Sieve (`SimpleGP`, Active at Archive $\ge 80$):**  
   Once the evaluation archive reaches 80 real OpenSim runs, [`sample_candidates_tpa_orthogonal()`](../scripts/run_phase2_4_campaign.py#L258-L296) fits a local Cholesky Gaussian Process regressor (`SimpleGP`) on the 80 nearest historical candidates (Winsorizing crash penalties at $200,000\,\text{pts}$) and screens **12 candidate QR-orthogonal bases** in microseconds using a **Pairwise-Minimum Lower Confidence Bound ($\text{LCB} = \mu - 0.5\sigma$)** acquisition function before launching the OpenSim workers.
7. **6-DOF, 72-Muscle MIMO Differentiable Surrogate Warm-Start (`< 5 μs`) & Dynamic Boundary Expansion:**  
   - **6-DOF, 72-Muscle MIMO Surrogate (`surrogacy/extract_6dof_72muscle_plant.py`, `surrogacy/measure_passive_plant.py`, `surrogacy/optimize_surrogate.py`):** Rather than approximating the head-neck complex as a 1-DOF scalar inverted pendulum, the warm-start surrogate extracts the exact $6\times 6$ multibody mass matrix $\mathbf{M}_6$, instantaneous series-elastic tendon stiffness $\mathbf{A}_{\text{stiff,inst},6\times 6}$, equilibrated static stiffness $\mathbf{A}_{\text{stiff,eq},6\times 6}$, 72-muscle Hill force-velocity damping $\mathbf{A}_{\text{damp,inst},6\times 6}$, $6\times 72$ moment-arm matrix $\mathbf{J}_{6\times 72}$, unilateral Active-Set QP synergy matrix $\mathbf{B}_{\text{QP},6\times 3}$, and empirical 6-DOF co-contracted passive response $\mathbf{G}_{\text{pass},6}(j\omega)$ across `[pitch1, pitch2, roll1, roll2, yaw1, yaw2]`. It solves the $6\times 6$ MIMO closed-loop transfer equation $\mathbf{Z}_{6,\text{total}}(j\omega)\,\boldsymbol{\Theta}_6(j\omega) = \mathbf{T}_{6,\text{drive}}(j\omega)\,X_{\text{sled}}(j\omega)$ across all 15 parameters and all 72 muscles via multi-start `L-BFGS-B` and `DifferentialEvolution` to identify the initial seed $x_0$ (`data/prescreen_rational_champion.json`, validated at `52,399.6 pts` in full OpenSim 4.6). *(All actual CMA-ES generations run 100% on the unapproximated non-linear OpenSim 4.6 model).*
   - **Dynamic Boundary Expansion (`check_and_expand_bounds`):** If a generation champion moves within $5\%$ of any active parameter bound, that boundary is automatically expanded by $+10\%$ of the range (up to hard physical floors/ceilings) and hot-updated in `pycma`'s `BoundTransform` without restarting the covariance matrix.

### 8.3 Integrator Step-Size Bounds Matched to the Fastest Peripheral Sensor Pole ($\tau_{2,\text{irr}} = 0.6\,\text{ms}$)
In [`cmaes_worker_p22.py`](../cmaes_worker_p22.py#L283-L290), Simbody's `SemiExplicitEuler2` integrator (`method = 5`, `accuracy = 1e-4`) is configured with `MinimumStepSize = 1e-4 s` (`0.1 ms`) and `MaximumStepSize = 0.001 s` (`1.0 ms`):
- **Why `MinimumStepSize = 0.1 ms` and `MaximumStepSize = 1.0 ms` Are Chosen:** Across all 330+ system ODE states, the fastest continuous-time eigenvalue belongs to the **Irregular Semicircular Canal high-frequency pole** (*Schneider et al., 2015*), $\tau_{2,\text{irr}} = 0.0006\,\text{s} = 0.6\,\text{ms}$ ($\lambda_{\max} = -1666.67\,\text{s}^{-1}$), followed by the Regular Semicircular Canal pole ($\tau_{2,\text{reg}} = 2.7\,\text{ms}$), the Spindle Luenberger velocity observer ($\tau_{v,\text{spindle}} = 5.0\,\text{ms}$), and the Irregular Otolith macular pole ($b_{\text{irr}} = 7.0\,\text{ms}$).
- For a 2-stage explicit Runge-Kutta / midpoint-Euler integrator (`SemiExplicitEuler2`), the absolute real-axis stability boundary is $|h\,\lambda_{\max}| \le 2.0 \implies h_{\text{crit}} = 2\,\tau_{2,\text{irr}} = 1.2\,\text{ms}$. Setting `MaximumStepSize = 1.0 ms` (`< 1.2 ms`) prevents the adaptive step controller from ever taking an unstable step during quiet pre-perturbation intervals, while keeping `MinimumStepSize = 0.1 ms` ($|h\,\lambda_{\max}| = 0.167 \ll 1.0$, $6\times$ smaller than $\tau_{2,\text{irr}}$) prevents the fractional power-law spindle viscosity ($|\dot{\tilde{L}}|^{0.3}$) from dragging the integrator down into microsecond step throttling.

---

## 9. Rational Parameter Selection & Initialization (`x0`, `sigma0`, and Bounds)

Every tunable parameter in the 15-dimensional CMA-ES search vector (`data/prescreen_rational_champion.json`) and every fixed coronal/axial task parameter is chosen and initialized from human/macaque neurophysiology, multi-body inertial scaling, and the 15-parameter, 6-DOF, 72-muscle MIMO differentiable surrogate (`surrogacy/optimize_surrogate.py`) across the $0.324\text{–}7.927\,\text{Hz}$ perturbation band:

### 9.1 The 15 Tuned CMA-ES Parameters (`data/prescreen_rational_champion.json`)

| # | Parameter | Initial Seed ($x_0$) | Initial Step ($\sigma_0$) | Search Bounds (`[Low, High]`) | Why Chosen & Why Initialized at $x_0$ |
| :-: | :--- | :---: | :---: | :---: | :--- |
| **1** | **`K_ton`** (`N·m/rad`) | **`0.4091`** | `0.10` | `[0.01, 3.00]` | **Tonic Otolith Gravity-Stiffness Gain:** Provides low-frequency graviceptive spatial anchoring alongside the cortical posture loop without over-stiffening mid-band perturbations. |
| **2** | **`p_ton`** (`rad/s`) | **`79.60`** | `10.0` | `[5.0, 150.0]` | **Tonic Otolith LPF Pole ($\approx 12.7\,\text{Hz}$):** Keeps the tonic tilt pathway responsive across the $0.3\text{–}8\,\text{Hz}$ band while filtering high-frequency numerical noise ($D = 0$). |
| **3** | **`K_sc`** (`N·m·s/rad`) | **`0.1863`** | `0.04` | `[0.01, 1.50]` | **Semicircular Canal VCR Angular Damping Gain:** Provides fast ($10\,\text{ms}$ latency) rotational velocity damping against skull pitch/roll/yaw oscillations. |
| **4** | **`r_lead_sc`** (`z_sc / p_sc`) | **`0.1610`** | `0.035` | `[0.001, 0.60]` | **Canal VCR Lead Ratio ($z_{\text{sc}} = 15.17\,\text{rad/s} \approx 2.41\,\text{Hz}$):** Places maximum phase lead at the geometric center $\omega_m = \sqrt{z_{\text{sc}} p_{\text{sc}}} \approx 37.8\,\text{rad/s}$ ($6.0\,\text{Hz}$) to cancel Hill-type muscle activation lag in the $2.45\text{–}7.93\,\text{Hz}$ band. |
| **5** | **`p_sc`** (`rad/s`) | **`94.20`** | `12.0` | `[15.0, 160.0]` | **Canal VCR High-Frequency Pole ($\approx 15.0\,\text{Hz}$):** Bounds high-frequency feedthrough amplification above the $8\,\text{Hz}$ perturbation band. |
| **6** | **`K_phas`** (`N·m/(m/s²)`) | **`6.20`** | `0.65` | `[0.20, 28.00]` | **Phasic Otolith Linear Acceleration Gain:** Scaled via the 6-DOF MIMO surrogate to counter translational inertial shear ($\mathbf{G}_{\text{sled},6}$) across both upper (`pitch2`) and lower (`pitch1`) cervical joints. |
| **7** | **`p_phas`** (`rad/s`) | **`9.70`** | `3.0` | `[1.0, 65.0]` | **Phasic Otolith 1-State LPF Pole ($\approx 1.54\,\text{Hz}$):** Pairs with the Irregular Otolith's intrinsic $27.2\,\text{ms}$ hair-cell lead (`s2_otolith_irr`) to shape phase across the $0.78\text{–}7.93\,\text{Hz}$ translational band while maintaining $D = 0$. |
| **8** | **`k_p`** (`(imp/s)⁻¹`) | **`0.2189`** | `0.04` | `[0.03, 2.00]` | **Spinal CCR Stretch Reflex Gain:** Maps normalized `Ia` spindle stretch rates across all 72 muscles onto autogenetic motor excitation (`u_ccr`) to stabilize intervertebral `pitch1`/`pitch2` column stiffness without triggering $5.58\,\text{Hz}$ resonance. |
| **9** | **`r_lead_ccr`** (`z_ccr / p_ccr`) | **`0.0300`** | `0.012` | `[0.001, 0.50]` | **Spinal CCR Lead Ratio ($z_{\text{ccr}} = 4.50\,\text{rad/s} \approx 0.72\,\text{Hz}$):** Centers spinal phase lead across the mid-band ($0.7\text{–}8\,\text{Hz}$) to prevent $15\,\text{ms}$ loop-delay oscillation. |
| **10** | **`p_ccr`** (`rad/s`) | **`150.0`** | `16.0` | `[20.0, 240.0]` | **Spinal CCR High-Frequency Pole ($\approx 23.9\,\text{Hz}$):** Rolls off high-frequency spindle `Ia` velocity spikes above the physiological motor unit firing bandwidth. |
| **11** | **`K_gamma_dyn`** (`dimensionless`) | **`0.8367`** | `0.10` | `[0.05, 1.50]` | **Dynamic Fusimotor Coactivation Gain ($\gamma_{\text{dyn}} = 100 K_{\gamma,\text{dyn}} u_\alpha$):** Sets $\text{bag}_1$ intrafusal velocity sensitivity ($83.7\,\text{imp/s}$ at $u_\alpha = 1$). |
| **12** | **`K_gamma_stat`** (`dimensionless`) | **`0.9382`** | `0.10` | `[0.05, 1.50]` | **Static Fusimotor Coactivation Gain ($\gamma_{\text{stat}} = 100 K_{\gamma,\text{stat}} u_\alpha$):** Maintains $\text{bag}_2$/$\text{chain}$ intrafusal tension so spindles do not slacken during active muscle shortening. |
| **13** | **`Kp_task_pitch`** (`N·m/rad`) | **`1.50`** | `0.80` | `[0.0, 30.0]` | **Cortical Pitch Proportional Gain:** Gentle supraspinal postural stiffness over the $40\,\text{ms}$ transcortical delay (`τ_asc = 20 ms` + `τ_desc = 12 ms` + `τ_spinal = 8 ms`). |
| **14** | **`Kd_task_pitch`** (`N·m·s/rad`) | **`0.1427`** | `0.10` | `[0.0, 12.0]` | **Cortical Pitch Derivative Gain:** Provides phase lead to damp the $40\,\text{ms}$ delayed cortical task loop. |
| **15** | **`Ki_task_pitch`** (`N·m/(rad·s)`) | **`28.23`** | `5.0` | `[0.5, 65.0]` | **Cortical Pitch Integral Gain:** Sustains low-frequency ($0.324\text{–}1.099\,\text{Hz}$) somatogravic tracking and eliminates postural drift under sustained harmonic acceleration while starting from $I_\theta(0) = 0$ at upright equilibrium. |

### 9.2 Fixed Coronal (Roll) & Axial (Yaw) Cortical PD Gains
Because Happee et al. (2017) seated perturbations excite strictly anterior-posterior trunk translation (`spine_tx`), coronal (`roll1 + roll2`) and axial (`yaw1 + yaw2`) task controllers are held fixed at their inertia-scaled Critically Damped ($\zeta = 0.707$) baselines with zero integral windup (`Ki_task_roll = 0.0`, `Ki_task_yaw = 0.0`):
- **Roll (`Kp_task_roll = 10.21 N·m/rad`, `Kd_task_roll = 1.29 N·m·s/rad`):** Scaled to coronal head-neck moment of inertia to hold $|\text{roll}| < 0.8^\circ$ against minor cross-axis muscle coupling.
- **Yaw (`Kp_task_yaw = 0.24 N·m/rad`, `Kd_task_yaw = 0.12 N·m·s/rad`):** Scaled to the low-resistance atlanto-axial (`C1–C2`) pivot so axial rotation remains below $0.85^\circ$ without over-constraining oblique neck muscles.

---

## 10. Voluntary Ballistic Control, Unified Alertness / Urgency Scheduling & High-G Sled (`C11 + u ∈ [-1, +1] + High-G`)

### 10.1 Unified Alertness / Urgency $u \in [-1, +1]$ and Continuous Engagement $e(u)$
To eliminate discrete threshold jumps while unifying hypo-alert relaxation (`u < 0`), passive/alert calibration (`u = 0`), and voluntary/braced readiness (`u > 0`) into a single property, control scheduling is governed by **`urgency`** $u \in [-1, +1]$ (`HeadNeckNeuralController.cpp`, `computeVoluntaryEngagement`, `computeSupraspinalAlertness`, `computeSpinalAlertness`):
- **Voluntary engagement (`u > 0`):** $e(u) = \begin{cases} 0, & u \le 0 \\ \dfrac{\tanh(u / 0.15)}{\tanh(1 / 0.15)}, & u > 0 \end{cases}$, giving $e(0) = 0.0$ (passive Bode benchmarks), $e(0.20) \approx 0.870$, $e(0.50) \approx 0.997$, and $e(1.0) = 1.0$. Drives 3-axis coupled cortical gaze-lock impedance, proprioceptive attitude gating, shift $J^T \leftrightarrow J^{-T}$ blending, and ROM-proportional `tau_buckle` targets uniformly across all 3 axes.
- **Hypo-alert reflex scaling (`u < 0`):** `computeSupraspinalAlertness(u)` equals $(1 + u)^2$ for $u < 0$ ($1.0$ for $u \ge 0$), smoothly scaling supraspinal VCR (`K_ton`, `K_sc`, `K_phas`) and cortical task loops; `computeSpinalAlertness(u)` equals $1 + u$ for $u < 0$ ($1.0$ for $u \ge 0$), scaling segmental spinal CCR gain (`Kp_proprioception`). At $u = -1.0$ both readiness factors vanish (pure passive biomechanics); at $u = -0.75$ ($s_{\text{supra}} = 0.0625$, $s_{\text{spinal}} = 0.25$) the neck matches NBDL relaxed human sled kinematics without any separate alertness property.
- **Motion-gated voluntary phasic suppression:** During active voluntary turns/shifts, phasic otolith VCR is suppressed by `vol_phas_suppress = vol_cmd_gate[a] * vol_move_active[a]` ($1 - 0.90\,\text{vol\_phas\_suppress}$), where `vol_move_active[3]` activates only when desired or reference trajectory position/velocity is non-zero—so pure upright bracing ($u > 0$ with `desired_* == 0`) retains full phasic stabilization and preserves strict forward-flexion monotonicity across $u \in [-1, +1]$.
- **Vigor / speed scaling:** 3rd-order jerk-limited trajectory poles $\tau_3(u) = 0.7535\,\tau_0 / (1 + \beta_i \max(0, u))$ ($\beta = \{1.80, 1.40, 2.10, 1.80, 1.40\}$), impedance boost $(1 + 1.5 u)$ on $K_P$ / $\sqrt{1 + 1.5 u}$ on $K_D$, and `fc_voluntary(u) = fc_voluntary * (1 + 1.5 * max(0, u))` (`2.0 Hz -> 5.0 Hz` at $u = 1.0$).

### 10.2 Full-ROM Exact-Jacobian Semismooth-Newton Bounded QP, $C^1$ Continuous Gating & `C11` Model Refinements
- **Semismooth-Newton Bounded Dual QP (`HeadNeckNeuralController.cpp`):** Replaces the greedy never-release active-set loop with a 20-step 6-DOF semismooth-Newton dual solver initialized at the unconstrained Gram solve with monotonic Armijo backtracking, $4\times$ Pitch/Roll balance priority over infeasible Yaw above $8^\circ$, voluntary QP saturation anti-windup, and live capacity scaling $F_{\text{eff},m} = F_{\text{iso},m} \big((1 - w_{\text{exact}}) + w_{\text{exact}} f_L(l_{\text{norm},m})\cos\alpha_m\big)$ blended smoothly above `0.14 rad` (`8.0°`) alongside exact `computeMomentArm()`.
- **$C^1$ Continuous ODE Gating (`smoothstep01`, `computeSmoothIntegratorExcess`):** Eliminates binary step cliffs across all active ODE right-hand sides:
  1. Attitude & shift PID anti-windup replaces `0.35 N·m` / `0.96` boolean flips and hard `±lim` clamps with `smoothstep01` ramps over `0.25–0.45 N·m` deficit (`|def|`) and `0.92–0.98` peak excitation (`last_qp_max_u`), `0.90–1.00 * lim` integral-error throttling, and zero-below-`0.95 * lim` back-calculation excess bleed (`-10.0 * computeSmoothIntegratorExcess`).
  2. Shift vs. ROM intersegmental differential blending replaces the binary `w_pos > 1e-9` `if/else` with continuous `eff_diff = plan_diff + (1 - gamma_ik) * vol_cmd_gate * kRomDiffRatio * plan_pos` (avoiding double-attenuating `gamma_ik` since `plan_diff` already scales with `gamma_ik`).
  3. Continuous `computeCorticalShiftGate`, `g_obs_wash`, `g_cun`, and unconditional `evalProperLead(63..78)` remove `1e-9 / 1e-12` step discontinuities in observer washout, cuneate shift filters, and shift integrators. Local MSVC verification confirms `0.00 pts` change on `LatEC` (`2,459.82`, bit-for-bit vs. pre-edit root `osimHeadNeckNeural.dll`), identical `2g/3g` sled (`<= 0.01°`) & `7/7` `5-DOF` shift (`Case3 = +0.49 cm / -0.00°`), and smoother `18.0 s` RPY reversals (`3_Pitch_Neutral` overshoot `0.64° → 0.28°`, `5_Roll_Rev_80` peak act `0.996 → 0.934`, `9_Yaw_Neutral` overshoot `0.73° → 0.61°`).
- **`C11` Anatomical `.osim` Upgrades (`osim_files/HYOID_HeadNeckNeural_Model_Detailed.osim`):**
  - Widened `<CoordinateLimitForce>` stops from `62.5%` of `<Coordinate><range>` to physiological end-range: Pitch `[-51.0°, +54.0°]`, Roll `±41.0°`, Yaw `±68.0°`.
  - Floating-hyoid passive compliance on `digastric_post` and `digastric_post_L` (`strain_at_zero_force = 0.4`, `strain_at_one_norm_force = 1.4`) to remove the rigid-C3 tether artifact at large Yaw.
  - Panjabi C1–C2 neutral-zone compliance on `C2_C1_Bushing` Y-axis (`3.9 -> 1.2 N·m/rad`, Pitch/Roll X/Z kept at `7.8 N·m/rad`).

### 10.3 Verified 3-Axis Passive Bode (`7049173` TRUBA GCC 15.3 Baseline, `Noise-OFF`)
With `u = 0` (`e(0) = 0`, $s_{\text{supra}} = s_{\text{spinal}} = 1.0$), `ALL 28 TRUE`, `aborted = False`, and high-G reweighting + linear-below-knee $C^1$ phasic saturation active (`logs/standard_plot_summary_c11_highg_alertness.json`, `results/standard_plot_viewer_c11_highg_alertness.html`):
- **APEO (Pitch):** `Classic = 2,164.85` (`G = 1,265.99`, `P = 898.86`), `XTalk = 0.35`, `HFJitter = 105.10`, **`Total = 2,270.29 pts`** (`corr = +0.961`, `QuietMain = 0.009°`)
- **LatEC (Roll):** `Classic = 2,007.92` (`G = 641.61`, `P = 1,366.31`), `XTalk = 313.77`, `HFJitter = 79.14`, **`Total = 2,400.83 pts`** (`corr = +0.937`, `QuietMain = 0.000°`)
- **YawMA (Yaw):** `Classic = 646.30` (`G = 429.85`, `P = 216.45`), `XTalk = 137.66`, `HFJitter = 59.29`, **`Total = 843.25 pts`** (`corr = +0.989`, `QuietMain = 0.000°`)
- **Combined Total:** **`5,514.37 pts`** (`CombinedBode = 4,819.07`, `XTalk = 451.78`, `HFJitter = 243.53` on TRUBA GCC 15.3 `-march=x86-64-v3 -flto`; prior local MSVC baseline `5,469.10 pts`). Both `highg_excess == 0` and linear-knee saturation (`7.6 / 11.5 N·m`) remain `0%` active across passive Bode amplitudes.

### 10.4 Verified 18.0 s `C11 + u ∈ [-1, +1]` Roll / Pitch / `±50°` Yaw Sweep (`scripts/run_rpy_50deg_yaw_sweep.py`)
In OpenSim's `HYOID_HeadNeckNeural_Model_Detailed.osim` coordinate convention (`+X` anterior), `+pitch` tilts the chin up (**Extension**) and `-pitch` pitches the chin down (**Flexion**). Verified on TRUBA (`7049173`, `logs/rpy_50deg_yaw_sweep.json`, `results/rpy_50deg_yaw_sweep.png`, `stop_reason = null`, **`0` overshoot flags** across all 10 phases):

| Phase | Target `(P, R, Y)` | End `(P, R, Y)` | Realized $v_{\text{peak}}$ (`Ref`) | Bounce `ovsEnd` (`%`) | $T_{95}$ | Max XTalk | Peak Act | Flag |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0_Quiet` (`u=0.0`) | `(0, 0, 0)°` | `(+0.73, 0.00, 0.00)°` | `27.6 (0.0) °/s` | `0.00° (0.0%)` | `0.00 s` | `1.55°` | `0.568` | `False` |
| `1_Pitch_Ext_60` | `(+60, 0, 0)°` | `(+58.15, -0.01, -0.00)°` | `232.5 (215.6) °/s` | `0.20° (0.35%)` | `0.50 s` | `0.08°` | `0.544` | `False` |
| `2_Pitch_Flex_110` | `(-50, 0, 0)°` | `(-46.86, +0.03, +0.04)°` | `402.1 (395.3) °/s` | `0.17° (0.16%)` | `0.66 s` | `1.85°` | `1.000` | `False` |
| `3_Pitch_Neutral` (`u=0.5`) | `(0, 0, 0)°` | `(+0.31, +0.08, -0.02)°` | `112.3 (121.9) °/s` | `0.33° (0.70%)` | `1.00 s` | `0.18°` | `0.634` | `False` |
| `4_Roll_Left_40` | `(0, +40, 0)°` | `(+0.62, +38.88, +2.48)°` | `133.8 (123.1) °/s` | `0.18° (0.46%)` | `0.73 s` | `2.91°` | `0.681` | `False` |
| `5_Roll_Rev_80` | `(0, -40, 0)°` | `(+1.31, -37.93, -2.32)°` | `260.0 (246.3) °/s` | `0.16° (0.21%)` | `0.68 s` | `4.77°` | `0.996` | `False` |
| `6_Roll_Neutral` (`u=0.5`) | `(0, 0, 0)°` | `(+0.79, -0.76, +0.32)°` | `92.9 (87.3) °/s` | `0.09° (0.23%)` | `0.88 s` | `4.21°` | `0.648` | `False` |
| `7_Yaw_Left_50` | `(0, 0, +50)°` | `(+2.51, -3.46, +47.47)°` | `237.6 (198.8) °/s` | `1.04° (2.21%)` | `0.33 s` | `5.63°` | `0.999` | `False` |
| `8_Yaw_Rev_100` | `(0, 0, -50)°` | `(+2.66, +2.94, -45.37)°` | `444.7 (397.5) °/s` | `1.48° (1.60%)` | `0.35 s` | `6.12°` | `0.998` | `False` |
| `9_Yaw_Neutral` (`u=0.5`) | `(0, 0, 0)°` | `(-1.95, +0.04, +0.01)°` | `142.9 (131.5) °/s` | `0.73° (1.60%)` | `0.62 s` | `5.09°` | `0.976` | `False` |

### 10.5 Dual High-G Sensory Reweighting (`highg_acc_env`) & Linear-Below-Knee Phasic Saturation
Under high-G frontal sled impacts (`2g–3g`, `19.6–29.4 m/s²`), linear small-signal phasic otolith gains (`K_phas = 13.07 N·m/(m/s²)`) create excessive early extensor torque—flinging the head backward (`-45° to -56°` without saturation, or causing onset whip before forward flexion). Two complementary biophysical nonlinearities resolve this cleanly with `0%` small-signal Bode distortion:
- **Dual Regular + Irregular High-G Detector (`highg_acc_env`):** Driven by excess above `highg_oto_knee_mps2 = 7.80 m/s²` across regular translational acceleration ($\text{ex}_{\text{reg}} = \max(0, \|\hat{a}_{\text{trans}}\|_{\text{eff}} - 7.80)$) and irregular otolith transients ($\text{ex}_{\text{irr}} = \max(0, 0.5\,(|\text{oto}_{\text{irr}}| - 1.90 \cdot 7.80))$), with asymmetric fast attack (`tau_attack = 2 ms`) and slow release (`tau_release = 250 ms`), producing high-G attenuation factor:
  $$g_{\text{highg}} = \frac{1}{1 + (\text{highg\_env\_eff} / 0.65)^2}$$
  1. Scales phasic otolith drive $u_{\text{phas}}$ by $g_{\text{highg}}$ and applies differential gain/lead reweighting ($\tau_{\text{phas,sust}} \propto \sqrt{g_{\text{highg}}}$, $\tau_{\text{phas,lead}} \propto g_{\text{highg}}$).
  2. Softens the pitch canal pole $p_{\text{sc,eff}} = 22.0 + g_{\text{highg}}\max(0, p_{\text{sc}} - 22.0)$ and relaxes the pitch MVST lead pole $\tau_{\text{lead},0} \leftarrow \tau_{\text{lead},0} + (1 - g_{\text{highg}})\cdot 0.022\,\text{s}$.
- **Linear-Below-Knee $C^1$ Phasic Saturation (`applyLinearKneeSaturation`):** Strictly **identity (`1:1` linear)** below the small-signal operating knee (`7.6 N·m` sustained / `11.5 N·m` total) and $C^1$-smooth `tanh` ceiling above it (`phasic_torque_sat_nm = 8.5 N·m`, `13.5 N·m` total; `phasic_oto_sat_mps2 = 0.0`). Regular otolith afferents (`66 imp/s/g`) feeding the `SE2(3)` Mahony observer remain untouched.

### 10.6 Verified 5-DOF C1 Shift & `SE2(3)` Counter-Translation Suite (`scripts/validate_5dof_voluntary_and_se2_shift.py`)
All `7` validation cases verified cleanly on TRUBA (`7049173`, `urgency = 0.50`, `e(0.50) = 0.997` for voluntary Cases 1–4B; `urgency = 0.0` passive sway in Cases 5A–5B; `logs/validation_5dof_voluntary_shift.json`, `results/validation_5dof_voluntary_shift.png`):
- `Case1_AP_Protraction` (`+2.0 cm` cmd): `C1_dx = +1.97 cm` (`COM = +1.98 cm`, `cuneate = +1.98 cm`), steady-state gaze invariance `[p=-0.03°, r=-0.00°, y=+0.00°]`, `p1/p2 = [+14.6° / -14.7°]`, `Q = 0.006°`.
- `Case2_AP_Retraction` (`-1.5 cm` cmd): `C1_dx = -1.56 cm` (`COM = -1.55 cm`, `cuneate = -1.49 cm`), steady-state gaze invariance `[p=-0.14°, r=+0.00°, y=+0.02°]`, `p1/p2 = [-11.6° / +11.5°]`, `Q = 0.006°`.
- `Case3_Lat_Glide` (`+0.5 cm` cmd): `C1_dz = +0.48 cm` (`cuneate = +0.50 cm`), steady-state gaze invariance `[p=-0.07°, r=-0.01°, y=-0.01°]`, `Q = 0.006°`.
- `Case4A_Combined_wPos1` (`+10°` + `+0.8 cm`) vs `Case4B_AttitudeOnly_wPos0`: C1 offset tracks `+0.76 cm` (`cuneate = +0.77 cm`, `p = +10.43°`, `p1/p2 = [+16.7°/-6.3°]`) when enabled vs `-1.17 cm` (`p = +10.50°`, `p1/p2 = [+2.6°/+7.9°]`) when `w_pos_ap = 0`.
- `Case5A_Sway_SE2Off` vs `Case5B_Sway_SE2On`: `SE2(3)` counter-translation reduces global C1 sway RMS under sinusoidal `0.5 Hz` AP perturbation from `1.04 cm` (`1.038 cm`) to `0.93 cm` (`0.932 cm`, `-10.2%`; `COM`: `1.004 -> 0.883 cm`, `Q = 0.002°`).

### 10.7 Verified Zheng et al. (2021) / NBDL `2g` & `3g` Frontal Sled Sweep (`scripts/run_zheng_2g_3g_urgency_sweep.py`)
Evaluated across `2g` (`19.62 m/s²`, `tx_end = -0.3863 m`) and `3g` (`29.43 m/s²`, `tx_end = -0.5794 m`) `-X` **$C^2$-smooth haversine** T1 pulses (`37.5 -> 212.5 ms`, peak at `125 ms`, after `0.35 s` pre-settle) across the full unified sweep `u ∈ [-1.00, -0.75, -0.50, -0.25, 0.00, +0.20, +0.50, +1.00]` (`7049173`, `logs/zheng_2g_3g_urgency_sweep.json`, `results/zheng_2g_3g_urgency_sweep.png`, `0` failures):
- **Eliminates onset whip & achieves strict monotonicity across all 8 `u ∈ [-1, +1]`:**
  - `2g` peak flexion (`u = -1.00 -> +1.00`): **`+45.72° → +37.48° → +19.46° → +9.20° → +5.63° → +5.35° → +5.13° → +4.79°`**, with onset backward excursion kept within `-0.00° to -0.78°`, settle error `+0.00°`, and *splenius capitis* peak `0.025–0.277`.
  - `3g` peak flexion (`u = -1.00 -> +1.00`): **`+54.46° → +45.93° → +32.13° → +17.76° → +11.60° → +10.13° → +9.29° → +8.34°`**, with onset backward excursion kept within `-0.00° to -0.47°`, settle error `+0.00°`, and *splenius capitis* peak `0.025–0.442`.
- **Dead-center NBDL relaxed human corridors (`u = -0.75`):** Hits **`+37.48°`** inside the NBDL `2g` corridor (`33–40°`) and **`+45.93°`** inside the NBDL `3g` corridor (`40–47°`) smoothly via the same unified `urgency` scalar (`s_supra = 0.0625`, `s_spinal = 0.25`).
- **TRUBA CMA-ES Identifiability Finding & Residual `~88 ms` Bimodal *Splenius* Mechanism:** For `u >= -0.25`, *splenius capitis* still exhibits a two-peak burst (`n_splen_peaks = 2`, first peak `~88 ms`). Joint Pitch+Sled optimization on TRUBA (`7049239` 24-point `(K_phas, z_phas)` probe [0/24 passed Stage A] + `7049529` 40-generation `pop=26` CMA-ES across 18 Pitch gains) reached Gen 39 candidate `#3` (`logs/truba_joint_pitch_sled_champion.json`, `APEO = 1,629.87 pts`, `2g u=0: +4.38°`), **but** full 4-suite verification (`7050190`, `logs/standard_plot_summary_c11_joint_sled_bode.json`) was **gate-rejected** (`CombinedTotal = 5,877.77 pts > 5,525` gate) because the Pitch-only shift coupled into Roll `LatEC` (`2,400.83 → 3,259.15 pts`) while adding `n_splen_peaks = 3` at high urgency. Consequently, `7049173` remains the active verified champion. Physically, the `~88 ms → ~125 ms` cleft occurs because `g_highg` (`0.65 m/s²` half-width above `7.80 m/s²`) collapses phasic otolith drive from `1.0` to `~0.07` too abruptly before spinal CCR + canal/tonic reflexes peak—pointing directly to a targeted C++ `g_highg` floor/slope refinement rather than gain retuning.

---

## 11. Tier-1 Physiological Sensory & Motor Noise + Multisensory Observer (`enable_sensor_noise`, `enable_motor_noise`)

### 11.1 Noise Bank Architecture (`200 Hz` $C^2$ Cubic B-Spline OU + Zero-Allocation Toggle)
To study healthy biological postural variability and robustness while keeping the deterministic campaign/validation path unchanged, [`HeadNeckNeuralController`](../HeadNeckNeuralController_plugin/HeadNeckNeuralController.h) exposes two independent boolean switches (both default `false` -> zero RNG work or heap allocation):
- `enable_sensor_noise` (`bool`, default `false`): injects Tier-1 population-pooled Ornstein–Uhlenbeck (OU) noise across bilateral vestibular canals, bilateral regular/irregular otolith maculae, and 72 muscle spindles (`Ia`, `II`).
- `enable_motor_noise` (`bool`, default `false`): injects Tier-1 signal-dependent alpha-motoneuron execution noise (SDN) immediately upstream of `muscle.addInControls`.
- `noise_seed` (`int`, default `42`) and `noise_scale` (`double`, default `1.0`).

Noise waveforms are lazily generated on a fixed $\Delta t = 0.005\,\text{s}$ (`200 Hz`, $1.0\,\text{s}$ chunks) grid using `std::mt19937_64` seeded with `uint32_t(noise_seed) + 0x9e3779b97f4a7c15ULL` and evaluated continuously via a **variance-normalized $C^2$ uniform cubic B-spline** (`bspline_norms[ch] = 1 / sqrt((18 + 16*a + 2*a^2)/36)`), guaranteeing smooth derivatives for `SemiExplicitEuler2`.

| Stream / Channel | OU $\tau$ (`ms`) | Additive Base SD | Signal-Dependent SD | Physiological Formulation Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Regular Canals (`ch 0..5`)** | `15` | `0.0030 rad/s` | `0.8%` | Applied per canal in passband-scaled units in both `computeStateVariableDerivatives` and `computeControls` |
| **Irregular Canals (`ch 6..11`)** | `12` | `0.0080 rad/s` | `2.0%` | Feeds fast phasic canal VCR (`applyVestibularCanalNoise`) |
| **Regular Otoliths (`ch 12..17`)** | `20` | `0.030 m/s²` | `0.4%` | Bilateral L/R 3D average per axis feeding the 2-stage Otolith Luenberger & Mahony observer |
| **Irregular Otoliths (`ch 18..23`)** | `15` | `0.055 m/s²` | `1.5%` | Bilateral L/R 3D average per axis feeding phasic otolith VCR (`applyIrregularOtolithForceNoise`) |
| **Spindle `Ia` (`ch 24..24+N-1`)** | `20` | `0.40 pps` (tapered) | `1.5%` | Base SD tapered by $r / (r + 1.5)$ before non-negative clamp to eliminate zero-clipping DC bias in shortened muscles |
| **Spindle `II` (`ch 24+N..24+2N-1`)** | `30` | `0.18 pps` (tapered) | `1.0%` | Applied to fallback state derivatives only when `!has_delayed_spindle_*`, and stored in `HistoryRecord` in `computeControls` |
| **Alpha Motoneuron SDN (`ch 24+2N..24+3N-1`)** | `60` | `0.0015` | `3.5%` of `exc` | Scaled by muscle-size factor $\text{clamp}(\sqrt{60 / \max(5, F_{\max,m})}, 0.80, 2.00)$ and clamped to `[0, 1]` |

### 11.2 Physiological Multisensory Mahony & Velocity-Storage Observer Properties
To prevent un-damped low-frequency canal/otolith noise random-walk integration while preserving high-precision deterministic tracking, four observer properties were exposed on `HeadNeckNeuralController`:
- `Kp_mahony = 0.25 rad/s` (default), `Ki_mahony = 0.008 rad/s²` (default): balanced proportional-integral bias lock on `SO(3)`.
- `w_oto_mahony = 0.50` (default): inverse-variance Mahony weighting between acceleration-gated otolith gravity innovation and pooled cervical proprioception (`total_attitude_error_head = (w_oto_mahony * oto_acc_gate) * otolith_attitude_error_head + gated_prop_att_err_head`).
- `vs_leak_rate = 0.05 s⁻¹` (default, $\tau_{\text{vs}} = 20\,\text{s}$): physiological velocity-storage cupula leak active during Mahony estimation.
- `oto_acc_gate` noise debiasing: `trans_acc_sq_eff = max(0, trans_acc_sq - 3 * sigma_a_bilat^2)` with $\sigma_{a,\text{bilat}} = 0.030/\sqrt{2}\cdot\text{scale}$.

### 11.3 Verified Tier-1 Noise Validation Metrics (`scripts/validate_biological_noise.py` & `scripts/truba_overnight_noise_suite.py`)
First verified locally (`logs/biological_noise_validation.json`, `results/biological_noise_validation.png`, `0` aborts), then stress-tested on TRUBA across a **110-simulation Multi-Seed Biological Noise Robustness Suite (`7050264`, `orfoz287` `-n 56`, `2,158.2 s` total wall time, `0/110` aborts, `logs/truba_overnight_noise_suite.json`, `results/truba_overnight_noise_suite.png`)**:
- **3-Axis Passive Bode Noise Scaling (`48` sims: `noise_scale ∈ {0.0, 0.5, 1.0, 1.5}` × 5 Seeds):**
  - `scale = 0.0` (OFF): `CombinedTotal = 5,514.37 pts` (`EnsFRF Classic = 4,819.07`, `APEO = 2,270.29`, `LatEC = 2,400.83`, `YawMA = 843.25`, `r_v = 0.961 / 0.937 / 0.989`).
  - `scale = 0.5`: `CombinedTotal = 5,725.13 pts` (`EnsFRF Classic = 4,806.63`, `-0.26%`, `APEO = 2,383.30 ± 118.08`, `LatEC = 2,448.63 ± 84.65`, `YawMA = 893.20 ± 45.42`).
  - `scale = 1.0` (**Tier-1 Baseline**): `CombinedTotal = 6,344.70 pts` (**`EnsFRF Classic = 4,844.64`, only `+0.53%` coherent FRF change**; `APEO = 2,626.99 ± 226.55`, `LatEC = 2,751.06 ± 211.78`, `YawMA = 966.65 ± 96.89`, `r_v = 0.960 / 0.937 / 0.988`).
  - `scale = 1.5`: `CombinedTotal = 7,303.73 pts` (`EnsFRF Classic = 4,983.52`, `+3.41%`, `APEO = 2,991.59 ± 314.45`, `LatEC = 3,222.80 ± 538.58`, `YawMA = 1,089.34 ± 129.50`).
- **Zheng `2g` & `3g` Sled Multi-Seed Noise Robustness (`48` sims: `u ∈ {-0.75, 0.00, +0.50, +1.00}`, OFF vs. 5 Seeds ON at `scale = 1.0`, `0/48` aborts):**
  - `2g` (`OFF -> 5-seed ON mean ± SD`): `u=-0.75` `37.48° -> 37.46 ± 0.06°`; `u=0.00` `5.63° -> 5.74 ± 0.04°`; `u=+0.50` `5.13° -> 5.30 ± 0.16°`; `u=+1.00` `4.79° -> 5.03 ± 0.05°`.
  - `3g` (`OFF -> 5-seed ON mean ± SD`): `u=-0.75` `45.93° -> 46.00 ± 0.10°`; `u=0.00` `11.60° -> 11.65 ± 0.10°`; `u=+0.50` `9.29° -> 9.19 ± 0.10°`; `u=+1.00` `8.34° -> 8.34 ± 0.14°`. Max OFF-vs-ON mean shift across all 8 cells is `<= 0.24°`.
- **2×2 Quiet Upright Stance Ablation (`10` sims, `t = 1..5 s`, TRUBA Seeds 1–3):**
  - `Off (0,0)`: Pitch `0.0011°`, Roll `0.0002°`, Yaw `0.0002°`, `MaxExc = 0.0088°`, `MaxAct = 0.0695`.
  - `Sensor (1,0)`: Pitch `0.362 ± 0.192°`, Roll `0.093 ± 0.024°`, Yaw `0.036 ± 0.007°`, `MaxExc = 1.085°`, `MaxAct = 0.159`.
  - `Motor (0,1)`: Pitch `0.091 ± 0.041°`, Roll `0.025 ± 0.010°`, Yaw `0.014 ± 0.001°`, `MaxExc = 0.325°`, `MaxAct = 0.121`.
  - `Both (1,1)`: Pitch `0.363 ± 0.142°`, Roll `0.086 ± 0.014°`, Yaw `0.030 ± 0.008°`, `MaxExc = 0.754°`, `MaxAct = 0.187`.
- **`18.0 s` Voluntary 3-Axis RPY Sweep (`4` sims: OFF vs. Seeds 1–3 ON, `scale = 1.0`):**
  - All `4/4` complete `18.0 s` with **`0` overshoot flags** (`MaxOvsTgt`: `0.73°` OFF vs. `0.54° / 0.83° / 0.89°` ON); RMS tracking errors hold within `~0.1°` (`Pitch 3.705° -> 3.737–3.801°`, `Roll 2.311° -> 2.268–2.337°`, `Yaw 2.624° -> 2.563–2.711°`).
- **5-DOF Voluntary C1 Shift (`seed = 42`, prior local Tier-1 check):** `Case1_AP_Protraction` tracks `+1.97 cm` (`p = +0.00°`) vs. OFF `+1.98 cm`; `Case4A_Combined_wPos1` tracks `+0.76 cm` (`p = +10.45°`) vs. OFF `+0.76 cm`.

---

## 12. Coordinate-Free Geometric ($\mathrm{SO}(3)/\mathrm{SE}_2(3)$) & Covariant Tensor-Network Control (`coordinate_free` Branch)

To eliminate arbitrary Euler/Cardan coordinate suffixes (`roll` / `pitch` / `yaw`) across heterogeneous and asymmetric musculoskeletal topologies, all controller properties, states, outputs, and reflex laws in [`HeadNeckNeuralController.h`](../HeadNeckNeuralController_plugin/HeadNeckNeuralController.h) and [`HeadNeckNeuralController.cpp`](../HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp) were refactored onto intrinsic $\mathrm{SO}(3)/\mathrm{SE}_2(3)$ Lie groups and four pulled-back Simbody $(0,2)$ physical tensors resolved in the neutral anatomical triad $A = [\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3]$:

1. **Covariant Commuting Physical Tensor Basis (`B24.1`, $|\det([I_3, K_{\text{disc},3}, G_{\mu,3}])| = 0.0092$):**
   $$\mathcal{B} = \bigl\{\mathbf{I}_3(q),\;\mathbf{K}_{g,3}(q),\;\mathbf{K}_{\text{disc},3}(q),\;\mathbf{G}_{\mu,3}(q)\bigr\} \subset \mathrm{Sym}_+(3), \qquad \mathbf{K}_{g,3}\mathbf{e}_y = \mathbf{0}$$
   - **Tonic VCR Tensor Pencil (`s5_ton`):** $\mathbf{K}_{\text{ton}} = \alpha_{g,\text{ton}}\mathbf{K}_{g,3} + \omega_{\text{ton}}^2\mathbf{I}_3 + \gamma_{\mu,\text{ton}}\mathbf{G}_{\mu,3} + c_{d,\text{ton}}\mathbf{K}_{\text{disc},3}$ + horizontal Schur-complement cascade $\mathbf{S}_H = \mathbf{G}_{\mu,H\leftarrow g}\mathbf{G}_{\mu,gg}^+\mathbf{G}_{\mu,g\leftarrow H}$ (`B22`, acting purely in the horizontal subspace orthogonal to gravity pitch with $< 10^{-3}\,\text{Nm}$ sagittal leak).
   - **Canal VCR Pencil (`s5_sc`):** $\mathbf{D}_{\text{sc}} = \omega_{\text{sc}}\mathbf{I}_3 + \beta_{\mu,\text{sc}}\mathbf{G}_{\mu,3} + c_{d,\text{sc}}\mathbf{K}_{\text{disc},3} + c_{g,\text{sc}}\mathbf{K}_{g,3}$ + dual canal pole pencil $\mathbf{P}_{\text{sc}} = p_{\text{sc}}\mathbf{I}_3 + c_{\omega,p}\mathbf{I}_3^{-1}\mathbf{K}_{g,3} + c_{\mu,p}\mathbf{I}_3^{-1}\mathbf{G}_{\mu,3}$ (`B23.2`) + horizontal calyx inertial relief `c_inert_sc = 0.43` (`B23.1`).
   - **Phasic Otolith VCR (`s5_phas`):** Driven by the coordinate-free cross product $\boldsymbol{\eta}_a = \mathbf{u}_{\text{up},H} \times \Delta\mathbf{f}_H \in \mathfrak{so}(3)$ (`B14.4` exact sign on both sagittal & coronal axes) scaled by $\mathbf{K}_{\text{phas}} = (\alpha_{\text{in}}\mathbf{K}_{g,3} + \gamma_\mu\mathbf{G}_{\mu,3} + c_d\mathbf{K}_{\text{disc},3})/g$ and Hill-4 reweighting (`B09`).
   - **GL(d)-Invariant Tucker/SVD Synergy & Oblique CCR (`s6_ccr`, `s6_rect`):** Per-muscle Ia stretch scales through $\kappa_{\text{Ia}}\mathbf{I}_M + \kappa_{\text{syn}}\mathbf{V}_{\text{syn}}\mathbf{V}_{\text{syn}}^\top$, while task CCR adds traceless oblique decoupling $\mathbf{G}_{\mu,\text{off}} = \mathbf{G}_{\mu,3}^{\text{raw}} - \mathbf{G}_{\mu,3}$ (`B24.2`).
   - **Cortical Riemannian Impedance (`s1_pid`):** Intrinsic error $\mathbf{e}_{\text{rot}} = \log_{\mathrm{SO}(3)}(\mathbf{R}_d\hat{\mathbf{R}}^\top)$ drives $\mathbf{K}_{\text{task}}$ and Denman–Beavers matrix-square-root critical damping $\mathbf{D}_{\text{task}} = 2\zeta_{\text{task}}\mathbf{I}_3^{1/2}(\mathbf{I}_3^{-1/2}\mathbf{K}_{\text{task}}\mathbf{I}_3^{-1/2})^{1/2}\mathbf{I}_3^{1/2}$.

2. **Verified Coordinate-Free Full Model Results (`ALL 19 SUBSYSTEMS TRUE`, `logs/coord_free_master_metrics.json` & `logs/standard_plot_summary.json`):**
   - **Mahony $\mathrm{SE}_2(3)$ (`B12`–`B13`):** `0.06°` 3D tilt error (both `w_oto=5.0` and `w_oto=0.0`); `0.0011°` false tilt under `+20 m/s²` (`~2g`); `99.49%` / `99.48%` gravity shear cancellation.
   - **3-Axis Passive Bode (`15.8 s`):** `APEO = 4,789.55 pts` (`Classic 4,729.02`, `r = +0.857`), `LatEC = 4,695.36 pts` (`Classic 3,191.21`, `r = +0.945`), `YawMA = 4,536.80 pts` (`Classic 4,291.79`, `r = +0.938`), **Combined = `14,021.71 pts`** (all three `< 5,000`, `Quiet = 0.000°`).
   - **18.0 s Voluntary 3D (`desired_rotation_vec`):** `0` aborts across all 10 phases (`±50°P/-45°P, ±35°R, ±50°Y`); Roll tracks `+33.90° / -34.23°` (`0.77–1.10°` err, `T95 = 1.10–1.77 s`).
   - **C1 Horizontal Shift (`desired_translation_vec`, `w_translation=1.0`, `u=0.55`):** AP `+1.681 cm` (`p1=+12.5°, p2=-13.6°`) & `-1.135 cm` (`p1=-8.0°, p2=+9.5°`), Lat `±0.511 cm` (`roll1=∓4.18°, roll2=±4.82°`, skull `|R| <= 1.52°`).
   - **Zheng `2g/3g` Frontal Sled (`14` runs):** `14/14` survived (`0` aborts), `vol_torque(u<=0) = 0.000e+00 Nm`; `2g: 39.57° → 37.17° (u=0) → 27.35° (u=+1, -26.4%)`; `3g: 49.64° → 47.98° (u=0) → 37.99° (u=+1, -20.8%)`, with `w_oto_rw = 0.012–0.020` at peak `3g`.

---

## 13. Phases 1–3 Extensions & `33/33` Functional TDD (`98/98` Assertions PASS)

1. **Phase 1 (`B25`–`B27`) — Kuo 20-DOF Uncoupled Cervical Spine (`HYOID_HeadNeckNeural_Model_Kuo20DOF.osim`):**
   - Replaced rigid `CoordinateCouplerConstraint`s with `20` independent cervical DOFs, `98` non-eye muscles (`26` multifidus muscles carrying Plan 2 SRS), `67` ligaments, and `8` intervertebral bushings (`build_hyoid_kuo_20dof_model.py`).
   - Full controllability `rank(G_mu,20) = 20` (`lambda_min = 0.0216`), bounded `1g` equilibrium `u0 in [0.0101, 0.2827]` (`max qddot = 0.015 deg/s²`), Euler column margin `lambda_min(K_disc + SRS - K_g,20) = +11.4094 Nm/rad`, `-37.3%` zigzag buckling suppression, and `80 N × 25 ms` flexion impact survival (`6.50°` peak, `0` aborts).
2. **Phase 2 (`B28`–`B30`) — 4-Priority Operational Space Control & $S^2$ Donders' Gaze:**
   - **Priority-0 (`SE(3)*` Station Wrench):** Routes `commanded_moment_vec` and `commanded_force_vec` onto any `task_station_body` / `task_station_offset` (`0.00%` lever error; `cerv4` isolates lower cervical joints).
   - **Priority-1 ($S^2$ Sightline):** `enable_gaze_ray_priority` tracks `desired_gaze_dir` on $S^2$ (`1.360°` err) with zero torsion along the gaze ray (`1.110e-16 Nm`), enforcing Donders'/Listing's law.
   - **Priority-2/3 (20-DOF ROM Redistribution & Khatib Nullspace):** Clamping `C0–C1` shifts work to `lower_sum = -16.46°`; toggling `use_dynamically_consistent_osc = true` (`N_1^T = I_d - J_w^T Lambda_1 J_w M_d^-1`) drops attitude acceleration leak from `144.04 rad/s²` to `4.79e-11 rad/s²`.
   - **Priority-4 ($\ker(\mathbf{J}_l)$ Co-Contraction):** Isometric SRS co-activation boosts mean activation `+0.147` (`0.032 → 0.179`) with `3.33e-16 Nm` net torque leak (`0.179°` drift).
3. **Phase 3 (`B31`–`B33`) — Coordinate-Free 12D LIP Adaptive RLS (`HeadNeckNeuralControllerAdaptive_plugin`):**
   - Zero RPY / zero freeze-time / zero leakage hacks (`B31.1`), exact `12D` Linear-in-the-Parameters superposition (`2.220e-16 Nm`, `B31.2`), and full `rank(H_fx) = 12/12` PE Gramian (`lambda_min = 1.043e-4`).
   - **Mode A (`B32`):** `3D so(3)` Quadrature Demodulator (`0.0000 dB`, `0.000°` across `18` phasors) + `12×12` Harmonic RLS cuts complex multisine error `-63.6%` (`0.0819 → 0.0298`) in `<= 4` iterations (`cone_margin = +3.6444`).
   - **Mode B (`B33`):** `3.5 Hz` Filtered-X SPR phase restoration (`raw = -3.03e-3 → fx = +1.89e-3`), CBF stability cone invariance (`min_cone_margin = +0.1831`), and continuous adaptation past `t = 3 s` under `+1.5 kg` eccentric helmet + `35%` muscle fatigue (`-35.2%` late RMS drop `8.948° → 5.801°`, `||d_theta(3->8s)|| = 0.8058`).

---

## 14. Diagnostic Audit of Residual Artifacts & Adaptive Controllability

Six concrete performance gaps were observed in the fresh time-domain and Bode plots on the un-retuned local `< 5,000` model:

1. **`5.7 Hz` Pitch Hold Oscillation (`+50°` extension, `14.3%` overshoot to `57.2°`):** Passive-Bode cortical settings (`omega_task = 7.2`, `c_musc_task = 0.0`, `K_recip_inhib = 0.0`) under-damp stiffened end-range extension ligaments + delayed CCR.
2. **Voluntary Yaw Static Shortfall (`+36.96° / -32.61°` vs `±50°`):** Unboosted `c_musc_task = 0` stalls against oblique elastic & bushing torsional stiffness at large axial rotation.
3. **C1 Shift `-16% to -24%` Static Offset & `5.77°` Retraction Pitch Kick:** `c_ff_shift = 2.70` / `ki_shift = 34.0` under-compensate Kuo ligament stiffness, and `use_dynamically_consistent_osc = false` leaks pitch acceleration during fast chin-tuck reversal.
4. **`7.93 Hz` APEO Roll-Off (`-2.89 dB / +52.3°`), `LatEC` XTalk (`1,460 pts`), `YawMA` Mid-Band Dip (`1.99–2.87 Hz`):** Result of halting local calibration right at `< 5,000` (`tau_lead_pole = 21 ms`) prior to TRUBA global CMA-ES refinement.
5. **Zheng `2g/3g` `u = 0` Excursion (`37.2° / 48.0°`) & `u = +1` Rebound (`-13.6°`):** `highg_oto_knee_mps2 = 0.0` lets `w_oto_rw` drop to `0.012` during `3g`, and accumulated `rot_err_int` whips back past neutral post-pulse at `u = +1`.
6. **Roll-to-Yaw Biomechanical Coupling (`10.99°–14.96°` during `±35°` Roll):** Natural cervical facet coupling combined with conservative cortical yaw hold gain.

### Multi-Run Adaptive Controllability Summary
- **Fixable immediately (`2–5` runs, zero code changes):** Mode A Harmonic RLS (`B32`) tunes all `12` brainstem/spinal reflex tensor weights to fix mid-band `0.5–4 Hz` `YawMA`/`APEO`/`LatEC` Bode gain & phase balance (`-63.6%` error); Mode B (`B33`) compensates sustained inertial loads/fatigue (`-35.2%`) and adds velocity damping ($\theta_{3..5,11}$) to quiet `5.7 Hz` ringing once `fx_omega_ref` is raised from `14.5` to `~40 rad/s`.
- **Fixable in `2–4` runs with a small LIP regressor extension + cross-trial $\hat{\boldsymbol{\theta}}$ retention:** Adding `3` cortical task columns ($\{I_3, G_{\mu,3}, K_{\text{disc},3}\}\mathbf{e}_{\text{rot}}$) + `2` nullspace shift columns ($\mathbf{K}_{\text{disc},d}\mathbf{q}_{\text{null}}$) eliminates voluntary yaw & C1 shift static shortfalls; enabling `use_dynamically_consistent_osc = true` cures the `5.77°` retraction transient immediately; persisting `adapt_theta` across repeated sled impacts (with integral reset on zero-crossing) learns higher anti-whiplash gains across `3–5` impacts.
- **Outside linear LIP parameter scope:** `APEO 7.93 Hz` `+52°` phase roll-off depends on fixed synaptic/filter poles (`tau_lead_pole = 21 ms`, muscle activation lag) rather than linear weights and requires shorter lead poles / global CMA-ES or an adaptive Laguerre/GOBF pole basis.

---

## 15. Converged 20-DOF `v2p4` QP-Free 6-Mode Architecture (`5 Bode < 2,800 + Vol3D`)

On the **`v2p4` 20-DOF / 96-muscle / 52-wrap plant** ([`osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim`](../osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim), champion [`logs/kuo20_v2p4_vol6_champion.json`](../logs/kuo20_v2p4_vol6_champion.json), `125/125` PASS in `tools/audit_literature_bounds.py`), the runtime Bounded QP is completely replaced by the **Mode 4 Proprioceptive $S^2$ Gain-Field Pure-ReLU E/I Lamina VII Premotor Rate-RNN**, and six architectural additions enable simultaneous convergence across all 5 passive Bode axes (`APEO 2,720`, `LatEC 2,412`, `YawMA 2,035`, `PitchMA 2,751`, `RollEC 1,926` Classic `G+P` at strict `acc = 1e-4`; all 5 Total `< 2,720` at `acc = 1e-3`) and cross-quadrant 3D voluntary tracking (`Vol3D = 1,368` at `1e-4` / `1,206` at `1e-3`, `OV = 0.0`):

1. **Literature-Bounded Conduction Delays, `8.49 ms` EMD & Fractional Causal Leads (`C_lead(s) = (1 + (τ_p + α_lead·τ_d)s)/(1 + τ_p s)`):**
   - `tau_2a_vn = 2.70 ms`, `tau_2b_cb = 3.06 ms`, `tau_3b_cun = 3.39 ms`, `tau_4a_unc = 2.00 ms`, `tau_4b_thal = 11.63 ms`, `tau_5_mvst = 3.69 ms`, `tau_spindle_ia/ii = 4.20 / 4.62 ms`, `tau_7a_alpha = 2.36 ms`, `tau_7b_gamma = 6.00 ms`, `tau_emd_s = 8.49 ms`, `tau_lead_pole = 31.77 ms`, and `alpha_lead = [0.0267 vestib, 0.1287 mvst, 0.0819 cb, 0.2103 motor]`.
2. **2-Knot SRS-Reset $S^2$ Gain-Field Inverse-Statics Feedforward (`evalNeckInverseStatics` + `180 ms` `gf_vol_slow`):**
   - Offline initialization equilibrates `26 × 2` (`18°` and `36°`) directional postures on $S^2$ while resetting cross-bridge SRS anchors (`srs_anchor = l_ce`), capturing pure steady-state ligament + passive-fiber restoring moments. Online, `gf_vol_slow_0..25` (`180 ms` LPF) drives `evalNeckInverseStatics` without injecting high-frequency spindle-loop positive feedback.
3. **Pose-Consistent Nullspace Projectors (`Pi_null_pose^T` & `N_dyn_pose`):**
   - Evaluates pose-updated $J_\omega(\hat{q})$ so voluntary ROM redistribution and Khatib $M_d^{-1}$ anti-buckling wrenches remain strictly orthogonal to 3D skull attitude at large combined Roll+Pitch+Yaw postures.
4. **Mode 4 Premotor Clamped-Synergist Leak Reduction (`sat_leak = 0.03` on `v2`):**
   - Prevents early ceiling saturation of small superficial synergists (`trap_cl`, `Omo_hyoid`) from attenuating the shared Lagrange multiplier $\boldsymbol{\lambda}_{\text{tot}}$ needed to recruit deep rotators (`obl_cap_inf`, `splen_cap`).
5. **Physiological Voluntary Renshaw Suppression (`k_ren *= (1 - 0.85 · vol_act_gate)`):**
   - Implements descending inhibition of ventral-horn Renshaw interneurons during active voluntary contractions (**Hultborn & Pierrot-Deseilligny, 1979**), lifting the steady-state motor-pool ceiling above `1/(1 + K_ren) = 0.804` during `Vol3D` with `0.00` change at `urgency = 0`.
6. **Earth-Vertical (`u_g u_g^T`) Yaw Integral Authority + Trajectory-Slew Anti-Windup (`int_slew_gate`):**
   - Keeps `k_iso_task = 0.0` (avoiding proportional instability on the `5×` smaller axial inertia $I_{yy} = 0.022\,\text{kg·m}^2$ across the `45 ms` cortical delay) while augmenting integral stiffness along gravity's vertical axis (`+1.25 · mean(K_disc,3) · u_g u_g^T`, `4.20 Nm` cap) gated by `int_slew_gate = 1 - 0.92 · smoothstep((‖ω_traj‖ - 0.10)/0.30)`.
