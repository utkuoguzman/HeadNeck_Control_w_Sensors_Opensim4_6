# Cerebellar–Brainstem Adaptive Microcircuit & NEST Co-Simulation Architecture

This document specifies the **unified, lesionable, 4-timescale cerebellar–brainstem adaptive control architecture** built directly into both [**`FixationController`**](../FixationController_plugin/FixationController.h) (ocular **Flocculus ↔ MVN/SVN**) and [**`HeadNeckNeuralController`**](../HeadNeckNeuralController_plugin/HeadNeckNeuralController.h) (cervical **Anterior Vermis ↔ Vestibulospinal VN**), along with the biological-to-NEST parameter mapping and swap contract.

---

## 1. Biological Separation of the Four Timescales

Following **Peterson & Houk (1991)**, **Fujita (1982)**, **Dean, Porrill & Stone (2010)**, **Clopath et al. (2014)**, and **Suvrathan, Payne & Raymond (2016, *Neuron*)**, motor adaptation and systems consolidation require four cleanly separated timescales so delayed sensory feedback does not cause $>4\text{ Hz}$ phase instability or premature forgetting:

| Layer / Mechanism | Mathematical Role | Eye (`FixationController`: Flocculus ↔ MVN) | Neck (`HeadNeckNeuralController`: Vermis ↔ VN) | Biological Value vs. OpenSim/NEST Co-Sim |
| :--- | :--- | :--- | :--- | :--- |
| **1. Granule–Golgi Temporal Basis ($\tau_{\text{GrC}}$)** | Laguerre-orthogonalized low-pass expansion capturing both gain & phase lead | `15, 55, 150 ms` | `20, 75, 220 ms` | `10–250 ms` *(identical in biology & co-sim)* |
| **2. PF→PC Eligibility Trace ($\tau_{\text{elig}}$)** | Peaked 2-stage alpha kernel matching closed-loop climbing-fiber lag | **`105 ms`** (`tau_p = 52.5 ms`) | **`50 ms`** (`tau_p = 25.0 ms`) | Visual loop lag `~105 ms`; Vestibulospinal lag `~50 ms` |
| **3. Fast Cortical Acquisition ($\tau_{\text{cortex}}$)** | PF → Purkinje Cell (`PF→PC`) error-driven plasticity | Co-sim: **`20 s`** (tests `4 s`) | Co-sim: **`15 s`** (tests `4 s`) | Biology: `15–45 min` (`900–2700 s`) |
| **4. Slow Brainstem Consolidation ($\tau_{\text{cons}}$)** | Transfer of persistent Purkinje bias into `MF → VN` weights | Co-sim: **`120 s`** (tests `18 s`) | Co-sim: **`90 s`** (tests `18 s`) | Biology: `4–24 hr` (`5–10× tau_cortex` in co-sim) |

---

## 2. Exact Continuous-Time Governing Equations

All signals remain strictly **coordinate-free on $\mathrm{SO}(3)$ / $\mathfrak{so}(3)$** and **100% sensor-driven (zero runtime ground truth)**.

### 2.1 Mossy-Fiber Streams ($s \in \{0, 1\}$ Eye / $s \in \{0, 1, 2\}$ Neck)
- **Eye (`FixationController`, angular velocity space in skull frame $H$, $s \in \{0, 1\}$):**
  - $s = 0$ (`aVOR`): $\mathbf{u}_0(t) = -\boldsymbol{\omega}_{\text{vest,del}}(t)$
  - $s = 1$ (`tVOR`): $\mathbf{u}_1(t) = \hat{D}^{-1}(t)\,\bigl(\mathbf{v}_{\text{head,del}}(t) \times \hat{\mathbf{g}}_{\text{cyc}}(t)\bigr)$
- **Neck (`HeadNeckNeuralController`, covariant torque space in trunk frame $T$, $s \in \{0, 1, 2\}$):**
  - Exact $\mathrm{SO}(3)$ geodesic stabilization error: $\boldsymbol{\xi}_{\text{err},T} = R_{WT}\,\log_{\mathrm{SO}(3)}\!\bigl(R_{\Delta,\text{est}}\,R_{\Delta,\text{traj}}^\top\bigr)$, $\boldsymbol{\omega}_{\text{err},T} = R_{AT}\hat{\boldsymbol{\omega}}_A - R_{WT}\boldsymbol{\omega}_{\text{traj}}$
  - $s = 0$ (`VCR` vestibular): $\mathbf{u}_0(t) = \bigl(\mathbf{K}_{g,3} + 0.5\,\mathbf{K}_{\text{disc},3}\bigr)\boldsymbol{\xi}_{\text{err},T} + 0.25\,\mathbf{G}_{\mu,3}\boldsymbol{\omega}_{\text{err},T}$
  - $s = 1$ (`CCR` cervical spindle): $\mathbf{u}_1(t) = \bigl(\mathbf{K}_{\text{disc},3} + 0.35\,\mathbf{G}_{\mu,3}\bigr)\,\mathbf{e}_{\text{ccr,pos}} + 0.08\,\mathbf{G}_{\mu,3}\,\mathbf{e}_{\text{ccr,vel}}$
  - $s = 2$ (Gravity-wrench static load bias): $\mathbf{u}_2(t) = g_{\text{scale}}\,R_{WT}\,\hat{\mathbf{e}}_y$, $g_{\text{scale}} = \max\!\bigl(0.5,\, \mathrm{tr}(\mathbf{K}_{g,3})/9\bigr)$ *(enables zero-droop steady feedforward cancellation of off-center helmets/loads via $3\times 3$ matrix weights)*.

### 2.2 Granule–Golgi Basis & Orthogonal Readout
For each tap $k \in \{0, 1, 2\}$ and input channel $j \in \{x, y, z\}$:
$$\dot{g}_{s,k,j} = \frac{u_{s,j} - g_{s,k,j}}{\tau_{\text{GrC},k}}, \qquad
b_{s,0,j} = g_{s,0,j}, \quad b_{s,1,j} = g_{s,0,j} - g_{s,1,j}, \quad b_{s,2,j} = g_{s,1,j} - g_{s,2,j}$$

### 2.3 Two-Stage Peaked Alpha Eligibility Kernel (Suvrathan et al. 2016)
Setting pole $\tau_p = \max(0.008\text{ s},\, 0.5\,\tau_{\text{elig}})$ produces low-frequency group delay $2\tau_p = \tau_{\text{elig}}$ (`105 ms` eye, `50 ms` neck):
$$\dot{e}_{1,s,k,j} = \frac{b_{s,k,j} - e_{1,s,k,j}}{\tau_p}, \qquad \dot{e}_{2,s,k,j} = \frac{e_{1,s,k,j} - e_{2,s,k,j}}{\tau_p}$$
This corresponds to the impulse kernel $h(t) = (t/\tau_p^2)\,e^{-t/\tau_p}$, matching the peaked `sinexp`/alpha `PF→PC` window used in NEST cerebellar models so $>4\text{ Hz}$ components are safely attenuated rather than sign-inverted.

### 2.4 Climbing-Fiber Error, $\mathrm{SO}(3)$-Equivariant $3\times 3$ Matrix Plasticity & Consolidation
- **Eye CF error:** delayed binocular retinal slip rotated into $H$ (`del_vis.est_R_EH * del_vis.ret_slip_E`), gated off in darkness and during saccades (`eyes_open_env > 0.2`, `1 - burst_env > 0.5`, `1 - sacc_blank > 0.5`).
- **Neck CF error:** sensor-only $\mathrm{SO}(3)$ geodesic tracking residual $\mathbf{e}_{\text{CF}} = \boldsymbol{\xi}_{\text{err},T} + 0.06\,\boldsymbol{\omega}_{\text{err},T}$.

To preserve **strict $\mathrm{SO}(3)$ rotational equivariance** (independent of coordinate basis and capable of learning 3D cross-axis coupling), each `(stream s, tap k)` stores full $3\times 3$ synaptic weight matrices $W_{\text{PC},s,k}, W_{\text{BS},s,k} \in \mathbb{R}^{3\times 3}$ (`cb_w_pc_{s}_{k}_{i}{j}`, `cb_w_bs_{s}_{k}_{i}{j}` — **162** Eye / **243** Neck states when `enable_cerebellar_adaptation = true`, **0** states when `false`). With isotropic stream normalization and radial Frobenius clamping ($\|D_{s,k}\|_F \le 6$, $\|W_{\cdot,s,k}\|_F \le L$):
$$D_{s,k} = \mathrm{clamp}_F\!\left(g_{\text{teach}}\,\frac{\kappa\,\mathbf{e}_{\text{CF}}\,\mathbf{e}_{2,s,k}^\top}{\epsilon_0 + \sum_{m=0}^2 \|\mathbf{e}_{2,s,m}\|^2},\; 6\right)$$
$$\dot{W}_{\text{PC},s,k} = \frac{g_{\text{plast}}}{\tau_{\text{cortex}}}\,D_{s,k} - \frac{g_{\text{cons}}}{\tau_{\text{cons}}}\,W_{\text{PC},s,k}, \qquad \dot{W}_{\text{BS},s,k} = +\frac{g_{\text{cons}}}{\tau_{\text{cons}}}\,W_{\text{PC},s,k}$$
*(when outward Frobenius projection reaches $\|W\|_F = L$, only the positive radial derivative component is projected out; when plasticity is lesioned and consolidation is off, weights hold exactly constant; during steady consolidation, $\sum (W_{\text{PC}} + W_{\text{BS}})$ is invariant while memory transfers from cortex to brainstem).*

Total adaptive correction injected into brainstem nuclei (`MVN/SVN` for eye, `LVN/MVST` for neck):
$$\boldsymbol{\Delta}_{\text{PC},s} = g_{\text{out}} \sum_{k=0}^2 W_{\text{PC},s,k}\,\mathbf{b}_{s,k}, \qquad \boldsymbol{\Delta}_{\text{BS},s} = \sum_{k=0}^2 W_{\text{BS},s,k}\,\mathbf{b}_{s,k}$$
*(For neck, a negative sign maps restorative torque along $-\sum W\,\mathbf{b}$ when scaled by supraspinal alertness $s_{\text{supra}}$; for eye, the learned $\boldsymbol{\Delta}_{\text{PC}} + \boldsymbol{\Delta}_{\text{BS}}$ adds directly into `om_vor_full` and `om_tvor_H` under PVP saccadic gating.)*

---

## 3. Unified Lesion Boolean API & Zero-Overhead Guarantee

Both **`FixationController`** and **`HeadNeckNeuralController`** expose the identical 9 properties and 6 `Stage::Velocity` diagnostic outputs:

| Property / Output | Default (Eye / Neck) | Neurobiological Meaning / Lesion Mapping |
| :--- | :--- | :--- |
| `enable_cerebellar_adaptation` | `false` / `false` | **Master structural gate:** when `false`, `extendAddToSystem()` registers **0** adaptive state variables (`cb_*`), yielding zero overhead and bit-identical baseline behavior. |
| `enable_cerebellar_plasticity` | `true` / `true` | **L7-PKCI / PF→PC LTD knockout:** when `false`, cortical learning freezes ($\dot{w}_{\text{PC}} = 0$ if $\tau_{\text{cons}}$ gated) while keeping trained readout active. |
| `enable_cerebellar_output` | `true` / `true` | **Shutoh et al. (2006) acute flocculectomy / muscimol inactivation:** when `false`, Purkinje output ($\Delta_{\text{PC}}$) is instantaneously zeroed while consolidated brainstem memory ($\Delta_{\text{BS}}$) remains intact. |
| `enable_brainstem_consolidation` | `true` / `true` | Enables slow transfer $w_{\text{PC}} \to w_{\text{BS}}$ (`MF→VN/MVN` plasticity). |
| `tau_adapt_eligibility` | `0.105` / `0.050` s | Peaked alpha eligibility window matching climbing-fiber feedback delay. |
| `tau_adapt_cortex` | `20.0` / `15.0` s | Fast cerebellar cortical acquisition time constant. |
| `tau_adapt_consolidation` | `120.0` / `90.0` s | Slow cerebellar-to-brainstem consolidation time constant. |
| `adapt_weight_limit` | `1.5` / `4.0` | Weight box saturation bound $\pm L$. |
| `adapt_teaching_gain` | `1.0` / `1.0` | Climbing-fiber teaching error sensitivity multiplier. |
| Outputs (`Stage::Velocity`) | — | `cb_adapt_w_pc_norm`, `cb_adapt_w_bs_norm`, `cb_adapt_pc_out`, `cb_adapt_bs_out`, `cb_adapt_total_out`, `cb_adapt_cf_err`. |

---

## 4. NEST Co-Simulation Boundary & Lesion Validation

When replacing the rate-based `FloccularAdaptiveCircuit` / `VermisAdaptiveCircuit` with a spiking NEST network at $\Delta t_{\text{NEST}} = 1\text{ ms}$:
1. **OpenSim → NEST (per step):** Stream mossy-fiber rates `(u_avor, u_tvor)` / `(u_vcr, u_ccr)` encoded as Poisson/rate-modulated `MF` spike trains, plus the zone-specific climbing-fiber error `cb_adapt_cf_err` (`NOT/DTN → IO`, firing around `~1 Hz` baseline with slip modulation).
2. **NEST Microcircuit:** `MF → GrC/GoC` temporal basis (`15–220 ms` synapses/delays) → `PF → PC` synapses running a NESTML **alpha/sinexp STDP eligibility kernel** peaking at `105 ms` (flocculus) / `50 ms` (vermis) → `PC` inhibition onto `DCN/VN` alongside `MF → VN` consolidated excitatory synapses.
3. **NEST → OpenSim:** Decode `DCN/MVN` Purkinje-modulated offset $\Delta_{\text{PC}}$ directly into the same injection point controlled by `enable_cerebellar_output`.
4. **Verified Proof Suite:** Run `python unit_tests/run_all.py --layer adaptive` (`B31` Zero-State, Matrix Allocation & OFF equivalence, `B32` Eye Flocculus↔MVN adaptation & acute lesion, `B33` Neck Anterior Vermis↔VN helmet/weakness adaptation & acute lesion, `B34` $\mathrm{SO}(3)$ $3\times 3$ matrix cross-axis learning, gravity-wrench droop cancellation & coupled 3D geodesic voluntary adaptation).
