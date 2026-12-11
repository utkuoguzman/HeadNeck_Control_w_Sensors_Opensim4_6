# Literature-Grounded Parameter Bounds, Neural Delays & Noise Calibration

*How do we keep a 61-parameter neuromuscular optimizer from curve-fitting with unrealistic gains, impossible conduction speeds, or artificial stiffness?*

Every free parameter in this model is bounded strictly by experimental neurophysiology and human cervical biomechanics before optimization ever begins. This document explains **which parts of the literature we drew upon** to anchor four pillars of the 20-DOF v2 controller—(1) biological sensorimotor noise, (2) neural delays and predictive lead compensation, (3) reflex, sensory-reweighting, and neuroanatomical tract gains, and (4) natural intervertebral coupling tolerances. For the mathematical transfer functions and block wiring of each pathway, refer directly to the corresponding tabs in the [**Interactive Neuromotor Block Explorer**](https://utkuoguzman.github.io/HeadNeck_Control_w_Sensors_Opensim4_6/neuromotor_block_explorer.html).

> **Machine-Readable Registry & Automated Auditor:** Complete literature `[lit_lo, lit_hi]`, nominal values, units, evidence tiers, and primary peer-reviewed citations for all 125 biomechanical, sensory, latency, reflex, observer, and voluntary parameters are stored in [`docs/literature_parameter_bounds.json`](literature_parameter_bounds.json) and can be verified against any `.osim` plant and champion JSON via [`tools/audit_literature_bounds.py`](../tools/audit_literature_bounds.py).

---

## 1. Biological Sensorimotor Noise (`BiologicalNoiseBank`)

Human head stabilization never operates on clean signals: vestibular hair cells, muscle spindles, tendon organs, and motor units all carry baseline firing irregularity plus signal-dependent variance that grows with stimulus intensity (**Faisal et al., 2008**). In particular, motor execution obeys **Harris & Wolpert's (1998)** signal-dependent noise law, where smaller deep neck muscles with fewer motor units exhibit higher relative force variability than large prime movers like the sternocleidomastoid.

To test robustness realistically without distorting integration step sizes, we implemented a `200 Hz` step-size-invariant Ornstein–Uhlenbeck noise bank smoothed via $C^2$ cubic B-splines across **9 physiological channels** (for sensor stream placement, see **`1A: Proprioception Sensors`**, **`1B: Vestibular Labyrinth`**, and **`5A: Alpha Motoneurons (E/I RNN)`** in the Block Explorer):

| Sensory / Motor Channel | Correlation $\tau$ | Floor & Signal-Dependent CV | Literature Anchor |
| :--- | :---: | :--- | :--- |
| **Regular Semicircular Canals** | `15 ms` | `0.010 rad/s`, `2.5% CV` | Karmali et al. (2016); Sadeghi et al. (2007) |
| **Irregular Semicircular Canals** | `12 ms` | `0.020 rad/s`, `5.0% CV` | Sadeghi et al. (2007) (high-CV calyx afferents) |
| **Regular Otoliths** | `20 ms` | `0.030 m/s²`, `0.4% CV` | Fernández & Goldberg (1976) |
| **Irregular Otoliths** | `15 ms` | `0.055 m/s²`, `1.5% CV` | Yu et al. (2012) |
| **Spindle Group Ia Afferents** | `20 ms` | `0.35 pps · env`, `2.5% CV` | Ribot-Ciscar et al. (2000); Edin & Vallbo (1990) |
| **Spindle Group II / Cuneate** | `30 ms` | `0.20 pps · env`, `1.5% CV` | Burke et al. (1978); Prochazka (1999) |
| **Golgi Tendon Organ (Ib)** | `20 ms` | `0.25 pps · env`, `1.5% CV` | Mileusnic & Loeb (2009) |
| **Capsular / Ligament Receptors** | `25 ms` | `0.005 · env`, `4.0% CV` | Solomonow (2004); Grigg (1994) |
| **Motor Execution (SDN)** | `60 ms` | `(0.0015 ⊕ 3.5% CV) · √(60 / F_max)` | Harris & Wolpert (1998); Faisal et al. (2008) |

---

## 2. Physiological Inter-Block Neural Delays, EMD & Predictive Lead (`14D`)

One of the clearest lessons from our diagnostic work was that timing cannot be hand-waved. Every millimeter of axon and every chemical synapse adds pure phase lag that grows linearly with frequency ($\Delta\phi = -360^\circ f \tau$). In humans:

- **Vestibulocollic EMG latency** begins around `13 ms` for click-evoked sternocleidomastoid responses (**Colebatch et al., 1994**) and `15–25 ms` for electrical vestibular stimulation (**Forbes et al., 2013, 2020**).
- **Cervicocollic stretch reflexes** arrive at `25–50 ms` EMG depending on segmental pathway (**Ito et al., 1997; Brault et al., 2000**).
- **Electromechanical delay (EMD)**—spanning neuromuscular transmission, excitation–contraction coupling, and series-elastic slack take-up—adds another `10–22 ms` between neural drive and physical muscle force (**Cavanagh & Komi, 1979; Brault et al., 2000; Siegmund et al., 2003**).
- **Partial predictive lead:** While **Miall et al. (1993)** proposed that the cerebellum acts like a Smith predictor to offset feedback delays, our probe proved that **100% causal inversion** of neural + muscle lag pumps artificial high-frequency phase advance (`+47–50°` at `4–8 Hz`) and amplifies high-frequency ringing (`> 8.5 Hz`). We therefore scale each pathway's lead compensator by a bounded fraction `alpha_lead_* ∈ [0, 1]` rather than forcing full inversion. *(See **`🧠 Detailed Anatomical View (Subsystems 1A–5C & Delays)`** in the Block Explorer for the complete axonal delay map.)*

| Pathway / Mechanism | Legacy Default | Human Lit. Nominal | Audited `[lo, hi]` | **`v2p4` Champion** | Literature & Anatomical Basis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Vestibular irregular → MVN/LVN (`tau_2a_vn`) | `2.0 ms` | `2.5 ms` | `[1.5, 4.5] ms` | **`2.70 ms`** | Primary VIIIth-nerve conduction (Colebatch et al., 1994) |
| Vestibular mossy fiber → Cerebellum (`tau_2b_cb`) | `3.0 ms` | `3.5 ms` | `[2.0, 6.0] ms` | **`3.06 ms`** | Vestibulocerebellar afferent transit |
| Cuneate / ECN → Cerebellum (`tau_3b_cun`) | `3.0 ms` | `4.5 ms` | `[2.5, 8.0] ms` | **`3.39 ms`** | Ascending dorsal-column proprioceptive decoding |
| Uncinate fasciculus `rFN` → VN (`tau_4a_unc`) | `1.5 ms` | `2.0 ms` | `[1.0, 4.0] ms` | **`2.00 ms`** | Deep cerebellar efference projection |
| Cerebello-thalamo-cortical (`tau_4b_thal`) | `13.0 ms` | `13.0 ms` | `[10.0, 18.0] ms` | **`11.63 ms`** | `rFN` → VL thalamus → M1 cortex |
| Medial vestibulospinal tract (`tau_5_mvst`) | `2.5 ms` | `5.0 ms` | `[2.0, 12.0] ms` | **`3.69 ms`** | Brainstem VN → cervical cord (Forbes et al., 2013, 2020) |
| Spindle Group Ia afferent (`tau_spindle_ia`) | `1.0 ms` | `2.5 ms` | `[1.0, 8.0] ms` | **`4.20 ms`** | Fast myelinated neck stretch afferent (Ito et al., 1997) |
| Spindle Group II afferent (`tau_spindle_ii`) | `2.5 ms` | `6.0 ms` | `[2.0, 15.0] ms` | **`4.62 ms`** | Slower secondary spindle afferent to ECN/cord |
| Ventral root $\alpha$-motor axon (`tau_7a_alpha`) | `2.5 ms` | `2.5 ms` | `[2.0, 4.5] ms` | **`2.36 ms`** | Spinal cord → neuromuscular junction |
| Ventral root $\gamma$-fusimotor axon (`tau_7b_gamma`) | `2.5 ms` | `6.0 ms` | `[3.5, 10.0] ms` | **`6.00 ms`** | Slower thin myelinated $A\gamma$ efferent to spindles |
| **Electromechanical delay (`tau_emd_s`)** | `0.0 ms` | `12.0 ms` | `[8.0, 22.0] ms` | **`8.49 ms`** | NMJ + E–C coupling + slack (Cavanagh & Komi, 1979; Brault et al., 2000) |
| **Shared lead filter pole (`tau_lead_pole`)** | `8.0 ms` | `30.0 ms` | `[15.0, 95.0] ms` | **`31.77 ms`** | Causal biproper lead high-frequency roll-off pole |
| **Pathway lead strengths (`alpha_lead_*`)** | `1.00` | `0.20` (`m: 0.05`) | `[0.00, 0.35]` (`m ≤ 0.25`) | **`0.027 / 0.129 / 0.082 / 0.210`** | Fractional predictive lead (`vestib / mvst / cb / motor`; Miall et al., 1993) |

---

## 3. Reflex, Sensory Reweighting & v2 Tract Bounds (`47D`)

Our controller uses **zero Euler-axis branches**; instead, scalar invariants weight four physical Simbody tensors (inertia, gravity stiffness, passive disc stiffness, and muscle capacity—detailed in **`3B: Vestibular Nuclei (VCR)`** and **`3A: Spinal Reflexes (CCR)`** of the Block Explorer). During optimization (`scripts/optimize_5axis_bode_local.py`), we map those invariants bijectively to physical stiffness, damping, and time-constant eigenvalues so every parameter can be checked directly against experimental human literature:

- **Static & Passive Stiffness Anchors:** In-vivo human neck passive stiffness spans `0.57–17.76 Nm/rad` in pitch/roll (**McGill et al., 1994**) and `~2.08 Nm/rad` in yaw (**Peng et al., 1996**), with total reflex-augmented stiffness reaching up to `~38–40 Nm/rad` during trunk tilts (**Happee et al., 2017, 2023; Kuo et al., 2019**). Gravity supplies no restoring stiffness around vertical yaw, so `K_ton[yaw]` is permitted down to `0.0`.
- **Vestibular Canal, Otolith & Velocity-Storage Anchors:** Semicircular canal damping spans `0.1–5.0 Nms/rad` (**Winters & Stark, 1985; Simoneau et al., 2008; Forbes et al., 2013**); horizontal vs. gravity-coupled vertical velocity-storage decay follows **Raphan et al. (1979)**, **Dai et al. (1999)**, and **Laurens & Angelaki (2011)**; peripheral otolith and irregular calyx lead dynamics follow **Fernández & Goldberg (1971, 1976)** and **Schor et al. (1988)**; and tilt-vs-translation crossover (`~0.1–0.3 Hz`) follows **Angelaki et al. (1999, 2004)** and **Bos & Bles (2002)**.
- **Cerebellar `rFN` Sensory Reweighting Anchors:** Bimodal body-in-space neurons in the rostral fastigial nucleus (**Brooks & Cullen, 2009, 2013, 2014**) drive **Peterka (2002, 2018)** inverse-variance reweighting—up-weighting vestibular stiffness/damping (`~2.5×`) while softening proprioceptive head-on-trunk stiffness (`w_CCR >= 0.45`) during trunk tilts without altering linear translation compliance.
- **v2 Neuroanatomical Tract Anchors:** C5–T1 ascending spinovestibular gains reflect short-latency cervical projections to MVN/LVN (**Bankoul & Neuhuber, 1990; Xiong & Matsushita, 2001**); PRF/MRF reticulospinal compliant-chain sharing and viscous damping reflect pontomedullary axial tone control (**Peterson et al., 1978, 1979**); and Henneman size-principle weighting reflects deep slow-twitch vs. superficial fast-twitch cervical histochemistry (**Henneman et al., 1965; Kamibayashi & Richmond, 1998; Boyd-Clark et al., 2001**).

<details>
<summary><strong>Click to expand exact 47D numerical optimization bounds table (29D Base + 12D s_rw Tilt + 6D v2 Tracts)</strong></summary>

#### A. Baseline, Translation & Yaw Control (`29D`)
| Parameter | Audited `[lo, hi]` | Units | Key Literature Anchor |
| :--- | :--- | :--- | :--- |
| `K_ton[Roll, Yaw, Pitch]` | `[1.0, 7.0]`, `[0.0, 7.0]`, `[3.0, 14.0]` | $\mathrm{Nm/rad}$ | McGill et al. (1994); Peng et al. (1996); Happee et al. (2017) |
| `Ki_ton_xz[Pitch]` | `[0.0, 9.0]` | $\mathrm{Nm/(rad\cdot s)}$ | Happee et al. (2017) graviceptive drift integral |
| `D_sc[Roll, Yaw, Pitch]` | `[0.20, 2.4]`, `[0.01, 2.4]`, `[0.02, 2.4]` | $\mathrm{Nms/rad}$ | Winters & Stark (1985); Simoneau et al. (2008); Forbes et al. (2013) |
| `p_sc_yaw` / `dp_sc_xz[0, 1]` | `[0.35, 3.0]` / `[1.0, 15.0]` | $\mathrm{rad/s}$ | Raphan et al. (1979); Dai et al. (1999); Laurens & Angelaki (2011) |
| `K_phas[Roll, Pitch]` | `[1.0, 26.0]`, `[0.0, 18.0]` | $\mathrm{Nms/m}$ | Fernández & Goldberg (1976); Schor et al. (1988) |
| `K_ccr[Roll, Yaw, Pitch]` | `[0.10, 4.0]` each | $\mathrm{Nm/rad}$ | Peng et al. (1996); Forbes et al. (2013) |
| `p_ton` / `p_phas` / `p_ccr` | `[4.0, 28.0]` / `[0.08, 3.5]` / `[8.0, 95.0]` | $\mathrm{rad/s}$ | Fernández & Goldberg (1976); Peng et al. (1996); Forbes et al. (2013) |
| `z_phas` / `z_sc` / `z_ccr` | `[0.0, 0.08]` / `[0.0, 0.025]` *(lit-delay)* / `[0.002, 0.18]` | $\mathrm{s}$ | Fernández & Goldberg (1971, 1976); Mileusnic et al. (2006) |
| `c_oto_schur` / `tau_oto_schur` | `[4.0, 45.0]` / `[0.50, 2.8]` | `–` / $\mathrm{s}$ | Angelaki et al. (1999, 2004); Bos & Bles (2002) |
| `kappa_obliq_ccr` / `kappa_buckle` | `[0.0, 4.0]` / `[0.35, 2.0]` | `–` | Vasavada et al. (1998); Kuo et al. (2019, 2024) |
| `tau_lead_pole` / `tau_premotor_ode` | `[0.015, 0.095]` / `[0.005, 0.028]` | $\mathrm{s}$ | Peng et al. (1996); Forbes et al. (2013); Happee et al. (2017) |
| `c_inert_sc` / `vcr_compliant_share` | `[0.0, 0.35]` *(lit-delay)* / `[0.0, 0.25]` | `–` | Fernández & Goldberg (1971); Kuo et al. (2019) |

#### B. Continuous `s_rw` Tilt Reweighting Increments (`12D`)
| Parameter | Audited `[lo, hi]` | Units | Key Literature Anchor |
| :--- | :--- | :--- | :--- |
| `K_ton_rw_xz[0, 1]` | `[0.0, 12.0]`, `[0.5, 30.0]` | $\mathrm{Nm/rad}$ | Peterka (2002); Keshner & Peterson (1995); Happee et al. (2017) |
| `D_sc_rw_xz[0, 1]` | `[0.0, 2.5]`, `[0.5, 4.8]` | $\mathrm{Nms/rad}$ | Forbes et al. (2013); Simoneau et al. (2008) |
| `K_ccr_rw_xz[0, 1]` | `[6.0, 50.0]`, `[0.5, 24.0]` | $\mathrm{Nm/rad}$ | Happee et al. (2023); Kuo et al. (2019); McGill et al. (1994) |
| `D_ccr_rw_xz[0, 1]` | `[0.5, 6.5]`, `[0.2, 6.0]` | $\mathrm{Nms/rad}$ | Forbes et al. (2013); Simoneau et al. (2008) |
| `rfn_vcr_boost_gain` / `rfn_ccr_soften_frac` | `[0.0, 2.5]` / `[0.0, 0.55]` | `–` | Brooks & Cullen (2009, 2013, 2014); Peterka (2002) |
| `rfn_canal_lead_add_s` / `rfn_psc_boost_gain` | `[0.0, 0.22]` / `[0.0, 2.5]` | $\mathrm{s}$ / `–` | Baker et al. (1985); Wilson et al. (1995); Dai et al. (1999) |

#### C. v2 Neuroanatomical Tract Parameters (`6D`)
| Parameter | Audited `[lo, hi]` | Units | Key Literature Anchor |
| :--- | :--- | :--- | :--- |
| `k_spinovest_pos` / `d_spinovest_vel` | `[0.0, 2.5]` / `[0.0, 12.0]` | `–` / $\mathrm{rad/s}$ | Bankoul & Neuhuber (1990); Xiong & Matsushita (2001) |
| `c_spinovest_rfn` | `[0.0, 0.12]` | $\mathrm{s}$ | Lower-cervical base-shear input to `rFN` |
| `retic_ccr_compliant_share` / `d_retic_postural` | `[0.0, 0.85]` / `[0.0, 0.08]` | `–` / $\mathrm{s}$ | Peterson et al. (1978, 1979) |
| `k_size_principle` | `[0.0, 0.75]` | `–` | Henneman et al. (1965); Kamibayashi & Richmond (1998); Boyd-Clark et al. (2001) |

</details>

---

## 4. Physiological Cervical Coupling Tolerances & Pure Outside-Band (`> 8.5 Hz`) HF Scoring

Human cervical vertebrae do not move along strictly decoupled orthogonal axes: in-vivo 3D MRI and biplane radiography show that C0–C2 exhibits contralateral coupling while C2–C7 exhibits strong ipsilateral roll–yaw coupling driven by 45°-inclined facet joints (**Ishii et al., 2004, 2006; Panjabi et al., 2001; Anderst et al., 2015**). Penalizing natural coupled roll or yaw down to `0.0°` forces artificial co-contraction. Our Bode scorer (`scripts/run_kuo20dof_hyoid72_bode.py`) therefore applies literature-grounded deadbands before crosstalk penalties activate:

- **Sagittal perturbations (`APEO`, `PitchMA`):** `0.5°` symmetry floor on roll and yaw.
- **Coronal perturbations (`LatEC`, `RollEC`):** coupled yaw allowed up to `30%` of roll (`1.5°–3.0°`), pitch up to `12%` (`0.8°–1.5°`).
- **Axial perturbations (`YawMA`):** coupled roll allowed up to `25%` of yaw (`1.5°–3.0°`), pitch up to `12%` (`0.8°–1.5°`).
- **Pure Outside-Band (`> 8.5 Hz`) High-Frequency Penalty & Online Runaway Guard:** Because nonlinear Hill-type muscles naturally generate `2f` and `3f` harmonics inside the `0.12–8.0 Hz` operational multisine band, high-frequency chatter is evaluated strictly **outside** the operational band (`f > 8.5 Hz` vs. operational signal RMS):
  $$\text{HF}_{\text{pen}} = 25\,\text{RMS}_{>8.5\,\text{Hz}}^2 + 1.5\,\max\!\bigl(0,\; \%\text{HF}_{>8.5/\text{op}} - 5.0\bigr)^2$$
  paired with an online Hann-windowed `> 9.5 Hz` early-abort guard (`6.5 °/s` on Bode; `25.0 °/s` on `Vol3D`).

### Converged `v2p4` 6-Mode Champion Eigen-Gains & Cortical Parameters (`logs/kuo20_v2p4_vol6_champion.json`)

- **Reflex Eigen-Gains `[Roll, Yaw, Pitch]`:** `K_ton = [2.75, 1.92, 2.65] Nm/rad`, `Ki_ton_xz = [0.06, 3.81] Nm/(rad·s)`, `D_sc = [0.40, 0.76, 0.20] Nms/rad` (`p_sc_yaw = 1.19`, `dp_sc_xz = [8.93, 8.58] rad/s`, `z_sc = 22.71 ms`), `K_phas = [14.55, 2.00, 0.56] Nms/m` (`p_phas = 0.30 rad/s`, `z_phas = 14.51 ms`), `K_ccr = [0.56, 0.37, 0.34] Nm/rad` (`p_ccr = 80.15 rad/s`, `z_ccr = 5.64 ms`).
- **`rFN` Tilt Reweighting `[Roll, Pitch]`:** `K_ton_rw_xz = [0.08, 10.45] Nm/rad`, `D_sc_rw_xz = [0.72, 2.58] Nms/rad`, `K_ccr_rw_xz = [9.93, 0.62] Nm/rad`, `D_ccr_rw_xz = [1.17, 1.70] Nms/rad`, `rfn_canal_lead_add_s = 68.27 ms`.
- **Observer, Spinal & Cortical Voluntary:** `Kp_mahony = 0.764 rad/s`, `w_oto_mahony = 0.537`, `tau_premotor_ode = 9.75 ms` (`Mode 4`, `sat_leak = 0.03`), `K_renshaw = 0.243` (vol-gated `1 - 0.85·g_vol`), `K_gamma_dyn/stat = 0.578 / 0.698`, `k_size_principle = 0.367`, `k_spinovest_pos/vel = 0.702 / 4.115`, `omega_task = 3.97 rad/s`, `zeta_task = 0.825`, `c_grav/musc/disc_task = 0.381 / 0.139 / 0.339`, `ki_task = 1.232` (+ `1.25·mean(K_disc3)·u_g u_g^T` w/ `int_slew_gate`), `fc_voluntary = 4.73 Hz`, `trajectory_tau = 0.296 s` (**`125/125` PASS** in `tools/audit_literature_bounds.py`).

---

## 5. Key Calibration References

1. **Anderst, W. J., Donaldson, W. F., Lee, J. Y., & Kang, J. D. (2015).** Three-dimensional intervertebral kinematics in the healthy and fusion-adjacent cervical spine. *Spine*, 40(14).
2. **Angelaki, D. E., et al. (1999)**, *J. Neurosci.*, 19(1), 316–327; **Angelaki et al. (2004)**, *Nature*, 430, 560–564.
3. **Baker, J., Goldberg, J., & Peterson, B. (1985).** Spatial and temporal response properties of the vestibulocollic reflex in decerebrate cats. *J. Neurophysiol.*, 54(3), 735–756.
4. **Bankoul, S., & Neuhuber, W. L. (1990)**, *Exp. Brain Res.*, 79(2), 405–411; **Xiong, G., & Matsushita, M. (2001)**, *Exp. Brain Res.*, 141(2), 204–217.
5. **Bos, J. E., & Bles, W. (2002).** Theoretical considerations on canal–otolith interaction and an observer model. *Biol. Cybern.*, 86(3), 191–207.
6. **Brault, J. R., Siegmund, G. P., & Wheeler, J. B. (2000)**, *Clin. Biomech.*, 15(6), 426–435; **Siegmund et al. (2003)**, *Spine*, 28(7), 671–679.
7. **Brooks, J. X., & Cullen, K. E. (2009, 2013, 2014).** Multimodal integration in rostral fastigial nucleus / vestibular–proprioceptive cancellation. *J. Neurosci.* & *J. Neurophysiol.*
8. **Cavanagh, P. R., & Komi, P. V. (1979).** Electromechanical delay in human skeletal muscle. *Eur. J. Appl. Physiol.*, 42(3), 159–163.
9. **Colebatch, J. G., Halmagyi, G. M., & Skuse, N. F. (1994).** Myogenic potentials generated by a click-evoked vestibulocollic reflex. *J. Neurol. Neurosurg. Psychiatry*, 57(2), 190–197.
10. **Faisal, A. A., Selen, L. P. J., & Wolpert, D. M. (2008)**, *Nat. Rev. Neurosci.*, 9(4), 292–303; **Harris, C. M., & Wolpert, D. M. (1998)**, *Nature*, 394, 780–784.
11. **Fernández, C., & Goldberg, J. M. (1971, 1976).** Semicircular canal and otolith afferent physiology. *J. Neurophysiol.*, 34(4) & 39(5).
12. **Forbes, P. A., et al. (2013)**, *Exp. Brain Res.*, 226(1), 1–14; **Forbes et al. (2020)**, *J. Neurosci.*, 40(9), 1874–1887.
13. **Happee, R., et al. (2017)**, *J. Biomech.*, 58, 203–211; **Happee, R., Kotian, V., & de Winkel, K. N. (2023)**, *Front. Neurol.*, 14, 1266345.
14. **Henneman, E., Somjen, G., & Carpenter, D. O. (1965)**, *J. Neurophysiol.*, 28(3), 560–580; **Kamibayashi, L. K., & Richmond, F. J. R. (1998)**, *Spine*, 23(12), 1314–1323; **Boyd-Clark et al. (2001)**, *J. Anat.*, 199(6), 709–716.
15. **Ishii, T., et al. (2004, 2006).** Upper and subaxial cervical spine coupled kinematics. *Spine*, 29(7) & 31(2).
16. **Keshner, E. A., & Peterson, B. W. (1995).** Mechanisms controlling human head stabilization I & II. *J. Neurophysiol.*, 73(6), 2293–2312.
17. **Kuo, C., et al. (2019, 2024).** Cervical spine passive mechanics & ligament dynamics. *J. R. Soc. Interface*.
18. **McGill, S. M., Jones, K., Bennett, G., & Bishop, P. J. (1994).** Passive stiffness of the human neck. *Clin. Biomech.*, 9(3), 193–198.
19. **Miall, R. C., Weir, D. J., Wolpert, D. M., & Stein, J. F. (1993).** Is the cerebellum a Smith predictor? *J. Motor Behav.*, 25(3), 203–216.
20. **Panjabi, M. M., et al. (1998)**, *Clin. Biomech.*, 13(1), 11–17; **Panjabi et al. (2001)**, *Spine*, 26(24), 2692–2700.
21. **Peng, G. C. Y., Hain, T. C., & Peterson, B. W. (1996)**, *Biol. Cybern.*, 75(4), 309–319; **Peng et al. (1999)**, *IEEE Trans. Biomed. Eng.*, 46(11), 1269–1280.
22. **Peterka, R. J. (2002)**, *J. Neurophysiol.*, 88(3), 1097–1118; **Peterka (2018)**, *Handb. Clin. Neurol.*
23. **Peterson, B. W., et al. (1978)**, *Exp. Brain Res.*, 32(4), 471–489; **Peterson (1979)**, *Annu. Rev. Physiol.*, 41, 127–140.
24. **Raphan, T., Matsuo, V., & Cohen, B. (1979)**, *Exp. Brain Res.*, 35(2), 229–248; **Dai et al. (1999)**, *Exp. Brain Res.*, 126; **Laurens, J., & Angelaki, D. E. (2011)**, *Front. Syst. Neurosci.*, 5, 88.
25. **Simoneau, M., Denninger, M., & Hain, T. C. (2008)**, *J. Biomech.*, 41(10), 2097–2104; **Winters, J. M., & Stark, L. (1985)**, *IEEE Trans. Biomed. Eng.*, 32(10), 826–839.
26. **Vasavada, A. N., Li, S., & Delp, S. L. (1998).** Influence of muscle morphometry and moment arms on the moment-generating capacity of human neck muscles. *Spine*, 23(4), 412–422.
