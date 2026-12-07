# Systematic Ablation, Constructive "Lessons Learned" & Virtual Lesion Study Plan

*If our neuromotor model is truly neurophysiological—and not merely a curve-fit—then building it up piece by piece should reproduce the functional leaps described in the literature, and knocking out any anatomical block should produce the exact clinical or dynamical deficit observed in human patients and animal experiments.*

This document lays out our pre-registered experimental plan for the **20-DOF v2 head–neck model** (`HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim`). Its core strength is that **every *a priori* expectation is anchored in published experimental literature before the lesions are run**, separating two distinct roles of the literature:

1. **Literature we utilized to construct the model** (anatomical pathways, reflex dynamics, passive mechanics, and timing bounds).
2. **Literature that gives us falsifiable *a priori* predictions** for what must happen when each block is added or lesioned.

For the detailed equations, transfer functions, and axonal delay branches inside any anatomical module referenced below, consult the matching tab in the [**Interactive Neuromotor Block Explorer**](https://utkuoguzman.github.io/HeadNeck_Control_w_Sensors_Opensim4_6/neuromotor_block_explorer.html).  
**Status:** Design, *a priori* literature hypotheses (`47` verified references), and early empirical checks finalized — ready to populate fully once the TRUBA literature-delay optimization chain (`7157399–7157401`) finishes.

---

## 1. Why Three Complementary Studies — and Four Test Protocols?

A common pitfall in computational biomechanics is testing ablations solely on small-signal passive Bode perturbations. Under small, quiet vibrations, protective reflexes (ligament mechanoreceptors, Golgi tendon organs), voluntary corollary discharge (efference cancellation, fusimotor biasing), and contextual sensory reweighting barely activate—making essential biology look "redundant."

To avoid that blind spot, we pair **three experimental designs** with a **four-protocol evaluation battery** (all verified at strict `SemiExplicitEuler2`, `acc = 1e-4`, neck-only isolation):

- **Study A — Constructive "Lessons Learned" Ladder (`L0 → L5`):** Starting from the passive osteoligamentous spine and adding one physiological layer at a time to quantify what each milestone contributed.
- **Study B — Acute Virtual Lesions (`B1–B25`):** Freezing the final v2 champion and knocking out one anatomical block at a time *without re-tuning*, mimicking acute clinical lesions or reversible inactivation.
- **Study C — Chronic Compensation Ablations (`C1–C4`):** Re-optimizing the remaining intact pathways on four headline lesions to answer the classic reviewer question: *"Did performance drop only because the remaining gains were never allowed to adapt?"*

| Protocol | Task / Experimental Stimulus | What It Measures | Primarily Exposes |
| :--- | :--- | :--- | :--- |
| **P1 — 5-Axis Bode** | `APEO`, `LatEC`, `YawMA`, `PitchMA`, `RollEC` (`20.8 s`, `acc=1e-4`) | Gain error, phase error, HF noise (`> 8.5 Hz`), crosstalk, survival | VCR (tonic/canal/phasic), CCR, `rFN`, delays, lead, reticulospinal |
| **P2 — Voluntary & C1 Glide** | `30°` yaw/pitch turns + horizontal C1 shift (`urgency > 0`) | Tracking RMSE, overshoot, settling time, C1 shift error | Efference cancellation, fusimotor `γ`, Mahony observer, decoder, anti-buckling |
| **P3 — High-G Sled (`2g–3g`)** | Relaxed (`u = 0`) frontal/rear sled acceleration pulses | Peak flexion/extension, time-to-peak, joint ROM, survival | Phasic otoliths, ligament reflex, GTO `Ib`, C5–T1 spinovestibular, anti-buckling |
| **P4 — Sensory Conflict (L9)** | 9-condition trunk-tilt vs. linear-acceleration suite | `s_rw` selectivity ratio, tilt-vs-translation separation (`/9` pass) | Cerebellar `rFN` reweighting, Mahony observer, spinovestibular |

---

## 2. Study A — Constructive "Lessons Learned" Ladder (`L0 → L5`)

Walking upward from the passive neck column to the complete v2 controller tells the scientific story of why each biological layer exists:

1. **`L0` — Passive Osteoligamentous Spine + Resting Tone (`5C: Musculoskeletal & Eye Plant`):**  
   *Literature basis & a priori expectation:* Cadaveric testing by **Panjabi et al. (1998)** showed that the isolated human cervical spine buckles under just **`10.5 ± 3.8 N`**—roughly one-fifth of head weight—meaning passive tissues provide only ~20% of upright stability. Without active reflexes, we expect an underdamped mechanical resonance near **`1.5–2.5 Hz`** (`gain > 1`), pronounced gravity sag, and high buckling vulnerability (**Goldberg & Peterson, 1986; Keshner & Peterson, 1995**).
2. **`L1` — Adding Spinal Reflexes & Anti-Buckling (`1A: Proprioception Sensors`, `3A: Spinal Reflexes (CCR)`):**  
   *Literature basis & a priori expectation:* Deep neck muscles hold some of the highest muscle-spindle densities in the human body (**Richmond & Abrahams, 1979; Boyd-Clark et al., 2002**). Enabling CCR, GTO `Ib`, Renshaw, ligament, and anti-buckling loops should restore static column stability (**Panjabi, 1992, 1998**) and damp resonance in *trunk coordinates*. Yet because CCR pulls the head *with* the trunk (**Peterson et al., 1985**), `L1` must still fail head-in-space stabilization during trunk tilts and yaw (`PitchMA`, `RollEC`, `YawMA` space gain → `1`), closely resembling bilateral vestibular loss (**Guitton et al., 1986; Shupert & Horak, 1996**).
3. **`L2` — Adding Brainstem VCR Without `rFN` Reweighting (`1B: Vestibular Labyrinth`, `3B: Vestibular Nuclei (VCR)`):**  
   *Literature basis & a priori expectation:* Adding spatial negative feedback from otoliths (`< 1 Hz`) and semicircular canals (`0.5–8 Hz`) produces a dramatic drop in mid-band resonance (**Schor & Miller, 1981; Baker et al., 1985; Peng et al., 1996, 1999**). However, two bottlenecks should remain: without contextual reweighting, a single fixed VCR/CCR blend cannot simultaneously satisfy linear translation (`APEO`/`LatEC`) and trunk tilt (`PitchMA`/`RollEC`); and minimal delays + `100%` lead create artificial high-frequency phase advance (`+20° to +50°` at `2.5–8 Hz`).
4. **`L3` — Adding Cerebellar `rFN` / Peterka Sensory Reweighting (`2B: Cerebellar State Estimation`):**  
   *Literature basis & a priori expectation:* Bimodal neurons in the rostral fastigial nucleus combine vestibular and neck proprioceptive cues to estimate body-in-space motion (**Brooks & Cullen, 2009**), enabling **Peterka (2002)** inverse-variance reweighting that boosts space stabilization during trunk tilt (`PitchMA`/`RollEC`) while leaving translational compliance (`APEO`/`LatEC`) intact (**Happee et al., 2017**).
5. **`L4` — Adding v2 Neuroanatomical Tracts (`7155411` Baseline):**  
   *Literature basis & a priori expectation:* Adding C5–T1 ascending spinovestibular afferents (**Bankoul & Neuhuber, 1990; Xiong & Matsushita, 2001**), pontomedullary reticulospinal damping (**Peterson et al., 1978, 1979**), and Henneman slow-deep vs. fast-superficial recruitment (**Henneman et al., 1965; Kamibayashi & Richmond, 1998; Boyd-Clark et al., 2001**) should quiet 20-DOF high-frequency ringing (`> 8.5 Hz`) and improve `3g` sled load sharing, while leaving the high-frequency phase-lead floor unresolved.
6. **`L5` — Adding Literature-Bounded Delays, EMD & Non-Aggressive Lead (`7157401` Target; `🧠 Detailed Anatomical View`):**  
   *Literature basis & a priori expectation:* Restoring realistic conduction latencies (`13–25 ms` VCR EMG, `25–50 ms` CCR; **Colebatch et al., 1994; Ito et al., 1997; Forbes et al., 2013, 2020**) plus neuromuscular electromechanical delay (`10–22 ms`; **Cavanagh & Komi, 1979; Brault et al., 2000; Siegmund et al., 2003**) and relaxing `100%` causal lead to partial cerebellar prediction (**Miall et al., 1993**) should collapse the remaining `APEO` and `YawMA` phase errors without inflating high-frequency noise.

### 2.1 Constructive Ladder Results Table *(Ready to Populate Post-`7157401`)*

| Stage | `APEO` `(G/P/hf8)` | `LatEC` `(G/P/hf8)` | `YawMA` `(G/P/hf8)` | `PitchMA` `(G/P/hf8)` | `RollEC` `(G/P/hf8)` | Sum | P2 Vol. | P3 3G Sled | P4 L9 | Matches *A Priori*? |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **L0 (Passive)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **L1 (+Spinal)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **L2 (+VCR, no rFN)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **L3 (+rFN)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **L4 (`7155411`)** | `4785 (1851/2845/0.61)` | `2722 (1212/1250/0.43)` | `4375 (732/3578/0.17)` | `2389 (1419/918/0.16)` | `2794 (1405/587/0.84)` | `17,065` | `TBD` | `41.0° / Pass` | `ALL PASS (24.2×)` | `✓ (matches L4)` |
| **L5 (`7157401`)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

### 2.2 What Our Experiments Have Already Confirmed

Even before launching the full ablation matrix, five pre-registered expectations have already been verified quantitatively:

1. **Cerebellar `rFN` reweighting (`L3` / `B13` — Strong Match ✓):** On `7155411` Layer 9 (`all_passed = True`), disabling `rFN` more than doubled `PitchMA` head excursion (`2.41° → 5.54°`) and worsened `RollEC` (`3.01° → 4.38°`), while `APEO` translation shifted by just `0.047°` (`24.16×` selectivity).
2. **Henneman slow-vs-fast recruitment (`L4` / `B19` — Match ✓):** Unit test `N3` showed `+26.8%` low-torque slow-fiber preference (`ratio = 1.363`) tapering smoothly to `0.996` at high torque with `< 0.01 °/s²` resting drift.
3. **C5–T1 spinovestibular tract (`L4` / `B17` — Match ✓):** Unit test `N4` measured active base-shear torque within `15 ms` (`0.022 N·m`) and clean `3g` sled survival (`41.0°` peak flexion at `222 ms`).
4. **Physiological delays vs. over-aggressive lead (`L5` / `B21–B25` — Match ✓):** In `tools/probe_lit_delays_and_lead.py` (`0/20` aborts), `100%` lead with lit delays spiked `RollEC` HF ringing (`0.88 → 6.52 °/s`), whereas dialing lead down cut `APEO` HF noise (`0.60 → 0.39 °/s`), `APEO @ 2.45 Hz` phase error (`+22.2° → +9.1°`), and `LatEC` phase loss by **56.6%** (`1,137 → 493`). Early `7157399` optimization already reached `LatEC = 2,248 (P = 483)` and `RollEC P = 349`.
5. **Passive disc damping (`L0` — Match ✓):** `tools/sweep_disc_damping_apeo.py` confirmed that passive damping shapes `0.32–5.58 Hz` resonance (`28–37%` improvement) but shifts `APEO @ 7.93 Hz` phase by only `3.7°` even at zero damping.

---

## 3. Study B — Acute Virtual Lesion Matrix (`B1–B25`, Frozen `L5` Champion)

Each lesion disables one physiological block from the frozen `L5` champion **without re-tuning**. Below we state the *a priori* literature expectations in plain scientific terms, organized by anatomical level; exact OpenSim property toggles are tucked into the collapsible reference block beneath each group.

### 3.1 Peripheral & Vestibular Lesions (`B1–B12`) — *Block Explorer: `1A`, `1B`, `3A`, `3B`*

- **Bilateral Vestibular Loss (`B1_BVL`):** Human BVL patients lose spatial VCR damping and exhibit an amplified **mid-band mechanical resonance (`~1.5–3 Hz`)**, degraded high-frequency control, and head-on-trunk locking during tilt/yaw perturbations, forcing heavy reliance on CCR and co-contraction (**Guitton et al., 1986; Keshner & Peterson, 1995; Shupert & Horak, 1996; Peng et al., 1996; Keshner, 2003; Forbes et al., 2013**).
- **Unilateral Vestibular Loss (`B2_UVL_L`):** Acute loss of one labyrinth unbalances resting discharge across the vestibular nuclei, producing a characteristic **static roll head tilt toward the lesioned side**, spontaneous yaw drift, and asymmetric lateral/yaw crosstalk prior to commissural compensation (**Curthoys & Halmagyi, 1995; Dutia, 2010**).
- **Vestibular Sub-Modality Lesions (`B3_NoTonicVCR`, `B4_NoCanalVCR`, `B5_NoPhasicVCR`):** Removing tonic otoliths selectively impairs slow gravity alignment (`< 0.5–1 Hz` on `PitchMA`/`RollEC`) while leaving `YawMA` intact (**Schor & Miller, 1981; Baker et al., 1985**). Removing semicircular canals collapses mid/high-frequency rotational damping (`0.5–8 Hz`) across every axis—especially `YawMA`—and breaks tilt–translation disambiguation (**Goldberg & Peterson, 1986; Merfeld et al., 1999; Angelaki et al., 2004**). Removing irregular phasic otoliths leaves `YawMA` untouched but degrades `2–8 Hz` linear translation (`APEO`/`LatEC`) and early `2g–3g` sled response (**Forbes et al., 2013, 2020**).
- **Cervical Proprioceptive & Dorsal-Column Lesions (`B6_NoCCR_All`, `B7_NoCCR_Spinal`, `B8_NoCCR_Task`, `B9_NoDecoder`):** Classic cervical dorsal rhizotomy and anesthetic deafferentation produce severe **cervical sensory ataxia**, loss of head-on-trunk damping, and postural instability (**Cohen, 1961; Biemond & de Jong, 1969**), though removing CCR can paradoxically ease low-frequency VCR–CCR opposition during slow trunk rotations (**Peterson et al., 1985; Goldberg & Peterson, 1986**). Splitting spinal Ia (`B7`) vs. task CCR (`B8`) separates local high-frequency stretch damping from coordinated multi-joint stiffness, while disabling the cuneate decoder (`B9`) blinds `rFN` and voluntary tracking (`P2`, `P4`; **Brooks & Cullen, 2009**).
- **Spinal Interneuron & Protective Reflex Lesions (`B10_NoGTO`, `B11_NoRenshaw`, `B12_NoLigament`):** Because GTO `Ib` responds primarily to active contractile force (**Jami, 1992; Mileusnic & Loeb, 2006; Nichols, 2018**) and capsular/ligamentous mechanoreceptors fire near or beyond Panjabi's Neutral Zone (**Panjabi, 1992, 1998; Solomonow et al., 1998**), both `B10` and `B12` should be **nearly silent during small-signal Bode (`P1`)** yet reveal **pronounced peak force/strain degradation during `2g–3g` sled impacts (`P3`)**. Conversely, knocking out cervical Renshaw recurrent inhibition (`B11`) removes motoneuron gain linearization and should selectively elevate high-frequency ringing (`> 8.5 Hz`) without shifting static posture (**Brink & Suzuki, 1987; Windhorst, 1996**).

### 3.2 Central, Cerebellar & v2 Tract Lesions (`B13–B20`) — *Block Explorer: `2A`, `2B`, `4A`, `4B`, `5A`*

- **Cerebellar `rFN` Reweighting (`B13_NoRFN_RW`) & Mahony Observer (`B14_NoMahony`):** Zeroing `rFN` reweighting selectively collapses `PitchMA`/`RollEC` tilt stabilization and fails Layer 9 conflict tests (`P4`) while sparing linear translations (**Peterka, 2002; Brooks & Cullen, 2009**). Disabling the Mahony $\mathrm{SE}_2(3)$ observer causes **somatogravic tilt–translation confusion**, static orientation drift, and voluntary tracking errors (**Merfeld et al., 1999; Angelaki et al., 2004**).
- **Voluntary Reafference Cancellation (`B15_NoEffCancel`) & Fusimotor Biasing (`B16_NoFusimotor`):** Both should have minimal impact on passive Bode (`P1`), where voluntary commands are zero, but **cause severe breakdown during active head turns (`P2`)**: without efference cancellation, vestibular-only neurons mistake self-generated head motion for an external disturbance and actively fight the voluntary turn (**Roy & Cullen, 2001; Cullen & Roy, 2004**); without `α–γ` fusimotor biasing, shortening agonists unload while lengthening antagonists trigger braking stretch reflexes (**Richmond & Abrahams, 1979; Mileusnic et al., 2006**).
- **v2 Tracts & Anti-Buckling (`B17_NoSpinovest`, `B18_NoRetic`, `B19_NoSizePrinc`, `B20_NoAntibuckle`):** Removing C5–T1 spinovestibular afferents (`B17`) delays base-shear reflex onset during sled impacts (`P3`) and weakens `rFN` tilt sensing (`P4`; **Bankoul & Neuhuber, 1990; Xiong & Matsushita, 2001**). Removing PRF/MRF reticulospinal dynamics (`B18`) elevates multi-segmental HF ringing (**Peterson et al., 1978, 1979**). Disabling Henneman size-principle recruitment (`B19`) shifts resting load onto fast superficial prime movers (**Henneman et al., 1965; Boyd-Clark et al., 2001**). Disabling nullspace anti-buckling (`B20`) exposes the `10.5 N` passive column buckling limit, triggering S-curve collapse during C1 shifts (`P2`) and sled impacts (`P3`; **Panjabi et al., 1998**).

### 3.3 Timing & Lead-Compensation Lesions (`B21–B25`) — *Block Explorer: `🧠 Detailed Anatomical View`*

- **Removing Predictive Lead (`B21_ZeroLead`):** Without cerebellar delay compensation (**Miall et al., 1993**), phase lag grows linearly with frequency (`Δφ ≈ -360° · f · τ`), narrowing phase margin at `2–8 Hz`.
- **Over-Aggressive `100%` Lead (`B22_FullLead100`):** Re-introduces unphysiological HF phase advance (`+20° to +50°`) and severe `> 8.5 Hz` derivative ringing on tilt axes (`PitchMA`, `RollEC`).
- **Isolating Motor Lead (`B23_NoMotorLead`), EMD (`B24_NoEMD`), and All Delays (`B25_ZeroDelay`):** Removing EMD shifts Bode phase positively by `+360° · f · τ_EMD` (`~+34°` at `7.93 Hz` for `12 ms` EMD), cleanly separating irreducible muscle biophysics (**Cavanagh & Komi, 1979; Brault et al., 2000**) from neural conduction delays (**Colebatch et al., 1994; Forbes et al., 2013, 2020**).

<details>
<summary><strong>Click to expand exact OpenSim property overrides for B1–B25 & ready-to-fill Acute Lesion Results Matrix</strong></summary>

#### Exact Property Overrides (`B1–B25`)
| ID | Property Overrides | ID | Property Overrides |
| :--- | :--- | :--- | :--- |
| `B1_BVL` | `enable_left_vestibular=false`, `enable_right_vestibular=false` | `B14_NoMahony` | `enable_mahony=false` |
| `B2_UVL_L` | `enable_left_vestibular=false` | `B15_NoEffCancel` | `enable_efference_cancellation=false` |
| `B3_NoTonicVCR` | `enable_vcr_tonic=false` | `B16_NoFusimotor` | `enable_fusimotor=false` |
| `B4_NoCanalVCR` | `enable_vcr_canal=false` | `B17_NoSpinovest` | `k_spinovest_pos=0`, `d_spinovest_vel=0`, `c_spinovest_rfn=0` |
| `B5_NoPhasicVCR` | `enable_vcr_phasic=false` | `B18_NoRetic` | `enable_retic_dynamics=false`, `retic_ccr_compliant_share=0`, `d_retic_postural=0` |
| `B6_NoCCR_All` | `enable_ccr=false` | `B19_NoSizePrinc` | `enable_size_principle_recruitment=false`, `k_size_principle=0` |
| `B7_NoCCR_Spinal` | `enable_ccr_spinal=false` | `B20_NoAntibuckle` | `enable_antibuckling=false` |
| `B8_NoCCR_Task` | `enable_ccr_task=false` | `B21_ZeroLead` | `enable_lead_compensators=false` |
| `B9_NoDecoder` | `enable_decoder=false` | `B22_FullLead100` | `alpha_lead_vestib=1`, `alpha_lead_mvst=1`, `alpha_lead_cb=1`, `alpha_lead_motor=1` |
| `B10_NoGTO` | `enable_gto_reflex=false` | `B23_NoMotorLead` | `alpha_lead_motor=0.0` |
| `B11_NoRenshaw` | `enable_renshaw=false` | `B24_NoEMD` | `tau_emd_s=0.0` |
| `B12_NoLigament` | `enable_ligament_reflex=false` | `B25_ZeroDelay` | All `tau_* = 0.0005`, `tau_emd_s = 0.0` |
| `B13_NoRFN_RW` | All 12 `rfn_*` reweighting gains `= 0` | | |

#### Acute Lesion Results Matrix *(To Be Populated Post-`7157401`)*
| Lesion ID | `ΔAPEO` | `ΔLatEC` | `ΔYawMA` | `ΔPitchMA` | `ΔRollEC` | Max HF | Aborts | P2 ΔRMSE | P3 3G Sled | P4 L9 | Matches *A Priori*? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | :--- |
| **Intact L5 (Ref)** | `0` | `0` | `0` | `0` | `0` | `TBD` | `0/5` | `0` | `TBD` | `TBD` | *Reference* |
| **B1–B25** | *(Populated automatically by `scripts/run_ablation_suite.py`)* | | | | | | | | | | |

</details>

---

## 4. Study C — Chronic (Re-Optimized) Compensation Ablations (`C1–C4`)

Acute lesions show immediate shock; chronic re-optimization (`sub2800_ab` + `10` joint generations, then strict `1e-4` verification) reveals **irreducible structural necessity**:

| Chronic Case | *A Priori* Literature Expectation on Plasticity & Irreducible Deficit | Acute Sum | Chronic Sum | Irreducible Deficit |
| :--- | :--- | ---: | ---: | :--- |
| **C1 — Chronic BVL** | Re-tuning CCR + neck stiffness damps part of the mid-band resonance (mirroring chronic BVL sensory substitution; **Guitton et al., 1986; Curthoys & Halmagyi, 1995; Shupert & Horak, 1996**), **but cannot recover head-in-space tilt stabilization** (`PitchMA`, `RollEC`, `YawMA`). | `TBD` | `TBD` | `TBD` |
| **C2 — Chronic No-CCR** | Re-tuning VCR recovers low/mid-band skull attitude, **but leaves irreducible C0–C7 intersegmental oscillation and poorer high-G load sharing** because labyrinths cannot observe internal neck nullspace DOFs (**Peterson et al., 1985; Panjabi et al., 1998**). | `TBD` | `TBD` | `TBD` |
| **C3 — Chronic No-`rFN`** | Fixed linear VCR/CCR gains hit an **irreducible Pareto floor between translational compliance (`APEO`/`LatEC`) and trunk-tilt stabilization (`PitchMA`/`RollEC`)** (**Peterka, 2002; Brooks & Cullen, 2009; Happee et al., 2017**). | `TBD` | `TBD` | `TBD` |
| **C4 — Chronic Legacy Delays (`7155411`)** | *Already completed:* demonstrates an **irreducible HF phase floor (`APEO P = 2,845`, `YawMA P = 3,578`)** when physiological delays/EMD are compressed under `100%` causal lead (**Cavanagh & Komi, 1979; Forbes et al., 2013, 2020**). | `17,065` | `17,065` | `TBD vs L5` |

---

## 5. Planned Execution & Publication Figures

Once `7157401` finishes, a single declarative harness (`scripts/run_ablation_suite.py` + `configs/ablation_suite_v2.json`, ~45–75 min on one 56-core TRUBA `debug` node at `acc = 1e-4`) will populate all tables and produce three publication figures:
1. **Constructive Ladder Bode Overlay (`L0 → L5`)** with Gain/Phase breakdown.
2. **Functional Modularity Heatmap (`Lesion × Protocol/Metric`)** testing whether each anatomical block owns a clean, non-redundant block-diagonal niche, annotated with *a priori* confirmation marks (`✓ / ✗`).
3. **Clinical BVL & UVL Spotlight** comparing `Intact L5`, `Acute BVL`, and `Chronic BVL` directly against human BVL findings.

---

## 6. Verified Literature References (`47` Entries)

1. **Angelaki, D. E., Shaikh, A. G., Green, A. M., & Dickman, J. D. (2004).** Neurons compute internal models of the physical laws of motion. *Nature*, 430, 560–564.
2. **Baker, J., Goldberg, J., & Peterson, B. (1985).** Spatial and temporal response properties of the vestibulocollic reflex in decerebrate cats. *Journal of Neurophysiology*, 54(3), 735–756.
3. **Bankoul, S., & Neuhuber, W. L. (1990).** A cervical primary afferent input to vestibular nuclei as demonstrated by retrograde transport of wheat germ agglutinin-horseradish peroxidase in the rat. *Experimental Brain Research*, 79(2), 405–411.
4. **Biemond, A., & de Jong, J. M. B. V. (1969).** On cervical nystagmus and related disorders. *Brain*, 92(2), 437–458.
5. **Boyd-Clark, L. C., Briggs, C. A., & Galea, M. P. (2001).** Comparative histochemical composition of muscle fibres in a pre- and a postvertebral muscle of the cervical spine. *Journal of Anatomy*, 199(6), 709–716.
6. **Boyd-Clark, L. C., Briggs, C. A., & Galea, M. P. (2002).** Muscle spindle distribution, morphology, and density in longus colli and multifidus muscles of the cervical spine. *Spine*, 27(7), 694–701.
7. **Brault, J. R., Siegmund, G. P., & Wheeler, J. B. (2000).** Cervical muscle response during whiplash: evidence of a lengthening muscle contraction. *Clinical Biomechanics*, 15(6), 426–435.
8. **Brink, E. E., & Suzuki, I. (1987).** Recurrent inhibitory connexions among neck motoneurones in the cat. *The Journal of Physiology*, 383, 301–326.
9. **Brooks, J. X., & Cullen, K. E. (2009).** Multimodal integration in rostral fastigial nucleus provides an estimate of body movement. *Journal of Neuroscience*, 29(34), 10499–10511.
10. **Cavanagh, P. R., & Komi, P. V. (1979).** Electromechanical delay in human skeletal muscle under concentric and eccentric contractions. *European Journal of Applied Physiology and Occupational Physiology*, 42(3), 159–163.
11. **Cohen, L. A. (1961).** Role of eye and neck proprioceptive mechanisms in body orientation and motor coordination. *Journal of Neurophysiology*, 24(1), 1–11.
12. **Colebatch, J. G., Halmagyi, G. M., & Skuse, N. F. (1994).** Myogenic potentials generated by a click-evoked vestibulocollic reflex. *Journal of Neurology, Neurosurgery & Psychiatry*, 57(2), 190–197.
13. **Cullen, K. E., & Roy, J. E. (2004).** Signal processing in the vestibular system during active versus passive head movements. *Journal of Neurophysiology*, 91(5), 1919–1933.
14. **Curthoys, I. S., & Halmagyi, G. M. (1995).** Vestibular compensation: a review of the oculomotor, neural, and clinical consequences of unilateral vestibular loss. *Journal of Vestibular Research*, 5(2), 67–107.
15. **Dutia, M. B. (2010).** Mechanisms of vestibular compensation: recent advances. *Current Opinion in Otolaryngology & Head and Neck Surgery*, 18(5), 420–424.
16. **Forbes, P. A., de Bruijn, E., Schouten, A. C., van der Helm, F. C. T., & Happee, R. (2013).** Dependency of human neck reflex responses on the bandwidth of pseudorandom anterior-posterior torso perturbations. *Experimental Brain Research*, 226(1), 1–14.
17. **Forbes, P. A., Kwan, A., Rasman, B. G., Mitchell, D. E., Cullen, K. E., & Blouin, J.-S. (2020).** Neural mechanisms underlying high-frequency vestibulocollic reflexes in humans and monkeys. *Journal of Neuroscience*, 40(9), 1874–1887.
18. **Goldberg, J., & Peterson, B. W. (1986).** Reflex and mechanical contributions to head stabilization in alert cats. *Journal of Neurophysiology*, 56(3), 857–875.
19. **Guitton, D., Kearney, R. E., Wereley, N., & Peterson, B. W. (1986).** Visual, vestibular and voluntary contributions to human head stabilization. *Experimental Brain Research*, 64(1), 59–69.
20. **Happee, R., de Bruijn, E., Forbes, P. A., & van der Helm, F. C. T. (2017).** Dynamic head-neck stabilization and modulation with perturbation bandwidth investigated using a multisegment neuromuscular model. *Journal of Biomechanics*, 58, 203–211.
21. **Henneman, E., Somjen, G., & Carpenter, D. O. (1965).** Functional significance of cell size in spinal motoneurons. *Journal of Neurophysiology*, 28(3), 560–580.
22. **Ito, Y., Corna, S., von Brevern, M., Bronstein, A., & Gresty, M. (1997).** The functional effectiveness of neck muscle reflexes for head-righting in response to sudden fall. *Experimental Brain Research*, 117(2), 266–272.
23. **Jami, L. (1992).** Golgi tendon organs in mammalian skeletal muscle: functional properties and central actions. *Physiological Reviews*, 72(3), 623–666.
24. **Kamibayashi, L. K., & Richmond, F. J. R. (1998).** Morphometry of human neck muscles. *Spine*, 23(12), 1314–1323.
25. **Keshner, E. A. (2003).** Head-trunk coordination during linear anterior-posterior translations. *Journal of Neurophysiology*, 89(4), 1891–1901.
26. **Keshner, E. A., & Peterson, B. W. (1995).** Mechanisms controlling human head stabilization. I. Head-neck dynamics during random rotations in the horizontal plane. *Journal of Neurophysiology*, 73(6), 2293–2301.
27. **Merfeld, D. M., Zupan, L., & Peterka, R. J. (1999).** Humans use internal models to estimate gravity and linear acceleration. *Nature*, 398, 615–618.
28. **Miall, R. C., Weir, D. J., Wolpert, D. M., & Stein, J. F. (1993).** Is the cerebellum a Smith predictor? *Journal of Motor Behavior*, 25(3), 203–216.
29. **Mileusnic, M. P., Brown, I. E., Lan, N., & Loeb, G. E. (2006).** Mathematical models of proprioceptors. I. Control and transduction in the muscle spindle. *Journal of Neurophysiology*, 96(4), 1772–1788.
30. **Mileusnic, M. P., & Loeb, G. E. (2006).** Mathematical models of proprioceptors. II. Structure and function of the Golgi tendon organ. *Journal of Neurophysiology*, 96(4), 1789–1802.
31. **Nichols, T. R. (2018).** Distributed force feedback in the spinal cord and the regulation of limb mechanics. *Journal of Neurophysiology*, 119(3), 1186–1200.
32. **Panjabi, M. M. (1992).** The stabilizing system of the spine. Part II. Neutral zone and instability hypothesis. *Journal of Spinal Disorders*, 5(4), 390–397.
33. **Panjabi, M. M., Cholewicki, J., Nibu, K., Grauer, J., Babat, L. B., & Dvorak, J. (1998).** Critical load of the human cervical spine: an in vitro experimental study. *Clinical Biomechanics*, 13(1), 11–17.
34. **Peng, G. C. Y., Hain, T. C., & Peterson, B. W. (1996).** A dynamical model for reflex activated head movements in the horizontal plane. *Biological Cybernetics*, 75(4), 309–319.
35. **Peng, G. C. Y., Hain, T. C., & Peterson, B. W. (1999).** Predicting vestibular, proprioceptive, and biomechanical control strategies in normal and pathological head movements. *IEEE Transactions on Biomedical Engineering*, 46(11), 1269–1280.
36. **Peterka, R. J. (2002).** Sensorimotor integration in human postural control. *Journal of Neurophysiology*, 88(3), 1097–1118.
37. **Peterson, B. W., Pitts, N. G., Fukushima, K., & Mackel, R. (1978).** Reticulospinal excitation and inhibition of neck motoneurons. *Experimental Brain Research*, 32(4), 471–489.
38. **Peterson, B. W. (1979).** Reticulospinal projections to spinal motor nuclei. *Annual Review of Physiology*, 41, 127–140.
39. **Peterson, B. W., Goldberg, J., Bilotto, G., & Fuller, J. H. (1985).** Cervicocollic reflex: its dynamic properties and interaction with vestibular reflexes. *Journal of Neurophysiology*, 54(1), 90–109.
40. **Richmond, F. J. R., & Abrahams, V. C. (1979).** Physiological properties of muscle spindles in dorsal neck muscles of the cat. *Journal of Neurophysiology*, 42(2), 604–617.
41. **Roy, J. E., & Cullen, K. E. (2001).** Selective processing of vestibular reafference during self-generated head motion. *Journal of Neuroscience*, 21(6), 2131–2142.
42. **Schor, R. H., & Miller, A. D. (1981).** Vestibular reflexes in neck and forelimb muscles evoked by roll tilt. *Journal of Neurophysiology*, 46(1), 167–178.
43. **Shupert, C. L., & Horak, F. B. (1996).** Effects of vestibular loss on head stabilization in response to head and body perturbations. *Journal of Vestibular Research*, 6(6), 423–437.
44. **Siegmund, G. P., Sanderson, D. J., Myers, B. S., & Inglis, J. T. (2003).** Awareness affects the response of human subjects exposed to a single whiplash-like perturbation. *Spine*, 28(7), 671–679.
45. **Solomonow, M., Zhou, B.-H., Harris, M., Lu, Y., & Baratta, R. V. (1998).** The ligamento-muscular stabilizing system of the spine. *Spine*, 23(23), 2552–2562.
46. **Windhorst, U. (1996).** On the role of recurrent inhibitory feedback in motor control. *Progress in Neurobiology*, 49(6), 517–587.
47. **Xiong, G., & Matsushita, M. (2001).** Ipsilateral and contralateral projections from upper cervical segments to the vestibular nuclei in the rat. *Experimental Brain Research*, 141(2), 204–217.
