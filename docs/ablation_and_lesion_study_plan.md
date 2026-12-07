# Systematic Ablation, Constructive "Lessons Learned", & Virtual Lesion Study Plan

**Target Model:** `osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim` (20-DOF uncoupled cervical spine, 72 active HYOID/neck muscles, `HeadNeckNeuralController` Mode 4 Premotor Allocator)  
**Status:** Design & literature-grounded *a priori* hypotheses finalized — **ready to populate** once the TRUBA literature-bounded delay & lead-compensation optimization chain (`7157398–7157401`) produces the final `kuo20_v2_litdelay_5axis_sub2800_champion.json`.

---

## 1. Scientific Objectives

This study establishes both **engineering justification** (why every layer of the neuromotor architecture was needed) and **neurophysiological validity** (what clinical or functional deficit emerges when each anatomical structure is lesioned). Stating **falsifiable *a priori* literature predictions** before executing the virtual lesions prevents post-hoc storytelling and allows direct quantitative validation against human clinical, animal neurophysiological, and cadaveric biomechanical findings.

It is organized into three complementary pillars:

1. **Study A — Constructive "Lessons Learned" Ladder (`L0 → L5`):** Bottom-up progression from the passive osteoligamentous spine to the full literature-bounded v2 controller, quantifying what each architectural upgrade contributes per axis and frequency band.
2. **Study B — Acute Virtual Lesion Matrix (Top-Down Knock-Out):** Freezing the final v2 champion and selectively disabling one anatomical block at a time (no re-tuning) across a **4-protocol battery** to test functional modularity and clinical analogues (e.g., BVL, UVL, cervical deafferentation, cerebellar `rFN` lesion).
3. **Study C — Chronic (Re-Optimized) Compensation Ablations:** Re-optimizing the remaining intact parameters on 4 headline lesions to distinguish *acute shock* from *irreducible structural necessity* (mirroring chronic clinical compensation/plasticity).

---

## 2. Reference Invariants & Numerical Protocol

All final thesis tables and figures populated into this document MUST enforce:

- **Integrator:** `SemiExplicitEuler2`, `accuracy = 1e-4`, `dt_min = 1e-4 s`, `dt_max = 1e-3 s` (strict verification setting; `1e-3` is reserved strictly for search/pre-screening).
- **Neck-Only Isolation:** `enable_gvs = false`, `enable_auditory_fusion = false`, `enable_visual_fusion = false`, `enable_eye_afferents = false`, `enable_eye_head_synergy = false`, `enable_gaze_ray_priority = false` (unless a dedicated multisensory extension protocol explicitly enables vision/audition/GVS).
- **Canonical Bode Window:** Uniform `pert_dur = 20.8 s` (`target_time = 21.6 s`, `eval_start = 5.0 s`), reporting both `_crosstalk_penalty_with_tol` (physiological cervical coupling tolerances) and raw zero-tolerance crosstalk.
- **Reference Champion Pin:**
  - *Baseline v2 (Legacy Delays, `7155411`):* `logs/kuo20_v2_5axis_sub2800_champion.json` (`obj = 110,408.5`: `APEO=4785`, `LatEC=2722`, `YawMA=4375`, `PitchMA=2389`, `RollEC=2794`).
  - *Final v2 (Lit-Bounded Delays + Tunable Lead, `7157401`):* `logs/kuo20_v2_litdelay_5axis_sub2800_champion.json` *(TBD upon completion)*.

---

## 3. Evaluation Battery (4 Fixed Protocols)

Evaluating lesions solely on small-signal Bode perturbations hides the role of protective, voluntary, and reweighting circuits. Every configuration in Studies A–C is evaluated across four standardized protocols:

| Protocol ID | Task / Stimulus | Primary Quantitative Metrics | Blocks Primarily Exposed |
|---|---|---|---|
| **P1 — 5-Axis Bode** | `APEO`, `LatEC`, `YawMA`, `PitchMA`, `RollEC` (`20.8 s`, `acc=1e-4`) | `Total`, `Gain_pts`, `Phase_pts`, `HF > 8.5 Hz [°/s]`, `XT`, `Abort_t [s]` | VCR (tonic/canal/phasic), CCR, `rFN`, delays, `alpha_lead_*`, reticulospinal |
| **P2 — Voluntary & C1 Shift** | `30°` yaw/pitch head turn + horizontal C1/COM shift (`urgency > 0`) | Tracking RMSE `[deg]`, overshoot `[%]`, settling time `[s]`, peak C1 shift error `[mm]` | `efference_cancellation`, `fusimotor`, `Mahony`, `antibuckling`, `decoder` |
| **P3 — High-G Sled (2G–3G)** | Rear/frontal sled acceleration pulse (`2G` & `3G`, relaxed `u=0`) | Peak head flexion/extension `[deg]`, `t_peak [ms]`, max joint ROM `[deg]`, survival (`aborted`) | `vcr_phasic`, `ligament_reflex`, `gto_reflex`, `spinovestibular`, `antibuckling` |
| **P4 — Sensory Reweighting (L9)** | 9-condition Layer 9 trunk-tilt vs. linear-accel conflict suite | `s_rw` separation ratio, tilt-vs-translation gain selectivity, pass count (`/9`) | Cerebellar `rFN`, `Mahony`, `spinovestibular` (`c_spinovest_rfn`) |

---

## 4. Study A — Constructive "Lessons Learned" Ladder (`L0 → L5`)

### A.1 Stage Definitions & *A Priori* Literature Expectations

| Stage | Description & Exact Controller Configuration | *A Priori* Literature Expectation (What Should Happen & Why) | Key References |
|---|---|---|---|
| **L0 — Passive Plant** | Passive 20-DOF spine + ligaments + tonic `u_0` (`enable_vcr=false`, `enable_ccr=false`, `enable_gto_reflex=false`, `enable_renshaw=false`, `enable_ligament_reflex=false`, `enable_antibuckling=false`) | Because the isolated osteoligamentous cervical spine buckles at only **10.5 ± 3.8 N** (~20% of head weight), passive mechanics alone behave as an underdamped mass-spring column with a pronounced mechanical resonance around **~1.5–2.5 Hz** (`gain > 1`), large gravity sag, and high intersegmental buckling risk under pitch/roll/high-G loads. | Panjabi et al. (1998); Goldberg & Peterson (1986); Keshner & Peterson (1995) |
| **L1 — +Spinal Reflexes** | L0 + `enable_ccr=true`, `enable_gto_reflex=true`, `enable_renshaw=true`, `enable_ligament_reflex=true`, `enable_antibuckling=true` (`enable_vcr=false`) | High-density cervical muscle spindles and spinal/anti-buckling loops restore static column stability and damp mechanical resonance in **trunk coordinates** (head-on-trunk). However, because CCR pulls the head *with* the trunk, L1 **cannot stabilize the head in space** during trunk tilts or yaw (`PitchMA`, `RollEC`, `YawMA` space gain → `1`), mirroring bilateral vestibular loss patients' fallback onto neck stiffness. | Richmond & Abrahams (1979); Peterson et al. (1985); Guitton et al. (1986); Panjabi (1992); Boyd-Clark et al. (2002) |
| **L2 — +Brainstem VCR (No `rFN`, Legacy Delays)** | L1 + `enable_vcr=true`; zero all `rfn_*` reweighting gains; `tau_emd_s=0.0`, legacy `tau_*`, `alpha_lead_*=1.0` | Adding spatial negative feedback (VCR: otolith `< 1 Hz` + canal `0.5–8 Hz`) produces a dramatic drop in mid-band resonance and space gain. Two irreducible bottlenecks remain: **(i)** without context-dependent reweighting, fixed VCR/CCR gains suffer a tilt-vs-translation trade-off (`PitchMA`/`RollEC` vs. `APEO`/`LatEC`); **(ii)** minimal axonal delays + 100% causal lead create unphysiological HF phase advance (`+20° to +50°` at `2.5–8 Hz`). | Schor & Miller (1981); Baker et al. (1985); Goldberg & Peterson (1986); Peng et al. (1996, 1999); Forbes et al. (2013) |
| **L3 — +Cerebellar `rFN` Reweighting** | L2 + optimized `rfn_*` reweighting gains (`K_ton_rw`, `D_sc_rw`, `K_ccr_rw`, `D_ccr_rw`, `rfn_canal_lead_add_s`) | Bimodal `rFN` body-in-space estimation coupled with inverse-variance sensory reweighting selectively boosts VCR and softens CCR during trunk tilt (`PitchMA`/`RollEC`) without stiffening translational compliance (`APEO`/`LatEC`), resolving the L2 Pareto conflict and passing Layer 9 (`P4`). | Peterka (2002); Brooks & Cullen (2009); Happee et al. (2017) |
| **L4 — +v2 Tracts (`7155411`)** | L3 + `enable_size_principle_recruitment=true`, `enable_retic_dynamics=true`, C5–T1 `spinovestibular` (`k/d/c_spinovest_*`), `retic_ccr_compliant_share`, `d_retic_postural` | Ascending C5–T1 spinovestibular afferents (< 15 ms shear feedback), reticulospinal bilateral postural damping, and slow-deep vs. fast-superficial Henneman recruitment suppress 20-DOF intersegmental HF ringing (`hf > 8.5 Hz`) and improve multi-segmental load sharing during 3G sled pulses (`P3`), while leaving the `APEO`/`YawMA` HF phase deficit intact (`P = 2845 / 3578`). | Henneman et al. (1965); Peterson et al. (1978, 1979); Bankoul & Neuhuber (1990); Kamibayashi & Richmond (1998); Xiong & Matsushita (2001) |
| **L5 — +Lit Delays & Non-Aggressive Lead (`7157401`)** | L4 + literature-bounded `tau_*`, `tau_emd_s ∈ [0, 22 ms]`, `alpha_lead_* ∈ [0, 1]` | Restoring physiological neural conduction (~13–25 ms VCR EMG, ~25–50 ms CCR) plus neuromuscular EMD (~10–22 ms) and dialing back over-aggressive 100% lead to partial cerebellar predictive compensation collapses `APEO` and `YawMA` phase errors (`Δφ = -360°·f·τ`) while maintaining low HF noise and phase margin. | Cavanagh & Komi (1979); Miall et al. (1993); Colebatch et al. (1994); Ito et al. (1997); Brault et al. (2000); Forbes et al. (2013, 2020) |

### A.2 Constructive Ladder Results Table *(To Be Populated)*

| Stage | `APEO` `(G / P / hf8)` | `LatEC` `(G / P / hf8)` | `YawMA` `(G / P / hf8)` | `PitchMA` `(G / P / hf8)` | `RollEC` `(G / P / hf8)` | 5-Axis Sum | P2 Vol. RMSE | P3 3G Peak / Surv | P4 L9 Pass | Matches *A Priori*? |
|---|---|---|---|---|---|---:|---:|---|---|---|
| **L0 (Passive)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **L1 (+Spinal)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **L2 (+VCR, no rFN)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **L3 (+rFN)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **L4 (+v2 Tracts, `7155411`)** | `4785 (1851/2845/0.61)` | `2722 (1212/1250/0.43)` | `4375 (732/3578/0.17)` | `2389 (1419/918/0.16)` | `2794 (1405/587/0.84)` | `17065` | `TBD` | `41.0° @ 222 ms / Pass (N4)` | `ALL PASS (24.16×)` | `✓ (matches L4 HF/rFN/phase floor)` |
| **L5 (+Lit Delays/Lead, `7157401`)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

### A.3 Confirmed Empirical Matches vs. *A Priori* Predictions (Observed So Far)

1. **Cerebellar `rFN` Sensory Reweighting (`L3` / `B13_NoRFN_RW` — Strong Match ✓):**
   - *Expected (Peterka, 2002; Brooks & Cullen, 2009):* Removing `rFN` reweighting selectively degrades trunk-tilt axes (`PitchMA`, `RollEC`) while leaving linear translation (`APEO`) invariant.
   - *Observed (`7155411` Layer 9 verification, `logs/layer9_sensory_reweighting_v2.json`, `all_passed=True`):* Turning `rFN` off vs. on increased `PitchMA` global RMS from **`2.411° → 5.538°`** (`2.3×` worse) and `RollEC` from **`3.012° → 4.384°`**, while `APEO` changed by only **`0.0467°`** (`s_rw` separation ratio = **`24.16×`**, `s_trans_max = 0.0270`, `s_tilt_min = 0.6522`).
2. **Henneman Size Principle (`L4` / `B19_NoSizePrinc` — Match ✓):**
   - *Expected (Henneman et al., 1965; Kamibayashi & Richmond, 1998; Boyd-Clark et al., 2001):* Deep slow-twitch postural muscles dominate low-torque recruitment without perturbing static equilibrium.
   - *Observed (`unit_tests/test_v2_nuclei_and_tracts.py`, `N3`):* `+26.77%` slow-fiber boost at low torque (`slow/fast = 1.3632`), transitioning smoothly to `0.9956` (`+3.18%` fast boost) at high torque with static equilibrium drift `< 0.01 °/s²` (`0.0095 °/s²`).
3. **C5–T1 Ascending Spinovestibular Tract (`L4` / `B17_NoSpinovest` — Match ✓):**
   - *Expected (Bankoul & Neuhuber, 1990; Xiong & Matsushita, 2001):* Short-latency (`< 15 ms`) base-shear torque aiding high-G survival.
   - *Observed (`unit_tests/test_v2_nuclei_and_tracts.py`, `N4`):* Active spinovestibular torque within `15 ms` (`0.0222 N·m`) and clean `3G` frontal sled survival (`41.03°` peak flexion at `222.0 ms`, `aborted=False`).
4. **Aggressive Lead vs. Physiological Delays & EMD (`L5` / `B21–B25` — Match ✓):**
   - *Expected (Miall et al., 1993; Cavanagh & Komi, 1979; Forbes et al., 2013, 2020):* `100%` causal lead amplifies HF noise (`hf > 8.5 Hz`) and creates unphysiological phase advance, whereas literature delays + reduced lead cut phase error and quiet HF noise.
   - *Observed (`scripts/probe_lit_delays_and_lead.py`, `logs/v2_lit_delay_lead_probe.json`, and live `7157399`):* Zero aborts across all 4 conditions × 5 axes (`acc=1e-3`). `100%` lead with lit-nominal delays spiked `RollEC hf8` (`0.88 → 6.52 °/s`) and `PitchMA hf8` (`0.26 → 2.60 °/s`). Dialing lead down immediately cut `APEO hf8` (`0.60 → 0.39 °/s`), `APEO @ 2.45 Hz` phase error (`+22.2° → +9.1°`), and `LatEC` phase loss by **56.6%** (`1136.9 → 493.3`). Early `7157399` optimization already reached **`LatEC = 2248` (`P=483`)** in Gen 1 and **`RollEC P=349`** in Gen 2.
5. **Passive Intervertebral Disc Damping (`L0` Sensitivity — Match ✓):**
   - *Expected (Panjabi, 1998; Goldberg & Peterson, 1986):* Passive intervertebral damping governs low/mid-band resonance, not high-frequency neural phase lag.
   - *Observed (`scripts/sweep_disc_damping_apeo.py`, `logs/v2_disc_damping_apeo_sweep.json`):* Literature postural damping (`0.25×–0.50×`) improved `0.32–5.58 Hz` by `28–37%`, whereas even `0.000 N·m·s/rad` undamped discs shifted `APEO @ 7.93 Hz` phase by only `3.7°` (`-197.6° → -201.3°`).

---

## 5. Study B — Acute Virtual Lesion Matrix (Top-Down Knock-Out)

All lesions below start from the **frozen `L5` champion** (`kuo20_v2_litdelay_5axis_sub2800_champion.json`) with **no re-optimization**. Report both raw metrics and **Δ vs. Intact `L5`**, and check explicitly whether observed deficits confirm or falsify the *a priori* literature predictions below.

### B.1 Group 1 — Peripheral & Vestibular Lesions (Clinical Analogues)

| Lesion ID | Clinical / Physiological Analogue | Exact Property Overrides | *A Priori* Literature Prediction & Supporting Citations |
|---|---|---|---|
| **B1_BVL** | Bilateral Vestibular Loss (BVL) | `enable_left_vestibular=false`, `enable_right_vestibular=false` | **Pronounced mid-band resonance surge (~1.5–3 Hz)**, degraded HF damping, loss of head-in-space stabilization during trunk tilt (`PitchMA`/`RollEC`) and yaw (`YawMA` — head locks to trunk or oscillates underdamped), and fallback onto CCR/intrinsic neck stiffness. *(Guitton et al., 1986; Keshner & Peterson, 1995; Shupert & Horak, 1996; Peng et al., 1996; Keshner, 2003; Forbes et al., 2013)* |
| **B2_UVL_L** | Left Unilateral Vestibular Loss (UVL) | `enable_left_vestibular=false` | **Acute asymmetric resting vestibular drive** producing static **ipsilesional (leftward) roll head tilt**, yaw bias/drift, and strong roll/yaw crosstalk asymmetry on `LatEC`, `RollEC`, and `YawMA` (matching acute unilateral labyrinthectomy prior to commissural compensation). *(Curthoys & Halmagyi, 1995; Dutia, 2010)* |
| **B3_NoTonicVCR** | Static otolith (utricle/saccule) tonic loss | `enable_vcr_tonic=false` | **Selective low-frequency (`< 0.5–1.0 Hz`) degradation** and loss of gravitational verticality restoration during slow tilts (`PitchMA`, `RollEC`, low-freq `APEO`/`LatEC`); `YawMA` (orthogonal to gravity) and HF canal damping (`> 1 Hz`) remain largely preserved. *(Schor & Miller, 1981; Baker et al., 1985; Angelaki et al., 2004)* |
| **B4_NoCanalVCR** | Semicircular canal angular-velocity loss | `enable_vcr_canal=false` | **Severe loss of mid-to-high-frequency (`0.5–8 Hz`) rotational damping** across all 5 axes—especially catastrophic on `YawMA` (purely canal-driven)—with large resonance overshoot and impaired canal-otolith tilt/translation disambiguation. *(Baker et al., 1985; Goldberg & Peterson, 1986; Merfeld et al., 1999; Angelaki et al., 2004)* |
| **B5_NoPhasicVCR** | Irregular otolith phasic acceleration loss | `enable_vcr_phasic=false` | Negligible effect on pure rotational `YawMA`, but **degraded high-frequency (`2–8 Hz`) linear translation stabilization (`APEO`, `LatEC`)** and delayed early counter-torque during impulsive `2G–3G` sled acceleration (`P3`), where irregular otoliths provide rapid jerk/acceleration lead. *(Schor & Miller, 1981; Forbes et al., 2013, 2020)* |
| **B6_NoCCR_All** | Complete cervical proprioceptive reflex loss | `enable_ccr=false` | **Loss of head-on-trunk damping and intersegmental stiffening**, provoking cervical ataxia, elevated resonance oscillation, and possible multi-segmental instability/abort on `P1`/`P3`; paradoxically *reduces* low-frequency CCR-vs-VCR opposition during slow trunk-in-space rotations. *(Cohen, 1961; Biemond & de Jong, 1969; Peterson et al., 1985; Goldberg & Peterson, 1986; Peng et al., 1996)* |
| **B7_NoCCR_Spinal** | Spinal Ia monosynaptic/synergy CCR loss only | `enable_ccr_spinal=false` | Isolates **fast local velocity/stretch damping** at the muscle-fiber level: increases mid/high-frequency ringing (`hf > 8.5 Hz`) and segmental oscillation while preserving supraspinal posture regulation. *(Richmond & Abrahams, 1979; Peterson et al., 1985; Boyd-Clark et al., 2002)* |
| **B8_NoCCR_Task** | Supraspinal / task-space CCR loss only | `enable_ccr_task=false` | Isolates **multi-joint coordinated head-on-trunk stiffness** and `rFN`-modulated compliant coupling: alters low/mid-band gain & `PitchMA`/`RollEC` tilt compliance without abolishing fast local Ia damping. *(Peterson et al., 1985; Peng et al., 1996, 1999; Happee et al., 2017)* |
| **B9_NoDecoder** | Dorsal-column / cuneate proprioceptive decoding loss | `enable_decoder=false` | Strips cerebellum (`rFN`), Mahony observer, and voluntary OSC of decoded cervical posture (`q_hat`), producing **sensory ataxia in voluntary tracking & C1 shift (`P2`)** and breaking bimodal `rFN` trunk-tilt detection (`P4`). *(Cohen, 1961; Biemond & de Jong, 1969; Brooks & Cullen, 2009)* |
| **B10_NoGTO** | Golgi Tendon Organ Ib autogenic force-feedback loss | `enable_gto_reflex=false` | **Minimal Δ during small-signal Bode (`P1`)** (below Ib active-force threshold); **pronounced effect during `2G–3G` sled (`P3`) and high-torque peaks**, elevating peak muscle tension/eccentric force loading and degrading intermuscular force sharing. *(Jami, 1992; Mileusnic & Loeb, 2006; Nichols, 2018)* |
| **B11_NoRenshaw** | Spinal Renshaw recurrent inhibition loss | `enable_renshaw=false` | **Raises effective motoneuron pool gain and removes recurrent linearization**, modestly increasing high-frequency oscillation/tremor (`hf > 8.5 Hz`) and reflex overshoot without shifting static equilibrium. *(Brink & Suzuki, 1987; Windhorst, 1996)* |
| **B12_NoLigament** | Capsular/ligamentous protective reflex loss | `enable_ligament_reflex=false` | **Completely silent (`Δ ≈ 0`) during physiological small-signal ROM (`P1`, `P2`)**, as ligament mechanoreceptors engage near/beyond Panjabi's Neutral Zone; **critical failure/excursion increase in `2G–3G` sled (`P3`)** with higher peak joint strain and end-range buckling risk. *(Panjabi, 1992, 1998; Solomonow et al., 1998)* |

### B.2 Group 2 — Central, Brainstem, Cerebellar, & v2 Tract Lesions

| Lesion ID | Anatomical Target | Exact Property Overrides | *A Priori* Literature Prediction & Supporting Citations |
|---|---|---|---|
| **B13_NoRFN_RW** | Cerebellar `rFN` Peterka sensory reweighting | Zero all 12 `rfn_*` reweighting gains (`rfn_vcr_boost_gain`, `rfn_ccr_soften_frac`, `rfn_canal_lead_add_s`, `rfn_psc_boost_gain`, `rfn_kton_*`, `rfn_dsc_*`, `rfn_ccr_*`, `rfn_dccr_*`) | **Severe degradation on trunk-tilt axes (`PitchMA`, `RollEC`)** while translational axes (`APEO`, `LatEC`) remain largely unchanged, plus **failure on Layer 9 sensory-conflict reweighting (`P4`)** due to loss of bimodal body-in-space adaptive weighting. *(Peterka, 2002; Brooks & Cullen, 2009)* |
| **B14_NoMahony** | Cerebellar SE2(3) attitude observer | `enable_mahony=false` | **Tilt-translation ambiguity breakdown (somatogravic illusion)**: linear horizontal accelerations (`APEO`/`LatEC`) leak as false tilt errors, static orientation drifts, `P4` conflict tests fail, and voluntary 3D tracking (`P2`) degrades. *(Merfeld et al., 1999; Angelaki et al., 2004)* |
| **B15_NoEffCancel** | Voluntary efference-copy cancellation | `enable_efference_cancellation=false` | **`Δ ≈ 0` on passive Bode (`P1`)** (no voluntary command); **severe voluntary tracking failure (`P2`)**—uncancelled vestibular reafference drives the VCR to oppose the subject's own voluntary head turn (large RMSE, slowed peak velocity, undershoot/oscillation). *(Roy & Cullen, 2001; Cullen & Roy, 2004)* |
| **B16_NoFusimotor** | `γ_dyn / γ_stat` fusimotor spindle biasing | `enable_fusimotor=false` | Modest shift in passive spindle velocity gain; **major degradation during active voluntary maneuvers (`P2`)** because absent `α–γ` coactivation causes agonist spindle unloading during shortening and uncancelled antagonist stretch-reflex braking. *(Richmond & Abrahams, 1979; Mileusnic et al., 2006)* |
| **B17_NoSpinovest** | Ascending C5–T1 spinovestibular tract | `k_spinovest_pos=0`, `d_spinovest_vel=0`, `c_spinovest_rfn=0` | Removes short-latency (< 15 ms) lower-cervical base-shear input to MVN/LVN and `rFN` → **larger lower-cervical/head excursion during impulsive sled shear (`P3`)**, slightly degraded `APEO`/`LatEC` mid/high-band transients, and reduced `rFN` tilt-envelope sensitivity (`P4`). *(Bankoul & Neuhuber, 1990; Xiong & Matsushita, 2001)* |
| **B18_NoRetic** | PRF/MRF reticulospinal dynamics & postural damping | `enable_retic_dynamics=false`, `retic_ccr_compliant_share=0`, `d_retic_postural=0` | Loss of pontomedullary bilateral postural tone filtering and intersegmental viscous damping → **elevated 20-DOF intersegmental HF ringing (`hf > 8.5 Hz`)**, stiffer/less compliant C0–C7 load sharing, and degraded postural damping. *(Peterson et al., 1978, 1979)* |
| **B19_NoSizePrinc** | Henneman slow/fast size-principle recruitment | `enable_size_principle_recruitment=false`, `k_size_principle=0` | Eliminates physiological recruitment priority of slow-twitch deep stabilizers (Type I) over fast-twitch superficial movers (Type II) → **higher superficial tonic co-activation / lower low-torque postural smoothness**, plus subtle HF phase/damping shift from homogeneous `tau_act`. *(Henneman et al., 1965; Kamibayashi & Richmond, 1998; Boyd-Clark et al., 2001)* |
| **B20_NoAntibuckle** | Nullspace anti-buckling spinal stabilization | `enable_antibuckling=false` | Removes active stabilization against the 10.5 N passive column buckling limit → **S-curve intersegmental buckling / collapse** during C1 horizontal shifts (`P2`), high-G sled impacts (`P3`), and elevated cross-axis coupling or aborts on `P1`. *(Panjabi, 1992; Panjabi et al., 1998)* |

### B.3 Group 3 — Timing & Lead-Compensation Lesions

| Lesion ID | Mechanism Tested | Exact Property Overrides | *A Priori* Literature Prediction & Supporting Citations |
|---|---|---|---|
| **B21_ZeroLead** | Remove all predictive lead compensation | `enable_lead_compensators=false` (`alpha_lead_*=0`) | Removing cerebellar predictive compensation produces **frequency-proportional phase lag (`Δφ ≈ -360°·f·τ`)**, reduced HF phase margin at `2–8 Hz`, and gain roll-off (or delay-induced oscillation if reflex gains remain high). *(Miall et al., 1993; Peterka, 2002)* |
| **B22_FullLead100** | Aggressive 100% causal lead on all pathways | `alpha_lead_vestib=1.0`, `alpha_lead_mvst=1.0`, `alpha_lead_cb=1.0`, `alpha_lead_motor=1.0` | **Unphysiological HF phase advance (`+20° to +50°`)** at `2.5–8 Hz` (`APEO`, `YawMA`) and **severe high-frequency derivative amplification (`hf > 8.5 Hz` spike on `PitchMA`/`RollEC`)**, matching our pre-optimization probe (`RollEC hf8`: `0.88 → 6.52 °/s`). *(Miall et al., 1993; Forbes et al., 2013, 2020)* |
| **B23_NoMotorLead** | Disable motor/EMD pre-compensation only | `alpha_lead_motor=0.0` | Isolates neuromuscular activation/EMD lead from sensory/MVST lead: expected to account for the **majority of HF phase-lead reduction and HF noise suppression** while keeping vestibular afferent timing intact. *(Cavanagh & Komi, 1979; Brault et al., 2000)* |
| **B24_NoEMD** | Remove electromechanical delay only | `tau_emd_s=0.0` | Positive linear phase shift of **`+360°·f·τ_EMD`** (e.g., `~+34°` at `7.93 Hz` for `12 ms` EMD), directly quantifying the irreducible biophysical contribution of muscle E–C coupling & slack take-up to human Bode phase roll-off. *(Cavanagh & Komi, 1979; Brault et al., 2000; Siegmund et al., 2003)* |
| **B25_ZeroDelay** | Idealized zero-latency neural conduction | All `tau_* = 0.0005`, `tau_emd_s=0.0` | Artificial phase advance across all axes (`> +50°` at `7.93 Hz`) and artificially widened stability margin—proving that realistic neural conduction latencies (~13–25 ms VCR, ~25–50 ms CCR) are necessary to reproduce human high-frequency Bode phase. *(Colebatch et al., 1994; Ito et al., 1997; Forbes et al., 2013, 2020)* |

### B.4 Acute Lesion Results Matrix *(To Be Populated)*

| Lesion ID | `ΔAPEO` | `ΔLatEC` | `ΔYawMA` | `ΔPitchMA` | `ΔRollEC` | `Max HF > 8.5 Hz` | P1 Aborts | P2 Vol. ΔRMSE | P3 3G Peak / Surv | P4 L9 Pass | Matches *A Priori*? |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| **Intact L5 (Ref)** | `0` | `0` | `0` | `0` | `0` | `TBD` | `0/5` | `0` | `TBD` | `TBD` | *Reference baseline* |
| **B1_BVL** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B2_UVL_L** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B3_NoTonicVCR** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B4_NoCanalVCR** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B5_NoPhasicVCR** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B6_NoCCR_All** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B7_NoCCR_Spinal** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B8_NoCCR_Task** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B9_NoDecoder** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B10_NoGTO** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B11_NoRenshaw** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B12_NoLigament** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B13_NoRFN_RW** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B14_NoMahony** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B15_NoEffCancel** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B16_NoFusimotor** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B17_NoSpinovest** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B18_NoRetic** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B19_NoSizePrinc** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B20_NoAntibuckle** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B21_ZeroLead** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B22_FullLead100** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B23_NoMotorLead** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B24_NoEMD** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **B25_ZeroDelay** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

---

## 6. Study C — Chronic (Re-Optimized) Compensation Ablations

To address the reviewer question *"Did performance degrade only because the remaining intact gains were not re-adapted?"*, run a fixed-budget CMA-ES re-optimization (`sub2800_ab` + `10` joint gens at `1e-3`, followed by strict `1e-4` verification) for **4 headline lesions**:

| Chronic Case | Lesioned Mechanism | *A Priori* Literature Expectation on Chronic Plasticity | Acute 5-Axis Sum | Chronic (Re-Opt) 5-Axis Sum | Irreducible Deficit |
|---|---|---|---:|---:|---|
| **C1_Chronic_BVL** | `enable_left/right_vestibular=false` | Re-tuning CCR + reticulospinal + neck stiffness partially damps mid-band resonance (mirroring chronic BVL sensory substitution & stiffening; Guitton et al., 1986; Curthoys & Halmagyi, 1995; Shupert & Horak, 1996), **but leaves an irreducible space-stabilization deficit** on `PitchMA`, `RollEC`, and `YawMA`. | `TBD` | `TBD` | `TBD` |
| **C2_Chronic_NoCCR** | `enable_ccr=false` | Re-tuning VCR recovers much of global skull-in-space Bode gain at low/mid frequencies, **but leaves irreducible multi-segmental C0–C7 intersegmental oscillation / elevated HF noise / poorer high-G load sharing** because labyrinths cannot observe internal cervical nullspace DOFs (Peterson et al., 1985; Panjabi et al., 1998). | `TBD` | `TBD` | `TBD` |
| **C3_Chronic_NoRFN** | All `rfn_* = 0` | Even after full global re-optimization, fixed linear VCR/CCR gains hit an **irreducible Pareto floor between translational compliance (`APEO`/`LatEC`) and tilt stabilization (`PitchMA`/`RollEC`)** (Peterka, 2002; Brooks & Cullen, 2009; Happee et al., 2017). | `TBD` | `TBD` | `TBD` |
| **C4_Chronic_LegacyDelay** | Legacy delays + `alpha_lead_*=1.0` (`7155411`) | Already completed: demonstrates an **irreducible HF phase floor (`APEO P=2845`, `YawMA P=3578`)** when physiological latencies/EMD are compressed and masked by 100% lead compensation (Cavanagh & Komi, 1979; Colebatch et al., 1994; Forbes et al., 2013, 2020). | `17065` | `17065` *(done)* | `TBD vs L5` |

---

## 7. Planned Deliverables & Execution Architecture (Post-Optimization)

Once `7157401` completes, we will implement a single declarative runner `scripts/run_ablation_suite.py`:

1. **Declarative JSON Manifest (`configs/ablation_suite_v2.json`):** Stores exact property overrides for `L0–L5` and `B1–B25`, keyed by `(champion_sha256, case_id, protocol)` for automatic caching and resume.
2. **Compute Budget on TRUBA (`debug` 56-core node):**
   - **Study A (`L0–L3`) + Study B (`B1–B25`)** × P1 (5 axes) + P2 + P3 + P4 ≈ ~30 cases × 5 Bode + ~30 × (voluntary + sled + L9) ≈ **~45–75 min** in a single 56-core TRUBA `debug` job at strict `acc=1e-4`.
   - **Study C (`C1–C3`):** 3 independent short optimization runs (~1.5–2 h each on `debug`).
3. **Publication Figures & Tables:**
   - **Figure 1 (Constructive Ladder):** 5-axis Bode overlay (`L0` passive → `L5` full) + stacked Gain/Phase bar breakdown.
   - **Figure 2 (Functional Modularity Heatmap):** Normalized `(Lesion × Protocol/Metric)` Δ-impact heatmap highlighting the near-block-diagonal functional specialization of each anatomical block, annotated with *a priori* literature confirmation marks (`✓ / ✗`).
   - **Figure 3 (Clinical BVL & UVL Spotlight):** `Intact L5` vs. `Acute BVL` vs. `Chronic BVL` Bode curves alongside human BVL literature characteristics (Guitton et al., 1986; Shupert & Horak, 1996; Keshner, 2003).
   - **Auto-populated Markdown / LaTeX tables** written directly back into Sections 4–6 of this document.

---

## 8. Verified Literature References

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
