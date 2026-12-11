# PhD Thesis Roadmap & Semester-by-Semester Research Plan

**Title:** *Simulations and Computational Neural Models Regarding the Effect of Auditory and Vestibular Stimulation Sources on Canceling High-G-Induced Vestibular Illusions*  
**Student:** Utku Oğuzman — METU Graduate School of Informatics  

This roadmap brings together the completed engineering foundations from the submitted [**Six-Month PhD Progress Report**](PhD_6Month_Progress_Report.md) and the long-range five-semester scientific vision presented in [`Sunum_v1.pptx`](Sunum_v1.pptx). Its unifying objective is to progress—without ad-hoc shortcuts—from a biophysically validated continuous musculoskeletal head–neck–eye model in OpenSim 4.6 to **neuroanatomically grounded spiking neural networks (NEST + BSB)** capable of self-discovering spatial geometry and integrating auditory and vestibular cues to attenuate high-G vestibular illusions.

Throughout every milestone below, detailed mathematical wiring of the current continuous system can be explored interactively in the [**Neuromotor Block Explorer**](https://utkuoguzman.github.io/HeadNeck_Control_w_Sensors_Opensim4_6/neuromotor_block_explorer.html).

---

## 1. What We Have Built So Far (Semesters 7–8 + Early-Delivered Sensory Modules)

Classical head–neck control models (**Peng et al., 1996, 1999; Happee et al., 2017, 2023**) rely on transfer-function fits along fixed Euler axes, leaving out neuroanatomy, multi-segment buckling, and multisensory adaptivity. Guided by foundational vestibular and rehabilitation references (**Wilson & Jones, 1979; Herdman & Clendaniel, 2014**) and geometric control theory, we have already completed the core continuous foundation—and moved ahead of schedule on several Semester 9 and 11 sensory components:

- [x] **Zero-Ground-Truth Sensors & 20-DOF Musculoskeletal Plant (`v2`):** Built custom OpenSim 4.6 C++ plugins for 3D canals/otoliths (**Schneider, 2015**), Mileusnic (2006) spindles with De Groote (2017) short-range stiffness, derivative-free Lin & Crago (2002) GTO `Ib`, and 67 Kuo (2019) rate-dependent ligaments across 20 uncoupled cervical DOFs with 52 posterior wrapping paths. *(Explorer: **`1A`**, **`1B`**, **`5C`**.)*
- [x] **Coordinate-Free $\mathrm{SO}(3)/\mathrm{SE}_2(3)$ Estimation & Control:** Replaced all `roll`/`pitch`/`yaw` branches with intrinsic covariant tensor pencils and a dual-stream Mahony attitude observer achieving `0.06°` static 3D tilt error and `0.0011°` false tilt under `2g` linear acceleration. *(Explorer: **`2A`**, **`2B`**, **`3B`**.)*
- [x] **QP-Free Premotor Allocation & Neuroanatomical Tracts:** Replaced the runtime 20-DOF quadratic program with a continuous Lamina VII premotor ODE (`Mode 4`), added Henneman slow/fast recruitment (**Henneman et al., 1965**), C5–T1 ascending spinovestibular afferents (**Bankoul & Neuhuber, 1990**), PRF/MRF reticulospinal damping (**Peterson et al., 1978, 1979**), and 9 explicit nucleus ports (`BrainstemSpinalNuclei.h`) prepared for one-by-one NEST replacement. *(Explorer: **`3A`**, **`5A`**.)*
- [x] **Biological Noise, Online Adaptation & Literature-Bounded Delays:** Validated 9-channel sensorimotor noise (**Harris & Wolpert, 1998; Faisal et al., 2008**) across 83 TRUBA runs (`0/83` aborts); verified `12D/17D` coordinate-free LIP Adaptive RLS under helmet load and fatigue (`-35.2%` RMS); and exposed all 10 physiological neural delays, electromechanical delay (**Cavanagh & Komi, 1979; Brault et al., 2000**), and tunable cerebellar lead strengths (**Miall et al., 1993**). *(Explorer: **`🧠 Detailed Anatomical View`**.)*
- [x] **Early Multimodal Sensory Plugins:** Built binocular retinal-slip & vergence-depth vision (`FixationController_plugin`), bilateral mastoid GVS (**Kwan et al., 2019; Forbes et al., 2023; Allred et al., 2024**), and HUTUBS SOFA binaural spatial audition (`auditory_plugin`) with auditory Mahony anchoring. *(Explorer: **`1C`**, **`1D`**, **`3C`**, **`5B`**.)*
- [x] **Verification & Dissemination:** Established 34+ core functional unit tests (`102/102` assertions PASS + Layers 10–12 & v2 suites), live 3D simulation streaming, the Interactive Block Explorer, and the presented ORD 2026 conference poster.

---

## 2. Semester 9 — Calibration, Falsifiable Validation, Personalization & Lab Data *(Active)*

This semester turns our v2 continuous model into a rigorously falsified, subject-personalized baseline and bridges directly into human laboratory datasets and NEST cellular preparation:

- [x] **Lock the 20-DOF `v2p4` Sub-2,800 6-Mode Champion ([`logs/kuo20_v2p4_vol6_champion.json`](../logs/kuo20_v2p4_vol6_champion.json)):** Completed joint 6-mode (`5 Bode + Vol3D`) TRUBA optimization with `125/125` literature-compliant parameters, fractional leads, 2-knot `180 ms` SRS-reset GF feedforward, Mode 4 `sat_leak = 0.03`, voluntary Renshaw gating, and `u_g` Yaw integral boost—bringing all 5 Classic Bode scores `< 2,800` at strict `acc = 1e-4` (`Vol3D = 1,368`, `OV = 0.0`).
- [ ] **Binocular Eye Plant & `FixationController` 2.0 m Bode + `Vol3D` Evaluation (`eye_controller` branch):** Audit literature-bounded oculomotor parameters & delays, benchmark 5-axis perturbation fixation and 3D voluntary head-turn fixation at `2.0 m`, and integrate closed-loop eye–head stabilization.
- [ ] **Run the Constructive Ablation & Virtual Lesion Suite ([`ablation_and_lesion_study_plan.md`](ablation_and_lesion_study_plan.md)):** Test our 47-reference *a priori* literature predictions across the `L0–L5` build-up ladder, `B1–B25` acute clinical/anatomical lesions (including BVL, UVL, cervical deafferentation, and cerebellar `rFN` inactivation), and `C1–C4` chronic re-optimized ablations.
- [ ] **Execute the Four Zero-Retuning Publication Analyses ([`must_have_publication_analyses.md`](must_have_publication_analyses.md)):**
  - [ ] *Identifiability & Parsimony:* Fisher Information Matrix (FIM) collinearity & global sensitivity screening.
  - [ ] *Held-Out Human EMG Validation:* Zero-retuning comparison against 360° polar EMG tuning (**Vasavada et al., 2002; Blouin et al., 2007**), whiplash/sled EMG onset latencies (**Siegmund et al., 2003, 2007; Zheng et al., 2021**), and `0.2–8 Hz` EMG coherence (**Happee et al., 2017**).
  - [ ] *Out-of-Distribution Generalization:* Unseen `45°` oblique Bode, lateral & rear-end `2g–4g` sleds, active voluntary turns with sudden impulses, and a `4×` amplitude sweep testing **Peterka (2002)** reweighting.
  - [ ] *Closed-Loop Visual–Vestibular Fusion (`EO` vs. `EC`):* Retinal slip + scalar depth belief ($\hat{D}$) stabilization and moving-room visual-conflict rejection.
- [ ] **Subject Personalization & Lab Experiment Fitting (`Sunum_v1`):** Perform OpenSim scaling, inverse kinematics/dynamics, and EMG-driven muscle–tendon personalization (NMSM / Moco); participate in lab **GVS / vestibular-illusion** and **auditory-cue / HRTF** experiments and fit the GVS transfer function and reflex loops to real subject recordings.
- [ ] **NEST Cellular & Plasticity Foundations (`Sunum_v1`):** Catalog and trigger the key dendritic nonlinearities (`Na_p`, `Cl/K` shunting, `NMDA/AMPA`, `Ca`/`Ca-K`) and Izhikevich firing regimes across brainstem/cerebellar/spinal cell types, verify LTP/LTD & neuromodulation dynamics, and formalize rate-to-spike transformations ([`nest_future_spiking_phenomena.md`](nest_future_spiking_phenomena.md)).

---

## 3. Semester 10 — Spiking Reflexes in NEST, BSB Neuroanatomy & Self-Discovering Geometry

Rather than merely hard-coding transfer functions into spikes, Semester 10 introduces real neuroanatomical connectivity and **self-discovering geometric learning** (so circuits discover latent manifolds and symmetries from sensory–motor interaction rather than relying on hand-picked axes):

- [ ] **OpenSim ↔ NEST Closed-Loop Co-Simulation:** Stream OpenSim afferent outputs directly into NEST and replace the 9 explicit nuclei in `BrainstemSpinalNuclei.h` one by one using Neural Engineering Framework (NEF) / rate-to-spike conversions, verifying parity against continuous benchmarks.
- [ ] **Anatomical Brainstem & Cerebellar Circuits via BSB:** Build spatially structured brainstem and cerebellar microcircuits in the **Brain Scaffold Builder (BSB)** from neuroanatomical morphology and connectome statistics, export to NEST, and study emerging muscle synergies across brainstem, cerebellum, and cervical motoneuron pools.
- [ ] **Self-Discovering Geometric & Predictive Circuits (`Sunum_v1` Slides 44–48):** Implement a biologically plausible 7-layer representational hierarchy—adaptive delay-coordinate / lattice filters (early compression and noise-optimal filtering) → Koopman / predictive dynamical modes → 3-input `CCA` and `DD-DC` spiking circuits under E/I balance → **Lie-group motion receptive fields** and **naive discovery of spatial structure** from vestibular and proprioceptive streams.

---

## 4. Semester 11 — Personalized Spatial Acoustics & Auditory–Vestibular Illusion Cancellation

Building on our early HUTUBS `auditory_plugin` (`1D: Binaural Auditory (S²)` in the Block Explorer), Semester 11 targets high-fidelity personalized acoustics and auditory cancellation of vestibular illusions:

- [ ] **Mesh2HRTF + Steam Audio Pipeline:** Compute personalized Head-Related Impulse Responses (HRIRs via **Mesh2HRTF** from subject 3D head–ear–torso scans) convolved with Room Impulse Responses (**Steam Audio**), feeding a **Gammatone cochlea filterbank** into NEST cochlear afferents.
- [ ] **Naive Auditory Spatial Discovery ("Passive Beamforming"):** Train `CCA` / `DD-DC` spiking networks in NEST to self-discover azimuth and elevation directional dependencies from binaural phase and shadowing cues in the body frame.
- [ ] **Lab Auditory–Vestibular Illusion Attenuation Fitting:** Match closed-loop auditory-cue attenuation of high-G / vestibular illusions directly against human laboratory datasets.

---

## 5. Semester 12 — Global Multimodal Integration, NEST-NEAT Multi-State Neurons & Dissertation

The final semester unifies every sensory modality into a single global-frame state estimator and selectively adds dendritic morphology only where biophysics proves it computationally essential:

- [ ] **Global Multimodal State Estimation:** Unify vestibular, proprioceptive, visual, and auditory SNNs into a global-frame head-direction and attitude estimator framed around continuous/event-driven Gaussian Process motion priors and chordal Lie-group factor graphs (`Sunum_v1` Slides 46–48).
- [ ] **Selective NEST-NEAT Multi-State Compartmental Upgrade:** Convert extended BSB morphologies into reduced multi-state point neurons via analytical dendritic kernels (**NEST-NEAT**) selectively in regions with high dendritic computational value (upgrading `CCA`/`DD-DC` to **Kernel CCA/DD-DC**):

| Brain Region | Multi-Compartment Value | Neurophysiological Rationale (`Sunum_v1` Slide 49) |
| :--- | :---: | :--- |
| **Cerebellar Purkinje Cells** | **Very High** | Massive dendritic arbor separating climbing-fiber and parallel-fiber zones; active dendritic nonlinearities are central to computation |
| **Inferior Olive** | **Moderate–High** | Electrotonic gap-junction coupling, dendritic $\text{Ca}^{2+}$ dynamics, and intrinsic subthreshold oscillations |
| **Auditory Coincidence Neurons** | **Moderate** | Dendritic/somatic filtering and sub-millisecond timing directly govern ITD coincidence detection |
| **Vestibular Nuclei & Neck Motoneurons** | **Moderate** | Spatial dendritic integration shapes multimodal convergence, though few-compartment reductions capture most control dynamics |
| **Granule Cells, Premotor & Interneurons** | **Low–Moderate** | Electrotonically compact; single-compartment / intrinsic-firing models typically suffice |

- [ ] **Final Synthesis & PhD Dissertation:** Complete cross-experiment validation, open-source reproducibility release, and dissertation defense.
