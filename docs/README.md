# Project Documentation Hub

This directory organizes all narrative reports, literature calibrations, quantitative benchmarks, experimental validation plans, and interactive explorers for the **Coordinate-Free 3D Head–Neck–Eye Neuromotor Control System in OpenSim 4.6**.

> **How to read these docs comfortably:** Start with the narrative documents below to follow the *scientific motivation, literature grounding, and experimental results* without getting bogged down in code details. Whenever you want the exact signal-flow wiring, KaTeX transfer functions, or axonal delay branches behind a subsystem, jump straight to the matching tab (`1A`–`5C`) in the [**Interactive Neuromotor Block Explorer**](https://utkuoguzman.github.io/HeadNeck_Control_w_Sensors_Opensim4_6/neuromotor_block_explorer.html).

---

## 1. Interactive Visuals, Posters & Progress Reports

| Document | Format | Description |
| :--- | :---: | :--- |
| [**Interactive Neuromotor Block Explorer**](https://utkuoguzman.github.io/HeadNeck_Control_w_Sensors_Opensim4_6/neuromotor_block_explorer.html) *(local: [`neuromotor_block_explorer.html`](neuromotor_block_explorer.html))* | HTML | Simulink-style interactive block diagrams, sagittal brain region highlighting, KaTeX equations, derivations, and sensory-tagged pathways (`135` blocks across `18` diagrams). |
| [**Six-Month PhD Progress Report**](PhD_6Month_Progress_Report.md) *(Word: [`PhD_6Month_Progress_Report.docx`](PhD_6Month_Progress_Report.docx))* | MD / DOCX | Submitted narrative report tracing the iterative development from 6-DOF Euler loops to the coordinate-free 20-DOF spine, replaced shortcuts, 5-seed biological noise benchmarks, and committee discussion points. |
| [**Thesis Proposal & Semester Plan Slides (`Sunum_v1.pptx`)**](Sunum_v1.pptx) | PPTX | 50-slide METU Graduate School of Informatics presentation detailing the 5-semester progression toward NEST/BSB spiking circuits, Mesh2HRTF/Steam Audio acoustics, and high-G vestibular illusion cancellation. |
| [**ORD 2026 Print Poster**](open_research_day_2026_poster_v2.html) *(PDF: [`ORD2026_Poster_90x110cm.pdf`](ORD2026_Poster_90x110cm.pdf))* | HTML / PDF | Self-contained `90 × 110 cm` conference poster with 20-DOF 5-seed ensemble benchmarks, voluntary 3D, C1 shift, and `2g/3g` sled results. |
| [**TIK-2 Committee Report**](UtkuOguzman_TIK2_Rapor.pdf) | PDF | Formal PhD Thesis Monitoring Committee (TİK-2) report. |

---

## 2. Control Architecture, Mathematics & Lessons Learned

| Document | Description |
| :--- | :--- |
| [**Coordinate-Free Architecture & Design Rationale**](neuromotor_control_architecture_c4.md) | Complete mathematical derivation of the Zero-Ground-Truth rule, dual-stream observers, $\mathrm{SO}(3)/\mathrm{SE}_2(3)$ covariant tensor pencils (`§12`), 20-DOF Khatib OSC & 12D/17D LIP Adaptive RLS (`§13`), and engineering audit (`§14`). |
| [**Control Loop Graduate Guide**](control_loop_graduate_guide.md) | Pedagogical graduate-level walkthrough of every sensor, observer, brainstem reflex, spinal loop, and cortical command pathway. |
| [**Tier A & B Neurobiomechanical Plan**](tier_a_b_neurobiomechanical_plan.md) | Biophysical derivations for cross-bridge SRS/thixotropy, derivative-free GTO `Ib`, Renshaw recurrent inhibition, Kuo (2019) rate-dependent ligaments, and capsular reflexes. |
| [**Learned Lessons Along the Way**](Learned_Lessons_Along_the_Way.md) | Chronological engineering log of stability pathologies, pull-only muscle traps, clonus diagnoses, and course corrections. |

---

## 3. Benchmarks, Calibrations & Unit Testing

| Document | Description |
| :--- | :--- |
| [**Benchmarks & Engineering Audit**](benchmarks_and_engineering_audit.md) | Converged 20-DOF `v2p4` 6-mode (`5 Bode < 2,800 + Vol3D = 1,368`, `125/125` lit-compliant), 20-DOF 5-seed noise ensemble (`83` TRUBA runs), White & Panjabi intervertebral audit, and adaptive RLS controllability analysis. |
| [**Parameter Bounds, Delays & Noise Calibration**](parameter_bounds_and_noise_calibration.md) | Authoritative literature-anchored tables for the 9-channel `BiologicalNoiseBank`, `61D` 5-axis optimization bounds (reflexes, `rFN` reweighting, v2 tracts, physiological delays/EMD & `alpha_lead_*`), cervical coupling tolerances, and references. |
| [**Functional Unit Test Suite**](../unit_tests/README.md) | Pre-specified biophysical & geometric TDD suite (`34/34` core blocks / `102/102` assertions PASS + Layers 10–12 oculomotor/GVS/auditory + v2 plant/nuclei tests). |

---

## 4. Validation Protocols & Future Research Plans

| Document | Description |
| :--- | :--- |
| [**PhD Thesis Roadmap (Semesters 7–12)**](phd_thesis_roadmap.md) | Full milestone tracker uniting the Six-Month Progress Report and `Sunum_v1.pptx` (OpenSim → NMSM/Moco → NEST/BSB → Mesh2HRTF/Steam Audio → NEST-NEAT multi-state neurons). |
| [**Systematic Ablation & Virtual Lesion Plan**](ablation_and_lesion_study_plan.md) | Falsifiable *a priori* literature expectations (`47` verified references) and ready-to-fill tables for the `L0–L5` constructive ladder, `B1–B25` acute clinical/anatomical lesions, and `C1–C4` chronic re-optimized ablations. |
| [**Must-Have Publication Analyses**](must_have_publication_analyses.md) | Four zero-retuning publication protocols: FIM parameter identifiability, held-out human EMG validation, OOD 3D/sled generalization, and closed-loop EO vs. EC visual–depth ($\hat{D}$) stabilization. |
| [**NEST Spiking Phenomena Plan**](nest_future_spiking_phenomena.md) | Deferred Tier-C spiking plasticity, cerebellar granule/Golgi divisive-shunting Bayesian reweighting, Purkinje→fastigial reafference learning, and OpenSim ↔ NEST co-simulation architecture. |
| [**Cerebellar–Brainstem NEST Adaptive Architecture**](cerebellar_brainstem_nest_architecture.md) | Unified 4-timescale lesionable cerebellar–brainstem adaptive circuit built into `FixationController` and `HeadNeckNeuralController`, timescales (GrC, Suvrathan eligibility, cortical acquisition, brainstem consolidation), and NEST swap contract. |
| [**Future GPU Implementation**](future_gpu_implementation.md) | Analysis of GPU acceleration opportunities for large-scale musculoskeletal + spiking co-simulation. |

---

## 5. Repository Directory Layout

```text
HeadNeck_Control_w_Sensors_Opensim4_6/
├── README.md                                  # Concise entry point, Quick Start & Roadmap
├── docs/                                      # All reports, architecture docs, plans, slides & interactive HTML
│   ├── README.md                              # This documentation hub
│   ├── neuromotor_block_explorer.html         # Interactive Simulink-style block & equation explorer
│   ├── PhD_6Month_Progress_Report.md          # Submitted 6-month narrative progress report
│   ├── Sunum_v1.pptx                          # Proposal & semester-by-semester thesis presentation
│   ├── benchmarks_and_engineering_audit.md    # 20-DOF v2, 5-seed noise, 6-DOF benchmarks & honest audit
│   ├── parameter_bounds_and_noise_calibration.md  # Noise bank, 61D bounds, delays/EMD & references
│   ├── phd_thesis_roadmap.md                  # Full Semester 7-12 tracked research plan
│   ├── ablation_and_lesion_study_plan.md      # Constructive ladder + 25 virtual lesions w/ a priori refs
│   └── ...                                    # Architecture C4, graduate guide, publication & NEST plans
├── osim_files/
│   ├── HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim # Converged v2p4 20-DOF / 96-muscle / 52-wrap + 12-EOM plant
│   ├── HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim   # Earlier v2 20-DOF / 96-muscle spine
│   ├── HYOID_HeadNeckNeural_Model_Kuo20DOF.osim      # Uncoupled 20-DOF v1 baseline model
│   ├── HYOID_HeadNeckNeural_Model_KuoLigaments.osim  # Historical 6-DOF / 72-muscle Kuo-ligament model
├── HeadNeckNeuralController_plugin/           # Zero-RPY covariant tensor CNS, Mode 4 premotor, 9-nucleus ports & lesionable Vermis↔VN adaptation
├── proprioception_plugin/                     # Mileusnic (2006) spindle + SRS thixotropy + Lin02 GTO Ib
├── vestibular_plugin/                         # Schneider (2015) semicircular canals & otoliths
├── Ligaments_model/                           # Kuo (2019) bilinear rate-dependent cervical ligaments
├── FixationController_plugin/                 # Binocular gaze, retinal slip, vergence depth & VOR/COR
├── auditory_plugin/                           # HUTUBS SOFA binaural HRIR/ITD/ILD & auditory orientation anchor
├── unit_tests/                                # Biophysical & geometric TDD suite (Layers 1-12 + v2 suites)
├── scripts/                                   # Core 5-axis optimizer, Bode runner, .mot exporter & model builders
└── tools/                                     # Reusable standalone diagnostics, probes, sweeps & profilers
```
