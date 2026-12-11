# Coordinate-Free 3D Head–Neck–Eye Neuromotor Control in OpenSim 4.6

> A biophysically grounded, **Zero-Ground-Truth**, **Zero-RPY $\mathrm{SO}(3)/\mathrm{SE}_2(3)$** neuromotor head–neck–eye system (`20` uncoupled cervical DOFs, `96` muscles, `79` rate-dependent ligaments, custom vestibular/proprioceptive/oculomotor/auditory C++ plugins, and 9 explicit brainstem–spinal nucleus ports ready for NEST spiking co-simulation).

[![OpenSim](https://img.shields.io/badge/OpenSim-4.6-blue.svg)](https://opensim.stanford.edu/)
[![C++](https://img.shields.io/badge/C%2B%2B-17%20(AVX2%20%2B%20LTCG)-00599C.svg?logo=c%2B%2B)](https://isocpp.org/)
[![Architecture](https://img.shields.io/badge/Control-Zero--RPY%20SO(3)%2FSE2(3)-059669.svg)](docs/neuromotor_control_architecture_c4.md)
[![Plant](https://img.shields.io/badge/Plant%20v2-20--DOF%20%7C%2096%20Muscles%20%7C%2079%20Ligs-6366f1.svg)](docs/benchmarks_and_engineering_audit.md)
[![TDD Suite](https://img.shields.io/badge/Unit%20Tests-34%2B%20Blocks%20%7C%20Layers%201--12%20%2B%20v2-brightgreen.svg)](unit_tests/README.md)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

---

## Documentation & Interactive Reports (Start Here)

- **[Documentation Hub & Repository Layout (`docs/README.md`)](docs/README.md)** — Complete directory map and reading guide across all project documentation.
- **[Interactive Neuromotor Block Explorer](https://utkuoguzman.github.io/HeadNeck_Control_w_Sensors_Opensim4_6/neuromotor_block_explorer.html)** — Live Simulink-style diagrams, brain-region highlighting, KaTeX equations, and axonal delay branches (`135` blocks, `18` diagrams; local copy: [`docs/neuromotor_block_explorer.html`](docs/neuromotor_block_explorer.html)).
- **[Six-Month PhD Progress Report (`docs/PhD_6Month_Progress_Report.md`)](docs/PhD_6Month_Progress_Report.md)** — Narrative synthesis of iterative design milestones, replaced engineering shortcuts, 5-seed biological noise validation, and committee discussion points ([ORD 2026 Poster HTML](docs/open_research_day_2026_poster_v2.html) · [PDF](docs/ORD2026_Poster_90x110cm.pdf) · [Proposal Slides `Sunum_v1.pptx`](docs/Sunum_v1.pptx)).
- **[Benchmarks & Engineering Audit (`docs/benchmarks_and_engineering_audit.md`)](docs/benchmarks_and_engineering_audit.md)** — Verified 20-DOF v2, 5-seed noisy ensemble, and 6-DOF benchmarks, honest limitations ("what could be better"), and adaptive RLS controllability analysis.
- **[Parameter Bounds, Delays & Noise Calibration (`docs/parameter_bounds_and_noise_calibration.md`)](docs/parameter_bounds_and_noise_calibration.md)** — Literature-anchored `61D` reflex/reweighting/v2-tract bounds, physiological delays & EMD, cervical coupling tolerances, 9-channel `BiologicalNoiseBank`, and references.
- **[Control Architecture & Theory](docs/neuromotor_control_architecture_c4.md)** — Full geometric derivations ([`neuromotor_control_architecture_c4.md`](docs/neuromotor_control_architecture_c4.md)), [Graduate Guide](docs/control_loop_graduate_guide.md), [Tier A/B Physiology Plan](docs/tier_a_b_neurobiomechanical_plan.md), and [Learned Lessons](docs/Learned_Lessons_Along_the_Way.md).
- **[Validation, Ablation & Spiking Research Plans](docs/phd_thesis_roadmap.md)** — [Systematic Ablation & Virtual Lesion Plan](docs/ablation_and_lesion_study_plan.md) (`47` verified references), [Must-Have Publication Analyses](docs/must_have_publication_analyses.md), [NEST Spiking Phenomena Plan](docs/nest_future_spiking_phenomena.md), [Cerebellar–Brainstem NEST Architecture](docs/cerebellar_brainstem_nest_architecture.md), [Future GPU Notes](docs/future_gpu_implementation.md), and the [Functional Unit Test Suite](unit_tests/README.md).

---

## Quick Start

```powershell
# 1. Build all C++ OpenSim 4.6 plugins (Release, AVX2 + LTCG)
cmake --build proprioception_plugin/build --config Release
cmake --build vestibular_plugin/build --config Release
cmake --build Ligaments_model/build --config Release
cmake --build FixationController_plugin/build --config Release
cmake --build auditory_plugin/build --config Release
cmake --build HeadNeckNeuralController_plugin/build --config Release

# 2. Run the functional unit-test suite (core layers + v2 nuclei/tracts)
C:\Users\User\miniforge3\envs\opensim_env\python.exe unit_tests/run_all.py --workers 8
C:\Users\User\miniforge3\envs\opensim_env\python.exe unit_tests/test_v2_nuclei_and_tracts.py

# 3. Verify 6-mode (5 Bode + Vol3D) converged champion on the 20-DOF v2p4 plant
C:\Users\User\miniforge3\envs\opensim_env\python.exe tools/audit_literature_bounds.py
C:\Users\User\miniforge3\envs\opensim_env\python.exe scripts/export_and_plot_6mode_vol6_kuo20.py --champion-json logs/kuo20_v2p4_vol6_champion.json

# 4. Run reusable standalone probes & diagnostics (tools/)
C:\Users\User\miniforge3\envs\opensim_env\python.exe tools/probe_lit_delays_and_lead.py
```

---

## Future Plan & Roadmap

Long-term progression uniting the [**Six-Month PhD Progress Report**](docs/PhD_6Month_Progress_Report.md) and [**Proposal Presentation (`Sunum_v1.pptx`)**](docs/Sunum_v1.pptx) toward computational neural models of **auditory and vestibular stimulation canceling high-G-induced vestibular illusions** (see full semester breakdown in [**`docs/phd_thesis_roadmap.md`**](docs/phd_thesis_roadmap.md)):

### Completed Foundations (Semesters 7–8 + Early-Delivered Sensory Plugins)
- [x] **Zero-Ground-Truth Biomechanical Plant & Sensors:** Custom OpenSim 4.6 C++ plugins for 3D canals/otoliths, Mileusnic spindles + De Groote SRS/thixotropy + derivative-free GTO `Ib`, Renshaw recurrent inhibition, and 67 Kuo rate-dependent cervical ligaments.
- [x] **Coordinate-Free $\mathrm{SO}(3)/\mathrm{SE}_2(3)$ Control & Uncoupled 20-DOF Spine:** Eliminated all Euler/RPY control branches; uncoupled all 20 cervical DOFs with 4-priority Khatib dynamically consistent OSC (`3.96e-11 rad/s²` nullspace leak) and `12D/17D` LIP Adaptive RLS.
- [x] **Plant v2, QP-Free Premotor Allocation & Neuroanatomical Tracts:** Replaced the runtime 20-DOF QP with a continuous Lamina VII premotor ODE (`Mode 4`), added `52` posterior extensor wrapping paths, Henneman slow/fast size-principle recruitment, C5–T1 ascending spinovestibular & PRF/MRF reticulospinal tracts, and 9 explicit nucleus ports (`BrainstemSpinalNuclei.h`).
- [x] **Biological Noise & Physiological Delays:** Validated 9-channel OU + signal-dependent motor noise via 5-seed complex `EnsFRF` (`83/83` TRUBA runs, `0` aborts); exposed all 10 literature-bounded neural delays, electromechanical delay (`tau_emd_s`), and tunable non-aggressive lead compensators (`alpha_lead_*`).
- [x] **Early Multimodal Sensory Plugins:** Implemented binocular oculomotor & retinal-slip depth fusion (`FixationController_plugin`), bilateral mastoid GVS (`Layer 11`), and binaural HUTUBS SOFA spatial audition (`auditory_plugin`, `Layer 12`).

- [x] **20-DOF `v2p4` Sub-2,800 5-Axis + `Vol3D` 6-Mode Convergence (`125/125` Lit-Compliant):** Converged single-parameter 6-mode champion ([`logs/kuo20_v2p4_vol6_champion.json`](logs/kuo20_v2p4_vol6_champion.json)) achieving `Classic (G+P) < 2,800` across all 5 Bode axes at strict `acc = 1e-4` (`APEO 2,720`, `LatEC 2,412`, `YawMA 2,035`, `PitchMA 2,751`, `RollEC 1,926`; all 5 Total `< 2,720` at `1e-3`) alongside cross-quadrant 3D voluntary tracking (`Vol3D = 1,368`, `OV = 0.0`, White & Panjabi / Ishii intervertebral kinematics verified).

### Near-Term Milestones (Semester 9 — Active)
- [ ] **Binocular Eye Plant & `FixationController` 2.0 m Bode + `Vol3D` Calibration (`eye_controller` branch):** Audit literature-compliant oculomotor delays/gains, evaluate 5-axis perturbation fixation + 3D voluntary head-turn fixation on a `2.0 m` world target, and couple closed-loop visual–vestibular gaze stabilization.
- [ ] **Systematic Ablation & Virtual Lesion Studies:** Execute the `L0–L5` constructive ladder, `B1–B25` acute clinical/anatomical lesions, and `C1–C4` chronic re-optimized ablations across Bode, voluntary, `2g/3g` sled, and Layer 9 conflict protocols ([`docs/ablation_and_lesion_study_plan.md`](docs/ablation_and_lesion_study_plan.md)).
- [ ] **Four Zero-Retuning Publication Analyses:** Complete FIM parameter identifiability, held-out human EMG validation (Vasavada 2002 / Blouin 2007 / Siegmund 2003–2007), OOD oblique/lateral/rear sled & `4×` amplitude reweighting, and closed-loop `EO` vs. `EC` visual–depth tests ([`docs/must_have_publication_analyses.md`](docs/must_have_publication_analyses.md)).
- [ ] **Subject Personalization & Lab Data Fitting:** Scale/personalize models via OpenSim IK/ID + EMG-driven muscle–tendon optimization (NMSM/Moco), and fit GVS/vestibular-illusion & auditory-cue datasets collected in the lab.
- [ ] **NEST Cellular & Plasticity Study:** Reproduce target dendritic nonlinearities (`Na_p`, `Cl/K` shunting, `NMDA/AMPA`, `Ca`/`Ca-K`), Izhikevich firing regimes, neuromodulation, and rate-to-spike transformations in NEST.

### Medium- to Long-Term Thesis Roadmap (Semesters 10–12)
- [ ] **OpenSim ↔ NEST Spiking Co-Simulation & BSB Microcircuitry (Sem 10):** Stream OpenSim sensory outputs to NEST, replace the 9 brainstem–spinal nuclei one-by-one with NEF/spiking networks built on neuroanatomical **BSB** connectivity, and analyze emerging muscle synergies ([`docs/nest_future_spiking_phenomena.md`](docs/nest_future_spiking_phenomena.md)).
- [ ] **Self-Discovering Geometric Learning Circuits (Sem 10):** Implement neural adaptive delay-coordinate / lattice filters → Koopman predictive modes → 3-input `CCA`/`DD-DC` SNNs for **naive discovery of space** on Lie-group motion receptive fields under E/I balance.
- [ ] **Personalized Spatial Acoustics & Passive Beamforming (Sem 11):** Integrate **Mesh2HRTF** (HRIR) + **Steam Audio** (RIR) → Gammatone cochlea firing rates into NEST to self-discover azimuth/elevation spatial cues and fit lab auditory–vestibular illusion attenuation data.
- [ ] **Global Multimodal State Estimation, NEST-NEAT & Dissertation (Sem 12):** Unify vestibular, proprioceptive, visual, and auditory SNNs in the global frame (continuous/event-driven GP factor graphs), selectively upgrade high-value dendritic populations (Purkinje, inferior olive, auditory coincidence neurons) via **NEST-NEAT** reduced multi-state neurons, and finalize the PhD thesis.

---

Licensed under **GNU GPL v3.0** ([LICENSE](LICENSE)).
