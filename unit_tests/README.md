# Head-Neck Neurobiomechanical 34-Block Functional Unit Test Suite

Every block in the musculoskeletal plant, vestibular/proprioceptive observers, brainstem VCR tensors, cortical SE(3)/OSC loops, spinal CCR/Tier-B loops, 20-DOF Kuo spine, and 12D/17D LIP adaptive controller has an isolated functional unit test with a **pre-specified analytical/biophysical expected outcome** and direct probing of its internal OpenSim `Output<T>` and `StateVariable` signals.

**Latest Verified Run (`2026-11-28` on `coordinate_free` branch):** **`34/34` Blocks PASS (`102/102` Assertions PASS)** (`B01–B34` complete neurobiomechanical & 20-DOF HYOID-96 suite).

## How to Run

```powershell
# Run ALL 34 blocks in parallel -> generates JSON report + 3 PNG diagnostic figures
C:\Users\User\miniforge3\envs\opensim_env\python.exe unit_tests/run_all.py --workers 8

# Run a single layer (plant | vestibular | observers | brainstem | cortex | spinal | kuo20dof | osc | adaptive)
C:\Users\User\miniforge3\envs\opensim_env\python.exe unit_tests/run_all.py --layer adaptive

# Run specific block(s)
C:\Users\User\miniforge3\envs\opensim_env\python.exe unit_tests/run_all.py --block B12 B22 B30 B34
```

### Generated Artifacts (`unit_tests/results/`)
- `unit_test_report.json` — machine-readable pass/fail results for all 34 blocks & 102 assertions (`102/102 PASS`)
- `unit_test_scorecard.png` — visual 34-block pass/fail scorecard
- `B12_mahony_detailed.png` — 6-panel Mahony 3D coupled tilt (`oto_heavy` vs `prop_only`), attitude error (`0.06°`), and `20 m/s²` AP/Lat linear acceleration rejection (`0.0011°`) waveforms
- `key_blocks_waveforms.png` — internal waveforms for `B03` (SRS thixotropy), `B05` (Lin02 GTO ODE match), `B07` (Velocity Storage), and `B14.4` (Phasic VCR Pitch & Roll sign vs passive whiplash)

## OpenSim 4.6 Unit-Testing Pattern (`common.py`)
- Blocks that test **vestibular/cortical pathways with fixed neck** use `lock_neck_except=()`.
- Blocks that test **72/98-muscle Jacobian decoding, CCR, anti-buckling, or Khatib OSC (`B10`, `B19`, `B20`, `B24`, `B25–B33`)** use `spring_targets` (`SpringGeneralizedForce`) or `external_torques` (`CoordinateActuator`) on the **untouched free-neck production topology** so OpenSim 4.6's `PrescribedMotion` constraint never perturbs `MomentArmSolver`.

## 34-Block Catalog (All 34 PASS | 102/102 Assertions PASS)

| Layer | Block | Component / Subsystem | Key Pre-Specified Verifications & Verified Actuals |
|---|---|---|---|
| **plant** | `B01` | 6-DOF Passive Equilibrium & 72-Muscle `u0` | `max |qddot(0)| = 7.6155e-07 deg/s²`, `1s` pitch drift `+0.0002°`, L/R `0.0000°` |
| **plant** | `B02` | Kuo (2019) `DynamicLigamentForce` | Slack at `strain<=1`, analytical bilinear `4.97 N` (`0.00%` err), rate stiffening `2.44 -> 3.06 N` |
| **plant** | `B03` | Cross-Bridge SRS & Rest-Gated Thixotropy | Elastic jump `+0.12 N` at `a0=0.023`, osc breakdown `1.000->0.120`, rest recovery `0.411` |
| **plant** | `B04` | `Mileusnic06Spindle` (`Ia`, `II`, $\gamma_d, \gamma_s$) | `Ia` burst `-19.7->92.5->47.5`, `II` `-14.6->32.2`, $\gamma_d$ `92.5->122.5`, $\alpha\text{-}\gamma_s$ `+2.7 imp/s` |
| **plant** | `B05` | `Lin02GolgiTendonOrgan` (`Ib`) | `14.8->95.7 imp/s`, exact 2-pole ODE match (`0.05%` end err, `RMS = 0.44 imp/s`) |
| **vestibular** | `B06` | 3D Semicircular Canals (Reg + Irr) | Exact `+0.349 rad/s` sign & passband gain (`+0.3428`), `0.0%` xtalk on Roll/Yaw/Pitch |
| **vestibular** | `B07` | Canal Luenberger + Velocity Storage | `T_c=5.7s` cupula washout `17.96°/s` & exact VS ODE restoration `29.10°/s` |
| **vestibular** | `B08` | 3D Otolith Maculae + Luenberger | Exact `f_GIF = R_W^H(a-g)` signs (`+3.35 / -3.35 m/s²`), `+3.00 m/s²` AP & Lat lead/adapt |
| **vestibular** | `B09` | Hill-4 Somatogravic Reweight & Hair Tanh | `w_oto_rw = 0.9961 / 0.4714 / 0.0217` at `2 / 8 / 20 m/s²`, sublinear tanh ratio `1.69` |
| **observers** | `B10` | 72-Muscle d-DOF Decoder & Cuneate | Static `+10°` Pitch/Roll/Yaw decoded within `0.2%–1.5%`, cross-axis error `<= 0.19°` |
| **observers** | `B11` | Reference Spindle & Fusimotor Cancel | Active voluntary Pitch suppresses `est_neck_pitch` RMS by `76.5%` (`8.78° -> 2.06°`) |
| **observers** | `B12` | Cerebellar `SE_2(3)` Mahony Observer | **`0.06°`** 3D tilt error (oto-heavy & prop-only), **`0.0011°`** false tilt under `+20 m/s²` |
| **observers** | `B13` | Cerebellar Gravity Adaptation (`Sub 3C`) | **`99.49%` / `99.48%`** gravity cancellation (`3.35 -> 0.0170 m/s²`) on `20°` Pitch & Roll |
| **brainstem** | `B14` | Brainstem VCR (Tonic, `Ki_ton`, Canal, Phasic) | Restoring signs/gains across all 3 axes; Phasic `so(3)` cross-product opposes AP/Lat whiplash |
| **brainstem** | `B15` | Universal Biproper Lead Compensators | `0.0000 Nm` `t=0` kick; restores `+3.30°` phase lead at `2.0 Hz` vs Lead OFF |
| **cortex** | `B16` | 3rd-Order $\mathrm{SE}(3)$ Trajectory Planner | `0.0000°` overshoot, `0.058°` steady-state, analytical `T_95(u) = [1.33, 0.70, 0.475] s` |
| **cortex** | `B17` | Continuous Urgency Gate & Zero `u=0` Leak | Identically `0.000e+00 Nm` voluntary & shift torque at `u=0`; monotonic `u in [0,1]` |
| **cortex** | `B18` | Nullspace Cervical Shift IK (AP / Lat Glide) | `+1.65 cm` AP (`-1.23°`, opposite `p1/p2`) & `+0.410 cm` Lat (`+0.64°` roll) |
| **spinal** | `B19` | Covariant CCR & Postural Reciprocal Inhib | Passive restoring CCR on Pitch/Roll/Yaw; `vol_gate=1.0000` sustained on static `+30°` hold |
| **spinal** | `B20` | Chain Anti-Buckling & d-DOF Semismooth QP | S-buckling `tau_buckle=+0.449 Nm` (`6.0%`); QP torque `4.502 vs 4.502 Nm` (`0.00%` err) |
| **spinal** | `B21` | Tier B Spinal Loops (GTO, Renshaw, Capsule) | GTO (`0.148->0.077`) & Renshaw (`0.148->0.123`) inhibit; `lig_ref_0` `0.0000->0.4496` at `-45°` |
| **brainstem** | `B22` | Somatogravic Schur-Complement Cascade | Coronal rank-1 exclusivity (`0.550 vs 0.0002 Nm`), 3-pole ratio `0.305` / `-112.9°`, tonic unloading |
| **brainstem** | `B23` | Calyx Inertial Relief & Dual Canal Pole Pencil | Horizontal calyx `0.303 / 0.285 / 0.000 Nm`; `P_sc` ordered decay Pitch `0.00 < Roll 0.48 < Yaw 0.60` |
| **spinal** | `B24` | Commuting Tensor Basis & Oblique CCR (`G_μ,off`) | `det=-0.0092`, `Kg[1]=3.8e-53`; `G_μ,off` shifts axial `0.607 Nm`, coronal `+0.751 Nm`, `0.00005 Nm` sag leak |
| **kuo20dof** | `B25` | 20-DOF Topology, 96 Muscles & `12 AF_` Discs | `0` couplers, `20` DOFs, `96` neck muscles (`72` HYOID + `24 mult-` in `[10.1, 31.1] N`, all SRS), `79` ligs (`12 AF_`), `8` missing-axis bushings (`minC=0.117`), `rank(G_mu,20)=20`, `0` RPY hits |
| **kuo20dof** | `B26` | 96-Muscle Bounded 1g `u0` & Euler Buckling | `u0 in [0.0100, 0.2000]` (mean `0.0494`), `max qddot=0.009 deg/s²`, `lambda_min=+13.2698 Nm/rad`, `1s` drift `-0.007°` |
| **kuo20dof** | `B27` | Rank-17 Zigzag Damping & 80 N Flexion Impact | `-31.8%` C2–C6 zigzag suppression (`2.177->1.484°`); `80 N x 25 ms` impact peak `11.18°`, `final_omega=11.25 deg/s`, `0` aborts |
| **osc** | `B28` | Spatial Wrench $\mathrm{SE}(3)^*$ & Task Station Routing | Station offset lever error `0.00%`; `cerv4` flexion moment isolates lower spine (`+0.0056 vs -1.5827 Nm`, `low_sum=-6.3405 Nm`, `qdd_p2=627.19`) |
| **osc** | `B29` | Priority-1 $S^2$ Donders' Gaze & 20-DOF ROM Sharing | Oblique `S^2` gaze `1.185°`, max torsion **`1.110e-16 Nm`**; `C0-C1` clamped `-> aux1=-1.02°, lower_sum=-18.35°, skull=-19.38°` |
| **osc** | `B30` | Khatib $\mathbf{M}_d^{-1}$ Nullspace & $\ker(\mathbf{J}_l)$ Co-Activation | Kinematic leak `1.8888e+02 ->` dynamic **`3.9648e-11 rad/s²`**; `+0.147` act preload w/ `2.14e-16 Nm` leak |
| **adaptive** | `B31` | Zero-RPY 12D LIP Superposition & PE Gramian | `0` RPY/hack hits; exact LIP `2.220e-16 Nm`; `rank(H_fx)=12/12`, `lambda_min=1.043e-4` |
| **adaptive** | `B32` | Mode A: 3D $\mathfrak{so}(3)$ Demodulator & 12x12 Harmonic RLS | `0.0000 dB / 0.000°` demodulator error; Mode A multisine residual **`-63.6%`** (`0.0819->0.0298`), `cone=+3.64` |
| **adaptive** | `B33` | Mode B: Filtered-X 12x12 RLS, Cone & Helmet/Fatigue | `3.5 Hz` SPR sign restored (`-3.03e-3 -> +1.89e-3`); CBF `min_cone=+0.1831`; helmet+fatigue **`-35.2%`** RMS |
| **adaptive** | `B34` | Residual `< 5,000` $\Delta$-LIP & 17D Cortical/Nullspace | `0` RPY; `2.27e-4°` (`1.87e-3 Nm`) vs `< 5,000` baseline; `+50°` axial `-34.9%` (`41.7°` ceiling); `+2.0 cm` shift **`-39.6%`** |
