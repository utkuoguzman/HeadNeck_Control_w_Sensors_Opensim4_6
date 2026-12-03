# Future GPU Differentiable Simulator Blueprint

**Date:** 2026-12-01  
**Scope:** Architectural reference for migrating from CPU-bound OpenSim 4.6 CMA-ES optimization to a GPU-accelerated, end-to-end differentiable neuromechanical simulator covering:
1. 20-DOF / 96-muscle HYOID-96 cervical plant (`HYOID_HeadNeckNeural_Model_Kuo20DOF.osim`),
2. Extraocular reflexes (VOR / OKR / saccades),
3. Yaw3 3-DOF motion rig with soft compliant trunk–chair contact (`Yaw3_OpenSim_EFF`),
4. Individualized binaural spatial audio (ear scan -> HRTF + RIR -> cochlear Gammatone hair-cell afferents), and
5. Pure-ReLU E/I neural networks (`tau = 2.5 ms`) with explicit axonal conduction delays (`1–14.5 ms`).

---

## 1. Executive Summary & Strategic Decision

1. **Do NOT adopt DiffNeuSim (`neumovelab/diffneusim`) as a drop-in simulator.**  
   DiffNeuSim compiles fixed locomotion bodies (`M290/356/416`, `G290/356/416`) with `0` neck/head DOFs, omits its model code-generation tools, has no `.osim` importer, does not support geometric wrapping, Kuo bilinear ligaments, 6-DOF bushings, cross-bridge SRS/thixotropy, or prescribed trunk accelerations, and steps at `10 ms` (`5 × 2 ms`) control intervals.
2. **Do NOT attempt to port `opensim-core` / Simbody C++ internals to GPU.**  
   Simbody relies on single-world virtual-method dispatch (`Force::computeForce`, `MobilizedBody`), AoS `SimTK::State` cache stages, and has no batched GPU arrays or reverse-mode autograd. Modifying `opensim-core` for GPU execution would be a multi-year engine rewrite.
3. **Recommended Path (When We Reach Full Multimodal Scale):**  
   Build a **standalone, OpenSim-verified, GPU-differentiable PyTorch (+ `torch.compile` / CUDA Graphs, optional fused Triton/CUDA kernel) plant** parsed directly from our `.osim` files, following DiffNeuSim's exact numerical recipe, while keeping **OpenSim 4.6** as the final ground-truth validation oracle (*sim2sim transfer*).
4. **Timing — Defer Until Needed:**  
   Do **not** detour into building this GPU simulator right now. First complete and rigorously verify the Pure-ReLU E/I RNN (`tau = 2.5 ms`, inferred `A(q)`) milestone on OpenSim 4.6. Keep neural networks and sensory models cleanly decoupled in PyTorch (`sensory_tensors -> E/I RNN -> muscle_excitations`) so they drop straight into the GPU plant later without rewriting the brain.

---

## 2. DiffNeuSim Source-Code Audit

Audited repositories and references:
- Engine: `https://github.com/neumovelab/diffneusim` (Son & Song, 2026, [arXiv:2611.41579](https://arxiv.org/abs/2611.41579), `https://diffneusim.neumove.org/`)
- Experiments: `https://github.com/neumovelab/diffneusim-experiments`

### 2.1 Verified Numerical & Integration Blueprint

| Subsystem | DiffNeuSim Implementation | Exact Source Citation |
|---|---|---|
| **Skeletal integrator (muscle bodies)** | **Semi-implicit (semi-explicit / symplectic) Euler** (`Opt::kEuler = true`, `"integrator": "euler"`, `"eulerdamp": false`): explicit passive damping `-D * qvel`, primal Newton solve for contact/limit `qacc`, then `qvel1 = qvel + h * qacc`, `qpos1 = qpos + h * qvel1` (plus `quat_integrate` for root and ball joints). Default `DT = 0.002 s`, `NSUB = 5` (`10 ms` control step). | `diffneusim/core/soft/x14/law14.h` L413–446, `diffneusim/core/soft/gpu/l3.cuh` L755–802, `diffneusim/core/soft/gpu/kp14.cuh` L314–331 |
| **Skeletal integrator (Unitree G1 robot only)** | MuJoCo `implicitfast`: solves `(M + h * kd) qacc_imp = qfrc_smooth + qfrc_constraint`, then `qvel += h * qacc_imp`, `qpos += h * qvel`. | `diffneusim/core/soft/step.h` L5–11, `l3.cuh` |
| **Elastic-tendon Millard 2013 fiber ODE** | **Implicit Backward-Euler** on fiber length `l_ce`: `v0 = (l_ce - l_ce_prev) / (dt * v_max * l_opt)`, residual `R(l_ce) = f_T(l_T/l_s) - cos(phi) * [A * f_L * f_V + f_PE + beta * v0] = 0`, fixed `KFIB = 6` Newton iterations using baked quintic-Hermite splines. | `diffneusim/core/soft/muscle.h` L657–850, `diffneusim/engine/engine14.py` L18 |
| **Muscle fiber gradients** | Analytic **Implicit Function Theorem (IFT)** adjoint at the converged root `l_ce` (no unrolling of Newton iterations in autograd). | `diffneusim/core/soft/muscle.h` L601–612, `diffneusim/core/soft/gpu/k_mus.cuh`, `adj14_mus.cuh` |
| **Activation dynamics** | Explicit Euler step with asymmetric time constants `tau_act * (0.5 + 1.5*a)` and `tau_deact / (0.5 + 1.5*a)`, optional quintic `tausmooth` gate. | `diffneusim/core/soft/muscle.h` L187–198 |
| **Floating-point precision** | CUDA bindings compile both `float32` (`d32`) and `float64` (`d64`); Millard static reset equilibration uses `float64` because `float32` undamped Newton diverged on short trunk fibers. | `diffneusim/bindings/soft14_engine_ext.cu` L58–59, `diffneusim/engine/engine14.py` L204–213 |
| **BPTT / Policy Optimization** | Short-horizon analytic policy gradients (SHAC / SAPO) over a pre-allocated substep `Tape` (`horizon = 32–64` control steps; checkpointing refused / not built). Requires Linux/WSL2, NVIDIA GPU, CUDA 12.8, `torch==2.11.0+cu128`. | `diffneusim/api.py`, `diffneusim/engine/engine14.py` L345–349, `README.md` |

### 2.2 Hard Blockers for Drop-In Adoption on Our Project

| Requirement | DiffNeuSim Reality (Verified in Source) | Status |
|---|---|---|
| **Load custom `.osim` (HYOID-96)** | No `.osim` importer; generator scripts (`tools/`) are not shipped (`README.md`). Engine compiles static per-body CUDA headers (`body_<tag>.cuh`, `x14_soft_<tag>.cuh`) and binary `case.bin` tables (`d16_body.py`, `BODIES.toml`). None of the 8 shipped bodies (`M290/356/416`, `G290/356/416`) have any cervical/head DOFs (`0` neck bodies in `M416C-SRC`). | **Blocker** |
| **Geometric wrapping (`SCM_wrap`, eye wraps)** | `muscle.h` L24–25: *"via polylines only (today's engine has no wrapping), no compound joints."* Only single-DOF quartic moving via-points exist (`site_cdof_q`). | **Major gap** |
| **79 Kuo ligaments + 8 bushings + 20 limits** | `law14.h` L309–315 & `kp14.cuh` L314–324 hardcode passive forces to `-D * qvel`, 1-DOF `Spring14`, and hip `BallRom14`. No public `tau_ext` injection in `dn.step` / `dn.diff.step`. | **Blocker** |
| **Cross-bridge SRS / thixotropy** | Hardcoded Geyer 2010 or Millard 2013 in `muscle.h` / `k_mus.cuh` / `adj14_mus.cuh`; adding extra state requires modifying CUDA kernels, `tape.h`, and reverse adjoints. | **Gap** |
| **Prescribed base/trunk kinematics** | Root is hardcoded `Body 1 = kFree` under constant gravity only (`law14.h` L219, `l3.cuh` L781–788). No prescribed trunk base acceleration for Bode multisine or `2G/3G` sled. | **Blocker** |
| **`2.5 ms` E/I RNN & physiological sensors** | Default `10 ms` (`5 × 2 ms`) control step is 4× too coarse for `tau = 2.5 ms` E/I dynamics and `1 ms` axonal delay bins. Tendon force `F`, fiber velocity `v_ce`, and skull acceleration `a_skull` are not returned from `dn.diff.step`. | **Moderate gap** |

---

## 3. Why Not Modify `opensim-core` / Simbody for GPU

1. **Incompatible CPU Virtual/AoS Architecture:** Simbody (`~300k+` lines of C++17) dispatches forces and joints through virtual methods on single-world `SimTK::State` objects with stage-based heap caches; GPUs require flat, branch-minimal Structure-of-Arrays (SoA) tensors batched over `512–4,096` worlds.
2. **No Reverse-Mode Autograd:** Simbody provides no tape/adjoint differentiation through kinematics, wrapping, or implicit muscles (OpenSim Moco relies on CPU CasADi/finite differences).
3. **Field Consensus:** DiffNeuSim, MuJoCo MJX / MyoSuite, Brax, and Nimble all keep OpenSim as the offline ground-truth validation oracle and run clean standalone GPU physics kernels parsed from the XML/OSIM model parameters.

---

## 4. Audited Model Inventory (Why a Custom HYOID-96 GPU Plant Is ~10x Simpler)

Inspected directly from:
- [HYOID_HeadNeckNeural_Model_Kuo20DOF.osim](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF.osim)
- [build_yaw3_eff_opensim.py](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/3D_Models/Yaw3_OpenSim_EFF/build_yaw3_eff_opensim.py)
- [Yaw3_ElasticFoundation_Model.osim](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/3D_Models/Yaw3_OpenSim_EFF/Yaw3_ElasticFoundation_Model.osim)

### 4.1 HYOID-96 Head–Neck + Eyes Inventory
- **Bodies:** `18` total (`spine`, `rscapula`, `rclavicle`, `lscapula`, `lclavicle`, `ribcage`, `cerv7`..`cerv1`, `skull`, `jaw`, `r_eye`, `l_eye`, `hyoid`), with `7` `WeldJoint`s (`rscapulajnt`, `rclaviclejnt`, `lscapulajnt`, `lclaviclejnt`, `ribcagejnt`, `jawjnt`, `hyoid_jnt`) that fuse algebraically by combining mass/inertia tensors into parent bodies -> leaving only **8 serial neck/head links** (`cerv7` -> `skull`) + **2 eye bodies** on the prescribed 6-DOF `spine` base.
- **Joints & DOFs:**
  - `spine` (`6` prescribed/trunk DOFs: `gndpitch`, `gndroll`, `gndyaw`, `spine_tx`, `spine_ty`, `spine_tz`),
  - `C7_T1_jnt` through `C2_C3_jnt` (`6 × 3 = 18` rotational DOFs: Pitch/Roll/Yaw),
  - `C1_C2_jnt` (`1` DOF: `C1_C2_yaw`), `C0_C1_jnt` (`1` DOF: `C0_C1_pitch`) -> **20 pure rotational cervical DOFs**,
  - `Right_Eye_Joint` & `Left_Eye_Joint` (`2 × 3 = 6` eye rotational DOFs),
  - **0 nonlinear `SpatialTransform` splines**, **0 `ConstraintSet` constraints**, **0 ground contacts**.
- **Muscles (`Millard12EqMuscleWithAfferents`):** `108` total (`96` cervical + `12` extraocular), using **270 plain fixed `PathPoint`s** (`0` moving path points, `0` conditional path points).
- **Wrapping Surfaces (`5` total):**
  - Cervical neck: **only 1 `WrapCylinder` (`SCM_wrap`)** affecting **6 muscles** -> exact, closed-form differentiable analytic wrap (Garner & Pandy 2000).
  - Eyes: **4 `WrapEllipsoid`s** (`right_eye_wrap`, `left_eye_wrap`, `right_eye_wrap2`, `left_eye_wrap2`) affecting **12 eye muscles**.
- **Passive Tissues:**
  - `79` `DynamicLigamentForce`s (`160` fixed `PathPoint`s, **0 wraps**),
  - `8` `BushingForce`s,
  - `20` `CoordinateLimitForce`s,
  - `6` `SpringGeneralizedForce`s (plus `1` `PointActuator`, `1` `TorqueActuator`).

### 4.2 Yaw3 Motion Rig + Soft Trunk Contact Inventory
- **Rig Kinematics (`build_yaw3_eff_opensim.py`):**
  - 5 rig bodies (`yaw3_base`, `yaw3_turntable`, `yaw3_pitch`, `yaw3_roll`, `yaw3_backrest`) welded to ground at `OFF_BASE = (0, 0, 0)`,
  - Prescribed/actuated 3-DOF chair joints: `jnt_yaw3_yaw` (`OFF_YAW = (0, 0.0712, 0)`), `jnt_yaw3_pitch` (`OFF_PITCH = (0, 0.7588, 0)`, `[-15°, +55°]`), `jnt_yaw3_roll` (`OFF_ROLL = (0, 0, 0)`, `[-21°, +21°]`), plus locked `jnt_yaw3_seat` (`OFF_SEAT = (-0.1458, -0.2211, 0)`).
- **Compliant `ElasticFoundationForce` (EFF) Chair Contact:**
  - 2 rigid watertight meshes: `Geometry/yaw3_seatpan_contact.obj` (on `yaw3_roll`) and `Geometry/yaw3_backrest_contact.obj` (on `yaw3_backrest`),
  - 10 trunk `ContactSphere`s: 4 on `pelvis` paired with `EFF_SeatPan` (`sph_ischial_l/r`, `sph_hip_lat_l/r`); 2 on `pelvis` (`sph_sacrum_l/r`) + 4 on `torso`/`thorax` (`sph_lumbar_l/r`, `sph_scapula_l/r`) paired with `EFF_Backrest`,
  - Parameters: `stiffness = 1.5e6`, `dissipation = 2.0`, `mu_s = 0.75`, `mu_d = 0.65`, `transition_velocity = 0.1`.

Because DiffNeuSim devotes ~70% of its CUDA complexity to hard LCP multi-contact and nonlinear moving via-point codegen, whereas our model has **0 hard LCP contacts**, **0 constraints**, **100% fixed path points**, and **20–26 purely rotational DOFs + soft SDF penalty contact**, a custom GPU simulator for our exact system is dramatically smaller and cleaner.

---

## 5. Target GPU-Differentiable Multimodal Architecture

Build order: **Phase 1** in pure vectorized PyTorch (`torch.compile` + CUDA Graphs, ~700–1,000 lines, parsed directly from `.osim`); **Phase 2** (only if profiling shows Python dispatch overhead at `dt = 1 ms`) fuses the `20–26` DOF rigid-body + muscle step into a single Triton/CUDA kernel.

### 5.1 Core Smooth Multibody & Muscle Step (`dt = 1.0 ms`)
- **Kinematics & Rigid-Body Dynamics:**
  - Batched FK (`[B, n_bodies, ...]`), Composite Rigid Body Algorithm (CRBA) for `M(q)` (`[B, Nv, Nv]`, `Nv = 20` neck or `26–32` w/ eyes & floating trunk), and RNEA `C(q, v) + g` with explicit **prescribed base/chair spatial velocity and acceleration injection** `(p_base, R_base, v_base, a_base)` at the root.
  - Batched dense Cholesky (`torch.linalg.cholesky` over `B = 512–4,096` worlds).
  - **Integrator:** **Semi-implicit (symplectic) Euler** at `dt = 1 ms` (`v_{t+1} = v_t + h * qdd`, `q_{t+1} = q_t + h * v_{t+1}`). Include MuJoCo/DiffNeuSim's **1-line `implicitfast` diagonal damping** `(M + h * D_diag)` or `0.25–0.5 ms` internal substepping if stiff cervical bushings, eye dynamics, or `1.5e6` EFF chair contact threaten `1 ms` explicit stability.
- **Elastic-Tendon Millard + SRS Muscles (`108` muscles):**
  - Exact fixed-point polyline kinematics + analytic `SCM_wrap` cylinder geodesic length `l_mtu(q)` and exact moment arms `r(q) = ∂l_mtu/∂q`.
  - **Custom `torch.autograd.Function` (~50 lines):** forward runs 6 Backward-Euler Newton iterations for `l_ce` (matching DiffNeuSim `muscle.h`), backward computes exact gradients in **1 step via IFT** (`∂l_ce/∂θ = -(∂R/∂θ) / (∂R/∂l_ce)`). Optionally keep `float64` for static reset equilibration and parity checks.
  - Supports custom cross-bridge **SRS stiffness & thixotropy** states cleanly as PyTorch muscle state tensors.
- **Passive Forces:**
  - Exact vectorized PyTorch evaluation of all `79` Kuo bilinear rate-dependent `DynamicLigamentForce`s, `8` `BushingForce`s, `20` `CoordinateLimitForce`s, and `6` `SpringGeneralizedForce`s.

### 5.2 Future Subsystem Extensions

1. **Extraocular Reflexes (`+6` DOFs, `+12` muscles):**
   - Add `Right_Eye_Joint`, `Left_Eye_Joint`, and the `12` extraocular Millard muscles (`108` total).
   - Handle the `4` `WrapEllipsoid` eye wraps via closed-form spherical geodesic (where radii are equal) or tiny differentiable Newton+IFT / pre-fitted 3-DOF eye spline matching OpenSim to `< 1e-5`.
   - Use `0.25–0.5 ms` substeps for low-inertia ocular dynamics if needed; compute retinal slip / gaze error differentiably from skull + eye world orientation.

2. **Yaw3 Motion Rig + Soft Trunk–Chair Contact (`Yaw3_OpenSim_EFF`):**
   - Precompute 3D **Signed Distance Fields (SDFs)** (`phi(x, y, z)`, plus gradients/normals) for the two rigid meshes `yaw3_seatpan_contact.obj` (in `yaw3_roll` local frame) and `yaw3_backrest_contact.obj` (in `yaw3_backrest` local frame) once offline.
   - At runtime, transform the `10` trunk/pelvis `ContactSphere` centers into chair-local coordinates and query SDF penetration `d` and outward normal `n` via **`torch.nn.functional.grid_sample`** across all `B` worlds in parallel (zero LCP active-set solver, smooth `C^1` gradients!).
   - Evaluate compliant Hunt–Crossley / EFF normal force + smooth `tanh`/Stribeck friction (`stiffness=1.5e6`, `dissipation=2.0`, `mu_s=0.75`, `mu_d=0.65`, `v_trans=0.1`), and apply torques via sphere point Jacobians `J_p^T F`.

3. **Individualized Binaural Spatial Audio (`Ear Scan -> HRTF + RIR -> Gammatone`):**
   - **Offline stage (once per scanned subject & room):** Subject 3D ear/head mesh -> acoustic BEM/FEM (e.g., Mesh2HRTF / COMSOL) -> export head-centered **HRIR/BRIR** tensor `h_L(az, el, t), h_R(az, el, t)` and room impulse response (RIR). *(3D acoustic PDEs do not run inside the motor loop.)*
   - **Online stage (inside GPU motor loop, end-to-end differentiable):**
     1. Compute exact sound-source azimuth/elevation `(az, el)` in `skull` local frame (differentiable w.r.t. neck pose `q`).
     2. Interpolate subject HRIR (`F.grid_sample` / spherical harmonics) and convolve (`torch.fft` / `conv1d`) with source audio & RIR to produce left/right ear-canal waveforms.
     3. Run GPU cochlear **Gammatone filterbank** (parallel FIR/IIR bank) + inner hair-cell half-wave rectification, compression, and adaptation -> auditory afferent rates (ITD/ILD/spectral cues) fed into the brainstem/cortical E/I neural networks.

### 5.3 Physiological Sensors, Delays & Pure-ReLU E/I RNN Training
- **Exact Sensor Access:** Skull linear acceleration `a_skull` & angular velocity `omega_skull` (6 semicircular canals + 3D macular otoliths), fiber `(l_ce, v_ce)` (Mileusnic Ia/II muscle spindles with `alpha-gamma` drive), tendon force `F` (Lin–Crago GTO Ib), and ligament strain/force (articular mechanoreceptors) are native PyTorch tensors with zero extra export cost.
- **Explicit Conduction Delays:** Fixed `1 ms` ring buffers (`[B, delay_bins, N_chan]`) preserve `1.0–14.5 ms` tract delays and `10 / 15 / 40 ms` reflex loops cleanly through BPTT.
- **BPTT Training Strategy (SHAC / SAPO Style):** Train `tau = 2.5 ms` Pure-ReLU E/I RNNs using **truncated BPTT windows (`0.25–1.0 s`, i.e., `250–1,000` × `1 ms` steps)** over randomized multi-axis trunk/Yaw3 perturbations + posture holds + audio-vestibular-visual targets (avoiding unrolling full `15.8 s` = `15,800`-step Bode sweeps directly inside one gradient tape). Evaluate full `15.8 s` Bode FRFs (`APEO` up to `7.93 Hz`, `LatEC` up to `4.0 Hz`, `YawMA` up to `4.05 Hz`) and `2G/3G` Zheng sled impulses (`0.7 s`) after training.

---

## 6. Mandatory 3-Gate Verification Protocol Against OpenSim 4.6

No GPU simulator result is publishable without passing all three OpenSim 4.6 parity gates:

1. **Gate 1 — Instantaneous State-Space Parity (`float64`):**  
   Across `1,000` randomized `(q, v, l_ce, a, trunk_accel)` states, verify `M(q)`, `C(q, v) + g`, all `l_mtu` & moment arms (explicitly testing `SCM_wrap` and eye wraps), all `79` ligament forces, `8` bushings, `20` limits, EFF chair contact forces, and resulting `qdd` match OpenSim 4.6 to **`< 1e-6` relative error**.
2. **Gate 2 — Dynamic Trajectory & FRF Parity (`dt = 1 ms`):**  
   Replay identical open-loop and closed-loop muscle excitations through both GPU (`float32` and `float64`) and OpenSim 4.6 (`SimTK::RungeKuttaMerson` / semi-explicit) on `2G/3G` Zheng sled (`0.7 s`), `15.8 s` Happee 3-axis Bode FRF, and Yaw3 chair motions; verify kinematic/moment/FRF agreement.
3. **Gate 3 — Sim2Sim Transfer:**  
   Freeze the weights of GPU-BPTT-trained Pure-ReLU E/I neural networks and run **all final thesis evaluation metrics inside OpenSim 4.6** (`HYOID-96` + `Yaw3_ElasticFoundation_Model.osim`).

---

## 7. Key Pitfalls & Current Design Discipline

- **Pitfalls to Watch When Implementing Later:**
  - *Stiffness / time-step stability:* `1.5e6` EFF chair contact and steep cervical bushings/coordinate limits can go unstable at `dt = 1 ms` under purely explicit damping; use `implicitfast` diagonal damping or `0.25–0.5 ms` substeps.
  - *BPTT memory & gradient pathologies:* Truncate gradient windows to `0.25–1.0 s`; smooth hard kinks carefully only if gradient variance spikes, while preserving exact piecewise behavior in OpenSim validation.
  - *Fiber Newton convergence in `float32`:* Mirror DiffNeuSim's practice of running static equilibration (`reset`) in `float64` (and verify trajectory `float32` vs `float64` drift at `7.93 Hz`).
  - *Hardware:* Requires an NVIDIA GPU (local or TRUBA CUDA/GPU nodes) for training.
- **Design Discipline Right Now (Zero-Cost Future-Proofing):**  
  Keep all PyTorch neural networks (`E/I RNN`, inferred `A(q)`, vestibular/spindle/GTO sensory models) **strictly decoupled** from OpenSim C++ objects behind clean tensor interfaces (`sensory_state -> neural_controller -> excitations`). That way, when we later add extraocular reflexes, Yaw3 soft contact, and binaural Gammatone audition, we only swap in the GPU plant underneath the existing neural code.
