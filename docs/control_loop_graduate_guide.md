# Coordinate-Free Head-Neck Neuromuscular Control Architecture: A Graduate-Level Guide

> **Canonical Implementation:** [HeadNeckNeuralController.h](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.h) and [HeadNeckNeuralController.cpp](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp)  
> **Target Audience:** Graduate students and researchers in mechanical/biomedical engineering, robotics, or computational neuroscience who are comfortable with undergraduate dynamics, linear algebra, ODEs, and classical PID/Laplace control, and want an intuitive yet mathematically explicit walkthrough of the Lie-group mechanics, nonlinear observers, tensor reflex laws, and convex optimization inside this controller.

---

## 1. Big Picture: Aims, Plant Challenges, and Control Philosophy

### 1.1 What Plant Are We Controlling?

The human cervical spine is an **under-stabilized, heavily over-actuated, nonlinear, multi-joint inverted pendulum** driven by unidirectional, time-delayed biological actuators:

- **Kinematic Topologies (`d` generalized coordinates):**
  - *6-DOF Coupled Model* (`HYOID_HeadNeckNeural_Model_KuoLigaments.osim`): `6` effective upper/lower cervical pitch, roll, and yaw coordinates coupled across C0–T1 (`d = 6`), driven by `72` Hill-type muscles.
  - *20-DOF Uncoupled Model* (`HYOID_HeadNeckNeural_Model_Kuo20DOF.osim`): `20` independent intervertebral rotational DOFs across C0–T1 (`d = 20`), driven by `96` Hill-type muscles (`72` HYOID + `24` deep multifidus muscles with short-range stiffness), stabilized passively by `79` `DynamicLigamentForce` elements (`67` ligaments + `12` `AF_` intervertebral disc fibers), `8` missing-axis viscous bushings, and `20` facet `CoordinateLimitForce` stops.
- **Actuator Nonlinearities (`M` muscles):** Skeletal muscles can **only pull** (motor excitation $u_m \in [0, 1]$), exhibit asymmetric first-order activation/deactivation lag ($\tau_{\text{act}} \approx 10\text{ ms}$, $\tau_{\text{deact}} \approx 25\text{ ms}$), force–length and force–velocity dependence, and non-zero static resting tone $u_{0,m}$ required simply to hold the head upright against gravity.
- **Noisy, Delayed Biological Sensors:** The controller never reads ground-truth generalized coordinates $q, \dot{q}$ inside its feedback laws. Instead, it reconstructs head and neck motion from realistic semicircular canal filters, otolith specific-force afferents, Mileusnic muscle spindles (`primary_Ia` and `secondary_II`), Golgi Tendon Organs (`Ib`), and articular ligament mechanoreceptors separated by `1.0–15.0 ms` axonal transmission delays.

### 1.2 The Five Simultaneous Control Aims

With **all `19` physiological subsystems simultaneously active (`ON`)** and zero task-specific mode hacks, a single unified controller must satisfy five competing requirements:

1. **Human `1g` 3-Axis Reflex Stabilization (Bode Fidelity):** Match human experimental head-in-space frequency response (gain & phase) across fore-aft trunk translation (`APEO`, Pitch), lateral translation (`LatEC`, Roll), and axial trunk rotation (`YawMA`, Yaw) without cross-axis leakage.
2. **Large-Angle Voluntary 3D Attitude Tracking:** Smoothly execute large voluntary head turns up to `+50°/-45°` Pitch, `±35°` Roll, and `±50°` Yaw without vestibular or spinal reflexes resisting intended movement.
3. **Nullspace Horizontal C1 Translation:** Perform anterior protraction (`+2.0 cm`), posterior retraction (`-1.5 cm`), and lateral C1 glide (`±0.6 cm`) using internal cervical S-bending in the kinematic nullspace while keeping skull attitude level.
4. **High-G Impact Protection (`2g`/`3g` Frontal Sled) & Urgency Modulation:** Survive whiplash frontal accelerations smoothly via sensory reweighting (`w_oto_rw`, `g_highg`) while scaling neck stiffness and flexion reduction monotonically with a scalar alertness dial `urgency` $\in [-1, 1]$ (with strictly **zero** cortical voluntary torque when `urgency <= 0`).
5. **Intersegmental Anti-Buckling & `Zero-RPY` Topological Portability:** Prevent `20-DOF` S-curve intervertebral folding while remaining completely **coordinate-free**—no `pitch`, `yaw`, or `roll` coordinate names appear anywhere in the controller's XML properties, state variables, or C++ equations, allowing the exact same compiled binary to govern `d = 6`, `d = 20`, or arbitrary cervical topologies.

### 1.3 Why Classical Euler-Angle PID Fails Here

| Classical Control Assumption | Why It Fails on a 20-DOF Musculoskeletal Neck | How This Controller Solves It |
| :--- | :--- | :--- |
| Independent `pitch/roll/yaw` PID loops | Gimbal lock, non-commutative 3D rotations, and strong anatomical muscle cross-coupling (e.g., sternocleidomastoid pulls Pitch, Roll, and Yaw together). | Geodesic attitude errors on $SO(3)$ / $\mathfrak{so}(3)$ and covariant `(0,2)` physical plant tensors $\{I_3, K_{g,3}, K_{\text{disc},3}, G_{\mu,3}\}$. |
| Hand-tuned joint gains | Gains break completely when moving from `d = 6` (`72` muscles) to `d = 20` (`96` muscles) or altering disc/ligament properties. | Automatic pullback/pushforward tensor measurement at startup; gains act as coordinate-free multiples of physical inertia, gravity, disc, and muscle tensors. |
| Linear torque splitting | Muscles cannot push ($u \ge 0$), saturate at $u = 1$, and have configuration-dependent moment arms. | Exact `d`-DOF bounded quadratic program (QP) solved in $\mathbb{R}^d$ dual space via semismooth Newton + stack Cholesky. |
| Fixed-gain reflexes | Vestibular and spindle reflexes treat voluntary head turns as disturbances and fight the cortex. | Cerebellar vestibular efference cancellation + two-stage $\alpha$–$\gamma$ fusimotor spindle cancellation + Sherrington reciprocal inhibition. |
| Ignored `15–30 ms` neural delays | Uncompensated transport lag adds huge phase lag at `4–8 Hz`, causing oscillation. | Causal biproper first-order synaptic lead compensators on inter-block axonal pathways. |
| Unregulated `d - 3` internal DOFs (`17` redundant DOFs) | The cervical chain folds into an S-curve ("snaking") even when skull orientation looks stabilized. | Minimum-energy compliant chain mode $P_{\text{comp}}$ + nullspace curvature anti-buckling & voluntary S-bend inverse kinematics. |

### 1.4 Closed-Loop Signal Architecture

```mermaid
flowchart TD
    Plant["OpenSim/Simbody Plant: d-DOF Spine (6 or 20), M Muscles (72 or 96), Ligaments & Discs"]

    subgraph SENS["Peripheral Sensors & Observers (Blocks 2 to 4)"]
        SCC["6 Semicircular Canals: Regular + Irregular + Luenberger"]
        OTO["3D Otolith Maculae: Regular + Irregular + Luenberger"]
        SPINDLE["Muscle Spindles (Ia, II): Parallel Reference Cancel + d-DOF Decoder"]
        TIERB_S["Golgi Tendon Organs (Ib), Renshaw Cells, Articular Ligaments"]
        MAHONY["Cerebellar SE2(3) Mahony Observer: q_obs, v_obs, p_obs, vs_omega"]
    end

    subgraph HIGH["Cortical & Brainstem Control (Blocks 1, 5, 6)"]
        PLAN["Block 1: Urgency Dial & 3rd-Order SE(3) Trajectory Planner"]
        CORTEX["Block 5: Cortical SE(3) Impedance + Nullspace Shift & ROM IK"]
        VCR["Block 6: Brainstem VCR Covariant Tensor Pencils + High-G Reweighting"]
    end

    subgraph SPINAL["Spinal Integration & Muscle Allocation (Blocks 7 to 10)"]
        CCR["Block 7: Spinal CCR Task Wrench + Balanced Ia/Synergy Fiber Drive"]
        NULL["Block 8: 20-DOF Pi_perp Orthogonal Hold + Nullspace Anti-Buckling"]
        QP["Block 9: d-DOF Semismooth-Newton Bounded QP + Priority-4 Co-Contraction"]
        POOL["Block 10: Tier-B Pool Sum + Proper Lead Compensators + 2.5 ms Ventral Delays"]
        FUSI["Block 10b: Two-Stage Analytical Fusimotor (gamma_dyn, gamma_stat)"]
    end

    Plant -->|"omega_skull_H"| SCC
    Plant -->|"a_skull_W, R_HW"| OTO
    Plant -->|"Ia, II, activation, fiber length"| SPINDLE
    Plant -->|"Ib, lig strain & rate"| TIERB_S

    SCC -->|"Branch 2B (3.0 ms)"| MAHONY
    OTO -->|"Branch 2B (3.0 ms)"| MAHONY
    SPINDLE -->|"Branch 3B (3.0 ms) cuneate_rot"| MAHONY

    PLAN -->|"traj_xi, traj_om, traj_al, traj_p"| CORTEX
    PLAN -->|"Branches 1A/1B (9-10 ms)"| VCR
    MAHONY -->|"Branch 4B (13.0 ms)"| CORTEX
    SPINDLE -->|"Branch 4B (13.0 ms) cuneate_shift"| CORTEX
    MAHONY -->|"Branch 4A (1.5 ms) efference"| VCR
    SCC -->|"Branch 2A (2.0 ms) irregular"| VCR
    OTO -->|"Branch 2A (2.0 ms) irregular"| VCR

    CORTEX -->|"Branch 1C (14.5 ms) vol_tau + vol_null"| NULL
    VCR -->|"MVST Path 5 (2.5 ms) vcr_tau"| NULL
    SPINDLE -->|"est_neck_q, est_neck_qd, cuneate_q"| CCR
    SPINDLE -->|"est_neck_q, est_neck_qd, cuneate_q"| NULL
    CCR -->|"tau_ccr_3"| NULL
    NULL -->|"target_torque_qp in R^d"| QP

    QP -->|"alpha_exc in R^M"| POOL
    CCR -->|"spinal_ccr_drive in R^M"| POOL
    TIERB_S -->|"u_ib, u_ren, u_lig"| POOL
    POOL -->|"Branch 7A (2.5 ms) motor excitations"| Plant
    QP -->|"planned voluntary alpha"| FUSI
    FUSI -->|"Branch 7B (2.5 ms) gamma_dyn/stat"| Plant
```

---

## 2. Mathematical Prerequisites & Graduate Course Roadmap

If you know undergraduate dynamics, linear algebra, and Laplace-domain feedback control, this table translates every advanced mathematical tool in [HeadNeckNeuralController.cpp](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp) and points to the graduate courses that teach them formally:

| Mathematical Tool in Code | Intuitive Physical Meaning | Graduate Course(s) | Standard Reference |
| :--- | :--- | :--- | :--- |
| **Lie Group $SO(3)$, Lie Algebra $\mathfrak{so}(3)$, `expSO3` / `logSO3`** | Represents 3D head attitude without Euler angles or gimbal lock. `logSO3(R)` maps a rotation matrix to an axis–angle rotation vector $\xi = \theta\hat{n} \in \mathbb{R}^3$; `expSO3(xi)` reconstructs $R$ via Rodrigues' formula. | *Modern Robotics* / *Geometric Control* | Lynch & Park, *Modern Robotics* (Ch. 3); Murray, Li & Sastry (Ch. 2) |
| **Covariant `(0,2)` Tensors & Pullback/Pushforward ($P^T T P$)** | Energy, inertia, and stiffness matrices transform via congruence $T_{\text{new}} = J^T T_{\text{old}} J$ so quadratic energy $\frac{1}{2}v^T T v$ is invariant to how joints are parametrized. | *Geometric Mechanics* / *Analytical Dynamics* | Bullo & Lewis, *Geometric Control of Mechanical Systems* (Ch. 4) |
| **Spectral Co-Diagonalization & PSD Cone Projection** | Builds one canonical orthonormal 3D triad $\{e_1,e_2,e_3\}$ (vertical anchored to gravity, horizontal diagonalizing muscle capacity) where tensors commute ($AB=BA$), then clips eigenvalues $\ge 0$ (`projectSymmetric3x3PSD`). | *Numerical Linear Algebra* / *Matrix Analysis* | Trefethen & Bau; Horn & Johnson, *Matrix Analysis* |
| **Operational-Space Nullspace Projection ($\Pi_{\text{null}}, N_1^T$)** | Splits $d$ joint DOFs into `3` skull-attitude directions (Priority 1) and `d - 3` internal S-bending directions (Priority 2/3) whose motion or torque leaves skull attitude undisturbed. | *Advanced Robot Control* / *Operational Space Control* | Khatib (1987); Siciliano et al., *Robotics* (Ch. 3 & 8) |
| **Luenberger & Nonlinear Mahony Observers on $SO(3) \times \mathbb{R}^6$** | Fuses fast, noisy/band-limited sensors (semicircular canals) with slow, drift-free sensors (gravity + neck proprioception) directly on unit quaternions. | *Linear Systems Theory* + *Nonlinear Estimation* | Chen, *Linear System Theory*; Mahony, Hamel & Pflimlin (2008), *IEEE TAC* |
| **Matrix Square Root (Denman–Beavers Iteration)** | Extends scalar critical damping $d = 2\zeta\sqrt{mk}$ to coupled 3×3 tensors: $D = 2\zeta I_3 (I_3^{-1} K)^{1/2}$. | *MIMO Linear Control* + *Functions of Matrices* | Higham, *Functions of Matrices* (Ch. 6); Skogestad & Postlethwaite |
| **Biproper Synaptic Lead Compensator** | Ideal derivative $1 + \tau_d s$ amplifies noise infinitely; $\frac{1 + (\tau_d + \tau_p)s}{1 + \tau_p s}$ cancels axonal delay phase lag safely inside the passband. | *Classical & Time-Delay Control* | Franklin, Powell & Emami-Naeini (Ch. 6) |
| **Fenchel-Dual Semismooth-Newton QP & Dykstra Projections** | Computes minimum-effort muscle excitations $u \in [u_{\min}, 1]^M$ for torque target $\tau^* \in \mathbb{R}^d$ by solving a convex dual problem in tiny dimension $d \ll M$ using stack Cholesky. | *Convex Optimization* / *Numerical Optimization* | Boyd & Vandenberghe (Ch. 5 & 10); Nocedal & Wright |
| **Hill-Type Muscles & Mileusnic Spindles** | Biophysical ODEs mapping neural excitation and fiber stretch/velocity into tendon force and primary/secondary afferent spike rates. | *Neuromechanics* / *Biomechanics of Movement* | Zajac (1989); Millard et al. (2013); Mileusnic et al. (2006) |

---

## 3. Initialization Block (`initializeGeometryAndBaseline`): Intrinsic Geometry & Physical Tensors

Executed once at $t = 0$ ([lines 763–1700](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L763-L1700)), this stage probes the OpenSim model around its neutral pose $q_0$ so that **every gain scales automatically** with model mass, moment arms, and ligament stiffness.

- **Inputs:** OpenSim `Model` (`CoordinateSet`, `BodySet`, `ForceSet`, `MuscleSet`, `ConstraintSet`) and neutral resting `SimTK::State`.
- **Outputs:**
  - `neck_coords` ($d$), `neck_q0`, ROM bounds `[neck_qmin, neck_qmax]`, joint elevation `neck_dipole_sign[k]` $\in \{+1, -1\}$.
  - `active_muscle_indices` ($M$), `moment_arm_q0` ($J_0 \in \mathbb{R}^{d \times M}$), plus 1st/2nd-order Taylor tables (`flat_ma_d1`, `flat_ma_d2`, finite step `h_jac = 0.05 rad`).
  - Kinematic Jacobians (`h_kin = 2e-3 rad`): skull angular $J_{\omega, d} \in \mathbb{R}^{3 \times d}$, skull-base/C1 linear $J_{c1, d} \in \mathbb{R}^{3 \times d}$, skull-COM linear $J_{\text{com}, d} \in \mathbb{R}^{3 \times d}$.
  - Pullback `d × d` tensors $\{M_d, K_{g,d}, K_{\text{disc},d}, D_{\text{disc},d}, G_{\mu,d}\}$ and pushforward `3 × 3` tensors $\{I_3, K_{g,3}, K_{\text{disc},3}, G_{\mu,3}, G_{\mu,\text{off}}, G_{\mu,\text{schur}}\}$.
  - Decoder $D_d \in \mathbb{R}^{d \times M}$, synergy basis $V_{\text{syn}} \in \mathbb{R}^{M \times r}$, and hemispheric balance weights $w_{\text{hemi}} \in \mathbb{R}^M$.

### How It Works Step by Step

1. **Coordinate-Free Manifold & Muscle Discovery ([lines 870–953](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L870-L953)):** Each unconstrained coordinate is perturbed by `1e-4 rad`. Coordinates that move `spine` (trunk) are platform/base DOFs and excluded; coordinates that move `skull` relative to `spine` form the $d$-DOF neck manifold `neck_coords`. Muscles with $\sum_k |r_{k,m}| > 10^{-6}$ form the $M$ active neck actuators.
2. **Pullback `d × d` Physical Tensors ([lines 1405–1468](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L1405-L1468)):**
   $$M_{d,ij} = \sum_b \left( m_b v_{i,b}^T v_{j,b} + \omega_{i,b}^T I_b \omega_{j,b} \right), \qquad K_{g,d} = -\frac{\partial^2 V_g}{\partial q^2}, \qquad G_{\mu,d} = J_0 \operatorname{diag}(F_{\max}) J_0^T$$
   If rotational bushings are present on every DOF (`all_dofs_have_bushing_stiffness == true`, 6-DOF model), $K_{\text{disc},d}$ is pulled back from bushings; otherwise (20-DOF ligament/disc model), toe-region ligament stiffness $\sum k_{\text{fib}} r_d^2$ is assembled and clamped per diagonal to $[9.5, 14.0]\text{ Nm/rad}$.
3. **Compliant Chain Mode $P_{\text{comp},d}$ ([lines 1484–1506](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L1484-L1506)):**
   Minimizing elastic strain energy $\frac{1}{2} \delta q^T W_{\text{chain}} \delta q$ under $W_{\text{chain}} = K_{\text{disc},d} + \varepsilon_{\text{musc}} G_{\mu,d}$ subject to $J_{\omega,d}\delta q = \delta\xi$ yields the unique compliant lift:
   $$P_{\text{comp}, d} = W_{\text{chain}}^{-1} J_{\omega,d}^T \left(J_{\omega,d} W_{\text{chain}}^{-1} J_{\omega,d}^T\right)^{-1}, \qquad J_{\omega,d} P_{\text{comp},d} = I_3$$
   Every $d \times d$ tensor pushes forward to $\mathfrak{so}(3)^*$ via $T_3^{\text{raw}} = P_{\text{comp},d}^T T_d P_{\text{comp},d}$.
   *Measured 20-DOF 96-muscle tensor diagonals:*
   $$I_3 = [0.1152,\, 0.0183,\, 0.0895]\text{ kg}\cdot\text{m}^2, \quad K_{\text{disc},3} = [1.873,\, 0.447,\, 1.193]\text{ Nm/rad}$$
   $$K_{g,3} = [5.952,\, 0.000,\, 4.305]\text{ Nm/rad}, \quad G_{\mu,3} = [3.632,\, 0.948,\, 2.242]\text{ Nm}$$
   Notice $K_{g,3}(1,1) \equiv 0$: gravity exerts zero destabilizing torque around the vertical Yaw axis!
4. **Canonical Spectral Co-Diagonalization & Directed Oblique Coupling ([lines 1545–1601](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L1545-L1601)):**
   Gravity defines $e_3 = u_g = -R_{A0}^T g / \|g\|$ and the horizontal plane $\Pi_H = I_3 - e_3 e_3^T$. Diagonalizing the 2×2 horizontal block of $G_{\mu,3}^{\text{raw}}$ yields $\{e_1, e_2\}$, giving three rank-1 projectors $P_k = e_k e_k^T$. Projecting $\{I_3, K_{\text{disc},3}, G_{\mu,3}, K_{g,3}\}$ onto $\operatorname{span}\{P_1, P_2, P_3\}$ makes all four 3×3 tensors **commute exactly** ($T_a T_b = T_b T_a$) with zero cross-plane leakage when solving covariant pencils. Oblique horizontal-to-yaw coupling is captured in:
   $$G_{\parallel H} = P_3 G_{\mu,3}^{\text{raw}} \Pi_H, \qquad G_{\mu,\text{off}} = \begin{cases} G_{\parallel H} & d > 6 \\ G_{\mu,3}^{\text{raw}} - G_{\mu,3} & d \le 6 \end{cases}, \qquad G_{\mu,\text{schur}} = \frac{1}{e_3^T G_{\mu,3}^{\text{raw}} e_3} G_{\parallel H}^T G_{\parallel H}$$
   Using one-way $G_{\parallel H}$ on `d > 6` lets `kappa_obliq_ccr` cancel Roll$\to$Yaw cross-coupling during `LatEC` with strictly zero Yaw$\to$Pitch leakage during `YawMA`.
5. **Hemispheric Balance, Kinematic Decoder, & Fiber Synergies ([lines 1661–1741](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L1661-L1741)):**
   - *Hemispheric weights $w_{\text{hemi}}[m] \in [0.15, 2.50]$:* Posterior extensors carry much larger $F_{\max}$ than anterior flexors; weighting each muscle's spinal Ia gain by $2c_{\text{neg}} / (c_{\text{pos}} + c_{\text{neg}})$ along its $W_{\text{chain}}^{-1}$ moment-arm ray prevents zero-mean vibration from rectifying into backward extension drift.
   - *Kinematic decoder:* $D_d = -(J_l J_l^T + \varepsilon_{\text{tik}} I_d)^{-1} J_l \in \mathbb{R}^{d \times M}$ (refreshed every `20 ms`).
   - *Orthonormal synergy basis:* $V_{\text{syn}} \in \mathbb{R}^{M \times r}$ via Modified Gram–Schmidt on $F_{\max}^{1/2} J_l^T$, defining $P_{\text{syn}} = V_{\text{syn}} V_{\text{syn}}^T$.

---

## 4. Explicit Block-by-Block Runtime Control Loop

At every ODE step, Simbody invokes `computeControls` (`Stage::Velocity`, solving controls and pushing a `HistoryRecord` snapshot) and then `computeStateVariableDerivatives` (`Stage::Dynamics`, advancing continuous filter/observer states).

### Block 1: Unified Urgency Dial & `SE(3)` 3rd-Order Trajectory Planner
*Source:* [lines 84–107](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L84-L107), [lines 2261–2299](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2261-L2299).

- **Inputs:** `urgency` $u \in [-1, 1]$, `desired_rotation_vec` $\xi_d \in \mathfrak{so}(3)$ (or `desired_gaze_dir` on $S^2$ when `enable_gaze_ray_priority = true`), `desired_translation_vec` $p_d \in \mathbb{R}^3$.
- **States (18):** `traj_rot_{x,y,z}`, `traj_vel_{x,y,z}`, `traj_acc_{x,y,z}`, `traj_pos_{x,y,z}`, `traj_tvel_{x,y,z}`, `traj_tacc_{x,y,z}`.
- **Outputs:** Jerk-limited trajectories $(\xi_{\text{tr}}, \omega_{\text{tr}}, \alpha_{\text{tr}})$ and $(p_{\text{tr}}, v_{\text{tr}}, a_{\text{tr}})$; engagement gates $(e_{\text{eng}}, s_{\text{supra}}, s_{\text{spinal}})$.
- **Equations:**
  $$e_{\text{eng}}(u) = \begin{cases} 0 & u \le 0 \\ \frac{\tanh(u / 0.15)}{\tanh(1 / 0.15)} & u > 0 \end{cases}, \qquad s_{\text{supra}}(u) = \begin{cases} 1 & u \ge 0 \\ (1+u)^2 & u < 0 \end{cases}, \qquad s_{\text{spinal}}(u) = \begin{cases} 1 & u \ge 0 \\ 1+u & u < 0 \end{cases}$$
  $$\tau_3 = 0.7535 \frac{\tau_0}{1 + 1.80 \operatorname{clamp}(u, 0, 1)}, \qquad \omega_3 = \frac{1}{\tau_3}, \qquad \dddot{\xi}_{\text{tr}} + 3\omega_3\ddot{\xi}_{\text{tr}} + 3\omega_3^2\dot{\xi}_{\text{tr}} + \omega_3^3\xi_{\text{tr}} = \omega_3^3 \xi_d$$
- **Why this method & parameters:**
  - *Single urgency dial:* `u = -1` models deep anesthesia (`0` reflexes), `u in (-1, 0)` models drowsy relaxation (supraspinal loops drop faster than spinal loops), `u = 0` enforces strictly `e_eng == 0` (so voluntary cortex never contaminates `1g` Bode or relaxed sled baselines), and `u > 0` scales voluntary rigor and reaction speed (`1 + 1.80 u`).
  - *Triple-pole filter (`trajectory_tau = 0.28 s`):* Matches minimum-jerk human head movements (`C^2`-smooth velocity & acceleration, zero overshoot).
- **Course pointer:** *Classical Control Theory* (critically damped triple poles) & *Computational Motor Control*.

---

### Block 2: Peripheral Vestibular Sensors & Luenberger Inverse Observers
*Source:* [lines 445–471](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L445-L471), [lines 2309–2410](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2309-L2410), [lines 3170–3272](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3170-L3272).

- **Inputs:** Skull angular velocity in skull frame $\omega_{\text{skull}}^H$; `0.5 ms`-delayed, `1 ms` finite-difference skull linear acceleration $a_{\text{skull}}^W \implies f_{\text{gif}}^H = R_{HW}^T(a_{\text{skull}}^W - g_W)$.
- **States (45):** `24` canal states (`6` planes $\times$ `{reg, irr}` $\times$ `2`), `3` `luen_omega`, `18` otolith/Luenberger states (`reg_adapt`, `reg_state`, `irr_adapt`, `irr_state`, `luen_oto`, `luen_oto_adapt`).
- **Outputs:** Regular Luenberger $\hat{\omega}_{\text{luen}}^H$ and $\hat{f}_{\text{luen}}^H$, irregular canal velocity $\omega_{\text{irr}}^A$ & angular acceleration $\alpha_{\text{canal}}^A$, and irregular otolith specific force $f_{\text{irr}}^H$.
- **Equations:**
  - *6 semicircular canal planes* (Left & Right Anterior/Posterior/Horizontal normals) with Goldberg–Fernández transfer functions for regular (`G = 2.83, T_c = 5.7 s, T_1 = 17.5 ms, T_2 = 2.7 ms`) and irregular (`G = 27.09, T_c = 5.7 s, T_1 = 30.0 ms, T_2 = 0.6 ms`) afferents:
    $$H_{\text{canal}}(s) = G \frac{T_c s (1 + T_1 s)}{(1 + T_c s)(1 + T_2 s)}$$
    Inverted back to skull axes via `right/left_canal_inverse_matrix`; regular outputs pass through a Luenberger inverse filter $\dot{l} = (\omega_{\text{reg}} - l)/T_1$ to remove the $1 + T_1 s$ lead zero and extract band-limited $\alpha_{\text{canal}}^H = (\omega_{\text{reg}} - l)/T_1$.
  - *3D Otoliths:* Regular (`r = 37.4/66, tau_adp = 1.0 s, T_1 = 27.6 ms, T_pb = 17.5 ms`) and irregular (`r = 37.4/245, tau_adp = 0.25 s, T_1 = 27.2 ms, T_pb = 7.0 ms`) dynamics:
    $$s_1 = (r - 1) x_{\text{adp}} + f_{\text{gif}}^H, \qquad f_{\text{out}} = \left(1 - \frac{T_1}{T_{\text{pb}}}\right) x_m + \frac{T_1}{T_{\text{pb}}} s_1$$
    with tangential `tanh` hair-bundle shear saturation (`phasic_oto_tanh_mps2 = 16.0 m/s^2`) on irregular otoliths and a 2-state Luenberger inverse observer on regular otoliths.
- **Why this method & parameters:** Reproduces real vestibular afferent biophysics: low-noise **regular** fibers feed the slow state estimator (Mahony), while phase-leading **irregular** fibers drive fast brainstem reflexes (VCR).
- **Course pointer:** *Linear Systems Theory* & *Vestibular Neurophysiology* (Fernández & Goldberg 1971/1976).

---

### Block 3: Mileusnic Spindle Proprioception, Efference Cancellation, & `d`-DOF Kinematic Decoder
*Source:* [lines 2025–2074](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2025-L2074), [lines 2442–2578](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2442-L2578), [lines 3614–3702](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3614-L3702).

- **Inputs:** Delayed (`1.0 ms` Ia, `2.5 ms` II) spindle outputs, muscle activations $a_m$, delayed $\gamma$ commands & planned fiber trajectories $(L_{\text{exp}}, \dot{L}_{\text{exp}})$, and `omega_est_A`.
- **States (`4M + 6`):** `sp_fdyn_m`, `sp_fstat_m`, `sp_dL_m`, `sp_v_m`, `cuneate_rot_{x,y,z}`, `cuneate_shift_{x,y,z}`.
- **Outputs:** `clean_ccr_ia_rates[m]`, decoded neck kinematics $(\hat{q}, \dot{\hat{q}}) \implies (\hat{\xi}_{\text{neck}}, \hat{\omega}_{\text{neck}})$, and neutral-referenced `cuneate_neck_q` $\implies$ `cuneate_posture_rotvec` & `cuneate_posture_shift_m`.
- **Equations:**
  1. *Parallel Mileusnic spindle reference (`tau_d = 70 ms, tau_s = 205 ms`):* Computes $(r_{\text{Ia}}^{\text{exp}}, r_{\text{II}}^{\text{exp}}, \kappa)$ from planned $(L_{\text{exp}}, \dot{L}_{\text{exp}}, f_d, f_s)$ so reflex afferents isolate unexpected perturbations:
     $$\Delta r_{\text{Ia}} = (r_{\text{Ia}} - r_{\text{Ia}}^{\text{exp}}) \frac{\max(1, \kappa_0)}{\max(1, \kappa)}$$
  2. *Tendon-elasticity compensation:* Recovers true MTU length change from fiber Group II output:
     $$\Delta l_{\text{MTU}, m} = \frac{l_{\text{opt},m}}{369.14 \cos\phi_m}\operatorname{db}(\Delta r_{\text{II}}, \theta_{\text{II}}) + 0.052\, L_{\text{ts}, m}(a_m - a_{0, m})$$
  3. *Per-muscle spindle observer & Tikhonov `d`-DOF decoding:*
     $$\dot{\hat{l}}_m = \hat{v}_m + \frac{\Delta l_{\text{MTU}, m} - \hat{l}_m}{0.008}, \qquad \dot{\hat{v}}_m = \frac{\frac{\Delta l_{\text{MTU},m} - \hat{l}_m}{0.020} + s_{v,m}(\text{net}_{\text{Ia}} - 1.3793\,\text{net}_{\text{II}}) - \hat{v}_m}{0.004}$$
     $$\hat{q} = D_d \hat{l}, \qquad \dot{\hat{q}} = D_d \hat{v}, \qquad q_{\text{cun}} = D_d \Delta l_{\text{cun}}, \qquad D_d = -(J_l J_l^T + \varepsilon_{\text{tik}} I_d)^{-1} J_l$$
- **Why this method & parameters:**
  - *`0.052 * L_ts * da` tendon term:* Isometric activation stretches series-elastic tendon by ~`5%` of $L_{\text{ts}}$, shortening fibers without joint motion; compensating this prevents false flexion illusions under load.
  - *`decoder_tikhonov_eps = 0.0035 m^2` on 20-DOF:* Stabilizes pseudo-inversion across closely aligned C2–C7 intervertebral moment arms against spindle noise.
  - *Separate `cuneate_neck_q` (`50 ms` LPF):* Evaluates neutral Group II reference (`evaluateCuneateNeutralReferenceII`) using $\hat{\omega}_{\text{neck}}$ so the Mahony observer and C1 shift controller always see true absolute neck posture, even during voluntary motion.
- **Course pointer:** *Inverse Problems & Tikhonov Regularization* + *Computational Neuroscience*.

---

### Block 4: Cerebellar `SE_2(3)` Mahony Attitude & Linear-Motion Observer
*Source:* [lines 2580–2642](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2580-L2642), [lines 2823–2885](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2823-L2885).

- **Inputs:** Delayed (`3.0 ms`) regular canals $\omega_H^{\text{cb}}$ & otoliths $f_{\text{oto}}^H$, delayed `cuneate_rot` $\xi_{\text{neck}}$, and trunk rotation $R_{TW}$.
- **States (16):** `obs_q0..q3` ($\hat{R}_{HW} \in SO(3)$), `vs_omega_{x,y,z}`, `obs_v{x,y,z}`, `obs_p{x,y,z}`, and `cb_grav_adapt_{x,y,z}`.
- **Outputs:** $\hat{\xi}_{\text{head}} = \log_{SO(3)}(\hat{R}_{HW} R_{H0,W}^T)$, `mahony_omega`, linear velocity/position $(\hat{v}, \hat{p})$, and adapted cerebellar gravity estimate `cb_adapted_grav_H`.
- **Equations:**
  $$e_{\text{oto}}^H = \frac{f_{\text{oto}}^H}{\|f_{\text{oto}}^H\|} \times (\hat{R}_{HW}^T e_y), \qquad g_{\text{acc}} = \frac{1}{1 + 16\max(0, \|f_{\text{oto}}^H - 9.81\hat{R}_{HW}^T e_y\|^2 - 3\sigma_a^2)}$$
  $$R_{\text{prop}} = R_{TW}\exp([\xi_{\text{neck}}]_\times)R_{H0}^T, \qquad e_{\text{prop}}^H = \operatorname{vee}\!\left(\tfrac{1}{2}(\hat{R}_{HW}^T R_{\text{prop}} - R_{\text{prop}}^T \hat{R}_{HW})\right)$$
  $$e_{\text{tot}}^H = (w_{\text{oto}} g_{\text{acc}})e_{\text{oto}}^H + g_{\text{prop}} e_{\text{prop}}^H, \qquad \omega_{\text{fused}}^H = \omega_H^{\text{cb}} + K_{p,\text{mah}} e_{\text{tot}}^H$$
  $$\dot{\omega}_{\text{vs}} = \frac{1}{5.7}\hat{\omega}_{\text{luen}}^H + K_{i,\text{mah}} e_{\text{tot}}^H - \lambda_{\text{vs}}\omega_{\text{vs}}, \qquad \dot{\hat{v}} = (\hat{R}_{HW} f_{\text{oto}}^H + g_W) - \frac{\hat{v}}{\tau_v}, \qquad \dot{\hat{p}} = \hat{v} - \frac{\hat{p}}{\tau_p}$$
- **Why this method & parameters:**
  - *`g_acc` acceleration gating:* Prevents linear inertial acceleration (`APEO`/`LatEC`) from fooling the tilt estimator into thinking gravity tilted.
  - *Proprioceptive FK fusion:* Otoliths cannot observe heading/Yaw rotation about gravity; combining `R_TW * exp(xi_neck)` anchors Yaw drift cleanly while `Kp_mahony = 0.25, Ki_mahony = 0.008` preserve canal passband accuracy.
- **Course pointer:** *Nonlinear Control & Attitude Estimation on $SO(3)$* (Mahony et al. 2008).

---

### Block 5: Cortical `SE(3)` Impedance Controller, Nullspace Shift IK, & ROM Redistribution IK
*Source:* [lines 1812–2000](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L1812-L2000), [lines 2643–2822](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2643-L2822), [lines 3320–3455](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3320-L3455).

- **Inputs:** Planned $(\xi_{\text{tr}}, \omega_{\text{tr}}, \alpha_{\text{tr}}, p_{\text{tr}}, v_{\text{tr}}, a_{\text{tr}})$, delayed (`13.0 ms`) Mahony $(\hat{\xi}_{\text{head}}, \hat{\omega}_{\text{head}}, \hat{p}, \hat{v})$, delayed `cuneate_shift`, and `urgency`.
- **States (18):** `rot_err_int`, `shift_err_int`, cortical 2nd-order LPFs `vol_filt_{pos,vel}` & `vol_shift_filt_{pos,vel}`, and washout filters `obs_{pos,vel}_wash`.
- **Outputs:** Voluntary 3D skull torque `vol_tau_1c` & `d`-DOF nullspace wrench `w_null_vol_raw` (both arriving after `14.5 ms` corticospinal delay).
- **Equations:**
  1. *Geodesic attitude error & Denman–Beavers MIMO critical damping:*
     $$e_R = R_{\text{est}}\log_{SO(3)}(R_{\text{est}}^T R_{\text{traj}}), \qquad K_{\text{base}} = \omega_{\text{task}}^2 I_3 + c_g K_{g,3} + c_\mu G_{\mu,3} + c_d K_{\text{disc},3}$$
     $$K_{\text{eff}} = (1 + 0.75 u_+) K_{\text{base}}, \qquad D_{\text{eff}} = 2\zeta_{\text{task}}\, I_3 \left(I_3^{-1} K_{\text{eff}}\right)^{1/2}$$
     $$\tau_{\text{vol,unfilt}} = e_{\text{eng}}\Big(K_{\text{eff}} e_R + D_{\text{eff}} e_\omega + k_{i,\text{task}} K_{\text{base}} e_{\text{int}} + I_3 \alpha_{\text{tr}} + K_{\text{base}}\text{trans\_coup}\Big) + 7.2\, e_{\text{eng}}(\lambda_{\text{rom}} - K_{\text{disc},3}\xi_{\text{tr}})$$
     filtered by a 2nd-order LPF at $f_c = f_{c,\text{vol}}(1 + 1.5 u_+)$ (`2.15–5.38 Hz`).
  2. *Nullspace Shift IK (`solveNullspaceShiftIK`):* Minimizes $\frac{1}{2} q_{\text{null}}^T W_{\text{shift}} q_{\text{null}}$ subject to horizontal C1/COM displacement $J_{h}\Pi_{\text{null},d} q_{\text{null}} = p_{\text{ref}}$ (`J_w * q_null == 0`). For `d > 6`, axial twist DOFs receive `+90 J_omega(1,r)^2` penalty so protraction/glide never twists the skull.
  3. *Active-Set ROM IK (`solveActiveSetAttitudeIK`):* Iteratively clamps joints hitting facet stops `[qmin, qmax]` and redistributes remaining $\xi_{\text{tr}}$ across free joints.
- **Why this method & parameters:**
  - *Denman–Beavers matrix square root:* Pitch/Roll/Yaw inertias differ by ~`6×` (`0.115` vs `0.018 kg·m²`), so exact $I_3(I_3^{-1}K_{\text{eff}})^{1/2}$ guarantees uniform damping ratio $\zeta_{\text{task}}$ along every axis.
  - *Strict `e_eng == 0` multiplication:* Guarantees `dbg_vol_torque == 0.0 Nm` for `urgency <= 0`.
- **Course pointer:** *Impedance Control* (Hogan 1985), *Geometric Control on $SO(3)$* (Lee et al. 2010), *Matrix Functions*.

---

### Block 6: Brainstem Vestibulo-Collic Reflex (VCR) — Covariant Pencils & High-G Reweighting
*Source:* [lines 2878–3042](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2878-L3042), [lines 3704–3792](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3704-L3792).

- **Inputs:** Delayed (`2.0 ms`) irregular canals/otoliths, delayed (`1.5 ms`) cerebellar efference copies (`eff_ton`, `eff_sc`, `eff_ph`), regular horizontal acceleration $a_{\text{tr},\text{horiz}}$, and $s_{\text{supra}}$.
- **States (35):** 2nd-order filters (`ton_{state,vel}`, `sc_{state,vel}`, `phas_{state,vel}`), leaky integrator `ton_int`, somatogravic `ton_sg` & 3rd-order `oto_sg1..3`, and envelopes `oto_reweight_env`, `highg_acc_env`.
- **Outputs:** 3D brainstem wrench `brainstem_vcr_torque` $\in \mathbb{R}^3$ (`2.5 ms` MVST delay).
- **Equations:**
  1. *Tonic Graviceptive:*
     $$K_{\text{ton}} = s_{\text{supra}}\operatorname{PSD}(\alpha_g K_{g,3} + \omega_{\text{ton}}^2 I_3 + \gamma_\mu G_{\mu,3} + c_d K_{\text{disc},3}), \qquad K_{i,\text{ton}} = s_{\text{supra}}\operatorname{PSD}(k_{i,g} K_{g,3} + c_{\mu,ki} G_{\mu,H})$$
     $$\tau_{\text{ton}} = -\big(K_{\text{ton}} x_{\text{ton}} + \operatorname{sat}_{3.5}(K_{i,\text{ton}} x_{\text{ti}})\big) + \operatorname{sat}_{3.0}\!\big(s_{\text{supra}} G_{\mu,\text{schur}}(c_{\text{ts}} x_{\text{sg}} + \beta_{\text{ts}} v_{\text{ton}} + c_{\text{osg}} x_{\text{osg3}})\big)$$
  2. *Semicircular Canal (with Angelaki/Raphan–Cohen pole pencil $P_{\text{sc}}$ & calyx inertial relief `c_inert_sc`):*
     $$P_{\text{sc}} = p_{\text{sc,eff}} I_3 + \operatorname{PSD}(c_{\omega p} I_3^{-1} K_{g,3} + c_{\mu p} I_3^{-1} G_{\mu,3}), \qquad D_{\text{sc}} = s_{\text{supra}} \operatorname{PSD}(\omega_{\text{sc}} I_3 + \beta_\mu G_{\mu,3} + c_d K_{\text{disc},3} + c_g K_{g,3})$$
     $$\tau_{\text{sc}} = -D_{\text{sc}}(x_{\text{sc}} + z_{\text{sc}} v_{\text{sc}}) + \operatorname{sat}_{6.0}\!\big(s_{\text{supra}} c_{\text{inert}} I_{3,H}(\alpha_{\text{canal}}^A - \alpha_{\text{tr}})\big)$$
  3. *Phasic Otolith:* Driven by whiplash cross product $\eta_{\text{whip}} = \Delta f_A \times u_{\text{up},A}$:
     $$K_{\text{phas}} = \frac{s_{\text{supra}}}{9.81}\operatorname{PSD}(\alpha_{\text{ph}} K_{g,3} + \gamma_{\text{ph}} G_{\mu,3} + c_{d,\text{ph}} K_{\text{disc},3}), \qquad \tau_{\text{phas}} = -\sqrt{w_{\text{oto}}} K_{\text{phas}}(s_\mu x_{\text{ph}} + g_{\text{hg}} z_{\text{ph}} v_{\text{ph}})$$
  4. *Hill-4 Somatogravic Reweighting & High-G Gate:*
     $$w_{\text{oto}} = \frac{1}{1 + (a_{\text{horiz}} / a_0)^4} \quad (a_0 = 10\text{ m/s}^2), \qquad g_{\text{highg}} = \frac{1}{1 + (\text{ex}_{\text{hg}} / w_{\text{hg}})^2}$$
- **Why this method & parameters:** Expressing gains in the basis $\{I_3, K_{g,3}, K_{\text{disc},3}, G_{\mu,3}\}$ lets one axis-agnostic formula realize distinct Roll, Yaw, and Pitch Bode dynamics. `a_0 = 10 m/s^2` keeps $w_{\text{oto}} \approx 0.99$ during `1g` Bode (`<= 0.34 g`), then drops $w_{\text{oto}} \to 0.01\text{–}0.06$ at `2g`/`3g` sleds so otolith shear saturation never destabilizes impact response.
- **Course pointer:** *MIMO Linear Control* & *Vestibular Neurophysiology* (Raphan, Matsuo & Cohen).

---

### Block 7: Spinal Cervico-Collic Reflex (CCR) — Covariant Task & Balanced Ia Fiber/Synergy Drive
*Source:* [lines 3043–3052](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3043-L3052), [lines 3794–3872](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3794-L3872).

- **Inputs:** Decoded $(\hat{\xi}_{\text{neck}}, \hat{\omega}_{\text{neck}})$, `clean_ccr_ia_rates[m]`, `vol_act_gate`, and $s_{\text{spinal}}$.
- **States (`2M`):** 2nd-order spinal states `ccr_state_m`, `ccr_vel_m` (`p_ccr = 85 rad/s, p_fast = 250 rad/s`).
- **Outputs:** 3D wrench $\tau_{\text{ccr},3}$ (to QP) and per-muscle drive `spinal_ccr_drive[m]` $\in [0, 1]$ (to motoneuron pool).
- **Equations:**
  $$\tau_{\text{ccr},3} = -K_{\text{ccr}}(\text{pos\_gate}\,\Delta\xi + z_{\text{ccr}}\Delta\omega) + G_{\mu,\text{off}}(k_{\text{ob}}\,\text{pos\_gate}\,\Delta\xi + b_{\text{ob}}\Delta\omega) + c_{\text{sch}} G_{\mu,\text{schur}}(\text{pos\_gate}\,\Delta\xi + z_{\text{ccr}}\Delta\omega)$$
  $$\text{ia}_{\text{bal}, m} = 0.01\, w_{\text{hemi}, m}\max(0, x_{c,m} + z_{\text{ccr}} v_{c,m}), \qquad u_{\text{ccr},m} = \operatorname{clamp}\!\Big(k_{\text{loc}}\,\text{ia}_{\text{bal},m} + k_{\text{syn}}\max\!\big(0, (V_{\text{syn}}V_{\text{syn}}^T \text{ia}_{\text{bal}})_m\big),\, 0,\, 1\Big)$$
- **Why this method & parameters:** Combines fast (`1 ms + 2.5 ms`) muscle-local Ia stretch resistance (critical for local intervertebral stabilization) with covariant 3D neck-on-trunk stiffness and one-way Roll$\to$Yaw decoupling (`kappa_obliq_ccr`).
- **Course pointer:** *Spinal Motor Control & Neuromuscular Synergies*.

---

### Block 8: 20-DOF Orthogonal Hold (`Pi_perp`) & Chain Anti-Buckling (`w_buckle_d`)
*Source:* [lines 2660–2673](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2660-L2673), [lines 2942–2970](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2942-L2970), [lines 3884–3992](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3884-L3992).

- **Inputs:** Trunk $\omega_{\text{tr}}^A$, phasic otolith $u_{\text{phas}}$, decoded $(\hat{q}, \dot{\hat{q}}, q_{\text{cun}})$, 3D torque `total_tau_3`, and `vol_null_arr`.
- **States (39):** `drive_cov_0..6` (`40 ms` attack / `1.8 s` decay), `bkl_null_0..31` (`50 ms` LPF).
- **Outputs:** Orthogonal stabilizing torque $\tau_{\text{orth}}$, `rot_drv_gate`, anti-buckling wrench `w_buckle_d`, and combined `target_torque_qp` $\in \mathbb{R}^d$.
- **Equations:**
  $$\hat{S} = \frac{S}{\operatorname{tr}(S) + 10^{-6}}, \qquad \tau_{\text{orth}} = -(\text{drv\_gate}\cdot s_{\text{supra}})\,\Pi_\perp(\hat{S})\big[(K_{\text{disc},3} + 1.6\, G_{\mu,3})(3.0\,\hat{\xi}_{\text{neck}} + 0.22\,\hat{\omega}_{\text{neck}})\big]$$
  $$w_{\text{buckle}, d} = -\Pi_{\text{active}} K_{\text{disc}, d}(\kappa_b q_{\text{null}} + \beta_b \dot{q}_{\text{null}})$$
  $$\tau_{\text{qp}, d} = J_{\omega,d}^T \tau_{\text{total}, 3} + c_{\text{comp}} \Pi_{\text{active}} M_d P_{\text{comp},d} I_3^{-1} \tau_{\text{vcr},3} + w_{\text{vol,null}} + w_{\text{buckle}, d} + \tau_{\text{station,SE(3)}}$$
  followed (for `d > 6`) by a `0.008 rad` smooth ROM taper on narrow-span joints (`qhi - qlo <= 0.12 rad`).
- **Why this method & parameters:** On the 20-DOF spine, `kappa_buckle = 1.65` suppresses S-curve zig-zag buckling (`+37.8%` in unit test `B27.1`), while `drive_cov` senses the active perturbation plane online without ever naming `pitch`, `roll`, or `yaw`.
- **Course pointer:** *Operational Space Control* (Khatib 1987) & *Multivariate Estimation*.

---

### Block 9: `d`-DOF Semismooth-Newton Bounded QP & Priority-4 Co-Contraction
*Source:* [lines 1743–1810](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L1743-L1810), [lines 4046–4315](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L4046-L4315).

- **Inputs:** `target_torque_qp` $\tau^* \in \mathbb{R}^d$, baseline $u_0 \in \mathbb{R}^M$, current moment arms $J_{\text{curr}}$ (2nd-order Taylor around $q_0$ blended by `out_w_exact` with cached exact moment arms), and `coactivation_null_preload` $c_{\text{coact}}$.
- **States:** Stateless per-step optimization.
- **Outputs:** $\alpha_{\text{exc}} \in [u_{\text{lo}}, 1]^M$, delivered 3D wrench `dbg_qp_delivered_3dof`, and torque deficit `last_qp_torque_deficit`.
- **Equations:**
  - *Primal problem* ($A_{\text{qp}} = J_{\text{curr}}\operatorname{diag}(F_{\text{eff}})$):
    $$\min_{\Delta u \in [u_{\min,\text{qp}},\, u_{\max,\text{qp}}]} \; \frac{1}{2}\|\Delta u\|_2^2 + \frac{1}{2\rho}\|A_{\text{qp}}\Delta u - \tau^*\|_2^2, \qquad \rho = 10^{-3}(1 + 2 w_{\text{exact}})$$
  - *Fenchel Dual in $\lambda \in \mathbb{R}^d$ ($d \le 20 \ll M = 96$):*
    $$\nabla\psi(\lambda) = \rho\lambda + A_{\text{qp}}\operatorname{clamp}(A_{\text{qp}}^T\lambda,\, u_{\min,\text{qp}},\, u_{\max,\text{qp}}) - \tau^*, \qquad H(\lambda) = \rho I_d + \sum_{m \in \mathcal{F}} a_m a_m^T$$
    solved via stack Cholesky + Armijo line search (`<= 35` iterations, `g_inf < 1e-6`).
  - *Priority-4 Isometric Co-Contraction:* Dykstra alternating projections between $[0, 1 - \alpha_{\text{exc}}]^M$ and $\ker(A_{\text{iso}})$ add pure stiffening without changing 20-DOF net joint torque (`dbg_null_coact_torque_err ~ 0`).
- **Why this method & parameters:** Reducing the optimization dimension from `M = 96` to `d = 20` lets the QP run inside OpenSim's ODE inner loop with zero heap allocation, while bilateral relaxation around calibrated $u_0$ (`u_min_qp = min(0, 0.005 - u0)`) lets tonic extensors relax cleanly during flexion.
- **Course pointer:** *Convex Optimization* (Fenchel duality, Dykstra's algorithm) & *Semismooth Newton Methods*.

---

### Block 10: Tier-B Spinal Loops, Proper Lead Compensators, Delays, & Two-Stage Fusimotor
*Source:* [lines 2002–2023](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2002-L2023), [lines 3054–3109](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3054-L3109), [lines 4325–4508](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L4325-L4508).

- **Inputs:** $\alpha_{\text{exc}}$, `spinal_ccr_drive`, delayed GTO `Ib` (`2.5 ms`), Renshaw (`2.0 ms`), ligament clusters (`15.0 ms`), and voluntary plan.
- **States:** `ib_state_m`, `ren_state_m`, `lig_ref_0..3`, and causal lead states.
- **Outputs:** Delayed (`2.5 ms`) muscle excitations `controls[m]` (with optional motor noise) and delayed (`2.5 ms`) $\gamma_{\text{dyn}, m}, \gamma_{\text{stat}, m} \in [0, 100]\text{ pps}$.
- **Equations:**
  1. *Tier-B Pool Sum:*
     $$u_{\text{raw}, m} = \operatorname{clamp}\!\big(u_{\text{qp}, m} + c_{\text{recip}, m} c_{\text{rot}} u_{\text{ccr}, m} + u_{\text{lig}, m} - u_{\text{Ib}, m} - u_{\text{ren}, m},\; u_{\text{lo}, m},\; 1\big)$$
     - *Sherrington reciprocal inhibition:* suppresses $u_{\text{ccr},m}$ on antagonist muscles ($u_{\text{qp}} \le u_{\min}$) when `vol_act_gate > 0`.
     - *Rotational drive gating (`d > 6`):* $c_{\text{rot}} = 1 - 0.66\,\text{rot\_drv\_gate}$ trims excess `3–4 Hz` spinal phase lead only during trunk rotation (`YawMA`).
     - *GTO Ib (`p_ib = 150 rad/s`), Renshaw (`tau_ren = 22 ms, K_ren = 0.16`), & Ligaments (`p_lig = 40 rad/s, K_lig = 0.09`).*
  2. *Universal Causal Biproper Lead (`evalProperLead`):*
     $$G_{\text{lead}}(s) = \frac{1 + (\tau_d + \tau_p)s}{1 + \tau_p s}, \qquad \tau_p = \max(\tau_{\text{lead,eff}},\, 0.5\tau_d)$$
     On motor excitations (`exc_7a`), $\tau_d = \tau_{7a} + 0.010\text{ s} = 12.5\text{ ms}$ compensates ventral-root delay plus excitation–activation lag.
  3. *Two-Stage Analytical Fusimotor:* Computes planned $(\hat{L}_m, \dot{\hat{L}}_m)$ from cortical plan $(q_{\text{plan}}, \dot{q}_{\text{plan}})$ and inverts Mileusnic bag2/bag1 tension equations to command `gamma_stat` (bias tracking) and velocity-gated `gamma_dyn` ($\sigma_v = 0.50$).
- **Course pointer:** *Time-Delay Control Systems* & *Spinal Neurophysiology*.

---

## 5. Complete Anatomical Delay Budget & Simbody Execution Order

All delays are enforced via linear interpolation on the pre-allocated `history` deque ([lines 2076–2255](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L2076-L2255)):

| Axonal / Synaptic Pathway | Variable | Delay | Signals Carried | Lead-Compensated? |
| :--- | :--- | ---: | :--- | :--- |
| Spindle Ia $\to$ Spinal cord | `tau_ia_del` | `1.0 ms` | Raw primary Ia rates (`M`) | No |
| Cerebellum $\to$ Vestibular nuclei | `tau_4a_unc` | `1.5 ms` | Efference copies (`eff_ton/sc/ph`), `est_ori_4a` | Yes |
| Vestibular periphery $\to$ VN | `tau_2a_vn` | `2.0 ms` | Irregular canal $\omega,\alpha$ & otolith $f$ | Yes |
| Renshaw recurrent loop | `tau_ren_del` | `2.0 ms` | Previous motor excitations | No |
| Spindle II & GTO Ib $\to$ Spinal cord | `tau_ii_del`, `tau_ib` | `2.5 ms` | Raw secondary II & tendon Ib rates | No |
| MVST (Brainstem $\to$ Spine) | `tau_5_mvst` | `2.5 ms` | `brainstem_vcr_torque` $\in \mathbb{R}^3$ | Yes |
| Ventral root A-$\alpha$ & A-$\gamma$ | `tau_7a`, `tau_7b` | `2.5 ms` | Motor excitations & $\gamma_{\text{dyn}}/\gamma_{\text{stat}}$ | Yes (`+10 ms` act. on $\alpha$) |
| Vestibular periphery $\to$ Cerebellum | `tau_2b_cb` | `3.0 ms` | Regular Luenberger canal $\omega$ & otolith $f$ | Yes |
| Cuneate $\to$ Cerebellum | `tau_3b_cun` | `3.0 ms` | `cuneate_rot` & `est_neck_omega` | Yes |
| Cortex $\to$ Cerebellum | `tau_1a`, `tau_1b` | `9.0 / 10.0 ms` | Planned $\xi, \omega, \alpha, a_{\text{trans}}$ | Yes |
| Cerebellum $\to$ Thalamus/Cortex | `tau_4b_thal` | `13.0 ms` | Mahony states & `cuneate_shift` | Yes |
| Corticospinal tract (Cortex $\to$ Spine) | `tau_1c_cst` | `14.5 ms` | `vol_tau_1c`, `vol_null_wrench`, planned refs | Yes |
| Articular ligaments $\to$ Spinal cord | `tau_lig` | `15.0 ms` | 4-cluster Pacinian + Golgi drives | No |

---

## 6. Known 20-DOF Audit Caveats to Keep in Mind

When extending or tuning [HeadNeckNeuralController.cpp](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp) on the `20-DOF` plant, five subtle mathematical interactions matter most:

1. **Wrench Nullspace Dual Mismatch ([lines 1510–1511](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L1510-L1511), [line 3952](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3952)):** `Pi_null_d = I - P_comp_d * J_omega_d` is stiffness-weighted, whereas `Pi_null_wrench_d = I - J_omega_d^T * J_omega_pinv^T` is unweighted (and `use_dynamically_consistent_osc` is currently `false` on `20-DOF`). Consequently $P_{\text{comp},d}^T w_{\text{buckle},d} \neq 0$, allowing anti-buckling torque to leak directly into skull Pitch during `LatEC`. Using the exact dual $I - J_{\omega,d}^T P_{\text{comp},d}^T$ or enabling Khatib $N_1^T$ eliminates this leak.
2. **Primary-Axis Bleed of `Pi_perp` vs `K_ton[0] = 0.01` ([lines 3897–3911](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3897-L3911)):** Even `0.8%` residual bleed in `Pi_perp(0,0)` with a stiff orthogonal gain (`23 Nm/rad`) injects `+0.185 Nm/rad` (`18.5×` larger than `K_ton[0] = 0.01 Nm/rad`) onto Roll, shifting the `0.12 Hz` `LatEC` Bode gain/phase.
3. **`kap_b` Attenuation Degrades `APEO` High-Frequency Fidelity ([line 3922](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L3922)):** Reducing `kap_b` from `1.65` to `0.56` during `1g` oscillation weakens sagittal S-curve anti-buckling at `5.6–7.9 Hz`, raising `APEO` HF noise and reducing high-frequency gain.
4. **20-DOF `15 ms` Sample-and-Hold Moment-Arm Refresh ([lines 1779–1808](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L1779-L1808)):** Triggering `out_w_exact` at Euclidean `norm_dq > 0.03 rad` (`1.7°` across 20 DOFs) causes discrete `66.7 Hz` jumps in $A_{\text{qp}}$ during small-angle Bode trials, exciting `evalProperLead` derivative chatter; thresholding on `max_abs_dq` keeps small-angle Bode on the smooth $C^\infty$ Taylor manifold.
5. **Flat `[9.5, 14.0] Nm/rad` Clamping of `Kdisc_neck_d` ([lines 1428–1436](file:///d:/Akademik/PhD_Thesis/OpenSim/HeadNeck_Control_w_Sensors_Opensim4_6/HeadNeckNeuralController_plugin/HeadNeckNeuralController.cpp#L1428-L1436)):** Clamping all 20 ligamentous DOFs flattens C0–C2 vs C2–C7 compliance ratios in $P_{\text{comp},d}$ and makes `Kd20` nearly collinear with `Gm20` (`Gm20/Kd20 ≈ 1.88–2.12`), ill-conditioning the `3 × 3` covariant pencil inversion.
