# Benchmarks, Engineering Audit & Adaptive Controllability

*How well does the model actually behave across tasks, where does it still fall short, and what does the experimental literature say about those remaining gaps?*

Rather than reporting a single headline error score, we evaluate the head–neck model across multiple behavioral regimes—passive multi-axis frequency responses, voluntary 3D head turns, horizontal C1 glides, high-G frontal sled impacts, and sensory-conflict tests—and compare every metric directly against published human corridors. For the detailed signal flow and equations behind any subsystem mentioned below, open the [**Interactive Neuromotor Block Explorer**](https://utkuoguzman.github.io/HeadNeck_Control_w_Sensors_Opensim4_6/neuromotor_block_explorer.html) (referred to by tab name throughout).

---

## 1. Current 20-DOF v2 Benchmarks (`HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim`)

In the current **v2 architecture**, all 20 cervical degrees of freedom are uncoupled, 72 HYOID and 24 deep segmental muscles act across 79 rate-dependent cervical ligaments and 52 posterior wrapping paths, and motor commands are distributed without any runtime quadratic program via a continuous Lamina VII premotor network (see **`5A: Alpha Motoneurons (E/I RNN)`** and **`5C: Musculoskeletal & Eye Plant`** in the Block Explorer).

To benchmark against the human multi-axis frequency-response datasets of **Happee et al. (2017, 2023)**, **Keshner & Peterson (1995)**, and **Forbes et al. (2013)**, we evaluate all five stabilization protocols under strict verification tolerances (`SemiExplicitEuler2`, accuracy `1e-4`, uniform `20.8 s` perturbation window, neck-only isolation with vision, audition, and GVS turned off).

### 1.1 Five-Axis Passive Bode Baseline (`7155411` — Legacy Minimal Delays + 100% Lead)

| Axis & Human Benchmark Protocol | Total Score | Gain Error | Phase Error | High-Freq Noise (`> 8.5 Hz`) | Takeaway |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`PitchMA`** (Trunk pitch tilt) | **2,389** | 1,419 | 918 | `0.16 °/s` | Below `< 2,800` target |
| **`LatEC`** (Lateral translation, eyes closed) | **2,722** | 1,212 | 1,250 | `0.43 °/s` | Below `< 2,800` target |
| **`RollEC`** (Trunk roll tilt, eyes closed) | **2,794** | 1,405 | 587 | `0.84 °/s` | Below `< 2,800` target |
| **`YawMA`** (Trunk yaw rotation) | 4,375 | 732 | **3,578** | `0.17 °/s` | **81.8% of error is phase** |
| **`APEO`** (Anterior–posterior translation) | 4,785 | 1,851 | **2,845** | `0.61 °/s` | **59.5% of error is phase** |

Three experimental validations on this same v2 baseline directly confirm key mechanisms from the neurophysiology literature:

- **Context-dependent sensory reweighting (Peterka, 2002; Brooks & Cullen, 2009):** On the 9-condition Layer 9 verification suite (`all_passed = True`), the cerebellar rostral fastigial nucleus (`rFN`) reweighting envelope cleanly separated trunk tilts (`s_rw = 0.65–0.84`) from linear translations (`s_rw = 0.004–0.027`) by a **`24.2×` selectivity ratio**. Disabling `rFN` reweighting caused trunk-tilt head excursion to more than double on `PitchMA` (`2.41° → 5.54°`) and worsen on `RollEC` (`3.01° → 4.38°`), while leaving `APEO` linear translation virtually untouched (`0.047°` difference). *(See **`2B: Cerebellar State Estimation`** and **`3B: Vestibular Nuclei (VCR)`** in the Block Explorer.)*
- **Slow-vs-fast Henneman recruitment (Henneman et al., 1965; Kamibayashi & Richmond, 1998; Boyd-Clark et al., 2001):** Unit test `N3` confirmed `+26.8%` preferential recruitment of slow-twitch deep postural stabilizers at low torque (`slow/fast ratio = 1.36`), transitioning smoothly toward fast superficial prime movers at high torque (`ratio = 1.00`) while holding static resting equilibrium within `0.01 °/s²`.
- **Short-latency C5–T1 spinovestibular shear feedback & 3G sled survival (Bankoul & Neuhuber, 1990; Xiong & Matsushita, 2001; Zheng et al., 2021):** Unit test `N4` verified active ascending spinovestibular torque within `15 ms` and clean survival of a relaxed `3g` frontal sled impact (`41.0°` peak flexion at `222 ms`, well inside the human NBDL `40–47°` corridor).

### 1.2 Why `APEO` and `YawMA` Still Lagged — and Our Ongoing Literature-Delay Upgrade (`7157399–7157401`)

Looking closely at the table above reveals a striking pattern: three of the five axes are already below `2,800`, and the remaining two (`APEO` and `YawMA`) are **overwhelmingly phase-error problems** (`+47°` to `+50°` excessive phase advance at `4–8 Hz`).

Diagnostic sweeps ruled out passive disc damping (`tools/sweep_disc_damping_apeo.py` showed that even zero disc damping shifts `APEO @ 7.93 Hz` phase by only `3.7°`) and pointed straight to two unnatural timing assumptions carried over from earlier milestones: minimal axonal delays (`0 ms` electromechanical delay) paired with `100%` causal lead compensation over muscle activation lag. In real human neck muscles, reflex latencies and electromechanical delay (`10–22 ms`; **Cavanagh & Komi, 1979; Colebatch et al., 1994; Brault et al., 2000; Forbes et al., 2013, 2020**) impose an irreducible linear phase roll-off (`Δφ = -360° · f · τ`), and cerebellar prediction compensates delays only partially (**Miall et al., 1993**).

Exposing all 10 literature-bounded neural delays, electromechanical delay, and 4 tunable pathway lead strengths (`tools/probe_lit_delays_and_lead.py`) produced immediate validation even *before* re-tuning controller gains: `0/20` aborts, a **56.6% drop** in `LatEC` phase loss (`1,137 → 493`), and `APEO @ 2.45 Hz` phase error dropping from `+22.2°` to `+9.1°`. Global TRUBA optimization with these realistic delays (`7157399–7157401`) is currently underway; within its first two generations, `LatEC` has already improved to `2,248` (`P = 483`) and `RollEC` phase loss to `349`.

---

## 2. Robustness Under Biological Sensorimotor Noise (5-Seed Ensemble)

Real sensory afferents and motor pools are noisy (**Faisal et al., 2008; Harris & Wolpert, 1998**). When we first enabled full 9-channel sensorimotor noise on a single 20-DOF run, lateral roll (`LatEC`) error appeared to jump by `+230%`—not because the controller destabilized, but because spontaneous sway aliased into the small `0.12 Hz` stimulus bin. Following **Happee et al.'s** actual human-experiment averaging protocol across **83 parallel TRUBA runs** (`0/83` aborts, 5 independent noise seeds at `noise_scale = 1.0`), the underlying transfer functions and functional behaviors remained remarkably invariant:

| Behavioral Task | Noiseless | 5-Seed Noisy Ensemble | Change | Biological Context |
| :--- | ---: | ---: | ---: | :--- |
| **`APEO` Pitch Bode** (`EnsFRF`) | `6,367` | `6,382` | `+0.23%` | Mean coherence $\bar{\gamma}^2 = 0.998$ |
| **`LatEC` Roll Bode** (`EnsFRF`) | `2,527` | `2,576` | `+1.95%` | Mean coherence $\bar{\gamma}^2 = 0.931$ |
| **`YawMA` Yaw Bode** (`EnsFRF`) | `4,238` | `4,126` | `-2.65%` | Mean coherence $\bar{\gamma}^2 = 0.999$ |
| **Voluntary 3D Mean Tracking Error** (`18 s`) | `2.49°` | `2.42°` | `-3.05%` | Pitch `1.69°`, Roll `0.27°`, Yaw `5.29°` |
| **C1 Horizontal Glide Error** (`4` cases) | `2.25 mm` | `2.21 mm` | `-1.54%` | Level skull tilt (`1.45°`) during glides |
| **3G Frontal Sled (Relaxed, $u = 0$)** | `45.9°` | `45.6°` | `-0.72%` | Inside human NBDL `40–47°` corridor |
| **3G Frontal Sled (Braced, $u = +1$)** | `26.2°` | `26.0°` | `-0.82%` | `-43%` flexion reduction vs. relaxed |
| **3G *Splenius Capitis* Peak Activation** | `0.573` | `0.579` | `+0.98%` | Matches Zheng et al. (2021) (`~0.60`) |

*(For the historical 6-DOF Kuo-ligament baseline that preceded the 20-DOF spine—where all 3 Bode axes cleared `< 5,000` (`14,022` combined), static Mahony tilt error reached `0.06°`, and `2g` false tilt was `0.0011°`—see [`PhD_6Month_Progress_Report.md`](PhD_6Month_Progress_Report.md) and [`unit_tests/README.md`](../unit_tests/README.md).)*

---

## 3. Honest Engineering Audit: What Still Needs Work?

Every iteration of this project progressed by exposing and diagnosing real defects rather than smoothing over them. Six honest limitations surfaced during testing, and four are either resolved or actively closing:

1. **High-frequency `APEO` & `YawMA` phase advance (`+47–50°` at `4–8 Hz`):**  
   *Cause:* Unrealistically short minimal delays (`0 ms` EMD) combined with `100%` causal lead over muscle activation lag.  
   *Current Status:* **Actively closing in TRUBA `7157399–7157401`** with literature-bounded delays and non-aggressive `alpha_lead_*` scaling.
2. **Voluntary `±50°` yaw steady-state shortfall (`5.3°` on 20-DOF; up to `13°–17°` on earlier 6-DOF):**  
   *Cause:* Weak axial muscle moment arms at extreme yaw fighting passive ligament/bushing restoring stiffness.  
   *Current Status:* **Partially solved** (cut by `-34.9%` using the 17D cortical adaptive RLS extension in unit test `B34`; scheduled for full v2 voluntary re-verification).
3. **Braced (`u = +1`) sled post-pulse extension rebound (`-13.6°` on 6-DOF):**  
   *Cause:* Cortical integral error accumulates during the forward flexion pulse and whips the head backward once deceleration ends.  
   *Current Status:* **Open** — requires anti-windup / zero-crossing integral reset during post-impact recovery.
4. **Voluntary pitch `~5.7 Hz` ringing at extreme `+50°` extension (observed on 6-DOF defaults):**  
   *Cause:* Hyper-elastic end-range ligament compression interacting with delayed CCR stretch feedback under passive-tuned cortical damping.  
   *Current Status:* **Mitigated on 20-DOF** (`1.69°` steady-state error in 5-seed ensemble); to be re-audited on the v2 lit-delay champion.
5. **C1 retraction pitch transient (`5.77°` on earlier 6-DOF):**  
   *Cause:* Euclidean kinematic nullspace projection leaked dynamic acceleration onto the skull (`188.9 rad/s²`).  
   *Current Status:* **Resolved on 20-DOF** via Khatib's inertia-weighted dynamically consistent projector (`3.96e-11 rad/s²` leak; `1.45°` skull tilt across 5 noisy seeds). *(See **`4A: Cortex M1 & VL/VA Thalamus`** in the Block Explorer.)*
6. **Coupled yaw during rapid `±35°` voluntary roll (`~10°–15°`):**  
   *Cause:* Natural 45°-inclined cervical facet geometry couples lateral bending with axial rotation (**Ishii et al., 2004, 2006; Panjabi et al., 2001**).  
   *Current Status:* **Accounted for physiologically** in Bode scoring via literature coupling tolerances (`docs/parameter_bounds_and_noise_calibration.md`), while excess voluntary drift remains a useful target for cortical damping tuning.

---

## 4. What Can Online Adaptation (`HeadNeckNeuralControllerAdaptive`) Fix Automatically?

To test whether the controller can self-correct without offline CMA-ES whenever the plant changes (for example, adding a `+1.5 kg` eccentric helmet or `35%` muscle fatigue), we built a coordinate-free Linear-in-the-Parameters (LIP) Recursive Least Squares subclass verified in unit tests `B31–B34`. In plain terms:

- **Mid-band Bode errors (`0.5–4 Hz`) & unexpected load/fatigue changes:** **Solved online in 3–5 runs.** Mode A Harmonic RLS cuts multisine residual error by **`-63.6%`** within 4 iterations, and Mode B Filtered-X RLS (guarded by a Control Barrier Function stability cone) cuts late helmet+fatigue RMS error by **`-35.2%`**.
- **Voluntary `±50°` yaw and C1 glide offsets:** **Solved in 2–4 runs** once cortical and nullspace columns are included (`17D` LIP extension in `B34`: `-34.9%` yaw error, `-39.6%` C1 shift error).
- **Repeated `2g/3g` sled impacts:** A single `200 ms` pulse is too brief for online convergence, but persisting learned weights across **3–5 repeated impacts** raises protective reflex bracing cleanly.
- **High-frequency `7.93 Hz` phase roll-off:** **Cannot be fixed by linear gain adaptation alone**—it reflects fundamental delay and filter-pole physics, which is why exposing physiological delays and `alpha_lead_*` directly in C++ was essential.

---

*Next Reading:* [Parameter Bounds & Noise Calibration](parameter_bounds_and_noise_calibration.md) · [Systematic Ablation & Virtual Lesion Plan](ablation_and_lesion_study_plan.md) · [Documentation Hub](README.md)
