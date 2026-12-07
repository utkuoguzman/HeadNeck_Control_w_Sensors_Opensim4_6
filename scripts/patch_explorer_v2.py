#!/usr/bin/env python3
"""Idempotently update neuromotor_block_explorer.html & docs/neuromotor_block_explorer.html
with Kuo 20-DOF v2 neck upgrades, GVS, Eye Plant v2 status, and Binaural Auditory + Pathway-1 anchor.
"""
from __future__ import annotations

import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_HTML = os.path.join(ROOT, "neuromotor_block_explorer.html")
DOCS_HTML = os.path.join(ROOT, "docs", "neuromotor_block_explorer.html")


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    if new in text:
        return text
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"Expected exactly 1 match for '{label}', found {cnt}")
    return text.replace(old, new, 1)


def _patch_title_and_tabs(text: str) -> str:
    text = _replace_once(
        text,
        "<title>Coordinate-Free Neuromotor Explorer — SO(3)/SE2(3) &amp; Covariant Tensor-Network Controller (6-DOF / 20-DOF Kuo + Khatib OSC + 12D LIP Adaptive RLS)</title>",
        "<title>Coordinate-Free Neuromotor Explorer — SO(3)/SE2(3) &amp; Covariant Tensor-Network Controller (Kuo 20-DOF v2 + GVS + Binocular Eyes + Binaural Auditory)</title>",
        "page title",
    )

    tab_anchor = """              <button onclick="selectTab('sub8_eye')" id="tab-sub8_eye" class="px-2.5 py-1 text-[13px] font-medium rounded border border-cyan-600 bg-cyan-50 text-cyan-900 hover:bg-cyan-100">👁️ 1C: Retina &amp; Visual Delay (S²)</button>"""
    tab_aud = tab_anchor + """\n              <button onclick="selectTab('sub9_aud')" id="tab-sub9_aud" class="px-2.5 py-1 text-[13px] font-medium rounded border border-emerald-600 bg-emerald-50 text-emerald-900 hover:bg-emerald-100">🔊 1D: Binaural Auditory (S²)</button>"""
    if 'id="tab-sub9_aud"' not in text:
        text = _replace_once(text, tab_anchor, tab_aud, "header sub9_aud button")

    arr_anchor = "['sub1', 'sub2', 'sub2b', 'sub3', 'sub3b', 'sub4', 'sub4b', 'sub4c', 'sub5', 'sub6', 'sub7', 'sub6_plant', 'sub8_eye', 'sub8_eye_b', 'sub8_eye_c', 'atlas']"
    arr_new = "['sub1', 'sub2', 'sub2b', 'sub3', 'sub3b', 'sub4', 'sub4b', 'sub4c', 'sub5', 'sub6', 'sub7', 'sub6_plant', 'sub8_eye', 'sub8_eye_b', 'sub8_eye_c', 'sub9_aud', 'atlas']"
    if "'sub9_aud'" not in text:
        text = _replace_once(text, arr_anchor, arr_new, "selectTab array")

    idle_anchor = "} else if (k === 'sub8_eye' || k === 'sub8_eye_b' || k === 'sub8_eye_c') {"
    idle_new = """} else if (k === 'sub9_aud') {
            btn.className = "px-2.5 py-1 text-[13px] font-medium rounded border border-emerald-600 bg-emerald-50 text-emerald-900 hover:bg-emerald-100";
          } else if (k === 'sub8_eye' || k === 'sub8_eye_b' || k === 'sub8_eye_c') {"""
    if "k === 'sub9_aud'" not in text:
        text = _replace_once(text, idle_anchor, idle_new, "selectTab idle emerald style")
    return text


def _patch_minimap(text: str) -> str:
    if 'id="brain-reg-cochlea"' in text:
        return text
    anchor = '          <text x="64" y="118" text-anchor="middle" font-family="sans-serif" font-size="5.8" fill="#3f3f46" font-weight="bold" pointer-events="none">Canals &amp; Otoliths</text>'
    addition = anchor + """
          <!-- Cochlea, Mastoid GVS Pad & Inferior Colliculus (Auditory / GVS) -->
          <circle id="brain-reg-cochlea" class="brain-region" cx="76" cy="115" r="5.2"/>
          <rect id="brain-reg-gvs" class="brain-region" x="60" y="103" width="7" height="12" rx="2"/>
          <ellipse id="brain-reg-ic" class="brain-region" cx="149" cy="81" rx="6.5" ry="4.2"/>"""
    text = _replace_once(text, anchor, addition, "minimap cochlea/gvs/ic regions")

    tract_anchor = '          <path id="brain-reg-tract_cn346" class="brain-tract" d="M 120,79 C 86,84 56,92 33,100"/>'
    tract_add = tract_anchor + '\n          <path id="brain-reg-tract_auditory" class="brain-tract" d="M 80,114 C 102,110 124,96 146,83 C 158,86 168,96 176,105"/>'
    text = _replace_once(text, tract_anchor, tract_add, "minimap auditory tract")
    return text


NEW_BLOCK_INFO = r"""      ,
      s2_gvs: {
        type: "📡 Sub2 Galvanic Vestibular Stimulation (Kwan 2019 + Allred 2024 + Forbes)",
        title: "📡 Binaural Bipolar / Monopolar GVS Current Injection into Bilateral CN VIII Afferents",
        purpose: "Purpose: Inject biophysically validated bilateral vestibular stimulation currents (cathodal excitation / anodal inhibition) through Reid's-plane canal projections, Kwan high-frequency lead zeros, Allred 4 s DC adaptation, and Forbes nonlinear saturation.",
        steps: [
          {
            text: "Generate left/right GVS waveforms (constant step, cosine ramp, sine, Schroeder multisine, CSV table, or OpenSim::Function), apply Forbes cathode>anode asymmetry α_asym and tanh saturation I_max, then evaluate Allred 4 s DC adaptation H_adp(s) and Kwan regular/irregular transfer dynamics.",
            latex: String.raw`\tilde{I}_e = I_{\max}\tanh\!\left(\frac{(1+\alpha_{\text{asym}}\tanh(I_e/0.1))\,I_e}{I_{\max}}\right), \qquad H_{\text{adp}}(s) = \frac{s + z_{\text{adp}}}{s + p_{\text{adp}}} \;\;(z_{\text{adp}}=0.10,\;p_{\text{adp}}=0.25\text{ rad/s})`,
            pseudo:
`// Hard zero switch: if (!get_enable_gvs()) return 0; also gated by enable_right/left_vestibular
// Kwan (2019) SCC lead/boost + Reid plane elevation gvs_reid_pitch_offset_deg & posterior G_p=1.38
reg_out[ear,c] += scale * w_c[c] * y_reg_spks[ear];
irr_out[ear,c] += irr_scale * w_c[c] * y_irr_spks[ear];`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Switches: enable_gvs (default: false; hard 0.0 when off), enable_left_vestibular, enable_right_vestibular",
          "Kwan / Allred / Forbes: gvs_adapt_pole = 0.25 rad/s, gvs_adapt_zero = 0.10 rad/s, gvs_fast_pole = 2578 rad/s",
          "Geometry & Gains: gvs_posterior_canal_gain = 1.38, gvs_human_shunt_scale = 0.14 deg/s, gvs_reid_pitch_offset_deg = 0 deg",
          "Outputs: dbg_gvs_currents_mA, dbg_gvs_omega_reg_head, dbg_gvs_omega_irr_head"
        ]
      },
      io_aud_room: {
        type: "🔊 External 5×4×10 m Shoebox Room, Doppler, Near-Field DVF & Torso Reflection",
        title: "🔊 Free-Running 48 kHz Binaural Acoustic Propagation & Reflection Engine",
        purpose: "Purpose: Render stationary world loudspeaker pressure fields to both skull ear drums inside the 5 m (depth) × 4 m (height) × 10 m (width) room (RT60 = 0.45 s) with sample-interpolated Doppler, near-field ILD boost, and torso comb filtering.",
        steps: [
          {
            text: "Sum direct path + 24 first-order/early ISM image sources + 4-delay Householder FDN late reverberation tail, incorporating fractional-delay Doppler from head motion relative to static world speakers, spherical-head 1/r near-field Distance Variation Function (DVF), and torso ellipsoid scatter.",
            latex: String.raw`p_{L/R}(t) = \sum_{s=1}^{N_{\text{spk}}}\!\Bigl[\frac{g_{\text{DVF}}(r)}{r_s}\,s_s\!\bigl(t - \tau_{\text{prop}}(t)\bigr) + \sum_{k=1}^{24}\text{ISM}_k + \mathbf{H}_{\text{FDN}}\,\mathbf{x}_{\text{tail}}(t)\Bigr] + \alpha_{\text{torso}}\,p_{\text{scat}}(t - \tau_{\text{torso}})`,
            pseudo:
`// 5 m (X depth) x 4 m (Y height) x 10 m (Z width), RT60 = 0.45 s, c = 343 m/s @ 48 kHz
// Zero RPY angles: all speaker & ear vectors use world/head Cartesian R_WH Transforms`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Room: room_dimensions_m = (5.0, 4.0, 10.0), room_rt60_s = 0.45 s, num_speakers (1..6)",
          "Physics: sample-interpolated Doppler (df = +2.92 Hz @ 1 m/s), near-field DVF ILD boost, torso ellipsoid comb",
          "Stepping: SimTK::PeriodicEventHandler(0.002 s) -> 96 samples/chunk @ 48 kHz"
        ]
      },
      s9_hrtf_carfac: {
        type: "🔊 Sub9 Cochlear & HRTF Transduction (osimAuditory.dll)",
        title: "🔊 HUTUBS Cartesian Real-SH HRTF Bank (L_max = 12) & 64-Ch Double-Precision CARFAC v2",
        purpose: "Purpose: Filter free-field eardrum waves through subject-specific Cartesian spherical-harmonic PINNA/head HRTFs and transduce basilar membrane traveling waves into compressed inner hair cell (IHC) phase-locked receptor potentials.",
        steps: [
          {
            text: "Synthesize continuous directional FIR HRTFs at 48 kHz using pure Cartesian polynomial Real SH basis Y_l^m(u_H) (zero spherical angles) pre-baked from HUTUBS SOFA banks (366,472 B/bank, ALIGN_SAMPLE = 32), then step 64-channel CARFAC v2 (OHC nonlinear damping + IHC half-wave LPF).",
            latex: String.raw`H_{L/R}(\mathbf{u}_H, f) = \sum_{\ell=0}^{12}\sum_{m=-\ell}^{\ell} c_{\ell,m}^{(L/R)}(f)\,Y_{\ell,m}^{\text{Cart}}(x_H, y_H, z_H), \qquad \text{IHC}_{L/R}[c,n] = \mathrm{LPF}\bigl(\mathrm{HWR}(\text{BM}_{L/R}[c,n])\bigr)`,
            pseudo:
`// Pure double precision CARFAC v2; chunk discontinuity < 5e-16 across PeriodicEventHandler(0.002)
// Compact checkpoint rollback map (max 66 chunks = 130 ms) ensures exact 0.0 Simbody determinism`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Banks: hutubs_pp1_meas_sh.bin, hutubs_pp1_sim_sh.bin (BEM), hutubs_pp2_meas_sh.bin (L_max=12)",
          "CARFAC v2: 64 channels (double), OHC intact ~0.62 dB/dB vs passive lesion 1.00 dB/dB, VS(500 Hz) ~0.60",
          "Lesions: left_ear_gain, right_ear_gain, enable_ohc_compression"
        ]
      },
      s9_brainstem_cues: {
        type: "🔊 Sub9 Binaural Brainstem Cues (MSO / LSO / DCN & Precedence Effect)",
        title: "🔊 MSO Normalized NCC ITD, LSO ILD, DCN Parseval Spectral Templates & Precedence Capture",
        purpose: "Purpose: Extract azimuth-disambiguating ITD/ILD cues and elevation/front-back pinna notch spectra while suppressing delayed room echoes via onset-triggered Precedence capture.",
        steps: [
          {
            text: "Compute per-lag Cauchy-Schwarz normalized cross-correlation (MSO ITD) over IHC nerve patterns, logarithmic ear-level difference (LSO ILD), differentiated bandpass spectral contrast vs Parseval-calibrated DCN HRTF templates, and dynamic onset Precedence gating (4× onset capture, 25 ms echo inhibit).",
            latex: String.raw`\rho_{\text{MSO}}(\tau) = \frac{\sum_c \sum_n x_L[c,n]\,x_R[c,n+\tau]}{\sqrt{\sum x_L^2\,\sum x_R^2}}, \qquad \text{ILD}_{\text{dB}} = 20\log_{10}\!\frac{\text{rms}_L}{\text{rms}_R}`,
            pseudo:
`// Precedence detector on chunk envelope ratio -> scales Bayesian eta by prec_eta_scale
// Onset capture locks localization onto leading click even with +5 ms +/-30 deg lagging echo`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "MSO: ±750 us lag grid, Cauchy-Schwarz NCC prevents onset edge phantom wraps",
          "DCN: differentiated sub-band contrast against runtime Parseval HRTF spectrum (dcn_spectral_weight)",
          "Precedence: ~25 ms echo suppression window, 4x onset eta capture"
        ]
      },
      s9_wallach_s2: {
        type: "🔭 Sub9 Inferior Colliculus S² Localization & Co-Rotating Q_wallach Belief",
        title: "🔭 Co-Rotating SO(3) Inertial-Proxy Belief on S², Wallach Front/Back Split & Audiogyral Bias",
        purpose: "Purpose: Maintain a 128-node Fibonacci posterior over stationary world source direction on S² with zero numerical grid diffusion by co-rotating template directions via vestibular angular velocity (plus optional audiogyral vestibular bias).",
        steps: [
          {
            text: "Advance co-rotating SO(3) belief frame Q_wallach using head angular rate (plus optional wallach_omega_bias_head for audiogyral illusions), evaluate log-likelihood logL_j across 128 S² Fibonacci directions via top-3 barycentric HRTF interpolation, and update posterior certainty R_bar * snr_gate * coh_gate.",
            latex: String.raw`\mathbf{Q}_w \leftarrow \mathbf{Q}_w \exp\!\bigl([(\boldsymbol{\omega}_H + \boldsymbol{\omega}_{\text{bias}})\Delta t]_\times\bigr), \qquad p_j^{+} \propto p_j^{\text{prior}}\,\exp\!\bigl(\eta\,\Delta\log L_j\bigr), \qquad c_{\text{aud}} = \bar{R}\,g_{\text{SNR}}\,g_{\text{coh}}`,
            pseudo:
`// coh_lin = clamp((itd_conf - 0.58) / 0.28, 0, 1); coh_gate = max(0.02, coh_lin^2)
// Outputs Stage::Velocity signals: auditory_dir_head, auditory_anchor_world, auditory_certainty`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Wallach SO(3): zero S^2 diffusion; resolves front (+X) vs rear (-X) under passive rotation with dcn=0",
          "Certainty: ~0.99 single static speaker vs ~0.19-0.26 diffuse 6-speaker surround",
          "Audiogyral Shift: wallach_omega_bias_head shifts perceived median-plane speaker laterally"
        ]
      },
      s4_aud_fusion: {
        type: "🔭 Sub2B Pathway-1 Auditory Orientation Anchor & Peterka Conflict Gate",
        title: "🔭 InferiorColliculusAuditoryPort → Dark-Room Mahony Attitude Anchor (Pathway-1 Only)",
        purpose: "Purpose: Anchor dark-room head attitude against stationary world loudspeakers via a rollback-safe 95 ms world-anchor lock-in and Peterka Bayesian conflict gate into the cerebellar Mahony observer—with zero coupling to SC gaze or voluntary targets.",
        steps: [
          {
            text: "Discover BinauralAuditorySensor Stage::Velocity outputs dynamically at connect time (zero link coupling). After t >= 0.095 s settling and certainty >= 0.55, latch world anchor m_W^lock = R̂_HW m̂_H and inject conflict-gated attitude innovation m̂_H × (R̂_HW^T m_W^lock) into tot_att_err_H.",
            latex: String.raw`\mathbf{e}_{\text{aud}}^{H} = \hat{\mathbf{m}}_{\text{aud}}^{H} \times \bigl(\hat{\mathbf{R}}_{HW}^\top \mathbf{m}_{\text{anchor}}^{W}\bigr), \qquad w_{\text{aud}} = \frac{c_{\text{aud}}}{1 + \|\mathbf{e}_{\text{aud}}^{H}\|^2/\sigma_{\text{aud}}^2}, \qquad \Delta\boldsymbol{\omega}_{\text{att}} \mathrel{+}= w_{\text{aud,m}}\,w_{\text{aud}}\,\mathbf{e}_{\text{aud}}^{H}`,
            pseudo:
`// Strict Pathway-1 boundary: enable_auditory_fusion defaults FALSE (0.0 ULP parity when off)
// Never modifies desired_rotation_vec, SC gaze, or FixationController saccade/pursuit targets`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Port: InferiorColliculusAuditoryPort (dbg_auditory_certainty, dbg_auditory_conflict_weight)",
          "Defaults: enable_auditory_fusion = false (neck-only default), w_auditory_mahony = 0.45, auditory_conflict_sigma = 0.30",
          "Verified: dark-room drift drops 2.76 deg -> 0.54 deg (B50.2), moving-speaker conflict gates 0.85 -> 0.08"
        ]
      },
      s4_rfn_reweight: {
        type: "🔭 Sub2B Fastigial rFN Continuous Peterka Tilt-vs-Translation Reweighting",
        title: "🔭 CerebellarRfnEcnPort Continuous Sensory Reweighting (APEO/LatEC vs PitchMA/RollEC)",
        purpose: "Purpose: Distinguish low-frequency Earth-vertical trunk tilt perturbations (PitchMA/RollEC) from horizontal translational sled/yaw motion (APEO/LatEC/YawMA) using variance-ratio gating s_rw in [0, 1] without step switches or translation regression.",
        steps: [
          {
            text: "Compare filtered trunk-tilt envelope rfn_tilt_env against filtered horizontal acceleration rfn_lin_env scaled by λ_lin, producing continuous Peterka gain s_rw to boost VCR tilt stabilization and selectively modulate the 8D orthogonal tilt tensor.",
            latex: String.raw`u_{\text{rw}} = \frac{e_{\text{tilt}}^2}{\sigma_{\text{tilt}}^2 + \lambda_{\text{lin}}\,e_{\text{lin}}^2}, \qquad s_{\text{rw}} = \frac{u_{\text{rw}}^2}{1 + u_{\text{rw}}^2} \in [0,1], \qquad \mathbf{K}_{\text{eff}} = \mathbf{K}_0 + s_{\text{rw}}\,\mathbf{K}_{\text{rw}}(\mathbf{K}_g, \mathbf{G}_\mu)`,
            pseudo:
`// Re-tuned v2 Layer-9 thresholds: rfn_tilt_sigma_rad = 0.019, rfn_lin_acc_weight = 0.00085
// Keeps APEO/LatEC/YawMA s_rw < 0.02 while raising RollEC/PitchMA s_rw > 0.55`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Thresholds: rfn_tilt_sigma_rad = 0.019 rad, rfn_lin_acc_weight = 0.00085, rfn_reweight_tau_s = 0.45 s",
          "Operators: rfn_kton_grav/musc, rfn_dsc_grav/musc, rfn_ccr_grav/musc, rfn_dccr_grav/musc",
          "Auxiliary: rfn_vcr_boost_gain, rfn_ccr_soften_frac, rfn_canal_lead_add_s, rfn_psc_boost_gain"
        ]
      },
      s2b_spinovest: {
        type: "📡 Sub3B C5–T1 Spinovestibular Tract → MVN/LVN Ascending Propriospinal Feedback",
        title: "📡 SpinovestibularC5T1Port Lower-Cervical Base-Shear Velocity & rFN Tilt Coupling",
        purpose: "Purpose: Relay delayed lower-cervical (C5–T1) segmental kinematics to brainstem vestibular nuclei and fastigial reweighting to damp lower-neck shear modes and reinforce whole-column stabilization.",
        steps: [
          {
            text: "Compute lower-cervical rotary pose/rate (ξ_low, ω_low) across caudal spine DOFs, filter through first-order tau_spinovest_filt (15 ms) with 4 ms axonal delay, and add stabilizing spinovestibular wrench τ_sv plus caudal tilt contribution c_spinovest_rfn to MVN/rFN.",
            latex: String.raw`\tau_{\text{sv}} = -k_{\text{sv}}\,\hat{\boldsymbol{\xi}}_{\text{low}} - d_{\text{sv}}\,\hat{\boldsymbol{\omega}}_{\text{low,filt}}, \qquad e_{\text{tilt,eff}} \mathrel{+}= c_{\text{sv,rfn}}\|\hat{\boldsymbol{\xi}}_{\text{low}}\|`,
            pseudo:
`// Active in HYOID_HeadNeckNeural_Model_Kuo20DOF_v2 (0.0 when gains == 0)
// Delay 4.0 ms; feeds SpinovestibularC5T1Port -> MVN/LVN torque sum`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Port: SpinovestibularC5T1Port (omega_low_raw_3, omega_low_filt_3, tau_spinovest_3)",
          "Parameters: k_spinovest_pos, d_spinovest_vel, c_spinovest_rfn, tau_spinovest_filt = 0.015 s"
        ]
      },
      s3b_retic: {
        type: "🔧 Sub3A Pontomedullary Reticulospinal (PRF/MRF) Tone & Compliance Dynamics",
        title: "🔧 ReticularFormationPrfMrfPort Dynamic Postural Tone & CCR Nullspace Share",
        purpose: "Purpose: Modulate tonic postural background stiffness, compliant lower-cervical CCR torque sharing, and slow reticulospinal postural damping via tau_retic_ode (45 ms).",
        steps: [
          {
            text: "Integrate bilateral pontomedullary reticulospinal state at tau_retic_ode = 45 ms, partition a compliant lower-cervical share retic_ccr_compliant_share along the nullspace chain, and apply reticulospinal postural velocity damping d_retic_postural.",
            latex: String.raw`\tau_{\text{ret}} = \mathrm{LPF}_{\tau_{\text{ret}}=45\text{ms}}\!\bigl(-d_{\text{ret}}\,\hat{\boldsymbol{\omega}}_{\text{neck}}\bigr), \qquad \mathbf{w}_{\text{ccr},d} = \mathbf{J}_\omega^\top\boldsymbol{\tau}_{\text{ccr}} + c_{\text{ret,ccr}}\mathbf{\Pi}_{\text{null}}^\top\mathbf{M}_d\mathbf{P}_{\text{comp}}\mathbf{I}_3^{-1}\boldsymbol{\tau}_{\text{ccr}}`,
            pseudo:
`// Enabled via enable_retic_dynamics = true in Kuo20DOF_v2.osim
// Feeds ReticularFormationPrfMrfPort -> spinal CCR compliance & System 5A tone`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Port: ReticularFormationPrfMrfPort | Switch: enable_retic_dynamics (true in v2)",
          "Parameters: tau_retic_ode = 0.045 s, retic_ccr_compliant_share, d_retic_postural"
        ]
      },
      s7_size_principle: {
        type: "💪 Sub5A v2 Henneman Size Principle & 8-Nucleus Port Architecture",
        title: "💪 Histochemical Slow-Before-Fast α-MN Recruitment & NEST-Ready BrainstemSpinalNuclei Ports",
        purpose: "Purpose: Weight Mode-4 motor allocation costs so slow-twitch postural stabilizers (Tier 1) carry tonic/low-force loads while fast-twitch movers (Tier 3) burst above |τ| > 3.5 N·m, alongside clean port structs for all 8 neural nuclei.",
        steps: [
          {
            text: "Compute burst gate s_burst = smoothstep01((||τ_pre|| - 3.5) / 12.0) and apply histochemical weighting henn_w[m] in [0.65, 1.40] using each muscle's slow_twitch_frac[m], biasing recruitment toward slow muscles at low torque and releasing fast muscles during high-g bursts.",
            latex: String.raw`w_{\text{Henn},m} = \mathrm{clamp}\!\Bigl(1 + k_{\text{sp}}\bigl(1 - 1.5\,s_{\text{burst}}\bigr)\bigl(f_{\text{slow},m} - 0.5\bigr),\; 0.65,\; 1.40\Bigr)`,
            pseudo:
`// Refactored across BrainstemSpinalNuclei.h (0.0 t0 regression vs monolithic controller):
// Ports: SpinovestibularC5T1, CerebellarRfnEcn, INC, MVN/LVN, SC, BG/PPN, PRF/MRF, LaminaVIII, LaminaVII/IX`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Switch: enable_size_principle_recruitment (true in v2), k_size_principle",
          "Verification (N1-N5): 26.8% slow boost at 1.5 N*m vs fast release at 15 N*m; 0.0 t0 parity"
        ]
      },
      s6_v2_wraps: {
        type: "💪 Sub5C Kuo20DOF v2: 3-Tier Histochemical Kinetics & Cazzola Cervical Wraps",
        title: "💪 40 Slow / 30 Mixed / 26 Fast Millard Muscles + 3 Analytic WrapCylinders + Neck-Only Default",
        purpose: "Purpose: Match human neck histochemistry across 96 cervical/hyoid muscles and prevent deep-flexion bone penetration or extension bowstringing—while keeping the eye plant, GVS, and auditory anchors isolated OFF during neck optimization.",
        steps: [
          {
            text: "Assign 3-tier Millard2012EquilibriumMuscle dynamics across 96 neck/hyoid muscles (zero change to Fmax/Lopt/Lts) and attach 3 analytic half-space WrapCylinders on C3/C4/C5 (zero neutral moment-arm change at q=0).",
            latex: String.raw`\text{Tier 1 Slow (40): } \tau_a=24\text{ms},\;\tau_d=58\text{ms},\;v_m=6.5\quad|\quad \text{Mixed (30): } 16/45/8.5\quad|\quad \text{Fast (26): } 10/32/11.5`,
            pseudo:
`// 3 Wraps: Extensor_c4_flex_wrap (-x on cerv4), Splen_c3_ext_wrap (+x on cerv3), SplenCerv_c5_flex_wrap (-x on cerv5)
// Kuo20DOF_v2 defaults: FixationController=False, 6 EYE_COORDS locked=True, 12 EOMs appliesForce=False`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "96 Neck Muscles: 40 Tier-1 Slow (deep/postural), 30 Tier-2 Mixed, 26 Tier-3 Fast (SCM/splenius/hyoid)",
          "Wraps: cerv4 (-x, r=18 mm), cerv3 (+x, r=15 mm), cerv5 lamina (-x, r=12 mm) — 0.0 deg neutral drift",
          "Neck-Only Isolation: FixationController off, 6 eye DOFs locked, GVS/Auditory/Visual flags false"
        ]
      }"""


def _patch_block_info(text: str) -> str:
    anchor_sys1 = """      sys_1: {
        type: "System 1 Overview",
        title: "System 1: Sensory Transduction (Subsystems 1A, 1B, 1C)",
        purpose: "Purpose: Transduce muscle stretch/tension/ligament strain (1A), 3D skull angular velocity & gravito-inertial acceleration (1B), and binocular retinal error/slip/horizon with 38 ms visual latency (1C) using strictly coordinate-free, Zero-Ground-Truth signals.",
        desc: "System 1 groups all peripheral sensory organs and primary afferent transport pathways before central state estimation or brainstem/spinal reflexes. Select a subsystem card below to inspect equations, parameters, and axonal conduction compensators.",
        latex: "",
        math: "",
        subsystems: [
          { code: "1A", name: "Proprioception Sensors", desc: "72/96 Mileusnic spindles (Ia/II), Lin & Crago GTO Ib, and 67/79 facet/ligament receptors.", tab: "sub3" },
          { code: "1B", name: "Vestibular Labyrinth", desc: "Semicircular canals, otolith maculae, and irregular/regular CN VIII afferents.", tab: "sub2" },
          { code: "1C", name: "Retina & Visual Delay (S²)", desc: "Binocular S² retinal slip/foveal error/horizon projection and 38 ms visual latency.", tab: "sub8_eye" }
        ],
        params: [
          "1A Pathways : Ia (+1.0 ms → Cord), II (+2.5 ms → Cord), Cuneocerebellar (3.0 ms → System 2)",
          "1B Pathways : Irregular CN VIII (2.0 ms → VCR / CB), Regular CN VIII (3.0 ms → VCR / CB)",
          "1C Pathways : Retinal transduction (8 ms) + Optic/V1/SC visual latency (38 ms)"
        ]
      },"""
    new_sys1 = """      sys_1: {
        type: "System 1 Overview",
        title: "System 1: Sensory Transduction (Subsystems 1A, 1B, 1C, 1D)",
        purpose: "Purpose: Transduce muscle stretch/tension/ligament strain (1A), 3D skull angular velocity/acceleration + GVS (1B), binocular retinal rays (1C), and 5×4×10 m binaural room acoustics + 64-ch CARFAC v2 (1D) using coordinate-free signals.",
        desc: "System 1 groups all peripheral sensory organs and primary afferent transport pathways before central state estimation or brainstem/spinal reflexes.",
        latex: "",
        math: "",
        subsystems: [
          { code: "1A", name: "Proprioception Sensors", desc: "72/96 Mileusnic spindles (Ia/II), Lin & Crago GTO Ib, and 67/79 facet/ligament receptors.", tab: "sub3" },
          { code: "1B", name: "Vestibular Labyrinth + GVS", desc: "Canals, otoliths, CN VIII afferents, plus Kwan/Allred/Forbes GVS stimulation.", tab: "sub2" },
          { code: "1C", name: "Retina & Visual Delay (S²)", desc: "Binocular S² retinal slip/foveal error/horizon projection and 38 ms visual latency.", tab: "sub8_eye" },
          { code: "1D", name: "Binaural Auditory (S²)", desc: "5×4×10 m ISM/FDN, HUTUBS Real-SH HRTF, 64-ch CARFAC v2, MSO/LSO/DCN & Q_wallach S².", tab: "sub9_aud" }
        ],
        params: [
          "1A Pathways : Ia (+1.0 ms → Cord), II (+2.5 ms → Cord), Cuneocerebellar (3.0 ms → System 2)",
          "1B Pathways : Irr/Reg CN VIII (2.0/3.0 ms) + optional Binaural Bipolar/Monopolar GVS",
          "1C / 1D : Visual latency 38 ms | Auditory 48 kHz (2 ms chunks) → Pathway-1 2B anchor only"
        ]
      },"""
    text = _replace_once(text, anchor_sys1, new_sys1, "sys_1 update")

    anchor_sys2 = """          { code: "2B", name: "Cerebellar State Estimation", desc: "SE₂(3) Mahony observer, d-DOF Tikhonov posture decoder, 1/D̂ depth belief & Peterka visual fusion.", tab: "sub4b" }
        ],
        params: [
          "Observers (2A) : Spindle ΔL̂/v̂, Canal ω̂_canal, Otolith f̂_oto",
          "State Fusion (2B) : SE₂(3) Mahony (R̂, v̂, p̂), Scalar Inverse-Depth (μ̂_D = 1/D̂), Peterka Conflict Gate"
        ]"""
    new_sys2 = """          { code: "2B", name: "Cerebellar State Estimation", desc: "SE₂(3) Mahony, d-DOF decoder, rFN Peterka tilt reweighting, 1/D̂ visual & Pathway-1 auditory anchor.", tab: "sub4b" }
        ],
        params: [
          "Observers (2A) : Spindle ΔL̂/v̂, Canal ω̂_canal, Otolith f̂_oto",
          "State Fusion (2B) : SE₂(3) Mahony, rFN Reweighting (σ=0.019), 1/D̂ Visual, Pathway-1 Auditory Conflict Gate"
        ]"""
    text = _replace_once(text, anchor_sys2, new_sys2, "sys_2 update")

    anchor_sys3 = """          { code: "3A", name: "Spinal Reflexes (CCR)", desc: "C1–C8 lamina VI/VII cervicocollic stretch, GTO Ib autogenic, and capsule protective reflexes.", tab: "sub3b" },
          { code: "3B", name: "Vestibular Nuclei (VCR)", desc: "MVN/SVN/LVN/DVN 3-axis VCR after subtracting cerebellar efference cancellation.", tab: "sub2b" },"""
    new_sys3 = """          { code: "3A", name: "Spinal Reflexes (CCR + Retic)", desc: "C1–C8 CCR stretch, GTO Ib, capsule reflexes & pontomedullary reticulospinal tone/compliance.", tab: "sub3b" },
          { code: "3B", name: "Vestibular Nuclei (VCR + SV)", desc: "MVN/SVN/LVN/DVN 3-axis VCR + C5–T1 spinovestibular tract after efference cancellation.", tab: "sub2b" },"""
    text = _replace_once(text, anchor_sys3, new_sys3, "sys_3 update")

    anchor_sys5 = """          { code: "5A", name: "Alpha Motoneurons (E/I RNN)", desc: "Mode 4 Proprioceptive S² Gain-Field Pure-ReLU E/I Lamina VII Rate-RNN (QP-Free) + Renshaw.", tab: "sub7" },
          { code: "5B", name: "NPH/INC & Nuclei III/IV/VI", desc: "Leaky SO(3) neural integrator (22 s), pulse-slide-step & QP-free Sherrington EOM pool.", tab: "sub8_eye_c" },
          { code: "5C", name: "Musculoskeletal & Eye Plant", desc: "72/96 Millard-SRS muscles, 67/79 Kuo ligaments, 6/20-DOF spine & binocular Tenon's globes.", tab: "sub6_plant" }"""
    new_sys5 = """          { code: "5A", name: "Alpha Motoneurons & Size Pr.", desc: "Mode 4 E/I Rate-RNN (QP-Free) + v2 Henneman Slow→Fast Size Principle & 8-Nucleus Ports.", tab: "sub7" },
          { code: "5B", name: "NPH/INC & Nuclei III/IV/VI", desc: "Leaky SO(3) neural integrator (22 s), pulse-slide-step & QP-free Sherrington EOM pool.", tab: "sub8_eye_c" },
          { code: "5C", name: "Kuo 20-DOF v2 & Eye Plant", desc: "96-muscle 3-tier histochemistry + 3 Cazzola C3-C5 wraps + 6/20-DOF spine & 12 EOMs.", tab: "sub6_plant" }"""
    text = _replace_once(text, anchor_sys5, new_sys5, "sys_5 update")

    bi_part = text.split("const BLOCK_INFO = {", 1)[1].split("const DIAGRAMS = {", 1)[0]
    if "s2_gvs:" not in bi_part:
        end_bi = """        params: [
          "5A Allocator : Mode 4 E/I RNN (26 S² prototypes, tau_gf = tau_pre = 5 ms, QP-Free)",
          "5B Integrator & Pool : NPH/INC tau_NI = 22 s, CN III/IV/VI axon = 2 ms (QP-Free)",
          "5C Plant : HYOID 6-DOF/72-mus or 20-DOF/96-mus + 12 Millard-spindle EOMs"
        ]
      }
    };"""
        new_end = """        params: [
          "5A Allocator : Mode 4 E/I RNN (QP-Free) + v2 Henneman Size Principle + BrainstemSpinalNuclei.h",
          "5B Integrator & Pool : NPH/INC tau_NI = 22 s, CN III/IV/VI axon = 2 ms (QP-Free)",
          "5C Plant : HYOID 20-DOF v2 (40 Slow / 30 Mixed / 26 Fast + 3 Wraps) + 12 EOMs (locked when neck-only)"
        ]
      }""" + NEW_BLOCK_INFO + "\n    };"
        text = _replace_once(text, end_bi, new_end, "append NEW_BLOCK_INFO")
    return text


def _patch_diagrams(text: str) -> str:
    # 1. sub2: expand height & add s2_gvs
    if "inspectBlock('s2_gvs'" not in text:
        text = _replace_once(
            text,
            '      sub2: {\n        breadcrumb: "System 1 / 1B: Vestibular Labyrinth (Canals, Otoliths & CN VIII Branches)",\n        svg: `\n          <svg viewBox="0 0 1180 570" class="w-full h-auto select-none">',
            '      sub2: {\n        breadcrumb: "System 1 / 1B: Vestibular Labyrinth (Canals, Otoliths & CN VIII Branches)",\n        svg: `\n          <svg viewBox="0 0 1180 658" class="w-full h-auto select-none">',
            "sub2 viewBox",
        )
        sub2_tail = """            <line x1="954" y1="516" x2="980" y2="516" stroke="#0284c7" stroke-width="1.4" marker-end="url(#arrow2)"/>
          </svg>"""
        sub2_add = """            <line x1="954" y1="516" x2="980" y2="516" stroke="#0284c7" stroke-width="1.4" marker-end="url(#arrow2)"/>

            <!-- GVS Current Generator & Kwan/Allred/Forbes Filter -->
            <g class="sim-block" data-brain="gvs,labyrinth,scarpa" onclick="inspectBlock('s2_gvs', this)">
              <rect x="12" y="564.0" width="540" height="78.0" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="2.0"/>
              <text x="282.0" y="579.0" text-anchor="middle" font-family="sans-serif" font-size="8.6" font-weight="bold" fill="#92400e">📡 Binaural GVS (Kwan Lead + Allred 4 s DC Adapt + Forbes Asymmetry)</text>
              <text x="22.0" y="594.0" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> Mastoid L/R waveform I(t) [enable_gvs, default: false] + Reid plane offset</text>
              <text x="22.0" y="608.0" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> Forbes cathode asym &amp; tanh sat → Allred 4s DC H_adp(s) → Kwan reg/irr SCC projection</text>
              <text x="22.0" y="622.0" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> Virtual ω_GVS → Bilateral Irregular &amp; Regular CN VIII fibers (gated by lesion flags)</text>
            </g>
            <polyline points="298,564 298,74 313,74" fill="none" stroke="#d97706" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#arrow2)"/>
            <polyline points="298,242 313,242" fill="none" stroke="#d97706" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#arrow2)"/>
          </svg>"""
        text = _replace_once(text, sub2_tail, sub2_add, "sub2 GVS insertion")

    # 2. sub2b: expand height & add s2b_spinovest
    if "inspectBlock('s2b_spinovest'" not in text:
        text = _replace_once(
            text,
            '      sub2b: {\n        breadcrumb: "System 3 / 3B: Vestibular Nuclei (VCR) & Efference Cancellation",\n        svg: `\n          <svg viewBox="0 0 1180 390" class="w-full h-auto select-none">',
            '      sub2b: {\n        breadcrumb: "System 3 / 3B: Vestibular Nuclei (VCR) & Efference Cancellation",\n        svg: `\n          <svg viewBox="0 0 1180 456" class="w-full h-auto select-none">',
            "sub2b viewBox",
        )
        sub2b_tail = """            <polyline points="693,167 702,167 702,247 980,247" fill="none" stroke="#0891b2" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arrow2b)"/>
          </svg>"""
        sub2b_add = """            <polyline points="693,167 702,167 702,247 980,247" fill="none" stroke="#0891b2" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arrow2b)"/>

            <!-- v2 Spinovestibular C5-T1 Tract -->
            <g class="sim-block" data-brain="spindles,cuneate,spinal" onclick="selectTab('sub3')">
              <rect x="18" y="362.0" width="156" height="32.0" rx="12" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
              <text x="96.0" y="375.5" text-anchor="middle" font-family="sans-serif" font-size="8.0" font-weight="bold" fill="#065f46">C5–T1 Pose/Vel (4 ms)</text>
              <text x="96.0" y="387.5" text-anchor="middle" font-family="sans-serif" font-size="6.8" font-style="italic" fill="#d97706">(Ascending Cervical Shear)</text>
            </g>
            <g class="sim-block" data-brain="spinal,vn,mvst" onclick="inspectBlock('s2b_spinovest', this)">
              <rect x="196" y="340.0" width="446" height="76.0" rx="6" fill="#f0f9ff" stroke="#0284c7" stroke-width="2.0"/>
              <text x="419.0" y="355.0" text-anchor="middle" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#0c4a6e">📡 v2 Spinovestibular Tract (SpinovestibularC5T1Port)</text>
              <text x="206.0" y="369.5" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> Caudal C5–T1 base pose/vel (ξ_low, ω_low @ 4.0 ms) + 15 ms LPF</text>
              <text x="206.0" y="383.5" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> −k_sv·ξ_low − d_sv·ω_low_filt + caudal tilt input c_sv_rfn → rFN</text>
              <text x="206.0" y="397.5" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> Segmental base-shear damping τ_spinovest[3] → MVN/LVN sum</text>
            </g>
            <line x1="174" y1="378" x2="194" y2="378" stroke="#0284c7" stroke-width="1.4" marker-end="url(#arrow2b)"/>
            <polyline points="642,378 678,378 678,184" fill="none" stroke="#0284c7" stroke-width="1.5" marker-end="url(#arrow2b)"/>
          </svg>"""
        text = _replace_once(text, sub2b_tail, sub2b_add, "sub2b spinovest insertion")

    # 3. sub3b: expand height & add s3b_retic
    if "inspectBlock('s3b_retic'" not in text:
        text = _replace_once(
            text,
            '      sub3b: {\n        breadcrumb: "System 3 / 3A: Spinal Reflexes (CCR, GTO Ib Autogenic & Capsule Protective)",\n        svg: `\n          <svg viewBox="0 0 1160 320" class="w-full h-auto select-none">',
            '      sub3b: {\n        breadcrumb: "System 3 / 3A: Spinal Reflexes (CCR, GTO Ib Autogenic & Capsule Protective)",\n        svg: `\n          <svg viewBox="0 0 1160 398" class="w-full h-auto select-none">',
            "sub3b viewBox",
        )
        sub3b_tail = """            <line x1="720" y1="205" x2="958" y2="205" stroke="#059669" stroke-width="1.5" marker-end="url(#arrow3b)"/>
          </svg>"""
        sub3b_add = """            <line x1="720" y1="205" x2="958" y2="205" stroke="#059669" stroke-width="1.5" marker-end="url(#arrow3b)"/>

            <!-- v2 Pontomedullary Reticulospinal Tract -->
            <g class="sim-block" data-brain="spinal,vn" onclick="inspectBlock('s3b_retic', this)">
              <rect x="208" y="284.0" width="484" height="82.0" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="2.0"/>
              <text x="450.0" y="299.0" text-anchor="middle" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#065f46">🔧 v2 Reticulospinal Tone &amp; CCR Compliance (ReticularFormationPrfMrfPort)</text>
              <text x="218.0" y="314.0" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> Estimated neck ω̂ &amp; task CCR wrench (enable_retic_dynamics = true in v2)</text>
              <text x="218.0" y="328.0" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> tau_retic_ode (45 ms) damping d_retic_postural + retic_ccr_compliant_share nullspace projection</text>
              <text x="218.0" y="342.0" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> Compliant spinal CCR routing &amp; postural background stabilization → Sub5A</text>
              <text x="450.0" y="356.5" text-anchor="middle" font-family="sans-serif" font-size="7.0" font-style="italic" fill="#d97706">(Pontomedullary Reticulospinal Nuclei PRF / MRF → C1–C8 Interneurons)</text>
            </g>
            <polyline points="692,325 720,325 720,205" fill="none" stroke="#059669" stroke-width="1.4" stroke-dasharray="4,2" marker-end="url(#arrow3b)"/>
            <line x1="450" y1="284" x2="450" y2="266" fill="none" stroke="#059669" stroke-width="1.2" stroke-dasharray="3,2"/>
          </svg>"""
        text = _replace_once(text, sub3b_tail, sub3b_add, "sub3b retic insertion")

    # 4. sub4b: expand height & add Pathway-1 auditory fusion + rFN sensory reweighting
    if "inspectBlock('s4_aud_fusion'" not in text:
        text = _replace_once(
            text,
            '      sub4b: {\n        breadcrumb: "System 2 / 2B: Cerebellar State Estimation (SE₂(3) Mahony, d-DOF Decoder, 1/D̂ Depth & Visual-Vestibular Fusion)",\n        svg: `\n          <svg viewBox="0 0 1180 360" class="w-full h-auto select-none">',
            '      sub4b: {\n        breadcrumb: "System 2 / 2B: Cerebellar State Estimation (SE₂(3) Mahony, d-DOF Decoder, 1/D̂ Depth & Visual-Vestibular Fusion)",\n        svg: `\n          <svg viewBox="0 0 1180 462" class="w-full h-auto select-none">',
            "sub4b viewBox",
        )
        sub4b_tail = """            <polyline points="1114,192 1114,216" fill="none" stroke="#7c3aed" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arrow4b)"/>
          </svg>"""
        sub4b_add = """            <polyline points="1114,192 1114,216" fill="none" stroke="#7c3aed" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arrow4b)"/>

            <!-- Row 3: Pathway-1 Auditory Orientation Anchor & rFN Sensory Reweighting -->
            <g class="sim-block" data-brain="cochlea,ic,tract_auditory" onclick="selectTab('sub9_aud')">
              <rect x="10" y="378.0" width="144" height="44.0" rx="12" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
              <text x="82.0" y="394.0" text-anchor="middle" font-family="sans-serif" font-size="8.0" font-weight="bold" fill="#065f46">🔊 1D: Binaural Aud.</text>
              <text x="82.0" y="407.0" text-anchor="middle" font-family="sans-serif" font-size="6.9" fill="#334155">dir_H[3], cert (Stage::Vel)</text>
            </g>
            <g class="sim-block" data-brain="ic,nodulus,fastigial,vn" onclick="inspectBlock('s4_aud_fusion', this)">
              <rect x="176" y="366.0" width="420" height="74.0" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="2.0"/>
              <text x="386.0" y="380.0" text-anchor="middle" font-family="sans-serif" font-size="8.3" font-weight="bold" fill="#065f46">🔭 Pathway-1 Auditory Anchor &amp; Conflict Gate (IC Port)</text>
              <text x="184.0" y="393.5" text-anchor="start" font-family="sans-serif" font-size="7.3" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> auditory_dir_head &amp; certainty (default: enable_auditory_fusion = false)</text>
              <text x="184.0" y="406.0" text-anchor="start" font-family="sans-serif" font-size="7.3" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> Rollback-safe 95 ms world-anchor lock + Peterka Bayesian conflict gate (σ=0.30)</text>
              <text x="184.0" y="418.5" text-anchor="start" font-family="sans-serif" font-size="7.3" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> Δω_aud → Mahony SE₂(3) ONLY (0.0 ULP when off; zero gaze/volition link)</text>
              <text x="386.0" y="431.0" text-anchor="middle" font-family="sans-serif" font-size="6.8" font-style="italic" fill="#059669">(Inferior Colliculus → Cerebellar Orientation Anchor)</text>
            </g>
            <g class="sim-block" data-brain="fastigial,nodulus" onclick="inspectBlock('s4_rfn_reweight', this)">
              <rect x="622" y="366.0" width="418" height="74.0" rx="6" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2.0"/>
              <text x="831.0" y="380.0" text-anchor="middle" font-family="sans-serif" font-size="8.3" font-weight="bold" fill="#4c1d95">🔭 rFN Continuous Peterka Tilt-vs-Translation Reweighting</text>
              <text x="630.0" y="393.5" text-anchor="start" font-family="sans-serif" font-size="7.3" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> Trunk tilt envelope e_tilt &amp; linear accel e_lin (σ=0.019, λ=0.00085)</text>
              <text x="630.0" y="406.0" text-anchor="start" font-family="sans-serif" font-size="7.3" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> Variance-ratio s_rw ∈ [0,1] → modulate 8D {Kg3, Gμ3} tilt tensor + boosts</text>
              <text x="630.0" y="418.5" text-anchor="start" font-family="sans-serif" font-size="7.3" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> CerebellarRfnEcnPort (s_rw, w_VCR, w_CCR) → 3A/3B Tilt Stabilization</text>
              <text x="831.0" y="431.0" text-anchor="middle" font-family="sans-serif" font-size="6.8" font-style="italic" fill="#7c3aed">(Fastigial / ECN Bimodal Sensory Reweighting)</text>
            </g>
            <line x1="154" y1="400" x2="174" y2="400" stroke="#059669" stroke-width="1.5" marker-end="url(#arrow4b)"/>
            <polyline points="596,396 608,396 608,126 632,126" fill="none" stroke="#059669" stroke-width="1.4" stroke-dasharray="4,2" marker-end="url(#arrow4b)"/>
            <polyline points="1040,400 1114,400 1114,254" fill="none" stroke="#7c3aed" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arrow4b)"/>
          </svg>"""
        text = _replace_once(text, sub4b_tail, sub4b_add, "sub4b aud_fusion & rfn insertion")

    # 5. sub7: expand height & add s7_size_principle
    if "inspectBlock('s7_size_principle'" not in text:
        text = _replace_once(
            text,
            '      sub7: {\n        breadcrumb: "System 5 / 5A: Alpha Motoneurons & Lamina VII E/I Rate-RNN (C1-C8 Spinal Cord)",\n        svg: `\n          <svg viewBox="0 0 1285 335" class="w-full h-auto select-none">',
            '      sub7: {\n        breadcrumb: "System 5 / 5A: Alpha Motoneurons & Lamina VII E/I Rate-RNN (C1-C8 Spinal Cord)",\n        svg: `\n          <svg viewBox="0 0 1285 412" class="w-full h-auto select-none">',
            "sub7 viewBox",
        )
        sub7_tail = """            <line x1="1156" y1="107" x2="1164" y2="107" stroke="#dc2626" stroke-width="1.4" marker-end="url(#arrow7)"/>
          </svg>"""
        sub7_add = """            <line x1="1156" y1="107" x2="1164" y2="107" stroke="#dc2626" stroke-width="1.4" marker-end="url(#arrow7)"/>

            <!-- v2 Henneman Size-Principle Recruitment & 8-Nucleus Port Isolation -->
            <g class="sim-block" data-brain="spinal,ventralroots" onclick="inspectBlock('s7_size_principle', this)">
              <rect x="342" y="314.0" width="540" height="78.0" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="2.0"/>
              <text x="612.0" y="329.0" text-anchor="middle" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#991b1b">💪 v2 Henneman Size-Principle Recruitment &amp; 8-Nucleus Port Architecture</text>
              <text x="352.0" y="344.0" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> Muscle slow-twitch fraction f_slow[m], |τ_pre|, BrainstemSpinalNuclei.h explicit ports</text>
              <text x="352.0" y="358.0" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> henn_w[m] prioritizes Tier-1 Slow stabilizers at low load; releases Tier-3 Fast above 3.5 N·m</text>
              <text x="352.0" y="372.0" text-anchor="start" font-family="sans-serif" font-size="7.5" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> Slow-ordered α recruitment + 0.0 t₀ regression NEST-ready nucleus interfaces</text>
            </g>
            <polyline points="434,314 434,246" fill="none" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="3,2"/>
            <polyline points="548,314 548,88 528,88" fill="none" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arrow7)"/>
          </svg>"""
        text = _replace_once(text, sub7_tail, sub7_add, "sub7 size_principle insertion")

    # 6. sub6_plant: expand height & add s6_v2_wraps
    if "inspectBlock('s6_v2_wraps'" not in text:
        text = _replace_once(
            text,
            '      sub6_plant: {\n        breadcrumb: "System 5 / 5C: Musculoskeletal & Eye Plant (72/96 Millard-SRS, 67/79 Ligaments, 12 EOMs, 6/20-DOF)",\n        svg: `\n          <svg viewBox="0 0 1160 445" class="w-full h-auto select-none">',
            '      sub6_plant: {\n        breadcrumb: "System 5 / 5C: Musculoskeletal & Eye Plant (72/96 Millard-SRS, 67/79 Ligaments, 12 EOMs, 6/20-DOF)",\n        svg: `\n          <svg viewBox="0 0 1160 532" class="w-full h-auto select-none">',
            "sub6_plant viewBox",
        )
        sub6_tail = """            <line x1="660" y1="204" x2="660" y2="350" stroke="#64748b" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arrow6p)"/>
          </svg>"""
        sub6_add = """            <line x1="660" y1="204" x2="660" y2="350" stroke="#64748b" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arrow6p)"/>

            <!-- v2 3-Tier Histochemistry & Cazzola Analytic Cervical Wrap Cylinders -->
            <g class="sim-block" data-brain="spindles,t1" onclick="inspectBlock('s6_v2_wraps', this)">
              <rect x="210" y="432.0" width="590" height="78.0" rx="6" fill="#f1f5f9" stroke="#475569" stroke-width="2.0"/>
              <text x="505.0" y="447.0" text-anchor="middle" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#1e293b">💪 Kuo20DOF_v2 Upgrades: 3-Tier Histochemistry &amp; 3 Cazzola Cervical WrapCylinders</text>
              <text x="220.0" y="462.0" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Histochemistry (96 Neck):</tspan> 40 Tier-1 Slow (24/58 ms, vmax 6.5) · 30 Mixed (16/45, 8.5) · 26 Fast (10/32, 11.5)</text>
              <text x="220.0" y="476.0" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Analytic Wraps (0 Neutral Drift):</tspan> Extensor_c4_flex (-x) · Splen_c3_ext (+x) · SplenCerv_c5_flex (-x)</text>
              <text x="220.0" y="490.0" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Neck-Only Default Isolation:</tspan> FixationController=false, 6 eye DOFs locked, 12 EOMs appliesForce=false (unlocked in Layer 10)</text>
            </g>
            <polyline points="210,471 190,471 190,73 208,73" fill="none" stroke="#64748b" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arrow6p)"/>
          </svg>"""
        text = _replace_once(text, sub6_tail, sub6_add, "sub6_plant v2_wraps insertion")

    # 7. sub9_aud new DIAGRAMS tab
    if "sub9_aud:" not in text:
        sub8_anchor = "      sub8_eye: {"
        sub9_diagram = """      sub9_aud: {
        breadcrumb: "System 1 / 1D: Binaural Room Acoustics, HUTUBS HRTF, CARFAC v2 & Wallach S² Belief (osimAuditory)",
        svg: `
          <svg viewBox="0 0 1180 245" class="w-full h-auto select-none">
            <defs>
              <marker id="arrow9" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
              </marker>
            </defs>

            <text paint-order="stroke" stroke="#ffffff" stroke-width="2.8" stroke-linejoin="round" x="14" y="20" font-family="sans-serif" font-size="12.5" font-weight="bold" fill="#065f46">SUB9: NATIVE C++ BINAURAL AUDITORY ENGINE (5×4×10 m ROOM → 64-CH CARFAC v2 → MSO/LSO/DCN → Q_wallach S² → PATHWAY-1)</text>

            <g class="sim-block" data-brain="cochlea" onclick="inspectBlock('io_aud_room', this)">
              <rect x="14" y="44" width="234" height="148" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.9"/>
              <text x="131" y="62" text-anchor="middle" font-family="sans-serif" font-size="8.6" font-weight="bold" fill="#065f46">🔊 5×4×10 m Shoebox Room</text>
              <text x="24" y="80" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> Static world speakers + R_WH</text>
              <text x="24" y="95" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> 24-img ISM + 4-ch Householder</text>
              <text x="24" y="110" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155">    FDN (RT60=0.45 s), Doppler,</text>
              <text x="24" y="125" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155">    near-field DVF &amp; torso comb</text>
              <text x="24" y="142" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> 48 kHz L/R waves (96 smp)</text>
              <text x="131" y="176" text-anchor="middle" font-family="sans-serif" font-size="6.8" font-style="italic" fill="#059669">(Free-Running Acoustic Field)</text>
            </g>

            <g class="sim-block" data-brain="cochlea" onclick="inspectBlock('s9_hrtf_carfac', this)">
              <rect x="276" y="44" width="248" height="148" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="2.0"/>
              <text x="400" y="62" text-anchor="middle" font-family="sans-serif" font-size="8.6" font-weight="bold" fill="#065f46">🔊 HUTUBS SH-HRTF &amp; CARFAC v2</text>
              <text x="286" y="80" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> Direct + reflected L/R rays</text>
              <text x="286" y="95" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> L_max=12 Cart. Real-SH FIR +</text>
              <text x="286" y="110" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155">    64-ch double CARFAC (OHC/IHC)</text>
              <text x="286" y="125" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155">    + 66-ckpt Simbody rollback</text>
              <text x="286" y="142" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> Phase-locked IHC[64] + BM</text>
              <text x="400" y="176" text-anchor="middle" font-family="sans-serif" font-size="6.8" font-style="italic" fill="#059669">(PeriodicEventHandler 0.002 s)</text>
            </g>

            <g class="sim-block" data-brain="cochlea,tract_auditory" onclick="inspectBlock('s9_brainstem_cues', this)">
              <rect x="552" y="44" width="240" height="148" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="2.0"/>
              <text x="672" y="62" text-anchor="middle" font-family="sans-serif" font-size="8.6" font-weight="bold" fill="#065f46">🔊 MSO / LSO / DCN &amp; Precedence</text>
              <text x="562" y="80" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> Bilateral IHC &amp; OHC channels</text>
              <text x="562" y="95" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> Cauchy-Schwarz NCC ITD,</text>
              <text x="562" y="110" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155">    log ILD, DCN notch spectra &amp;</text>
              <text x="562" y="125" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155">    4× onset Precedence echo gate</text>
              <text x="562" y="142" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> ITD, ILD, obs_spec, η</text>
              <text x="672" y="176" text-anchor="middle" font-family="sans-serif" font-size="6.8" font-style="italic" fill="#059669">(SOC / DCN Binaural Pathways)</text>
            </g>

            <g class="sim-block" data-brain="ic,tract_auditory" onclick="inspectBlock('s9_wallach_s2', this)">
              <rect x="820" y="44" width="218" height="148" rx="8" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2.0"/>
              <text x="929" y="62" text-anchor="middle" font-family="sans-serif" font-size="8.6" font-weight="bold" fill="#4c1d95">🔭 IC S² &amp; Q_wallach SO(3)</text>
              <text x="830" y="80" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">In:</tspan> Cues + ω_H (+ bias)</text>
              <text x="830" y="95" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Do:</tspan> Co-rotate 128-dir S² belief</text>
              <text x="830" y="110" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155">    Q_wallach (0 grid diffusion);</text>
              <text x="830" y="125" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155">    Bayesian posterior update</text>
              <text x="830" y="142" text-anchor="start" font-family="sans-serif" font-size="7.4" fill="#334155"><tspan font-weight="bold" fill="#0f172a">Out:</tspan> dir_H, anchor_W, cert</text>
              <text x="929" y="176" text-anchor="middle" font-family="sans-serif" font-size="6.8" font-style="italic" fill="#4c1d95">(Inferior Colliculus Map)</text>
            </g>

            <g class="sim-block" data-brain="ic,nodulus,fastigial" onclick="selectTab('sub4b')">
              <rect x="1062" y="78" width="106" height="80" rx="12" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
              <text x="1115" y="101" text-anchor="middle" font-family="sans-serif" font-size="8.2" font-weight="bold" fill="#065f46">→ 2B: Pathway-1</text>
              <text x="1115" y="116" text-anchor="middle" font-family="sans-serif" font-size="7.4" font-weight="bold" fill="#065f46">Mahony Anchor</text>
              <text x="1115" y="132" text-anchor="middle" font-family="sans-serif" font-size="6.4" fill="#334155">Zero SC Gaze /</text>
              <text x="1115" y="143" text-anchor="middle" font-family="sans-serif" font-size="6.4" fill="#334155">Volition Coupling</text>
            </g>

            <line x1="248" y1="118" x2="274" y2="118" stroke="#059669" stroke-width="1.6" marker-end="url(#arrow9)"/>
            <line x1="524" y1="118" x2="550" y2="118" stroke="#059669" stroke-width="1.6" marker-end="url(#arrow9)"/>
            <line x1="792" y1="118" x2="818" y2="118" stroke="#059669" stroke-width="1.6" marker-end="url(#arrow9)"/>
            <line x1="1038" y1="118" x2="1060" y2="118" stroke="#059669" stroke-width="1.6" marker-end="url(#arrow9)"/>
            <text x="590" y="222" text-anchor="middle" font-family="monospace" font-size="8.0" fill="#065f46" font-weight="bold">Strict Zero-RPY C++17 · Stage::Velocity Dynamic Outputs · enable_auditory_fusion defaults FALSE (0.0 ULP parity when disabled)</text>
          </svg>
        `
      },
"""
        text = _replace_once(text, sub8_anchor, sub9_diagram + sub8_anchor, "insert DIAGRAMS.sub9_aud")

    # 8. atlas_simple text updates
    text = _replace_once(
        text,
        '<text x="34" y="308" text-anchor="start" font-family="sans-serif" font-size="8.2" fill="#0f766e" font-weight="bold">1A: Proprioception | 1B: Vestibular | 1C: Retina</text>',
        '<text x="34" y="308" text-anchor="start" font-family="sans-serif" font-size="7.6" fill="#0f766e" font-weight="bold">1A: Prop | 1B: Vest+GVS | 1C: Eye | 1D: Aud</text>',
        "atlas_simple sys_1 line",
    )
    text = _replace_once(
        text,
        '<text x="144" y="348" text-anchor="middle" font-family="monospace" font-size="8.4" font-weight="bold" fill="#0f766e">1A · 1B · 1C — Click to explore</text>',
        '<text x="144" y="348" text-anchor="middle" font-family="monospace" font-size="8.2" font-weight="bold" fill="#0f766e">1A · 1B · 1C · 1D — Click to explore</text>',
        "atlas_simple sys_1 pill",
    )
    text = _replace_once(
        text,
        '<text x="732" y="358" text-anchor="start" font-family="sans-serif" font-size="8.6" fill="#334155">  d-DOF posture, 1/D̂ depth &amp; visual conflict gating</text>',
        '<text x="732" y="358" text-anchor="start" font-family="sans-serif" font-size="8.3" fill="#334155">  posture, 1/D̂ visual, Pathway-1 auditory &amp; rFN s_rw</text>',
        "atlas_simple sys_2 line",
    )
    text = _replace_once(
        text,
        '<text x="408" y="348" text-anchor="start" font-family="sans-serif" font-size="8.5" fill="#334155">  via CCR, VCR, aVOR/tVOR/COR &amp; SC gaze</text>',
        '<text x="408" y="348" text-anchor="start" font-family="sans-serif" font-size="8.2" fill="#334155">  via CCR+Retic, VCR+Spinovest, VOR/COR &amp; SC</text>',
        "atlas_simple sys_3 line",
    )
    text = _replace_once(
        text,
        '<text x="372" y="607" text-anchor="start" font-family="sans-serif" font-size="8.7" fill="#334155">• Actuates 72/96 neck muscles, 67/79 ligaments &amp; 12 extraocular muscles</text>',
        '<text x="372" y="607" text-anchor="start" font-family="sans-serif" font-size="8.3" fill="#334155">• 96 3-tier muscles + 3 Cazzola wraps + Size Principle + 12 EOMs</text>',
        "atlas_simple sys_5 line",
    )

    # 9. Detailed atlas: add 1D Binaural Auditory block + GVS note in 1B
    if "selectTab('sub9_aud')" not in text:
        text = _replace_once(
            text,
            '<text x="127" y="267" text-anchor="middle" font-family="sans-serif" font-size="8.6" fill="#0c4a6e" font-weight="bold">1B: Vestibular Labyrinth (Sensory)</text>',
            '<text x="127" y="267" text-anchor="middle" font-family="sans-serif" font-size="8.3" fill="#0c4a6e" font-weight="bold">1B: Vestibular Labyrinth &amp; GVS</text>',
            "atlas 1B title",
        )
        atlas_1b_anchor = """              <text x="127" y="324" text-anchor="middle" font-family="sans-serif" font-size="5.8" fill="#15803d">(comes from rate-sensitive canal/otolith afferent zeros)</text>
            </g>"""
        atlas_1d_add = atlas_1b_anchor + """

            <!-- 1D: Binaural Auditory Engine (EMERALD #059669 Contour) -->
            <g class="sim-block" data-brain="cochlea,ic,tract_auditory" onclick="selectTab('sub9_aud')">
              <rect x="20" y="346" width="214" height="72" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="2.0"/>
              <text x="127" y="360" text-anchor="middle" font-family="sans-serif" font-size="8.2" fill="#065f46" font-weight="bold">1D: Binaural Auditory &amp; IC (S²)</text>
              <text x="30" y="373" text-anchor="start" font-family="sans-serif" font-size="6.8" fill="#475569">• 5×4×10 m ISM/FDN + HUTUBS SH HRTF</text>
              <text x="30" y="384" text-anchor="start" font-family="sans-serif" font-size="6.8" fill="#475569">• 64-ch CARFAC v2, MSO/LSO/DCN, Q_wallach</text>
              <text x="127" y="399" text-anchor="middle" font-family="monospace" font-size="5.6" fill="#065f46" font-weight="bold">⏱ 48 kHz (2 ms chunks) → Pathway-1 2B Anchor</text>
              <text x="127" y="409" text-anchor="middle" font-family="sans-serif" font-size="5.4" fill="#15803d">(default off; Peterka conflict-gated in Mahony)</text>
            </g>
            <path d="M 234,382 L 416,382 L 416,520 L 686,520 L 686,434 L 698,434" fill="none" stroke="#059669" stroke-width="2.0" stroke-dasharray="4,2" marker-end="url(#at-emerald)"/>"""
        text = _replace_once(text, atlas_1b_anchor, atlas_1d_add, "atlas 1D auditory insertion")

    return text


def _patch_brain_map(text: str) -> str:
    text = _replace_once(
        text,
        '      sys_1:            { regions: "spindles,drg,cuneate,labyrinth,otolith,scarpa,retina,tract_optic", label: "System 1: Sensory Transduction (1A, 1B, 1C)" },',
        '      sys_1:            { regions: "spindles,drg,cuneate,labyrinth,otolith,scarpa,retina,tract_optic,cochlea,gvs,ic,tract_auditory", label: "System 1: Sensory Transduction (1A, 1B+GVS, 1C, 1D)" },',
        "BRAIN_MAP sys_1",
    )
    text = _replace_once(
        text,
        '      sys_2:            { regions: "spinocerebellum,nodulus,fastigial,vn,v1,sc", label: "System 2: State Estimation (2A, 2B)" },',
        '      sys_2:            { regions: "spinocerebellum,nodulus,fastigial,vn,v1,sc,ic", label: "System 2: State Estimation (2A, 2B + Aud/rFN)" },',
        "BRAIN_MAP sys_2",
    )
    bm_part = text.split("const BRAIN_MAP = {", 1)[1].split("function highlightBrain", 1)[0]
    if "s2_gvs" not in bm_part:
        end_bm = '      s8_eom_pool       : { regions: "oculomotor,tract_cn346,retina", label: "QP-Free Oculomotor Nuclei (III, IV, VI) Sherrington Motor Pool" }\n    };'
        add_bm = """      s8_eom_pool       : { regions: "oculomotor,tract_cn346,retina", label: "QP-Free Oculomotor Nuclei (III, IV, VI) Sherrington Motor Pool" },
      s2_gvs            : { regions: "gvs,labyrinth,scarpa,vn", label: "Binaural GVS (Kwan/Allred/Forbes) → CN VIII" },
      io_aud_room       : { regions: "cochlea", label: "5×4×10 m Room Acoustics, Doppler, DVF & Torso" },
      s9_hrtf_carfac    : { regions: "cochlea", label: "HUTUBS Cartesian Real-SH HRTF & 64-ch CARFAC v2" },
      s9_brainstem_cues : { regions: "cochlea,tract_auditory", label: "MSO NCC ITD, LSO ILD, DCN & Precedence Gate" },
      s9_wallach_s2     : { regions: "ic,tract_auditory", label: "Inferior Colliculus Q_wallach SO(3) Belief on S²" },
      s4_aud_fusion     : { regions: "ic,nodulus,fastigial,vn", label: "Pathway-1 Auditory Orientation Anchor & Conflict Gate" },
      s4_rfn_reweight   : { regions: "fastigial,nodulus", label: "Fastigial rFN Continuous Peterka Tilt Reweighting" },
      s2b_spinovest     : { regions: "spinal,cuneate,vn,mvst", label: "C5–T1 Spinovestibular Tract → MVN/LVN" },
      s3b_retic         : { regions: "spinal,vn", label: "Pontomedullary Reticulospinal Tone & CCR Compliance" },
      s7_size_principle : { regions: "spinal,ventralroots", label: "v2 Henneman Size-Principle & 8-Nucleus Ports" },
      s6_v2_wraps       : { regions: "spindles,t1", label: "Kuo20DOF v2: 3-Tier Muscles & 3 Cazzola WrapCylinders" }
    };"""
        text = _replace_once(text, end_bm, add_bm, "append BRAIN_MAP entries")
    return text


def main() -> int:
    with open(SRC_HTML, "r", encoding="utf-8") as f:
        text = f.read()

    text = _patch_title_and_tabs(text)
    text = _patch_minimap(text)
    text = _patch_block_info(text)
    text = _patch_diagrams(text)
    text = _patch_brain_map(text)

    with open(SRC_HTML, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    shutil.copy2(SRC_HTML, DOCS_HTML)
    print(f"Patched & mirrored cleanly: {SRC_HTML} & {DOCS_HTML} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
