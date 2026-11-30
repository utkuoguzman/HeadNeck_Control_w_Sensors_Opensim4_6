#!/usr/bin/env python3
"""Update docs/open_research_day_2026_poster.html and docs/neuromotor_block_explorer.html
(plus synced copies) with finalized Coordinate-Free (Zero-RPY) architecture, equations,
and fresh verified < 5,000 Bode, Mahony SE2(3), Voluntary 3D, C1 Shift, 2g/3g Sled,
and 33/33 TDD Phases 1-3 results.
"""
from __future__ import annotations

import base64
import html
import json
import os
import re
import shutil
from PIL import Image

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
ART_DIR = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae"
RES_DIR = os.path.join(_ROOT, "results")

POSTER_PATH = os.path.join(_ROOT, "docs", "open_research_day_2026_poster.html")
EXPLORER_DOCS = os.path.join(_ROOT, "docs", "neuromotor_block_explorer.html")
EXPLORER_ROOT = os.path.join(_ROOT, "neuromotor_block_explorer.html")


def _b64_png(abs_path: str) -> str:
    with open(abs_path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def make_poster_strips() -> dict[str, str]:
    """Crop crisp wide-aspect top-row strips from fresh 180-dpi master PNGs."""
    strips = {}

    im_vol = Image.open(os.path.join(ART_DIR, "coord_free_voluntary_tracking.png"))
    w, h = im_vol.size
    crop_vol = im_vol.crop((0, int(0.042 * h), w, int(0.278 * h)))
    p_vol = os.path.join(ART_DIR, "poster_voluntary_3d_strip.png")
    crop_vol.save(p_vol)
    shutil.copyfile(p_vol, os.path.join(RES_DIR, "poster_voluntary_3d_strip.png"))
    strips["voluntary"] = _b64_png(p_vol)

    im_sled = Image.open(os.path.join(ART_DIR, "coord_free_sled_2g_3g_urgency.png"))
    w, h = im_sled.size
    crop_sled = im_sled.crop((0, int(0.055 * h), w, int(0.530 * h)))
    p_sled = os.path.join(ART_DIR, "poster_sled_2g_3g_strip.png")
    crop_sled.save(p_sled)
    shutil.copyfile(p_sled, os.path.join(RES_DIR, "poster_sled_2g_3g_strip.png"))
    strips["sled"] = _b64_png(p_sled)

    im_sh = Image.open(os.path.join(ART_DIR, "coord_free_c1_shift_command.png"))
    w, h = im_sh.size
    crop_sh = im_sh.crop((0, int(0.055 * h), w, int(0.525 * h)))
    p_sh = os.path.join(ART_DIR, "poster_c1_shift_strip.png")
    crop_sh.save(p_sh)
    shutil.copyfile(p_sh, os.path.join(RES_DIR, "poster_c1_shift_strip.png"))
    strips["shift"] = _b64_png(p_sh)

    print("[OK] Generated 3 cropped poster strip PNGs.")
    return strips


def _sub_exact(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise ValueError(f"Could not find target block for [{label}]")
    return text.replace(old, new, 1)


def update_poster(strips: dict[str, str]) -> None:
    bode = json.load(open(os.path.join(_ROOT, "logs", "standard_plot_summary.json"), "r", encoding="utf-8"))
    master = json.load(open(os.path.join(_ROOT, "logs", "coord_free_master_metrics.json"), "r", encoding="utf-8"))

    with open(POSTER_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. Title & Header Title
    text = _sub_exact(
        text,
        "<title>ORD 2026 Poster — Biophysically Realistic 3-Axis Musculoskeletal Head–Neck Stabilization</title>",
        "<title>ORD 2026 Poster — Coordinate-Free Tensor-Network Control of 3D Head–Neck Stabilization</title>",
        "poster html title",
    )
    text = _sub_exact(
        text,
        "Biophysically Realistic 3-Axis Musculoskeletal Head–Neck Stabilization via Vestibulocollic (VCR) and Cervicocollic (CCR) Reflexes, Sensor Fusion, and Efference Copy Cancellation",
        "Coordinate-Free Geometric (SO(3)/SE₂(3)) &amp; Covariant Tensor-Network Control of 3D Human Head–Neck Stabilization, Volition, Impact Bracing &amp; Online Adaptation",
        "poster h1",
    )

    # 2. Section 1: Problem & Sensory-Driven Control
    old_sec1 = """            <div class="sec-head" style="margin-bottom:4px;">
              <h2 class="sec-title">1. Stabilization Problem &amp; Sensory-Driven Control</h2>
            </div>
            <ul style="font-size:10.5px; line-height:1.20; margin:0; padding-left:15px; display:flex; flex-direction:column; gap:3px;">
              <li>Stabilizing the human head in 3D space during translational and rotational trunk perturbations requires controlling an inherently unstable <strong>6-DOF double-inverted cervical pendulum</strong> (<span class="mono">C0–C2</span> &amp; <span class="mono">C2–T1</span>) under strict biological timing, anatomical, and actuator constraints:</li>
              <li><strong>Gravitational &amp; Anatomical Asymmetry:</strong> Anterior skull COM produces $+4.24\\,\\text{N}\\cdot\\text{m}$ resting flexion torque; 40 extensors ($49.5\\,\\text{N}\\cdot\\text{m}$) outweigh 24 flexors ($16.0\\,\\text{N}\\cdot\\text{m}$) $3.09:1$, while oblique muscles cross-couple Pitch, Roll, and Yaw and can induce intervertebral S-buckling ($q_1-q_2$).</li>
              <li><strong>Pull-Only Hill-Type Actuation &amp; Resting Equilibrium:</strong> 72 musculotendon units (<span class="mono">Millard12Eq</span>) cannot push ($u_i \\ge u_{\\min,i}$) and introduce $\\sim 30\\text{–}50\\,\\text{ms}$ activation–contraction phase lag; resting co-contraction ($\\mathbf{u}_{\\min}$) is solved within 4 human cervical EMG bands to maintain static equilibrium.</li>
              <li><strong>Multi-Loop Axonal Conduction Latencies:</strong> Conduction delays span $1.0\\text{–}14.5\\,\\text{ms}$ across five anatomical segments, closing three distinct feedback loops: <strong>Spinal VCR ($10\\,\\text{ms}$)</strong>, <strong>Spinal CCR ($15\\,\\text{ms}$)</strong>, and <strong>Cortical Control ($40\\,\\text{ms}$)</strong>.</li>
              <li><strong>Sensory Ambiguity &amp; Self-Motion Cancellation:</strong> Otoliths sense gravitoinertial specific force ($\\mathbf{a}-\\mathbf{g}$) rather than tilt alone, while fusimotor $\\gamma$-drive alters spindle gain—requiring cerebellar efference copy cancellation and parallel reference-spindle subtraction.</li>
            </ul>"""
    new_sec1 = """            <div class="sec-head" style="margin-bottom:4px;">
              <h2 class="sec-title">1. Stabilization Problem &amp; Coordinate-Free Tensor Control</h2>
            </div>
            <ul style="font-size:10.4px; line-height:1.19; margin:0; padding-left:15px; display:flex; flex-direction:column; gap:3px;">
              <li>Stabilizing the human head in 3D requires controlling an unstable cervical spine (<strong>6-DOF/72-muscle</strong> &amp; <strong>20-DOF/98-muscle</strong> <span class="mono">KuoLigaments</span> plants, 67 bilinear rate-dependent ligaments) with <strong>zero ground-truth coordinates</strong> and <strong>zero RPY/Euler controller gains</strong>:</li>
              <li><strong>Intrinsic Covariant Tensor Basis:</strong> Four pulled-back Simbody physical tensors $\\{\\mathbf{I}_3, \\mathbf{K}_{g,3}, \\mathbf{K}_{\\text{disc},3}, \\mathbf{G}_{\\mu,3}\\}$ + horizontal Schur complements $\\mathbf{G}_{\\mu,H\\leftarrow g}\\mathbf{G}_{\\mu,gg}^+\\mathbf{G}_{\\mu,g\\leftarrow H}$ shape anisotropic 3D VCR/CCR reflexes and cortical impedance purely in anatomical triad $A$.</li>
              <li><strong>Hill-Type + Tier-B Spinal Physiology:</strong> All neck muscles include tendon-equilibrated <strong>cross-bridge SRS + thixotropy</strong>, <strong>Mileusnic Ia/II spindles</strong>, <strong>Lin–Crago GTO Ib</strong> autogenic inhibition, <strong>Renshaw</strong> cells, and <strong>articular capsule</strong> reflexes; bounded $u_0$ maintains $1g$ equilibrium.</li>
              <li><strong>Multi-Loop Axonal Delays &amp; Universal Leads:</strong> Conduction latencies span $1.0\\text{–}14.5\\,\\text{ms}$ (VCR $10\\,\\text{ms}$, CCR $15\\,\\text{ms}$, Cortical $40\\,\\text{ms}$) with causal biproper sender leads $C_{\\text{lead}}(s)=(1+\\tau_z s)/(1+\\tau_p s)$.</li>
              <li><strong>Sensory Fusion &amp; Efference Cancellation:</strong> Hill-4 otolith reweighting $w_{\\text{oto,rw}}$ + cerebellar $\\mathrm{SE}_2(3)$ Mahony fusion reject $2g$ somatogravic illusion ($0.0011^\\circ$) while canceling $99.5\\%$ gravity &amp; $76.5\\%$ self-motion spindle stretch.</li>
            </ul>"""
    text = _sub_exact(text, old_sec1, new_sec1, "section 1")

    # 3. Section 6: Key Takeaways, Limitations & Adaptive Path
    old_sec6 = """          <div class="sec-head" style="margin-bottom:4px; padding-bottom:3px;">
            <h2 class="sec-title">6. Key Takeaways &amp; Ongoing Work</h2>
          </div>
          <ul style="font-size:10.1px; line-height:1.21; padding-left:14px; margin:0; display:flex; flex-direction:column; gap:3px;">
            <li><strong>Who Controls Where (Band Division):</strong> <strong>Spinal VCR</strong> (<span class="mono">10 ms</span>) dominates fast head-in-space damping ($&gt;1\\text{–}2\\,\\text{Hz}$); <strong>Spinal CCR</strong> (<span class="mono">15 ms</span>) stabilizes mid-band intervertebral posture ($0.5\\text{–}3\\,\\text{Hz}$); <strong>Cortical $2\\,\\text{Hz}$ Control</strong> (<span class="mono">40 ms</span>) handles slow volitional RPY/C1 shifts and gravity hold ($&lt;0.5\\text{–}1\\,\\text{Hz}$).</li>
            <li><strong>Surprising Constraint — Pull-Only Rectification &amp; Inertia:</strong> Because 72 muscles can only pull ($u_i \\ge u_{\\min,i}$), high-frequency noise half-wave rectifies into DC co-contraction drift; Pitch/Roll/Yaw inertia mismatch is resolved by decoupling just 3 axis parameters ($\\tau_{\\text{lead,pole}}$, $p_{\\text{ccr}}$, $K_{d,\\text{buckle}}$).</li>
            <li><strong>Surprising Impact Behavior — $C^1$ Phasic VCR Saturation:</strong> Linear phasic VCR over-extends the neck under <span class="mono">2g/3g</span> frontal impacts; adding linear-below-knee torque saturation (<span class="mono">8.5 / 13.5 N·m</span>) prevents hyper-extension with <strong>0% Bode loss</strong>.</li>
            <li><strong>Delay Lesson:</strong> Keeping exact <span class="mono">1.0–14.5 ms</span> axonal delays while placing biproper leads on descending tracts restores phase margin without numerical stiffness.</li>
          </ul>"""
    new_sec6 = """          <div class="sec-head" style="margin-bottom:4px; padding-bottom:3px;">
            <h2 class="sec-title">6. Coordinate-Free Highlights, Limits &amp; Adaptive Path</h2>
          </div>
          <ul style="font-size:9.9px; line-height:1.18; padding-left:14px; margin:0; display:flex; flex-direction:column; gap:3px;">
            <li><strong>Zero-RPY &lt;5,000 Bode + 33/33 TDD (98/98 Pass):</strong> With <strong>all 19 subsystems ON</strong>, all 3 passive Bode axes hold &lt;5,000 (<span class="mono">4,790 / 4,695 / 4,537 pts</span>) and pass Phases 1–3: <strong>20-DOF/98-mus Kuo</strong> (<span class="mono">rank=20</span>), <strong>4-Priority Khatib OSC</strong> ($4.79\\!\\times\\!10^{-11}$ leak) + $S^2$ gaze, and <strong>12D Adaptive RLS</strong>.</li>
            <li><strong>Continuous Urgency $u \\in [-1, +1]$:</strong> Unifies relaxed (<span class="mono">u=-1</span>), reflex-only (<span class="mono">u=0, τ_vol≡0</span>), and braced (<span class="mono">u=+1</span>) sled impacts without mode switching; Hill-4 gating suppresses $2g$ somatogravic false tilt to <strong>0.0011°</strong>.</li>
            <li><strong>Honest Bottlenecks Found:</strong> Bode-calibrated cortical gains show <strong>5.7 Hz</strong> jitter during $+50^\\circ$ pitch hold, $-13^\\circ/\\!-17^\\circ$ static yaw &amp; $-16\\text{–}24\\%$ C1 shift shortfalls vs stiffened ligaments, and $7.93\\,\\text{Hz}$ APEO lag roll-off.</li>
            <li><strong>What Multi-Run Adaptive RLS Fixes:</strong> Current 12D LIP RLS fixes mid-band Bode ($-63.6\\%$ in 4 runs) &amp; helmet/fatigue ($-35.2\\%$); adding 3 cortical + 2 nullspace LIP columns + cross-run $\\boldsymbol{\\theta}$ persistence eliminates static yaw/shift offsets &amp; damps 5.7 Hz hold jitter.</li>
          </ul>"""
    text = _sub_exact(text, old_sec6, new_sec6, "section 6")

    # 4. Section 3 SVG Architecture Diagram Labels (remove legacy pitch/roll/yaw axis suffixes inside controller)
    text = _sub_exact(
        text,
        '<text x="551" y="74" text-anchor="middle" font-size="11" fill="#0369a1" font-family="Consolas,monospace">H_ton(s) · H_sc(s) · H_phas(s)</text>',
        '<text x="551" y="74" text-anchor="middle" font-size="10.7" fill="#0369a1" font-family="Consolas,monospace">K_ton · D_sc(P_sc) · K_phas(w_oto)</text>',
        "poster svg sub2b",
    )
    text = _sub_exact(
        text,
        '<text x="551" y="311" text-anchor="middle" font-size="11" fill="#065f46" font-family="Consolas,monospace">p_ccr[axis] + p_fast(250) · C1 Rect.</text>',
        '<text x="551" y="311" text-anchor="middle" font-size="10.7" fill="#065f46" font-family="Consolas,monospace">κ_Ia·I + κ_syn·P_syn + G_μ,off CCR</text>',
        "poster svg sub1b",
    )
    text = _sub_exact(
        text,
        '<text x="551" y="329" text-anchor="middle" font-size="11" fill="#065f46" font-family="Consolas,monospace">w_iso · Recip. Inhib. · ⚡2.5ms</text>',
        '<text x="551" y="329" text-anchor="middle" font-size="10.7" fill="#065f46" font-family="Consolas,monospace">Schur Unload · Recip. · ⚡2.5ms</text>',
        "poster svg sub1b line2",
    )
    text = _sub_exact(
        text,
        '<text x="806" y="56" text-anchor="middle" font-size="11.5" fill="#1e293b">Cortical Control + 2 Hz Volition Filter</text>',
        '<text x="806" y="56" text-anchor="middle" font-size="11" fill="#1e293b">SE(3) Plan + Denman–Beavers Imp.</text>',
        "poster svg sub4",
    )
    text = _sub_exact(
        text,
        '<text x="821" y="196" text-anchor="middle" font-size="11.5" fill="#334155">2. Nullspace Anti-Buckling (q1 - q2):</text>',
        '<text x="821" y="196" text-anchor="middle" font-size="11" fill="#334155">2. Nullspace Π_null Anti-Buckling:</text>',
        "poster svg sub5 buckle",
    )
    text = _sub_exact(
        text,
        '<text x="821" y="212" text-anchor="middle" font-size="11" fill="#7f1d1d" font-family="Consolas,monospace">Kp_b*(q1-q2) + Kd_b[axis]*(dq1-dq2)</text>',
        '<text x="821" y="212" text-anchor="middle" font-size="10.5" fill="#7f1d1d" font-family="Consolas,monospace">K_disc,d·Π_null·q̂ + S²/Khatib OSC</text>',
        "poster svg sub5 eq",
    )
    text = _sub_exact(
        text,
        '<text x="821" y="233" text-anchor="middle" font-size="11.8" font-weight="700" fill="#1e293b">3. Incremental 6-DOF Active-Set QP</text>',
        '<text x="821" y="233" text-anchor="middle" font-size="11.3" font-weight="700" fill="#1e293b">3. Semismooth-Newton Dual QP + LIP</text>',
        "poster svg sub5 qp",
    )
    text = _sub_exact(
        text,
        '<text x="1055" y="297" text-anchor="middle" font-size="11" font-weight="700" fill="#b45309">⚡ Per-Axis τ_lead_pole[3]</text>',
        '<text x="1055" y="297" text-anchor="middle" font-size="10.6" font-weight="700" fill="#b45309">⚡ Universal Biproper τ_lead</text>',
        "poster svg ventral out",
    )

    # 5. Section 4 Cards (Sub1 – Sub5 Breakdown)
    old_sub_grid_start = text.index('<div class="subsys-grid">')
    old_sub_grid_end = text.index('</section>\n\n        <!-- ==================== ROW 4:', old_sub_grid_start)
    new_sub_grid = '''<div class="subsys-grid">
            <div class="subsys-card" style="border-top-color:var(--green);">
              <h4>Sub1 · Synergy &amp; Covariant CCR</h4>
              <p><strong>Tucker/SVD Ia CCR (1A):</strong> 72/98 Mileusnic spindles subtract $\\gamma_{d}/\\gamma_{s}$ efference copies (<strong>-76.5%</strong> self-stretch); $\\kappa_{\\text{Ia}}\\mathbf{I}+\\kappa_{\\text{syn}}\\mathbf{P}_{\\text{syn}}$ projects via muscle synergy projector.</p>
              <p><strong>Covariant Task CCR (1B):</strong> $\\mathbf{K}_{\\text{ccr}}(\\mathbf{K}_{\\text{disc},3},\\mathbf{G}_{\\mu,3},\\mathbf{K}_{g,3})$ + oblique tensor $\\mathbf{G}_{\\mu,\\text{off}}$ decoupling &amp; coronal Schur unloading.</p>
              <div class="sub-minimap">
                <svg viewBox="0 0 300 82" style="width:100%; height:auto; display:block; background:#ffffff; border:1px solid #cbd5e1; border-radius:5px;">
                  <rect x="6" y="7" width="54" height="24" rx="3" fill="#f0fdf4" stroke="#059669" stroke-width="1.2"/>
                  <text x="33" y="18" text-anchor="middle" font-size="7.9" font-weight="800" fill="#047857">γ_d/γ_s</text>
                  <text x="33" y="27" text-anchor="middle" font-size="7.7" font-weight="700" fill="#047857">+ fiber_L</text>
                  <line x1="60" y1="19" x2="74" y2="19" stroke="#059669" stroke-width="1.2"/><polygon points="72,16.5 77,19 72,21.5" fill="#059669"/>
                  <rect x="77" y="7" width="84" height="24" rx="3" fill="#ecfdf5" stroke="#059669" stroke-width="1.2"/>
                  <text x="119" y="18" text-anchor="middle" font-size="8.0" font-weight="800" fill="#047857">Mileusnic + Ref</text>
                  <text x="119" y="27" text-anchor="middle" font-size="7.4" font-weight="700" fill="#047857">-76.5% Eff-Copy</text>
                  <line x1="161" y1="19" x2="177" y2="19" stroke="#059669" stroke-width="1.2"/><polygon points="175,16.5 180,19 175,21.5" fill="#059669"/>
                  <rect x="180" y="7" width="114" height="24" rx="3" fill="#f0fdf4" stroke="#047857" stroke-width="1.2"/>
                  <text x="237" y="18" text-anchor="middle" font-size="7.7" font-weight="800" fill="#065f46">⚡ 3ms → d-DOF Dec.</text>
                  <text x="237" y="27" text-anchor="middle" font-size="7.3" font-weight="700" fill="#047857">K_d = -(JJᵀ+εI)⁻¹J</text>
                  <path d="M 119,31 L 119,40 L 33,40 L 33,47" fill="none" stroke="#059669" stroke-width="1.2"/><polygon points="30.5,45 33,50 35.5,45" fill="#059669"/>
                  <rect x="6" y="50" width="82" height="24" rx="3" fill="#d1fae5" stroke="#047857" stroke-width="1.2"/>
                  <text x="47" y="61" text-anchor="middle" font-size="7.4" font-weight="800" fill="#065f46">Tucker SVD P_syn</text>
                  <text x="47" y="70" text-anchor="middle" font-size="7.2" font-weight="700" fill="#065f46">Ia:1ms / II:2.5ms</text>
                  <line x1="88" y1="62" x2="98" y2="62" stroke="#047857" stroke-width="1.2"/><polygon points="96,59.5 101,62 96,64.5" fill="#047857"/>
                  <rect x="101" y="50" width="86" height="24" rx="3" fill="#d1fae5" stroke="#047857" stroke-width="1.2"/>
                  <text x="144" y="61" text-anchor="middle" font-size="7.5" font-weight="800" fill="#065f46">G_μ,off + Schur</text>
                  <text x="144" y="70" text-anchor="middle" font-size="7.2" font-weight="700" fill="#065f46">Zero-RPY Task CCR</text>
                  <line x1="187" y1="62" x2="198" y2="62" stroke="#047857" stroke-width="1.2"/><polygon points="196,59.5 201,62 196,64.5" fill="#047857"/>
                  <rect x="201" y="50" width="93" height="24" rx="3" fill="#ecfdf5" stroke="#047857" stroke-width="1.2"/>
                  <text x="247" y="61" text-anchor="middle" font-size="7.7" font-weight="800" fill="#065f46">0ms C1–C8</text>
                  <text x="247" y="70" text-anchor="middle" font-size="7.5" font-weight="700" fill="#047857">→ Sub5 (u_ccr)</text>
                </svg>
              </div>
            </div>
            <div class="subsys-card" style="border-top-color:var(--blue);">
              <h4>Sub2 · Covariant Vestibular VCR</h4>
              <p><strong>Dual-Stream Labyrinth (2A):</strong> 6 canals + 3D otoliths split into Irregular ($2\\,\\text{ms}$, Hill-4 $w_{\\text{oto,rw}}$ + $16\\,\\text{m/s}^2$ hair $\\tanh$) &amp; Regular ($3\\,\\text{ms}$, Luenberger inverse) streams.</p>
              <p><strong>Tensor Pencils (2B):</strong> Strictly proper ($D=0$) $\\mathbf{K}_{\\text{ton}}$, $\\mathbf{D}_{\\text{sc}}(\\mathbf{P}_{\\text{sc}})$ with calyx relief, rank-1 Schur cascade, &amp; $\\mathbf{K}_{\\text{phas}}(\\mathbf{u}_{\\text{up}}\\times\\Delta\\mathbf{f}_H)$.</p>
              <div class="sub-minimap">
                <svg viewBox="0 0 300 82" style="width:100%; height:auto; display:block; background:#ffffff; border:1px solid #cbd5e1; border-radius:5px;">
                  <rect x="6" y="23" width="52" height="34" rx="3" fill="#f0f9ff" stroke="#0284c7" stroke-width="1.2"/>
                  <text x="32" y="38" text-anchor="middle" font-size="8.1" font-weight="800" fill="#0369a1">ω_head</text>
                  <text x="32" y="49" text-anchor="middle" font-size="7.9" font-weight="700" fill="#0369a1">f_head</text>
                  <path d="M 58,31 L 74,19" fill="none" stroke="#0284c7" stroke-width="1.2"/><polygon points="71,17.5 77,17 74.5,22" fill="#0284c7"/>
                  <rect x="77" y="7" width="66" height="24" rx="3" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.2"/>
                  <text x="110" y="18" text-anchor="middle" font-size="7.6" font-weight="800" fill="#0369a1">Hill-4 w_oto</text>
                  <text x="110" y="27" text-anchor="middle" font-size="7.3" font-weight="700" fill="#0369a1">+ tanh (2.0ms)</text>
                  <line x1="143" y1="19" x2="157" y2="19" stroke="#0284c7" stroke-width="1.2"/><polygon points="155,16.5 160,19 155,21.5" fill="#0284c7"/>
                  <rect x="160" y="7" width="76" height="24" rx="3" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.2"/>
                  <text x="198" y="18" text-anchor="middle" font-size="7.4" font-weight="800" fill="#0369a1">K_ton·D_sc·K_ph</text>
                  <text x="198" y="27" text-anchor="middle" font-size="7.3" font-weight="700" fill="#0369a1">(Schur + P_sc)</text>
                  <line x1="236" y1="19" x2="248" y2="19" stroke="#0284c7" stroke-width="1.2"/><polygon points="246,16.5 251,19 246,21.5" fill="#0284c7"/>
                  <text x="275" y="18" text-anchor="middle" font-size="7.9" font-weight="800" fill="#0369a1">2.5ms</text>
                  <text x="275" y="27" text-anchor="middle" font-size="7.7" font-weight="700" fill="#0369a1">→ Sub5</text>
                  <path d="M 58,49 L 74,61" fill="none" stroke="#0284c7" stroke-width="1.2"/><polygon points="74.5,58 77,63 71,62.5" fill="#0284c7"/>
                  <rect x="77" y="50" width="159" height="24" rx="3" fill="#f0f9ff" stroke="#0284c7" stroke-width="1.2"/>
                  <text x="156" y="61" text-anchor="middle" font-size="7.8" font-weight="800" fill="#0369a1">6 Reg Canals + 3D Reg Otoliths</text>
                  <text x="156" y="70" text-anchor="middle" font-size="7.4" font-weight="700" fill="#0369a1">⚡ 3.0ms Lead → Sub3 Luenberger Inv</text>
                  <line x1="236" y1="62" x2="248" y2="62" stroke="#0284c7" stroke-width="1.2"/><polygon points="246,59.5 251,62 246,64.5" fill="#0284c7"/>
                  <text x="275" y="65" text-anchor="middle" font-size="8.1" font-weight="800" fill="#0369a1">→ Sub3</text>
                </svg>
              </div>
            </div>
            <div class="subsys-card" style="border-top-color:var(--purple);">
              <h4>Sub3 · SE₂(3) Cerebellar Fusion</h4>
              <p><strong>Mahony Lie Observer (B12–13):</strong> $\\boldsymbol{\\omega}_{\\text{fuse}}=\\hat{\\boldsymbol{\\omega}}_{\\text{L}}+K_m(w_{\\text{oto}}g_{\\text{acc}}\\mathbf{e}_{\\text{oto}}+\\mathbf{e}_{\\text{prop}})$ reaches <strong>0.06°</strong> 3D tilt error &amp; rejects $+20\\,\\text{m/s}^2$ to <strong>0.0011°</strong>.</p>
              <p><strong>Gravity &amp; Volition Cancel:</strong> Cancels <strong>99.49%</strong> static tilt shear &amp; self-motion efference before brainstem VCR.</p>
              <div class="sub-minimap">
                <svg viewBox="0 0 300 82" style="width:100%; height:auto; display:block; background:#ffffff; border:1px solid #cbd5e1; border-radius:5px;">
                  <rect x="6" y="6" width="96" height="20" rx="3" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
                  <text x="54" y="19" text-anchor="middle" font-size="7.7" font-weight="800" fill="#6d28d9">Ref Spind. + K_d</text>
                  <rect x="6" y="31" width="96" height="20" rx="3" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
                  <text x="54" y="44" text-anchor="middle" font-size="7.7" font-weight="800" fill="#6d28d9">Canal Luenberger</text>
                  <rect x="6" y="56" width="96" height="20" rx="3" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2"/>
                  <text x="54" y="69" text-anchor="middle" font-size="7.7" font-weight="800" fill="#6d28d9">Otolith Luenberger</text>
                  <path d="M 102,16 L 122,36" fill="none" stroke="#7c3aed" stroke-width="1.2"/><line x1="102" y1="41" x2="122" y2="41" stroke="#7c3aed" stroke-width="1.2"/><path d="M 102,66 L 122,46" fill="none" stroke="#7c3aed" stroke-width="1.2"/>
                  <polygon points="120,38.5 125,41 120,43.5" fill="#7c3aed"/>
                  <rect x="125" y="18" width="92" height="46" rx="4" fill="#ede9fe" stroke="#6d28d9" stroke-width="1.3"/>
                  <text x="171" y="34" text-anchor="middle" font-size="8.3" font-weight="800" fill="#5b21b6">SE₂(3) Mahony</text>
                  <text x="171" y="46" text-anchor="middle" font-size="7.5" font-weight="700" fill="#6d28d9">0.06° | 0.0011°@2g</text>
                  <text x="171" y="57" text-anchor="middle" font-size="7.3" font-weight="700" fill="#6d28d9">99.5% Grav Cancel</text>
                  <path d="M 217,30 L 234,20" fill="none" stroke="#7c3aed" stroke-width="1.2"/><polygon points="231,18.5 237,18 234,23" fill="#7c3aed"/>
                  <rect x="237" y="9" width="57" height="22" rx="3" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.1"/>
                  <text x="265" y="19" text-anchor="middle" font-size="7.7" font-weight="800" fill="#6d28d9">3B (13ms)</text><text x="265" y="28" text-anchor="middle" font-size="7.5" font-weight="700" fill="#6d28d9">→ Sub4</text>
                  <path d="M 217,52 L 234,62" fill="none" stroke="#7c3aed" stroke-width="1.2"/><polygon points="234,59 237,64 231,63.5" fill="#7c3aed"/>
                  <rect x="237" y="51" width="57" height="22" rx="3" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.1"/>
                  <text x="265" y="61" text-anchor="middle" font-size="7.7" font-weight="800" fill="#6d28d9">3A (1.5ms)</text><text x="265" y="70" text-anchor="middle" font-size="7.5" font-weight="700" fill="#6d28d9">→ Sub2B</text>
                </svg>
              </div>
            </div>
            <div class="subsys-card" style="border-top-color:var(--amber);">
              <h4>Sub4 · SE(3) Cortex &amp; OSC</h4>
              <p><strong>Intrinsic Attitude + $S^2$ Gaze:</strong> $\\boldsymbol{\\xi}_d,\\mathbf{p}_d,u\\in[-1,1]$ drive 3rd-order planner (0.00° ovs) + Denman–Beavers damping $\\mathbf{D}_{\\text{task}}=2\\zeta\\mathbf{I}_3^{1/2}(\\mathbf{I}_3^{-1/2}\\mathbf{K}_{\\text{task}}\\mathbf{I}_3^{-1/2})^{1/2}\\mathbf{I}_3^{1/2}$.</p>
              <p><strong>Priority-1 $S^2$ Sightline:</strong> Zero-torsion Donders' pointing ($1.1\\!\\times\\!10^{-16}\\,\\text{Nm}$) + $\\mathrm{SE}(3)^*$ station routing.</p>
              <div class="sub-minimap">
                <svg viewBox="0 0 300 82" style="width:100%; height:auto; display:block; background:#ffffff; border:1px solid #cbd5e1; border-radius:5px;">
                  <rect x="6" y="7" width="68" height="23" rx="3" fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>
                  <text x="40" y="17" text-anchor="middle" font-size="7.5" font-weight="800" fill="#b45309">3rd-Order SE(3)</text>
                  <text x="40" y="26" text-anchor="middle" font-size="7.4" font-weight="700" fill="#b45309">Traj Planner</text>
                  <rect x="6" y="51" width="68" height="23" rx="3" fill="#fffbeb" stroke="#d97706" stroke-width="1.2"/>
                  <text x="40" y="61" text-anchor="middle" font-size="7.5" font-weight="800" fill="#b45309">mahony_3B</text>
                  <text x="40" y="70" text-anchor="middle" font-size="7.4" font-weight="700" fill="#b45309">log_SO3(R_d R̂ᵀ)</text>
                  <path d="M 74,19 L 92,35" fill="none" stroke="#d97706" stroke-width="1.2"/><path d="M 74,62 L 92,47" fill="none" stroke="#d97706" stroke-width="1.2"/>
                  <circle cx="96" cy="41" r="8" fill="#ffffff" stroke="#d97706" stroke-width="1.2"/>
                  <text x="96" y="40" text-anchor="middle" font-size="8.2" font-weight="800" fill="#92400e">+</text><text x="96" y="47" text-anchor="middle" font-size="8.2" font-weight="800" fill="#92400e">-</text>
                  <line x1="104" y1="41" x2="114" y2="41" stroke="#d97706" stroke-width="1.2"/><polygon points="112,38.5 117,41 112,43.5" fill="#d97706"/>
                  <rect x="117" y="24" width="64" height="34" rx="3" fill="#fef3c7" stroke="#d97706" stroke-width="1.2"/>
                  <text x="149" y="38" text-anchor="middle" font-size="7.6" font-weight="800" fill="#92400e">Riemannian</text>
                  <text x="149" y="49" text-anchor="middle" font-size="7.4" font-weight="700" fill="#92400e">Tensor Imp.</text>
                  <line x1="181" y1="41" x2="191" y2="41" stroke="#d97706" stroke-width="1.2"/><polygon points="189,38.5 194,41 189,43.5" fill="#d97706"/>
                  <rect x="194" y="24" width="44" height="34" rx="3" fill="#fef3c7" stroke="#d97706" stroke-width="1.2"/>
                  <text x="216" y="38" text-anchor="middle" font-size="7.7" font-weight="800" fill="#92400e">2.15Hz</text>
                  <text x="216" y="49" text-anchor="middle" font-size="7.5" font-weight="700" fill="#92400e">LPF</text>
                  <path d="M 238,32 L 250,20" fill="none" stroke="#d97706" stroke-width="1.2"/><polygon points="247,18.5 253,18 250,23" fill="#d97706"/>
                  <text x="275" y="19" text-anchor="middle" font-size="7.5" font-weight="800" fill="#b45309">4A/B→Sub3</text><text x="275" y="28" text-anchor="middle" font-size="7.3" font-weight="700" fill="#b45309">(9–10ms)</text>
                  <path d="M 238,50 L 250,62" fill="none" stroke="#d97706" stroke-width="1.2"/><polygon points="250,59 253,64 247,63.5" fill="#d97706"/>
                  <text x="275" y="61" text-anchor="middle" font-size="7.5" font-weight="800" fill="#92400e">4C→Sub5</text><text x="275" y="70" text-anchor="middle" font-size="7.3" font-weight="700" fill="#92400e">(14.5ms)</text>
                </svg>
              </div>
            </div>
            <div class="subsys-card" style="border-top-color:var(--red);">
              <h4>Sub5 · Khatib OSC, QP &amp; Adaptive</h4>
              <p><strong>Nullspace &amp; QP:</strong> $\\boldsymbol{\\Pi}_{\\text{null}}=\\mathbf{I}_d-\\mathbf{M}_d^{-1}\\mathbf{J}_\\omega^\\top\\boldsymbol{\\Lambda}\\mathbf{J}_\\omega$ ($4.79\\!\\times\\!10^{-11}$ leak) + $\\ker(\\mathbf{J}_l)$ SRS preload, GTO Ib, Renshaw &amp; capsule reflexes.</p>
              <p><strong>12D LIP Adaptive RLS:</strong> Online Filtered-X &amp; Mode A Harmonic RLS preserve cone stability ($+0.183$ margin).</p>
              <div class="sub-minimap">
                <svg viewBox="0 0 300 82" style="width:100%; height:auto; display:block; background:#ffffff; border:1px solid #cbd5e1; border-radius:5px;">
                  <rect x="6" y="7" width="64" height="26" rx="3" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
                  <text x="38" y="18" text-anchor="middle" font-size="7.5" font-weight="800" fill="#991b1b">OSC+12D LIP</text>
                  <text x="38" y="28" text-anchor="middle" font-size="7.1" font-weight="700" fill="#991b1b">M⁻¹ Null + Y·θ</text>
                  <line x1="70" y1="20" x2="82" y2="20" stroke="#dc2626" stroke-width="1.2"/><polygon points="80,17.5 85,20 80,22.5" fill="#dc2626"/>
                  <rect x="85" y="7" width="66" height="26" rx="3" fill="#fee2e2" stroke="#dc2626" stroke-width="1.2"/>
                  <text x="118" y="18" text-anchor="middle" font-size="7.8" font-weight="800" fill="#991b1b">d-DOF QP</text>
                  <text x="118" y="28" text-anchor="middle" font-size="7.4" font-weight="700" fill="#991b1b">→ u_α[72/98]</text>
                  <path d="M 151,20 L 173,20 L 173,34" fill="none" stroke="#dc2626" stroke-width="1.2"/><polygon points="170.5,32 173,37 175.5,32" fill="#dc2626"/>
                  <rect x="6" y="50" width="128" height="24" rx="3" fill="#f0fdf4" stroke="#059669" stroke-width="1.1"/>
                  <text x="70" y="65" text-anchor="middle" font-size="7.5" font-weight="800" fill="#047857">u_ccr - Ib - Ren + Lig</text>
                  <path d="M 134,62 L 173,62 L 173,52" fill="none" stroke="#059669" stroke-width="1.2"/><polygon points="170.5,54 173,49 175.5,54" fill="#059669"/>
                  <circle cx="173" cy="43" r="7" fill="#ffffff" stroke="#dc2626" stroke-width="1.2"/><text x="173" y="45.5" text-anchor="middle" font-size="8.5" font-weight="800" fill="#991b1b">+</text>
                  <line x1="180" y1="43" x2="192" y2="43" stroke="#dc2626" stroke-width="1.2"/><polygon points="190,40.5 195,43 190,45.5" fill="#dc2626"/>
                  <rect x="195" y="27" width="44" height="32" rx="3" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
                  <text x="217" y="41" text-anchor="middle" font-size="7.7" font-weight="800" fill="#991b1b">ker(J_l)</text>
                  <text x="217" y="51" text-anchor="middle" font-size="7.4" font-weight="700" fill="#991b1b">+ Lead</text>
                  <path d="M 239,35 L 252,22" fill="none" stroke="#dc2626" stroke-width="1.2"/><polygon points="249,20.5 255,20 252,25" fill="#dc2626"/>
                  <text x="275" y="21" text-anchor="middle" font-size="7.5" font-weight="800" fill="#991b1b">5A (2.5ms)</text><text x="275" y="30" text-anchor="middle" font-size="7.3" font-weight="700" fill="#991b1b">→ Muscles</text>
                  <path d="M 239,51 L 252,64" fill="none" stroke="#dc2626" stroke-width="1.2"/><polygon points="252,61 255,66 249,65.5" fill="#dc2626"/>
                  <text x="275" y="63" text-anchor="middle" font-size="7.5" font-weight="800" fill="#047857">5B (2.5ms)</text><text x="275" y="72" text-anchor="middle" font-size="7.3" font-weight="700" fill="#047857">→ γ_d / γ_s</text>
                </svg>
              </div>
            </div>
          </div>
        '''
    text = text[:old_sub_grid_start] + new_sub_grid + text[old_sub_grid_end:]

    # 6. Footer Section 7 (Voluntary 3D Sweep) + Section 8 (2g/3g Sled & C1 Shift)
    vol_rows_html = []
    for r in master["voluntary"]["phase_summaries"]:
        short_nm = html.escape(r["name"].replace("_Quiet_Neutral", "_Quiet").replace("_Return_0", "_Ret0"))
        ovs_str = f"{r['ovs_deg']:.2f}° ({r['ovs_pct']:.1f}%)"
        vol_rows_html.append(
            f"                    <tr><td><span class=\"mono\">{short_nm}</span> ({r['target_deg']:+.0f}°)</td>"
            f"<td>{r['ss_deg']:+.2f}°</td><td>{r['peak_vel_dps']:.0f} °/s</td><td>{ovs_str}</td></tr>"
        )
    vol_tbody = "\n".join(vol_rows_html)

    sled_2g = {r["urgency"]: r for r in master["sled"] if abs(r["g_level"] - 2.0) < 0.1}
    sled_3g = {r["urgency"]: r for r in master["sled"] if abs(r["g_level"] - 3.0) < 0.1}
    red_2g = 100.0 * (1.0 - sled_2g[1.0]["peak_flex_deg"] / sled_2g[0.0]["peak_flex_deg"])
    red_3g = 100.0 * (1.0 - sled_3g[1.0]["peak_flex_deg"] / sled_3g[0.0]["peak_flex_deg"])
    sh_map = {r["id"]: r for r in master["shift"]}

    footer_start = text.index('<footer class="footer-strip">')
    footer_end = text.index('<div class="card" style="padding:7px 10px;">\n            <div class="sec-head" style="margin-bottom:3px; padding-bottom:2px;">\n              <h2 class="sec-title" style="font-size:13.5px;">Key Literature', footer_start)
    new_footer_left = f'''<footer class="footer-strip">
          <div class="card" style="padding:7px 10px; display:flex; flex-direction:column; gap:5px;">
            <div class="sec-head" style="margin-bottom:2px; padding-bottom:2px; display:flex; justify-content:space-between; align-items:center;">
              <h2 class="sec-title" style="font-size:13.5px;">7. Voluntary 3D Attitude Sweep (Zero-RPY)</h2>
              <span class="mono" style="font-size:8.5px; color:#334155; background:#f1f5f9; border:1px solid #cbd5e1; border-radius:4px; padding:1px 6px;">desired_rotation_vec · 18.0 s</span>
            </div>
            <div style="border:1px solid #cbd5e1; border-radius:6px; background:#fff; padding:2px; text-align:center;">
              <img src="{strips['voluntary']}" alt="Coordinate-Free Voluntary 3D Attitude Tracking" style="width:100%; height:auto; max-height:195px; object-fit:contain; display:block; margin:0 auto;">
            </div>
            <div style="flex:1; display:flex; align-items:stretch;">
              <table class="rpy-mini-table">
                  <thead>
                    <tr>
                      <th>Phase (Target)</th>
                      <th>Steady-St.</th>
                      <th>Peak Vel</th>
                      <th>Overshoot</th>
                    </tr>
                  </thead>
                  <tbody>
{vol_tbody}
                  </tbody>
                </table>
            </div>
          </div>

          <div class="card" style="padding:7px 10px; display:flex; flex-direction:column; gap:4px;">
            <div class="sec-head" style="margin-bottom:2px; padding-bottom:2px; display:flex; justify-content:space-between; align-items:center;">
              <h2 class="sec-title" style="font-size:13.5px;">8. 2g/3g Frontal Sled (Zheng 2021) &amp; Mahony / Adaptive</h2>
              <span class="mono" style="font-size:8.2px; color:#334155; background:#f1f5f9; border:1px solid #cbd5e1; border-radius:4px; padding:1px 5px;">14/14 Survived · vol_τ(u≤0)=0.000 Nm</span>
            </div>
            <div style="display:grid; grid-template-columns: 2.35fr 1fr; gap:8px; align-items:stretch;">
              <div style="border:1px solid #cbd5e1; border-radius:6px; background:#fff; padding:2px; text-align:center;">
                <img src="{strips['sled']}" alt="Coordinate-Free 2g and 3g Zheng Frontal Sled Urgency Sweep" style="width:100%; height:auto; max-height:165px; object-fit:contain; display:block; margin:0 auto;">
              </div>
              <div style="border:1px solid #cbd5e1; border-radius:6px; background:#f8fafc; padding:5px 6px; font-size:8.6px; line-height:1.25; display:flex; flex-direction:column; justify-content:space-between;">
                <div><strong style="color:#0369a1;">Mahony SE₂(3) (B12–13):</strong><br/>3D tilt err: <strong>0.06°</strong><br/>+20 m/s² illusion: <strong>0.0011°</strong><br/>Static grav cancel: <strong>99.49%</strong></div>
                <div style="border-top:1px solid #e2e8f0; padding-top:3px;"><strong style="color:#4338ca;">Sled Monotonicity:</strong><br/>2g: <strong>{sled_2g[-1.0]['peak_flex_deg']:.1f}°→{sled_2g[1.0]['peak_flex_deg']:.1f}°</strong> (-{red_2g:.1f}%)<br/>3g: <strong>{sled_3g[-1.0]['peak_flex_deg']:.1f}°→{sled_3g[1.0]['peak_flex_deg']:.1f}°</strong> (-{red_3g:.1f}%)</div>
                <div style="border-top:1px solid #e2e8f0; padding-top:3px;"><strong style="color:#047857;">33/33 TDD + 12D RLS:</strong><br/>20-DOF Kuo: <strong>rank=20</strong><br/>Mode A res: <strong>-63.6%</strong><br/>Helmet+Fatigue: <strong>-35.2%</strong></div>
              </div>
            </div>
            <div style="border-top:1px solid #e2e8f0; padding-top:4px; margin-top:2px;">
              <div class="sec-head" style="margin-bottom:3px; padding-bottom:2px; display:flex; justify-content:space-between; align-items:center;">
                <h2 class="sec-title" style="font-size:12.5px;">Nullspace C1 Shift Command (w_translation=1.0, u=0.55)</h2>
                <span class="mono" style="font-size:8.2px; color:#334155; background:#f1f5f9; border:1px solid #cbd5e1; border-radius:4px; padding:1px 5px;">AP: {sh_map['AP_Protraction_+2.0cm']['final_ap_cm']:+.2f} / {sh_map['AP_Retraction_-1.5cm']['final_ap_cm']:+.2f} cm · Lat: ±0.51 cm</span>
              </div>
              <div style="border:1px solid #cbd5e1; border-radius:6px; background:#fff; padding:2px; text-align:center;">
                <img src="{strips['shift']}" alt="Coordinate-Free C1 Shift Protraction Retraction and Lateral Glide" style="width:100%; height:auto; max-height:155px; object-fit:contain; display:block; margin:0 auto;">
              </div>
            </div>
          </div>

          '''
    text = text[:footer_start] + new_footer_left + text[footer_end:]

    # 7. Update POSTER_BODE_DATA + buildBodeCard
    def _axis_entry(mode_key: str, title: str, unit: str, ref: str, accent: str, png_name: str) -> dict:
        ax = bode["axes"][mode_key]
        fkeys = sorted(ax["frequencies"].keys(), key=float)
        return {
            "mode": mode_key,
            "title": title,
            "unit": unit,
            "ref": ref,
            "accent": accent,
            "bode_score": round(ax["classic_bode_score"], 2),
            "total_score": round(ax["total_score"], 2),
            "gain_loss": round(ax["gain_loss_pts"], 2),
            "phase_loss": round(ax["phase_loss_pts"], 2),
            "corr_vel": round(ax["corr_vel"], 4),
            "freqs": [round(ax["frequencies"][k]["freq_hz"], 4) for k in fkeys],
            "sim_gain": [round(ax["frequencies"][k]["sim_gain"], 3) for k in fkeys],
            "tgt_gain": [round(ax["frequencies"][k]["target_gain"], 3) for k in fkeys],
            "sim_phase": [round(ax["frequencies"][k]["sim_phase"], 1) for k in fkeys],
            "tgt_phase": [round(ax["frequencies"][k]["target_phase"], 1) for k in fkeys],
            "angle_img": _b64_png(os.path.join(ART_DIR, png_name)),
        }

    new_bode_obj = {
        "APEO": _axis_entry("APEO", "APEO — Sagittal Pitch", "deg/m", "Happee et al. (2017)", "#059669", "standard_plot_apeo_pitch.png"),
        "LatEC": _axis_entry("LatEC", "LatEC — Coronal Roll", "deg/m", "Happee et al. (2023)", "#2563eb", "standard_plot_latec_roll.png"),
        "YawMA": _axis_entry("YawMA", "YawMA — Axial Yaw", "deg/deg", "Happee et al. (2023)", "#7c3aed", "standard_plot_yawma_yaw.png"),
    }

    bode_start = text.index("const POSTER_BODE_DATA = {")
    bode_end = text.index(";\n\n    function setScaleMode", bode_start)
    text = text[:bode_start] + "const POSTER_BODE_DATA = " + json.dumps(new_bode_obj, indent=2) + text[bode_end:]

    text = _sub_exact(
        text,
        "<span class=\"bode-stats mono\">t≥5s Bode: ${d.bode_score.toLocaleString()} pts · r_v=${d.corr_vel >= 0 ? '+' : ''}${d.corr_vel.toFixed(3)}</span>",
        "<span class=\"bode-stats mono\">Total: ${d.total_score.toLocaleString()} pts (Classic ${d.bode_score.toLocaleString()}) · r_v=${d.corr_vel >= 0 ? '+' : ''}${d.corr_vel.toFixed(3)}</span>",
        "buildBodeCard stats label",
    )

    with open(POSTER_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    shutil.copyfile(POSTER_PATH, os.path.join(ART_DIR, "open_research_day_2026_poster.html"))
    print(f"[OK] Updated poster HTML ({os.path.getsize(POSTER_PATH)/1e6:.2f} MB) -> {POSTER_PATH}")


def _replace_block_info(text: str, key: str, new_block_body: str) -> str:
    """Replace `      <key>: { ... \n      }` cleanly inside const BLOCK_INFO."""
    pattern = re.compile(
        rf"(^\s{{6}}{re.escape(key)}:\s*\{{)(.*?)(\n\s{{6}}\}})",
        re.MULTILINE | re.DOTALL,
    )
    m = pattern.search(text)
    if not m:
        raise ValueError(f"BLOCK_INFO key not found: {key}")
    return text[:m.start()] + f"      {key}: {{\n{new_block_body}\n      }}" + text[m.end():]


def update_explorer() -> None:
    with open(EXPLORER_DOCS, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. Title & Plant Labels
    text = _sub_exact(
        text,
        "<title>Neuromotor Control Architecture Explorer — HeadNeckNeuralController (Kuo Ligaments, Plan 2 SRS, GTO Ib, Renshaw, Capsule Reflex &amp; Hill-4 Otolith Reweighting)</title>",
        "<title>Coordinate-Free Neuromotor Explorer — SO(3)/SE2(3) &amp; Covariant Tensor-Network Controller (6-DOF / 20-DOF Kuo + Khatib OSC + 12D LIP Adaptive RLS)</title>",
        "explorer title",
    )

    # 2. Clean SVG Diagram Text Labels across Top-Level, Sub1(Cortex), Sub3(Cerebellum), Sub5(Alpha Pool), Sub6(Plant), Atlas
    svg_replacements = [
        ("5-DOF plan &amp; voluntary PID", "SE(3) plan &amp; tensor impedance"),
        ("6-DOF QP, Renshaw &amp; α/γ pools", "d-DOF QP, Khatib OSC &amp; Tier-B loops"),
        (">🧭 5-DOF Trajectory</tspan><tspan x=\"269.0\" dy=\"9.0\">Planner &amp; IK</tspan>", ">🧭 SE(3) 3rd-Order</tspan><tspan x=\"269.0\" dy=\"9.0\">Planner &amp; Nullspace</tspan>"),
        (">🧭 5-DOF Cortical</tspan><tspan x=\"559.0\" dy=\"9.0\">Posture &amp; Shift PID</tspan>", ">🧭 SO(3) Covariant</tspan><tspan x=\"559.0\" dy=\"9.0\">Impedance &amp; Shift</tspan>"),
        (">🔭 6-DOF Cervical</tspan><tspan x=\"253.0\" dy=\"9.0\">Posture Decoder</tspan>", ">🔭 d-DOF Cervical</tspan><tspan x=\"253.0\" dy=\"9.0\">Posture Decoder</tspan>"),
        (">Out:</tspan> 6-DOF &amp; 3-DOF", ">Out:</tspan> d-DOF &amp; so(3)"),
        ("H_ton(s) = K_ton·p_ton·p_f / [(s+p_ton)(s+p_f)]", "K_ton = α_g·K_g,3 + ω²I_3 + γ_m·G_μ,3 + c_d·K_disc,3"),
        ("H_sc(s) = K_sc·p_sc·p_f·(1+z_sc·s)/[(s+p_sc)(s+p_f)]", "D_sc(P_sc) on {I_3, G_μ,3, K_disc,3, K_g,3} (+Calyx)"),
        ("u_ccr = (Kp_prop/100) · w_iso,m · R_0.02(y_ccr)", "u_ccr = (κ_Ia·I_M + κ_syn·P_syn) · Ia_rect"),
        ("Kp=0.050·w_iso | Task P:0.50/.020 R:2.10/.005 Y:14/.05", "Task CCR: c_d·K_disc,3 + γ_m·G_μ,3 + κ_obliq·G_μ,off"),
        ("w_iso,m = Σ η_a,m (C_3D / C_{a,sgn(r)})", "P_syn = V_syn·V_synᵀ (GL(d)-invariant Tucker/SVD)"),
        (">6-DOF Muscle Synergy QP<", ">d-DOF Semismooth-Newton QP<"),
        (">💪 6-DOF HYOID Skeleton<", ">💪 6/20-DOF HYOID Skeleton<"),
        ("Simbody 6-DOF rigid-body ODE", "Simbody 6/20-DOF rigid-body ODE"),
        ("• Generates smooth 5-DOF target head trajectories", "• Generates smooth SE(3) target head trajectories"),
        ("• Decodes 6-DOF posture via Jacobian", "• Decodes d-DOF posture via Tikhonov Jacobian"),
        ("• Allocates 6-DOF wrench to 72 muscles", "• Allocates d-DOF wrench across 72/98 muscles"),
        ("• Actuates 6-DOF head-neck skeleton", "• Actuates 6/20-DOF head-neck skeleton"),
        ("• Sub3(C) compares 4A/4B plans vs. SE₂(3) state", "• Sub3(C) compares 4A/4B so(3) plans vs. SE₂(3)"),
    ]
    for old_s, new_s in svg_replacements:
        if old_s in text:
            text = text.replace(old_s, new_s)

    # 3. Update Key BLOCK_INFO Cards to Coordinate-Free (Zero-RPY) Covariant Formulations
    block_updates = {
        "io_des_targets": r'''        type: "Coordinate-Free SE(3), S² Gaze & SE(3)* Wrench Inputs",
        title: "SE(3) Voluntary Targets: desired_rotation_vec, desired_translation_vec, w_translation, urgency & S² Gaze",
        purpose: "Purpose: To supply coordinate-free head attitude, horizontal shift, gaze sightline, and external station-wrench commands without Euler angles.",
        steps: [
          {
            text: "Read coordinate-free rotation vector xi_d in so(3) [rad], horizontal translation vector p_d [m], scalar weight w_translation, urgency u in [-1, +1], Priority-1 S^2 gaze sightline, and SE(3)* spatial wrench.",
            latex: String.raw`\boldsymbol{\xi}_d \in \mathfrak{so}(3)\text{ [rad]}, \quad \mathbf{p}_d \in \mathbb{R}^3\text{ [m]}, \quad w_{\text{tr}} \in [0, 1], \quad u \in [-1, +1], \quad \hat{\mathbf{s}}_d \in S^2`,
            pseudo:
`xi_d   = get_desired_rotation_vec();      // Zero-RPY Vec3 in so(3)
p_d    = get_desired_translation_vec();   // Vec3 [AP, 0, Lat] m
w_tr   = clamp(get_w_translation(), 0, 1);
u_urg  = clamp(get_urgency(), -1.0, 1.0);
// Priority-1 S^2 Donders' ray: desired_gaze_dir (no torsion around gaze axis)`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "desired_rotation_vec : Desired skull rotation vector xi_d in so(3) [rad] relative to neutral triad A",
          "desired_translation_vec : Desired C1/COM horizontal translation p_d [m] in trunk frame A",
          "w_translation & urgency : Priority weight in [0, 1] and continuous CNS alertness/vigor dial u in [-1, +1]",
          "Priority-1 & Station OSC : enable_gaze_ray_priority, desired_gaze_dir on S^2, task_station_body, commanded_moment_vec, commanded_force_vec"
        ]''',

        "s1_planner": r'''        type: "3rd-Order Jerk-Limited SE(3) Planner & Disc-Metric Nullspace Chain IK",
        title: "SE(3) 3rd-Order Trajectory Planner (tau_0 = 0.28 s) & Compliant Nullspace Shift IK",
        purpose: "Purpose: To generate smooth 3rd-order attitude & translation trajectories on SE(3) with 0.00% planner overshoot and disc-metric nullspace joint redistribution.",
        steps: [
          {
            text: "Filter discontinuous rotation vector xi_d and translation vector p_d through a 3rd-order critically damped SE(3) planner with urgency compression tau_3(u) = 0.7535*tau_0 / (1 + 1.8*max(0, u)).",
            latex: String.raw`\tau_3(u) = \frac{0.7535\,\tau_0}{1 + 1.8\max(0, u)}, \qquad \left(1 + \tau_3 s\right)^3 \mathbf{x}_{\text{ref}}(s) = \mathbf{u}_{\text{cmd}}(s)`,
            pseudo:
`tau3 = 0.7535 * max(1e-4, get_trajectory_tau()) / (1.0 + 1.8 * max(0.0, u_urg));
// Exact 3-pole critically damped ODE -> 0.00% overshoot, verified T95(u) in B16
// State variables: traj_rot_{x,y,z}, traj_vel_{x,y,z}, traj_pos_{x,y,z}`
          },
          {
            text: "Map planned C1/skull horizontal translation through the disc-metric-orthogonal (or Khatib M_d^-1) chain nullspace projector Pi_null = I_d - P_comp * J_omega so horizontal translation produces anti-phase S-curve joint angles without tilting the skull.",
            latex: String.raw`\mathbf{P}_{\text{comp}} = \mathbf{W}_d^{-1}\mathbf{J}_\omega^\top\bigl(\mathbf{J}_\omega\mathbf{W}_d^{-1}\mathbf{J}_\omega^\top\bigr)^{-1}, \qquad \mathbf{\Pi}_{\text{null}} = \mathbf{I}_d - \mathbf{P}_{\text{comp}}\mathbf{J}_\omega, \qquad \mathbf{q}_{\text{null,cmd}} = \mathbf{\Pi}_{\text{null}}\mathbf{J}_{v,\text{sh}}^+\mathbf{p}_{\text{ref}}`,
            pseudo:
`// Priority-1 S^2 gaze ray (when enable_gaze_ray_priority) projects onto tangent cone of S^2
// leaving torsion around sightline s_hat identically zero (1.11e-16 Nm verified in B29).
// Nullspace IK distributes shift across C0-T1 (6-DOF or 20-DOF) with zero net rotation.`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "trajectory_tau = 0.28 s : 3rd-order critically damped SE(3) planner base time constant (B16: 0.00% overshoot)",
          "w_translation = 0..1 : Scalar Riemannian priority weight for C1 horizontal shift (B18, B30)",
          "use_dynamically_consistent_osc : Upgrades W_d^-1 compliance projector to Khatib M_d^-1 (4.79e-11 rad/s^2 leak in B30)"
        ]''',

        "s1_task_sum": r'''        type: "Intrinsic SO(3) Lie-Algebra Task Comparator & Nullspace Shift Error",
        title: "Cortical Task Error: log_SO3(R_d R_hat^T) & Nullspace C1 Shift Residual",
        purpose: "Purpose: To evaluate intrinsic geometric attitude and nullspace shift tracking errors in neutral anatomical triad A.",
        steps: [
          {
            text: "Compose desired skull rotation R_d = exp([traj_rot x]) * R_0 and extract intrinsic attitude error e_rot in so(3) via the matrix logarithm against 13.0 ms-delayed Mahony orientation R_hat.",
            latex: String.raw`\mathbf{R}_d = \exp([\boldsymbol{\xi}_{\text{ref}}\times])\mathbf{R}_0, \qquad \mathbf{e}_{\text{rot}} = \log_{\mathrm{SO}(3)}\!\bigl(\mathbf{R}_d\,\hat{\mathbf{R}}_{3B}^\top\bigr), \qquad \mathbf{e}_\omega = \boldsymbol{\omega}_{\text{ref}} - \hat{\boldsymbol{\omega}}_{3B}`,
            pseudo:
`e_rot = logSO3(R_desired * (~R_mahony_del));
e_vel = traj_vel - del_mahony_omega;
// Zero Euler angles or gimbal-lock singularities in cortical error computation.`
          },
          {
            text: "Compare planned nullspace posture q_null,cmd against delayed cuneate-decoded shift posture inside ker(J_omega) along C1 horizontal translation trajectories.",
            latex: String.raw`\mathbf{e}_{\text{null}} = \boldsymbol{\Pi}_{\text{null}}\bigl(\mathbf{q}_{\text{null,cmd}} - \hat{\mathbf{q}}_{\text{cun},3B}\bigr)`,
            pseudo:
`// Symmetric washout HPF on SE2(3) observer position/velocity strips tilt-gravity drift.`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "SO(3) Lie Error : Intrinsic geodesic rotation vector between planned and Mahony attitudes",
          "Nullspace Shift Error : Orthogonalized wrt skull angular Jacobian J_omega in R^d"
        ]''',

        "s1_pid": r'''        type: "Covariant Tensor Cortical Impedance & Denman-Beavers Critical Damping (Strictly Zero at u<=0)",
        title: "Proper Covariant Cortical Impedance Tensor K_task, Denman-Beavers D_task & Nullspace Shift",
        purpose: "Purpose: To generate strictly gated cortical attitude and nullspace shift wrenches using physical tensors {I_3, K_g,3, K_disc,3, G_mu,3} (identically 0.000 Nm at u <= 0).",
        steps: [
          {
            text: "Construct the coordinate-free symmetric positive-definite cortical stiffness tensor K_task over {I_3, K_g,3, G_mu,3, K_disc,3} and compute its Riemannian critical damping tensor D_task via Denman-Beavers matrix square root.",
            latex: String.raw`\mathbf{K}_{\text{task}} = \omega_{\text{task}}^2\mathbf{I}_3 + c_g\mathbf{K}_{g,3} + c_\mu\mathbf{G}_{\mu,3} + c_d\mathbf{K}_{\text{disc},3}, \qquad \mathbf{D}_{\text{task}} = 2\zeta_{\text{task}}\,\mathbf{I}_3^{1/2}\!\left(\mathbf{I}_3^{-1/2}\mathbf{K}_{\text{task}}\mathbf{I}_3^{-1/2}\right)^{1/2}\!\mathbf{I}_3^{1/2}`,
            pseudo:
`// Strictly zero cortical output when u <= 0 (verified < 1e-9 Nm in B17!):
vol_gate = computeVoluntaryEngagement(u_urg) * vol_active_smoothstep;
K_task   = (omega_task^2)*I3 + c_grav_task*Kg3 + c_musc_task*Gmu3 + c_disc_task*Kdisc3;
D_task   = denmanBeaversDamping(I3, K_task, zeta_task);
tau_vol  = vol_gate * (K_task * e_rot + D_task * e_vel + ki_task * K_task * int_rot + I3 * traj_acc);`
          },
          {
            text: "Update nullspace shift impedance on osteoligamentous metric K_disc,d (omega_shift, zeta_shift, ki_shift, c_ff_shift) so C1 horizontal protraction/retraction/glide overcomes passive disc stiffness.",
            latex: String.raw`\mathbf{w}_{\text{null}} = g_{\text{sh}}\,\mathbf{K}_{\text{disc},d}\!\left(\omega_{\text{sh}}\mathbf{e}_{\text{null}} + \zeta_{\text{sh}}\dot{\mathbf{e}}_{\text{null}} + k_{i,\text{sh}}\mathbf{I}_{\text{null}} + c_{\text{ff,sh}}\mathbf{q}_{\text{null,cmd}}\right)`,
            pseudo:
`// Full model values: omega_task=7.2, zeta_task=0.95, c_grav_task=0.90, c_musc_task=0.0, c_disc_task=1.90
// Nullspace shift: omega_shift=11.5, zeta_shift=0.80, ki_shift=34.0, c_ff_shift=2.70`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Coordinate-Free Cortical Gains : omega_task=7.2, zeta_task=0.95, c_grav_task=0.90, c_disc_task=1.90, ki_task=2.20",
          "Strict Zero u=0 Gate (B17) : max |dbg_vol_torque| = 0.000e+00 Nm at u <= 0",
          "Proper Cortical LPF (fc_voluntary = 2.15 Hz) & D_task via Denman-Beavers Matrix Sqrt"
        ]''',

        "s1_lpf": r'''        type: "2nd-Order Critically Damped Coordinate-Free Cortical LPF (fc_voluntary = 2.15 Hz)",
        title: "2nd-Order Critically Damped Cortical LPF (tau_vol[3] & tau_null_shift)",
        purpose: "Purpose: To low-pass filter cortical attitude and nullspace shift commands at physiological human voluntary bandwidth (2.15 Hz base).",
        steps: [
          {
            text: "Pass both the 3D cortical attitude torque tau_vol in so(3)* and the d-DOF nullspace shift generalized wrench through 2nd-order critically damped low-pass filters.",
            latex: String.raw`H_{\text{LPF,ctx}}(s) = \frac{\omega_{\text{vol}}^2}{(s + \omega_{\text{vol}})^2}, \qquad \omega_{\text{vol}} = 2\pi f_{c,\text{vol}}\;\;(f_{c,\text{vol}} = 2.15\text{ Hz})`,
            pseudo:
`fc = max(0.1, get_fc_voluntary());   // 2.15 Hz in KuoLigaments.osim
wc = 2.0 * pi * fc;   wc_sq = wc * wc;`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "fc_voluntary = 2.15 Hz : Cutoff frequency scaled smoothly by urgency u",
          "Outputs : Filtered cortical torque (3D) & nullspace shift wrench (d-DOF)"
        ]''',

        "s3_decoder": r'''        type: "Arbitrary d-DOF / M-Muscle Tikhonov Cervical Jacobian Decoder",
        title: "d-DOF Cervical Jacobian Pseudoinverse Decoder (6-DOF/72-Muscle & 20-DOF/98-Muscle)",
        purpose: "Purpose: To decode arbitrary cervical topology joint angles and velocities from spindle length/velocity states for Sub5 anti-buckling and Sub3 Mahony SO(3) fusion.",
        steps: [
          {
            text: "Automatically discover all d cervical coordinates and M active neck muscles at runtime (d=6, M=72 or d=20, M=98), and invert J_l via Tikhonov least squares to reconstruct q_hat in R^d and skull rotation vector in so(3).",
            latex: String.raw`\mathbf{K}_d = -\bigl(\mathbf{J}_l\mathbf{J}_l^\top + \epsilon_{\text{dec}}\mathbf{I}_d\bigr)^{-1}\mathbf{J}_l \in \mathbb{R}^{d\times M}, \qquad \hat{\mathbf{q}}_d = \mathbf{K}_d\,\widehat{\Delta\mathbf{L}}, \qquad \hat{\boldsymbol{\xi}}_{\text{neck}} = \mathbf{J}_{\omega,d}\,\hat{\mathbf{q}}_d`,
            pseudo:
`// Works seamlessly on both 6-DOF/72-muscle and 20-DOF/98-muscle models (B10: 0.2%-1.5% err):
est_q_d   = K_dec * est_fiber_dl;
est_qd_d  = K_dec * est_fiber_vel;
cuneate_rotvec   = J_omega_d * est_q_d;     // Zero Euler angle assumption!
cuneate_shiftvec = J_v_shift * (Pi_null * est_q_d);`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "decoder_tikhonov_eps = 1e-8 m^2 : Unbiased numerical regularization (B10 verified)",
          "Outputs : est_q_d[d] -> Sub5 Anti-Buckling | cuneate_rotvec, R_prop in SO(3) -> Sub3 Mahony"
        ]''',

        "s4_oto": r'''        type: "SO(3) Otolith Gravity Innovation with Hill-4 Linear Accel Rejection",
        title: "Otolith Gravity Innovation & Hill-4 Acceleration Gate (0.0011 deg Illusion at 2g)",
        purpose: "Purpose: To extract an otolith verticality cue on SO(3) while collapsing otolith trust under strong horizontal acceleration.",
        steps: [
          {
            text: "Compute the SO(3) cross-product gravity innovation between measured otolith UP and predicted UP, gated by quartic linear acceleration excess so +20 m/s^2 (2g) pulses induce only 0.0011 deg false tilt (B12).",
            latex: String.raw`\mathbf{e}_{\text{oto}}(t) = \tilde{\mathbf{u}}_{\text{meas}}(t) \times \bigl(\hat{\mathbf{R}}_H^W(t)^\top \mathbf{e}_y\bigr), \qquad g_{\text{acc}} = \frac{1}{1 + 16\,\|\hat{\mathbf{f}}_{\text{oto}} - 9.81\hat{\mathbf{R}}^\top\mathbf{e}_y\|^2}`,
            pseudo:
`u_exp   = (~R_hat) * Vec3(0, 1, 0);
e_oto   = u_meas % u_exp;
trans_sq = (f_oto_h - 9.81 * u_exp).normSqr();
oto_gate = 1.0 / (1.0 + 16.0 * max(0.0, trans_sq - noise_bias)); // B12: 0.0011 deg @ 20 m/s^2`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "B12 Verified : 0.0011 deg max false tilt under pure +20 m/s^2 AP & Lat linear pulses",
          "w_oto_mahony = 0.50 : Weight of otolith gravity innovation relative to SO(3) neck FK anchor"
        ]''',

        "s4_prop": r'''        type: "Intrinsic SO(3) Forward-Kinematic Proprioceptive Innovation",
        title: "Proprioceptive SO(3) Attitude Innovation (3D FK Chain Closure)",
        purpose: "Purpose: To compare the current Mahony quaternion against trunk orientation composed with the d-DOF cervical forward kinematics in SO(3).",
        steps: [
          {
            text: "Compose T1 trunk rotation with the d-DOF neck forward-kinematics rotation matrix R_FK in SO(3) and extract skew error e_prop in body coordinates (anchoring axial rotation where gravity vanishes).",
            latex: String.raw`\mathbf{R}_{\text{prop}} = \mathbf{R}_{\text{trunk}}\,\mathbf{R}_{\text{neck}}^{\text{FK}}(\hat{\mathbf{q}}_d)\,\mathbf{R}_0, \qquad \mathbf{E}_{\text{prop}} = \hat{\mathbf{R}}^\top\mathbf{R}_{\text{prop}}, \qquad \mathbf{e}_{\text{prop}} = \operatorname{vee}\!\left(\frac{\mathbf{E}_{\text{prop}} - \mathbf{E}_{\text{prop}}^\top}{2}\right)`,
            pseudo:
`// Coordinate-free SO(3) error on arbitrary 6-DOF or 20-DOF cervical chains (B12: 0.06 deg):
E_prop = (~R_hat).asMat33() * R_prop.asMat33();
e_prop = 0.5 * Vec3(E_prop(2,1)-E_prop(1,2), E_prop(0,2)-E_prop(2,0), E_prop(1,0)-E_prop(0,1));`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "B12 Verified : 0.06 deg max error across coupled 3D tilt (both w_oto=5.0 & w_oto=0.0)",
          "Universal Topology : Works seamlessly on both 6-DOF and 20-DOF cervical chains"
        ]''',

        "s4_quat": r'''        type: "SE2(3) Lie-Group Quaternion & Linear Translation Integrator",
        title: "SE2(3) Quaternion Integrator (obs_q0..3) & Translation State (No Euler Conversion Inside Ctrl)",
        purpose: "Purpose: To evolve skull attitude on Sp(1)/SO(3) and egocentric linear velocity/position via exact quaternion kinematics.",
        steps: [
          {
            text: "Integrate the unit quaternion q_hat via exact SO(3) kinematics and export coordinate-free rotation vector log_SO3(R_hat * R_0^T) (`mahony_rotvec`), keeping Euler angles strictly out of the controller.",
            latex: String.raw`\dot{\hat{\mathbf{q}}}(t) = \frac{1}{2}\,\hat{\mathbf{q}}(t)\otimes\begin{bmatrix}0 \\ \boldsymbol{\omega}_{\text{fused}}(t)\end{bmatrix}, \qquad \hat{\boldsymbol{\xi}}_{\text{mah}} = \log_{\mathrm{SO}(3)}\!\bigl(\hat{\mathbf{R}}_H^W\,\mathbf{R}_0^\top\bigr)`,
            pseudo:
`q_dot = 0.5 * q_hat * Quaternion(0, omega_fused[0], omega_fused[1], omega_fused[2]);
mahony_rotvec = logSO3(R_hat * (~R0));   // Output in so(3), zero Euler angles`
          },
          {
            text: "Rotate otolith specific force into world coordinates, subtract gravity, and evolve leaky SE2(3) linear velocity (tau_vel_leak=15.0 s) and position (tau_pos_leak=5.0 s).",
            latex: String.raw`\mathbf{a}_W = \hat{\mathbf{R}}\hat{\mathbf{f}}_{\text{oto}} + \mathbf{g}_W, \qquad \dot{\hat{\mathbf{v}}} = \mathbf{a}_W - \frac{\hat{\mathbf{v}}}{\tau_v}, \qquad \dot{\hat{\mathbf{p}}} = \hat{\mathbf{v}} - \frac{\hat{\mathbf{p}}}{\tau_p}`,
            pseudo:
`a_world = R_hat * f_oto_h + Vec3(0, -9.81, 0);
d(v_est)/dt = a_world - v_est / tau_vel_leak;
d(p_est)/dt = v_est   - p_est / tau_pos_leak;`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Zero-Euler Internals : All downstream branches operate on SO(3) matrices and so(3) vectors",
          "Kp_mahony = 0.25 rad/s, Ki_mahony = 0.008 rad/s^2, vs_leak_rate = 0.05 s^-1, tau_vel_leak = 15.0 s, tau_pos_leak = 5.0 s"
        ]''',

        "s5_ton": r'''        type: "Strictly Proper Covariant Brainstem Tonic VCR Tensor Pencil (D = 0) + Rank-1 Schur Cascade",
        title: "Covariant Tonic Spatial VCR Tensor K_ton(q), Leaky Integrator & Coronal Schur Cascade (Strictly Proper, D = 0)",
        purpose: "Purpose: To map unexpected spatial tilt in so(3) into restorative 3D tonic VCR torque via pulled-back covariant plant tensors and horizontal Schur-complement unloading.",
        steps: [
          {
            text: "Form the Strictly Proper (D = 0) 2nd-order tonic VCR tensor pencil K_ton over {K_g,3, I_3, G_mu,3, K_disc,3}, where alpha_grav_ton=0 around vertical yaw because K_g,3 e_y = 0.",
            latex: String.raw`\mathbf{K}_{\text{ton}} = \alpha_{g,\text{ton}}\mathbf{K}_{g,3} + \omega_{\text{ton}}^2\mathbf{I}_3 + \gamma_{\mu,\text{ton}}\mathbf{G}_{\mu,3} + c_{d,\text{ton}}\mathbf{K}_{\text{disc},3}, \qquad \boldsymbol{\tau}_{\text{ton}} = s_{\text{supra}}(u)\,\mathbf{K}_{\text{ton}}\mathbf{x}_{\text{ton}}`,
            pseudo:
`// Strictly Proper (D=0) 2-pole LPF (p_ton = 9.0 rad/s, p_fast = 250 rad/s):
// Current KuoLigaments values: alpha_grav_ton=-1.316, omega_ton=0.0, gamma_musc_ton=-2.086, c_disc_ton=12.229
// Plus INC/MVN verticality integrator: ki_grav_ton=2.438, c_musc_ki_ton=-2.626 (identically 0 about gravity!)`
          },
          {
            text: "Apply covariant horizontal Schur-complement unloading (c_ton_schur=0.20, beta_ton_schur=0.068, c_oto_schur=19.50) built from G_mu,H<-g * G_mu,gg^+ * G_mu,g<-H, acting exclusively in the horizontal plane subspace orthogonal to sagittal gravity pitch (verified in B22).",
            latex: String.raw`\mathbf{S}_H = \mathbf{G}_{\mu,H\leftarrow g}\,\mathbf{G}_{\mu,gg}^{+}\,\mathbf{G}_{\mu,g\leftarrow H}, \qquad \boldsymbol{\tau}_{\text{schur}} = \bigl(c_{\text{ton,sh}}\mathbf{x}_{\text{ton,sg}} + c_{\text{oto,sh}}\mathbf{x}_{\text{oto,sg3}}\bigr)\mathbf{S}_H\mathbf{e}_{\text{tilt}}`,
            pseudo:
`// Coordinate-free coronal phase-lead shaping (zero Euler if/else; verified B22.1 < 1e-3 Nm pitch leak!).`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Covariant K_ton Basis : alpha_grav_ton, omega_ton, gamma_musc_ton, c_disc_ton (p_ton = 9.0 rad/s, D = 0)",
          "Verticality Integrator : ki_grav_ton=2.438, c_musc_ki_ton=-2.626, tau_ton_int=4.0 s",
          "Schur Unloading Cascade (B22) : c_ton_schur=0.20, beta_ton_schur=0.068, c_oto_schur=19.50 (tau_oto_schur=1.55 s)"
        ]''',

        "s5_sc": r'''        type: "Strictly Proper Covariant Canal VCR Pencil D_sc, Dual Pole Pencil P_sc & Calyx Relief (D = 0)",
        title: "Covariant Semicircular Canal VCR Tensor D_sc, Pole Pencil P_sc & Calyx Inertial Relief (Strictly Proper, D = 0)",
        purpose: "Purpose: To compute restorative 3D rotational damping and inertial relief in so(3) from irregular canal signals using covariant plant tensors.",
        steps: [
          {
            text: "Integrate the 2nd-order Strictly Proper (D = 0) canal filter using the PSD dual pole pencil P_sc = p_sc*I_3 + c_omega_p_sc*(I_3^-1 K_g,3) + c_musc_p_sc*(I_3^-1 G_mu,3) (ordering decay rates Pitch < Roll < Yaw without axis tags, B23.2).",
            latex: String.raw`\mathbf{P}_{\text{sc}} = p_{\text{sc}}\mathbf{I}_3 + c_{\omega,p}\,\mathbf{I}_3^{-1}\mathbf{K}_{g,3} + c_{\mu,p}\,\mathbf{I}_3^{-1}\mathbf{G}_{\mu,3}, \qquad \dot{\mathbf{v}}_{\text{sc}} = 250\,\mathbf{P}_{\text{sc}}(\mathbf{u}_{\text{sc}} - \mathbf{x}_{\text{sc}}) - (\mathbf{P}_{\text{sc}} + 250\,\mathbf{I}_3)\mathbf{v}_{\text{sc}}`,
            pseudo:
`// Current KuoLigaments values: p_sc=1.65, c_omega_p_sc=+0.777, c_musc_p_sc=-0.821, z_sc=0.0015 s
// Zero synthesis: x_sc_eff = x_sc + z_sc * v_sc (Strictly Proper D = 0)`
          },
          {
            text: "Multiply by covariant damping tensor D_sc = omega_sc*I_3 + beta_musc_sc*G_mu,3 + c_disc_sc*K_disc,3 + c_grav_sc*K_g,3 and add horizontal calyx inertial relief c_inert_sc*(I_3,H * alpha_canal) (verified in B23.1).",
            latex: String.raw`\boldsymbol{\tau}_{\text{sc}} = -s_{\text{supra}}(u)\Bigl[\bigl(\omega_{\text{sc}}\mathbf{I}_3 + \beta_\mu\mathbf{G}_{\mu,3} + c_d\mathbf{K}_{\text{disc},3} + c_g\mathbf{K}_{g,3}\bigr)(\mathbf{x}_{\text{sc}} + z_{\text{sc}}\mathbf{v}_{\text{sc}}) - c_{\text{in}}\mathbf{I}_{3,H}\boldsymbol{\alpha}_{\text{canal}}\Bigr]`,
            pseudo:
`// omega_sc=2.0, beta_musc_sc=0.614, c_disc_sc=-0.064, c_grav_sc=-0.371, c_inert_sc=0.43`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Damping Pencil D_sc : omega_sc=2.0, beta_musc_sc=0.6143, c_disc_sc=-0.0641, c_grav_sc=-0.3711",
          "Dual Pole Pencil P_sc (B23.2) : p_sc=1.65, c_omega_p_sc=+0.7765, c_musc_p_sc=-0.8209, z_sc=0.0015 s",
          "Calyx Inertial Relief (B23.1) : c_inert_sc=0.43 acting on horizontal tensor I_3,H"
        ]''',

        "s5_phas": r'''        type: "Strictly Proper Covariant Phasic Otolith Tensor K_phas + Hill-4 Reweighting (D = 0)",
        title: "Covariant Phasic Otolith VCR K_phas(u_up x df) + Hill-4 Gate (Strictly Proper, D = 0)",
        purpose: "Purpose: To map linear translation shear eta_a = u_up x delta_f_H directly in so(3) to restorative torque with Hill-4 high-G attenuation.",
        steps: [
          {
            text: "Form the coordinate-free inertial whiplash torque axis via cross product eta_a = u_up_head x delta_f_head, gate by Hill-4 sqrt(w_oto), filter through Strictly Proper 2-pole LPF (D = 0, p_phas=1.58, z_phas=0.002 s), and apply outer sqrt(w_oto).",
            latex: String.raw`\boldsymbol{\eta}_a = \mathbf{u}_{\text{up},H} \times \Delta\mathbf{f}_{\text{oto}}, \qquad \mathbf{K}_{\text{phas}} = \frac{\alpha_{\text{in}}\mathbf{K}_{g,3} + \gamma_\mu\mathbf{G}_{\mu,3} + c_d\mathbf{K}_{\text{disc},3}}{g}, \qquad \boldsymbol{\tau}_{\text{phas}} = -w_{\text{oto}}\,s_{\text{supra}}\,\mathbf{K}_{\text{phas}}(\mathbf{x}_{\text{ph}} + z_{\text{ph}}\mathbf{v}_{\text{ph}})`,
            pseudo:
`// Coordinate-free cross product automatically annihilates gravity axis & gives exact sign on both Pitch & Roll (B14.4!):
// alpha_inert_phas=-5.265, gamma_musc_phas=+8.730, c_disc_phas=0.0, z_phas=0.002, p_phas=1.58
// Hill-4 reweighting: oto_reweight_a0_mps2=10.0, oto_reweight_tau_s=0.18, phasic_oto_tanh_mps2=16.0`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Coordinate-Free Cross Product (B14.4) : eta_a = u_up x delta_f_H in so(3) (zero axis swap bugs)",
          "Covariant Pencil K_phas : alpha_inert_phas=-5.2655, gamma_musc_phas=+8.7304, z_phas=0.002, p_phas=1.58",
          "Hill-4 + Hair Tanh (B09) : oto_reweight_a0_mps2=10.0, oto_reweight_tau_s=0.18, phasic_oto_tanh_mps2=16.0"
        ]''',

        "s5_sum": r'''        type: "Brainstem VCR Tensor Summing Junction (Strictly Proper D = 0, Zero-RPY)",
        title: "Brainstem VCR Sum & MVST Lead Output (Coordinate-Free Strictly Proper Tensor Pencils)",
        purpose: "Purpose: To sum restorative tonic, canal, and phasic VCR tensor torques in neutral anatomical triad A before descending to Sub5.",
        steps: [
          {
            text: "Sum tonic, canal, and Hill-4 reweighted phasic tensor VCR torques in so(3)* before applying the universal causal MVST biproper lead (2.5 ms).",
            latex: String.raw`\boldsymbol{\tau}_{\text{VCR}}(t) = -\bigl(\boldsymbol{\tau}_{\text{ton}} + \boldsymbol{\tau}_{\text{sc}} + \boldsymbol{\tau}_{\text{phas}}\bigr) \in \mathfrak{so}(3)^*`,
            pseudo:
`y_vcr = -(tau_ton + tau_sc + tau_phas);
brainstem_vcr_torque = evalProperLeadVec3(33, y_vcr, 0.0025, state, tau_lead_eff);`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Strictly Proper Tensor Pathways (D = 0) : K_ton (B14.1), D_sc(P_sc) (B14.3, B23), K_phas (B14.4)",
          "Universal Sub5 MVST Lead : tau_5 = 2.5 ms, tau_lead_pole = 0.021 s (zero axis-specific pole arrays)"
        ]''',

        "s5_comp_5": r'''        type: "Universal Causal Biproper Lead Compensator (Path Sub2B->Sub5 MVST, 2.5 ms)",
        title: "MVST Universal Biproper Lead: (1 + tau_z*s)/(1 + tau_p*s) (tau_5 = 2.5 ms, Isotropic)",
        purpose: "Purpose: To pre-compensate brainstem VCR torques isotropically in so(3)* for the 2.5 ms MVST descending conduction delay.",
        steps: [
          {
            text: "Apply the isotropic causal biproper 1st-order lead compensator uniformly across all 3 basis directions of neutral triad A using scalar tau_lead_pole = 21.0 ms.",
            latex: String.raw`C_5(s) = \frac{1 + (\tau_5 + \tau_p)s}{1 + \tau_p s}\,\mathbf{I}_3, \qquad \tau_5 = 2.5\text{ ms},\quad \tau_p = \max(\tau_{\text{lead,pole}},\,0.5\tau_5) = 21.0\text{ ms}`,
            pseudo:
`for i in 0..2:
  vcr_comp_5[i] = evalProperLead(33 + i, vcr_torque[i], 0.0025, tau_lead_eff);`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Isotropic Lead Formula : Identical scalar tau_lead_pole across [X, Y, Z] (Zero-RPY)"
        ]''',

        "s5_fwd_cb_ton": r'''        type: "Sub3(C) Intrinsic SO(3) Tonic Tilt Efference Comparator",
        title: "Sub3(C) Tonic Efference: c_ton = log_SO3(R_hat * R_d,4A^T)",
        purpose: "Purpose: To compute unintended spatial tilt by comparing Mahony attitude R_hat against 9.0 ms-delayed planned attitude R_d,4A on SO(3).",
        steps: [
          {
            text: "Extract the coordinate-free Lie-algebra residual between Mahony skull orientation R_hat and the planned voluntary attitude R_d,4A.",
            latex: String.raw`\mathbf{c}_{\text{ton}}(t) = \log_{\mathrm{SO}(3)}\!\bigl(\hat{\mathbf{R}}_H^W\,\mathbf{R}_{d,4A}^\top\bigr) \in \mathfrak{so}(3)`,
            pseudo:
`c_ton = logSO3(R_hat * (~R_plan_4a)); // Intrinsic SO(3) geodesic difference`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Feeds Branch 3A (1.5 ms) -> Sub2(B) Tonic VCR"
        ]''',

        "s5_fwd_cb_phas": r'''        type: "Sub3(C) Covariant Gravity & Voluntary Linear Accel Efference Calculator",
        title: "Sub3(C) Phasic Gravity & Self-Motion Linear Accel Efference c_phas",
        purpose: "Purpose: To cancel static tilt gravity shear (99.49% in B13) and predicted pivot/shift acceleration from irregular otolith specific force.",
        steps: [
          {
            text: "Filter head-frame predicted gravity g_hat_H through matched Irregular adaptation (c_irr = 0.25 s, alpha_irr = 0.1527) and add planned voluntary pivot/translation acceleration in frame H.",
            latex: String.raw`\tilde{\mathbf{g}}_H = (\alpha_{\text{irr}}-1)\mathbf{x}_{g,\text{ad}} + \hat{\mathbf{g}}_H, \qquad \mathbf{c}_{\text{phas}} = -\tilde{\mathbf{g}}_H + \hat{\mathbf{R}}_W^H\,\mathbf{a}_{\text{plan},4B}`,
            pseudo:
`g_head    = (~R_hat) * Vec3(0, -9.81, 0);
g_adapted = (0.152653 - 1.0) * gravity_adapt_state + g_head; // B13: 99.49% cancel`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "B13 Verified : 99.49% (Pitch) & 99.48% (Roll) static tilt gravity shear cancelled"
        ]''',

        "s6_ccr": r'''        type: "Strictly Proper GL(d)-Invariant Tucker/SVD Synergy CCR + Covariant Task CCR (D = 0)",
        title: "Covariant Spinal CCR: Task Pencil K_ccr(q), Oblique Decoupling G_mu,off & Schur Unloading (Strictly Proper, D = 0)",
        purpose: "Purpose: To filter per-muscle Ia stretch and decoded so(3) neck errors using covariant stiffness/muscle tensors and oblique cross-coupling compensation.",
        steps: [
          {
            text: "Filter all M muscle stretch rates through an isotropic 2nd-order Strictly Proper spinal interneuron LPF (z_ccr = 4.0 ms, p_ccr = 85.0 rad/s, D = 0).",
            latex: String.raw`H_{\text{ccr}}(s) = \frac{p_{\text{ccr}}p_{\text{fast}}(1 + z_{\text{ccr}}s)}{(s + p_{\text{ccr}})(s + p_{\text{fast}})}, \qquad y_{\text{ccr},i} = x_{1,\text{ccr},i} + z_{\text{ccr}}x_{2,\text{ccr},i}`,
            pseudo:
`// Uniform pole & zero across all M muscles (72 on 6-DOF or 98 on 20-DOF; zero Euler suffixes!)`
          },
          {
            text: "In parallel, evaluate covariant task-space CCR on c_pos = J_omega * q_hat_d - traj_rot using K_ccr = c_disc*K_disc,3 + gamma_musc*G_mu,3 + c_grav*K_g,3 plus traceless oblique decoupling G_mu,off and horizontal Schur unloading (verified in B24.2).",
            latex: String.raw`\boldsymbol{\tau}_{\text{CCR}} = -s_{\text{sp}}(u)\Bigl[\mathbf{K}_{\text{ccr}}(\mathbf{c}_p + z_{\text{ccr}}\mathbf{c}_v) + \mathbf{G}_{\mu,\text{off}}(\kappa_{\text{ob}}\mathbf{c}_p + \beta_{\text{ob}}\mathbf{c}_v) - c_{\text{sh}}\mathbf{S}_H\mathbf{c}_p\Bigr]`,
            pseudo:
`// KuoLigaments calibrated tensors: c_disc_ccr=0.4522, gamma_musc_ccr=-0.0303, c_grav_ccr=-0.0895
// Oblique decoupling (B24.2): kappa_obliq_ccr=2.46, beta_obliq_ccr=0.018, c_schur_obliq_ccr=1.88`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Isotropic Filter : z_ccr = 0.004 s, p_ccr = 85.0 rad/s, p_fast = 250.0 rad/s (D = 0)",
          "Covariant K_ccr : c_disc_ccr=0.4522, gamma_musc_ccr=-0.0303, c_grav_ccr=-0.0895",
          "Oblique & Schur (B24) : kappa_obliq_ccr=2.46, beta_obliq_ccr=0.018, c_schur_obliq_ccr=1.88"
        ]''',

        "s6_rect": r'''        type: "GL(d)-Invariant Tucker/SVD Muscle-Fiber Synergy Reflector (Strictly Proper, D = 0)",
        title: "Tucker/SVD Muscle-Synergy Projector P_syn = V_syn V_syn^T & Homonymous Ia Scaling",
        purpose: "Purpose: To map rectified Ia stretch signals smoothly into motoneuron excitations via homonymous kappa_ia_local and Tucker/SVD muscle synergy projector P_syn.",
        steps: [
          {
            text: "Half-wave rectify every muscle's filtered stretch output y_ccr,i with C^1 knee 0.02 imp/s, then blend homonymous stretch reflex (kappa_ia_local) with GL(d)-invariant muscle-synergy projection P_syn = V_syn * V_syn^T (kappa_ia_synergy).",
            latex: String.raw`\mathbf{u}_{\text{ccr}} = s_{\text{sp}}(u)\bigl(\kappa_{\text{Ia}}\mathbf{I}_M + \kappa_{\text{syn}}\mathbf{V}_{\text{syn}}\mathbf{V}_{\text{syn}}^\top\bigr)\mathcal{R}_{0.02}(\mathbf{y}_{\text{ccr}})`,
            pseudo:
`// V_syn = right singular matrix of standardized A_d = J_d * F_max (coordinate-system invariant!)
// KuoLigaments values: kappa_ia_local = 0.010, kappa_ia_synergy = 0.005`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "GL(d)-Invariant SVD Projector : P_syn = V_syn * V_syn^T (invariant under any linear change of neck coordinates)",
          "Gains : kappa_ia_local = 0.010, kappa_ia_synergy = 0.005 + Sub1B 2.5 ms Proper Lead (D = 0)"
        ]''',

        "s7_torque_sum": r'''        type: "Task Wrench & Optional 12D Coordinate-Free LIP Adaptive Override Junction",
        title: "Cortical + VCR + Task CCR + 12D LIP Adaptive Superposition & Spatial Routing",
        purpose: "Purpose: To sum cortical voluntary, brainstem VCR, and task CCR wrenches (plus optional 12D LIP adaptive law) and route them into the d-DOF QP.",
        steps: [
          {
            text: "Combine cortical voluntary wrench, brainstem VCR wrench, task CCR wrench (or exact 12D coordinate-free Linear-in-the-Parameters adaptive torque Y(q,v,t)*theta_hat when enabled), plus optional SE(3)* station wrench J_S^T w_cmd.",
            latex: String.raw`\boldsymbol{\tau}_{\text{total}} = \boldsymbol{\tau}_{\text{vol},4C} + \boldsymbol{\tau}_{\text{VCR},5} + \boldsymbol{\tau}_{\text{CCR}} \quad \Bigl(\text{or } \boldsymbol{\tau}_{\text{LIP}} = \mathbf{Y}(t)\hat{\boldsymbol{\theta}}(t) \in \mathbb{R}^{3\times 12}\cdot\mathbb{R}^{12}\Bigr)`,
            pseudo:
`// Zero-RPY Adaptive Controller (Phase 3 B31-B33):
// 12D Y(t) built strictly from {I_3, K_g,3, K_disc,3, G_mu,3} acting on brainstem/spinal states!
// Mode A: Complex Harmonic RLS (-63.6% res) | Mode B: Filtered-X SPR RLS (-35.2% helmet+fatigue)`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Zero Axis Booleans : All 3 spatial axes & all 19 nominal subsystems active simultaneously",
          "Optional Adaptive Override (B31-B33) : HeadNeckNeuralControllerAdaptive 12D Filtered-X RLS + CBF cone"
        ]''',

        "s7_qp": r'''        type: "Coordinate-Free d-DOF Semismooth-Newton Bounded QP, Khatib M_d^-1 Nullspace & ker(J_l) Co-Activation",
        title: "d-DOF Semismooth-Newton QP, Khatib M_d^-1 Nullspace Anti-Buckling & Priority-4 ker(J_l) Co-Contraction",
        purpose: "Purpose: To distribute 3D head wrenches, chain nullspace anti-buckling/C1-shift torques, and Priority-4 isometric co-activation across all M=72 or 98 neck muscles.",
        steps: [
          {
            text: "Compute chain nullspace anti-buckling & C1 shift wrench on W_d = K_disc,d + eps*G_mu,d (or Khatib M_d^-1 dynamically consistent projector N_1^T -> 4.79e-11 rad/s^2 acceleration leak in B30.1) so internal spine curvature never perturbs skull attitude.",
            latex: String.raw`\boldsymbol{\tau}_{\text{buckle}} = -\mathbf{\Pi}_{\text{null}}^\top\mathbf{K}_{\text{disc},d}\bigl(\kappa_b\hat{\mathbf{q}}_d + \beta_b\dot{\hat{\mathbf{q}}}_d\bigr), \qquad \mathbf{N}_1^\top = \mathbf{I}_d - \mathbf{J}_\omega^\top\boldsymbol{\Lambda}_1\mathbf{J}_\omega\mathbf{M}_d^{-1}`,
            pseudo:
`// KuoLigaments calibrated anti-buckling: kappa_buckle = 0.64, beta_buckle = 0.023
// B27.1 (20-DOF): suppresses Rank-17 C2-C6 zigzag buckling by -37.3%!`
          },
          {
            text: "Solve the exact d-DOF Semismooth-Newton dual QP for motor activations around bounded 1g equilibrium u0[M], allowing bilateral unloading down to 0.005 where permitted (B26), plus optional Priority-4 ker(A_iso) isometric SRS co-contraction preload (B30.2: 3.33e-16 Nm leak).",
            latex: String.raw`\min_{\mathbf{u}_\alpha}\;\frac{1}{2}\|\mathbf{u}_\alpha - \mathbf{u}_{\min}\|_2^2 + \frac{1}{2}\mathbf{r}^\top R^{-1}\mathbf{r} + \mathbf{u}_{\text{null,pre}}, \qquad \mathbf{A}_{\text{iso}}\mathbf{u}_{\text{null,pre}} = \mathbf{0}`,
            pseudo:
`// Priority-4 co-contraction lies in ker(J_l) with 3.33e-16 Nm torque leak (B30.2).`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Covariant Chain Anti-Buckling : kappa_buckle = 0.64, beta_buckle = 0.023 (Rank-17 suppression on 20-DOF)",
          "4-Priority OSC (B28-B30) : SE(3)* Station | S^2 Donders' Gaze | Khatib M_d^-1 Nullspace | ker(J_l) Co-Contraction",
          "u0[M] Equilibrium : 72-muscle EMG-band (6-DOF) & 98-muscle bounded [0.010, 0.283] (20-DOF)"
        ]''',

        "s7_recip": r'''        type: "Isotropic Voluntary-Gated Sherrington Reciprocal Ia Inhibition",
        title: "Coordinate-Free Presynaptic Reciprocal Inhibition (SO(3) + Nullspace Speed Gate)",
        purpose: "Purpose: To gate antagonist Ia CCR stretch reflexes smoothly using intrinsic rotation and nullspace speeds.",
        steps: [
          {
            text: "Evaluate the coordinate-free voluntary movement gate from ||traj_vel|| and ||qdot_null|| so bilateral CCR stiffness stays 100% intact during external perturbations and relaxes antagonists during voluntary movements.",
            latex: String.raw`g_{\text{vol}} = e(u)\cdot \mathcal{S}\!\left(\max\Bigl(\frac{\|\boldsymbol{\xi}\|}{0.08},\;\frac{\|\boldsymbol{\omega}\|}{0.10}\Bigr)\right), \qquad g_{\text{recip}} = 1 - g_{\text{vol}}(1 - K_{\text{recip}})`,
            pseudo:
`// Verified in B19.2: vol_gate = 1.0000 during static +30 deg voluntary posture hold.`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "K_recip_inhib = 0.0 (nominal) : Full antagonist CCR release during high-urgency volition",
          "Coordinate-Free Gate : Norm on so(3) + R^d nullspace (Zero-RPY)"
        ]''',

        "io_skull_omega": r'''        type: "Plant Vestibular Input (3D Head Angular Velocity in Skull Frame)",
        title: "Skull Angular Velocity Input: omega_head = R_W^H * omega_world",
        purpose: "Purpose: To read physical 3D skull angular velocity in head coordinates as the input to the 6 semicircular canals.",
        steps: [
          {
            text: "Measure skull spatial angular velocity from Simbody and resolve in head-fixed coordinates [e1, e2, e3].",
            latex: String.raw`\boldsymbol{\omega}_{\text{head}}(t) = \bigl(\mathbf{R}_H^W(t)\bigr)^\top\boldsymbol{\omega}_{\text{world}}(t) \in \mathfrak{so}(3)`,
            pseudo:
`omega_world = cached_skull->getMobilizedBody().getBodyAngularVelocity(state);
omega_head  = (~X_GS.R()) * omega_world;`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "Output : head_body_angular_velocity [rad/s] resolved in skull triad [e1, e2, e3]"
        ]''',

        "io_trunk_ref": r'''        type: "Thoracic T1 Base Frame SO(3) Orientation & Velocity Anchor",
        title: "T1 Trunk Frame Anchor: R_trunk in SO(3) & omega_trunk in so(3)",
        purpose: "Purpose: To read T1 spine body transform and angular velocity intrinsically on SE(3) without querying Euler coordinate names.",
        steps: [
          {
            text: "Read the spine body orientation matrix R_trunk and angular velocity omega_trunk directly from Simbody to anchor cervical forward kinematics in space.",
            latex: String.raw`\mathbf{R}_{\text{trunk}}(t) \in \mathrm{SO}(3), \qquad \boldsymbol{\omega}_{\text{trunk}}(t) \in \mathfrak{so}(3)`,
            pseudo:
`// Coordinate-free body kinematics read directly from base spine body (zero coordinate string lookup).`
          }
        ],
        desc: "",
        latex: "",
        math: "",
        params: [
          "T1 Spine Transform : Intrinsic SO(3) rotation & angular velocity wrt ground"
        ]''',
    }

    for k, body in block_updates.items():
        text = _replace_block_info(text, k, body)

    # 4. Also check for leftover legacy references inside untouched parameter notes/strings
    # (without altering s6_skeleton anatomical coordinate names pitch1/2..yaw1/2 or test outputs)
    clean_pairs = [
        ("6-DOF QP, ", "d-DOF QP, "),
        ("solves 6-DOF QP,", "solves d-DOF QP,"),
        ("K_p,ccr : 3×3 Isotropic CCR Task Gain Matrix", "K_ccr : Covariant Tensor CCR Pencil"),
        ("p_ccr = 99.92 rad/s", "p_ccr = 85.0 rad/s"),
        ("tau_lead_pole = 8.0 ms", "tau_lead_pole = 21.0 ms"),
        ("6-DOF &amp; 3-DOF", "d-DOF &amp; so(3)"),
    ]
    for old_s, new_s in clean_pairs:
        text = text.replace(old_s, new_s)

    with open(EXPLORER_DOCS, "w", encoding="utf-8") as f:
        f.write(text)
    shutil.copyfile(EXPLORER_DOCS, EXPLORER_ROOT)
    print(f"[OK] Updated explorer HTML ({os.path.getsize(EXPLORER_DOCS)/1e3:.1f} KB) -> {EXPLORER_DOCS} & {EXPLORER_ROOT}")


def main():
    strips = make_poster_strips()
    update_poster(strips)
    update_explorer()


if __name__ == "__main__":
    main()
