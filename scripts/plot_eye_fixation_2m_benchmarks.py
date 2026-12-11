#!/usr/bin/env python3
"""Generate Multi-Panel Diagnostic Plots for 2.0 m Eye Fixation Bode (x5) & Eye_Vol3D Baseline."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)

SUMMARY_JSON = os.path.join(_ROOT, "logs", "eye_fixation_2m_baseline_summary.json")
TRACE_DIR = os.path.join(_ROOT, "results", "eye_controller_baseline", "traces")
OUT_DIR = os.path.join(_ROOT, "results", "eye_controller_baseline")
ART_DIR = r"C:\Users\User\.gemini\antigravity\brain\89fb8d56-9d12-4051-a256-02497ef8d6ae"

BODE_MODES = ("Eye_APEO", "Eye_LatEC", "Eye_YawMA", "Eye_PitchMA", "Eye_RollEC")
MODE_TITLES = {
    "Eye_APEO": "Eye_APEO (AP Surge -> Pitch)",
    "Eye_LatEC": "Eye_LatEC (Lat Sway -> Horiz)",
    "Eye_YawMA": "Eye_YawMA (Yaw Rot -> Horiz)",
    "Eye_PitchMA": "Eye_PitchMA (T1 Pitch -> Pitch)",
    "Eye_RollEC": "Eye_RollEC (Roll -> Fovea & Torsion)",
}
MAIN_IDX_MAP = {
    "Eye_APEO": 2,
    "Eye_LatEC": 1,
    "Eye_YawMA": 1,
    "Eye_PitchMA": 2,
    "Eye_RollEC": 1,
}
SAMPLE_COLORS = {
    "Nominal_Lit": "#0b3c5d",
    "Sample_1": "#d95f02",
    "Sample_2": "#1b9e77",
    "Sample_3": "#7570b3",
    "Sample_4": "#e7298a",
    "Sample_5": "#66a61e",
}


def plot_5axis_eye_bode(summary: Dict[str, Any], out_png: str) -> None:
    results = summary["results"]
    sample_names = [s for s in results.keys() if results[s]]

    fig, axes = plt.subplots(4, 5, figsize=(23, 15.5), dpi=160)
    fig.suptitle(
        "Binocular Eye Controller Baseline @ D = 2.0 m Stationary Target (Before Any Tuning)\n"
        "Literature Nominal + 5 Latin-Hypercube Literature Samples on Converged 20-DOF v2p4 Head-Neck Plant",
        fontsize=14,
        fontweight="bold",
        y=0.988,
    )

    for col, mode in enumerate(BODE_MODES):
        ax_g = axes[0, col]
        ax_p = axes[1, col]
        ax_t = axes[2, col]
        ax_f = axes[3, col]

        # Collect frequency arrays across samples
        nom_res = results.get("Nominal_Lit", {}).get(mode) or next(iter(results.values()))[mode]
        f_keys = list(nom_res["freq_results"].keys())
        freqs = np.array([nom_res["freq_results"][k]["freq_hz"] for k in f_keys], dtype=float)

        all_gdb = []
        all_ph = []
        for sname in sample_names:
            mres = results[sname].get(mode)
            if not mres or mres.get("aborted"):
                continue
            fr = mres["freq_results"]
            gdb = np.array([fr[k]["fix_gain_db"] for k in f_keys], dtype=float)
            ph = np.array([fr[k]["fix_phase_deg"] for k in f_keys], dtype=float)
            all_gdb.append(gdb)
            all_ph.append(ph)

            is_nom = sname == "Nominal_Lit"
            lw = 2.3 if is_nom else 1.15
            alpha = 0.98 if is_nom else 0.65
            zord = 6 if is_nom else 3
            col_c = SAMPLE_COLORS.get(sname, "#555555")
            lbl = sname if col == 0 else None

            ax_g.semilogx(freqs, gdb, marker="o" if is_nom else ".", lw=lw, alpha=alpha, color=col_c, zorder=zord, label=lbl)
            ax_p.semilogx(freqs, ph, marker="o" if is_nom else ".", lw=lw, alpha=alpha, color=col_c, zorder=zord)

            # For Eye_RollEC, overlay Torsional Counter-Roll gain & phase!
            if mode == "Eye_RollEC" and mres.get("torsion_freq_results"):
                tfr = mres["torsion_freq_results"]
                tg_db = np.array([tfr[k]["fix_gain_db"] for k in f_keys], dtype=float)
                t_ph = np.array([tfr[k]["fix_phase_deg"] for k in f_keys], dtype=float)
                if is_nom:
                    ax_g.semilogx(
                        freqs, tg_db, marker="s", ls="--", lw=2.0, color="#b2182b", zorder=7,
                        label="Nominal Torsion VOR",
                    )
                    ax_p.semilogx(freqs, t_ph, marker="s", ls="--", lw=2.0, color="#b2182b", zorder=7)
                else:
                    ax_g.semilogx(freqs, tg_db, ls=":", lw=0.9, alpha=0.45, color="#b2182b")
                    ax_p.semilogx(freqs, t_ph, ls=":", lw=0.9, alpha=0.45, color="#b2182b")

        if len(all_gdb) >= 2:
            g_stack = np.vstack(all_gdb)
            p_stack = np.vstack(all_ph)
            ax_g.fill_between(freqs, g_stack.min(axis=0), g_stack.max(axis=0), color="#0b3c5d", alpha=0.10, zorder=1)
            ax_p.fill_between(freqs, p_stack.min(axis=0), p_stack.max(axis=0), color="#0b3c5d", alpha=0.10, zorder=1)

        ax_g.axhline(0.0, color="black", ls="--", lw=1.3, label="Ideal 2m Fixation (0 dB)" if col == 0 else None)
        if mode == "Eye_RollEC":
            # Literature torsional VOR gain ~0.50-0.70 => -6.0 to -3.1 dB
            ax_g.axhspan(-6.0, -3.1, color="#b2182b", alpha=0.10, label="Human Torsion VOR (0.50-0.70)")
            ax_g.legend(loc="lower right", fontsize=7.5, framealpha=0.88)
        elif col == 0:
            ax_g.legend(loc="lower left", fontsize=7.5, ncol=2, framealpha=0.88)

        ax_g.set_title(MODE_TITLES[mode], fontsize=10.5, fontweight="bold")
        ax_g.set_ylabel("Fixation Gain [dB]" if col == 0 else "")
        ax_g.set_ylim(-13.5, 4.5)
        xt = [v for v in (0.12, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0) if freqs.min() * 0.85 <= v <= freqs.max() * 1.15]
        for ax_log in (ax_g, ax_p):
            ax_log.set_xticks(xt)
            ax_log.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
            ax_log.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax_g.grid(True, which="both", alpha=0.28)

        ax_p.axhline(0.0, color="black", ls="--", lw=1.3)
        ax_p.set_ylabel("Fixation Phase [deg]" if col == 0 else "")
        ax_p.set_xlabel("Frequency [Hz]")
        ax_p.set_ylim(-65.0, 48.0)
        ax_p.grid(True, which="both", alpha=0.28)

        # Row 3: Steady-state time series (t = 8.0 .. 14.0 s) & Row 4: FFT Velocity Spectrum
        midx = MAIN_IDX_MAP[mode]
        nom_trace_path = os.path.join(TRACE_DIR, f"Nominal_Lit_{mode}.npz")
        if os.path.exists(nom_trace_path):
            ntr = np.load(nom_trace_path)
            t_tr = ntr["t"]
            m_win = (t_tr >= 8.0) & (t_tr <= 14.0)

            for sname in sample_names:
                if sname == "Nominal_Lit":
                    continue
                stp = os.path.join(TRACE_DIR, f"{sname}_{mode}.npz")
                if os.path.exists(stp):
                    str_d = np.load(stp)
                    ax_t.plot(
                        str_d["t"][m_win], str_d["eye_conj_deg"][m_win, midx],
                        lw=0.85, alpha=0.45, color=SAMPLE_COLORS.get(sname, "#777777"),
                    )

            ax_t.plot(
                t_tr[m_win], ntr["eye_req_deg"][m_win, midx],
                color="black", ls="--", lw=1.5, label="Required 2m Eye Angle" if col == 0 else None,
            )
            ax_t.plot(
                t_tr[m_win], ntr["eye_conj_deg"][m_win, midx],
                color="#0b3c5d", lw=1.8, label="Actual Eye (Nominal)" if col == 0 else None,
            )
            ax_t.plot(
                t_tr[m_win], ntr["err_bino_deg"][m_win],
                color="#c51b7d", lw=1.15, alpha=0.9, label="Bino Gaze Err |e|" if col == 0 else None,
            )
            if col == 0:
                ax_t.legend(loc="upper right", fontsize=7.5, framealpha=0.88)
            ax_t.set_ylabel("Angle / Error [deg]" if col == 0 else "")
            ax_t.set_xlabel("Time [s]")
            ax_t.grid(True, alpha=0.28)

            # Row 4: Eye Angular Velocity FFT & Outside-band (>8.5 Hz) check
            m_post = t_tr >= 5.0
            dt_s = float(np.median(np.diff(t_tr[m_post])))
            vel_eye = np.gradient(ntr["eye_conj_deg"][m_post, midx], dt_s)
            fft_f = np.fft.rfftfreq(len(vel_eye), d=dt_s)
            fft_m = (2.0 / max(1, len(vel_eye))) * np.abs(np.fft.rfft(vel_eye - np.mean(vel_eye)))
            m_f20 = (fft_f >= 0.1) & (fft_f <= 20.0)
            ax_f.plot(fft_f[m_f20], fft_m[m_f20], color="#0b3c5d", lw=1.25, label="Nominal Eye Vel FFT" if col == 0 else None)
            ax_f.axvline(8.5, color="#d73027", ls="--", lw=1.2, label="8.5 Hz HF Cutoff" if col == 0 else None)
            if col == 0:
                ax_f.legend(loc="lower right", fontsize=7.5, framealpha=0.88)
            ax_f.set_ylabel("Eye Vel Amp [deg/s]" if col == 0 else "")
            ax_f.set_xlabel("Frequency [Hz]")
            ax_f.set_xlim(0.0, 20.0)
            ax_f.grid(True, alpha=0.28)

            txt = (
                f"Nom Gaze RMS: {nom_res['gaze_err_rms_deg']:.2f}° (P95 {nom_res['gaze_err_p95_deg']:.2f}°)\n"
                f"Slip RMS: {nom_res['retinal_slip_rms_dps']:.2f} °/s | Verg: {nom_res['vergence_mean_deg']:.2f}°\n"
                f"1/D_hat: {nom_res['inv_depth_mean_m_inv']:.2f} m⁻¹ | HF>8.5: {nom_res['hf_gt8p5_rms_degs']:.2f} °/s"
            )
            ax_f.text(
                0.97, 0.93, txt, transform=ax_f.transAxes, ha="right", va="top",
                fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#adb5bd", alpha=0.92),
            )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.962])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_vol3d_eye_tracking(summary: Dict[str, Any], out_png: str) -> None:
    results = summary["results"]
    sample_names = [s for s in results.keys() if "Eye_Vol3D" in results[s] and not results[s]["Eye_Vol3D"].get("aborted")]

    fig, axes = plt.subplots(3, 2, figsize=(16.5, 13.5), dpi=160)
    fig.suptitle(
        "Eye_Vol3D @ D = 2.0 m Stationary Target During 3D Cross-Quadrant Voluntary Head Turn (u = 0.65)\n"
        "Head Waypoints: [0,0,0] -> [+12° R, +30° Y, +18° P] -> [-10° R, -26° Y, -14° P] -> [0,0,0] (Before Eye Tuning)",
        fontsize=13.5,
        fontweight="bold",
        y=0.988,
    )

    nom_tp = os.path.join(TRACE_DIR, "Nominal_Lit_Eye_Vol3D.npz")
    if os.path.exists(nom_tp):
        ntr = np.load(nom_tp)
        t = ntr["t"]
        head = ntr["head_glob_deg"]
        eye = ntr["eye_conj_deg"]
        req = ntr["eye_req_deg"]

        # Panel (0, 0): Head Global Attitude vs Conjugate Eye Counter-Rotation
        ax = axes[0, 0]
        ax_cols = ("#e41a1c", "#377eb8", "#4daf4a")
        ax_names = ("Roll/Torsion (X)", "Yaw/Horiz (Y)", "Pitch/Vert (Z)")
        for j in range(3):
            ax.plot(t, head[:, j], color=ax_cols[j], ls=":", lw=1.35, alpha=0.85, label=f"Head {ax_names[j]}")
            ax.plot(t, eye[:, j], color=ax_cols[j], ls="-", lw=2.0, label=f"Eye-in-Head {ax_names[j]}")
            if j in (1, 2):
                ax.plot(t, req[:, j], color=ax_cols[j], ls="--", lw=1.1, alpha=0.75)
        ax.axhline(39.0, color="#666666", ls="--", lw=0.9)
        ax.axhline(-39.0, color="#666666", ls="--", lw=0.9)
        ax.set_title("1. 3D Head Rotation vs. Conjugate Eye-in-Head Counter-Rotation (Nominal_Lit)", fontweight="bold")
        ax.set_ylabel("Angle [deg]")
        ax.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.9)
        ax.grid(True, alpha=0.28)

    # Panel (0, 1): Binocular Foveal Gaze Error Across All Samples
    ax = axes[0, 1]
    for sname in sample_names:
        stp = os.path.join(TRACE_DIR, f"{sname}_Eye_Vol3D.npz")
        if not os.path.exists(stp):
            continue
        sd = np.load(stp)
        is_nom = sname == "Nominal_Lit"
        v_rms = results[sname]["Eye_Vol3D"]["gaze_err_rms_deg"]
        v_hold = results[sname]["Eye_Vol3D"]["gaze_err_hold_rms_deg"]
        ax.plot(
            sd["t"], sd["err_bino_deg"],
            lw=2.1 if is_nom else 1.1,
            alpha=0.98 if is_nom else 0.68,
            color=SAMPLE_COLORS.get(sname, "#555555"),
            zorder=6 if is_nom else 3,
            label=f"{sname} (RMS {v_rms:.2f}°, hold {v_hold:.2f}°)",
        )
    ax.axhline(1.0, color="#2ca25f", ls="--", lw=1.1, label="1.0° Foveal Radius")
    ax.axhline(2.0, color="#d95f02", ls=":", lw=1.1, label="2.0° Parafoveal Radius")
    ax.set_title("2. Binocular Foveal Gaze Error on 2.0 m Target Across Sampled Sets", fontweight="bold")
    ax.set_ylabel("Foveal Gaze Error [deg]")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.9)
    ax.grid(True, alpha=0.28)

    # Panel (1, 0): Signed World Gaze Azimuth & Elevation Error
    ax = axes[1, 0]
    for sname in sample_names:
        stp = os.path.join(TRACE_DIR, f"{sname}_Eye_Vol3D.npz")
        if not os.path.exists(stp):
            continue
        sd = np.load(stp)
        is_nom = sname == "Nominal_Lit"
        ax.plot(
            sd["t"], sd["err_az_deg"],
            lw=2.0 if is_nom else 0.85, alpha=0.95 if is_nom else 0.40,
            color="#1f78b4", label="Nominal World Azimuth Err (Y)" if is_nom else None,
        )
        ax.plot(
            sd["t"], sd["err_el_deg"],
            lw=2.0 if is_nom else 0.85, alpha=0.95 if is_nom else 0.40,
            color="#e31a1c", label="Nominal World Elevation Err (Z)" if is_nom else None,
        )
    ax.axhline(0.0, color="black", ls="--", lw=1.0)
    ax.set_title("3. Signed World Gaze Azimuth (Horiz) vs. Elevation (Vert) Error", fontweight="bold")
    ax.set_ylabel("Signed Gaze Error [deg]")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.9)
    ax.grid(True, alpha=0.28)

    # Panel (1, 1): Retinal Image Slip Speed & Saccadic Catch-Up Burst Gate
    ax = axes[1, 1]
    ax2 = ax.twinx()
    for sname in sample_names:
        stp = os.path.join(TRACE_DIR, f"{sname}_Eye_Vol3D.npz")
        if not os.path.exists(stp):
            continue
        sd = np.load(stp)
        is_nom = sname == "Nominal_Lit"
        ax.plot(
            sd["t"], sd["slip_dps"],
            lw=1.9 if is_nom else 0.9, alpha=0.95 if is_nom else 0.45,
            color=SAMPLE_COLORS.get(sname, "#555555"),
            label=f"{sname} Slip" if is_nom else None,
        )
        if is_nom:
            ax2.fill_between(sd["t"], 0.0, sd["burst_gate"], color="#fb9a99", alpha=0.28, label="OPN Saccade Burst Gate")
    ax.axhline(4.0, color="#2ca25f", ls="--", lw=1.2, label="4 deg/s Acuity Blur Threshold")
    ax.set_title("4. Retinal Image Slip Speed [deg/s] & Catch-Up Saccade Burst Gate", fontweight="bold")
    ax.set_ylabel("Retinal Slip Speed [deg/s]")
    ax2.set_ylabel("Saccade Burst Gate [0..1]")
    ax2.set_ylim(0.0, 1.15)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.9)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.9)
    ax.grid(True, alpha=0.28)

    # Panel (2, 0): Binocular Vergence Tracking & Online Inverse-Depth 1/D_hat Convergence
    ax = axes[2, 0]
    ax_d = ax.twinx()
    for sname in sample_names:
        stp = os.path.join(TRACE_DIR, f"{sname}_Eye_Vol3D.npz")
        if not os.path.exists(stp):
            continue
        sd = np.load(stp)
        is_nom = sname == "Nominal_Lit"
        if is_nom:
            ax.plot(sd["t"], sd["verg_req_deg"], color="black", ls="--", lw=1.6, label="Geometric Required Vergence")
        ax.plot(
            sd["t"], sd["verg_act_deg"],
            lw=2.0 if is_nom else 0.95, alpha=0.95 if is_nom else 0.48,
            color=SAMPLE_COLORS.get(sname, "#555555"),
            label="Nominal Actual Vergence" if is_nom else None,
        )
        ax_d.plot(
            sd["t"], sd["inv_depth"],
            ls="-.", lw=1.8 if is_nom else 0.85, alpha=0.90 if is_nom else 0.35,
            color="#6a3d9a" if is_nom else "#9e9ac8",
            label="Nominal 1/D_hat [m⁻¹]" if is_nom else None,
        )
    ax_d.axhline(0.50, color="#6a3d9a", ls=":", lw=1.2, label="True 1/D = 0.50 m⁻¹")
    ax.set_title("5. Binocular Vergence [deg] & Online Depth Belief 1/D_hat Convergence", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Vergence Angle [deg]")
    ax_d.set_ylabel("Estimated Inverse Depth 1/D_hat [m⁻¹]", color="#6a3d9a")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.9)
    ax_d.legend(loc="lower right", fontsize=7.8, framealpha=0.9)
    ax.grid(True, alpha=0.28)

    # Panel (2, 1): EOM Peak Activation & Eye Coordinate ROM Margins (+/-40 deg H/V, +/-10 deg Torsion)
    ax = axes[2, 1]
    ax_a = ax.twinx()
    if os.path.exists(nom_tp):
        ntr = np.load(nom_tp)
        t = ntr["t"]
        eq = ntr["eye_q_deg"]
        max_hv_t = np.max(np.abs(eq[:, [0, 1, 3, 4]]), axis=1)
        max_tor_t = np.max(np.abs(eq[:, [2, 5]]), axis=1)
        ax.plot(t, max_hv_t, color="#0b3c5d", lw=2.0, label="Nominal Max |q_eye| Horiz/Vert (limit 40°)")
        ax.plot(t, max_tor_t, color="#1b9e77", lw=1.7, label="Nominal Max |q_eye| Torsion (limit 10°)")
        ax_a.plot(t, ntr["eom_act_max"], color="#d95f02", lw=1.8, ls="--", label="Nominal Peak EOM Activation")
    for sname in sample_names:
        if sname == "Nominal_Lit":
            continue
        stp = os.path.join(TRACE_DIR, f"{sname}_Eye_Vol3D.npz")
        if os.path.exists(stp):
            sd = np.load(stp)
            ax.plot(sd["t"], np.max(np.abs(sd["eye_q_deg"][:, [0, 1, 3, 4]]), axis=1), lw=0.85, alpha=0.4, color="#0b3c5d")
            ax_a.plot(sd["t"], sd["eom_act_max"], lw=0.85, alpha=0.35, ls="--", color="#d95f02")
    ax.axhline(40.0, color="#0b3c5d", ls=":", lw=1.3, label="40° H/V Anatomical ROM Limit")
    ax.axhline(10.0, color="#1b9e77", ls=":", lw=1.3, label="10° Torsion ROM Limit")
    ax.set_ylim(0.0, 44.0)
    ax_a.set_ylim(0.0, 1.05)
    ax.set_title("6. Orbital Coordinate Excursion vs. ROM Limits & Peak EOM Activation", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Max |Eye Coordinate| [deg]")
    ax_a.set_ylabel("Peak EOM Activation [0..1]", color="#d95f02")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.9)
    ax_a.legend(loc="upper right", fontsize=7.6, framealpha=0.9)
    ax.grid(True, alpha=0.28)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.962])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=str, default=SUMMARY_JSON)
    ap.add_argument("--merge", type=str, default="", help="Optional comma-separated partial summary JSONs to merge into --summary")
    args = ap.parse_args()

    if args.merge:
        parts = [p.strip() for p in args.merge.split(",") if p.strip()]
        base = json.load(open(parts[0], encoding="utf-8"))
        for mp in parts[1:]:
            sub = json.load(open(mp, encoding="utf-8"))
            base["total_wall_s"] = round(max(float(base.get("total_wall_s", 0.0)), float(sub.get("total_wall_s", 0.0))), 2)
            for sname, sres in sub.get("results", {}).items():
                if sres:
                    base["results"][sname] = sres
        os.makedirs(os.path.dirname(args.summary), exist_ok=True)
        with open(args.summary, "w", encoding="utf-8") as fh:
            json.dump(base, fh, indent=2)
        summary = base
    else:
        summary = json.load(open(args.summary, encoding="utf-8"))
    os.makedirs(OUT_DIR, exist_ok=True)
    bode_png = os.path.join(OUT_DIR, "eye_5axis_bode_2m_samples.png")
    vol_png = os.path.join(OUT_DIR, "eye_vol3d_2m_tracking.png")

    plot_5axis_eye_bode(summary, bode_png)
    plot_vol3d_eye_tracking(summary, vol_png)
    print(f"Saved plots:\n  {bode_png}\n  {vol_png}")

    if os.path.isdir(ART_DIR):
        for p in (bode_png, vol_png):
            dst = os.path.join(ART_DIR, os.path.basename(p))
            shutil.copy2(p, dst)
            print(f"Copied to artifact dir: {dst}")


if __name__ == "__main__":
    main()
