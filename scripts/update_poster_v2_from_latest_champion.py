#!/usr/bin/env python3
"""Run the 22 noiseless 20-DOF HYOID-96 poster suites for the latest TRUBA champion
(logs/kuo20_coop_unified_champion.json), regenerate all 6 vector SVGs,
and update docs/open_research_day_2026_poster_v2.html (+ artifact copy).
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "SIMBODY_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

ROOT = Path(r"d:\Akademik\PhD_Thesis\OpenSim\HeadNeck_Control_w_Sensors_Opensim4_6")
SVG_DIR = ROOT / "results" / "poster_v2_svgs"
CHAMP_PATH = ROOT / "logs" / "kuo20_coop_unified_champion.json"
METRICS_OUT = ROOT / "logs" / "kuo20_latest_champion_poster_metrics.json"
POSTER_V2_PATH = ROOT / "docs" / "open_research_day_2026_poster_v2.html"
ART_DIR = Path(r"C:\Users\User\.gemini\antigravity\brain\0d028308-d489-449f-8a7d-2ef5f410f3ae")
ART_SCRATCH = ART_DIR / "scratch"

for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "util"), str(ROOT / "unit_tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["axes.unicode_minus"] = False

import scripts.generate_standard_plot as gsp
import scripts.plot_kuo20dof_standard_4panel as p20
import scripts.run_kuo20dof_hyoid96_full_suites as s20


def _to_pairs(params: Dict[str, Any]) -> list[tuple[str, str]]:
    pairs = []
    for k, v in params.items():
        if isinstance(v, bool):
            pairs.append((k, "true" if v else "false"))
        elif isinstance(v, int):
            pairs.append((k, str(v)))
        else:
            pairs.append((k, f"{float(v):.15g}"))
    return pairs


def _worker(job: Dict[str, Any]) -> Dict[str, Any]:
    kind = job["kind"]
    params = job["params"]
    if kind in ("APEO", "LatEC", "YawMA"):
        res = p20.run_axis_for_standard_4panel((kind, _to_pairs(params)))
        return {"kind": kind, "res": res}
    if kind == "voluntary":
        res = s20.run_voluntary_worker({"ctrl_overrides": params})
        return {"kind": "voluntary", "res": res}
    if kind.startswith("shift_"):
        sp = dict(job["spec"])
        sp["ctrl_overrides"] = params
        res = s20.run_shift_worker(sp)
        return {"kind": kind, "res": res}
    if kind.startswith("sled_"):
        res = s20.run_sled_worker(
            {"g_level": job["g_level"], "urgency": job["urgency"], "ctrl_overrides": params}
        )
        return {"kind": kind, "res": res}
    raise ValueError(f"Unknown kind: {kind}")


def save_bode_svgs(bode_results: Dict[str, Dict[str, Any]]) -> None:
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    orig_art = gsp.ART_DIR
    orig_copy = shutil.copyfile
    orig_suptitle = Figure.suptitle
    try:
        gsp.ART_DIR = str(SVG_DIR)
        shutil.copyfile = lambda src, dst, *a, **kw: dst
        Figure.suptitle = lambda self, *a, **kw: None
        for mode in ("APEO", "LatEC", "YawMA"):
            gsp.render_standard_4panel(bode_results[mode], f"bode_{mode}.svg")
            svg_p = SVG_DIR / f"bode_{mode}.svg"
            txt = svg_p.read_text(encoding="utf-8").replace("\u2014", "-").replace("\u2013", "-")
            svg_p.write_text(txt, encoding="utf-8")
            print(f"[OK] Saved {svg_p}", flush=True)
    finally:
        gsp.ART_DIR = orig_art
        shutil.copyfile = orig_copy
        Figure.suptitle = orig_suptitle


def save_voluntary_strip_svg(vol_res: Dict[str, Any]) -> None:
    tr = vol_res["trace"]
    t = np.array(tr["t"])
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 3.15), constrained_layout=True)
    axis_meta = [
        ("Pitch (Z-Axis)", "pitch", "ref_pitch", "#0f766e"),
        ("Roll (X-Axis)", "roll", "ref_roll", "#2563eb"),
        ("Yaw (Y-Axis)", "yaw", "ref_yaw", "#9333ea"),
    ]
    bnds = [ph["t_start"] for ph in s20.VOL_PHASES[1:]]
    for col, (title, ak, rk, color) in enumerate(axis_meta):
        ax = axes[col]
        ax.plot(t, tr[rk], "--", color="#64748b", lw=1.4, label="SE(3) 3rd-Order Ref")
        ax.plot(t, tr[ak], "-", color=color, lw=2.0, label="Actual Skull (deg)")
        for b in bnds:
            ax.axvline(b, color="#cbd5e1", lw=0.7, ls=":")
        ax.set_title(f"{title} - Attitude Tracking", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Angle [deg]")
        ax.set_xlabel("Time [s]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right")
    out = SVG_DIR / "poster_voluntary_3d.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}", flush=True)


def save_sled_2x2_svg(sled_results: List[Dict[str, Any]]) -> None:
    by_gu = {(round(r["g_level"], 1), round(r["urgency"], 2)): r for r in sled_results}
    cmap_u = {
        -1.00: ("#dc2626", "-", "u = -1.00 (Passive)"),
        -0.50: ("#ea580c", "--", "u = -0.50 (Low Alert)"),
        -0.25: ("#d97706", "-.", "u = -0.25 (Relaxed)"),
        0.00: ("#0f766e", "-", "u =  0.00 (Reflex Only)"),
        0.20: ("#0284c7", "--", "u = +0.20 (Pre-Brace)"),
        0.50: ("#2563eb", "-.", "u = +0.50 (Mod. Brace)"),
        1.00: ("#4338ca", "-", "u = +1.00 (Max Brace)"),
    }
    corridors = {
        2.0: (33.0, 40.0, "NBDL 2G corridor (33-40°)"),
        3.0: (40.0, 47.0, "NBDL 3G corridor (40-47°)"),
    }
    splen_tgts = {
        2.0: (0.50, "Zheng 2021 2G peak (~0.50)"),
        3.0: (0.60, "Zheng 2021 3G peak (~0.60)"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), constrained_layout=True)

    for row, g in enumerate(s20.SLED_GS):
        ax = axes[row, 0]
        c_lo, c_hi, c_lbl = corridors[g]
        ax.axhspan(c_lo, c_hi, color="#f59e0b", alpha=0.16, label=c_lbl)
        ax.axhline(c_lo, color="#d97706", ls="--", lw=1.0, alpha=0.85)
        ax.axhline(c_hi, color="#d97706", ls="--", lw=1.0, alpha=0.85)

        ax_g = ax.twinx()
        ref_tr = by_gu[(g, 0.00)]["trace"]
        ax_g.fill_between(ref_tr["t_ms"], 0.0, ref_tr["sled_g"], color="#cbd5e1", alpha=0.32)
        ax_g.set_ylim(0, g * 1.4)
        ax_g.set_ylabel("Sled [g]", color="#64748b", fontsize=8.0)

        for u in s20.SLED_URGENCIES:
            tr = by_gu[(g, round(u, 2))]["trace"]
            clr, ls, lbl = cmap_u[round(u, 2)]
            ax.plot(tr["t_ms"], tr["flex_deg"], color=clr, ls=ls, lw=1.7, label=lbl if row == 0 else None)
        ax.set_xlim(-20.0, 350.0)
        ax.set_title(f"{int(g)}G Frontal Sled - Head Flexion vs Urgency", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Time wrt Impact Onset [ms]", fontsize=8.5)
        ax.set_ylabel("Head Flexion [deg]", fontsize=8.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.2, loc="upper left" if row == 1 else "lower right")

        ax_m = axes[row, 1]
        s_tgt, s_lbl = splen_tgts[g]
        ax_m.axhline(s_tgt, color="#dc2626", ls="--", lw=1.4, alpha=0.9, label=s_lbl)
        for u in (-1.00, 0.00, 0.20, 0.50, 1.00):
            tr = by_gu[(g, round(u, 2))]["trace"]
            clr, ls, lbl = cmap_u[round(u, 2)]
            ax_m.plot(tr["t_ms"], tr["splen_act"], color=clr, ls=ls, lw=1.7, label=lbl if row == 1 else None)
        ax_m.set_xlim(-20.0, 350.0)
        ax_m.set_ylim(0, 1.05)
        ax_m.set_title(f"{int(g)}G Extensor Muscle Activation (Splenius)", fontsize=9.8, fontweight="bold")
        ax_m.set_xlabel("Time wrt Impact Onset [ms]", fontsize=8.5)
        ax_m.set_ylabel("Mean Activation [0..1]", fontsize=8.5)
        ax_m.grid(alpha=0.25)
        ax_m.legend(fontsize=6.2, loc="upper left")

    out = SVG_DIR / "poster_sled_2x2.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}", flush=True)


def save_shift_2x2_svg(shift_results: List[Dict[str, Any]]) -> None:
    by_id = {r["spec"]["id"]: r for r in shift_results}
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 5.8), constrained_layout=True)

    ax = axes[0, 0]
    for idx, (cid, c_act, c_ref, lbl) in enumerate([
        ("AP_Protraction_+2.0cm", "#0f766e", "#14b8a6", "+2.0 cm Protraction"),
        ("AP_Retraction_-1.5cm", "#b91c1c", "#f87171", "-1.5 cm Retraction"),
    ]):
        tr = by_id[cid]["trace"]
        ax.plot(tr["t"], tr["ap_cm"], "-", color=c_act, lw=2.0, label=f"{lbl} (True)")
        ax.plot(tr["t"], tr["ref_ap_cm"], "--", color=c_ref, lw=1.3, label=f"{lbl} (Ref)")
        ax.plot(tr["t"], tr["cun_ap_cm"], ":", color="#334155", lw=1.2, label="Spindle Est. (Cuneate)" if idx == 0 else None)
    ax.axvline(0.15, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("A. Sagittal C1 AP Protraction & Retraction", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("C1 AP Shift [cm]", fontsize=8.5)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper right")

    ax = axes[0, 1]
    for idx, (cid, c_act, c_ref, lbl) in enumerate([
        ("Lat_Right_+0.6cm", "#1d4ed8", "#60a5fa", "+0.6 cm Right Glide"),
        ("Lat_Left_-0.6cm", "#7e22ce", "#c084fc", "-0.6 cm Left Glide"),
    ]):
        tr = by_id[cid]["trace"]
        ax.plot(tr["t"], tr["lat_cm"], "-", color=c_act, lw=2.0, label=f"{lbl} (True)")
        ax.plot(tr["t"], tr["ref_lat_cm"], "--", color=c_ref, lw=1.3, label=f"{lbl} (Ref)")
        ax.plot(tr["t"], tr["cun_lat_cm"], ":", color="#334155", lw=1.2, label="Spindle Est. (Cuneate)" if idx == 0 else None)
    ax.axvline(0.15, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("B. Coronal C1 Left & Right Lateral Glide", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("C1 Lateral Shift [cm]", fontsize=8.5)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper right")

    ax = axes[1, 0]
    tr_p = by_id["AP_Protraction_+2.0cm"]["trace"]
    tr_r = by_id["AP_Retraction_-1.5cm"]["trace"]
    tr_l = by_id["Lat_Right_+0.6cm"]["trace"]
    ax.plot(tr_p["t"], tr_p["p_up"], "-", color="#0f766e", lw=1.8, label="Protraction C0-C1 Pitch")
    ax.plot(tr_p["t"], tr_p["p_low"], "--", color="#0f766e", lw=1.6, label="Protraction C2-T1 Pitch")
    ax.plot(tr_r["t"], tr_r["p_up"], "-", color="#b91c1c", lw=1.8, label="Retraction C0-C1 Pitch")
    ax.plot(tr_r["t"], tr_r["p_low"], "--", color="#b91c1c", lw=1.6, label="Retraction C2-T1 Pitch")
    ax.plot(tr_l["t"], tr_l["r_low"], "-", color="#1d4ed8", lw=1.5, label="Right Glide C2-T1 Roll")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_title("C. Anti-Phase Cervical S-Curve Joint Sharing", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Joint Angle [deg]", fontsize=8.5)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, ncol=2, loc="lower left")

    ax = axes[1, 1]
    ax.plot(tr_p["t"], tr_p["pitch"], "-", color="#0f766e", lw=1.8, label="Protraction Skull Pitch")
    ax.plot(tr_r["t"], tr_r["pitch"], "-", color="#b91c1c", lw=1.8, label="Retraction Skull Pitch")
    ax.plot(tr_l["t"], tr_l["roll"], "-", color="#1d4ed8", lw=1.8, label="Right Glide Skull Roll")
    ax.plot(tr_l["t"], tr_l["yaw"], ":", color="#64748b", lw=1.5, label="Right Glide Skull Yaw")
    ax.axhspan(-1.5, 1.5, color="#10b981", alpha=0.10, label="±1.5° Levelness Band")
    ax.set_title("D. Skull Attitude Levelness During C1 Shift", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Skull Attitude [deg]", fontsize=8.5)
    ax.set_xlabel("Time [s]", fontsize=8.5)
    ax.set_ylim(-2.5, 2.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.0, loc="upper right")

    out = SVG_DIR / "poster_c1_shift_2x2.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}", flush=True)


def _b64_svg(path: Path) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _replace_img_b64_by_alt(html_txt: str, alt_text: str, new_b64: str) -> str:
    pat = re.compile(
        r'(<img\b[^>]*\bsrc=")data:image/svg\+xml;base64,[^"]+("[^>]*\balt="' + re.escape(alt_text) + r'")',
        re.DOTALL,
    )
    new_txt, n = pat.subn(r"\g<1>" + new_b64 + r"\g<2>", html_txt, count=1)
    if n != 1:
        raise ValueError(f"Failed to replace image with alt={alt_text!r} (matches={n})")
    return new_txt


def _build_voluntary_tbody(phase_summaries: List[Dict[str, Any]]) -> str:
    nice_names = {
        0: "Quiet Neutral",
        1: "Pitch Extension",
        2: "Pitch Flexion",
        3: "Pitch Return",
        4: "Roll Right",
        5: "Roll Left",
        6: "Roll Return",
        7: "Yaw Left",
        8: "Yaw Right",
        9: "Yaw Return",
    }
    rows = []
    for p in phase_summaries:
        pid = int(p["id"])
        lbl = nice_names.get(pid, p["name"])
        tgt = f"{float(p['target_deg']):+.0f}°"
        ss = f"{float(p['ss_deg']):+.2f}°"
        err = f"{float(p['ss_err_deg']):.2f}°"
        ovs = f"{float(p['ovs_deg']):.2f}°"
        t95 = "-" if p.get("t95_s") is None else f"{float(p['t95_s']):.2f} s"
        vel = f"{float(p['peak_vel_dps']):.0f} °/s"
        xt = f"{float(p['max_xtalk_deg']):.2f}°"
        act = f"{float(p['max_act']):.2f}"
        rows.append(
            f'                    <tr><td style="text-align:left; font-weight:700; white-space:nowrap;">{lbl}</td>'
            f'<td>{tgt}</td><td>{ss}</td><td>{err}</td><td>{ovs}</td>'
            f'<td>{t95}</td><td>{vel}</td><td>{xt}</td><td>{act}</td></tr>'
        )
    return "\n".join(rows)


def update_poster_v2(bode_res: Dict[str, Dict[str, Any]], vol_res: Dict[str, Any]) -> None:
    txt = POSTER_V2_PATH.read_text(encoding="utf-8")

    # 1. Replace the 3 strip SVGs by alt attribute
    txt = _replace_img_b64_by_alt(txt, "2G and 3G Frontal Sled Head Flexion and Muscle Activation 2x2", _b64_svg(SVG_DIR / "poster_sled_2x2.svg"))
    txt = _replace_img_b64_by_alt(txt, "Coordinate-Free Voluntary 3D Attitude Tracking", _b64_svg(SVG_DIR / "poster_voluntary_3d.svg"))
    txt = _replace_img_b64_by_alt(txt, "Nullspace C1 Shift Command 2x2", _b64_svg(SVG_DIR / "poster_c1_shift_2x2.svg"))

    # 2. Replace Voluntary 10-row <tbody>
    tbody_pat = re.compile(
        r'(<th>Peak Activation</th>\s*</tr>\s*</thead>\s*<tbody>\s*).*?(\s*</tbody>)',
        re.DOTALL,
    )
    m_tb = tbody_pat.search(txt)
    if not m_tb:
        raise ValueError("Voluntary table <tbody> not found in poster_v2")
    new_tbody = _build_voluntary_tbody(vol_res["phase_summaries"])
    txt = txt[:m_tb.start()] + m_tb.group(1) + new_tbody + m_tb.group(2) + txt[m_tb.end():]

    # 3. Replace POSTER_BODE_DATA fields & SVGs inside <script>
    m_js = re.search(r'(const POSTER_BODE_DATA = )(\{.*?\})(;\s*\n\s*function renderKaTeX)', txt, re.DOTALL)
    if not m_js:
        raise ValueError("POSTER_BODE_DATA block not found in poster_v2")
    bode_data = json.loads(m_js.group(2))
    for mode in ("APEO", "LatEC", "YawMA"):
        r = bode_res[mode]
        d = bode_data[mode]
        d["bode_score"] = round(float(r["classic_bode_score"]), 2)
        d["total_score"] = round(float(r["total_score"]), 2)
        d["gain_loss"] = round(float(r["gain_loss_pts"]), 2)
        d["phase_loss"] = round(float(r["phase_loss_pts"]), 2)
        d["corr_vel"] = round(float(r["corr_vel"]), 4)
        fr = r["freq_results"]
        f_keys = sorted(fr.keys(), key=lambda fk: float(fk))
        d["freqs"] = [round(float(fr[fk]["freq_hz"]), 4) for fk in f_keys]
        d["sim_gain"] = [round(float(fr[fk]["sim_gain"]), 3) for fk in f_keys]
        d["tgt_gain"] = [round(float(fr[fk]["target_gain"]), 3) for fk in f_keys]
        d["sim_phase"] = [round(float(fr[fk]["sim_phase"]), 1) for fk in f_keys]
        d["tgt_phase"] = [round(float(fr[fk]["target_phase"]), 1) for fk in f_keys]
        d["angle_img"] = _b64_svg(SVG_DIR / f"bode_{mode}.svg")

    new_json_str = json.dumps(bode_data, indent=2)
    txt = txt[:m_js.start()] + m_js.group(1) + new_json_str + m_js.group(3) + txt[m_js.end():]

    POSTER_V2_PATH.write_text(txt, encoding="utf-8")
    ART_DIR.mkdir(parents=True, exist_ok=True)
    (ART_DIR / "open_research_day_2026_poster_v2.html").write_text(txt, encoding="utf-8")
    print(f"[OK] Updated {POSTER_V2_PATH} and artifact copy.", flush=True)


def main() -> None:
    t0 = time.time()
    champ = json.loads(CHAMP_PATH.read_text(encoding="utf-8"))
    base_params = {k: float(v) for k, v in champ["params"].items()}
    p_clean = {
        **base_params,
        "enable_sensor_noise": False,
        "enable_motor_noise": False,
        "noise_scale": 1.0,
        "noise_seed": 42,
    }

    jobs: List[Dict[str, Any]] = []
    for md in ("APEO", "LatEC", "YawMA"):
        jobs.append({"kind": md, "params": p_clean})
    jobs.append({"kind": "voluntary", "params": p_clean})
    for sp in s20.SHIFT_CASES:
        jobs.append({"kind": f"shift_{sp['id']}", "spec": sp, "params": p_clean})
    for g in s20.SLED_GS:
        for u in s20.SLED_URGENCIES:
            utag = f"sled_{int(g)}g_u{round(u,2):+.2f}".replace("+", "p").replace("-", "m").replace(".", "")
            jobs.append({"kind": utag, "g_level": float(g), "urgency": float(u), "params": p_clean})

    n_workers = min(12, max(8, (os.cpu_count() or 8) - 2))
    print(f"[INFO] Running {len(jobs)} noiseless 20-DOF HYOID-96 simulations for gen={champ.get('gen')} ({champ.get('synced_at')}) on {n_workers} workers...", flush=True)

    out_map: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_worker, j) for j in jobs]
        for fut in as_completed(futs):
            item = fut.result()
            kind = item["kind"]
            raw = item["res"]
            out_map[kind] = raw
            if raw.get("aborted", False):
                raise RuntimeError(f"Simulation aborted for {kind}: {raw.get('abort_reason', '')}")
            if kind in ("APEO", "LatEC", "YawMA"):
                print(f"  [{kind:18s}] total={raw['total_score']:.2f} classic={raw['classic_bode_score']:.2f} corr_vel={raw['corr_vel']:.4f}", flush=True)
            else:
                print(f"  [{kind:18s}] ok", flush=True)

    bode_res = {md: out_map[md] for md in ("APEO", "LatEC", "YawMA")}
    vol_res = out_map["voluntary"]
    shift_res = [out_map[f"shift_{sp['id']}"] for sp in s20.SHIFT_CASES]
    sled_res = [v for k, v in out_map.items() if k.startswith("sled_")]

    save_bode_svgs(bode_res)
    save_voluntary_strip_svg(vol_res)
    save_sled_2x2_svg(sled_res)
    save_shift_2x2_svg(shift_res)

    ART_SCRATCH.mkdir(parents=True, exist_ok=True)
    for fn in ("bode_APEO.svg", "bode_LatEC.svg", "bode_YawMA.svg", "poster_voluntary_3d.svg", "poster_sled_2x2.svg", "poster_c1_shift_2x2.svg"):
        shutil.copyfile(SVG_DIR / fn, ART_SCRATCH / fn)

    summary_payload = {
        "champion_gen": champ.get("gen"),
        "champion_synced_at": champ.get("synced_at"),
        "bode": {
            md: {
                "total_score": bode_res[md]["total_score"],
                "classic_bode_score": bode_res[md]["classic_bode_score"],
                "corr_vel": bode_res[md]["corr_vel"],
                "aborted": bode_res[md]["aborted"],
            }
            for md in ("APEO", "LatEC", "YawMA")
        },
        "voluntary": {
            "aborted": vol_res["aborted"],
            "phase_summaries": vol_res["phase_summaries"],
        },
        "shift": [r["summary"] for r in shift_res],
        "sled": [r["summary"] for r in sled_res],
        "wall_s": round(time.time() - t0, 2),
    }
    METRICS_OUT.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    update_poster_v2(bode_res, vol_res)
    print(f"[DONE] All {len(jobs)} sims, 6 vector SVGs, and poster_v2 updated in {time.time() - t0:.1f} s!", flush=True)


if __name__ == "__main__":
    main()
