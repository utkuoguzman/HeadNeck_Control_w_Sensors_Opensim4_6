#!/usr/bin/env python3
"""Generate the updated 20-DOF HYOID-96 Biological Noise Benchmark Panel B SVG.

Reads live verified metrics from:
  - logs/kuo20dof_ensfrf_5seed_summary.json   (5-seed Happee-style complex EnsFRF)
  - logs/kuo20dof_biological_noise_impact.json (B27.1, Voluntary 3D, 2g/3g Sled)
  - logs/kuo20_bugfix_local_verify.json        (Fixed YawMA Bode)

Outputs standalone SVG to results/kuo20dof_hyoid96_biological_noise_benchmark.svg
and optionally to an artifact path via --artifact-out.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import xml.etree.ElementTree as ET

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)

ENS_JSON = os.path.join(_ROOT, "logs", "kuo20dof_ensfrf_5seed_summary.json")
IMP_JSON = os.path.join(_ROOT, "logs", "kuo20dof_biological_noise_impact.json")
FIX_JSON = os.path.join(_ROOT, "logs", "kuo20_bugfix_local_verify.json")
OUT_SVG = os.path.join(_ROOT, "results", "kuo20dof_hyoid96_biological_noise_benchmark.svg")


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def load_panel_b_rows() -> list[dict]:
    with open(ENS_JSON, "r", encoding="utf-8") as f:
        ens = json.load(f)
    with open(IMP_JSON, "r", encoding="utf-8") as f:
        imp = json.load(f)
    with open(FIX_JSON, "r", encoding="utf-8") as f:
        fix = json.load(f)

    imp_rows = {r["metric"]: r for r in imp["rows"]}
    fix_res = fix["results"]

    yaw_nl = float(fix_res["std_YawMA"]["total_score"])
    yaw_ny = float(fix_res["noisy_bode_YawMA"]["total_score"])
    yaw_pct = (yaw_ny - yaw_nl) / yaw_nl * 100.0

    apeo_pct = float(ens["axes"]["APEO"]["ens5_pct_vs_noiseless"])
    latec_pct = float(ens["axes"]["LatEC"]["ens5_pct_vs_noiseless"])

    return [
        {"label": "APEO Pitch (5-Seed)", "pct": apeo_pct},
        {"label": "LatEC Roll (5-Seed)", "pct": latec_pct},
        {"label": "YawMA Yaw Bode", "pct": yaw_pct},
        {"label": "Anti-Buckling", "pct": float(imp_rows["B27.1 Anti-Buckling (%)"]["pct_change"])},
        {"label": "Voluntary Err.", "pct": float(imp_rows["Voluntary Mean SS Err (°)"]["pct_change"])},
        {"label": "2G Sled Flexion", "pct": float(imp_rows["2g Sled u=+1 Peak Flex (°)"]["pct_change"])},
        {"label": "3G Sled Flexion", "pct": float(imp_rows["3g Sled u=+1 Peak Flex (°)"]["pct_change"])},
        {"label": "3G Reflex Flex.", "pct": float(imp_rows["3g Sled u=0 Peak Flex (°)"]["pct_change"])},
        {"label": "3G Muscle Act.", "pct": float(imp_rows["3g Sled u=+1 Splenius"]["pct_change"])},
    ]


def build_panel_b_svg(rows: list[dict], *, inline_poster: bool = False) -> str:
    # Exact visual style matching the poster "Biological Noise Benchmark" card,
    # with x_zero=224 and scale=5.6 px/% so -11.1% and its label have clean clearance from labels at x=112.
    x_label = 112.0
    x_zero = 224.0
    scale = 5.6  # px per percent (-10% -> 168.0, +10% -> 280.0, +20% -> 336.0)

    def x_of(pct: float) -> float:
        return x_zero + pct * scale

    row_top = 19.0
    row_step = 15.0
    bar_h = 9.5
    grid_bot = row_top + len(rows) * row_step - 1.0  # 153.0

    if inline_poster:
        open_tag = '<svg id="bn-bench-svg" viewBox="0 0 380 166" style="width:100%; height:100%; display:block; font-family:\'Segoe UI\', Roboto, Arial, sans-serif;">'
    else:
        open_tag = '<svg id="bn-bench-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 380 166" width="100%" style="display:block; height:auto; background:#ffffff; font-family:\'Segoe UI\', Roboto, Arial, sans-serif;">'

    lines: list[str] = [open_tag]
    if not inline_poster:
        lines.append('  <rect x="0" y="0" width="380" height="166" fill="#ffffff" />')

    lines.append('  <!-- Grid lines -->')
    for pv in (-10, 10, 20):
        xx = x_of(pv)
        lines.append(f'  <line x1="{xx:.1f}" y1="14" x2="{xx:.1f}" y2="{grid_bot:.1f}" stroke="#e2e8f0" stroke-width="0.8" stroke-dasharray="2,2"/>')
    lines.append(f'  <line x1="{x_zero:.1f}" y1="12" x2="{x_zero:.1f}" y2="{grid_bot + 1:.1f}" stroke="#475569" stroke-width="1.2"/>')
    lines.append(f'  <text x="{x_zero:.0f}" y="10" text-anchor="middle" font-size="8.0" font-weight="800" fill="#475569">0% (Noiseless Baseline)</text>')

    for idx, r in enumerate(rows):
        y_bar = row_top + idx * row_step
        y_txt = y_bar + 7.5
        pct = float(r["pct"])
        if pct < 0:
            col = "#059669"
            bx = x_of(pct)
            bw = x_zero - bx
            val_x = bx - 3.5
            anchor = "end"
        else:
            col = "#dc2626" if pct > 12.0 else "#d97706"
            bx = x_zero
            bw = x_of(pct) - x_zero
            val_x = bx + bw + 3.5
            anchor = "start"

        lines.append(f'  <text x="{x_label:.0f}" y="{y_txt:.1f}" text-anchor="end" font-size="8.3" font-weight="700" fill="#334155">{_esc(r["label"])}</text>')
        lines.append(f'  <rect x="{bx:.1f}" y="{y_bar:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}" opacity="0.88"/>')
        lines.append(f'  <text x="{val_x:.1f}" y="{y_txt:.1f}" text-anchor="{anchor}" font-size="8.1" font-weight="800" fill="{col}">{pct:+.1f}%</text>')

    y_tick = grid_bot + 9.0
    for pv, lbl, fw, fc in [
        (-10, "-10%", "600", "#64748b"),
        (0, "0%", "700", "#334155"),
        (10, "+10%", "600", "#64748b"),
        (20, "+20%", "600", "#64748b"),
    ]:
        lines.append(f'  <text x="{x_of(pv):.1f}" y="{y_tick:.1f}" text-anchor="middle" font-size="7.6" font-weight="{fw}" fill="{fc}">{lbl}</text>')

    lines.append('</svg>')
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-out", default=None, help="Optional extra output SVG path")
    args = ap.parse_args()

    rows = load_panel_b_rows()
    svg_text = build_panel_b_svg(rows, inline_poster=False)

    os.makedirs(os.path.dirname(OUT_SVG), exist_ok=True)
    with open(OUT_SVG, "w", encoding="utf-8") as f:
        f.write(svg_text)
    ET.parse(OUT_SVG)
    print(f"[OK] Wrote valid Panel B SVG: {OUT_SVG} ({len(svg_text)} bytes)")

    if args.artifact_out:
        os.makedirs(os.path.dirname(args.artifact_out), exist_ok=True)
        with open(args.artifact_out, "w", encoding="utf-8") as f:
            f.write(svg_text)
        ET.parse(args.artifact_out)
        print(f"[OK] Wrote artifact SVG: {args.artifact_out}")


if __name__ == "__main__":
    main()
