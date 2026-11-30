#!/usr/bin/env python3
"""Update docs/open_research_day_2026_poster_v2.html & docs/ORD2026_Poster_90x110cm.pdf
from TRUBA 5-seed suite metrics (logs/kuo20_poster_5seed_metrics.json) and vector SVGs
(results/poster_svgs/*.svg). Also updates results/kuo20dof_hyoid96_biological_noise_benchmark.svg.
"""
from __future__ import annotations

import argparse
import base64
import html as html_lib
import json
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT = _SCRIPT_DIR.parent

DEFAULT_METRICS = _ROOT / "logs" / "kuo20_poster_5seed_metrics.json"
DEFAULT_SVG_DIR = _ROOT / "results" / "poster_svgs"
DEFAULT_POSTER = _ROOT / "docs" / "open_research_day_2026_poster_v2.html"
DEFAULT_OUT_BN_SVG = _ROOT / "results" / "kuo20dof_hyoid96_biological_noise_benchmark.svg"
DEFAULT_OUT_PDF = _ROOT / "docs" / "ORD2026_Poster_90x110cm.pdf"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

PHASE_LABELS: Dict[str, str] = {
    "0_Quiet_Neutral": "Quiet Neutral",
    "1_Pitch_Ext_+50": "Pitch Extension",
    "2_Pitch_Flex_-45": "Pitch Flexion",
    "3_Pitch_Return_0": "Pitch Return",
    "4_Roll_Right_+35": "Roll Right",
    "5_Roll_Left_-35": "Roll Left",
    "6_Roll_Return_0": "Roll Return",
    "7_Yaw_Left_+50": "Yaw Left",
    "8_Yaw_Right_-50": "Yaw Right",
    "9_Yaw_Return_0": "Yaw Return",
}


FULL_NOISE_LABELS: Dict[str, str] = {
    "APEO Pitch (5-Seed)": "APEO Pitch Bode (5-Seed)",
    "LatEC Roll (5-Seed)": "LatEC Roll Bode (5-Seed)",
    "YawMA Yaw (5-Seed)": "YawMA Yaw Bode (5-Seed)",
    "Anti-Buckling (5S)": "Spine Anti-Buckling (5-Seed)",
    "Voluntary Err. (5S)": "Voluntary Tracking Error (5-Seed)",
    "2G Sled Flexion (5S)": "2G Braced Sled Flexion (5-Seed)",
    "3G Sled Flexion (5S)": "3G Braced Sled Flexion (5-Seed)",
    "3G Reflex Flex. (5S)": "3G Reflex Sled Flexion (5-Seed)",
    "3G Muscle Act. (5S)": "3G Muscle Activation (5-Seed)",
}


def _svg_data_uri(svg_path: Path) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg_path.read_bytes()).decode("ascii")


def build_panel_b_svg_dynamic(rows: List[Dict[str, float]], *, inline_poster: bool = False) -> str:
    """Build crisp 9-bar horizontal % change SVG with dynamic scaling inside viewBox 410x166."""
    x_label = 142.0
    x_left_bar = 182.0
    x_right_bar = 372.0
    span_px = x_right_bar - x_left_bar  # 190 px

    pcts = [float(r["pct"]) for r in rows]
    min_neg = min(0.0, min(pcts))
    max_pos = max(0.0, max(pcts))

    # Pick clean symmetric/padded percent bounds in steps of 5%
    pad_neg = max(10.0, math.ceil(abs(min_neg) / 5.0) * 5.0)
    pad_pos = max(10.0, math.ceil(max_pos / 5.0) * 5.0)
    # Give small headroom if max value sits right on boundary
    if abs(min_neg) > pad_neg - 1.5:
        pad_neg += 5.0
    if max_pos > pad_pos - 1.5:
        pad_pos += 5.0

    scale = span_px / (pad_neg + pad_pos)
    x_zero = x_left_bar + pad_neg * scale

    def x_of(pct: float) -> float:
        return x_zero + pct * scale

    row_top = 19.0
    row_step = 15.0
    bar_h = 9.5
    grid_bot = row_top + len(rows) * row_step - 1.0  # 153.0 for 9 rows

    if inline_poster:
        open_tag = '<svg id="bn-bench-svg" viewBox="0 0 410 166" style="width:100%; height:100%; display:block; font-family:\'Segoe UI\', Roboto, Arial, sans-serif;">'
    else:
        open_tag = '<svg id="bn-bench-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 410 166" width="100%" style="display:block; height:auto; background:#ffffff; font-family:\'Segoe UI\', Roboto, Arial, sans-serif;">'

    lines: List[str] = [open_tag]
    if not inline_poster:
        lines.append('  <rect x="0" y="0" width="410" height="166" fill="#ffffff" />')

    # Choose clean grid step (5 or 10%)
    total_span = pad_neg + pad_pos
    tick_step = 5 if total_span <= 30.0 else (10 if total_span <= 70.0 else 20)
    ticks = sorted({
        0,
        *[int(-k) for k in range(tick_step, int(pad_neg) + 1, tick_step)],
        *[int(k) for k in range(tick_step, int(pad_pos) + 1, tick_step)],
    })

    lines.append('  <!-- Grid lines -->')
    for pv in ticks:
        if pv == 0:
            continue
        xx = x_of(float(pv))
        lines.append(
            f'  <line x1="{xx:.1f}" y1="14" x2="{xx:.1f}" y2="{grid_bot:.1f}" '
            f'stroke="#e2e8f0" stroke-width="0.8" stroke-dasharray="2,2"/>'
        )
    lines.append(f'  <line x1="{x_zero:.1f}" y1="12" x2="{x_zero:.1f}" y2="{grid_bot + 1:.1f}" stroke="#475569" stroke-width="1.2"/>')
    lines.append(f'  <text x="{x_zero:.1f}" y="10" text-anchor="middle" font-size="8.0" font-weight="800" fill="#475569">0% (Noiseless Baseline)</text>')

    for idx, r in enumerate(rows):
        y_bar = row_top + idx * row_step
        y_txt = y_bar + 7.5
        pct = float(r["pct"])
        if pct < 0:
            col = "#059669"
            bx = x_of(pct)
            bw = max(1.2, x_zero - bx)
            val_x = bx - 3.5
            anchor = "end"
        else:
            col = "#dc2626" if pct > 12.0 else "#d97706"
            bx = x_zero
            bw = max(1.2, x_of(pct) - x_zero)
            val_x = bx + bw + 3.5
            anchor = "start"

        raw_lbl = str(r["label"])
        lbl = html_lib.escape(FULL_NOISE_LABELS.get(raw_lbl, raw_lbl), quote=True)
        lines.append(f'  <text x="{x_label:.0f}" y="{y_txt:.1f}" text-anchor="end" font-size="8.0" font-weight="700" fill="#334155">{lbl}</text>')
        lines.append(f'  <rect x="{bx:.1f}" y="{y_bar:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}" opacity="0.88"/>')
        lines.append(f'  <text x="{val_x:.1f}" y="{y_txt:.1f}" text-anchor="{anchor}" font-size="8.0" font-weight="800" fill="{col}">{pct:+.1f}%</text>')

    y_tick = grid_bot + 9.0
    for pv in ticks:
        lbl = "0%" if pv == 0 else f"{pv:+d}%"
        fw = "700" if pv == 0 else "600"
        fc = "#334155" if pv == 0 else "#64748b"
        lines.append(f'  <text x="{x_of(float(pv)):.1f}" y="{y_tick:.1f}" text-anchor="middle" font-size="7.6" font-weight="{fw}" fill="{fc}">{lbl}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def update_poster_html(poster_path: Path, metrics: Dict, svg_dir: Path, bn_svg_out: Path) -> None:
    html_text = poster_path.read_text(encoding="utf-8")

    # 1. Update POSTER_BODE_DATA completely (both numeric fields and angle_img SVG URIs)
    bode_data = {}
    for mode in ("APEO", "LatEC", "YawMA"):
        entry = dict(metrics["bode"][mode])
        entry.pop("freq_results", None)
        entry.pop("aborted", None)
        entry["angle_img"] = _svg_data_uri(svg_dir / f"bode_{mode}.svg")
        bode_data[mode] = entry

    pat_bode = re.compile(r"const POSTER_BODE_DATA = \{.*?\};", re.DOTALL)
    assert pat_bode.search(html_text), "POSTER_BODE_DATA block not found in poster HTML"
    new_bode_js = "const POSTER_BODE_DATA = " + json.dumps(bode_data, indent=2) + ";"
    html_text = pat_bode.sub(lambda _m: new_bode_js, html_text, count=1)

    # 2. Update Voluntary 3D, 2G/3G Sled 2x2, and C1 Shift 2x2 SVG images
    img_targets = [
        ("poster_voluntary_3d.svg", "Coordinate-Free Voluntary 3D Attitude Tracking"),
        ("poster_sled_2x2.svg", "2G and 3G Frontal Sled Head Flexion and Muscle Activation 2x2"),
        ("poster_c1_shift_2x2.svg", "Nullspace C1 Shift Command 2x2"),
    ]
    for svg_name, alt_txt in img_targets:
        uri = _svg_data_uri(svg_dir / svg_name)
        pat_img = re.compile(
            r'(<img\s+src=")data:image/[^"]+("\s+alt="' + re.escape(alt_txt) + r'")',
            re.DOTALL,
        )
        assert pat_img.search(html_text), f"<img> tag not found for alt={alt_txt}"
        html_text = pat_img.sub(lambda m, u=uri: m.group(1) + u + m.group(2), html_text, count=1)

    # 3. Update 9-column unabbreviated Voluntary 3D table body
    rows_html = []
    for r in metrics["voluntary"]["phase_summaries"]:
        lbl = PHASE_LABELS.get(r["name"], r["name"].replace("_", " "))
        t95 = f"{r['t95_s']:.2f} s" if r["t95_s"] is not None else "-"
        rows_html.append(
            "                    <tr>"
            f'<td style="text-align:left; font-weight:700; white-space:nowrap;">{lbl}</td>'
            f'<td>{r["target_deg"]:+.0f}°</td>'
            f'<td>{r["ss_deg"]:+.2f}°</td>'
            f'<td>{r["ss_err_deg"]:.2f}°</td>'
            f'<td>{r["ovs_deg"]:.2f}°</td>'
            f'<td>{t95}</td>'
            f'<td>{r["peak_vel_dps"]:.0f} °/s</td>'
            f'<td>{r["max_xtalk_deg"]:.2f}°</td>'
            f'<td>{r["max_act"]:.2f}</td>'
            "</tr>"
        )
    pat_tbody = re.compile(r"<tbody>\s*<tr><td[^>]*>Quiet Neutral.*?</tbody>", re.DOTALL)
    assert pat_tbody.search(html_text), "Voluntary 3D <tbody> not found in poster HTML"
    html_text = pat_tbody.sub("<tbody>\n" + "\n".join(rows_html) + "\n                  </tbody>", html_text, count=1)

    # 4. Update 5-seed 9-bar Biological Noise Benchmark SVG (inline in poster + standalone file)
    noise_rows = metrics["noise_9bar"]
    inline_bn_svg = build_panel_b_svg_dynamic(noise_rows, inline_poster=True)
    standalone_bn_svg = build_panel_b_svg_dynamic(noise_rows, inline_poster=False)

    bn_svg_out.parent.mkdir(parents=True, exist_ok=True)
    bn_svg_out.write_text(standalone_bn_svg, encoding="utf-8")
    ET.parse(str(bn_svg_out))

    pat_bn_title = re.compile(
        r'<h2 class="sec-title" style="font-size:14\.5px;">Biological Noise Benchmark(?:\s*\(5-Seed\))?</h2>'
    )
    assert pat_bn_title.search(html_text), 'Biological Noise Benchmark <h2> not found in poster HTML'
    html_text = pat_bn_title.sub(
        '<h2 class="sec-title" style="font-size:14.5px;">Biological Noise Benchmark (5-Seed)</h2>',
        html_text,
        count=1,
    )

    pat_bn = re.compile(r'<svg id="bn-bench-svg".*?</svg>', re.DOTALL)
    assert pat_bn.search(html_text), '<svg id="bn-bench-svg"> not found in poster HTML'
    html_text = pat_bn.sub(lambda _m: inline_bn_svg, html_text, count=1)

    poster_path.write_text(html_text, encoding="utf-8")
    print(f"[OK] Updated {poster_path} ({poster_path.stat().st_size} bytes) and {bn_svg_out}", flush=True)


def export_pdf(poster_path: Path, pdf_out: Path) -> None:
    if not EDGE_EXE.exists():
        raise FileNotFoundError(f"Microsoft Edge not found at {EDGE_EXE}")
    prof_dir = _ROOT / "logs" / ".edge_poster_profile"
    prof_dir.mkdir(parents=True, exist_ok=True)
    html_url = poster_path.resolve().as_uri()
    cmd = [
        str(EDGE_EXE),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--user-data-dir={prof_dir}",
        "--virtual-time-budget=8000",
        f"--print-to-pdf={pdf_out.resolve()}",
        html_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_out.exists():
        raise RuntimeError(f"Edge PDF export failed (rc={res.returncode}): {res.stderr}")
    print(f"[OK] Exported PDF: {pdf_out} ({pdf_out.stat().st_size} bytes)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Update poster_v2 HTML & PDF from TRUBA 5-seed metrics & SVGs")
    ap.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS)
    ap.add_argument("--svg-dir", type=Path, default=DEFAULT_SVG_DIR)
    ap.add_argument("--poster-html", type=Path, default=DEFAULT_POSTER)
    ap.add_argument("--bn-svg-out", type=Path, default=DEFAULT_OUT_BN_SVG)
    ap.add_argument("--pdf-out", type=Path, default=DEFAULT_OUT_PDF)
    ap.add_argument("--skip-pdf", action="store_true")
    args = ap.parse_args()

    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    update_poster_html(args.poster_html, metrics, args.svg_dir, args.bn_svg_out)
    if not args.skip_pdf:
        export_pdf(args.poster_html, args.pdf_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
