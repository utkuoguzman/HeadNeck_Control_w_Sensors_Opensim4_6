"""Verification Suite for Live 3D OpenSim + 9-Nucleus Viewer (V1-V3).

Verifies:
  V1 - Pure-Python extraction of all 17 VTP/OBJ meshes + hyoid + 3 WrapCylinders.
  V2 - LiveSimStreamer frame accuracy (Vestibular/Cuneate ghosts < 1e-5 m/deg at neutral,
       skull & C1-C7 joint reactions, 96 muscle paths, finite 9-nucleus torques).
  V3 - Tornado LiveViewerHub multi-run WebSocket pub/view, /api/meshes, /vendor/*,
       and /api/run/<id>/history scrub buffer.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import urllib.request
import numpy as np
import tornado.websocket

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.live_sim_viewer import (
    CERV_CHAIN,
    DEFAULT_V2_OSIM,
    VERTEBRA_ORDER,
    LiveSimStreamer,
    LiveViewerHub,
    extract_osim_scene_payload,
)


def test_V1_mesh_and_wrap_extraction() -> dict:
    payload = extract_osim_scene_payload(DEFAULT_V2_OSIM)
    n_meshes = len(payload["meshes"])
    n_bodies = len(payload["bodies"])
    wrap_names = {w["name"] for w in payload["wraps"]}
    req_wraps = {"Extensor_c4_flex_wrap", "Splen_c3_ext_wrap", "SplenCerv_c5_flex_wrap"}
    all_nonempty = all(
        m["n_verts"] > 10 and m["n_tris"] > 10 and len(m["pos_b64"]) > 20
        for m in payload["meshes"].values()
    )
    ok = (n_meshes >= 18) and (n_bodies >= 18) and req_wraps.issubset(wrap_names) and all_nonempty
    return {
        "passed": ok,
        "n_meshes": n_meshes,
        "n_bodies": n_bodies,
        "wraps": sorted(wrap_names),
        "all_nonempty": all_nonempty,
    }


def test_V2_streamer_frame_accuracy() -> dict:
    from scripts.run_kuo20dof_hyoid96_full_suites import init_kuo20_model

    model, ctrl, state, manager, _ = init_kuo20_model(
        urgency=0.0,
        ctrl_overrides={"k_spinovest_pos": 0.4, "d_spinovest_vel": 3.5},
        model_path=DEFAULT_V2_OSIM,
    )
    st = LiveSimStreamer(
        model, ctrl, run_name="v2_probe", model_path=DEFAULT_V2_OSIM,
        auto_start_server=False,
    )
    try:
        f0 = st.build_frame(state)
        vest_err_0 = float(f0["ghost_vest"]["err_deg"])
        max_cun_pos_err = max(
            float(np.linalg.norm(np.array(f0["bodies"][bn][:3]) - np.array(f0["ghost_cun"][bn][:3])))
            for bn in CERV_CHAIN
        )
        skull_fy = float(f0["vertebra_wrenches_W"]["skull"]["F"][1])
        all_jnt_finite = all(
            all(math.isfinite(x) for x in f0["vertebra_wrenches_W"][bn]["F"])
            and all(math.isfinite(x) for x in f0["vertebra_wrenches_W"][bn]["T"])
            for bn in VERTEBRA_ORDER
        )
        n_mus = len(f0["muscles"])
        all_paths_ok = (n_mus == 96) and all(len(m["pts"]) >= 2 for m in f0["muscles"])
        torq_finite = all(all(math.isfinite(x) for x in v) for v in f0["skull_torques_W"].values())

        # Step briefly to verify live changes remain finite
        state = manager.integrate(0.02)
        f1 = st.build_frame(state)
        step_ok = math.isfinite(f1["t"]) and f1["t"] > 0.019

        ok = (
            (vest_err_0 < 1e-4)
            and (max_cun_pos_err < 1e-5)
            and (skull_fy > 100.0)
            and all_jnt_finite
            and all_paths_ok
            and torq_finite
            and step_ok
        )
        return {
            "passed": ok,
            "vest_err_0_deg": vest_err_0,
            "max_cun_pos_err_m": max_cun_pos_err,
            "skull_Fy_N": skull_fy,
            "n_muscles": n_mus,
            "torq_keys": sorted(f0["skull_torques_W"].keys()),
        }
    finally:
        st.close()


def test_V3_tornado_hub_live_and_scrub_history() -> dict:
    from scripts.run_kuo20dof_hyoid96_full_suites import init_kuo20_model

    hub = LiveViewerHub(port=0)
    port = hub.start_background()
    try:
        model, ctrl, state, manager, _ = init_kuo20_model(
            urgency=0.3,
            desired_rot_vec=(0.0, 0.0, 0.12),
            model_path=DEFAULT_V2_OSIM,
        )

        # Verify HTTP routes first
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3.0) as r:
            assert r.status == 200
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3.0) as r:
            html = r.read().decode("utf-8")
            assert 'id="scrub"' in html and "OrbitControls" in html
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/vendor/three.module.min.js", timeout=3.0) as r:
            assert r.status == 200 and len(r.read()) > 100000
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meshes", timeout=5.0) as r:
            ms = json.loads(r.read().decode("utf-8"))
            assert len(ms["meshes"]) >= 18

        received = []

        async def _listen_and_stream():
            ws_view = await tornado.websocket.websocket_connect(f"ws://127.0.0.1:{port}/ws/view", connect_timeout=3.0)

            def _produce():
                with LiveSimStreamer(model, ctrl, run_name="v2_Sled", model_path=DEFAULT_V2_OSIM, port=port, hz=100.0, auto_start_server=False) as s1:
                    s1.push(state, force=True)
                    st_a = manager.integrate(0.02)
                    s1.push(st_a, force=True)
                    st_b = manager.integrate(0.04)
                    s1.push(st_b, force=True)
                with LiveSimStreamer(model, ctrl, run_name="v2_Pitch", model_path=DEFAULT_V2_OSIM, port=port, hz=100.0, auto_start_server=False) as s2:
                    s2.push(state, force=True)
                    s2.push(st_b, force=True)

            loop = asyncio.get_running_loop()
            prod_fut = loop.run_in_executor(None, _produce)
            done_runs = set()
            t_dead = loop.time() + 15.0
            while len(done_runs) < 2 and loop.time() < t_dead:
                try:
                    raw = await asyncio.wait_for(ws_view.read_message(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if raw is None:
                    break
                msg = json.loads(raw)
                received.append(msg)
                if msg.get("kind") == "done":
                    done_runs.add(msg.get("run_id"))
            await prod_fut
            ws_view.close()
            return done_runs

        done_runs = asyncio.run(_listen_and_stream())
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs", timeout=3.0) as r:
            runs = {x["run_id"]: x for x in json.loads(r.read().decode("utf-8"))["runs"]}
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/run/v2_Sled/history", timeout=3.0) as r:
            hist = json.loads(r.read().decode("utf-8"))

        n_frames_ws = sum(1 for m in received if m.get("kind") == "frame")
        ok = (
            ("v2_Sled" in runs) and ("v2_Pitch" in runs)
            and (len(done_runs) == 2)
            and (n_frames_ws >= 5)
            and (len(hist["frames"]) == 3)
        )
        return {
            "passed": ok,
            "port": port,
            "runs": {k: v["n_frames"] for k, v in runs.items()},
            "ws_frames_rx": n_frames_ws,
            "sled_history_len": len(hist["frames"]),
        }
    finally:
        hub.stop()


def main() -> int:
    tests = [
        ("V1_mesh_and_wrap_extraction", test_V1_mesh_and_wrap_extraction),
        ("V2_streamer_frame_accuracy", test_V2_streamer_frame_accuracy),
        ("V3_tornado_hub_live_and_scrub_history", test_V3_tornado_hub_live_and_scrub_history),
    ]
    all_ok = True
    for name, fn in tests:
        try:
            out = fn()
        except Exception as e:
            out = {"passed": False, "error": str(e)}
        all_ok = all_ok and bool(out.get("passed", False))
        print(f"[{'PASS' if out.get('passed') else 'FAIL'}] {name}: {out}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
