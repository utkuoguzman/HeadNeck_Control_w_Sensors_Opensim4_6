"""Real-time local 3D OpenSim + 9-Nucleus WebSocket / Three.js live visualizer.

Provides:
  1. Pure-Python `.osim` + ASCII `.vtp` / `.obj` mesh + WrapCylinder extractor
     (no VTK/trimesh dependency).
  2. `LiveSimStreamer`: low-overhead (~30 Hz throttled, non-blocking WS queue)
     hook for any local OpenSim `manager.integrate` loop.
  3. `LiveViewerHub`: Tornado HTTP + WebSocket hub (`ws://127.0.0.1:8765`)
     serving `live_sim_viewer.html`, multi-run tabs, and ring-buffer history for
     Rerun/Viser-style live-tailing & backward time scrubbing.
  4. Built-in `--demo` runner (`v2_sled_3g`, `v2_voluntary`, `v2_apeo`, `v2_gvs`).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
from concurrent.futures import Future
import json
import math
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tornado.ioloop
import tornado.web
import tornado.websocket

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_V2_OSIM = os.path.join(_REPO_ROOT, "osim_files", "HYOID_HeadNeckNeural_Model_Kuo20DOF_v2.osim")
GEOM_DIRS = (
    os.path.join(_REPO_ROOT, "osim_files", "Geometry"),
    os.path.join(_REPO_ROOT, "osim_files"),
    os.path.join(_REPO_ROOT, "Geometry"),
    r"C:\OpenSim 4.6\Geometry",
)
HTML_PATH = os.path.join(_THIS_DIR, "live_sim_viewer.html")
VENDOR_DIR = os.path.join(_THIS_DIR, "vendor")
DEFAULT_PORT = 8765

VERTEBRA_ORDER = ("skull", "cerv1", "cerv2", "cerv3", "cerv4", "cerv5", "cerv6", "cerv7", "hyoid")
CERV_CHAIN = ("cerv7", "cerv6", "cerv5", "cerv4", "cerv3", "cerv2", "cerv1", "skull")

_SCENE_CACHE: Dict[str, Dict[str, Any]] = {}


def _mat33_np(R) -> np.ndarray:
    return np.array(
        [[float(R.get(i, j)) for j in range(3)] for i in range(3)],
        dtype=float,
    )


def _exp_so3(w: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]], dtype=float)
        return np.eye(3) + K + 0.5 * (K @ K)
    k = w / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=float)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _so3_log(R: np.ndarray) -> np.ndarray:
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    theta = math.acos(tr)
    skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float)
    if theta < 1e-8:
        return 0.5 * skew
    return (0.5 * theta / max(1e-12, math.sin(theta))) * skew


def _mat3_to_quat_xyzw(R: np.ndarray) -> List[float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(max(1e-18, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(max(1e-18, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(max(1e-18, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    inv = 1.0 / n
    return [float(x * inv), float(y * inv), float(z * inv), float(w * inv)]


def _compute_vertex_normals(pts: np.ndarray, idx: np.ndarray) -> np.ndarray:
    nrm = np.zeros_like(pts, dtype=np.float32)
    tris = idx.reshape(-1, 3)
    v0 = pts[tris[:, 0]]
    e1 = pts[tris[:, 1]] - v0
    e2 = pts[tris[:, 2]] - v0
    fn = np.cross(e1, e2)
    for k in range(3):
        np.add.at(nrm, tris[:, k], fn)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    lens[lens < 1e-12] = 1.0
    return (nrm / lens).astype(np.float32)


def _encode_mesh_dict(pts: np.ndarray, idx: np.ndarray, nrm: Optional[np.ndarray] = None) -> Dict[str, Any]:
    pts_f = np.ascontiguousarray(pts, dtype=np.float32)
    idx_u = np.ascontiguousarray(idx, dtype=np.uint32)
    if nrm is None or nrm.shape != pts_f.shape:
        nrm_f = _compute_vertex_normals(pts_f, idx_u)
    else:
        nrm_f = np.ascontiguousarray(nrm, dtype=np.float32)
    return {
        "n_verts": int(pts_f.shape[0]),
        "n_tris": int(idx_u.size // 3),
        "pos_b64": base64.b64encode(pts_f.tobytes()).decode("ascii"),
        "nrm_b64": base64.b64encode(nrm_f.tobytes()).decode("ascii"),
        "idx_b64": base64.b64encode(idx_u.tobytes()).decode("ascii"),
    }


def _find_mesh_file(fname: str) -> Optional[str]:
    base = os.path.basename(fname.strip())
    for gd in GEOM_DIRS:
        p = os.path.join(gd, base)
        if os.path.isfile(p):
            return p
    return None


def _parse_vtp_ascii(path: str) -> Dict[str, Any]:
    root = ET.parse(path).getroot()
    piece = root.find(".//Piece")
    if piece is None:
        raise ValueError(f"Missing Piece in {path}")
    pts_arr = piece.find(".//Points/DataArray")
    if pts_arr is None or not pts_arr.text:
        raise ValueError(f"Missing ASCII Points in {path}")
    pts = np.fromstring(pts_arr.text, sep=" ", dtype=np.float32).reshape(-1, 3)

    nrm = None
    nrm_arr = piece.find(".//PointData/DataArray[@Name='Normals']")
    if nrm_arr is not None and nrm_arr.text:
        nrm = np.fromstring(nrm_arr.text, sep=" ", dtype=np.float32).reshape(-1, 3)

    conn_el = piece.find(".//Polys/DataArray[@Name='connectivity']")
    offs_el = piece.find(".//Polys/DataArray[@Name='offsets']")
    if conn_el is None or offs_el is None or not conn_el.text or not offs_el.text:
        raise ValueError(f"Missing Polys connectivity/offsets in {path}")
    conn = np.fromstring(conn_el.text, sep=" ", dtype=np.int32)
    offs = np.fromstring(offs_el.text, sep=" ", dtype=np.int32)

    tris: List[int] = []
    start = 0
    for end in offs:
        end_i = int(end)
        n = end_i - start
        if n >= 3:
            v0 = int(conn[start])
            for j in range(1, n - 1):
                tris.extend((v0, int(conn[start + j]), int(conn[start + j + 1])))
        start = end_i
    idx = np.array(tris, dtype=np.uint32)
    return _encode_mesh_dict(pts, idx, nrm)


def _parse_obj(path: str) -> Dict[str, Any]:
    verts: List[List[float]] = []
    faces: List[int] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                f_idx = []
                for tok in parts[1:]:
                    vi = int(tok.split("/")[0])
                    if vi < 0:
                        vi = len(verts) + vi
                    else:
                        vi -= 1
                    f_idx.append(vi)
                v0 = f_idx[0]
                for j in range(1, len(f_idx) - 1):
                    faces.extend((v0, f_idx[j], f_idx[j + 1]))
    pts = np.array(verts, dtype=np.float32)
    idx = np.array(faces, dtype=np.uint32)
    return _encode_mesh_dict(pts, idx, None)


def _make_hyoid_arch_mesh() -> Dict[str, Any]:
    """Build a lightweight U-shaped hyoid arch mesh (~42 mm span, 3 mm tube radius)."""
    n_u, n_v = 20, 10
    pts = []
    tris = []
    for iu in range(n_u):
        theta = -0.68 * math.pi + (1.36 * math.pi) * (iu / (n_u - 1))
        cx = 0.015 * math.cos(theta) - 0.006
        cz = 0.021 * math.sin(theta)
        tx = -0.015 * math.sin(theta)
        tz = 0.021 * math.cos(theta)
        tn = math.hypot(tx, tz) + 1e-12
        nx, nz = tz / tn, -tx / tn
        r_tube = 0.0026 * (1.0 - 0.35 * (abs(theta) / (0.68 * math.pi)))
        for iv in range(n_v):
            phi = 2.0 * math.pi * (iv / n_v)
            px = cx + r_tube * math.cos(phi) * nx
            py = r_tube * math.sin(phi)
            pz = cz + r_tube * math.cos(phi) * nz
            pts.append([px, py, pz])
    for iu in range(n_u - 1):
        for iv in range(n_v):
            iv2 = (iv + 1) % n_v
            a = iu * n_v + iv
            b = iu * n_v + iv2
            c = (iu + 1) * n_v + iv
            d = (iu + 1) * n_v + iv2
            tris.extend((a, c, b, b, c, d))
    return _encode_mesh_dict(np.array(pts, dtype=np.float32), np.array(tris, dtype=np.uint32))


def extract_osim_scene_payload(model_path: str = DEFAULT_V2_OSIM) -> Dict[str, Any]:
    """Parse `.osim` XML + local `.vtp`/`.obj` geometry + WrapCylinders once and cache."""
    ap = os.path.abspath(model_path or DEFAULT_V2_OSIM)
    if ap in _SCENE_CACHE:
        return _SCENE_CACHE[ap]

    root = ET.parse(ap).getroot()
    meshes: Dict[str, Dict[str, Any]] = {}
    bodies: List[Dict[str, Any]] = []
    wraps: List[Dict[str, Any]] = []

    for body_el in root.findall(".//BodySet/objects/Body"):
        bname = body_el.attrib.get("name", "")
        if not bname:
            continue
        mc_txt = body_el.findtext("mass_center", "0 0 0").strip()
        mc = [float(x) for x in mc_txt.split()[:3]]
        b_meshes = []
        for mesh_el in body_el.findall(".//Mesh"):
            mf = mesh_el.findtext("mesh_file", "").strip()
            if not mf:
                continue
            sc_txt = mesh_el.findtext("scale_factors", "1 1 1").strip()
            scale = [float(x) for x in sc_txt.split()[:3]]
            key = os.path.basename(mf)
            if key not in meshes:
                fpath = _find_mesh_file(mf)
                if fpath:
                    if fpath.lower().endswith(".vtp"):
                        meshes[key] = _parse_vtp_ascii(fpath)
                    elif fpath.lower().endswith(".obj"):
                        meshes[key] = _parse_obj(fpath)
            if key in meshes:
                b_meshes.append({"key": key, "scale": scale})

        if bname == "hyoid" and not b_meshes:
            meshes["hyoid_proc"] = _make_hyoid_arch_mesh()
            b_meshes.append({"key": "hyoid_proc", "scale": [1.0, 1.0, 1.0]})

        bodies.append({"name": bname, "mass_center": mc, "meshes": b_meshes})

        for wc_el in body_el.findall(".//WrapObjectSet/objects/WrapCylinder"):
            wname = wc_el.attrib.get("name", "")
            tr = [float(x) for x in wc_el.findtext("translation", "0 0 0").split()[:3]]
            rot = [float(x) for x in wc_el.findtext("xyz_body_rotation", "0 0 0").split()[:3]]
            rad = float(wc_el.findtext("radius", "0.015"))
            length = float(wc_el.findtext("length", "0.05"))
            quad = wc_el.findtext("quadrant", "all").strip()
            wraps.append({
                "name": wname,
                "body": bname,
                "translation": tr,
                "xyz_body_rotation": rot,
                "radius": rad,
                "length": length,
                "quadrant": quad,
            })

    payload = {
        "model_path": ap,
        "model_name": os.path.basename(ap),
        "meshes": meshes,
        "bodies": bodies,
        "wraps": wraps,
    }
    _SCENE_CACHE[ap] = payload
    return payload


def _is_port_open(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def ensure_viewer_server(port: int = DEFAULT_PORT, open_browser: bool = False) -> None:
    """Start detached Tornado viewer hub on localhost if not already reachable."""
    if not _is_port_open(port):
        cmd = [sys.executable, os.path.abspath(__file__), "--server-only", "--port", str(port)]
        kwargs: Dict[str, Any] = {
            "cwd": _REPO_ROOT,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
            )
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen(cmd, **kwargs)
        t_deadline = time.time() + 5.0
        while time.time() < t_deadline:
            if _is_port_open(port):
                break
            time.sleep(0.1)
    if open_browser:
        try:
            webbrowser.open(f"http://127.0.0.1:{port}/")
        except Exception:
            pass


class LiveSimStreamer:
    """Throttled (~25-30 Hz), non-blocking OpenSim -> WebSocket live frame publisher."""

    def __init__(
        self,
        model,
        controller,
        run_name: str = "sim",
        model_path: Optional[str] = None,
        port: int = DEFAULT_PORT,
        hz: float = 28.0,
        auto_start_server: bool = True,
        open_browser: bool = False,
        include_muscles: bool = True,
    ) -> None:
        import opensim as osim

        self._osim = osim
        self.model = model
        self.ctrl = controller
        self.run_name = str(run_name)
        self.model_path = os.path.abspath(model_path) if model_path else DEFAULT_V2_OSIM
        self.port = int(port)
        self.min_dt = 1.0 / max(1.0, float(hz))
        self.include_muscles = bool(include_muscles)
        self._last_sim_t = -1e9
        self._last_frame: Optional[Dict[str, Any]] = None
        self._closed = False

        # Cache body & joint handles
        bset = model.getBodySet()
        self._body_names = [bset.get(i).getName() for i in range(bset.getSize())]
        self._bodies = {bn: bset.get(bn) for bn in self._body_names}
        self._body_mass = {bn: float(self._bodies[bn].getMass()) for bn in self._body_names}
        self._body_mc = {
            bn: [float(self._bodies[bn].getMassCenter().get(k)) for k in range(3)]
            for bn in self._body_names
        }

        self._joints_by_child: Dict[str, Any] = {}
        jset = model.getJointSet()
        for ji in range(jset.getSize()):
            j = jset.get(ji)
            cb = j.getChildFrame().findBaseFrame().getName()
            if cb in VERTEBRA_ORDER:
                self._joints_by_child[cb] = j

        # Neutral reference transforms (t=0 snapshot taken on first push if not captured yet)
        self._ref_ready = False
        self._R_sk0 = np.eye(3)
        self._p_sk0 = np.zeros(3)
        self._R_sp0 = np.eye(3)
        self._rel_spine_0: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        # Cache muscle handles, F_max, alpha control slots
        acts = model.getActuators()
        ctrl_slot_by_name: Dict[str, int] = {}
        slot = 0
        for ai in range(acts.getSize()):
            a = acts.get(ai)
            ctrl_slot_by_name[a.getName()] = slot
            slot += int(a.numControls())

        mus_set = model.getMuscles()
        self._muscles = []
        for mi in range(mus_set.getSize()):
            mu = mus_set.get(mi)
            mn = mu.getName()
            if mn.startswith(("r_", "l_")):
                continue
            fmax = max(1e-3, float(mu.getMaxIsometricForce()))
            a_slot = ctrl_slot_by_name.get(mn, -1)
            self._muscles.append((mn, mu, fmax, a_slot))

        # Cache Output handles for fast evaluation
        self._vec3_outs: Dict[str, Any] = {}
        self._dbl_outs: Dict[str, Any] = {}
        if self.ctrl is not None:
            for oname in (
                "mahony_rotvec", "obs_pos_vec", "cuneate_rotvec", "cuneate_shift_vec",
                "port_sc_target_rotvec", "port_mvn_lvn_torque", "port_spinovest_torque",
                "dbg_ccr_torque", "port_prf_mrf_torque", "dbg_vol_torque",
                "dbg_qp_delivered_3dof", "port_inc_torque", "port_bg_ppn_gates",
            ):
                try:
                    out = osim.OutputVec3.safeDownCast(self.ctrl.getOutput(oname))
                    if out is not None:
                        self._vec3_outs[oname] = out
                except Exception:
                    pass
            for dname in ("dbg_w_oto_rw", "dbg_peterka_s_rw", "dbg_vol_gate"):
                try:
                    out = osim.OutputDouble.safeDownCast(self.ctrl.getOutput(dname))
                    if out is not None:
                        self._dbl_outs[dname] = out
                except Exception:
                    pass

        self._q: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=4)
        self._sender_thread: Optional[threading.Thread] = None
        if auto_start_server:
            ensure_viewer_server(self.port, open_browser=open_browser)
        self._start_sender_thread()

    def _start_sender_thread(self) -> None:
        url = f"ws://127.0.0.1:{self.port}/ws/pub?run_id={urllib.parse.quote(self.run_name)}"

        def _worker():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            async def _pump():
                ws = None
                hello_payload = json.dumps({
                    "kind": "hello",
                    "run_id": self.run_name,
                    "model_path": self.model_path,
                    "muscle_names": [m[0] for m in self._muscles],
                    "vertebra_order": list(VERTEBRA_ORDER),
                })
                while True:
                    try:
                        item = self._q.get(timeout=0.15)
                    except queue.Empty:
                        if self._closed:
                            break
                        continue
                    if item is None:
                        if ws is not None:
                            try:
                                await ws.write_message(json.dumps({"kind": "done", "run_id": self.run_name}))
                                ws.close()
                            except Exception:
                                pass
                        break
                    if ws is None:
                        try:
                            ws = await tornado.websocket.websocket_connect(url, connect_timeout=1.0)
                            await ws.write_message(hello_payload)
                        except Exception:
                            ws = None
                            continue
                    try:
                        await ws.write_message(item)
                    except Exception:
                        ws = None

            try:
                loop.run_until_complete(_pump())
            finally:
                loop.close()

        self._sender_thread = threading.Thread(target=_worker, daemon=True)
        self._sender_thread.start()

    def _read_v3(self, name: str, state) -> np.ndarray:
        out = self._vec3_outs.get(name)
        if out is None:
            return np.zeros(3, dtype=float)
        try:
            v = out.getValue(state)
            return np.array([float(v.get(0)), float(v.get(1)), float(v.get(2))], dtype=float)
        except Exception:
            return np.zeros(3, dtype=float)

    def _read_dbl(self, name: str, state, default: float = 0.0) -> float:
        out = self._dbl_outs.get(name)
        if out is None:
            return default
        try:
            return float(out.getValue(state))
        except Exception:
            return default

    def _ensure_neutral_refs(self, state) -> None:
        if self._ref_ready:
            return
        tf_sk = self._bodies["skull"].getTransformInGround(state)
        self._R_sk0 = _mat33_np(tf_sk.R())
        p_sk = tf_sk.p()
        self._p_sk0 = np.array([float(p_sk.get(0)), float(p_sk.get(1)), float(p_sk.get(2))], dtype=float)
        tf_sp = self._bodies["spine"].getTransformInGround(state)
        self._R_sp0 = _mat33_np(tf_sp.R())
        p_sp = tf_sp.p()
        p_sp0 = np.array([float(p_sp.get(0)), float(p_sp.get(1)), float(p_sp.get(2))], dtype=float)
        for bn in CERV_CHAIN:
            tf_b = self._bodies[bn].getTransformInGround(state)
            R_b0 = _mat33_np(tf_b.R())
            pb = tf_b.p()
            p_b0 = np.array([float(pb.get(0)), float(pb.get(1)), float(pb.get(2))], dtype=float)
            self._rel_spine_0[bn] = (self._R_sp0.T @ R_b0, self._R_sp0.T @ (p_b0 - p_sp0))
        self._ref_ready = True

    def build_frame(self, state) -> Dict[str, Any]:
        """Extract one complete pose, ghost, torque, joint-reaction & muscle frame."""
        t = float(state.getTime())
        self.model.realizeAcceleration(state)
        self._ensure_neutral_refs(state)

        bodies_out: Dict[str, List[float]] = {}
        body_mats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for bn, body in self._bodies.items():
            tf = body.getTransformInGround(state)
            R = _mat33_np(tf.R())
            pv = tf.p()
            p = np.array([float(pv.get(0)), float(pv.get(1)), float(pv.get(2))], dtype=float)
            body_mats[bn] = (R, p)
            qx, qy, qz, qw = _mat3_to_quat_xyzw(R)
            bodies_out[bn] = [round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6),
                              round(qx, 6), round(qy, 6), round(qz, 6), round(qw, 6)]

        R_sk, p_sk = body_mats["skull"]
        R_sp, p_sp = body_mats["spine"]

        # 1. Vestibular / Mahony state-estimation skull ghost + SC target axes
        mah_rv = self._read_v3("mahony_rotvec", state)
        obs_pos = self._read_v3("obs_pos_vec", state)
        R_est_HW = _exp_so3(mah_rv) @ self._R_sk0
        R_err_rel = self._R_sp0.T @ (R_sk @ R_est_HW.T)
        err_rv_A = _so3_log(R_err_rel)
        err_deg = math.degrees(float(np.linalg.norm(err_rv_A)))
        true_rv = _so3_log(self._R_sp0.T @ (R_sk @ self._R_sk0.T))
        est_rv = _so3_log(self._R_sp0.T @ (R_est_HW @ self._R_sk0.T))

        sc_rv = self._read_v3("port_sc_target_rotvec", state)
        R_sc_W = _exp_so3(self._R_sp0 @ sc_rv) @ self._R_sk0

        ghost_vest = {
            "quat": [round(v, 6) for v in _mat3_to_quat_xyzw(R_est_HW)],
            "pos_att_only": [round(float(v), 6) for v in p_sk],
            "pos_with_drift": [round(float(v), 6) for v in (self._p_sk0 + obs_pos)],
            "sc_quat": [round(v, 6) for v in _mat3_to_quat_xyzw(R_sc_W)],
            "err_deg": round(err_deg, 4),
            "true_ryp_deg": [round(math.degrees(float(v)), 3) for v in true_rv],
            "est_ryp_deg": [round(math.degrees(float(v)), 3) for v in est_rv],
            "err_ryp_deg": [round(math.degrees(float(v)), 3) for v in err_rv_A],
        }

        # 2. Cuneate cervical spine proprioceptive ghost (exact zero error at neutral)
        cun_rot = self._read_v3("cuneate_rotvec", state)
        cun_sh = self._read_v3("cuneate_shift_vec", state)
        cun_rot_W = R_sp @ (self._R_sp0.T @ cun_rot)
        cun_sh_W = R_sp @ (self._R_sp0.T @ cun_sh)
        ghost_cun: Dict[str, List[float]] = {}
        n_chain = float(len(CERV_CHAIN))
        for idx, bn in enumerate(CERV_CHAIN):
            s_k = float(idx + 1) / n_chain
            R_rel0, p_rel0 = self._rel_spine_0[bn]
            R_nom = R_sp @ R_rel0
            p_nom = p_sp + R_sp @ p_rel0
            R_ck = _exp_so3(s_k * cun_rot_W) @ R_nom
            p_ck = p_nom + s_k * cun_sh_W
            qx, qy, qz, qw = _mat3_to_quat_xyzw(R_ck)
            ghost_cun[bn] = [round(float(p_ck[0]), 6), round(float(p_ck[1]), 6), round(float(p_ck[2]), 6),
                             round(qx, 6), round(qy, 6), round(qz, 6), round(qw, 6)]

        # 3. 9-Nucleus 3D Skull Torques expressed in Ground (controller A basis = R_sp0)
        R_A_to_W = self._R_sp0
        torq_map = {
            "vcr": "port_mvn_lvn_torque",
            "spinovest": "port_spinovest_torque",
            "ccr": "dbg_ccr_torque",
            "prf_mrf": "port_prf_mrf_torque",
            "vol": "dbg_vol_torque",
            "qp_deliv": "dbg_qp_delivered_3dof",
            "inc": "port_inc_torque",
        }
        skull_torques_W = {
            k: [round(float(x), 4) for x in (R_A_to_W @ self._read_v3(out_n, state))]
            for k, out_n in torq_map.items()
        }

        # 4. Skull + Per-Vertebra Spatial Joint Reactions (N, Nm) at COM / Joint
        vertebra_wrenches_W: Dict[str, Dict[str, Any]] = {}
        for bn in VERTEBRA_ORDER:
            j = self._joints_by_child.get(bn)
            R_b, p_b = body_mats[bn]
            mc = np.array(self._body_mc[bn], dtype=float)
            p_com = p_b + R_b @ mc
            f_vec = [0.0, 0.0, 0.0]
            tau_vec = [0.0, 0.0, 0.0]
            if j is not None:
                try:
                    rv = j.calcReactionOnChildExpressedInGround(state)
                    tau_s, f_s = rv.get(0), rv.get(1)
                    tau_vec = [round(float(tau_s.get(k)), 4) for k in range(3)]
                    f_vec = [round(float(f_s.get(k)), 3) for k in range(3)]
                except Exception:
                    pass
            vertebra_wrenches_W[bn] = {
                "p": [round(float(p_com[0]), 6), round(float(p_com[1]), 6), round(float(p_com[2]), 6)],
                "F": f_vec,
                "T": tau_vec,
            }

        # 5. Muscle path points (wrapped) + activation / excitation / normalized force
        muscles_out: List[Dict[str, Any]] = []
        if self.include_muscles:
            controls = self.model.getControls(state)
            for mn, mu, fmax, a_slot in self._muscles:
                try:
                    a_val = float(mu.getActivation(state))
                except Exception:
                    a_val = 0.0
                u_val = float(controls.get(a_slot)) if (0 <= a_slot < controls.size()) else a_val
                try:
                    f_val = abs(float(mu.getActuation(state))) / fmax
                except Exception:
                    f_val = a_val
                pts_list = []
                try:
                    ap_arr = mu.getGeometryPath().getCurrentPath(state)
                    for pi in range(ap_arr.getSize()):
                        pg = ap_arr.get(pi).getLocationInGround(state)
                        pts_list.append([round(float(pg.get(0)), 5), round(float(pg.get(1)), 5), round(float(pg.get(2)), 5)])
                except Exception:
                    pass
                muscles_out.append({
                    "a": round(a_val, 4),
                    "lag": round(u_val - a_val, 4),
                    "f": round(min(2.0, f_val), 4),
                    "pts": pts_list,
                })

        bg = self._read_v3("port_bg_ppn_gates", state)
        frame = {
            "kind": "frame",
            "run_id": self.run_name,
            "t": round(t, 5),
            "bodies": bodies_out,
            "ghost_vest": ghost_vest,
            "ghost_cun": ghost_cun,
            "skull_torques_W": skull_torques_W,
            "vertebra_wrenches_W": vertebra_wrenches_W,
            "muscles": muscles_out,
            "telemetry": {
                "w_oto_rw": round(self._read_dbl("dbg_w_oto_rw", state, 1.0), 4),
                "s_rw": round(self._read_dbl("dbg_peterka_s_rw", state, 0.0), 4),
                "vol_gate": round(self._read_dbl("dbg_vol_gate", state, 0.0), 4),
                "bg_gates": [round(float(bg[0]), 4), round(float(bg[1]), 4), round(float(bg[2]), 4)],
            },
        }
        self._last_frame = frame
        return frame

    def push(self, state, force: bool = False) -> Optional[Dict[str, Any]]:
        """Throttled frame capture + non-blocking enqueue over WebSocket."""
        if self._closed:
            return None
        t = float(state.getTime())
        if not force and (t - self._last_sim_t) < (self.min_dt - 1e-9):
            return None
        self._last_sim_t = t
        frame = self.build_frame(state)
        msg = json.dumps(frame, separators=(",", ":"))
        if self._q.full():
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
        try:
            self._q.put_nowait(msg)
        except queue.Full:
            pass
        return frame

    def flush(self, timeout_s: float = 1.5) -> None:
        t_end = time.time() + timeout_s
        while not self._q.empty() and time.time() < t_end:
            time.sleep(0.02)

    def close(self) -> None:
        if self._closed:
            return
        self.flush(1.0)
        self._closed = True
        try:
            self._q.put_nowait(None)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(None)
            except Exception:
                pass
        if self._sender_thread is not None:
            self._sender_thread.join(timeout=2.0)

    def __enter__(self) -> "LiveSimStreamer":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class _HubState:
    def __init__(self, max_frames: int = 4000) -> None:
        self.max_frames = max_frames
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.viewers: set = set()

    def ensure_run(self, run_id: str, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if run_id not in self.runs:
            self.runs[run_id] = {
                "run_id": run_id,
                "status": "live",
                "meta": meta or {},
                "frames": deque(maxlen=self.max_frames),
            }
        elif meta:
            self.runs[run_id]["meta"].update(meta)
        return self.runs[run_id]

    def broadcast_viewers(self, payload_str: str) -> None:
        dead = []
        for vw in list(self.viewers):
            try:
                vw.write_message(payload_str)
            except Exception:
                dead.append(vw)
        for d in dead:
            self.viewers.discard(d)


class _HealthHandler(tornado.web.RequestHandler):
    def get(self):
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps({"ok": True}))


class _IndexHandler(tornado.web.RequestHandler):
    def get(self):
        with open(HTML_PATH, "r", encoding="utf-8") as f:
            html = f.read()
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.finish(html)


class _MeshesHandler(tornado.web.RequestHandler):
    def get(self):
        mp = self.get_argument("model_path", DEFAULT_V2_OSIM)
        payload = extract_osim_scene_payload(mp)
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps(payload, separators=(",", ":")))


class _RunsHandler(tornado.web.RequestHandler):
    def initialize(self, hub: _HubState):
        self.hub = hub

    def get(self):
        out = []
        for rid, rec in self.hub.runs.items():
            frames = rec["frames"]
            out.append({
                "run_id": rid,
                "status": rec["status"],
                "n_frames": len(frames),
                "t_last": frames[-1]["t"] if frames else 0.0,
                "meta": rec["meta"],
            })
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps({"runs": out}))


class _RunHistoryHandler(tornado.web.RequestHandler):
    def initialize(self, hub: _HubState):
        self.hub = hub

    def get(self, run_id: str):
        rid = urllib.parse.unquote(run_id)
        rec = self.hub.runs.get(rid)
        if rec is None:
            self.set_status(404)
            self.finish(json.dumps({"error": f"Unknown run {rid}"}))
            return
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps({
            "run_id": rid,
            "status": rec["status"],
            "meta": rec["meta"],
            "frames": list(rec["frames"]),
        }, separators=(",", ":")))


class _PubWSHandler(tornado.websocket.WebSocketHandler):
    def initialize(self, hub: _HubState):
        self.hub = hub
        self.run_id = self.get_argument("run_id", "sim")

    def check_origin(self, origin):
        return True

    def open(self):
        rec = self.hub.ensure_run(self.run_id)
        rec["status"] = "live"
        rec["frames"].clear()
        self.hub.broadcast_viewers(json.dumps({"kind": "run_open", "run_id": self.run_id}))

    def on_message(self, message):
        try:
            obj = json.loads(message)
        except Exception:
            return
        kind = obj.get("kind", "")
        rid = obj.get("run_id", self.run_id)
        rec = self.hub.ensure_run(rid)
        if kind == "hello":
            rec["status"] = "live"
            rec["meta"] = {
                "model_path": obj.get("model_path", DEFAULT_V2_OSIM),
                "muscle_names": obj.get("muscle_names", []),
                "vertebra_order": obj.get("vertebra_order", list(VERTEBRA_ORDER)),
            }
            self.hub.broadcast_viewers(json.dumps({"kind": "hello", "run_id": rid, "meta": rec["meta"]}))
        elif kind == "frame":
            rec["status"] = "live"
            rec["frames"].append(obj)
            self.hub.broadcast_viewers(message)
        elif kind == "done":
            rec["status"] = "finished"
            self.hub.broadcast_viewers(json.dumps({"kind": "done", "run_id": rid}))


class _ViewWSHandler(tornado.websocket.WebSocketHandler):
    def initialize(self, hub: _HubState):
        self.hub = hub

    def check_origin(self, origin):
        return True

    def open(self):
        self.hub.viewers.add(self)

    def on_close(self):
        self.hub.viewers.discard(self)


class LiveViewerHub:
    """Thread-safe Tornado HTTP/WebSocket viewer hub."""

    def __init__(self, port: int = DEFAULT_PORT, max_frames: int = 4000) -> None:
        self.port = int(port)
        self.hub = _HubState(max_frames=max_frames)
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._server = None
        self._ready = threading.Event()

    def _make_app(self) -> tornado.web.Application:
        return tornado.web.Application(
            [
                (r"/", _IndexHandler),
                (r"/api/health", _HealthHandler),
                (r"/api/meshes", _MeshesHandler),
                (r"/api/runs", _RunsHandler, {"hub": self.hub}),
                (r"/api/run/([^/]+)/history", _RunHistoryHandler, {"hub": self.hub}),
                (r"/ws/pub", _PubWSHandler, {"hub": self.hub}),
                (r"/ws/view", _ViewWSHandler, {"hub": self.hub}),
                (r"/vendor/(.*)", tornado.web.StaticFileHandler, {"path": VENDOR_DIR}),
            ],
            websocket_max_message_size=16 * 1024 * 1024,
        )

    def start_background(self) -> int:
        if self.port == 0:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                self.port = int(s.getsockname()[1])

        def _run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            app = self._make_app()
            self._server = app.listen(self.port, address="127.0.0.1")
            self._ready.set()
            self._loop.run_forever()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)
        return self.port

    def serve_forever(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        app = self._make_app()
        app.listen(self.port, address="127.0.0.1")
        print(f"[LIVE VIEWER] Listening at http://127.0.0.1:{self.port}/", flush=True)
        loop.run_forever()

    def stop(self) -> None:
        if self._server is not None and self._loop is not None:
            self._loop.call_soon_threadsafe(self._server.stop)
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _run_demo(demo_name: str, model_path: str, port: int, open_browser: bool) -> int:
    ensure_viewer_server(port=port, open_browser=open_browser)
    time.sleep(0.5)

    if demo_name == "v2_sled_3g":
        from scripts.run_kuo20dof_hyoid96_full_suites import init_kuo20_model
        from scripts.run_zheng_2g_3g_urgency_sweep import T_TOTAL, build_sled_spline

        sp_sled = build_sled_spline(3.0, sign_x=-1.0)
        model, ctrl, state, manager, _ = init_kuo20_model(
            urgency=0.0,
            prescribed_coords={"spine_tx": sp_sled},
            ctrl_overrides={"k_spinovest_pos": 0.4, "d_spinovest_vel": 3.5, "retic_ccr_compliant_share": 0.35},
            model_path=model_path,
        )
        t_end, dt = T_TOTAL, 0.005
    elif demo_name == "v2_voluntary":
        from scripts.run_kuo20dof_hyoid96_full_suites import VOL_PHASES, init_kuo20_model
        from unit_tests.common import set_ctrl_vec3
        import opensim as osim

        model, ctrl, state, manager, _ = init_kuo20_model(model_path=model_path)
        t_end, dt = 8.0, 0.005
        p_urg = ctrl.updPropertyByName("urgency")
    elif demo_name in ("v2_apeo", "v2_gvs"):
        from scripts.run_kuo20dof_hyoid96_full_suites import init_kuo20_model
        import opensim as osim

        ov = {"enable_gvs": True, "gvs_waveform_type": "sine", "gvs_I_left_mA": 2.5, "gvs_I_right_mA": -2.5, "gvs_t_onset": 0.3} if demo_name == "v2_gvs" else {}
        sp = {}
        if demo_name == "v2_apeo":
            ts = np.linspace(0.0, 5.0, 501)
            xs = np.where(ts >= 0.4, 0.035 * np.sin(2.0 * np.pi * 1.2 * (ts - 0.4)) * np.minimum(1.0, (ts - 0.4) / 0.5), 0.0)
            spl = osim.SimmSpline()
            for ti, xi in zip(ts, xs):
                spl.addPoint(float(ti), float(xi))
            sp = {"spine_tx": spl}
        model, ctrl, state, manager, _ = init_kuo20_model(prescribed_coords=sp, ctrl_overrides=ov, model_path=model_path)
        t_end, dt = 5.0, 0.005
    else:
        raise ValueError(f"Unknown demo: {demo_name}")

    with LiveSimStreamer(model, ctrl, run_name=demo_name, model_path=model_path, port=port, hz=28.0, auto_start_server=False) as streamer:
        streamer.push(state, force=True)
        t_now = 0.0
        curr_id = -1
        while t_now < t_end - 1e-9:
            if demo_name == "v2_voluntary":
                for ph in VOL_PHASES:
                    if ph["t_start"] - 1e-9 <= t_now < ph["t_end"] - 1e-9 and ph["id"] != curr_id:
                        curr_id = ph["id"]
                        osim.PropertyHelper.setValueDouble(float(ph["urgency"]), p_urg)
                        set_ctrl_vec3(ctrl, "desired_rotation_vec", (math.radians(ph["roll_deg"]), math.radians(ph["yaw_deg"]), math.radians(ph["pitch_deg"])))
                        break
            t_now = min(t_now + dt, t_end)
            state = manager.integrate(t_now)
            streamer.push(state)
        streamer.push(state, force=True)
    print(f"[DEMO] Finished streaming '{demo_name}' to http://127.0.0.1:{port}/", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Live OpenSim 3D + 9-Nucleus WebSocket Viewer")
    ap.add_argument("--server-only", action="store_true", help="Run only the Tornado HTTP/WS hub")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--model-path", default=DEFAULT_V2_OSIM)
    ap.add_argument("--demo", choices=("v2_sled_3g", "v2_voluntary", "v2_apeo", "v2_gvs"), default=None)
    ap.add_argument("--open-browser", action="store_true")
    args = ap.parse_args()

    if args.server_only:
        LiveViewerHub(port=args.port).serve_forever()
        return 0
    if args.demo:
        return _run_demo(args.demo, args.model_path, args.port, args.open_browser)
    if args.open_browser:
        try:
            webbrowser.open(f"http://127.0.0.1:{args.port}/")
        except Exception:
            pass
    LiveViewerHub(port=args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
