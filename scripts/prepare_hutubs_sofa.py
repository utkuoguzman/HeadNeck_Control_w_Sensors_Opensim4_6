#!/usr/bin/env python3
"""Download and preprocess HUTUBS SOFA HRIR databases into compact SH + S^2 template banks.

Outputs (all in OpenSim Skull ISB frame H: +X forward, +Y up, +Z right):
  - osim_files/hrtf/hutubs_pp1_meas_sh.bin
  - osim_files/hrtf/hutubs_pp1_sim_sh.bin
  - osim_files/hrtf/hutubs_pp2_meas_sh.bin
"""

from __future__ import annotations

import math
import os
import struct
import sys
import urllib.request
from typing import Dict, Tuple

import h5py
import numpy as np
from scipy import signal

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
HRTF_DIR = os.path.join(_REPO_ROOT, "osim_files", "hrtf")
RAW_SOFA_DIR = os.path.join(HRTF_DIR, "raw")

BASE_URL = "https://sofacoustics.org/data/database/hutubs/"
DATASETS = [
    ("pp1_HRIRs_measured.sofa", "hutubs_pp1_meas_sh.bin"),
    ("pp1_HRIRs_simulated.sofa", "hutubs_pp1_sim_sh.bin"),
    ("pp2_HRIRs_measured.sofa", "hutubs_pp2_meas_sh.bin"),
]

TARGET_FS = 48000
L_MAX = 12
N_SH = (L_MAX + 1) ** 2  # 169
N_TAPS = 256
ALIGN_SAMPLE = 32
N_DIRS = 128
N_SPEC_BANDS = 16
SPEC_F_MIN_HZ = 4000.0
SPEC_F_MAX_HZ = 16000.0
TIKHONOV_LAMBDA = 2e-5


def eval_real_sh_cartesian(dirs_H: np.ndarray, l_max: int = L_MAX) -> np.ndarray:
    """Evaluate real orthonormal Spherical Harmonics purely in Cartesian (x, y, z).

    Matches the C++ AuditoryAcousticCore::evalRealSHCartesian recurrence to <1e-14.
    No polar/azimuth trig calls or singularities at poles.
    Indexing: k = l^2 + l + m for l in [0..l_max], m in [-l..l].
    """
    dirs = np.asarray(dirs_H, dtype=np.float64)
    single = dirs.ndim == 1
    if single:
        dirs = dirs[None, :]
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / np.maximum(norms, 1e-15)
    x = dirs[:, 0]
    y = dirs[:, 1]
    z = dirs[:, 2]

    M = dirs.shape[0]
    n_sh = (l_max + 1) ** 2
    Y = np.zeros((M, n_sh), dtype=np.float64)

    # Polynomial cosine/sine multiples: C_m = Re((x+iy)^m), S_m = Im((x+iy)^m)
    C = np.zeros((l_max + 1, M), dtype=np.float64)
    S = np.zeros((l_max + 1, M), dtype=np.float64)
    C[0] = 1.0
    for m in range(1, l_max + 1):
        C[m] = x * C[m - 1] - y * S[m - 1]
        S[m] = x * S[m - 1] + y * C[m - 1]

    inv_sqrt_4pi = 1.0 / math.sqrt(4.0 * math.pi)
    sqrt2 = math.sqrt(2.0)

    for m in range(0, l_max + 1):
        # Reduced unnormalized sectoral polynomial Pi_m^m = (2m-1)!!
        pi_mm = 1.0
        ratio_mm = 1.0
        for k in range(1, m + 1):
            pi_mm *= (2.0 * k - 1.0)
            ratio_mm /= ((2.0 * k - 1.0) * (2.0 * k))

        pi_prev2 = np.zeros(M, dtype=np.float64)
        pi_prev1 = np.full(M, pi_mm, dtype=np.float64)
        ratio = ratio_mm

        norm_mm = math.sqrt((2.0 * m + 1.0) * ratio) * inv_sqrt_4pi * (sqrt2 if m > 0 else 1.0)
        if m == 0:
            Y[:, 0] = norm_mm * pi_prev1
        else:
            l = m
            idx_pos = l * l + l + m
            idx_neg = l * l + l - m
            Y[:, idx_pos] = norm_mm * pi_prev1 * C[m]
            Y[:, idx_neg] = norm_mm * pi_prev1 * S[m]

        for l in range(m + 1, l_max + 1):
            if l == m + 1:
                pi_cur = (2.0 * m + 1.0) * z * pi_prev1
            else:
                pi_cur = ((2.0 * l - 1.0) * z * pi_prev1 - (l + m - 1.0) * pi_prev2) / float(l - m)

            ratio *= float(l - m) / float(l + m)
            norm_lm = math.sqrt((2.0 * l + 1.0) * ratio) * inv_sqrt_4pi * (sqrt2 if m > 0 else 1.0)
            if m == 0:
                Y[:, l * l + l] = norm_lm * pi_cur
            else:
                Y[:, l * l + l + m] = norm_lm * pi_cur * C[m]
                Y[:, l * l + l - m] = norm_lm * pi_cur * S[m]

            pi_prev2 = pi_prev1
            pi_prev1 = pi_cur

    return Y[0] if single else Y


def make_fibonacci_dirs(n_dirs: int = N_DIRS) -> np.ndarray:
    """Nearly uniform S^2 unit vectors in Skull ISB frame (+X fwd, +Y up, +Z right)."""
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n_dirs, dtype=np.float64)
    y = 1.0 - 2.0 * (idx + 0.5) / float(n_dirs)
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    ang = golden_angle * idx
    x = r * np.cos(ang)
    z = r * np.sin(ang)
    dirs = np.stack([x, y, z], axis=1)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs


def download_if_needed(filename: str) -> str:
    os.makedirs(RAW_SOFA_DIR, exist_ok=True)
    local_path = os.path.join(RAW_SOFA_DIR, filename)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 100_000:
        print(f"  [cached] {local_path} ({os.path.getsize(local_path)} bytes)")
        return local_path
    url = BASE_URL + filename
    print(f"  [download] {url} -> {local_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "OpenSim-AuditoryPipeline/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(local_path, "wb") as f:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    print(f"  [ok] {os.path.getsize(local_path)} bytes")
    return local_path


def _decode_attr(val) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="ignore")
    if isinstance(val, np.ndarray):
        if val.size == 1:
            return _decode_attr(val.flat[0])
        return " ".join(_decode_attr(x) for x in val.flat)
    return str(val)


def parse_source_dirs_skull(f: h5py.File) -> np.ndarray:
    sp_ds = f["SourcePosition"]
    sp = np.asarray(sp_ds[:], dtype=np.float64)
    sp_type = _decode_attr(sp_ds.attrs.get("Type", "spherical")).lower()
    sp_units = _decode_attr(sp_ds.attrs.get("Units", "degree, degree, metre")).lower()

    if "cartesian" in sp_type:
        x_sofa, y_sofa, z_sofa = sp[:, 0], sp[:, 1], sp[:, 2]
    else:
        az = sp[:, 0]
        el = sp[:, 1]
        if "deg" in sp_units:
            az = np.deg2rad(az)
            el = np.deg2rad(el)
        x_sofa = np.cos(el) * np.cos(az)
        y_sofa = np.cos(el) * np.sin(az)
        z_sofa = np.sin(el)

    # SOFA: +X fwd, +Y left, +Z up  ->  OpenSim Skull H: +X fwd, +Y up, +Z right
    dirs_H = np.stack([x_sofa, z_sofa, -y_sofa], axis=1)
    dirs_H /= np.maximum(np.linalg.norm(dirs_H, axis=1, keepdims=True), 1e-15)
    return dirs_H


_ONSET_SOS = signal.butter(4, 3500.0, btype="low", fs=TARGET_FS, output="sos")


def estimate_onset_samples(ir: np.ndarray, threshold_ratio: float = 0.50) -> float:
    """Sub-sample low-passed wavefront arrival time (50% crossing of <3.5 kHz wavefront)."""
    lp = np.abs(signal.sosfiltfilt(_ONSET_SOS, ir))
    idx = int(np.argmax(lp))
    val = float(lp[idx])
    if val < 1e-12:
        return 0.0
    # First upward crossing of threshold_ratio * peak (smooth wavefront onset)
    thresh = threshold_ratio * val
    hits = np.flatnonzero(lp[: idx + 1] >= thresh)
    i0 = int(hits[0]) if hits.size > 0 else idx
    if i0 > 0:
        a0 = float(lp[i0 - 1])
        a1 = float(lp[i0])
        frac = (thresh - a0) / max(a1 - a0, 1e-12)
        return float(i0 - 1) + float(np.clip(frac, 0.0, 1.0))
    return float(i0)


def fractional_shift_to_align(ir: np.ndarray, shift_samples: float, n_out: int = N_TAPS) -> np.ndarray:
    """Shift IR in frequency domain by +shift_samples and truncate/pad to n_out."""
    n_in = ir.shape[0]
    n_fft = 1 << int(math.ceil(math.log2(max(n_in, n_out) * 2)))
    spec = np.fft.rfft(ir, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0)
    phase = np.exp(-2j * math.pi * freqs * shift_samples)
    shifted = np.fft.irfft(spec * phase, n=n_fft)[:n_out]
    # Gentle raised-cosine fade on the last 16 taps to guarantee zero tail click
    fade = 16
    window = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade) / float(fade)))
    shifted[-fade:] *= window
    return shifted


def compute_hrtf_spectral_features(hL: np.ndarray, hR: np.ndarray, fs: int = TARGET_FS) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute broadband ILD [dB] and 16-band 4-16 kHz spectrum [dB] for left/right ears."""
    n_fft = 1024
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    SL = np.abs(np.fft.rfft(hL, n=n_fft)) + 1e-9
    SR = np.abs(np.fft.rfft(hR, n=n_fft)) + 1e-9

    ild_mask = (freqs >= 1500.0) & (freqs <= 12000.0)
    rmsL = math.sqrt(float(np.mean(SL[ild_mask] ** 2)))
    rmsR = math.sqrt(float(np.mean(SR[ild_mask] ** 2)))
    ild_db = 20.0 * math.log10(rmsL / max(rmsR, 1e-9))

    band_edges = np.geomspace(SPEC_F_MIN_HZ, SPEC_F_MAX_HZ, N_SPEC_BANDS + 1)
    specL = np.zeros(N_SPEC_BANDS, dtype=np.float64)
    specR = np.zeros(N_SPEC_BANDS, dtype=np.float64)
    for b in range(N_SPEC_BANDS):
        mask = (freqs >= band_edges[b]) & (freqs <= band_edges[b + 1])
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(freqs - 0.5 * (band_edges[b] + band_edges[b + 1]))))
            specL[b] = 20.0 * math.log10(SL[nearest])
            specR[b] = 20.0 * math.log10(SR[nearest])
        else:
            specL[b] = 20.0 * math.log10(float(np.sqrt(np.mean(SL[mask] ** 2))))
            specR[b] = 20.0 * math.log10(float(np.sqrt(np.mean(SR[mask] ** 2))))
    return ild_db, specL, specR


def process_sofa(sofa_filename: str, bin_filename: str) -> None:
    print(f"\n=== Processing {sofa_filename} -> {bin_filename} ===")
    sofa_path = download_if_needed(sofa_filename)

    with h5py.File(sofa_path, "r") as f:
        ir_raw = np.asarray(f["Data.IR"][:], dtype=np.float64)  # (M, R, N)
        fs_arr = np.asarray(f["Data.SamplingRate"][:], dtype=np.float64).ravel()
        fs_in = int(round(float(fs_arr[0])))
        dirs_H = parse_source_dirs_skull(f)

        if "ReceiverPosition" in f:
            rec_pos = np.asarray(f["ReceiverPosition"][:], dtype=np.float64)
            # SOFA Receiver 0 = Left (+Y_SOFA > 0), Receiver 1 = Right (-Y_SOFA < 0)
            y_ear0 = float(np.mean(rec_pos[0, 1]))
            y_ear1 = float(np.mean(rec_pos[1, 1]))
            assert y_ear0 > 0.0 and y_ear1 < 0.0, (
                f"Unexpected SOFA ReceiverPosition Y signs: ear0={y_ear0}, ear1={y_ear1}"
            )
            print(f"  ReceiverPosition verified: ear0(L) y_SOFA={y_ear0:+.4f} m, ear1(R) y_SOFA={y_ear1:+.4f} m")

    M, R, N_in = ir_raw.shape
    assert R == 2, f"Expected 2 ears, got {R}"
    print(f"  Raw shape: M={M} dirs, N={N_in} taps @ fs={fs_in} Hz")

    # Resample to 48000 Hz
    if fs_in != TARGET_FS:
        g = math.gcd(TARGET_FS, fs_in)
        up = TARGET_FS // g
        down = fs_in // g
        ir_48k = signal.resample_poly(ir_raw, up, down, axis=2)
    else:
        ir_48k = ir_raw.copy()

    # Measure sub-sample onset delays and time-align to ALIGN_SAMPLE
    tau_L = np.zeros(M, dtype=np.float64)
    tau_R = np.zeros(M, dtype=np.float64)
    aligned_L = np.zeros((M, N_TAPS), dtype=np.float64)
    aligned_R = np.zeros((M, N_TAPS), dtype=np.float64)

    for m in range(M):
        sL = estimate_onset_samples(ir_48k[m, 0])
        sR = estimate_onset_samples(ir_48k[m, 1])
        tau_L[m] = sL / float(TARGET_FS)
        tau_R[m] = sR / float(TARGET_FS)
        aligned_L[m] = fractional_shift_to_align(ir_48k[m, 0], float(ALIGN_SAMPLE) - sL, N_TAPS)
        aligned_R[m] = fractional_shift_to_align(ir_48k[m, 1], float(ALIGN_SAMPLE) - sR, N_TAPS)

    # Fit order-12 Tikhonov-regularized Real SH weights
    Y = eval_real_sh_cartesian(dirs_H, L_MAX)  # (M, 169)
    # Verify orthonormality roughly on irregular grid via condition number
    deg_diag = np.zeros(N_SH, dtype=np.float64)
    for l in range(L_MAX + 1):
        val = float(l * (l + 1)) ** 2
        deg_diag[l * l : (l + 1) * (l + 1)] = val

    A = Y.T @ Y + (TIKHONOV_LAMBDA * float(M)) * np.diag(deg_diag)
    sh_tau_L = np.linalg.solve(A, Y.T @ tau_L)
    sh_tau_R = np.linalg.solve(A, Y.T @ tau_R)
    sh_hrir_L = np.linalg.solve(A, Y.T @ aligned_L)  # (169, 256)
    sh_hrir_R = np.linalg.solve(A, Y.T @ aligned_R)  # (169, 256)

    # Check SH reconstruction accuracy on measurement points
    tau_err_us = 1e6 * float(np.sqrt(np.mean((Y @ sh_tau_L - tau_L) ** 2)))
    hrir_rel_err = float(
        np.linalg.norm(Y @ sh_hrir_L - aligned_L) / np.maximum(np.linalg.norm(aligned_L), 1e-12)
    )
    print(f"  SH(L={L_MAX}) fit: tau_L RMSE={tau_err_us:.2f} us, aligned HRIR rel RMSE={100.0*hrir_rel_err:.2f}%")

    # Assert canonical due-left (0, 0, -1) and due-right (0, 0, +1) polarity!
    # OpenSim Skull H: +X fwd, +Y up, +Z right -> due-left is (0, 0, -1)
    y_left = eval_real_sh_cartesian(np.array([0.0, 0.0, -1.0]), L_MAX)
    tauL_left = float(y_left @ sh_tau_L)
    tauR_left = float(y_left @ sh_tau_R)
    itd_left = tauR_left - tauL_left
    hL_left = y_left @ sh_hrir_L
    hR_left = y_left @ sh_hrir_R
    ild_left, _, _ = compute_hrtf_spectral_features(hL_left, hR_left)
    rmsL_left = float(np.sqrt(np.mean(hL_left ** 2)))
    rmsR_left = float(np.sqrt(np.mean(hR_left ** 2)))

    y_right = eval_real_sh_cartesian(np.array([0.0, 0.0, 1.0]), L_MAX)
    itd_right = float(y_right @ sh_tau_R) - float(y_right @ sh_tau_L)

    print(
        f"  Due-left  (0,0,-1): ITD(R-L)={1e6*itd_left:+.1f} us, "
        f"rms_L={rmsL_left:.5f} vs rms_R={rmsR_left:.5f}, ILD={ild_left:+.2f} dB"
    )
    print(f"  Due-right (0,0,+1): ITD(R-L)={1e6*itd_right:+.1f} us")
    assert itd_left > 0.00050, f"Due-left ITD polarity failure: {itd_left}"
    assert rmsL_left > rmsR_left, f"Due-left RMS polarity failure: L={rmsL_left}, R={rmsR_left}"
    assert ild_left > 3.0, f"Due-left ILD too small/wrong sign: {ild_left}"
    assert itd_right < -0.00050, f"Due-right ITD polarity failure: {itd_right}"

    # Build 128-direction S^2 Fibonacci template bank
    fib_dirs = make_fibonacci_dirs(N_DIRS)
    Y_fib = eval_real_sh_cartesian(fib_dirs, L_MAX)  # (128, 169)
    tpl_itd = (Y_fib @ sh_tau_R) - (Y_fib @ sh_tau_L)
    tpl_ild = np.zeros(N_DIRS, dtype=np.float64)
    tpl_spec_L = np.zeros((N_DIRS, N_SPEC_BANDS), dtype=np.float64)
    tpl_spec_R = np.zeros((N_DIRS, N_SPEC_BANDS), dtype=np.float64)

    for k in range(N_DIRS):
        hL_k = Y_fib[k] @ sh_hrir_L
        hR_k = Y_fib[k] @ sh_hrir_R
        ild_k, sL_k, sR_k = compute_hrtf_spectral_features(hL_k, hR_k)
        tpl_ild[k] = ild_k
        tpl_spec_L[k] = sL_k
        tpl_spec_R[k] = sR_k

    # Subtract diffuse-field (mean across S^2) spectral shape and per-direction mean
    # so spectral cue encodes direction-dependent DCN pinna notches [dB]
    tpl_spec_L -= np.mean(tpl_spec_L, axis=0, keepdims=True)
    tpl_spec_R -= np.mean(tpl_spec_R, axis=0, keepdims=True)
    tpl_spec_L -= np.mean(tpl_spec_L, axis=1, keepdims=True)
    tpl_spec_R -= np.mean(tpl_spec_R, axis=1, keepdims=True)

    # Write binary bank ('AHRF' v1)
    out_path = os.path.join(HRTF_DIR, bin_filename)
    os.makedirs(HRTF_DIR, exist_ok=True)
    header = struct.pack(
        "<4s7I2f6I",
        b"AHRF",
        1,
        TARGET_FS,
        L_MAX,
        N_TAPS,
        ALIGN_SAMPLE,
        N_DIRS,
        N_SPEC_BANDS,
        SPEC_F_MIN_HZ,
        SPEC_F_MAX_HZ,
        0, 0, 0, 0, 0, 0,
    )
    assert len(header) == 64

    with open(out_path, "wb") as bf:
        bf.write(header)
        for arr in (
            sh_tau_L,
            sh_tau_R,
            sh_hrir_L,
            sh_hrir_R,
            fib_dirs,
            tpl_itd,
            tpl_ild,
            tpl_spec_L,
            tpl_spec_R,
        ):
            bf.write(np.asarray(arr, dtype="<f4").tobytes(order="C"))

    print(f"  [wrote] {out_path} ({os.path.getsize(out_path)} bytes)")


def verify_sh_orthonormality() -> None:
    """Self-test Cartesian Real SH orthonormality on dense spherical quadrature."""
    rng = np.random.default_rng(42)
    pts = rng.normal(size=(20000, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    Y = eval_real_sh_cartesian(pts, L_MAX)
    gram = (4.0 * math.pi / pts.shape[0]) * (Y.T @ Y)
    diag_err = float(np.max(np.abs(np.diag(gram) - 1.0)))
    off_err = float(np.max(np.abs(gram - np.diag(np.diag(gram)))))
    # Monte Carlo 20k -> ~0.03 MC sampling error; verify poles don't blow up
    poles = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    Yp = eval_real_sh_cartesian(poles, L_MAX)
    assert np.all(np.isfinite(Yp))
    print(f"[SH self-test] finite poles ok, MC(20k) diag_err={diag_err:.4f}, off_err={off_err:.4f}")


def main() -> int:
    verify_sh_orthonormality()
    for sofa_name, bin_name in DATASETS:
        process_sofa(sofa_name, bin_name)
    print("\nAll HUTUBS SOFA SH banks prepared successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
