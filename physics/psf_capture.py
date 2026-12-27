"""
Raw bracketed PSF captures -> merged kernel -> floor-removed kernel -> 768 crop.

The math is a straight port of the original psf_merge.py / psf_floor_removal.py /
psf_crop_and_viz.py (branch aio-baselines-integration); at Gate G0 the re-merge
reproduced the old bank exactly (NCC 1.000 on all nine levels). Merging streams
over exposures instead of holding every stack in memory.

Raw layout (as used by psf_merge.py):
    <raw_root>/F<k>/exposure_<t>us/{dark,glare,signal}/<frames>

Channel order: frames are read with cv2 (BGR for .png/.tif) or np.load (.npy,
whatever order the capture code saved). The raw captures are .png, so merged
kernels are stored BGR (psf_channel_order: bgr in the configs).
"""
import glob
import os
import re

import cv2
import numpy as np

FRAME_EXTS = ('.npy', '.png', '.tif', '.tiff')


def load_frame(path):
    if path.endswith('.npy'):
        return np.load(path).astype(np.float64)
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float64)


def list_frames(folder):
    return [f for f in sorted(glob.glob(os.path.join(folder, '*')))
            if f.lower().endswith(FRAME_EXTS)]


def mean_stack(folder):
    files = list_frames(folder)
    if not files:
        return None, 0
    acc = None
    for f in files:
        fr = load_frame(f)
        acc = fr if acc is None else acc + fr
    return acc / len(files), len(files)


def discover_exposures(level_dir):
    """Exposure times (us) from exposure_<t>us folder names, ascending."""
    ts = []
    for d in os.listdir(level_dir):
        m = re.fullmatch(r'exposure_(\d+)us', d)
        if m and os.path.isdir(os.path.join(level_dir, d)):
            ts.append(int(m.group(1)))
    return sorted(ts)


def merge_bracket(level_dir, exposures):
    """HDR merge of one defocus level. Returns (kernel, info).

    kernel: float64, HxW or HxWxC, non-negative, each channel sums to 1.
    """
    num = den = None
    info = {'exposures_us': list(exposures), 'frames': {}, 'frame_ext': None}
    for t in exposures:
        ed = os.path.join(level_dir, f'exposure_{t}us')
        signal, n_sig = mean_stack(os.path.join(ed, 'signal'))
        if signal is None:
            raise FileNotFoundError(f'no signal frames in {ed}')
        dark, n_dark = mean_stack(os.path.join(ed, 'dark'))
        glare, n_gl = mean_stack(os.path.join(ed, 'glare'))
        if dark is None:
            dark = np.zeros_like(signal)
        if glare is None:
            glare = dark.copy()
        info['frames'][str(t)] = {'signal': n_sig, 'dark': n_dark, 'glare': n_gl}
        if info['frame_ext'] is None:
            info['frame_ext'] = os.path.splitext(list_frames(os.path.join(ed, 'signal'))[0])[1]

        unsat = signal < (255 * 0.999)
        corrected = (signal - dark) - (glare - dark)
        radiance = corrected / t
        w = np.clip(np.minimum(signal - dark, 255 - signal), 0, None) * unsat
        num = w * radiance if num is None else num + w * radiance
        den = w if den is None else den + w

    k = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    k = np.clip(k, 0, None)
    return normalize(k), info


def normalize(k):
    k = k.astype(np.float64)
    if k.ndim == 2:
        s = k.sum()
        return k / s if s > 0 else k
    for c in range(k.shape[-1]):
        s = k[..., c].sum()
        if s > 0:
            k[..., c] /= s
    return k


def energy(psf):
    return psf if psf.ndim == 2 else psf.sum(axis=-1)


def remove_floor(psf, floor_radius=1900.0):
    """Per-channel median floor beyond floor_radius from the energy centroid,
    subtracted, clipped, renormalised. Returns (psf_clean, floors)."""
    e = energy(psf)
    ys, xs = np.indices(e.shape)
    tot = e.sum()
    cy, cx = (ys * e).sum() / tot, (xs * e).sum() / tot
    far = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2) > floor_radius
    if psf.ndim == 2:
        f = float(np.median(psf[far]))
        return normalize(np.clip(psf - f, 0, None)), [f]
    out = psf.copy()
    floors = []
    for c in range(psf.shape[-1]):
        f = float(np.median(psf[..., c][far]))
        floors.append(f)
        out[..., c] = np.clip(psf[..., c] - f, 0, None)
    return normalize(out), floors


def centroid(e):
    ys, xs = np.indices(e.shape)
    t = e.sum()
    return (xs * e).sum() / t, (ys * e).sum() / t  # (cx, cy)


def center_crop(psf, size):
    """Same rule as psf_crop_and_viz.center_crop: crop on the rounded energy
    centroid, so the centroid lands at index size//2 (crop is NOT renormalised
    here; callers renormalise)."""
    cx, cy = centroid(energy(psf))
    cx, cy = int(round(cx)), int(round(cy))
    half = size // 2
    pad = half + 5
    if psf.ndim == 2:
        p = np.pad(psf, pad)
    else:
        p = np.pad(psf, ((pad, pad), (pad, pad), (0, 0)))
    cx += pad
    cy += pad
    return p[cy - half:cy + half, cx - half:cx + half]
