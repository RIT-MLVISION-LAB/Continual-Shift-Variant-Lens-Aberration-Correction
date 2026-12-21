"""
I1: measured PSF bank at the working scale (D-scale).

768 native crop -> uniform x6 block average -> 128 px, per-channel sum = 1.
The same `prepare` entry point accepts rendered PSFs later (Phase 2), so the
measured and rendered banks go through one code path.

Centring: the 768 crop puts the energy centroid at index 384, so after x6 the
centroid sits at 63.5 while the convolution anchor is (k-1)//2 = 63. This is the
same half-pixel convention as the old 192 bank (centroid 95.5, anchor 95); it is
part of the kernel, so restorers and Wiener see it consistently.

Channel order on disk follows the capture (see physics/psf_capture.py). The
training/eval code works in RGB, so load_bank(..., channel_order='bgr') flips.

Build (from the repo root):
    python physics/psf_bank.py --in-dir psf-processing/multifocus_psfs/remerged \
        --out-dir psf-processing/multifocus_psfs/psf_128 --factor 6 \
        --compare-dir psf-processing/multifocus_psfs/psf_192
"""
import argparse
import os

import numpy as np

LEVELS = [f'f{k}' for k in range(9)]


def block_average(psf, factor):
    h, w = psf.shape[:2]
    assert h % factor == 0 and w % factor == 0, f'{psf.shape} not divisible by {factor}'
    c = psf.shape[2] if psf.ndim == 3 else 1
    p = psf.reshape(h // factor, factor, w // factor, factor, c).mean(axis=(1, 3))
    return p if psf.ndim == 3 else p[..., 0]


def normalize(psf):
    psf = np.clip(psf.astype(np.float64), 0, None)
    if psf.ndim == 2:
        return psf / psf.sum()
    return psf / psf.reshape(-1, psf.shape[-1]).sum(0)


def prepare(psf, factor=6):
    """Native (or rendered native-pitch) PSF -> working-scale normalised PSF."""
    return normalize(block_average(psf, factor))


def ee_radius(psf, frac=0.90):
    """Encircled-energy radius (px) about the energy centroid, channels summed."""
    e = psf if psf.ndim == 2 else psf.sum(-1)
    e = e / e.sum()
    ys, xs = np.indices(e.shape)
    cy, cx = (ys * e).sum(), (xs * e).sum()
    r = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2).ravel()
    o = np.argsort(r)
    cum = np.cumsum(e.ravel()[o])
    return float(r[o][min(np.searchsorted(cum, frac), r.size - 1)])


def load_bank(psf_dir, levels, size, channel_order='bgr'):
    """-> float32 array [L, 3, k, k] in RGB order, each channel summing to 1."""
    out = []
    for lvl in levels:
        p = np.load(os.path.join(psf_dir, f'psf_{lvl}_{size}.npy')).astype(np.float64)
        if p.ndim == 2:
            p = np.repeat(p[..., None], 3, -1)
        if channel_order == 'bgr':
            p = p[..., ::-1]
        out.append(normalize(p).transpose(2, 0, 1))
    return np.ascontiguousarray(np.stack(out), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--in-dir', required=True, help='holds psf_f<k>_clean_crop_768.npy')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--levels', nargs='+', default=LEVELS)
    ap.add_argument('--src-size', type=int, default=768)
    ap.add_argument('--factor', type=int, default=6)
    ap.add_argument('--compare-dir', default=None, help='old psf_192 bank, for the ee90 ratio check')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    size = args.src_size // args.factor
    print(f'{args.src_size} / {args.factor} -> {size} px  (effective pixel {2 * args.factor} um)')
    for lvl in args.levels:
        src = np.load(os.path.join(args.in_dir, f'psf_{lvl}_clean_crop_{args.src_size}.npy'))
        p = prepare(src, args.factor)
        np.save(os.path.join(args.out_dir, f'psf_{lvl}_{size}.npy'), p.astype(np.float32))
        sums = p.reshape(-1, p.shape[-1]).sum(0) if p.ndim == 3 else [p.sum()]
        msg = f'  {lvl}: sums {np.round(sums, 6).tolist()}  ee90 {ee_radius(p):5.1f}  ee99 {ee_radius(p, .99):5.1f}'
        if args.compare_dir:
            old = np.load(os.path.join(args.compare_dir, f'psf_{lvl}_192.npy'))
            r = ee_radius(p) / ee_radius(old)
            msg += f'  | ee90 ratio vs 192: {r:.3f} (expect ~0.667)'
        print(msg)


if __name__ == '__main__':
    main()
