"""
Energy budget of the uncropped PSFs: per-level, per-channel encircled energy about the
energy centroid out to large radius, and the fraction each window keeps (768 = bank
window, 1024 = fitting window). Shows whether the energy the 768 crop drops (G0: 3-27%)
is a smooth halo (accounted for by a floor/scatter term) or structured PSF.

    python scripts/psf_energy_budget.py --remerged psfs/remerged --out results/phase2/energy_budget
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.psf_capture import centroid, energy  # noqa: E402

LEVELS = [f'f{k}' for k in range(9)]
CH = ['R', 'G', 'B']


def ee_curve(p, radii, step=2):
    """Encircled energy per channel at `radii` (px), on a 2x-subsampled grid for speed."""
    cx, cy = centroid(energy(p))
    ys, xs = np.mgrid[0:p.shape[0]:step, 0:p.shape[1]:step]
    r = np.hypot(ys - cy, xs - cx).ravel()
    order = np.argsort(r)
    r = r[order]
    out = []
    for c in range(p.shape[-1]):
        e = p[::step, ::step, c].ravel()[order]
        cum = np.cumsum(e) / e.sum()
        out.append(np.interp(radii, r, cum))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--remerged', default='psfs/remerged')
    ap.add_argument('--channel-order', default='bgr')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    radii = np.arange(0, 1601, 8)
    res = {}
    curves = {}
    for lvl in LEVELS:
        p = np.load(os.path.join(args.remerged, f'psf_{lvl}_clean.npy')).astype(np.float64)
        if args.channel_order == 'bgr':
            p = p[..., ::-1]
        ee = ee_curve(p, radii)
        curves[lvl] = ee
        at = lambda r: ee[:, np.searchsorted(radii, r)].round(4).tolist()
        res[lvl] = {'ee_r384': at(384), 'ee_r512': at(512), 'ee_r768': at(768), 'ee_r1200': at(1200),
                    'r90_px': [float(np.interp(0.9, ee[c], radii)) for c in range(3)],
                    'r99_px': [float(np.interp(0.99, ee[c], radii)) for c in range(3)]}
        print(f'{lvl}: EE(RGB) inside r=384 {res[lvl]["ee_r384"]}  r=512 {res[lvl]["ee_r512"]}  '
              f'r=768 {res[lvl]["ee_r768"]} | r90 {np.round(res[lvl]["r90_px"], 0).tolist()} '
              f'r99 {np.round(res[lvl]["r99_px"], 0).tolist()}')
    with open(os.path.join(args.out, 'energy_budget.json'), 'w') as f:
        json.dump(res, f, indent=2)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    cmap = plt.get_cmap('viridis')
    for c, ax in enumerate(axes):
        for i, lvl in enumerate(LEVELS):
            ax.plot(radii, curves[lvl][c], color=cmap(i / 8), lw=1.2, label=lvl)
        for r in (384, 512):
            ax.axvline(r, color='#888888', lw=0.8, ls=':')
        ax.set_title(f'{CH[c]} channel', fontsize=10)
        ax.set_xlabel('radius from centroid (native px, 2 um)')
        ax.grid(alpha=0.2)
    axes[0].set_ylabel('encircled energy')
    axes[-1].legend(fontsize=7, ncol=3, loc='lower right')
    fig.text(0.01, 0.01, 'dotted: 768 bank window (r=384) and 1024 fitting window (r=512)', fontsize=7, color='#555555')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(args.out, 'energy_budget.png'), dpi=160)
    print(f'-> {args.out}/energy_budget.json, energy_budget.png')


if __name__ == '__main__':
    main()
