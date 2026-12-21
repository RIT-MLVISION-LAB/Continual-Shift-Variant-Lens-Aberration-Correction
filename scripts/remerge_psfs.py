"""
I1a: re-merge all nine defocus levels from the raw brackets.

For each level this writes
    psf_f<k>_merged.npy            uncropped native merge, before floor removal (for the Phase-2 fit)
    psf_f<k>_clean.npy             uncropped, floor removed
    psf_f<k>_clean_crop_768.npy    768 crop on the energy centroid, renormalised (dataset source)
and one remerge_manifest.json with exposure lists, frame counts, floors,
centroids, frame type and the energy fraction kept by the 768 crop.

Acceptance (--check-192): x4 area-resize of each new 768 crop vs the committed
psf_192 bank -> per-level NCC (> 0.99) and ee90 difference (< 0.5 px).

Usage (from the repo root):
    python scripts/remerge_psfs.py --raw-root /path/to/psf_multifocus_sweep \
        --out-dir psf-processing/multifocus_psfs/remerged \
        --check-192 psf-processing/multifocus_psfs/psf_192
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.psf_capture import (center_crop, centroid, discover_exposures, energy,  # noqa: E402
                                 merge_bracket, normalize, remove_floor)
from physics.psf_bank import ee_radius  # noqa: E402

LEVELS = [f'f{k}' for k in range(9)]


def level_dir(raw_root, lvl):
    for name in (lvl.upper(), lvl):
        d = os.path.join(raw_root, name)
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(f'no {lvl.upper()} or {lvl} folder under {raw_root}')


def area_resize(psf, size):
    out = np.stack([cv2.resize(psf[..., c], (size, size), interpolation=cv2.INTER_AREA)
                    for c in range(psf.shape[-1])], -1)
    return normalize(np.clip(out, 0, None))


def ncc(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--raw-root', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--levels', nargs='+', default=LEVELS)
    ap.add_argument('--exposures-json', default=None,
                    help='optional {"f4": [20000, 80000, 320000], ...}; default: every exposure_<t>us folder')
    ap.add_argument('--floor-radius', type=float, default=1900.0)
    ap.add_argument('--crop', type=int, default=768)
    ap.add_argument('--check-192', default=None, help='folder with psf_f<k>_192.npy')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    override = json.load(open(args.exposures_json)) if args.exposures_json else {}
    manifest = {'raw_root': os.path.abspath(args.raw_root), 'floor_radius': args.floor_radius,
                'crop': args.crop, 'levels': {}}
    checks = []
    for lvl in args.levels:
        d = level_dir(args.raw_root, lvl)
        exps = override.get(lvl, discover_exposures(d))
        merged, info = merge_bracket(d, exps)
        clean, floors = remove_floor(merged, args.floor_radius)
        crop = center_crop(clean, args.crop)
        kept = crop.reshape(-1, crop.shape[-1]).sum(0) if crop.ndim == 3 else crop.sum()
        crop = normalize(crop)

        np.save(os.path.join(args.out_dir, f'psf_{lvl}_merged.npy'), merged.astype(np.float32))
        np.save(os.path.join(args.out_dir, f'psf_{lvl}_clean.npy'), clean.astype(np.float32))
        np.save(os.path.join(args.out_dir, f'psf_{lvl}_clean_crop_{args.crop}.npy'), crop.astype(np.float32))

        cx, cy = centroid(energy(clean))
        info.update(shape=list(merged.shape), floors=floors, centroid_xy=[float(cx), float(cy)],
                    crop_energy_kept=np.atleast_1d(kept).tolist(),
                    ee90_native_px=float(ee_radius(crop, 0.90)))
        manifest['levels'][lvl] = info
        print(f'{lvl}: exposures {exps} frames {info["frames"]} ext {info["frame_ext"]} '
              f'| crop keeps {np.round(np.atleast_1d(kept), 4).tolist()} | ee90 {info["ee90_native_px"]:.1f} px')

        if args.check_192:
            ref = np.load(os.path.join(args.check_192, f'psf_{lvl}_192.npy')).astype(np.float64)
            new = area_resize(crop, ref.shape[0])
            r_ncc = [ncc(new[..., c], ref[..., c]) for c in range(ref.shape[-1])]
            d_ee = ee_radius(new, 0.90) - ee_radius(ref, 0.90)
            ok = min(r_ncc) > 0.99 and abs(d_ee) < 0.5
            checks.append((lvl, r_ncc, d_ee, ok))

    with open(os.path.join(args.out_dir, 'remerge_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f'manifest -> {os.path.join(args.out_dir, "remerge_manifest.json")}')

    if checks:
        print('\nI1a acceptance vs committed psf_192 (NCC per channel > 0.99, |d ee90| < 0.5 px):')
        for lvl, r, d, ok in checks:
            print(f'  {lvl}: NCC {np.round(r, 4).tolist()}  d_ee90 {d:+.2f} px  {"PASS" if ok else "FAIL"}')
        print('ALL PASS' if all(c[3] for c in checks) else 'SOME LEVELS FAIL -- check exposures / floor radius')


if __name__ == '__main__':
    main()
