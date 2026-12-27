"""
Re-merge all nine defocus levels from the raw brackets (I1a).

For each level this writes
    psf_f<k>_merged.npy            uncropped native merge, before floor removal (Phase-2 fit)
    psf_f<k>_clean.npy             uncropped, floor removed (Phase-2 fit, energy budget)
    psf_f<k>_clean_crop_768.npy    768 crop on the energy centroid, renormalised (bank source)
and remerge_manifest.json with exposure lists, frame counts, floors, centroids,
frame type and the energy fraction kept by the 768 crop. The .npy files are
large and gitignored; commit the manifest.

At Gate G0 this reproduced the original 192 bank exactly (NCC 1.000 per level).

    python scripts/remerge_psfs.py --raw-root /path/to/psf_multifocus_sweep --out-dir psfs/remerged
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.psf_bank import ee_radius  # noqa: E402
from physics.psf_capture import (center_crop, centroid, discover_exposures, energy,  # noqa: E402
                                 merge_bracket, normalize, remove_floor)

LEVELS = [f'f{k}' for k in range(9)]


def level_dir(raw_root, lvl):
    for name in (lvl.upper(), lvl):
        d = os.path.join(raw_root, name)
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(f'no {lvl.upper()} or {lvl} folder under {raw_root}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--raw-root', required=True)
    ap.add_argument('--out-dir', default='psfs/remerged')
    ap.add_argument('--levels', nargs='+', default=LEVELS)
    ap.add_argument('--exposures-json', default=None,
                    help='optional {"f4": [20000, 80000, 320000], ...}; default: every exposure_<t>us folder')
    ap.add_argument('--floor-radius', type=float, default=1900.0)
    ap.add_argument('--crop', type=int, default=768)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    override = json.load(open(args.exposures_json)) if args.exposures_json else {}
    manifest = {'raw_root': os.path.abspath(args.raw_root), 'floor_radius': args.floor_radius,
                'crop': args.crop, 'levels': {}}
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

    with open(os.path.join(args.out_dir, 'remerge_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f'manifest -> {os.path.join(args.out_dir, "remerge_manifest.json")}')


if __name__ == '__main__':
    main()
