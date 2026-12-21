"""
Write the fixed validation / test sets with the SAME degradation code used for
training (physics/degrade.py), with a fixed noise seed per (split, level, image).

Layout (what Dataset_PairedImage and tools/test_defocus.py read):
    <out_root>/<split>/<group>/shared/target_crops/<stem>.png
    <out_root>/<split>/<group>/<level>/input_crops/<stem>.png
    <out_root>/<split>/<group>/manifest.json

Each image contributes its centre `crop` (default 512). The blur uses the real
surrounding content (a centre crop of crop + k), so there is no boundary model.
Images too small for crop + k (Kodak: 768x512) get the largest multiple of 8
that fits; the manifest records it.

Examples (from restormer/):
    # 50-image validation set (carved from DIV2K train)
    python ../tools/make_eval_sets.py --src ../datasets/DIV2K/DIV2K_train_HR \
        --list ../splits/div2k_val50.txt --split val --group Defocus128 \
        --psf-dir ../psf-processing/multifocus_psfs/psf_128 --noise ../configs/defocus/noise.json
    # reported test set (DIV2K val)
    python ../tools/make_eval_sets.py --src ../datasets/DIV2K/DIV2K_valid_HR \
        --list ../splits/div2k_test100.txt --split test --group Defocus128 \
        --psf-dir ../psf-processing/multifocus_psfs/psf_128 --noise ../configs/defocus/noise.json
"""
import argparse
import json
import os
import sys
import zlib

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.degrade import DefocusDegrader, load_noise  # noqa: E402
from physics.psf_bank import load_bank  # noqa: E402

LEVELS = [f'f{k}' for k in range(9)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--src', required=True, help='folder of clean images')
    ap.add_argument('--list', default=None, help='optional file of stems to use (default: all .png)')
    ap.add_argument('--out-root', default='./Motion_Deblurring/Datasets')
    ap.add_argument('--split', required=True, help='val | test | kodak24 | urban100 ...')
    ap.add_argument('--group', default='Defocus128')
    ap.add_argument('--psf-dir', required=True)
    ap.add_argument('--psf-size', type=int, default=128)
    ap.add_argument('--psf-channel-order', default='bgr')
    ap.add_argument('--levels', nargs='+', default=LEVELS)
    ap.add_argument('--noise', default='none', help="noise.json path or 'none'")
    ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    if args.list:
        stems = [ln.strip() for ln in open(args.list) if ln.strip()]
        files = [os.path.join(args.src, s + '.png') for s in stems]
    else:
        files = sorted(os.path.join(args.src, f) for f in os.listdir(args.src)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')))
    k = args.psf_size
    noise = load_noise(args.noise)
    deg = DefocusDegrader(load_bank(args.psf_dir, args.levels, k, args.psf_channel_order),
                          noise=noise).to(args.device)

    base = os.path.join(args.out_root, args.split, args.group)
    gt_dir = os.path.join(base, 'shared', 'target_crops')
    os.makedirs(gt_dir, exist_ok=True)
    for lvl in args.levels:
        os.makedirs(os.path.join(base, lvl, 'input_crops'), exist_ok=True)

    crops = {}
    for f in tqdm(files, desc=f'{args.split}/{args.group}'):
        stem = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        out = min(args.crop, (min(h, w) - k) // 8 * 8)
        n = out + k
        y0, x0 = (h - n) // 2, (w - n) // 2
        region = img[y0:y0 + n, x0:x0 + n, ::-1].astype(np.float32) / 255.0
        x = torch.from_numpy(region.copy()).permute(2, 0, 1)[None].to(args.device)
        crops[stem] = out
        gt = None
        for li, lvl in enumerate(args.levels):
            g = torch.Generator(device=args.device)
            g.manual_seed(args.seed ^ zlib.crc32(f'{args.split}/{lvl}/{stem}'.encode()))
            lq, gt = deg(x, torch.tensor([li], device=args.device), generator=g)
            lq8 = (lq[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            cv2.imwrite(os.path.join(base, lvl, 'input_crops', stem + '.png'), lq8[..., ::-1])
        gt8 = (gt[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        cv2.imwrite(os.path.join(gt_dir, stem + '.png'), gt8[..., ::-1])

    manifest = dict(src=os.path.abspath(args.src), list=args.list, psf_dir=os.path.abspath(args.psf_dir),
                    psf_size=k, psf_channel_order=args.psf_channel_order, levels=args.levels,
                    noise=noise, seed=args.seed, crop=args.crop, crops_used=crops)
    with open(os.path.join(base, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2)
    small = {s: c for s, c in crops.items() if c != args.crop}
    print(f'{len(files)} images x {len(args.levels)} levels -> {base}'
          + (f'  ({len(small)} images used a smaller crop, see manifest)' if small else ''))


if __name__ == '__main__':
    main()
