"""
Cross-level evaluation on the fixed sets written by tools/make_eval_sets.py.
Any architecture registered in basicsr/models/archs works (built from the
config's network_g). PSNR/SSIM on the 8-bit output, full 512 crop, RGB.

One row per (model, test level), appended to a long-format CSV
    tag, arch, test_level, split, group, psnr, ssim, n
`--baseline` scores the degraded input itself (no model) -- the reference row.

Run from restormer/:
    python ../tools/test_defocus.py --config ../configs/defocus/pilot/P_Expert_f4_Restormer.yml \
        --weights experiments/P_Expert_f4_Restormer/models/net_g_latest.pth --tag P_f4 \
        --split test --group Defocus128 --out_csv ../results/g0/test_matrix.csv
    python ../tools/test_defocus.py --baseline --split test --group Defocus128 \
        --out_csv ../results/g0/test_matrix.csv
"""
import argparse
import csv
import os
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from basicsr.models.archs import define_network

LEVELS = [f'f{k}' for k in range(9)]


def build_model(config, weights):
    with open(config) as f:
        net_opt = yaml.safe_load(f)['network_g']
    arch = net_opt['type']
    net = define_network(dict(net_opt))
    ckpt = torch.load(weights, map_location='cpu')
    state = ckpt['params_ema'] if 'params_ema' in ckpt else ckpt['params']
    net.load_state_dict({k.replace('module.', ''): v for k, v in state.items()}, strict=True)
    n_par = sum(p.numel() for p in net.parameters())
    print(f'[{arch}] {n_par / 1e6:.2f} M params, loaded {weights}')
    return net, arch


def read_rgb(p):
    return cv2.imread(p, cv2.IMREAD_COLOR)[..., ::-1]


@torch.no_grad()
def restore(net, img8, factor=8):
    x = torch.from_numpy(img8.astype(np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
    h, w = x.shape[-2:]
    x = F.pad(x, (0, (-w) % factor, 0, (-h) % factor), 'reflect')
    out = net(x)
    out = out[-1] if isinstance(out, (list, tuple)) else out
    out = out[..., :h, :w].clamp(0, 1)
    return (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config')
    ap.add_argument('--weights')
    ap.add_argument('--baseline', action='store_true')
    ap.add_argument('--tag')
    ap.add_argument('--data_root', default='./Motion_Deblurring/Datasets')
    ap.add_argument('--split', default='test')
    ap.add_argument('--group', default='Defocus128')
    ap.add_argument('--test_levels', nargs='+', default=LEVELS)
    ap.add_argument('--save_images', action='store_true')
    ap.add_argument('--result_dir', default='../results/images')
    ap.add_argument('--out_csv', required=True)
    args = ap.parse_args()

    if args.baseline:
        net, arch, tag = None, 'none', args.tag or 'input'
    else:
        net, arch = build_model(args.config, args.weights)
        net.cuda().eval()
        tag = args.tag
    base = os.path.join(args.data_root, args.split, args.group)
    gt_dir = os.path.join(base, 'shared', 'target_crops')

    rows = []
    for lvl in args.test_levels:
        files = sorted(glob(os.path.join(base, lvl, 'input_crops', '*.png')))
        assert files, f'no images in {os.path.join(base, lvl, "input_crops")}'
        save_dir = os.path.join(args.result_dir, args.split, args.group, tag, lvl) if args.save_images else None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        ps, ss = [], []
        for f in tqdm(files, leave=False, desc=f'{tag}/{lvl}'):
            lq = read_rgb(f)
            out = lq if net is None else restore(net, lq)
            gt = read_rgb(os.path.join(gt_dir, os.path.basename(f)))
            ps.append(psnr(gt, out, data_range=255))
            ss.append(ssim(gt, out, data_range=255, channel_axis=2))
            if save_dir:
                cv2.imwrite(os.path.join(save_dir, os.path.basename(f)), out[..., ::-1])
        p, s = float(np.mean(ps)), float(np.mean(ss))
        print(f'{tag:28} | {lvl} | PSNR {p:7.4f} | SSIM {s:.4f} | n={len(ps)}')
        rows.append((tag, arch, lvl, args.split, args.group, f'{p:.4f}', f'{s:.4f}', len(ps)))

    new = not os.path.exists(args.out_csv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['tag', 'arch', 'test_level', 'split', 'group', 'psnr', 'ssim', 'n'])
        w.writerows(rows)
    print(f'appended {len(rows)} rows -> {args.out_csv}')


if __name__ == '__main__':
    main()
