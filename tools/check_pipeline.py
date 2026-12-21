"""
G0 check 1: the on-the-fly torch pipeline reproduces the offline
psf-processing/psf_convolve.py output (192 PSF, noise off) within 1 LSB in the
interior, and the half-pixel/one-pixel anchor is right (a shifted comparison
must be clearly worse). Also reports degradation throughput at the training
batch shape, to confirm the GPU blur is not a bottleneck.

    PYTHONPATH=.:restormer python tools/check_pipeline.py \
        --image datasets/DIV2K/DIV2K_valid_HR/0801.png \
        --psf-dir psf-processing/multifocus_psfs/psf_192 --psf-size 192 --level f8
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'psf-processing'))
from psf_convolve import blur_image, prep_psf  # noqa: E402
from physics.degrade import DefocusDegrader  # noqa: E402
from physics.psf_bank import load_bank  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True)
    ap.add_argument('--psf-dir', required=True)
    ap.add_argument('--psf-size', type=int, default=192)
    ap.add_argument('--level', default='f8')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    k = args.psf_size

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)  # BGR, as psf_convolve reads it
    psf = np.load(os.path.join(args.psf_dir, f'psf_{args.level}_{k}.npy')).astype(np.float64)
    ref = np.round(blur_image(img.astype(np.float64) / 255.0, prep_psf(psf, 3)) * 255.0)

    deg = DefocusDegrader(load_bank(args.psf_dir, [args.level], k, 'bgr'), noise=None).to(args.device)
    x = torch.from_numpy(img[..., ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(args.device)
    lq, _ = deg(x, torch.tensor([0], device=args.device))  # whole image: valid output is (H-k) x (W-k)
    new = (lq[0].permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255.0).round()
    H, W = new.shape[:2]
    o = k // 2
    d = np.abs(new - ref[o:o + H, o:o + W])
    print(f'interior {H}x{W}: max |diff| = {d.max():.0f} LSB, mean = {d.mean():.4f}, frac != 0 = {(d > 0).mean():.2e}')
    ds = np.abs(new[:-1, :-1] - ref[o + 1:o + H, o + 1:o + W])
    print(f'control, GT grid shifted by one pixel: max |diff| = {ds.max():.0f} LSB, mean = {ds.mean():.4f}')
    print('G0 pipeline check:', 'PASS' if d.max() <= 1 else 'FAIL')

    if args.device.startswith('cuda'):
        bank = torch.rand(9, 3, 128, 128)
        bank /= bank.sum((2, 3), keepdim=True)
        deg = DefocusDegrader(bank, noise=(4e-3, 2e-5)).to(args.device)
        gt = torch.rand(6, 3, 352, 352, device=args.device)
        ids = torch.randint(9, (6,), device=args.device)
        for _ in range(5):
            deg(gt, ids)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(100):
            deg(gt, ids)
        torch.cuda.synchronize()
        print(f'degradation of a 6x3x352x352 batch: {(time.time() - t) * 10:.2f} ms')


if __name__ == '__main__':
    main()
