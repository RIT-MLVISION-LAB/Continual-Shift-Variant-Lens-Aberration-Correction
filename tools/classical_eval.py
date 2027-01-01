"""
I7: classical oracle baselines on the fixed sets (CPU only), boundary-aware.

  1. Tune the Tikhonov lambda (and RL iterations with --rl) per level on val50 (oracle PSF).
  2. Test diagonals: Tik_f<k> and RL_f<k> on level k with its measured PSF (all test images).
  3. Test 9x9 Tikhonov cross-matrix: kernel of level i (with lambda_i) applied to level-j
     images -- the classical analogue of the deep transfer matrix and the H2 predictor.

Both solvers estimate the object on a canvas larger than the observed crop and fit only
the observed pixels (physics/classical.py), so no boundary content is invented. Tuned
values at the edge of their grid are flagged. Rows use the long CSV format of
tools/test_defocus.py; tuned parameters go to <out>.params.json.

The masked solvers are iterative, so tuning, the off-diagonal cells and RL use image
subsets (--tune-images, --cross-images, --rl-tune-images, --rl-images; deterministic, evenly
spaced). The Tikhonov diagonal always uses every test image. Noise-free RL converges slowly
(thousands of iterations), which is why it gets its own, smaller subsets.

From the repo root:
    python tools/classical_eval.py --out_csv results/wave3/classical_matrix.csv --workers 32 --rl
    # renderer check: Tikhonov with each level's leave-one-out predicted kernel, diagonal only
    python tools/classical_eval.py --psf-dir psfs/rendered_lopo --no-cross --out_csv results/phase2/tik_rendered_lopo.csv
"""
import argparse
import csv
import json
import os
import sys
from glob import glob
from multiprocessing import Pool

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.classical import (Problem, grad_energy, otf, richardson_lucy_masked,  # noqa: E402
                               srgb_to_linear, tikhonov_masked, to8)
from physics.psf_bank import load_bank  # noqa: E402

LEVELS = [f'f{k}' for k in range(9)]
LAMS = np.logspace(-6, 0, 13)
RL_ITERS = [160, 320, 640, 1280, 2560, 5120]
G = {}  # per-worker globals


def read_rgb(p):
    return cv2.imread(p, cv2.IMREAD_COLOR)[..., ::-1]


def _init(bank, k):
    G['bank'], G['k'], G['otf'], G['D2'] = bank, k, {}, {}


def _otfs(i, shape):
    key = (i, shape)
    if key not in G['otf']:
        G['otf'][key] = [otf(G['bank'][i, ch].astype(np.float64), shape) for ch in range(3)]
    if shape not in G['D2']:
        G['D2'][shape] = grad_energy(shape)
    return G['otf'][key], G['D2'][shape]


def _problem(lq_path):
    return Problem(srgb_to_linear(read_rgb(lq_path).astype(np.float64) / 255.0), G['k'])


def job_tune(a):
    """(level idx, lq path, gt path, do_rl) -> PSNR per lambda (and per RL checkpoint)."""
    li, lq, gtp, do_rl = a
    gt = read_rgb(gtp)
    pb = _problem(lq)
    Hs, D2 = _otfs(li, pb.shape)
    pt = [psnr(gt, to8(tikhonov_masked(pb, Hs, lam, D2)), data_range=255) for lam in LAMS]
    pr = []
    if do_rl:
        res = richardson_lucy_masked(pb, Hs, RL_ITERS)
        pr = [psnr(gt, to8(res[n]), data_range=255) for n in RL_ITERS]
    return li, pt, pr


def job_test(a):
    """(test level j, lq, gt, lams, rl iters or None, kernels to apply) -> {(kind, i): (psnr, ssim)}."""
    j, lq, gtp, lams, rl_it, kernels = a
    gt = read_rgb(gtp)
    pb = _problem(lq)
    out = {}
    for i in kernels:
        Hs, D2 = _otfs(i, pb.shape)
        r = to8(tikhonov_masked(pb, Hs, lams[i], D2))
        s = ssim(gt, r, data_range=255, channel_axis=2) if i == j else np.nan
        out[('tik', i)] = (psnr(gt, r, data_range=255), s)
    if rl_it:
        Hs, _ = _otfs(j, pb.shape)
        r = to8(richardson_lucy_masked(pb, Hs, [rl_it[j]])[rl_it[j]])
        out[('rl', j)] = (psnr(gt, r, data_range=255), ssim(gt, r, data_range=255, channel_axis=2))
    return j, out


def pairs(base, lvl, n=None):
    files = sorted(glob(os.path.join(base, lvl, 'input_crops', '*.png')))
    assert files, f'no images under {os.path.join(base, lvl)}'
    if n and n < len(files):
        files = [files[int(i * len(files) / n)] for i in range(n)]
    return [(f, os.path.join(base, 'shared', 'target_crops', os.path.basename(f))) for f in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='datasets/defocus128')
    ap.add_argument('--psf-dir', default='psfs/psf_128')
    ap.add_argument('--psf-size', type=int, default=128)
    ap.add_argument('--psf-channel-order', default='bgr')
    ap.add_argument('--levels', nargs='+', default=LEVELS)
    ap.add_argument('--rl', action='store_true')
    ap.add_argument('--no-cross', action='store_true')
    ap.add_argument('--tune-images', type=int, default=20, help='val images per level used for tuning')
    ap.add_argument('--cross-images', type=int, default=30, help='test images per off-diagonal cell')
    ap.add_argument('--rl-tune-images', type=int, default=10, help='val images per level for RL tuning')
    ap.add_argument('--rl-images', type=int, default=30, help='test images per level for the RL diagonal')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--out_csv', required=True)
    args = ap.parse_args()

    L = args.levels
    bank = load_bank(args.psf_dir, L, args.psf_size, args.psf_channel_order)
    pool = Pool(args.workers, initializer=_init, initargs=(bank, args.psf_size))

    # 1) tuning on val50
    vbase = os.path.join(args.data_root, 'val')
    jobs = []
    for i, lvl in enumerate(L):
        rl_set = set(p[0] for p in pairs(vbase, lvl, args.rl_tune_images)) if args.rl else set()
        jobs += [(i, lq, gt, lq in rl_set) for lq, gt in pairs(vbase, lvl, args.tune_images)]
    acc_t = np.zeros((len(L), len(LAMS)))
    acc_r = np.zeros((len(L), len(RL_ITERS)))
    cnt = np.zeros(len(L))
    cnt_r = np.zeros(len(L))
    for i, pt, pr in pool.imap_unordered(job_tune, jobs, chunksize=1):
        acc_t[i] += pt
        cnt[i] += 1
        if pr:
            acc_r[i] += pr
            cnt_r[i] += 1
    acc_t /= cnt[:, None]
    lams = [float(LAMS[np.argmax(acc_t[i])]) for i in range(len(L))]
    params = {'lambda': dict(zip(L, lams)), 'val_psnr_tik': dict(zip(L, acc_t.max(1).round(3).tolist())),
              'tune_images': args.tune_images, 'cross_images': args.cross_images,
              'rl_tune_images': args.rl_tune_images, 'rl_images': args.rl_images}
    for i, lvl in enumerate(L):
        edge = ' (AT GRID EDGE)' if np.argmax(acc_t[i]) in (0, len(LAMS) - 1) else ''
        print(f'val {lvl}: Tikhonov best lambda {lams[i]:.2e}{edge} -> {acc_t[i].max():.2f} dB')
    rl_it = None
    if args.rl:
        acc_r /= cnt_r[:, None]
        rl_it = [RL_ITERS[int(np.argmax(acc_r[i]))] for i in range(len(L))]
        params['rl_iters'] = dict(zip(L, rl_it))
        params['val_psnr_rl'] = dict(zip(L, acc_r.max(1).round(3).tolist()))
        for i, lvl in enumerate(L):
            edge = ' (AT GRID EDGE)' if np.argmax(acc_r[i]) == len(RL_ITERS) - 1 else ''
            print(f'val {lvl}: RL best iterations {rl_it[i]}{edge} -> {acc_r[i].max():.2f} dB')

    # 2) diagonals on every test image; 3) off-diagonal cells on an evenly spaced subset
    tbase = os.path.join(args.data_root, 'test')
    jobs = []
    for j, lvl in enumerate(L):
        allp = pairs(tbase, lvl)
        cross = set(p[0] for p in pairs(tbase, lvl, args.cross_images)) if not args.no_cross else set()
        rl_set = set(p[0] for p in pairs(tbase, lvl, args.rl_images)) if rl_it else set()
        for lq, gt in allp:
            kernels = [j] + ([i for i in range(len(L)) if i != j] if lq in cross else [])
            jobs.append((j, lq, gt, lams, rl_it if lq in rl_set else None, kernels))
    agg = {}
    for j, out in pool.imap_unordered(job_test, jobs, chunksize=1):
        for (kind, i), v in out.items():
            agg.setdefault((kind, i, j), []).append(v)
    pool.close()

    rows = []
    for (kind, i, j), vals in sorted(agg.items()):
        v = np.array(vals, dtype=float)
        tag = f'{"Tik" if kind == "tik" else "RL"}_{L[i]}'
        s = np.nanmean(v[:, 1]) if not np.all(np.isnan(v[:, 1])) else float('nan')
        rows.append((tag, kind, L[j], 'test', f'{v[:, 0].mean():.4f}', f'{s:.4f}', len(v)))
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    new = not os.path.exists(args.out_csv)
    with open(args.out_csv, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['tag', 'arch', 'test_level', 'split', 'psnr', 'ssim', 'n'])
        w.writerows(rows)
    with open(os.path.splitext(args.out_csv)[0] + '.params.json', 'w') as fh:
        json.dump(params, fh, indent=2)

    print('\ntest Tikhonov oracle diagonal: ' + ', '.join(f'{r[2]} {r[4]}' for r in rows if r[0] == f'Tik_{r[2]}'))
    if rl_it:
        print('test RL oracle diagonal:       ' + ', '.join(f'{r[2]} {r[4]}' for r in rows if r[1] == 'rl'))
    print(f'{len(rows)} rows -> {args.out_csv}')


if __name__ == '__main__':
    main()
