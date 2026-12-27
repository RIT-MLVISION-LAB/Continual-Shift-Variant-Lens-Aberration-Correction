"""
I7: classical oracle baselines on the fixed sets (CPU only).

  1. Tune Wiener lambda (and RL iterations with --rl) per level on val50 (oracle PSF).
  2. Test100 diagonals: Wiener_f<k> and RL_f<k> on level k with the measured PSF.
  3. Test100 empirical 9x9 Wiener cross-matrix: kernel of level i (with lambda_i)
     applied to level-j images. The diagonal is the oracle; off-diagonals are the
     classical analogue of the deep transfer matrix (and the H2 predictor).

Rows go to the same long CSV format as tools/test_defocus.py, so the classical
rows sit next to the deep rows in one table. Tuned parameters -> <out>.params.json.
Any tuned value at the edge of its grid is flagged.

From the repo root (RL dominates the runtime; ~25 core-hours at 1280 iterations):
    python tools/classical_eval.py --out_csv results/wave2/classical_matrix.csv --workers 32 --rl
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
from physics.classical import Canvas, grad_energy, otf, richardson_lucy, srgb_to_linear, to8, wiener  # noqa: E402
from physics.psf_bank import load_bank  # noqa: E402

LEVELS = [f'f{k}' for k in range(9)]
LAMS = np.logspace(-7, 1, 33)
RL_ITERS = [10, 20, 40, 80, 160, 320, 640, 1280]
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


def _canvas(lq_path):
    return Canvas(srgb_to_linear(read_rgb(lq_path).astype(np.float64) / 255.0), G['k'])


def job_tune(a):
    """(level idx, lq path, gt path, do_rl) -> PSNR per lambda (and per RL checkpoint)."""
    li, lq, gtp, do_rl = a
    gt = read_rgb(gtp)
    cv = _canvas(lq)
    Hs, D2 = _otfs(li, cv.shape)
    pw = [psnr(gt, to8(wiener(cv, Hs, lam, D2)), data_range=255) for lam in LAMS]
    pr = []
    if do_rl:
        res = richardson_lucy(cv, Hs, RL_ITERS)
        pr = [psnr(gt, to8(res[n]), data_range=255) for n in RL_ITERS]
    return li, pw, pr


def job_test(a):
    """(test level idx j, lq path, gt path, lams per kernel, rl iters or None, cross, ssim_cross)."""
    j, lq, gtp, lams, rl_it, cross, ssim_cross = a
    gt = read_rgb(gtp)
    cv = _canvas(lq)
    out = {}
    for i in (range(len(lams)) if cross else [j]):
        Hs, D2 = _otfs(i, cv.shape)
        r = to8(wiener(cv, Hs, lams[i], D2))
        s = ssim(gt, r, data_range=255, channel_axis=2) if (i == j or ssim_cross) else np.nan
        out[('wiener', i)] = (psnr(gt, r, data_range=255), s)
    if rl_it:
        Hs, _ = _otfs(j, cv.shape)
        r = to8(richardson_lucy(cv, Hs, [rl_it[j]])[rl_it[j]])
        out[('rl', j)] = (psnr(gt, r, data_range=255), ssim(gt, r, data_range=255, channel_axis=2))
    return j, out


def pairs(base, lvl):
    files = sorted(glob(os.path.join(base, lvl, 'input_crops', '*.png')))
    assert files, f'no images under {os.path.join(base, lvl)}'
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
    ap.add_argument('--ssim-cross', action='store_true', help='SSIM for off-diagonal cells too (slower)')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--out_csv', required=True)
    args = ap.parse_args()

    L = args.levels
    bank = load_bank(args.psf_dir, L, args.psf_size, args.psf_channel_order)
    pool = Pool(args.workers, initializer=_init, initargs=(bank, args.psf_size))

    # 1) tuning on val50
    vbase = os.path.join(args.data_root, 'val')
    jobs = [(i, lq, gt, args.rl) for i, lvl in enumerate(L) for lq, gt in pairs(vbase, lvl)]
    acc_w = np.zeros((len(L), len(LAMS)))
    acc_r = np.zeros((len(L), len(RL_ITERS)))
    cnt = np.zeros(len(L))
    for i, pw, pr in pool.imap_unordered(job_tune, jobs, chunksize=2):
        acc_w[i] += pw
        cnt[i] += 1
        if pr:
            acc_r[i] += pr
    acc_w /= cnt[:, None]
    lams = [float(LAMS[np.argmax(acc_w[i])]) for i in range(len(L))]
    params = {'lambda': dict(zip(L, lams)), 'val_psnr_wiener': dict(zip(L, acc_w.max(1).round(3).tolist()))}
    for i, lvl in enumerate(L):
        edge = ' (AT GRID EDGE)' if np.argmax(acc_w[i]) in (0, len(LAMS) - 1) else ''
        print(f'val {lvl}: Wiener best lambda {lams[i]:.2e}{edge} -> {acc_w[i].max():.2f} dB')
    rl_it = None
    if args.rl:
        acc_r /= cnt[:, None]
        rl_it = [RL_ITERS[int(np.argmax(acc_r[i]))] for i in range(len(L))]
        params['rl_iters'] = dict(zip(L, rl_it))
        params['val_psnr_rl'] = dict(zip(L, acc_r.max(1).round(3).tolist()))
        for i, lvl in enumerate(L):
            edge = ' (AT GRID EDGE)' if np.argmax(acc_r[i]) == len(RL_ITERS) - 1 else ''
            print(f'val {lvl}: RL best iterations {rl_it[i]}{edge} -> {acc_r[i].max():.2f} dB')

    # 2) + 3) test100
    tbase = os.path.join(args.data_root, 'test')
    jobs = [(j, lq, gt, lams, rl_it, not args.no_cross, args.ssim_cross)
            for j, lvl in enumerate(L) for lq, gt in pairs(tbase, lvl)]
    agg = {}
    for j, out in pool.imap_unordered(job_test, jobs, chunksize=2):
        for (kind, i), v in out.items():
            agg.setdefault((kind, i, j), []).append(v)
    pool.close()

    rows = []
    for (kind, i, j), vals in sorted(agg.items()):
        v = np.array(vals, dtype=float)
        tag = f'{"Wiener" if kind == "wiener" else "RL"}_{L[i]}'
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

    diag = {r[2]: r[5] for r in rows if r[0] == f'Wiener_{r[2]}'}
    print('\ntest100 Wiener oracle diagonal: ' + ', '.join(f'{k} {v}' for k, v in diag.items()))
    if rl_it:
        print('test100 RL oracle diagonal:     ' + ', '.join(f'{r[2]} {r[5]}' for r in rows if r[1] == 'rl'))
    print(f'{len(rows)} rows -> {args.out_csv}')


if __name__ == '__main__':
    main()
