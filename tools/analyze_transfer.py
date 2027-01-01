"""
I8': transfer analysis for the defocus family (replaces analyze_matrix.py / psf_angular.py).

Inputs: the deep test CSV from tools/test_defocus.py (tags <tier>_f<k> for
experts, `input` for the blurred baseline), optionally the classical CSV from
tools/classical_eval.py, and the PSF bank.

Reports
  * gain over input G[i, j] = expert i on level j - input j, and transfer
    T[i, j] = expert i on j - expert j on j (where expert j exists);
  * diagonal, below-input cells, mean asymmetry |T_ij - T_ji|, nearest pair,
    and the rank of each expert's mirror partner (8 - k) among its off-diagonal cells;
  * predictors of the off-diagonal deep gain, each with a Mantel permutation test
    (level labels of the predictor matrix permuted jointly, so the dependence
    between cells sharing a level is respected):
      classical empirical classical (masked Tikhonov) cross-matrix gain (classical CSV)
      ncc      shift-aligned sqrt-PSF NCC (ncc_180: against the 180-deg-rotated partner)
      ee90     -|ee90_i - ee90_j| (uncropped PSFs if --uncropped-dir is given)
      dk       -|i - j|
      mirror   i + j = 8
      parity   i - j even (same mask orientation mod 72 deg)
  * D-anchors: farthest-point sampling on d = 1 - ncc (raw orientation: at G0
    only the unrotated similarity predicted transfer, rho 0.77, while the
    180-deg one did not);
  * fig_gain_matrix.{pdf,png}: the motivation figure.

From the repo root:
    python tools/analyze_transfer.py --csv results/wave2/test_matrix.csv \
        --classical results/wave2/classical_matrix.csv --out-dir results/wave2/analysis
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.psf_bank import ee_radius, load_bank  # noqa: E402

LEVELS = [f'f{k}' for k in range(9)]
NEG, MID, POS = '#ec4647', '#efefef', '#257de0'  # diverging pair (loss / zero / gain)


def load_csv(path):
    M = {}
    for r in csv.DictReader(open(path)):
        if r.get('split', 'test') == 'test':
            M.setdefault(r['tag'], {})[r['test_level']] = float(r['psnr'])
    return M


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def aligned_ncc(a, b, r=4):
    return max(ncc(a, np.roll(b, (dy, dx), (0, 1))) for dy in range(-r, r + 1) for dx in range(-r, r + 1))


def psf_predictors(bank, ee):
    S = np.sqrt(bank.sum(1))
    n = len(S)
    raw = np.array([[aligned_ncc(S[i], S[j]) for j in range(n)] for i in range(n)])
    rot = np.array([[aligned_ncc(S[i], np.rot90(S[j], 2)) for j in range(n)] for i in range(n)])
    idx = np.arange(n)
    return {
        'ncc': raw, 'ncc_180': rot,
        'ee90': -np.abs(ee[:, None] - ee[None, :]),
        'dk': -np.abs(idx[:, None] - idx[None, :]).astype(float),
        'mirror': (idx[:, None] + idx[None, :] == n - 1).astype(float),
        'parity': ((idx[:, None] - idx[None, :]) % 2 == 0).astype(float),
    }


def mantel(P, cells, y, perms, rng):
    rho = spearmanr([P[i, j] for i, j in cells], y).statistic
    if np.isnan(rho):
        return rho, np.nan
    hits = 0
    for _ in range(perms):
        p = rng.permutation(P.shape[0])
        r = spearmanr([P[p[i], p[j]] for i, j in cells], y).statistic
        hits += abs(r) >= abs(rho) - 1e-12
    return float(rho), (hits + 1) / (perms + 1)


def fps(D, n, labels):
    sel = [int(np.argmax(D.sum(1)))]
    while len(sel) < n:
        dmin = D[:, sel].min(1)
        dmin[sel] = -1
        sel.append(int(np.argmax(dmin)))
    return [labels[s] for s in sel]


def figure(G, experts, out_dir, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle

    rows = [LEVELS.index(e) for e in experts]
    A = G[rows]
    lim = np.nanmax(np.abs(A))
    cmap = LinearSegmentedColormap.from_list('div', [NEG, MID, POS])
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * 9, 0.9 + 0.55 * len(rows)))
    im = ax.imshow(A, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
    for r, i in enumerate(rows):
        for j in range(9):
            ax.text(j, r, f'{A[r, j]:+.1f}', ha='center', va='center', fontsize=8, color='#1a1a1a')
        ax.add_patch(Rectangle((i - .5, r - .5), 1, 1, fill=False, ec='#1a1a1a', lw=1.6))
        m = 8 - i
        if m != i:
            ax.add_patch(Rectangle((m - .5, r - .5), 1, 1, fill=False, ec='#1a1a1a', lw=1.0, ls=(0, (2, 2))))
    ax.set_xticks(range(9), LEVELS)
    ax.set_yticks(range(len(rows)), [f'expert {e}' for e in experts])
    ax.set_xlabel('test level')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label('PSNR gain over blurred input (dB)')
    cb.outline.set_visible(False)
    ax.set_title(title, fontsize=10, loc='left')
    fig.text(0.01, 0.01, 'solid box: own level   dashed box: mirror level 8-k', fontsize=7, color='#555555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'fig_gain_matrix.{ext}'), dpi=200)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--csv', required=True)
    ap.add_argument('--classical', default=None)
    ap.add_argument('--tier', default='P')
    ap.add_argument('--psf-dir', default='psfs/psf_128')
    ap.add_argument('--psf-size', type=int, default=128)
    ap.add_argument('--psf-channel-order', default='bgr')
    ap.add_argument('--uncropped-dir', default=None, help='psfs/remerged (psf_f<k>_clean.npy) for ee90')
    ap.add_argument('--perms', type=int, default=10000)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    out = {}

    D = load_csv(args.csv)
    inp = np.array([D['input'][l] for l in LEVELS])
    experts = [l for l in LEVELS if f'{args.tier}_{l}' in D]
    M = np.full((9, 9), np.nan)
    for l in experts:
        M[LEVELS.index(l)] = [D[f'{args.tier}_{l}'][j] for j in LEVELS]
    G = M - inp[None]
    diag = np.diag(M)
    T = M - diag[None]
    E = [LEVELS.index(e) for e in experts]
    off = [(i, j) for i in E for j in range(9) if i != j]
    gains = np.array([G[i, j] for i, j in off])

    print(f'experts ({args.tier} tier): {experts}')
    print('diagonal PSNR / gain: ' + ', '.join(f'{LEVELS[i]} {diag[i]:.2f} ({G[i, i]:+.2f})' for i in E))
    print(f'off-diagonal: mean gain {gains.mean():+.2f} dB, below input {int((gains < 0).sum())}/{len(gains)}')
    tpairs = [(i, j) for i in E for j in E if i != j]
    if tpairs:
        best = max(tpairs, key=lambda c: T[c])
        asym = [abs(T[i, j] - T[j, i]) for i, j in tpairs if i < j]
        print(f'transfer: mean {np.mean([T[c] for c in tpairs]):+.2f} dB, best {LEVELS[best[0]]}->{LEVELS[best[1]]} '
              f'{T[best]:+.2f} dB, mean asymmetry {np.mean(asym):.2f} dB')
    print('mirror partner rank among each expert\'s 8 off-diagonal gains:')
    ranks = {}
    for i in E:
        m = 8 - i
        if m == i:
            continue
        g = [G[i, j] for j in range(9) if j != i]
        ranks[LEVELS[i]] = int(sorted(g, reverse=True).index(G[i, m]) + 1)
        print(f'  {LEVELS[i]} -> {LEVELS[m]}: {G[i, m]:+.2f} dB, rank {ranks[LEVELS[i]]}')
    out.update(experts=experts, diagonal={LEVELS[i]: float(diag[i]) for i in E},
               mean_offdiag_gain=float(gains.mean()), below_input=int((gains < 0).sum()), n_offdiag=len(gains),
               mirror_rank=ranks)

    bank = load_bank(args.psf_dir, LEVELS, args.psf_size, args.psf_channel_order).astype(np.float64)
    if args.uncropped_dir:
        ee = np.array([ee_radius(np.load(os.path.join(args.uncropped_dir, f'psf_{l}_clean.npy'))) for l in LEVELS])
        ee_src = 'uncropped (native px)'
    else:
        ee = np.array([ee_radius(bank[i].transpose(1, 2, 0)) for i in range(9)])
        ee_src = f'bank {args.psf_size} px (window-truncated)'
    P = psf_predictors(bank, ee)
    if args.classical:
        C = load_csv(args.classical)
        P['classical'] = np.array([[C[f'Tik_{li}'][lj] - D['input'][lj] for lj in LEVELS] for li in LEVELS])

    print(f'\npredictors of off-diagonal deep gain ({len(off)} cells; Mantel test, {args.perms} label permutations; '
          f'ee90 from {ee_src}):')
    pred = {}
    for name in ['classical', 'ncc', 'ncc_180', 'ee90', 'dk', 'mirror', 'parity']:
        if name not in P:
            continue
        rho, p = mantel(P[name], off, gains, args.perms, rng)
        pred[name] = {'rho': rho, 'p': p}
        print(f'  {name:9} rho {rho:+.3f}  p {p:.4f}')
    out['predictors'] = pred

    Dist = 1 - P['ncc']
    anchors = {str(n): fps(Dist, n, LEVELS) for n in (2, 3, 5)}
    print('\nD-anchors (FPS on 1 - ncc): ' + '; '.join(f'{n}: {a}' for n, a in anchors.items()))
    out['anchors'] = anchors

    with open(os.path.join(args.out_dir, 'psf_similarity.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['level'] + LEVELS)
        for i, l in enumerate(LEVELS):
            w.writerow([l] + [f'{v:.4f}' for v in P['ncc'][i]])
    with open(os.path.join(args.out_dir, 'gain_transfer.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['expert', 'test_level', 'psnr', 'gain_over_input', 'transfer'])
        for i in E:
            for j in range(9):
                w.writerow([LEVELS[i], LEVELS[j], f'{M[i, j]:.4f}', f'{G[i, j]:+.4f}',
                            '' if np.isnan(T[i, j]) else f'{T[i, j]:+.4f}'])
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as fh:
        json.dump(out, fh, indent=2)
    figure(G, experts, args.out_dir, f'Gain over blurred input, {args.tier}-tier Restormer experts')
    print(f'\n-> {args.out_dir}: summary.json, gain_transfer.csv, psf_similarity.csv, fig_gain_matrix.pdf/png')


if __name__ == '__main__':
    main()
