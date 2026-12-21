"""
Gate G0 report from the test CSV written by tools/test_defocus.py.

Expected tags: P_f4, P_f8, P_f0, F_f4, input (and P_f3 once it has trained).
Pipeline/PSF checks (check_pipeline.py, remerge_psfs.py) are printed by those
scripts; this covers the training-side items:
  * P-tier f4 and f8 diagonals land at ~23-27 dB;
  * the f4 expert still loses >= 2 dB on f3 (vs the f3 expert, once trained);
  * P vs F on f4: level ordering preserved and the transfer-gap profile within ~0.3 dB
    (otherwise move P to 50k).

    python tools/g0_report.py --csv results/g0/test_matrix.csv
"""
import argparse
import csv
from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau

LEVELS = [f'f{k}' for k in range(9)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--split', default='test')
    args = ap.parse_args()

    M = defaultdict(dict)
    for r in csv.DictReader(open(args.csv)):
        if r['split'] == args.split:
            M[r['tag']][r['test_level']] = float(r['psnr'])
    tags = [t for t in M if t != 'input']
    inp = M['input']

    print('PSNR (dB); gain over the degraded input in brackets\n')
    print(f'{"":8}' + ''.join(f'{lv:>13}' for lv in LEVELS))
    print(f'{"input":8}' + ''.join(f'{inp.get(lv, np.nan):13.2f}' for lv in LEVELS))
    for t in sorted(tags):
        cells = ''.join(f'{M[t][lv]:7.2f} ({M[t][lv] - inp[lv]:+5.2f})' if lv in M[t] else f'{"":13}'
                        for lv in LEVELS)
        print(f'{t:8}{cells}')
    print()

    def diag(tag):
        return M[tag][tag.split('_')[1]]

    ok = {}
    for t in ('P_f4', 'P_f8'):
        if t in M:
            d = diag(t)
            ok[f'{t} diagonal in 23-27 dB'] = 23 <= d <= 27
            print(f'{t} diagonal {d:.2f} dB (gain {d - inp[t[2:]]:+.2f})')
    if 'P_f0' in M:
        print(f'P_f0 diagonal {diag("P_f0"):.2f} dB (gain {diag("P_f0") - inp["f0"]:+.2f})')

    if 'P_f4' in M:
        if 'P_f3' in M:
            g = M['P_f4']['f3'] - diag('P_f3')
            ok['f4 expert loses >= 2 dB on f3'] = g <= -2
            print(f'f4 expert on f3 vs f3 expert: {g:+.2f} dB')
        else:
            print(f'f4 expert on f3: {M["P_f4"]["f3"]:.2f} dB (own diagonal {diag("P_f4"):.2f}, input '
                  f'{inp["f3"]:.2f}); the >= 2 dB test needs the P_f3 expert')

    if 'P_f4' in M and 'F_f4' in M:
        lv = [x for x in LEVELS if x in M['P_f4'] and x in M['F_f4']]
        p = np.array([M['P_f4'][x] for x in lv])
        f = np.array([M['F_f4'][x] for x in lv])
        tau = kendalltau(p, f).statistic
        gp, gf = p - M['P_f4']['f4'], f - M['F_f4']['f4']
        dg = np.abs(gp - gf).max()
        ok['P vs F ordering preserved (Kendall tau >= 0.8)'] = tau >= 0.8
        ok['P vs F gap profile within 0.3 dB'] = dg <= 0.3
        print(f'P vs F (f4 row): diagonal {M["P_f4"]["f4"]:.2f} -> {M["F_f4"]["f4"]:.2f} dB; '
              f'Kendall tau {tau:.3f}; max |gap_F - gap_P| {dg:.2f} dB')

    below = [(t, x) for t in tags for x in M[t] if x != t.split('_')[1] and M[t][x] < inp[x]]
    off = sum(1 for t in tags for x in M[t] if x != t.split('_')[1])
    if off:
        print(f'off-diagonal cells below the input: {len(below)}/{off}')

    print('\nG0 (training side):')
    for k, v in ok.items():
        print(f'  [{"PASS" if v else "FAIL"}] {k}')


if __name__ == '__main__':
    main()
