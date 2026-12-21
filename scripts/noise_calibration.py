"""
I3: Poisson-Gaussian noise parameters (var = a*x + b, x linear in [0, 1]) from a
photon-transfer analysis of the existing PSF capture stacks. No gain setting is
needed: the gain IS the slope of temporal variance vs mean.

Per (level, exposure) stack, inside an ROI around the PSF:
  * dark frames   -> per-pixel temporal mean (offset) and variance (read noise);
  * signal frames -> per-pixel temporal mean S (dark-subtracted) and variance v,
    keeping pixels never saturated in any frame.
Pairs (S, v) are pooled over all stacks, binned in log S, and fitted as
    v = v0 + K*S + q*S^2      (DN units; q absorbs illumination flicker / nonlinearity)
separately for every colour channel AND every 2x2 Bayer phase. If the 8-bit
frames are demosaiced, interpolated pixels have reduced temporal variance; the
native phase of each channel is the one with the steepest slope, and only that
one is used.

Conversion to the simulator's units (x = DN / 255, white = saturation):
    a = K / 255,    b = max(var_dark - 1/12, 0) / 255^2
(the 1/12 DN^2 camera quantisation is removed from b; the pipeline quantises
separately at the end, in sRGB).

If the fit is unreliable (read variance below the 8-bit quantisation floor, poor
linearity, or inconsistent slopes across exposures) the script says so and
writes the Brooks et al. (CVPR 2019) unprocessing model at the geometric middle
of its shot-noise range instead, unless --use ptc is given.

    python scripts/noise_calibration.py --raw-root /path/to/psf_multifocus_sweep \
        --out configs/defocus/noise.json --plot configs/defocus/noise_ptc.png
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.psf_capture import discover_exposures, list_frames, load_frame  # noqa: E402

SAT = 254.5


def stack_stats(files, roi):
    """Welford temporal mean / variance and running max over a list of frames, inside roi."""
    y0, y1, x0, x1 = roi
    n = 0
    mean = m2 = mx = None
    for f in files:
        fr = load_frame(f)[y0:y1, x0:x1]
        if fr.ndim == 2:
            fr = fr[..., None]
        n += 1
        if mean is None:
            mean = fr.copy()
            m2 = np.zeros_like(fr)
            mx = fr.copy()
            continue
        d = fr - mean
        mean += d / n
        m2 += d * (fr - mean)
        np.maximum(mx, fr, out=mx)
    return mean, m2 / max(n - 1, 1), mx, n


def find_roi(level_dir, exposure, size):
    files = list_frames(os.path.join(level_dir, f'exposure_{exposure}us', 'signal'))
    fr = load_frame(files[0])
    e = fr.sum(-1) if fr.ndim == 3 else fr
    h, w = e.shape
    s = 16
    small = e[: h // s * s, : w // s * s].reshape(h // s, s, w // s, s).mean((1, 3))
    cy, cx = np.unravel_index(np.argmax(small), small.shape)
    cy, cx = cy * s + s // 2, cx * s + s // 2
    half = size // 2
    y0 = int(np.clip(cy - half, 0, h - size))
    x0 = int(np.clip(cx - half, 0, w - size))
    return (y0, y0 + size, x0, x0 + size)


def trimmed_mean(x, top=0.005):
    """Mean after dropping the top fraction (hot pixels / outliers). Not the median: a
    variance from n frames is chi-square distributed, and its median is biased low."""
    x = np.sort(np.asarray(x).ravel())
    return float(x[: max(1, int(len(x) * (1 - top)))].mean())


def fit_ptc(S, v, bins):
    idx = np.digitize(S, bins)
    xs, ys, ws = [], [], []
    for b in range(1, len(bins)):
        m = idx == b
        if m.sum() >= 200:
            xs.append(np.median(S[m]))
            ys.append(trimmed_mean(v[m]))
            ws.append(math.sqrt(m.sum()))
    xs, ys, ws = map(np.asarray, (xs, ys, ws))
    if len(xs) < 4:
        return None
    A = np.stack([np.ones_like(xs), xs, xs ** 2], 1)
    coef, *_ = np.linalg.lstsq(A * ws[:, None], ys * ws, rcond=None)
    pred = A @ coef
    r2 = 1 - np.sum(ws * (ys - pred) ** 2) / np.sum(ws * (ys - np.average(ys, weights=ws)) ** 2)
    lin = np.polyfit(xs, ys, 1, w=ws)  # pure linear slope, for the report
    return dict(v0=float(coef[0]), K=float(coef[1]), q=float(coef[2]), K_linear=float(lin[0]),
                r2=float(r2), x=xs.tolist(), y=ys.tolist())


def brooks_midpoint():
    shot = math.sqrt(1e-4 * 0.012)
    read = math.exp(2.18 * math.log(shot) + 1.20)
    return shot, read


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--raw-root', required=True)
    ap.add_argument('--levels', nargs='+', default=[f'f{k}' for k in range(9)])
    ap.add_argument('--roi', type=int, default=1024)
    ap.add_argument('--out', default='configs/defocus/noise.json')
    ap.add_argument('--plot', default=None)
    ap.add_argument('--use', choices=['auto', 'ptc', 'fallback'], default='auto')
    args = ap.parse_args()

    pairs = {}      # (channel, phase) -> list of (S, v)
    dark_var = {}   # (channel, phase) -> list of per-pixel variances
    per_exp = {}    # exposure -> (channel, phase) -> (S, v), for slope consistency
    n_ch = None
    frame_counts = {}
    for lvl in args.levels:
        d = next(os.path.join(args.raw_root, n) for n in (lvl.upper(), lvl)
                 if os.path.isdir(os.path.join(args.raw_root, n)))
        exps = discover_exposures(d)
        roi = find_roi(d, exps[-1], args.roi)
        for t in exps:
            ed = os.path.join(d, f'exposure_{t}us')
            dk_files = list_frames(os.path.join(ed, 'dark'))
            sg_files = list_frames(os.path.join(ed, 'signal'))
            frame_counts[f'{lvl}/{t}'] = {'signal': len(sg_files), 'dark': len(dk_files)}
            if len(sg_files) < 3 or len(dk_files) < 3:
                continue
            dm, dv, _, _ = stack_stats(dk_files, roi)
            sm, sv, smax, _ = stack_stats(sg_files, roi)
            n_ch = sm.shape[-1]
            S = sm - dm
            ok = (smax < SAT) & (S > 0.5)
            for c in range(n_ch):
                for py in (0, 1):
                    for px in (0, 1):
                        key = (c, 2 * py + px)
                        sl = (slice(py, None, 2), slice(px, None, 2), c)
                        m = ok[sl]
                        pairs.setdefault(key, []).append((S[sl][m], sv[sl][m]))
                        per_exp.setdefault(t, {}).setdefault(key, []).append((S[sl][m], sv[sl][m]))
                        dark_var.setdefault(key, []).append(dv[sl].ravel())
        print(f'{lvl}: exposures {exps}, roi {roi}')

    bins = np.geomspace(0.5, SAT, 41)
    fits = {}
    for key, lst in pairs.items():
        S = np.concatenate([p[0] for p in lst])
        v = np.concatenate([p[1] for p in lst])
        f = fit_ptc(S, v, bins)
        if f is not None:
            f['dark_var'] = trimmed_mean(np.concatenate(dark_var[key]))
            fits[key] = f

    native = {}
    print('\nchannel  phase   K (DN/e-)   v0      q        R2     dark var (DN^2)')
    for c in range(n_ch):
        cand = {ph: fits[(c, ph)] for ph in range(4) if (c, ph) in fits}
        for ph, f in cand.items():
            print(f'   {c}       {ph}    {f["K"]:8.4f}  {f["v0"]:7.3f}  {f["q"]:+.1e}  {f["r2"]:.3f}  {f["dark_var"]:.3f}')
        native[c] = max(cand, key=lambda ph: cand[ph]['K'])

    # slope consistency across exposures, native phases only
    exp_K = {}
    for t, dd in per_exp.items():
        ks = []
        for c, ph in native.items():
            lst = dd.get((c, ph), [])
            if lst:
                f = fit_ptc(np.concatenate([p[0] for p in lst]), np.concatenate([p[1] for p in lst]), bins)
                if f is not None:
                    ks.append(f['K_linear'])
        if ks:
            exp_K[str(t)] = float(np.mean(ks))

    K = float(np.mean([fits[(c, ph)]['K'] for c, ph in native.items()]))
    rv = float(np.mean([fits[(c, ph)]['dark_var'] for c, ph in native.items()]))
    r2 = float(np.min([fits[(c, ph)]['r2'] for c, ph in native.items()]))
    a_ptc, b_ptc = K / 255.0, max(rv - 1.0 / 12.0, 0.0) / 255.0 ** 2
    spread = (max(exp_K.values()) - min(exp_K.values())) / np.mean(list(exp_K.values())) if len(exp_K) > 1 else 0.0

    reasons = []
    if rv < 0.25:
        reasons.append(f'dark variance {rv:.3f} DN^2 is at the 8-bit quantisation floor')
    if r2 < 0.9:
        reasons.append(f'PTC fit R2 {r2:.3f} < 0.9')
    if spread > 0.3:
        reasons.append(f'slope varies {spread:.0%} across exposures')
    if K <= 0:
        reasons.append('non-positive slope')
    reliable = not reasons
    a_fb, b_fb = brooks_midpoint()
    use = args.use if args.use != 'auto' else ('ptc' if reliable else 'fallback')
    a, b = (a_ptc, b_ptc) if use == 'ptc' else (a_fb, b_fb)

    out = dict(a=a, b=b, source=use, reliable_ptc=reliable, unreliable_reasons=reasons,
               ptc=dict(a=a_ptc, b=b_ptc, K_dn_per_e=K, read_var_dn2=rv, min_r2=r2,
                        native_phase=native, slope_by_exposure=exp_K, exposure_spread=spread),
               fallback_brooks_midpoint=dict(a=a_fb, b=b_fb),
               snr_at_x=dict((str(x), x / math.sqrt(a * x + b)) for x in (0.05, 0.2, 0.5)),
               frame_counts=frame_counts,
               fits={f'c{c}_p{ph}': {k2: v2 for k2, v2 in f.items() if k2 not in ('x', 'y')}
                     for (c, ph), f in fits.items()})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f'\nPTC: K = {K:.4f} DN/e-, read var = {rv:.3f} DN^2 -> a = {a_ptc:.3e}, b = {b_ptc:.3e}'
          f' | min R2 {r2:.3f} | slope spread across exposures {spread:.0%}')
    print('reliable' if reliable else 'UNRELIABLE: ' + '; '.join(reasons))
    print(f'writing source={use}: a = {a:.3e}, b = {b:.3e} -> {args.out}')
    print('SNR at linear x = 0.05 / 0.2 / 0.5: ' + ' / '.join(f'{s:.1f}' for s in out['snr_at_x'].values()))

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.5))
        cols = ['tab:blue', 'tab:green', 'tab:red']
        for c, ph in native.items():
            f = fits[(c, ph)]
            xs = np.asarray(f['x'])
            ax.loglog(xs, f['y'], 'o', ms=3, color=cols[c % 3], label=f'ch{c} native phase {ph}')
            ax.loglog(xs, f['v0'] + f['K'] * xs + f['q'] * xs ** 2, '-', color=cols[c % 3], lw=1)
        ax.axhline(1 / 12, ls=':', c='gray', lw=0.8)
        ax.set_xlabel('mean signal above dark (DN)')
        ax.set_ylabel('temporal variance (DN$^2$)')
        ax.set_title(f'Photon transfer: K={K:.3f} DN/e$^-$, read var={rv:.2f} DN$^2$')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f'PTC plot -> {args.plot}')


if __name__ == '__main__':
    main()
