"""
I9 / Phase 2: fit the single-exit-field model to the measured PSF family.

Protocols
  all      fit on all nine planes (the "calibrated family"); export rendered bank
  lopo     leave-one-plane-out: nine fits, each predicting its held-out plane; export the
           predicted kernels as a bank (each kernel from a model that never saw it)
  subset   fit on --train (e.g. f0 f4 f8), predict the rest (calibration-economy test)

Schedule per fit: z4 multi-start at coarse scale -> angle scan -> refine at x4 -> x2
binning (optionally x1). Held-out planes take their defocus/rotation residuals from the
smoothness prior (interpolated or extrapolated); `angle-oracle` rows additionally scan the
held-out rotation on its own data, separating rotation drift from field error.

Run --synthetic first: it fits a known synthetic star-mask family with the same code
and reports recovered z4 / step / rotations and held-out accuracy, i.e. it tests the
pipeline itself before real data.

    python scripts/fit_family.py --synthetic --out results/phase2/synthetic
    python scripts/fit_family.py --protocol all  --out results/phase2/all  --export psfs/rendered_all
    python scripts/fit_family.py --protocol lopo --out results/phase2/lopo --export psfs/rendered_lopo
    python scripts/fit_family.py --protocol subset --train f0 f4 f8 --nfold 5 --out results/phase2/sub048_sym5
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.phase_retrieval import (LEVELS, align_shift, angle_scan, evaluate, export_bank, fit,  # noqa: E402
                                     load_measured, synthetic_family)
from physics.renderer import FamilyRenderer, required_pupil_samples  # noqa: E402


def stages(args):
    s = [(4, args.iters_coarse), (2, args.iters_fine)]
    if args.native:
        s.append((1, args.iters_fine // 2))
    return s


def run_fit(args, targets, train, n_pupil, log, z4_init=None):
    """targets: {binning: tensor}. Returns the fitted model."""
    dev = args.device
    best = None
    z4s = [z4_init] if z4_init else args.z4_starts
    for z4 in z4s:
        m = FamilyRenderer(n_pupil=n_pupil, phase_res=args.phase_res // 2, nfold=args.nfold,
                           amplitude=args.amplitude, z4_mm=z4).to(dev)
        loss = fit(m, targets[4], train, 8.0, args.iters_start, log=None)
        log(f'  start z4={z4:5.1f} mm -> loss {loss:.5f} (z4 now {m.z4.item():.2f})')
        if best is None or loss < best[0]:
            best = (loss, m)
    model = best[1]
    angle_scan(model, targets[4], train, 8.0)
    log(f'  angle scan -> theta {np.round(model.thetas().detach().cpu().numpy(), 1).tolist()}')
    # upsample the phase map to the full parameter resolution, then refine per stage
    with torch.no_grad():
        up = torch.nn.functional.interpolate(model.phase[None, None], size=(args.phase_res,) * 2,
                                             mode='bicubic', align_corners=False)[0, 0]
    model.phase = torch.nn.Parameter(up)
    if model.log_amp is not None:
        with torch.no_grad():
            upa = torch.nn.functional.interpolate(model.log_amp[None, None], size=(args.phase_res,) * 2,
                                                  mode='bicubic', align_corners=False)[0, 0]
        model.log_amp = torch.nn.Parameter(upa)
    for b, iters in stages(args):
        log(f'  stage x{b}: {iters} iterations')
        fit(model, targets[b], train, 2.0 * b, iters, log=log, chunk=3 if b == 4 else 1)
    return model


def predict_heldout(model, targets, held, b, oracle_angle):
    """Held-out planes: defocus/rotation residuals come from the smoothness prior; only the
    centroid is aligned. `angle_oracle` additionally scans the rotation on the held-out data."""
    model = copy.deepcopy(model)
    align_shift(model, targets[b], held, 2.0 * b)
    res = evaluate(model, targets[b], held, 2.0 * b)
    if oracle_angle:
        m2 = copy.deepcopy(model)
        angle_scan(m2, targets[b], held, 2.0 * b, span=36.0, step=1.0)
        align_shift(m2, targets[b], held, 2.0 * b)
        for k, v in evaluate(m2, targets[b], held, 2.0 * b).items():
            res[k]['angle_oracle_sqrt_ncc'] = v['sqrt_ncc']
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--protocol', choices=['all', 'lopo', 'subset'], default='all')
    ap.add_argument('--train', nargs='+', default=None, help='levels for --protocol subset')
    ap.add_argument('--remerged', default='psfs/remerged')
    ap.add_argument('--window', type=int, default=1024, help='native-px fitting window')
    ap.add_argument('--phase-res', type=int, default=256)
    ap.add_argument('--n-pupil', type=int, default=None, help='default: minimum for the window and z4 range')
    ap.add_argument('--nfold', type=int, default=0, help='symmetry prior on the mask (0 = free-form; 5 = 72-deg)')
    ap.add_argument('--amplitude', action='store_true', help='also fit a mask amplitude map')
    ap.add_argument('--z4-starts', type=float, nargs='+', default=[20.0, 35.0, 50.0, 70.0, 100.0])
    ap.add_argument('--iters-start', type=int, default=300)
    ap.add_argument('--iters-coarse', type=int, default=1500)
    ap.add_argument('--iters-fine', type=int, default=1000)
    ap.add_argument('--native', action='store_true', help='add a final native-resolution stage')
    ap.add_argument('--export', default=None, help='write rendered/predicted 128 banks here')
    ap.add_argument('--synthetic', action='store_true', help='self-test on a known synthetic family')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.synthetic:
        args.protocol = 'all'
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, 'log.txt'), 'a')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    s_min = 1 - 4 * 1.25 / min(args.z4_starts)
    n_pupil = args.n_pupil or required_pupil_samples(args.window * 2.0, s_min=max(s_min, 0.6))
    log(f'== fit_family {vars(args)}\n   pupil samples {n_pupil}')

    bins = sorted({b for b, _ in stages(args)} | {4})
    truth = None
    if args.synthetic:
        truth = synthetic_family(n_pupil, args.phase_res, device=args.device)
        idx = torch.arange(9, device=args.device)
        targets = {}
        with torch.no_grad():
            for b in bins:
                out = torch.cat([truth(idx[i:i + 1], args.window // b, 2.0 * b) for i in range(9)])
                targets[b] = out / out.sum((-2, -1), keepdim=True)
        log(f'   synthetic truth: {json.dumps(truth.summary())}')
    else:
        targets = {}
        for b in bins:
            t, kept = load_measured(args.remerged, LEVELS, args.window, b)
            targets[b] = t.to(args.device)
        log(f'   window keeps (per level, RGB) {np.round(kept, 3).tolist()}')

    report = {'args': vars(args), 'n_pupil': n_pupil}
    fine_b = min(bins)
    if args.protocol == 'all':
        train = list(range(9))
        model = run_fit(args, targets, train, n_pupil, log)
        report['fit'] = evaluate(model, targets[fine_b], train, 2.0 * fine_b)
        report['params'] = model.summary()
        torch.save(model.state_dict(), os.path.join(args.out, 'renderer_all.pt'))
        if args.export:
            export_bank(model, train, args.export)
        if args.synthetic:
            held = [6]
            log('  synthetic: refit without f6 to test prediction')
            m6 = run_fit(args, targets, [k for k in range(9) if k != 6], n_pupil, log)
            report['synthetic_heldout_f6'] = predict_heldout(m6, targets, held, fine_b, True)
    elif args.protocol == 'lopo':
        report['lopo'] = {}
        z4_init = None
        for k in range(9):
            train = [j for j in range(9) if j != k]
            log(f'-- LOPO: held out {LEVELS[k]}')
            model = run_fit(args, targets, train, n_pupil, log, z4_init=z4_init)
            z4_init = model.z4.item()
            r = predict_heldout(model, targets, [k], fine_b, True)[k]
            r['params'] = model.summary()
            report['lopo'][LEVELS[k]] = r
            log(f'   {LEVELS[k]}: held-out sqrt-NCC {r["sqrt_ncc"]:.4f} (angle-oracle {r["angle_oracle_sqrt_ncc"]:.4f})')
            if args.export:
                export_bank(model, [k], args.export)
    else:
        train = [LEVELS.index(l) for l in args.train]
        held = [k for k in range(9) if k not in train]
        model = run_fit(args, targets, train, n_pupil, log)
        report['fit'] = evaluate(model, targets[fine_b], train, 2.0 * fine_b)
        report['heldout'] = predict_heldout(model, targets, held, fine_b, True)
        report['params'] = model.summary()
        torch.save(model.state_dict(), os.path.join(args.out, 'renderer_subset.pt'))
        if args.export:
            export_bank(model, list(range(9)), args.export)

    if truth is not None:
        est = report['params']
        tt = truth.summary()
        report['synthetic_recovery'] = {
            'z4_true': tt['z4_mm'], 'z4_est': est['z4_mm'], 'step_true': tt['step_mm'], 'step_est': est['step_mm'],
            'theta_err_mod72': [float((a - b + 36) % 72 - 36) for a, b in zip(est['theta_deg'], tt['theta_deg'])]}
        log(f'   synthetic recovery: {json.dumps(report["synthetic_recovery"])}')

    for key in ('fit', 'heldout'):
        if key in report:
            log(f'   {key}: ' + ', '.join(f'{LEVELS[k]} {v["sqrt_ncc"]:.4f}' for k, v in report[key].items()))
    with open(os.path.join(args.out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=2, default=float)
    log(f'== done in {(time.time() - t0) / 60:.1f} min -> {args.out}/report.json')


if __name__ == '__main__':
    main()
