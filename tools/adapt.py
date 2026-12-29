"""
I10 / Phase 3: simulate-and-adapt with a known target PSF.

A source restorer (expert or AiO) is fine-tuned for K steps on generic clean images
(DIV2K-train minus val50; never the test scene) blurred on the fly with the target PSF,
then scored on the target level. Because the operator is known, the synthetic pairs are
exact; the experiment measures how quickly, and with how few parameters, a model can be
re-targeted. Checkpoints along the run give the adaptation curve.

  PSF source   measured (bank) | npy (any 128 kernel, e.g. a rendered or estimated one)
  mode         full | lora (1x1-conv LoRA, zero-init) | norm (normalisation affine only)

Gap closure = (adapted - source) / (expert - source) on the target level, with the expert
PSNR read from the wave's test CSV (tag P_<level> by default). Retention = PSNR on the
source's own level after adaptation.

From the repo root, PYTHONPATH=restormer:. :
    python tools/adapt.py --config configs/defocus/pilot/P_Expert_f4_Restormer.yml \\
        --weights restormer/experiments/P_Expert_f4_Restormer/models/net_g_latest.pth --source-tag P_f4 \\
        --source-level f4 --target-level f8 --mode lora --steps 250 1000 2500 5000 \\
        --expert-csv results/wave2/test_matrix.csv --out_csv results/phase3/adapt.csv
"""
import argparse
import csv
import math
import os
import random
import sys
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from basicsr.data.defocus_gt_dataset import Dataset_DefocusGT  # noqa: E402
from basicsr.models.archs.lora import inject_lora, lora_parameters, norm_parameters  # noqa: E402
from physics.degrade import DefocusDegrader  # noqa: E402
from physics.psf_bank import load_bank, normalize  # noqa: E402
from test_defocus import build_model, read_rgb, restore  # noqa: E402
from skimage.metrics import peak_signal_noise_ratio as psnr  # noqa: E402


def target_kernel(args):
    if args.psf_source == 'measured':
        return load_bank(args.psf_dir, [args.target_level], args.psf_size, args.psf_channel_order)
    p = np.load(args.psf_npy).astype(np.float64)
    if args.psf_channel_order == 'bgr':
        p = p[..., ::-1]
    return np.ascontiguousarray(normalize(p).transpose(2, 0, 1)[None], dtype=np.float32)


@torch.no_grad()
def score(net, data_root, split, level, max_images=None):
    net.eval()
    files = sorted(glob(os.path.join(data_root, split, level, 'input_crops', '*.png')))[:max_images]
    gt_dir = os.path.join(data_root, split, 'shared', 'target_crops')
    vals = [psnr(read_rgb(os.path.join(gt_dir, os.path.basename(f))), restore(net, read_rgb(f)), data_range=255)
            for f in files]
    net.train()
    return float(np.mean(vals))


def expert_psnr(csv_path, tag):
    if not csv_path or not os.path.exists(csv_path):
        return None
    for r in csv.DictReader(open(csv_path)):
        if r['tag'] == tag[0] and r['test_level'] == tag[1] and r.get('split', 'test') == 'test':
            return float(r['psnr'])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--source-tag', required=True)
    ap.add_argument('--source-level', default=None, help='level for the retention score (omit for AiO sources)')
    ap.add_argument('--target-level', required=True)
    ap.add_argument('--psf-source', choices=['measured', 'npy'], default='measured')
    ap.add_argument('--psf-npy', default=None)
    ap.add_argument('--psf-tag', default=None, help='label for the PSF in the CSV (default: psf source)')
    ap.add_argument('--psf-dir', default='psfs/psf_128')
    ap.add_argument('--psf-size', type=int, default=128)
    ap.add_argument('--psf-channel-order', default='bgr')
    ap.add_argument('--mode', choices=['full', 'lora', 'norm'], default='lora')
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--steps', type=int, nargs='+', default=[250, 1000, 2500, 5000])
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch', type=int, default=6)
    ap.add_argument('--patch', type=int, default=224)
    ap.add_argument('--n-images', type=int, default=750, help='clean-image budget (subset of DIV2K-train)')
    ap.add_argument('--train-root', default='datasets/DIV2K/DIV2K_train_HR')
    ap.add_argument('--exclude-list', default='splits/div2k_val50.txt')
    ap.add_argument('--data-root', default='datasets/defocus128')
    ap.add_argument('--split', default='test')
    ap.add_argument('--eval-images', type=int, default=None, help='limit eval images (default: all)')
    ap.add_argument('--expert-csv', default=None)
    ap.add_argument('--expert-tag', default=None, help='default P_<target-level>')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out_csv', required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    net, arch = build_model(args.config, args.weights)
    if args.mode == 'lora':
        names = inject_lora(net, args.rank)
        for p in net.parameters():
            p.requires_grad_(False)
        params = lora_parameters(net)
        for p in params:
            p.requires_grad_(True)
        print(f'LoRA rank {args.rank} on {len(names)} 1x1 convs')
    elif args.mode == 'norm':
        for p in net.parameters():
            p.requires_grad_(False)
        params = norm_parameters(net)
        for p in params:
            p.requires_grad_(True)
    else:
        params = list(net.parameters())
    n_train = sum(p.numel() for p in params)
    print(f'mode {args.mode}: {n_train / 1e6:.3f} M trainable parameters')
    net.cuda().train()

    ds = Dataset_DefocusGT({'dataroot_gt': args.train_root, 'exclude_list': args.exclude_list,
                            'crop_size': args.patch + args.psf_size, 'geometric_augs': True,
                            'io_backend': {'type': 'disk'}})
    if args.n_images < len(ds.paths):
        stride = len(ds.paths) / args.n_images
        ds.paths = [ds.paths[int(i * stride)] for i in range(args.n_images)]
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=8,
                                         drop_last=True, persistent_workers=True)
    deg = DefocusDegrader(target_kernel(args)).to('cuda')

    total = max(args.steps)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0 if args.mode != 'full' else 1e-4, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=1e-6)
    psf_tag = args.psf_tag or (args.psf_source if args.psf_source == 'measured' else os.path.basename(args.psf_npy))
    expert = expert_psnr(args.expert_csv, (args.expert_tag or f'P_{args.target_level}', args.target_level))

    rows = []

    def checkpoint(step):
        tgt = score(net, args.data_root, args.split, args.target_level, args.eval_images)
        src = score(net, args.data_root, args.split, args.source_level, args.eval_images) if args.source_level else None
        rows.append({'step': step, 'target': tgt, 'source_level': src})
        base = rows[0]['target']
        closure = (tgt - base) / (expert - base) if expert is not None and step > 0 and expert != base else None
        print(f'step {step:5d}: target {args.target_level} {tgt:.3f} dB'
              + (f' | gap closure {closure:.1%}' if closure is not None else '')
              + (f' | source {args.source_level} {src:.3f} dB' if src is not None else ''), flush=True)
        rows[-1]['closure'] = closure

    checkpoint(0)
    it = iter(loader)
    for step in range(1, total + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        gt = batch['gt'].cuda(non_blocking=True)
        lq, gt = deg(gt, torch.zeros(gt.shape[0], dtype=torch.long, device='cuda'))
        out = net(lq)
        out = out[-1] if isinstance(out, (list, tuple)) else out
        loss = F.l1_loss(out, gt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.01)
        opt.step()
        sched.step()
        if step in args.steps:
            checkpoint(step)

    new = not os.path.exists(args.out_csv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['source', 'arch', 'source_level', 'target_level', 'psf', 'mode', 'rank', 'n_images',
                        'step', 'psnr_target', 'psnr_source_level', 'expert_target', 'gap_closure', 'trainable_M', 'seed'])
        for r in rows:
            w.writerow([args.source_tag, arch, args.source_level or '', args.target_level, psf_tag, args.mode,
                        args.rank if args.mode == 'lora' else '', args.n_images, r['step'], f'{r["target"]:.4f}',
                        '' if r['source_level'] is None else f'{r["source_level"]:.4f}',
                        '' if expert is None else f'{expert:.4f}',
                        '' if r['closure'] is None else f'{r["closure"]:.4f}', f'{n_train / 1e6:.4f}', args.seed])
    print(f'-> {args.out_csv}')


if __name__ == '__main__':
    main()
