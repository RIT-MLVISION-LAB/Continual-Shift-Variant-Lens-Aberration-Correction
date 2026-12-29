"""
Multi-plane phase retrieval: fit a FamilyRenderer to measured through-focus PSFs.

Loss: per level and channel, both PSFs are normalised to unit sum inside the window
(model + a small uniform floor) and compared on the sqrt scale,
    L = sum_px (sqrt(model) - sqrt(measured))^2        (= 2 x squared Hellinger distance)
which weights the faint wings as much as the core. Priors: second differences of the
per-level defocus and rotation residuals (smooth progression with turn index; this is
also what interpolates/extrapolates the residuals of held-out levels), and a weak
Laplacian on the phase map.

Feasibility was checked in NumPy before this was written (synthetic 5-spoke mask, real
geometry): from a random start, 8 training planes fit at sqrt-NCC 0.992-0.996 and a
held-out plane is predicted at 0.983; with the 5-fold prior, planes {f0, f4, f8} alone
predict all six others at 0.991-0.993, while two planes overfit with or without it.
"""
import math
import os

import numpy as np
import torch

from physics.psf_capture import center_crop, centroid
from physics.renderer import FamilyRenderer, star_phase
from physics.psf_bank import normalize, prepare

LEVELS = [f'f{k}' for k in range(9)]


# ---- data ---------------------------------------------------------------------------------
def load_measured(remerged_dir, levels, window_px=1024, binning=4, channel_order='bgr'):
    """Uncropped floor-removed PSFs -> [L, 3, window/b, window/b] RGB, each channel summing to 1
    inside the window, plus the energy fraction the window keeps (per level, channel)."""
    out, kept = [], []
    for lvl in levels:
        p = np.load(os.path.join(remerged_dir, f'psf_{lvl}_clean.npy')).astype(np.float64)
        if channel_order == 'bgr':
            p = p[..., ::-1]
        crop = center_crop(p, window_px)
        kept.append((crop.reshape(-1, 3).sum(0) / p.reshape(-1, 3).sum(0)).tolist())
        h = window_px // binning
        crop = crop.reshape(h, binning, h, binning, 3).sum((1, 3))
        out.append(normalize(crop).transpose(2, 0, 1))
    return torch.tensor(np.stack(out), dtype=torch.float32), np.array(kept)


def sqrt_ncc(a, b):
    a, b = a.sqrt().flatten(-2), b.sqrt().flatten(-2)
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))


def level_loss(model, idx, target, pitch_um, theta=None):
    """idx LongTensor [L]; target [L,3,H,W]. -> (loss per level-channel [L,3], normalised model)."""
    out = model(idx, target.shape[-1], pitch_um, theta=theta)
    npix = target.shape[-1] * target.shape[-2]
    out = out + model.floors(idx, npix)[..., None, None]
    out = out / out.sum((-2, -1), keepdim=True)
    return ((out.clamp_min(0).sqrt() - target.sqrt()) ** 2).sum((-2, -1)), out


def priors(model, w_smooth=1.0, w_lap=1e-4):
    d2 = lambda v: (v[2:] - 2 * v[1:-1] + v[:-2]).pow(2).sum()
    lap = (model.phase[2:, 1:-1] + model.phase[:-2, 1:-1] + model.phase[1:-1, 2:] + model.phase[1:-1, :-2]
           - 4 * model.phase[1:-1, 1:-1]).pow(2).mean()
    return w_smooth * (d2(model.ddelta) + d2(model.dtheta / 10.0)) + w_lap * lap


def make_optimizer(model, lr_scale=1.0):
    groups = [
        {'params': [model.phase], 'lr': 8e-3},
        {'params': [model.log_z4], 'lr': 5e-3},
        {'params': [model.step, model.delta_ref, model.ddelta], 'lr': 1e-3},
        {'params': [model.dtheta], 'lr': 5e-2},
        {'params': [model.shift], 'lr': 0.5},
        {'params': [model.spec_logit, model.floor_log, model.log_aperture], 'lr': 5e-3},
    ]
    if model.log_amp is not None:
        groups.append({'params': [model.log_amp], 'lr': 5e-3})
    for g in groups:
        g['lr'] *= lr_scale
    return torch.optim.Adam(groups)


def fit(model, target, train_idx, pitch_um, iters, log=None, lr_scale=1.0, chunk=3, log_every=100):
    """Adam on all renderer parameters; levels processed in chunks with gradient accumulation."""
    opt = make_optimizer(model, lr_scale)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0)
    dev = target.device
    train_idx = torch.as_tensor(train_idx, device=dev)
    for it in range(1, iters + 1):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for i in range(0, len(train_idx), chunk):
            idx = train_idx[i:i + chunk]
            lv, _ = level_loss(model, idx, target[idx], pitch_um)
            loss = lv.sum() / (3 * len(train_idx))
            loss.backward()
            total += loss.item()
        pr = priors(model)
        pr.backward()
        opt.step()
        sched.step()
        if log and (it % log_every == 0 or it == iters):
            log(f'    it {it:5d}  loss {total:.5f}  prior {pr.item():.4f}  z4 {model.z4.item():6.2f} mm  '
                f'step {model.step.item():.4f} mm')
    return total


@torch.no_grad()
def evaluate(model, target, idx, pitch_um):
    idx = torch.as_tensor(idx, device=target.device)
    res = {}
    for i in idx.tolist():
        j = torch.tensor([i], device=target.device)
        lv, out = level_loss(model, j, target[j], pitch_um)
        res[i] = {'loss': lv.mean().item(), 'sqrt_ncc': sqrt_ncc(out, target[j]).mean().item(),
                  'sqrt_ncc_rgb': sqrt_ncc(out, target[j])[0].tolist()}
    return res


@torch.no_grad()
def align_shift(model, target, levels, pitch_um, rounds=2):
    """Move each level's rendered centroid onto the measured one (held-out levels have no
    fitted shift; centring is not knowledge of the PSF shape, and the bank recentres anyway)."""
    ys = torch.arange(target.shape[-2], device=target.device, dtype=torch.float32)
    xs = torch.arange(target.shape[-1], device=target.device, dtype=torch.float32)

    def cen(img):
        e = img.sum(0)
        e = e / e.sum()
        return torch.stack([(e.sum(1) * ys).sum(), (e.sum(0) * xs).sum()])

    for _ in range(rounds):
        for k in levels:
            j = torch.tensor([k], device=target.device)
            _, out = level_loss(model, j, target[j], pitch_um)
            model.shift.data[k] -= (cen(target[k]) - cen(out[0])) * pitch_um


@torch.no_grad()
def angle_scan(model, target, levels, pitch_um, span=36.0, step=2.0):
    """Per level: grid-search the rotation residual (other parameters fixed); keep the best."""
    for k in levels:
        j = torch.tensor([k], device=target.device)
        base = model.thetas()[k].item()
        cands = torch.arange(-span, span + 1e-6, step, device=target.device)
        losses = [level_loss(model, j, target[j], pitch_um, theta=torch.tensor([base + c.item()], device=target.device))[0].mean().item()
                  for c in cands]
        model.dtheta.data[k] += cands[int(np.argmin(losses))]


# ---- export ---------------------------------------------------------------------------------
@torch.no_grad()
def export_bank(model, levels, out_dir, factor=6, crop=768, window=1024, channel_order='bgr'):
    """Render native PSFs, crop 768 on the energy centroid (same rule as the measured bank),
    x6 block average -> psf_<lvl>_128.npy, stored in the same channel order as the measured bank."""
    os.makedirs(out_dir, exist_ok=True)
    idx = torch.as_tensor(levels, device=model.rho.device)
    nat = model.render_native(idx, window)
    for i, k in enumerate(levels):
        p = center_crop(nat[i], crop)
        if channel_order == 'bgr':
            p = p[..., ::-1]
        np.save(os.path.join(out_dir, f'psf_{LEVELS[k]}_{crop // factor}.npy'),
                prepare(np.ascontiguousarray(p), factor).astype(np.float32))


# ---- synthetic self-test --------------------------------------------------------------------
def synthetic_family(n_pupil, phase_res, z4=55.0, step=1.20, jitter_deg=3.0, nfold_truth=5, seed=0, device='cuda'):
    """A known renderer (5-spoke star mask, off-nominal z4/step, jittered rotations) to fit against."""
    g = torch.Generator().manual_seed(seed)
    truth = FamilyRenderer(n_pupil=n_pupil, phase_res=phase_res, z4_mm=z4).to(device)
    with torch.no_grad():
        truth.phase.copy_(star_phase(phase_res, spokes=nfold_truth, seed=seed).to(device))
        truth.step.fill_(step)
        truth.delta_ref.fill_(0.15)
        truth.dtheta.copy_((torch.randn(9, generator=g) * jitter_deg).to(device))
        truth.floor_log.fill_(-30.0)
    return truth
