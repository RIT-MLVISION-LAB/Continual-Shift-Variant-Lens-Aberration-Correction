"""
Classical non-blind baselines in the same image-formation convention as
physics/degrade.py (lq[i] = sum_j h[j] x[i + c - j], c = (k-1)//2, in linear RGB),
with unknown boundaries handled properly.

  tikhonov_masked:        argmin ||M(h*x) - y||^2 + lam ||grad x||^2 (gradient = 1/f^2 prior),
                          conjugate gradients; lam tuned per level on the validation set.
  richardson_lucy_masked: boundary-aware RL (Bertero & Boccacci 2005); the iteration
                          count is the regulariser, tuned on the validation set.

Reflect-padded FFT versions were used in wave 2 and underestimated both methods by
~2.3-3.1 dB on a matched synthetic test (the border mismatch of a 128-px kernel on a
512 crop dominates the FFT solution), so they were replaced.
"""
import numpy as np
from scipy import fft as sfft


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def to8(x_lin):
    return np.round(linear_to_srgb(x_lin) * 255.0).astype(np.uint8)


def otf(psf2d, shape):
    """Kernel placed so index c = (k-1)//2 sits at the origin -> Y = X * H."""
    k = psf2d.shape[0]
    c = (k - 1) // 2
    h = np.zeros(shape)
    h[:k, :k] = psf2d
    return sfft.rfft2(np.roll(h, (-c, -c), axis=(0, 1)))


def grad_energy(shape):
    wy = 2 * np.pi * sfft.fftfreq(shape[0])[:, None]
    wx = 2 * np.pi * sfft.rfftfreq(shape[1])[None, :]
    return (2 - 2 * np.cos(wy)) + (2 - 2 * np.cos(wx))


# The test images are the valid region of a blurred, larger scene, so the content beyond
# their border is unknown. The object is estimated on a canvas larger than the observation
# (by k on each side) and the model is compared to the observed pixels only: y = M (h * x).
class Problem:
    def __init__(self, img_lin, pad, workers=1):
        self.h, self.w = img_lin.shape[:2]
        self.pad = pad
        self.workers = workers
        self.shape = (self.h + 2 * pad, self.w + 2 * pad)
        self.mask = np.zeros(self.shape)
        self.mask[pad:pad + self.h, pad:pad + self.w] = 1.0
        self.y = []
        for ch in range(3):
            y = np.zeros(self.shape)
            y[pad:pad + self.h, pad:pad + self.w] = img_lin[..., ch]
            self.y.append(y)

    def crop(self, x):
        return x[self.pad:self.pad + self.h, self.pad:self.pad + self.w]

    def conv(self, x, H):
        return sfft.irfft2(sfft.rfft2(x, workers=self.workers) * H, s=self.shape, workers=self.workers)

    def conv_t(self, x, H):
        return sfft.irfft2(sfft.rfft2(x, workers=self.workers) * np.conj(H), s=self.shape, workers=self.workers)


def tikhonov_masked(prob, Hs, lam, D2, iters=150, tol=1e-6):
    """argmin_x ||M(h*x) - y||^2 + lam ||grad x||^2 on the extended canvas (conjugate gradients)."""
    out = np.empty((prob.h, prob.w, 3))
    for ch in range(3):
        H = Hs[ch]
        op = lambda v: prob.conv_t(prob.mask * prob.conv(v, H), H) + lam * sfft.irfft2(
            sfft.rfft2(v, workers=prob.workers) * D2, s=prob.shape, workers=prob.workers)
        b = prob.conv_t(prob.y[ch], H)
        x = np.full(prob.shape, prob.y[ch][prob.mask > 0].mean())
        r = b - op(x)
        p = r.copy()
        rs = (r * r).sum()
        b2 = (b * b).sum()
        for _ in range(iters):
            ap = op(p)
            a = rs / (p * ap).sum()
            x += a * p
            r -= a * ap
            rs_new = (r * r).sum()
            if rs_new < tol ** 2 * b2:
                break
            p = r + (rs_new / rs) * p
            rs = rs_new
        out[..., ch] = prob.crop(x)
    return out


def richardson_lucy_masked(prob, Hs, checkpoints, eps=1e-6):
    """Boundary-aware RL (Bertero & Boccacci 2005): x <- x * h^T(M y / (h*x)) / h^T(M)."""
    res = {}
    xs, wts = [], []
    for ch in range(3):
        xs.append(np.full(prob.shape, max(prob.y[ch][prob.mask > 0].mean(), eps)))
        wts.append(np.clip(prob.conv_t(prob.mask, Hs[ch]), eps, None))
    for it in range(1, max(checkpoints) + 1):
        for ch in range(3):
            est = np.clip(prob.conv(xs[ch], Hs[ch]), eps, None)
            xs[ch] = xs[ch] * prob.conv_t(prob.mask * prob.y[ch] / est, Hs[ch]) / wts[ch]
        if it in checkpoints:
            res[it] = np.stack([prob.crop(x) for x in xs], -1)
    return res
