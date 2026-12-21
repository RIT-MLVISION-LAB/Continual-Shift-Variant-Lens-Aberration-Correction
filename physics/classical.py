"""
Classical non-blind baselines in the same image-formation convention as
physics/degrade.py (lq[i] = sum_j h[j] x[i + c - j], c = (k-1)//2, in linear RGB).

Both work in linear space on the sRGB-decoded input, on a reflect-padded canvas
(pad = k) so the circular FFT model does not wrap the border into the image.

  wiener:  X = conj(H) Y / (|H|^2 + lam * |D|^2),   |D|^2 = finite-difference
           gradient energy, i.e. a 1/f^2 image prior; lam plays the role of the
           noise-to-signal ratio and is tuned per level on the validation set.
  richardson_lucy: multiplicative EM updates; the iteration count is the
           regulariser and is tuned on the validation set.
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


class Canvas:
    """Reflect-padded spectra of one image (per channel), reused across kernels / lambdas."""

    def __init__(self, img_lin, pad, workers=1):
        self.h, self.w = img_lin.shape[:2]
        self.pad = pad
        self.workers = workers
        p = np.pad(img_lin, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')
        self.shape = p.shape[:2]
        self.padded = p
        self.Y = [sfft.rfft2(p[..., ch], workers=workers) for ch in range(3)]

    def crop(self, x):
        return x[self.pad:self.pad + self.h, self.pad:self.pad + self.w]


def wiener(canvas, Hs, lam, D2):
    """Hs: per-channel OTFs at canvas.shape -> restored linear image."""
    out = np.empty((canvas.h, canvas.w, 3))
    for ch in range(3):
        H = Hs[ch]
        X = np.conj(H) * canvas.Y[ch] / (np.abs(H) ** 2 + lam * D2)
        out[..., ch] = canvas.crop(sfft.irfft2(X, s=canvas.shape, workers=canvas.workers))
    return out


def richardson_lucy(canvas, Hs, checkpoints, eps=1e-6):
    """-> {iters: restored linear image} at each checkpoint."""
    w = canvas.workers
    res = {}
    xs = [np.clip(canvas.padded[..., ch], eps, None) for ch in range(3)]
    ys = [np.clip(canvas.padded[..., ch], 0, None) for ch in range(3)]
    for it in range(1, max(checkpoints) + 1):
        for ch in range(3):
            H = Hs[ch]
            est = sfft.irfft2(sfft.rfft2(xs[ch], workers=w) * H, s=canvas.shape, workers=w)
            ratio = ys[ch] / np.clip(est, eps, None)
            xs[ch] = xs[ch] * sfft.irfft2(sfft.rfft2(ratio, workers=w) * np.conj(H), s=canvas.shape, workers=w)
        if it in checkpoints:
            res[it] = np.stack([canvas.crop(x) for x in xs], -1)
    return res
