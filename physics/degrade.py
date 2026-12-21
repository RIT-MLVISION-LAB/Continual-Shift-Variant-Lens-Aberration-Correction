"""
D-pipe: on-the-fly image formation for the defocus family.

    sRGB GT crop (out + k)  ->  linear  ->  per-sample, per-channel FFT blur
    with a normalised PSF   ->  Poisson-Gaussian noise (var = a*x + b)
    ->  sRGB  ->  8-bit quantise  ->  valid centre crop (out)

Geometry. A GT crop of side n = out + k is blurred with a k x k kernel. The
output pixel i (in GT coordinates) is
    lq[i] = sum_j h[j] * x[i + c - j],   c = (k - 1) // 2,
which is exactly scipy.signal.fftconvolve(..., mode='same') as used by
psf-processing/psf_convolve.py. With n = out + k the centre `out` crop starts at
offset k//2 and every output pixel has full kernel support inside the crop, so a
size-n circular FFT gives the linear (valid) result with no padding and no
boundary model. The GT target is the same centre crop of the clean input.

Training: 352 GT crop, k = 128 -> 224 patch. Eval writer: 640 -> 512.

The PSF source is whatever [L, 3, k, k] tensor is handed in (measured bank now;
rendered samples or an external TTA kernel later via `blur_with`).
"""
import json

import torch
import torch.nn.functional as F


def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def load_noise(spec):
    """None / 'none' -> None; path to noise.json -> (a, b); dict with a, b -> (a, b)."""
    if spec is None or spec == 'none':
        return None
    if isinstance(spec, str):
        with open(spec) as f:
            spec = json.load(f)
    return float(spec['a']), float(spec['b'])


def add_noise(lin, noise, generator=None):
    """Heteroscedastic Gaussian approximation of Poisson-Gaussian noise in linear space."""
    if noise is None:
        return lin
    a, b = noise
    std = (a * lin.clamp(min=0) + b).sqrt()
    n = torch.randn(lin.shape, generator=generator, device=lin.device, dtype=lin.dtype)
    return lin + std * n


def quantize8(x):
    return torch.round(x * 255.0) / 255.0


class DefocusDegrader:
    def __init__(self, psfs, noise=None, quantize=True):
        """psfs: [L, 3, k, k] (RGB, channels sum to 1); noise: None or (a, b)."""
        psfs = torch.as_tensor(psfs, dtype=torch.float32)
        assert psfs.ndim == 4 and psfs.shape[1] == 3 and psfs.shape[2] == psfs.shape[3]
        self.psfs = psfs
        self.k = psfs.shape[-1]
        self.noise = noise
        self.quantize = quantize
        self._otf = {}

    @property
    def num_psfs(self):
        return self.psfs.shape[0]

    def to(self, device):
        self.psfs = self.psfs.to(device)
        self._otf = {}
        return self

    def _otf_for(self, psfs, nh, nw):
        h = F.pad(psfs, (0, nw - self.k, 0, nh - self.k))
        return torch.fft.rfft2(h)

    def otf(self, nh, nw):
        key = (nh, nw)
        if key not in self._otf:
            self._otf[key] = self._otf_for(self.psfs, nh, nw)
        return self._otf[key]

    def _blur(self, lin, H):
        nh, nw = lin.shape[-2:]
        y = torch.fft.irfft2(torch.fft.rfft2(lin) * H, s=(nh, nw))
        s = self.k - 1  # = k//2 (centre offset) + (k-1)//2 (kernel anchor)
        return y[..., s:nh - 1, s:nw - 1]  # length n - k = out

    def blur(self, lin, ids):
        """lin [B,3,out+k,out+k] linear; ids LongTensor [B] into the bank -> [B,3,out,out]."""
        return self._blur(lin, self.otf(*lin.shape[-2:])[ids])

    def blur_with(self, lin, psfs):
        """Blur with explicit per-sample kernels psfs [B,3,k,k] (rendered / external)."""
        return self._blur(lin, self._otf_for(psfs.to(lin), *lin.shape[-2:]))

    def finish(self, y_lin, generator=None):
        y = add_noise(y_lin, self.noise, generator)
        y = linear_to_srgb(y)
        return quantize8(y) if self.quantize else y

    def crop_gt(self, gt):
        o = self.k // 2
        nh, nw = gt.shape[-2:]
        return gt[..., o:o + nh - self.k, o:o + nw - self.k]

    @torch.no_grad()
    def __call__(self, gt_srgb, ids, generator=None):
        """gt_srgb [B,3,out+k,out+k] in [0,1] -> (lq, gt), both [B,3,out,out]."""
        y = self.blur(srgb_to_linear(gt_srgb), ids)
        return self.finish(y, generator), self.crop_gt(gt_srgb)
