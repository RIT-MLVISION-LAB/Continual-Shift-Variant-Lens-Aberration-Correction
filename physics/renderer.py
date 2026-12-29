"""
Single-exit-field forward model of the through-focus phase-mask PSF family (plan §1).

The field leaving the mask is fixed relative to the lens; between levels only its
distance to the sensor and its orientation change. For a beam converging to focus at
distance z4 behind the mask, Fresnel scaling gives, in normalised pupil coordinates
rho (unit = beam footprint radius on the mask):

    P_k(rho) = A(rho) exp(i 2pi [ phi(R_{-theta_k} rho) * lam0/lam  -  W_k |rho|^2 ])
    W_k      = delta_k / (8 Nw^2 lam s_k)             (defocus, waves)
    s_k      = 1 + delta_k / z4                         (mask-to-sensor / mask-to-focus)
    h_k(u)   = | FT{P_k}(u / (2 lam Nw s_k)) |^2        (sensor coordinate u)

The geometric outline (~|delta|/(2Nw)) is symmetric about focus; the mask's fine
structure scales with s_k, so z4 is identifiable from the asymmetry between mirror
levels. Verified against brute-force angular-spectrum propagation (NCC >= 0.992;
dropping s_k lowers it to 0.95 at delta/z4 = 7.5%).

The FT is a matrix Fourier transform evaluated directly on the (supersampled) sensor
grid, so the output pitch and window are free. The pupil must be sampled finely
enough that the MFT period 2 lam Nw s / d_rho exceeds the output window:
`required_pupil_samples` gives the minimum.

Unknowns (all differentiable): the mask phase (waves at lam0, on a low-res grid
upsampled to the pupil grid; optional n-fold symmetry), optional log-amplitude,
aperture radius, z4, the level spacing and per-level residuals, per-level rotation,
per-level centroid shift, per-channel spectral weights. Output channels are RGB.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NW = 8.17            # working f-number at the 16 ft object distance
STEP_MM = 1.191      # nominal lens travel per level (1.5 turns of a 1"-32 thread)
LAM0 = 0.55          # um, reference wavelength of the phase map
PINHOLE_UM = 4.2     # geometric image of the 200 um pinhole
NOMINAL_DEG = 540.0  # nominal rotation per level (1.5 turns)


def default_wavelengths(n=9):
    return torch.linspace(0.42, 0.68, n)


def spectral_prior(wl_um, temp_k=3100.0):
    """Halogen blackbody x Gaussian approximations of the IMX334 R/G/B responses
    (behind the IR-cut filter). Returns [3, W] weights (RGB), rows summing to 1."""
    wl = wl_um.double() * 1e-6
    h, c, kb = 6.626e-34, 2.998e8, 1.381e-23
    bb = 1.0 / (wl ** 5 * (torch.exp(h * c / (wl * kb * temp_k)) - 1.0))
    centers, sig = torch.tensor([0.600, 0.535, 0.460]), torch.tensor([0.040, 0.040, 0.035])
    qe = torch.exp(-0.5 * ((wl_um.double()[None] - centers[:, None]) / sig[:, None]) ** 2)
    w = qe * bb[None]
    return (w / w.sum(1, keepdim=True)).float()


def required_pupil_samples(window_um, extent=1.1, lam_min=0.42, s_min=0.85, nw=NW, multiple=64):
    n = 2 * extent * window_um / (2 * lam_min * nw * s_min)
    return int(math.ceil(n / multiple) * multiple)


def rotate_maps(x, deg):
    """x [B,1,n,n], deg [B] -> maps rotated about the centre (bilinear, zero outside)."""
    a = torch.deg2rad(deg)
    cos, sin = torch.cos(a), torch.sin(a)
    zero = torch.zeros_like(a)
    mat = torch.stack([torch.stack([cos, -sin, zero], -1), torch.stack([sin, cos, zero], -1)], 1)
    grid = F.affine_grid(mat, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)


class FamilyRenderer(nn.Module):
    def __init__(self, n_levels=9, n_pupil=768, phase_res=256, extent=1.1, wavelengths=None,
                 nfold=0, amplitude=False, z4_mm=60.0, theta0_deg=None, nw=NW, ref_level=4):
        super().__init__()
        self.L, self.n, self.extent, self.nfold, self.nw, self.ref = n_levels, n_pupil, extent, nfold, nw, ref_level
        wl = default_wavelengths() if wavelengths is None else torch.as_tensor(wavelengths, dtype=torch.float32)
        self.register_buffer('wl', wl)
        rho = (torch.arange(n_pupil, dtype=torch.float32) - (n_pupil - 1) / 2) * (2 * extent / n_pupil)
        self.register_buffer('rho', rho)
        self.register_buffer('rr', rho[None, :] ** 2 + rho[:, None] ** 2)
        self.d_rho = 2 * extent / n_pupil

        self.phase = nn.Parameter(0.01 * torch.randn(phase_res, phase_res))   # waves at LAM0 (small random start)
        self.log_amp = nn.Parameter(torch.zeros(phase_res, phase_res)) if amplitude else None
        self.log_aperture = nn.Parameter(torch.tensor(0.0))                    # radius 1.0 at init
        self.log_z4 = nn.Parameter(torch.tensor(math.log(z4_mm)))
        self.step = nn.Parameter(torch.tensor(STEP_MM))
        self.delta_ref = nn.Parameter(torch.tensor(0.0))                       # defocus of the reference level
        self.ddelta = nn.Parameter(torch.zeros(n_levels))                      # per-level residual (mm)
        k = torch.arange(n_levels, dtype=torch.float32) - ref_level
        self.register_buffer('k', k)
        nominal = NOMINAL_DEG * k if theta0_deg is None else torch.as_tensor(theta0_deg, dtype=torch.float32)
        self.register_buffer('theta_nominal', nominal)
        self.dtheta = nn.Parameter(torch.zeros(n_levels))                      # per-level residual (deg)
        self.shift = nn.Parameter(torch.zeros(n_levels, 2))                    # (y, x) centroid shift, um
        self.spec_logit = nn.Parameter(torch.log(spectral_prior(wl) + 1e-8))
        self.floor_log = nn.Parameter(torch.full((n_levels, 3), -9.0))          # uniform residual floor

    # ---- parameters in physical units -------------------------------------------------
    @property
    def z4(self):
        return self.log_z4.exp()

    def deltas(self):
        return self.delta_ref + self.step * self.k + self.ddelta

    def thetas(self):
        return self.theta_nominal + self.dtheta

    def spectral_weights(self):
        return torch.softmax(self.spec_logit, dim=1)

    def aperture(self):
        a = self.log_aperture.exp()
        return torch.sigmoid((a - self.rr.sqrt()) / self.d_rho)

    def _sym(self, m):
        if self.nfold <= 1:
            return m
        x = m[None, None].expand(self.nfold, 1, *m.shape)
        ang = torch.arange(self.nfold, device=m.device, dtype=m.dtype) * (360.0 / self.nfold)
        return rotate_maps(x, ang).mean(0)[0]

    def _up(self, m):
        return F.interpolate(m[None, None], size=(self.n, self.n), mode='bicubic', align_corners=False)[0, 0]

    def pupil_maps(self, levels, theta=None):
        """-> phase [L,n,n] (waves at LAM0) and amplitude [L,n,n] in each level's frame."""
        th = self.thetas()[levels] if theta is None else theta
        ph = self._up(self._sym(self.phase))
        maps = [ph]
        if self.log_amp is not None:
            maps.append(self._up(self._sym(self.log_amp)))
        x = torch.stack(maps, 0)[None].expand(len(levels), -1, -1, -1)   # [L, 1|2, n, n]
        x = rotate_maps(x.reshape(-1, 1, self.n, self.n), th.repeat_interleave(x.shape[1]))
        x = x.reshape(len(levels), -1, self.n, self.n)
        amp = self.aperture()[None] * (x[:, 1].exp() if self.log_amp is not None else 1.0)
        return x[:, 0], amp

    # ---- forward ------------------------------------------------------------------------
    def forward(self, levels, out_px, pitch_um, supersample=2, theta=None):
        """levels: LongTensor [L] -> per-channel PSFs [L, 3, out_px, out_px] on a grid of pitch
        `pitch_um`, centred on the optical axis plus each level's shift. Each channel sums to the
        fraction of its energy inside the window (<= 1)."""
        lam = self.wl                                         # [W] um
        delta = self.deltas()[levels]                         # [L] mm
        s = 1 + delta / self.z4                               # [L]
        wd = delta[:, None] / (8 * self.nw ** 2 * lam[None] * 1e-3 * s[:, None])    # [L, W] waves
        phi, amp = self.pupil_maps(levels, theta)
        psi = 2 * math.pi * (phi[:, None] * (LAM0 / lam)[None, :, None, None]
                             - wd[..., None, None] * self.rr[None, None])           # [L, W, n, n]
        pupil = torch.polar(amp[:, None].expand_as(psi).contiguous(), psi)

        m = out_px * supersample
        pq = pitch_um / supersample
        u = (torch.arange(m, device=lam.device, dtype=torch.float32) - (m - 1) / 2) * pq
        scale = 2 * lam[None, :, None] * self.nw * s[:, None, None]                 # [L, W, 1]
        sh = self.shift[levels]
        fy = (u[None, :] + sh[:, :1])[:, None, :] / scale                           # [L, W, m]
        fx = (u[None, :] + sh[:, 1:])[:, None, :] / scale
        ey = torch.polar(torch.ones_like(fy[..., None].expand(-1, -1, -1, self.n)),
                         -2 * math.pi * fy[..., None] * self.rho)                    # [L, W, m, n]
        ex = torch.polar(torch.ones_like(fx[..., None].expand(-1, -1, -1, self.n)),
                         -2 * math.pi * fx[..., None] * self.rho)
        field = ey @ pupil @ ex.transpose(-1, -2) * (self.d_rho ** 2)               # [L, W, m, m]

        energy = (amp ** 2).sum((-2, -1)) * self.d_rho ** 2                         # [L]
        df = pq / scale[..., 0]                                                     # [L, W]
        inten = field.real ** 2 + field.imag ** 2
        inten = inten * (df ** 2)[..., None, None] / energy[:, None, None, None]

        inten = self._pinhole(inten.flatten(0, 1), pq)
        inten = F.avg_pool2d(inten, supersample) * supersample ** 2
        inten = inten.reshape(len(levels), len(lam), out_px, out_px)
        return torch.einsum('lwyx,cw->lcyx', inten, self.spectral_weights())

    @staticmethod
    def _pinhole(x, pitch_um):
        r = PINHOLE_UM / 2 / pitch_um
        if r < 0.75:
            return x
        R = int(math.ceil(r))
        yy, xx = torch.meshgrid(torch.arange(-R, R + 1), torch.arange(-R, R + 1), indexing='ij')
        k = ((yy ** 2 + xx ** 2) <= r ** 2).float().to(x)
        k = (k / k.sum())[None, None]
        return F.conv2d(x[:, None], k, padding=R)[:, 0]

    def floors(self, levels, npix):
        return self.floor_log[levels].exp() / npix

    # ---- export ---------------------------------------------------------------------------
    @torch.no_grad()
    def render_native(self, levels, window_px=1024, pitch_um=2.0, chunk=1):
        """-> numpy [L, window, window, 3] RGB at native pitch (unnormalised window energy)."""
        out = []
        for i in range(0, len(levels), chunk):
            out.append(self.forward(levels[i:i + chunk], window_px, pitch_um).cpu())
        return torch.cat(out).permute(0, 2, 3, 1).numpy()

    def summary(self):
        th = self.thetas().detach().cpu().numpy()
        return {
            'z4_mm': float(self.z4), 'step_mm': float(self.step), 'delta_ref_mm': float(self.delta_ref),
            'delta_mm': self.deltas().detach().cpu().numpy().round(4).tolist(),
            'theta_deg': th.round(2).tolist(),
            'theta_step_mod72': [float(((b - a) % 72.0)) for a, b in zip(th[:-1], th[1:])],
            'aperture': float(self.log_aperture.exp()), 'nfold': self.nfold,
            'spectral_weights_rgb': self.spectral_weights().detach().cpu().numpy().round(4).tolist(),
            'wavelengths_um': self.wl.cpu().numpy().round(4).tolist(),
        }


def star_phase(res, spokes=5, depth_waves=0.5, width=0.4, radial_waves=0.1, seed=0, extent=1.1):
    """Synthetic star (spoke) phase mask for self-tests and simulated families: `spokes`
    binary spokes of duty `width`, depth `depth_waves`, plus a smooth random radial term."""
    x = (np.arange(res) - (res - 1) / 2) * (2 * extent / res)
    X, Y = np.meshgrid(x, x)
    t, r = np.arctan2(Y, X), np.hypot(X, Y)
    spoke = (np.cos(spokes * t) > np.cos(np.pi * width)).astype(np.float32)
    rng = np.random.default_rng(seed)
    radial = sum(rng.normal(0, radial_waves) * np.cos((j + 1) * np.pi * r) for j in range(3))
    return torch.tensor(depth_waves * spoke + radial, dtype=torch.float32)
