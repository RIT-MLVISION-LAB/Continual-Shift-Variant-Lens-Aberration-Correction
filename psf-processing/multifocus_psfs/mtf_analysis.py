"""
MTF characterisation of the measured through-focus PSF family.

Input : --psf-dir containing F0.npy ... F8.npy (float, background-subtracted HDR PSFs,
        2D or HxWx3). All PSFs must share the same pixel pitch and the same
        (uniform) downsampling factor -- see hard rule #1 in the project plan.
Output: mtf_cache.npz  (mtf stack + frequency axis, consumed by band_mismatch.py)
        fig_mtf2d.pdf          2D log-MTF maps, one panel per defocus level
        fig_mtf_azimuthal.pdf  1D slices along fixed azimuths (the honest null figure)
        fig_mtf_radial.pdf     radial averages (smooth summary; hides nulls)
        psf_summary.csv        per-level scalars for the metric-defocus axis
"""

import argparse
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_psfs(psf_dir, channel):
    paths = sorted(glob.glob(os.path.join(psf_dir, "*.npy")))
    labels = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    psfs = []
    for p in paths:
        a = np.load(p).astype(np.float64)
        if a.ndim == 3:
            a = a.mean(-1) if channel == "mean" else a[..., int(channel)]
        psfs.append(a / a.sum())
    return labels, psfs


def compute_mtf(psfs, n_fft):
    stack = np.stack([np.abs(np.fft.fftshift(np.fft.fft2(p, s=(n_fft, n_fft)))) for p in psfs])
    f = np.fft.fftshift(np.fft.fftfreq(n_fft))  # cycles / pixel
    return stack, f


def encircled_radius(psf, frac):
    cy, cx = np.unravel_index(np.argmax(psf), psf.shape)
    yy, xx = np.mgrid[: psf.shape[0], : psf.shape[1]]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).ravel()
    order = np.argsort(r)
    cum = np.cumsum(psf.ravel()[order])
    return r[order][np.searchsorted(cum, frac * cum[-1])]


def radial_average(mtf, rgrid, edges):
    idx = np.digitize(rgrid.ravel(), edges) - 1
    v = mtf.ravel()
    keep = (idx >= 0) & (idx < len(edges) - 1)
    s = np.bincount(idx[keep], weights=v[keep], minlength=len(edges) - 1)
    c = np.bincount(idx[keep], minlength=len(edges) - 1)
    return s / np.maximum(c, 1)


def azimuthal_slice(mtf, f, angle_deg, r_samples):
    a = np.deg2rad(angle_deg)
    fx, fy = r_samples * np.cos(a), r_samples * np.sin(a)
    ix = np.searchsorted(f, fx)
    iy = np.searchsorted(f, fy)
    return mtf[np.clip(iy, 0, len(f) - 1), np.clip(ix, 0, len(f) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out-dir", default="mtf_out")
    ap.add_argument("--n-fft", type=int, default=2048)
    ap.add_argument("--channel", default="mean")
    ap.add_argument("--step-mm", type=float, default=1.191, help="axial travel per level (1.5 turns x 0.794 mm)")
    ap.add_argument("--fnum", type=float, default=8.0)
    ap.add_argument("--wavelength-um", type=float, default=0.550)
    ap.add_argument("--focus-index", type=int, default=4)
    ap.add_argument("--azimuths", type=float, nargs="+", default=[0, 22.5, 45, 67.5])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    labels, psfs = load_psfs(args.psf_dir, args.channel)
    mtf, f = compute_mtf(psfs, args.n_fft)
    n = len(labels)

    fx, fy = np.meshgrid(f, f)
    rgrid = np.sqrt(fx ** 2 + fy ** 2)
    disk = rgrid <= 0.5

    # Measured MTFs floor at HDR residual noise; nulls are deep dips, not zeros.
    floor = np.median(mtf[:, (rgrid > 0.45) & disk], axis=1)

    signed = np.arange(n) - args.focus_index
    dz_mm = signed * args.step_mm
    w20_waves = dz_mm * 1e3 / (8 * args.fnum ** 2) / args.wavelength_um  # P-V defocus OPD

    np.savez_compressed(
        os.path.join(args.out_dir, "mtf_cache.npz"),
        mtf=mtf.astype(np.float32), freq=f, labels=np.array(labels),
        floor=floor, dz_mm=dz_mm, w20_waves=w20_waves,
    )

    # --- per-level scalars -------------------------------------------------
    edges = np.linspace(0, 0.5, 257)
    rc = 0.5 * (edges[:-1] + edges[1:])
    radial = np.stack([radial_average(m, rgrid, edges) for m in mtf])
    with open(os.path.join(args.out_dir, "psf_summary.csv"), "w") as fh:
        fh.write("level,dz_mm,w20_waves,ee90_px,mtf_area,f_first_null,noise_floor\n")
        for i, lab in enumerate(labels):
            slc = azimuthal_slice(mtf[i], f, 0.0, rc)
            below = np.where(slc < 10 * floor[i])[0]
            fnull = rc[below[0]] if len(below) else np.nan
            fh.write(f"{lab},{dz_mm[i]:.3f},{w20_waves[i]:.2f},{encircled_radius(psfs[i], 0.9):.1f},"
                     f"{radial[i].sum() * (rc[1] - rc[0]):.5f},{fnull:.4f},{floor[i]:.3e}\n")

    # --- Fig 1: 2D log-MTF maps -------------------------------------------
    lo, hi = -5.0, 0.0
    fig, axes = plt.subplots(1, n, figsize=(1.55 * n, 2.1))
    half = args.n_fft // 2
    k = int(0.5 / (f[1] - f[0]))
    sl = slice(half - k, half + k)
    for i, ax in enumerate(np.atleast_1d(axes)):
        im = ax.imshow(np.log10(mtf[i, sl, sl] + 1e-6), vmin=lo, vmax=hi,
                       extent=[-0.5, 0.5, -0.5, 0.5], cmap="magma")
        ax.set_title(f"{labels[i]}\n{w20_waves[i]:+.1f}$\\lambda$", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="$\\log_{10}$ MTF")
    fig.savefig(os.path.join(args.out_dir, "fig_mtf2d.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    colors = plt.cm.coolwarm(np.linspace(0, 1, n))

    # --- Fig 2: azimuthal slices (nulls survive here) ----------------------
    fig, axes = plt.subplots(1, len(args.azimuths), figsize=(3.1 * len(args.azimuths), 2.7), sharey=True)
    for ax, ang in zip(np.atleast_1d(axes), args.azimuths):
        for i in range(n):
            ax.semilogy(rc, azimuthal_slice(mtf[i], f, ang, rc) + 1e-8, color=colors[i], lw=1.1, label=labels[i])
        ax.axhline(floor.mean(), color="k", ls=":", lw=0.8)
        ax.set_title(f"azimuth {ang:g}$^\\circ$", fontsize=9)
        ax.set_xlabel("cycles / pixel")
    np.atleast_1d(axes)[0].set_ylabel("MTF")
    np.atleast_1d(axes)[-1].legend(fontsize=6, ncol=2)
    fig.savefig(os.path.join(args.out_dir, "fig_mtf_azimuthal.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # --- Fig 3: radial averages -------------------------------------------
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for i in range(n):
        ax.semilogy(rc, radial[i] + 1e-8, color=colors[i], lw=1.2, label=f"{labels[i]} ({w20_waves[i]:+.1f}$\\lambda$)")
    ax.axhline(floor.mean(), color="k", ls=":", lw=0.8)
    ax.set_xlabel("cycles / pixel"); ax.set_ylabel("radially averaged MTF")
    ax.legend(fontsize=6, ncol=2)
    fig.savefig(os.path.join(args.out_dir, "fig_mtf_radial.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"wrote {args.out_dir}/mtf_cache.npz and 3 figures for {n} levels")


if __name__ == "__main__":
    main()