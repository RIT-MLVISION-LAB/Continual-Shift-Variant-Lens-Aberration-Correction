"""
Operator-side counterpart to residual_spectra.py: content-free analysis of the
measured PSF family.

Answers three questions the paper needs:
  1. Are configurations that look identical radially actually distinct?
     -> radial vs angular vs full-2D dissimilarity matrices.
  2. How much of that distinctness is mask rotation?
     -> relative orientation from circular cross-correlation of angular profiles.
  3. Which k configurations should be the training set?
     -> farthest-point sampling on the measured dissimilarity, an a priori rule
        that does not look at any restoration result.

  python psf_angular.py --psf-dir /data/psfs --k 3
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
    labels, psfs = [], []
    for p in paths:
        a = np.load(p).astype(np.float64)
        if a.ndim == 3:
            a = a.mean(-1) if channel == "mean" else a[..., int(channel)]
        labels.append(os.path.splitext(os.path.basename(p))[0].split("_")[1])
        psfs.append(a / a.sum())
    return labels, psfs


def grids(n):
    c = np.arange(n) - n // 2
    y, x = c[:, None] * np.ones(n), np.ones(n)[:, None] * c
    return np.sqrt(y ** 2 + x ** 2) / (n / 2), np.mod(np.arctan2(y, x), 2 * np.pi)


def profiles(mtf, r, th, r_lo, r_hi, nrad=64, nang=180):
    ridx = np.clip((r.ravel() * nrad).astype(int), 0, nrad - 1)
    rad = np.bincount(ridx, weights=mtf.ravel(), minlength=nrad) / np.bincount(ridx, minlength=nrad)
    m = (r >= r_lo) & (r <= r_hi)
    aidx = np.clip((th[m] / (2 * np.pi) * nang).astype(int), 0, nang - 1)
    ang = np.bincount(aidx, weights=mtf[m], minlength=nang) / np.maximum(np.bincount(aidx, minlength=nang), 1)
    return rad / rad.max(), ang / ang.mean()


def rel_rotation(a, b):
    """Circular cross-correlation peak: how far b is rotated from a, in degrees."""
    c = np.fft.irfft(np.fft.rfft(a - a.mean()) * np.conj(np.fft.rfft(b - b.mean())), n=len(a))
    return np.argmax(c) * 360.0 / len(a)


def fps(D, k):
    """Farthest-point sampling: greedy max-min coverage of the family."""
    sel = [int(np.argmax(D.sum(1)))]
    while len(sel) < k:
        sel.append(int(np.argmax(D[:, sel].min(1))))
    return sel


def heat(ax, m, labels, title):
    im = ax.imshow(m, cmap="viridis")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(title, fontsize=9); plt.colorbar(im, ax=ax, fraction=0.046)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out-dir", default="angular_out")
    ap.add_argument("--n-fft", type=int, default=1024)
    ap.add_argument("--channel", default="mean")
    ap.add_argument("--annulus", type=float, nargs=2, default=[0.05, 0.30],
                    help="normalised radius band, keep inside the measured noise floor")
    ap.add_argument("--k", type=int, default=3, help="training configurations to select")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    labels, psfs = load_psfs(args.psf_dir, args.channel)
    n, N = len(labels), args.n_fft
    mtf = np.stack([np.abs(np.fft.fftshift(np.fft.fft2(p, s=(N, N)))) for p in psfs])
    r, th = grids(N)

    rad = np.stack([profiles(m, r, th, *args.annulus)[0] for m in mtf])
    ang = np.stack([profiles(m, r, th, *args.annulus)[1] for m in mtf])

    band = (r >= args.annulus[0]) & (r <= args.annulus[1])
    full = np.stack([np.log10(m[band] + 1e-6) for m in mtf])
    norm = lambda M: np.stack([[np.abs(M[i] - M[j]).mean() for j in range(n)] for i in range(n)]) / np.abs(M).mean()

    D_rad, D_ang, D_full = norm(rad), norm(ang), norm(full)
    rot = np.array([[rel_rotation(ang[i], ang[j]) for j in range(n)] for i in range(n)])
    D_psf = norm(np.stack([p.ravel() / p.max() for p in psfs])) if len(set(p.shape for p in psfs)) == 1 else None

    sel = fps(D_full, args.k)
    print("radial dissimilarity mean off-diag: %.4f" % D_rad[~np.eye(n, dtype=bool)].mean())
    print("angular dissimilarity mean off-diag: %.4f" % D_ang[~np.eye(n, dtype=bool)].mean())
    print("full 2D dissimilarity mean off-diag: %.4f" % D_full[~np.eye(n, dtype=bool)].mean())
    if D_psf is not None:
        i, j = np.unravel_index(np.argmin(D_psf + np.eye(n) * 1e9), (n, n))
        print(f"closest PSF pair (duplicate check): {labels[i]} / {labels[j]}  d={D_psf[i, j]:.4f}")
    print(f"\nfarthest-point selection of {args.k}: {[labels[s] for s in sel]}")
    print("relative orientation vs " + labels[0] + ": " +
          ", ".join(f"{labels[j]}={rot[0, j]:.0f}deg" for j in range(n)))

    np.savez(os.path.join(args.out_dir, "psf_angular.npz"), labels=np.array(labels),
             radial=rad, angular=ang, D_rad=D_rad, D_ang=D_ang, D_full=D_full,
             rotation=rot, selection=np.array([labels[s] for s in sel]))

    colors = plt.cm.coolwarm(np.linspace(0, 1, n))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0))
    rx = np.linspace(0, 1, rad.shape[1])
    for i in range(n):
        axes[0].semilogy(rx, rad[i], color=colors[i], lw=1.2, label=labels[i])
        axes[1].plot(np.linspace(0, 360, ang.shape[1], endpoint=False), ang[i], color=colors[i], lw=1.2)
    axes[0].set_xlabel("normalised radial frequency"); axes[0].set_ylabel("normalised MTF")
    axes[0].set_title("radial: near-degenerate", fontsize=10); axes[0].legend(fontsize=6, ncol=2)
    axes[1].set_xlabel("orientation (deg)"); axes[1].set_ylabel("normalised angular power")
    axes[1].set_title(f"angular, r$\\in${args.annulus}: separable", fontsize=10)
    fig.savefig(os.path.join(args.out_dir, "fig_psf_profiles.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    heat(axes[0], D_rad, labels, "radial-only dissimilarity")
    heat(axes[1], D_ang, labels, "angular dissimilarity")
    heat(axes[2], D_full, labels, "full 2D log-MTF dissimilarity")
    fig.savefig(os.path.join(args.out_dir, "fig_psf_dissimilarity.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()