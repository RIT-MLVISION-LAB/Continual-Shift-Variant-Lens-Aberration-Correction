"""
Residual-spectrum analysis in the style of AdaIR Fig. 1, extended with the
angular dimension that radial profiles integrate away.

Each --set is NAME:LQ_DIR:GT_DIR with matching filenames. Pass the five AiO
benchmark tasks and the defocus configurations in one call to get them on
shared axes.

  python residual_spectra.py \
      --set denoise:/data/BSD68_25:/data/BSD68_gt \
      --set derain:/data/Rain100L/input:/data/Rain100L/target \
      --set f4:/data/defocus/f4/lq:/data/defocus/gt \
      --set f6:/data/defocus/f6/lq:/data/defocus/gt \
      --tag-group benchmark:denoise,derain --tag-group defocus:f4,f6

python residual_spectra.py \
--set denoise:../../restormer/Motion_Deblurring/Datasets/test/D1_gaussian_denoising/CBSD68_sigma25/degraded:../../restormer/Motion_Deblurring/Datasets/test/D1_gaussian_denoising/CBSD68_sigma25/gt \
--set deblur:../../../Sensor-Protection/AiO-Datasets/Test/deblur/blur:../../../Sensor-Protection/AiO-Datasets/Test/deblur/sharp \
--set derain:../../restormer/Motion_Deblurring/Datasets/test/D3_image_deraining/Rain100L/degraded:../../restormer/Motion_Deblurring/Datasets/test/D3_image_deraining/Rain100L/gt \
--set dehaze:../../restormer/Motion_Deblurring/Datasets/test/D4_image_dehazing/SOTS_Outdoor/degraded:../../restormer/Motion_Deblurring/Datasets/test/D4_image_dehazing/SOTS_Outdoor/gt \
--set lowlight:../../restormer/Motion_Deblurring/Datasets/test/D5_lowlight_enhancement/LOL_v1/degraded:../../restormer/Motion_Deblurring/Datasets/test/D5_lowlight_enhancement/LOL_v1/gt \
--set f0:../../datasets/multifocus_psfs/psf_f0_192_convolved_div2k/val/blur:../../datasets/DIV2K/DIV2K_valid_HR \
--set f1:../../datasets/multifocus_psfs/psf_f1_192_convolved_div2k/val/blur:../../datasets/DIV2K/DIV2K_valid_HR \
--set f2:../../datasets/multifocus_psfs/psf_f2_192_convolved_div2k/val/blur:../../datasets/DIV2K/DIV2K_valid_HR \
--set f3:../../datasets/multifocus_psfs/psf_f3_192_convolved_div2k/val/blur:../../datasets/DIV2K/DIV2K_valid_HR \
--set f4:../../datasets/multifocus_psfs/psf_f4_192_convolved_div2k/val/blur:../../datasets/DIV2K/DIV2K_valid_HR \
--set f5:../../datasets/multifocus_psfs/psf_f5_192_convolved_div2k/val/blur:../../datasets/DIV2K/DIV2K_valid_HR \
--set f6:../../datasets/multifocus_psfs/psf_f6_192_convolved_div2k/val/blur:../../datasets/DIV2K/DIV2K_valid_HR \
--set f7:../../datasets/multifocus_psfs/psf_f7_192_convolved_div2k/val/blur:../../datasets/DIV2K/DIV2K_valid_HR \
--set f8:../../datasets/multifocus_psfs/psf_f8_192_convolved_div2k/val/blur:../../datasets/DIV2K/DIV2K_valid_HR \
--tag-group benchmark:denoise,deblur,derain,dehaze,lowlight \
--tag-group defocus:f0,f1,f2,f3,f4,f5,f6,f7,f8

Outputs fig_residual_2d.pdf, fig_residual_radial.pdf, fig_residual_angular.pdf,
residual_profiles.npz
"""

import argparse
import os

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_gray(path, size, crop):
    im = Image.open(path).convert("L")
    if crop:
        w, h = im.size
        im = im.crop(((w - size) // 2, (h - size) // 2, (w + size) // 2, (h + size) // 2))
    else:
        im = im.resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.float64) / 255.0


def mean_residual_spectrum(lq_dir, gt_dir, size, n_images, crop):
    names = sorted(os.listdir(lq_dir))[:n_images]
    # Hann window: without it the non-periodic image edges put a bright cross on
    # the 0/90/180 axes that swamps any real orientation structure.
    w = np.hanning(size)
    win = np.outer(w, w)
    acc = np.zeros((size, size))
    for name in names:
        lq = load_gray(os.path.join(lq_dir, name), size, crop)
        gt = load_gray(os.path.join(gt_dir, name), size, crop)
        acc += np.abs(np.fft.fftshift(np.fft.fft2((gt - lq) * win)))
    return acc / len(names)


def radial_profile(spec, nbins=64):
    n = spec.shape[0]
    c = np.arange(n) - n // 2
    r = np.sqrt(c[:, None] ** 2 + c[None, :] ** 2) / (n / 2)
    edges = np.linspace(0, 1.0, nbins + 1)
    idx = np.clip(np.digitize(r.ravel(), edges) - 1, 0, nbins - 1)
    s = np.bincount(idx, weights=spec.ravel(), minlength=nbins)
    return s / np.bincount(idx, minlength=nbins), 0.5 * (edges[:-1] + edges[1:])


def angular_profile(spec, r_lo, r_hi, nbins=90):
    """Mean magnitude per orientation within an annulus, normalised to unit mean.
    Radial profiles average over exactly this axis, so anisotropic families that
    look identical radially separate here."""
    n = spec.shape[0]
    c = np.arange(n) - n // 2
    r = np.sqrt(c[:, None] ** 2 + c[None, :] ** 2) / (n / 2)
    th = np.mod(np.arctan2(c[:, None] * np.ones(n), np.ones(n)[:, None] * c), np.pi)
    m = (r >= r_lo) & (r <= r_hi)
    idx = np.clip((th[m] / np.pi * nbins).astype(int), 0, nbins - 1)
    s = np.bincount(idx, weights=spec[m], minlength=nbins)
    p = s / np.maximum(np.bincount(idx, minlength=nbins), 1)
    return p / p.mean(), np.linspace(0, 180, nbins, endpoint=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="NAME:LQ_DIR:GT_DIR")
    ap.add_argument("--tag-group", action="append", default=[], help="GROUP:name1,name2,...")
    ap.add_argument("--out-dir", default="residual_out")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--crop", action="store_true",
                    help="centre-crop at native scale instead of resizing; preserves kernel scale")
    ap.add_argument("--n-images", type=int, default=50)
    ap.add_argument("--annulus", type=float, nargs=2, default=[0.10, 0.35])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    names, specs = [], []
    for s in args.set:
        name, lq, gt = s.split(":")
        names.append(name)
        specs.append(mean_residual_spectrum(lq, gt, args.size, args.n_images, args.crop))
        print(f"{name}: done")

    groups = {}
    for g in args.tag_group:
        gname, members = g.split(":")
        groups[gname] = members.split(",")
    if not groups:
        groups = {"all": names}

    radials = {n: radial_profile(s)[0] for n, s in zip(names, specs)}
    rc = radial_profile(specs[0])[1]
    angs = {n: angular_profile(s, *args.annulus)[0] for n, s in zip(names, specs)}
    ac = angular_profile(specs[0], *args.annulus)[1]
    np.savez(os.path.join(args.out_dir, "residual_profiles.npz"),
             names=np.array(names), radial=np.stack([radials[n] for n in names]),
             angular=np.stack([angs[n] for n in names]), r=rc, theta=ac)

    lg = np.stack([np.log10(s + 1e-8) for s in specs])
    vmin, vmax = np.percentile(lg, 2), lg.max()
    fig, axes = plt.subplots(1, len(names), figsize=(1.6 * len(names), 2.1))
    for ax, n, s in zip(np.atleast_1d(axes), names, specs):
        im = ax.imshow(np.log10(s + 1e-8), vmin=vmin, vmax=vmax, cmap="magma")
        ax.set_title(n, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="$\\log_{10}$ |residual FFT|")
    fig.savefig(os.path.join(args.out_dir, "fig_residual_2d.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    for fname, data, x, xlabel, ylabel in [
        ("fig_residual_radial.pdf", radials, rc, "normalised radial frequency", "mean |residual FFT|"),
        ("fig_residual_angular.pdf", angs, ac, "orientation (deg)",
         f"normalised angular power, r$\\in${args.annulus}"),
    ]:
        fig, axes = plt.subplots(1, len(groups), figsize=(4.4 * len(groups), 3.0), sharey=True, squeeze=False)
        for ax, (gname, members) in zip(axes[0], groups.items()):
            cm = plt.cm.coolwarm(np.linspace(0, 1, len(members)))
            for c, n in zip(cm, members):
                ax.plot(x, data[n], color=c, lw=1.3, label=n)
            if "radial" in fname:
                ax.set_yscale("log")
            ax.set_title(gname, fontsize=10); ax.set_xlabel(xlabel); ax.legend(fontsize=7, ncol=2)
        axes[0][0].set_ylabel(ylabel)
        fig.savefig(os.path.join(args.out_dir, fname), bbox_inches="tight", dpi=300)
        plt.close(fig)

    for gname, members in groups.items():
        R = np.stack([radials[n] for n in members]); A = np.stack([angs[n] for n in members])
        sep = lambda M: np.mean([np.abs(M[i] - M[j]).mean() / np.abs(M).mean()
                                 for i in range(len(M)) for j in range(i + 1, len(M))])
        print(f"{gname}: mean pairwise separation  radial={sep(R):.4f}  angular={sep(A):.4f}")


if __name__ == "__main__":
    main()
