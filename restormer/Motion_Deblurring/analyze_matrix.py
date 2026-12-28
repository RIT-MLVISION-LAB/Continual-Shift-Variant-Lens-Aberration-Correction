"""
Turn the long-form CSV from test_defocus.py into the cross-generalisation
analysis.

Three views of the same matrix, because raw PSNR alone is not interpretable
across columns (levels differ in intrinsic difficulty):
    P        raw PSNR, expert i tested on level j
    gain     P - degraded input        -> negative means worse than doing nothing
    transfer P(i,j) - P(j,j)           -> how much of level j's ceiling survives

Then: does any measured PSF dissimilarity predict transfer? Every square matrix
found in the --predictors files is correlated against transfer, together with a
naive |level index| control. Everything is reported, nothing is selected -- if
the control wins, that is the result.

    python analyze_matrix.py --csv defocus_results/defocus_matrix.csv \
        --predictors angular_out/psf_angular.npz --out-dir transfer_results
"""

import argparse
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


def train_level(tag):
    m = re.search(r"f\d+", tag.lower())
    return m.group(0) if m else None


def load_matrix(csv_paths, input_tag, arch):
    df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    df = df.drop_duplicates(subset=["tag", "test_level"], keep="last")
    inp = df[df.tag == input_tag].set_index("test_level").psnr
    rest = df[df.tag != input_tag]
    if arch:
        rest = rest[rest.arch == arch]
    rest = rest.assign(train_level=rest.tag.map(train_level)).dropna(subset=["train_level"])
    P = rest.pivot_table(index="train_level", columns="test_level", values="psnr")
    levels = sorted(set(P.index) & set(P.columns) & set(inp.index), key=lambda s: int(s[1:]))
    return P.loc[levels, levels].values, inp.loc[levels].values, levels


def permutation_p(pred, target, rho, n_perm=2000, seed=0):
    """Off-diagonal cells share rows and columns, so the analytic p-value is
    optimistic. Permute level identity instead and rebuild the whole matrix."""
    rng = np.random.default_rng(seed)
    n = pred.shape[0]
    off = ~np.eye(n, dtype=bool)
    null = np.empty(n_perm)
    for k in range(n_perm):
        q = rng.permutation(n)
        null[k] = spearmanr(pred[np.ix_(q, q)][off], target[off])[0]
    return (np.abs(null) >= abs(rho)).mean()


def heat(ax, m, labels, title, cmap="viridis", fmt="{:.2f}"):
    im = ax.imshow(m, cmap=cmap)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("tested on"); ax.set_ylabel("trained on"); ax.set_title(title, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=5.5,
                    color="w" if m[i, j] < m.mean() else "k")
    plt.colorbar(im, ax=ax, fraction=0.046)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--predictors", nargs="*", default=[], help="npz files of NxN dissimilarity matrices")
    ap.add_argument("--out-dir", default="transfer_results")
    ap.add_argument("--input-tag", default="input")
    ap.add_argument("--arch", default=None, help="restrict to one arch, e.g. Restormer")
    ap.add_argument("--n-perm", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    P, inp, levels = load_matrix(args.csv, args.input_tag, args.arch)
    n = len(levels)
    off = ~np.eye(n, dtype=bool)
    gain = P - inp[None, :]
    transfer = P - np.diag(P)[None, :]

    print(f"levels: {levels}\n")
    print("degraded input PSNR : " + "  ".join(f"{l}={v:.2f}" for l, v in zip(levels, inp)))
    print("expert ceiling      : " + "  ".join(f"{l}={v:.2f}" for l, v in zip(levels, np.diag(P))))
    print(f"\nin-domain gain over input : mean {np.diag(gain).mean():+.2f} dB")
    print(f"off-diagonal gain         : mean {gain[off].mean():+.2f} dB, "
          f"min {gain[off].min():+.2f} dB")
    print(f"off-diagonal cells worse than doing nothing: "
          f"{(gain[off] < 0).sum()}/{off.sum()} ({(gain[off] < 0).mean() * 100:.1f}%)")
    print(f"transfer loss             : mean {transfer[off].mean():.2f} dB, "
          f"worst {transfer[off].min():.2f} dB")

    pd.DataFrame(P, index=levels, columns=levels).to_csv(os.path.join(args.out_dir, "psnr.csv"))
    pd.DataFrame(gain, index=levels, columns=levels).to_csv(os.path.join(args.out_dir, "gain.csv"))
    pd.DataFrame(transfer, index=levels, columns=levels).to_csv(os.path.join(args.out_dir, "transfer.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    heat(axes[0], P, levels, "PSNR (dB)")
    heat(axes[1], gain, levels, "gain over degraded input (dB)", cmap="RdBu_r")
    heat(axes[2], transfer, levels, "transfer: PSNR(i,j) - PSNR(j,j)", cmap="magma")
    fig.savefig(os.path.join(args.out_dir, "fig_matrices.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    idx = np.array([int(l[1:]) for l in levels], dtype=float)
    preds = {"|level index| (control)": np.abs(idx[:, None] - idx[None, :])}
    for path in args.predictors:
        d = np.load(path, allow_pickle=True)
        plabels = [str(x).lower() for x in d["labels"]] if "labels" in d else levels
        keep = [plabels.index(l.lower()) for l in levels]
        for k in d.files:
            v = d[k]
            if v.ndim == 2 and v.shape[0] == v.shape[1] == len(plabels) and v.dtype.kind == "f":
                preds[f"{os.path.basename(path)}:{k}"] = v[np.ix_(keep, keep)]

    rows = []
    for name, m in preds.items():
        for tname, t in [("transfer", transfer), ("gain", gain)]:
            rho = spearmanr(m[off], t[off])[0]
            rows.append((name, tname, rho, permutation_p(m, t, rho, args.n_perm)))
    res = pd.DataFrame(rows, columns=["predictor", "target", "spearman_rho", "perm_p"])
    res.to_csv(os.path.join(args.out_dir, "correlations.csv"), index=False)
    print("\n" + res.to_string(index=False))

    keys = list(preds)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.0), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], keys):
        ax.scatter(preds[k][off], transfer[off], s=20, edgecolor="k", lw=0.3, c="#377eb8")
        ax.set_title(f"{k}\n$\\rho$={spearmanr(preds[k][off], transfer[off])[0]:.2f}", fontsize=8)
        ax.set_xlabel(k, fontsize=8)
    axes[0][0].set_ylabel("transfer (dB)")
    fig.savefig(os.path.join(args.out_dir, "fig_transfer_vs_predictors.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()