# Defocus family: restoration under a measured through-focus phase-mask PSF family

Branch `defocus-v2`. The experiment plan and all results so far live in the project plan
(`feasibility_plan.md`, v2.2+). This file covers how to run things.

## Protocol in one paragraph

Nine measured PSFs (f0–f8, f4 in focus) are re-merged from the raw HDR brackets, cropped to 768 native px,
and block-averaged ×6 to 128 px (an effective 12 µm pixel). Training takes random 352-px crops of the 750
DIV2K-train images (the 50 in `splits/div2k_val50.txt` are held out for validation), flips/rotates the clean
crop only (the PSF keeps its measured orientation), and builds the blurred input on the GPU: sRGB → linear →
FFT convolution → sRGB → 8 bit, keeping the centre 224 where every pixel has full kernel support. The protocol
is noise-free: 8-bit quantisation is the only noise. Val/test sets are written once by the same code; the
reported test set is the DIV2K-val 512 centre crops.

## Layout

| path | role |
|---|---|
| `physics/psf_capture.py` | raw brackets → merged → floor-removed → 768 crop |
| `physics/psf_bank.py` | 768 → ×6 block average → 128 px bank; `load_bank` (RGB order) |
| `physics/degrade.py` | `DefocusDegrader`: on-the-fly blur (measured bank, or explicit kernels via `blur_with`) |
| `physics/classical.py` | Wiener (1/f² prior) and Richardson–Lucy, same convention |
| `scripts/remerge_psfs.py` | raw captures → `psfs/remerged/` (+ `remerge_manifest.json`) |
| `tools/make_eval_sets.py` | fixed val/test sets → `datasets/defocus128/<split>/` |
| `tools/make_configs.py` | expert / AiO configs, P (30k) and F (100k) tiers → `configs/defocus/` |
| `tools/test_defocus.py` | any registered arch × levels → long CSV (`--baseline` scores the input) |
| `tools/classical_eval.py` | val-tuned Wiener/RL diagonals + 9×9 Wiener cross-matrix |
| `tools/analyze_transfer.py` | gain/transfer matrices, mirror ranks, predictors (Mantel tests), anchors, figure |
| `restormer/basicsr/data/defocus_gt_dataset.py` | `Dataset_DefocusGT` (clean crops from full images) |
| `restormer/basicsr/models/defocus_model.py` | `DefocusCleanModel` (GPU degradation in `feed_train_data`) |

Data on disk (gitignored): `datasets/DIV2K/{DIV2K_train_HR,DIV2K_valid_HR}`, `datasets/defocus128/`,
`psfs/remerged/*.npy`. Committed: `psfs/psf_128/*.npy`, `psfs/remerged/remerge_manifest.json`.

## Conventions

Training runs from `restormer/` (`./train.sh <config>`; configs use paths relative to it). Everything else runs
from the repo root with `export PYTHONPATH=restormer:.`. Results go to `results/<wave>/` (gitignored).

## Rebuilding the PSF bank and eval sets from scratch

```bash
python scripts/remerge_psfs.py --raw-root <RAW> --out-dir psfs/remerged
python physics/psf_bank.py --in-dir psfs/remerged --out-dir psfs/psf_128
python tools/make_eval_sets.py --src datasets/DIV2K/DIV2K_train_HR --list splits/div2k_val50.txt --split val
python tools/make_eval_sets.py --src datasets/DIV2K/DIV2K_valid_HR --list splits/div2k_test100.txt --split test
```

## Wave 2 (current)

Nine P-tier experts and one F-tier expert (f4), noise-free; classical oracles on CPU in parallel.

```bash
cd restormer
export P=../configs/defocus/pilot F=../configs/defocus/full
screen -S gpu0   #  export CUDA_VISIBLE_DEVICES=0 && ./train.sh $F/F_Expert_f4_Restormer.yml
screen -S gpu1   #  export CUDA_VISIBLE_DEVICES=1 && ./train.sh $P/P_Expert_f0_Restormer.yml && ./train.sh $P/P_Expert_f1_Restormer.yml && ./train.sh $P/P_Expert_f2_Restormer.yml
screen -S gpu2   #  export CUDA_VISIBLE_DEVICES=2 && ./train.sh $P/P_Expert_f3_Restormer.yml && ./train.sh $P/P_Expert_f4_Restormer.yml && ./train.sh $P/P_Expert_f5_Restormer.yml
screen -S gpu3   #  export CUDA_VISIBLE_DEVICES=3 && ./train.sh $P/P_Expert_f6_Restormer.yml && ./train.sh $P/P_Expert_f7_Restormer.yml && ./train.sh $P/P_Expert_f8_Restormer.yml
cd ..
screen -S classical   #  python tools/classical_eval.py --out_csv results/wave2/classical_matrix.csv --workers 32 --rl | tee logs/classical.txt
```

After training (repo root):

```bash
export PYTHONPATH=restormer:.
CSV=results/wave2/test_matrix.csv
python tools/test_defocus.py --baseline --split test --out_csv $CSV
for k in 0 1 2 3 4 5 6 7 8; do
  python tools/test_defocus.py --config configs/defocus/pilot/P_Expert_f${k}_Restormer.yml \
      --weights restormer/experiments/P_Expert_f${k}_Restormer/models/net_g_latest.pth --tag P_f$k --out_csv $CSV
done
python tools/test_defocus.py --config configs/defocus/full/F_Expert_f4_Restormer.yml \
    --weights restormer/experiments/F_Expert_f4_Restormer/models/net_g_latest.pth --tag F_f4 --out_csv $CSV
python tools/analyze_transfer.py --csv $CSV --classical results/wave2/classical_matrix.csv \
    --uncropped-dir psfs/remerged --out-dir results/wave2/analysis | tee logs/analysis.txt
```
