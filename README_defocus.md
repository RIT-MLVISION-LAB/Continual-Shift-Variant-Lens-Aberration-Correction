# Defocus family — new protocol (Phase 0 / Gate G0)

This branch (`defocus-v2`) implements the Phase-0 infrastructure from the experiment plan (v2.1): backlog
items I0, I1a, I1, I2, I3, I4, I6 and I7. It also adds a G0 report. Continual-learning code
now lives in `legacy/`. The old 192-px protocol (offline LQ PNGs, `Options/Defocus_*`) is left untouched and
still runs.

## What changed, in one paragraph

Training no longer reads blurred PNGs. The loader returns a clean 352-px crop of the existing 512 GT tiles,
dihedrally augmented on the GT side only, so the PSF keeps its measured orientation. `DefocusCleanModel` then
builds each LQ on the GPU: sRGB → linear → per-sample FFT convolution with a 128-px measured PSF →
Poisson–Gaussian noise → sRGB → 8-bit. The centre 224 is kept, where every pixel has full kernel support. The
fixed val/test sets are written once by the same code with seeded noise. Validation is the 50 DIV2K-train
images in `splits/div2k_val50.txt`, which are excluded from training. The reported test set is DIV2K val.

## Layout

| path | role |
|---|---|
| `physics/psf_capture.py` | raw brackets → merged → floor-removed → 768 crop (port of `psf-processing/psf_merge.py` etc.) |
| `physics/psf_bank.py` | 768 → ×6 block average → 128, per-channel normalised; `load_bank` (RGB order) |
| `physics/degrade.py` | D-pipe: `DefocusDegrader` (measured bank, or explicit kernels via `blur_with`) |
| `physics/classical.py` | Wiener (1/f² prior) and Richardson–Lucy in the same convention |
| `scripts/remerge_psfs.py` | I1a, with the acceptance check against the committed `psf_192` |
| `scripts/noise_calibration.py` | I3 photon-transfer fit → `configs/defocus/noise.json` |
| `tools/make_eval_sets.py` | fixed val/test sets (seeded noise) |
| `tools/check_pipeline.py` | G0: torch pipeline vs `psf_convolve.py` within 1 LSB |
| `tools/make_configs.py` | expert / AiO configs at P (30k) and F (100k) tiers |
| `tools/test_defocus.py` | any registered arch × levels → long CSV (+ `--baseline` input row) |
| `tools/classical_eval.py` | I7: val-tuned Wiener/RL diagonals + 9×9 Wiener cross-matrix |
| `tools/g0_report.py` | reads the test CSV, prints the G0 checklist |
| `restormer/basicsr/data/defocus_gt_dataset.py` | `Dataset_DefocusGT` (GT crops only) |
| `restormer/basicsr/models/defocus_model.py` | `DefocusCleanModel` (GPU degradation in `feed_train_data`) |

## Running

All training/eval commands run from `restormer/` with both the repo root and `restormer/` importable:

```bash
cd restormer
export PYTHONPATH=$(pwd):$(dirname $(pwd))
```

`<RAW>` below is the folder holding `F0 … F8/exposure_<t>us/{dark,glare,signal}`.

**1. Re-merge the PSFs (I1a, CPU, repo root).** Writes the uncropped merges and the 768 crops, and checks
them against the committed `psf_192`.
```bash
mkdir -p logs
python scripts/remerge_psfs.py --raw-root <RAW> --out-dir psf-processing/multifocus_psfs/remerged \
    --check-192 psf-processing/multifocus_psfs/psf_192 | tee logs/remerge.txt
```

**2. Build the 128 bank (I1, repo root).**
```bash
python physics/psf_bank.py --in-dir psf-processing/multifocus_psfs/remerged \
    --out-dir psf-processing/multifocus_psfs/psf_128 \
    --compare-dir psf-processing/multifocus_psfs/psf_192 | tee logs/psf_bank.txt
```

**3. Noise calibration (I3, CPU, repo root).**
```bash
python scripts/noise_calibration.py --raw-root <RAW> --out configs/defocus/noise.json \
    --plot configs/defocus/noise_ptc.png | tee logs/noise.txt
```

**4. Pipeline check (G0, one GPU, repo root).**
```bash
PYTHONPATH=.:restormer python tools/check_pipeline.py --image datasets/DIV2K/DIV2K_valid_HR/0801.png \
    --psf-dir psf-processing/multifocus_psfs/psf_192 --psf-size 192 --level f8 | tee logs/check_pipeline.txt
```

**5. Fixed val/test sets (restormer/).** Calibrated noise, plus a noise-free copy for the ablation run.
```bash
cd restormer && export PYTHONPATH=$(pwd):$(dirname $(pwd))
for NZ in ../configs/defocus/noise.json none; do
  G=Defocus128; [ "$NZ" = none ] && G=Defocus128_nonoise
  python ../tools/make_eval_sets.py --src ../datasets/DIV2K/DIV2K_train_HR --list ../splits/div2k_val50.txt \
      --split val --group $G --psf-dir ../psf-processing/multifocus_psfs/psf_128 --noise $NZ
  python ../tools/make_eval_sets.py --src ../datasets/DIV2K/DIV2K_valid_HR --list ../splits/div2k_test100.txt \
      --split test --group $G --psf-dir ../psf-processing/multifocus_psfs/psf_128 --noise $NZ
done
```

**6. Wave 1 (4 GPUs, restormer/).** One screen per GPU. Runs chained with `&&` start when the previous
one finishes. BasicSR writes each run's full log to `experiments/<name>/train_<name>_*.log`, so nothing is lost
if a screen closes.
```bash
export P=../configs/defocus/pilot F=../configs/defocus/full   # exported, so every new screen inherits them

screen -S gpu0   # then, inside:
export CUDA_VISIBLE_DEVICES=0 && ./train.sh $F/F_Expert_f4_Restormer.yml
# Ctrl-a d to detach; the same pattern for the others:
screen -S gpu1   #  export CUDA_VISIBLE_DEVICES=1 && ./train.sh $P/P_Expert_f4_Restormer.yml && ./train.sh $P/P_Expert_f3_Restormer.yml
screen -S gpu2   #  export CUDA_VISIBLE_DEVICES=2 && ./train.sh $P/P_Expert_f8_Restormer.yml && ./train.sh $P/P_Expert_f4_Restormer_nonoise.yml
screen -S gpu3   #  export CUDA_VISIBLE_DEVICES=3 && ./train.sh $P/P_Expert_f0_Restormer.yml
```
**7. Classical baselines (I7, CPU, in a fifth screen alongside step 6, restormer/).**
```bash
python ../tools/classical_eval.py --group Defocus128 --psf-dir ../psf-processing/multifocus_psfs/psf_128 \
    --out_csv ../results/classical/classical_matrix.csv --workers 16 --rl | tee ../logs/classical.txt
```

**8. Evaluate and report G0 (restormer/).**
```bash
CSV=../results/g0/test_matrix.csv
python ../tools/test_defocus.py --baseline --split test --group Defocus128 --out_csv $CSV
for R in P_Expert_f4 P_Expert_f8 P_Expert_f0 P_Expert_f3 F_Expert_f4; do
  T=$(echo $R | sed 's/_Expert//'); TIER=$([ ${R:0:1} = P ] && echo pilot || echo full)
  python ../tools/test_defocus.py --config ../configs/defocus/$TIER/${R}_Restormer.yml \
      --weights experiments/${R}_Restormer/models/net_g_latest.pth --tag $T \
      --split test --group Defocus128 --out_csv $CSV
done
python ../tools/test_defocus.py --baseline --split test --group Defocus128_nonoise \
    --out_csv ../results/g0/test_matrix_nonoise.csv
python ../tools/test_defocus.py --config ../configs/defocus/pilot/P_Expert_f4_Restormer_nonoise.yml \
    --weights experiments/P_Expert_f4_Restormer_nonoise/models/net_g_latest.pth --tag P_f4_nonoise \
    --split test --group Defocus128_nonoise --out_csv ../results/g0/test_matrix_nonoise.csv
python ../tools/g0_report.py --csv $CSV | tee ../logs/g0_report.txt
```

## What to upload for analysis

**While wave 1 runs.** Steps 1–4 finish in minutes, so send these right away:
- `logs/remerge.txt` and `psf-processing/multifocus_psfs/remerged/remerge_manifest.json`
- `logs/psf_bank.txt`
- `logs/noise.txt`, `configs/defocus/noise.json` and `configs/defocus/noise_ptc.png`
- `logs/check_pipeline.txt`
- `restormer/Motion_Deblurring/Datasets/test/Defocus128/manifest.json`
- The partial `restormer/experiments/<run>/train_<run>_*.log` for each run, once it has passed its first two
  validations (5k iterations for pilot runs, 10k for the full run). This catches a broken pipeline, a data
  bottleneck (`data_time`) or a bad learning curve early.
- `logs/classical.txt`, `results/classical/classical_matrix.csv` and `classical_matrix.params.json`, when
  step 7 finishes.

**When wave 1 is done.**
- The final `train_<run>_*.log` for all six runs
- `results/g0/test_matrix.csv`, `results/g0/test_matrix_nonoise.csv` and `logs/g0_report.txt`
