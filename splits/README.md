# Splits (D-split)

`div2k_val50.txt` lists the validation images used for all tuning: every 16th DIV2K-train image
(0016, 0032, ..., 0800). It is a fixed, content-agnostic rule, decided before any results. These
stems are excluded from training through `exclude_list`, which leaves 750 training images.

`div2k_test100.txt` is the reported test set: DIV2K val, 0801–0900, using the 512 centre crops.

Kodak24 and Urban100 are extra test content. `tools/make_eval_sets.py` takes their folders
directly (no list), and records the crop used for each image in `manifest.json`.
