# Full N x N sweep plus the degraded-input reference row, all appended to one CSV.
# The --baseline pass runs no model: it scores the degraded input against the GT.
# Without that row an off-diagonal PSNR cannot be read as help or harm, only as a
# number, so it is the reference every other row is interpreted against.

LVLS="f0 f1 f2 f3 f4 f5 f6 f7 f8"
for L in $LVLS; do
    PYTHONPATH=.. python test_defocus.py \
        --config ./Options/Defocus_${L^^}_Restormer.yml \
        --weights ../experiments/Defocus_${L^^}_Restormer/models/net_g_latest.pth \
        --data_root ./Datasets/ --tag Restormer_$L --test_levels $LVLS \
        --save_images --out_csv ./defocus_results/defocus_matrix.csv
done
PYTHONPATH=.. python test_defocus.py --baseline --data_root ./Datasets/ \
    --test_levels $LVLS --out_csv ./defocus_results/defocus_matrix.csv