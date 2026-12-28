"""Step 1a (prof 11/26): train and validation OVERLAID, one panel per learning-rate setting; val AUC in the row below. Reads saved loss_curve.csv only (no training). Test columns are not plotted.
    ~/miniconda3/bin/python scripts/overfit/plot_overlaid.py -> reports/overfit/{curves_ft3_seed42,curves_sweep_5seeds}.png"""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
TR, VA = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "lines.linewidth": 2})


def figure(runs, rows2, title, out):
    fig, ax = plt.subplots(2, len(runs), figsize=(4.4 * len(runs), 6.6), sharey="row", sharex="col", squeeze=False)
    for j, (name, path) in enumerate(runs):
        d = pd.read_csv(path); g = d.groupby("epoch"); M, S, n = g.mean(), g.std(), d.run.nunique()
        for a, cols in ((ax[0, j], [("train_loss", "train loss", TR), ("val_loss", "validation loss", VA)]), (ax[1, j], rows2)):
            for c, lab, col in cols:
                ls = "--" if c == "val_patient_auc" else "-"; col_ = VA
                col_ = col
                a.plot(M.index, M[c], color=col_, ls=ls, marker="o", ms=4, label=lab)
                if n > 1: a.fill_between(M.index, M[c] - S[c], M[c] + S[c], color=col_, alpha=.15, lw=0)
        ax[0, j].set_title(f"{name}  ({'seed 42' if n == 1 else f'{n} seeds, mean ± SD'})", fontsize=10); ax[1, j].set_xlabel("epoch")
    ax[0, 0].set_ylabel("loss (class-weighted BCE)"); ax[1, 0].set_ylabel("validation AUC"); ax[0, 0].legend(frameon=False); ax[1, 0].legend(frameon=False)
    fig.suptitle(title, fontsize=11); fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig); print("saved", out)


figure([("constant lr 3e-6", "runs/ft3/q1_const_3e-6/loss_curve.csv"), ("cosine, lr 3e-6", "runs/ft3/q2_cosine_3e-6/loss_curve.csv"), ("cosine, lr 1e-5", "runs/ft3/q3_cosine_1e-5/loss_curve.csv")],
       [("val_patch_auc", "patch AUC", VA), ("val_patient_auc", "patient AUC (mean patch prob.)", "#52514e")],
       "UNI2-h full fine-tune, patch level, 20 epochs of 32 patches/patient (train vs validation)", "reports/overfit/curves_ft3_seed42.png")
figure([("lr 3e-8", "runs/ft2/A2_lr3e-8/loss_curve.csv"), ("lr 1e-7", "runs/ft2/A2_finer_eval/loss_curve.csv"), ("lr 3e-7", "runs/ft2/A2_lr3e-7/loss_curve.csv")],
       [("val_patch_auc", "patch AUC", VA)],
       "UNI2-h full fine-tune, patch level, 2 epochs of all patches, checked every 0.25 epoch (train vs validation)", "reports/overfit/curves_sweep_5seeds.png")
