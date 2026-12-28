"""Frozen-head figures: (1) train vs validation overlaid for base / chosen wd10 / too-small lr, with calibrated val loss; (2) where the base val-loss rise comes from (positive vs negative patches)."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
TR, VA, GR = "#2a78d6", "#eb6834", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "lines.linewidth": 2})


def draw(a, d, c, lab, col, ls="-"):
    g = d.groupby("epoch")[c]; M, S = g.mean(), g.std(); a.plot(M.index, M, color=col, ls=ls, label=lab); a.fill_between(M.index, M - S, M + S, color=col, alpha=.12, lw=0)


runs = [("base (lr 1e-3, weight decay 0.01)", "base"), ("weight decay 10", "wd10"), ("lr 1e-5 (training too slow)", "lr1e-5")]
fig, ax = plt.subplots(2, 3, figsize=(13.2, 6.6), sharey="row", sharex="col")
for j, (n, t) in enumerate(runs):
    d = pd.read_csv(f"runs/overfit/frozen/{t}/curve.csv")
    draw(ax[0, j], d, "train_loss_eval", "train loss", TR); draw(ax[0, j], d, "val_loss", "validation loss", VA); draw(ax[0, j], d, "val_loss_calibrated", "validation loss after rescaling (diagnostic)", GR, "--")
    draw(ax[1, j], d, "val_patch_auc", "validation patch AUC", VA); ax[0, j].set_title(n, fontsize=10); ax[1, j].set_xlabel("epoch")
ax[0, 0].set_ylabel("loss (class-weighted BCE)"); ax[1, 0].set_ylabel("AUC"); ax[0, 0].legend(frameon=False, fontsize=8.5); ax[1, 0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Frozen UNI2-h + linear head, patch level (5 seeds, mean ± SD)", fontsize=11); fig.tight_layout(); fig.savefig("reports/overfit/curves_frozen.png", dpi=160); plt.close(fig)
d = pd.read_csv("runs/overfit/frozen/base/curve.csv")
fig, ax = plt.subplots(figsize=(7.2, 4.2))
draw(ax, d, "val_loss", "total validation loss", GR); draw(ax, d, "val_loss_pos_part", "part from positive patches", VA); draw(ax, d, "val_loss_neg_part", "part from negative patches", TR)
ax.set_xlabel("epoch"); ax.set_ylabel("loss (class-weighted BCE)"); ax.set_ylim(0); ax.legend(frameon=False); ax.set_title("Frozen head (base): where the validation-loss rise comes from (5 seeds)", fontsize=10)
fig.tight_layout(); fig.savefig("reports/overfit/frozen_val_loss_parts.png", dpi=160); print("ok")
