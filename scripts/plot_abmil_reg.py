"""Overlaid train/validation curves for the ABMIL regularisation runs (mean over seeds 42-46, thin lines = single seeds)."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
TR, VA = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3"})
names = {"base": "Baseline\n(wd 0.01, dropout 0.25)", "indrop0.5": "Input dropout 0.5", "wd1": "Weight decay 1", "wd10": "Weight decay 10", "combo_top2": "Selected: input dropout 0.5\n+ weight decay 1"}
fig, ax = plt.subplots(1, len(names), figsize=(15, 3.8), sharey=True)
for a, (t, n) in zip(ax, names.items()):
    D = pd.concat([pd.read_csv(f"runs/abmil_reg/A_{t}_{s}.csv") for s in range(42, 47)])
    for col, c, lab in (("train_loss", TR, "train loss"), ("val_loss", VA, "validation loss")):
        for s, d in D.groupby("seed"):
            a.plot(d.epoch, d[col], color=c, lw=0.7, alpha=0.3)
        m = D.groupby("epoch")[col].mean(); a.plot(m.index, m, color=c, lw=2.2, label=lab)
    a.set_title(n, fontsize=10); a.set_xlabel("epoch")
ax[0].set_ylabel("class-weighted BCE loss"); ax[0].legend(frameon=False)
fig.suptitle("Slide-level ABMIL on frozen UNI2-h: 60 epochs, mean of seeds 42-46 (thin lines: single seeds)")
fig.tight_layout(); fig.savefig("reports/abmil_reg/curves.png", dpi=150)
