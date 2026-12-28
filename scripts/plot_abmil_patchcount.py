"""Learning curves (train and validation overlaid) for the ABMIL patch-count runs, plus per-seed paired differences."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
TR, VA = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "lines.linewidth": 1.8})
names = {"A": "A: tumour-filtered, up to 300", "B": "B: random 300 of all patches", "C": "C: all patches", "D": "D: 512 re-drawn each step"}
seeds = [42, 43, 44, 45, 46]
fig, ax = plt.subplots(len(names), len(seeds), figsize=(15, 9.5), sharex=True, sharey=True)
for i, (c, n) in enumerate(names.items()):
    for j, s in enumerate(seeds):
        d = pd.read_csv(f"runs/abmil_patchcount/curve_{c}_{s}.csv"); a = ax[i, j]
        a.plot(d.epoch, d.train_loss, color=TR, label="train loss"); a.plot(d.epoch, d.val_loss, color=VA, label="validation loss")
        k = d.val_loss.idxmin(); a.plot(d.epoch[k], d.val_loss[k], "o", color=VA, ms=7, mec="white", label="selected epoch")
        if i == 0: a.set_title(f"seed {s}")
        if j == 0: a.set_ylabel(n, fontsize=9)
        if i == len(names) - 1: a.set_xlabel("epoch")
ax[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle("Slide-level ABMIL on frozen UNI2-h: class-weighted BCE loss (training stops 10 epochs after the lowest validation loss)"); fig.tight_layout(); fig.savefig("reports/abmil_patchcount/curves.png", dpi=140)
R = pd.read_csv("runs/abmil_patchcount/by_seed.csv")
for m in ("bal_f1", "prauc_w", "prauc"):
    t = R.pivot(index="seed", columns="cond", values=m); print(f"\n{m} by seed"); print(t.round(3).to_string())
    for a, b in (("B", "A"), ("C", "B"), ("C", "A"), ("D", "C")):
        x = t[a] - t[b]; print(f"  {a}-{b}: mean {x.mean():+.3f} sd {x.std():.3f} | seeds higher/equal/lower {int((x > 1e-9).sum())}/{int((x.abs() <= 1e-9).sum())}/{int((x < -1e-9).sum())}")
