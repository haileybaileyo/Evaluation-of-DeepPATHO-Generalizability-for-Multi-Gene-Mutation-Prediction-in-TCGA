"""KDE of TEST scores, WT vs EGFR-positive, frozen+ABMIL vs full fine-tune+ABMIL (A2 lr 1e-7), per split 42-46 and pooled.
Rug marks show every patient (positives are only ~5 per split, so KDE alone is unreliable).  python scripts/plot_kde_frozen_vs_ft.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label
M = [("Frozen UNI2-h + ABMIL", "runs/egfr_prof_uni2h/splits_scores.csv", "abmil"),
     ("Full fine-tune (A2 lr 1e-7) + ABMIL", "runs/ft2/A2_finer_eval/scores.csv", "uni2h_ft_abmil")]
xs = np.linspace(0, 1, 300); C = {0: "#8a949e", 1: "#76172B"}
fig, axes = plt.subplots(2, 6, figsize=(21, 6.2), sharex=True)
for r, (name, path, meth) in enumerate(M):
    S = pd.read_csv(path); S = S[(S.method == meth) & (S.role == "test")].assign(y=lambda d: d.case.map(G).astype(int))
    for c, run in enumerate([0, 1, 2, 3, 4, "all"]):
        ax = axes[r, c]; d = S if run == "all" else S[S.run == run]
        for y, lab in ((0, "WT"), (1, "EGFR+")):
            v = d[d.y == y].score.values
            if len(v) > 2 and np.std(v) > 0: ax.plot(xs, gaussian_kde(v, bw_method=0.25)(xs), color=C[y], lw=2.2, label=f"{lab} (n={len(v)})")
            ax.plot(v, np.full(len(v), -0.15 - 0.15 * y), "|", color=C[y], ms=9, alpha=.7)
        ax.set_title(("pooled 5 splits" if run == "all" else f"split {42 + run}") + f"  AUC {roc_auc_score(d.y, d.score):.2f}", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(0, 1)
        if c == 0: ax.set_ylabel(name + "\nDensity", fontsize=10)
        if r == 1: ax.set_xlabel("ABMIL score (test)")
        ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("reports/lm8/kde_frozen_vs_ft.png", dpi=140)
