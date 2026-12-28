"""KDE (not binned histogram) of slide-level scores by EGFR group, from runs/egfr_prof/cv_scores.csv (patient-level 5-fold CV x10).
WT and E19del/L858R: each patient's test scores averaged over the repeats; rare / unknown: averaged over all models (they are never trained on)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import gaussian_kde
S = pd.read_csv("runs/egfr_prof/cv_scores.csv")
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").group
names = {"mean_lr": "Mean-pool + logistic regression", "max_lr": "Max-pool + logistic regression", "patch_mlp": "Patch MLP (mean of patch probabilities)", "abmil": "ABMIL"}
COL = {"WT": "#8a949e", "E19del / L858R": "#76172B", "rare activating": "#2a6f97", "unknown": "#c58b00"}
fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.2)); xs = np.linspace(0, 1, 300)
for ax, (m, nm) in zip(axs.ravel(), names.items()):
    d = S[S.method == m]; t = d[d.role == "test"].groupby("case").score.mean(); o = d[d.role.isin(["rare", "unknown"])].groupby("case").score.mean()
    sc = pd.concat([t, o]); g = sc.index.map(G)
    for lab, mask in (("WT", g == "WT"), ("E19del / L858R", g.isin(["E19del", "L858R"])), ("rare activating", g == "rare"), ("unknown", g == "unknown")):
        v = sc[mask].values
        if len(v) < 3:
            continue
        ax.plot(xs, gaussian_kde(v)(xs), color=COL[lab], lw=2.2, label=f"{lab} (n={len(v)})")
        ax.plot(v, np.full(len(v), -0.15), "|", color=COL[lab], ms=7, alpha=.7, clip_on=False) if lab != "WT" else None
    ax.set_title(nm, fontsize=11); ax.set_xlim(0, 1); ax.set_xlabel("Slide score"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
axs[0, 0].set_ylabel("Density (KDE)"); axs[1, 0].set_ylabel("Density (KDE)")
fig.suptitle("Slide-level score distributions by EGFR group (UNI 20x, patient-level 5-fold CV x10)", fontsize=12); fig.tight_layout(); fig.savefig("reports/EGFR_prof_kde.png", dpi=160)
print({m: (S[(S.method == m) & (S.role == 'rare')].groupby('case').score.mean().mean().round(3)) for m in names})
