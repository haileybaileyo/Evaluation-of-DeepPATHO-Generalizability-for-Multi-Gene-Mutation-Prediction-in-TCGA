"""Histogram with kernel density (KDE) overlay of ABMIL slide scores, one panel per EGFR group (UNI 20x, patient-level 5-fold CV x10).
Scores per patient: test scores averaged over the repeats (WT, E19del/L858R); rare / unknown averaged over all models (never trained on)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import gaussian_kde
S = pd.read_csv("runs/egfr_prof/cv_scores.csv"); S = S[S.method == "abmil"]
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").group
COL = {"WT": "#8a949e", "E19del / L858R": "#76172B", "rare activating": "#2a6f97", "unknown": "#c58b00"}
t = S[S.role == "test"].groupby("case").score.mean(); o = S[S.role.isin(["rare", "unknown"])].groupby("case").score.mean()
sc = pd.concat([t, o]); g = sc.index.map(G)
V = {"WT": sc[g == "WT"].values, "E19del / L858R": sc[g.isin(["E19del", "L858R"])].values,
     "rare activating": sc[g == "rare"].values, "unknown": sc[g == "unknown"].values}
xs = np.linspace(0, 1, 400); bins = np.linspace(0, 1, 11)
fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
for ax, (lab, v) in zip(axs.ravel(), V.items()):
    ax.hist(v, bins=bins, density=True, color=COL[lab], alpha=.35, edgecolor="white")
    ax.plot(xs, gaussian_kde(v)(xs), color=COL[lab], lw=2.6, label=f"{lab} (n={len(v)})")
    if lab != "WT":
        ax.plot(xs, gaussian_kde(V["WT"])(xs), color=COL["WT"], lw=1.4, ls="--", label="WT (reference)")
    ax.set_xlim(0, 1); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=9, loc="upper right")
for ax in axs[1]: ax.set_xlabel("ABMIL slide score (mean over CV repeats)")
for ax in axs[:, 0]: ax.set_ylabel("Density")
fig.tight_layout(); fig.savefig("reports/lm4/abmil_hist_kde.png", dpi=170)
