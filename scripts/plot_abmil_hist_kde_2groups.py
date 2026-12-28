"""Histogram with kernel density (KDE) of ABMIL slide scores: WT vs E19del/L858R overlaid (UNI 20x, patient-level 5-fold CV x10).
Score per patient = mean of that patient's test scores over the CV repeats."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import gaussian_kde
S = pd.read_csv("runs/egfr_prof/cv_scores.csv"); S = S[(S.method == "abmil") & (S.role == "test")]
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").group
t = S.groupby("case").score.mean(); g = t.index.map(G)
V = {"WT (n=%d)" % (g == "WT").sum(): t[g == "WT"].values, "E19del / L858R (n=%d)" % g.isin(["E19del", "L858R"]).sum(): t[g.isin(["E19del", "L858R"])].values}
COL = ["#8a949e", "#76172B"]; xs = np.linspace(0, 1, 400); bins = np.linspace(0, 1, 21)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for (lab, v), c in zip(V.items(), COL):
    ax.hist(v, bins=bins, density=True, color=c, alpha=.28, edgecolor="white")
    ax.plot(xs, gaussian_kde(v)(xs), color=c, lw=2.8, label=lab)
ax.set_xlim(0, 1); ax.set_xlabel("ABMIL slide score (mean over CV repeats)"); ax.set_ylabel("Density")
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig("reports/lm4/abmil_hist_kde_2groups.png", dpi=170)
