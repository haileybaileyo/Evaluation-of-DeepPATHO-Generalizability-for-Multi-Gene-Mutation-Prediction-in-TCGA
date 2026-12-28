"""ROC / precision-recall / threshold-sweep figure for UNI frozen + MLP (CV out-of-fold slide scores)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
d = pd.read_csv("runs/egfr_uni_analysis/cv_oof_slide_scores.csv"); y, s = d.label.values, d.prob_mlp.values; prev = y.mean()
POS, NEG, GR = "#76172B", "#7a8793", "#444"
fig, ax = plt.subplots(1, 3, figsize=(13, 4.1))
f, t, _ = roc_curve(y, s); ax[0].plot(f, t, color=POS, lw=2); ax[0].plot([0, 1], [0, 1], "--", color=NEG)
ax[0].set(title=f"ROC  (AUC {roc_auc_score(y, s):.3f})", xlabel="false-positive rate = 1 - specificity", ylabel="recall (sensitivity)")
for sp, m in ((0.9, "o"), (0.8, "s")):
    i = np.where(f <= 1 - sp)[0].max(); ax[0].plot(f[i], t[i], m, color=GR); ax[0].annotate(f"spec {int(sp*100)}%\nrecall {t[i]:.2f}", (f[i], t[i]), (f[i] + .05, t[i] - .15), fontsize=8)
p, r, th = precision_recall_curve(y, s); ax[1].plot(r, p, color=POS, lw=2); ax[1].axhline(prev, ls="--", color=NEG); ax[1].text(.55, prev + .01, f"chance = prevalence {prev:.2f}", fontsize=8, color=GR)
ax[1].set(title=f"Precision-recall  (PR-AUC {average_precision_score(y, s):.3f})", xlabel="recall", ylabel="precision", ylim=(0, 1))
o = np.argsort(-s)
for q in (0.1, 0.2, 0.5):
    k = int(round(q * len(y))); pr, rc = y[o[:k]].mean(), y[o[:k]].sum() / y.sum()
    ax[1].plot(rc, pr, "o", color=GR); ax[1].annotate(f"top {int(q*100)}%\nP {pr:.2f} R {rc:.2f}", (rc, pr), (rc + .03, pr + .06), fontsize=8)
ts = np.linspace(0.05, 0.8, 60); P = [y[s >= x].mean() if (s >= x).any() else np.nan for x in ts]; R = [(y[s >= x]).sum() / y.sum() for x in ts]
ax[2].plot(ts, P, color=POS, label="precision"); ax[2].plot(ts, R, color="#2a6f97", label="recall"); ax[2].axhline(prev, ls="--", color=NEG)
ax[2].axvline(0.5, ls=":", color=GR); ax[2].text(.51, .9, "fixed 0.5", fontsize=8)
ax[2].set(title="Precision / recall vs. threshold", xlabel="score threshold", ylim=(0, 1)); ax[2].legend(frameon=False, fontsize=8)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.suptitle("UNI frozen + MLP head (20x+5x), slide level, out-of-fold scores of 5-fold CV x20 (534 slides, 75 EGFR+)", fontsize=10); fig.tight_layout()
fig.savefig("reports/EGFR_uni_pr_roc.png", dpi=160)
for x in (0.3, 0.4, 0.5): print(x, "precision %.2f recall %.2f flagged %.0f%%" % (y[s >= x].mean(), y[s >= x].sum() / y.sum(), 100 * (s >= x).mean()))
