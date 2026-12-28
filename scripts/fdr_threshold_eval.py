"""Prof 10/30: pick the threshold on VALIDATION so that FP / (all negatives) <= 5% or 1%, then confusion matrices on test (UNI v1 + ABMIL, fixed splits).
Also class-weighted confusion matrix / metrics via sklearn sample_weight (class_weight='balanced' weights). Usage: python scripts/fdr_threshold_eval.py
Outputs: runs/egfr_prof/fdr_threshold_by_split.csv, fdr_threshold_summary.csv, reports/lm6/fdr_curve.png"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support as prf, balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

S = pd.read_csv("runs/egfr_prof/splits_scores.csv"); S = S[S.method == "abmil"]
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label
M = pd.read_csv("runs/egfr_prof/splits_metrics_by_run.csv"); M = M[M.method == "abmil"].set_index("run")
S = S[S.role.isin(["val", "test"])].assign(y=lambda d: d.case.map(G).astype(int))


def thr_for_fpr(yv, sv, alpha):
    """smallest threshold t (flag = score >= t) whose FP / n_neg on the validation set is <= alpha"""
    neg = sv[yv == 0]
    for t in np.unique(np.r_[sv, 1.0 + 1e-9]):
        if (neg >= t).mean() <= alpha: return t


rows, curves = [], {}
for run, d in S.groupby("run"):
    v, te = d[d.role == "val"], d[d.role == "test"]
    yv, sv, yt, st = v.y.values, v.score.values, te.y.values, te.score.values
    ts = np.linspace(0, 1, 1001); curves[run] = (ts, [(sv[yv == 0] >= t).mean() for t in ts])
    for name, thr in (("weighted-F1 (val)", M.loc[run, "thr"]), ("val FPR<=5%", thr_for_fpr(yv, sv, .05)), ("val FPR<=1%", thr_for_fpr(yv, sv, .01))):
        p = (st >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel()
        w = compute_sample_weight("balanced", yt)  # class-balanced sample weights (each class sums to n/2)
        wtn, wfp, wfn, wtp = confusion_matrix(yt, p, labels=[0, 1], sample_weight=w).ravel()
        pr = prf(yt, p, average="binary", zero_division=0, sample_weight=w)
        rows.append(dict(run=run, rule=name, thr=thr, tp=tp, fp=fp, fn=fn, tn=tn, recall=tp / max(tp + fn, 1), fpr_test=fp / max(fp + tn, 1),
                         precision=tp / max(tp + fp, 1), flagged=p.mean(), val_neg_fp=int((sv[yv == 0] >= thr).sum()), val_neg=int((yv == 0).sum()),
                         w_tp=wtp, w_fp=wfp, w_fn=wfn, w_tn=wtn, w_precision=pr[0], w_recall=pr[1], w_f1=pr[2], balanced_acc=balanced_accuracy_score(yt, p)))
R = pd.DataFrame(rows); R.to_csv("runs/egfr_prof/fdr_threshold_by_split.csv", index=False)
agg = R.drop(columns="run").groupby("rule").agg(["mean", "std"]).round(3); agg.to_csv("runs/egfr_prof/fdr_threshold_summary.csv")
pd.set_option("display.width", 250)
print(R.round(3).to_string()); print(R.groupby("rule")[["thr", "tp", "fp", "fn", "tn", "recall", "fpr_test", "precision", "flagged", "w_precision", "w_f1", "balanced_acc"]].mean().round(3).to_string())

import os; os.makedirs("reports/lm6", exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 4))
for run, (ts, f) in curves.items(): ax.plot(ts, f, lw=1.5, label=f"split {run + 42}")
for a in (.05, .01): ax.axhline(a, color="k", ls="--", lw=.8)
ax.set_xlabel("threshold"); ax.set_ylabel("FP / all negatives (validation)"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("reports/lm6/fdr_curve.png", dpi=200)
