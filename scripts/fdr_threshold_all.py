"""Prof 10/30 FDR rule on every model: threshold from VALIDATION negatives so that FP / (all negatives) <= 5% / 1% (+ the weighted-F1 threshold), confusion matrices on test,
unweighted and class-balanced (sklearn compute_sample_weight('balanced')). Same fixed splits (seeds 42-46) for all models.
    python scripts/fdr_threshold_all.py   ->  runs/fdr_all_by_split.csv, runs/fdr_all_summary.csv (mean over splits), reports/lm6/fdr_all_models.png"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support as prf, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

# (label, scores csv, metrics csv, method name in file); sources that do not exist yet are skipped
SRC = [("UNI v1 + ABMIL", "runs/egfr_prof/splits_scores.csv", "runs/egfr_prof/splits_metrics_by_run.csv", "abmil"),
       ("UNI2-h frozen + ABMIL", "runs/egfr_prof_uni2h/splits_scores.csv", "runs/egfr_prof_uni2h/splits_metrics_by_run.csv", "abmil"),
       ("TRIDENT UNI2-h + ABMIL (429)", "runs/egfr_camil/scores.csv", "runs/egfr_camil/metrics_by_run.csv", "abmil"),
       ("TRIDENT UNI2-h + CAMIL (429)", "runs/egfr_camil/scores.csv", "runs/egfr_camil/metrics_by_run.csv", "camil"),
       ("Inception v3 fine-tune", "runs/egfr_inception/scores.csv", "runs/egfr_inception/metrics_by_run.csv", "inception"),
       ("UNI2-h fine-tune (head)", "runs/egfr_uni2h_ft/scores.csv", "runs/egfr_uni2h_ft/metrics_by_run.csv", "uni2h_ft_head"),
       ("UNI2-h fine-tune + ABMIL", "runs/egfr_uni2h_ft/scores.csv", "runs/egfr_uni2h_ft/metrics_by_run.csv", "uni2h_ft_abmil")]
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label


def thr_for_fpr(yv, sv, alpha):
    neg = sv[yv == 0]
    for t in np.unique(np.r_[sv, 1.0 + 1e-9]):
        if (neg >= t).mean() <= alpha: return t


rows = []
for label, sp, mp, meth in SRC:
    if not (os.path.exists(sp) and os.path.exists(mp)): continue
    S = pd.read_csv(sp); S = S[(S.method == meth) & S.role.isin(["val", "test"])].assign(y=lambda d: d.case.map(G).astype(int))
    M = pd.read_csv(mp); M = M[M.method == meth].set_index("run")
    for run, d in S.groupby("run"):
        v, te = d[d.role == "val"], d[d.role == "test"]; yv, sv, yt, st = v.y.values, v.score.values, te.y.values, te.score.values
        for rule, thr in (("weighted-F1 (val)", M.loc[run, "thr"]), ("val FPR<=5%", thr_for_fpr(yv, sv, .05)), ("val FPR<=1%", thr_for_fpr(yv, sv, .01))):
            p = (st >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel()
            w = compute_sample_weight("balanced", yt); wtn, wfp, wfn, wtp = confusion_matrix(yt, p, labels=[0, 1], sample_weight=w).ravel()
            wp, wr, wf, _ = prf(yt, p, average="binary", zero_division=0, sample_weight=w)
            rows.append(dict(model=label, run=run, rule=rule, thr=thr, tp=tp, fp=fp, fn=fn, tn=tn, recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                             flagged=p.mean(), auc=roc_auc_score(yt, st), w_tp=wtp, w_fp=wfp, w_fn=wfn, w_tn=wtn, w_precision=wp, w_f1=wf))
R = pd.DataFrame(rows); R.to_csv("runs/fdr_all_by_split.csv", index=False)
order = [s[0] for s in SRC]; A = R.groupby(["model", "rule"], sort=False)[["tp", "fp", "fn", "tn", "recall", "precision", "flagged", "w_precision", "w_f1", "auc"]].mean().round(3)
A = A.reindex(pd.MultiIndex.from_product([[m for m in order if m in set(R.model)], ["weighted-F1 (val)", "val FPR<=5%", "val FPR<=1%"]])).dropna(how="all")
A.to_csv("runs/fdr_all_summary.csv"); pd.set_option("display.width", 250); print(A.to_string())
os.makedirs("reports/lm6", exist_ok=True); fig, ax = plt.subplots(figsize=(8, 4)); ms = list(A.index.get_level_values(0).unique())
for k, rule in enumerate(["weighted-F1 (val)", "val FPR<=5%", "val FPR<=1%"]):
    ax.bar(np.arange(len(ms)) + (k - 1) * .27, [A.loc[(m, rule), "recall"] for m in ms], .27, label=rule)
ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, rotation=25, ha="right", fontsize=8); ax.set_ylabel("test recall (positives), mean of 5 splits"); ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig("reports/lm6/fdr_all_models.png", dpi=200)
