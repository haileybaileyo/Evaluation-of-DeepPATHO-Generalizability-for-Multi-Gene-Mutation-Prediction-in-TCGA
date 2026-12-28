"""Compare validation-based threshold rules on every model's saved scores (fixed splits 42-46, test 5 pos / 63 neg per split).
Rules (flag = score >= t; all thresholds chosen on VALIDATION only):
  wF1-support   sklearn average='weighted' F1 without sample_weight (the rule used so far; weights classes by their size -> majority-dominated)
  wF1-balanced  sklearn average='weighted' F1 with sample_weight=compute_sample_weight('balanced') (each class counts n/2)
  FPR<=5%/1%    smallest t with FP/(all val negatives) <= alpha   (prof's 'FDR', = standard FPR)
  FDR<=5%/1%    smallest t with FP/(FP+TP) <= alpha on val (standard false discovery rate); if no t qualifies nobody is flagged
Test confusion matrices are mean over 5 splits; w_* columns are class-balanced (sample_weight='balanced') on the test set.
    python scripts/threshold_rules_all.py -> runs/threshold_rules_by_split.csv, runs/threshold_rules_summary.csv"""
import os, numpy as np, pandas as pd
import sys; sys.path.insert(0, 'src')
from deeppatho_gen.weighting import balanced_prf
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support as prf, roc_auc_score, average_precision_score
from sklearn.utils.class_weight import compute_sample_weight

SRC = [("UNI v1 + ABMIL", "runs/egfr_prof/splits_scores.csv", "abmil"), ("UNI2-h frozen + ABMIL", "runs/egfr_prof_uni2h/splits_scores.csv", "abmil"),
       ("UNI2-h fine-tune + ABMIL", "runs/egfr_uni2h_ft/scores.csv", "uni2h_ft_abmil"), ("Inception v3 fine-tune", "runs/egfr_inception/scores.csv", "inception"),
       ("UNI2-h fine-tune (head)", "runs/egfr_uni2h_ft/scores.csv", "uni2h_ft_head"),
       ("TRIDENT UNI2-h + ABMIL (429)", "runs/egfr_camil/scores.csv", "abmil"), ("TRIDENT UNI2-h + CAMIL (429)", "runs/egfr_camil/scores.csv", "camil")]
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label
RULES = ["wF1-support", "wF1-balanced", "FPR<=5%", "FPR<=1%", "FDR<=5%", "FDR<=1%"]


def cands(sv): return np.unique(np.r_[0.0, sv, 1.0 + 1e-9])


def best_f1(yv, sv, w):
    best_t, best = None, -1.0
    for t in cands(sv):
        f = prf(yv, (sv >= t).astype(int), average="weighted", zero_division=0, sample_weight=w)[2]
        if f > best: best, best_t = f, t
    return best_t


def thr_fpr(yv, sv, a):
    neg = sv[yv == 0]
    for t in cands(sv):
        if (neg >= t).mean() <= a: return t


def thr_fdr(yv, sv, a):
    for t in cands(sv):  # ascending: first qualifying t gives the largest recall
        p = sv >= t; tp, fp = int((p & (yv == 1)).sum()), int((p & (yv == 0)).sum())
        if tp + fp > 0 and fp / (tp + fp) <= a: return t
    return 1.0 + 1e-9  # nothing qualifies -> flag nobody


rows = []
for label, sp, meth in SRC:
    if not os.path.exists(sp): continue
    S = pd.read_csv(sp); S = S[(S.method == meth) & S.role.isin(["val", "test"])].assign(y=lambda d: d.case.map(G).astype(int))
    for run, d in S.groupby("run"):
        v, te = d[d.role == "val"], d[d.role == "test"]; yv, sv, yt, st = v.y.values, v.score.values, te.y.values, te.score.values
        wv, wt = compute_sample_weight("balanced", yv), compute_sample_weight("balanced", yt)
        thr = {"wF1-support": best_f1(yv, sv, None), "wF1-balanced": best_f1(yv, sv, wv), "FPR<=5%": thr_fpr(yv, sv, .05), "FPR<=1%": thr_fpr(yv, sv, .01),
               "FDR<=5%": thr_fdr(yv, sv, .05), "FDR<=1%": thr_fdr(yv, sv, .01)}
        for rule in RULES:
            p = (st >= thr[rule]).astype(int); tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel()
            wtn, wfp, wfn, wtp = confusion_matrix(yt, p, labels=[0, 1], sample_weight=wt).ravel()
            rows.append(dict(model=label, run=run, rule=rule, thr=thr[rule], tp=tp, fp=fp, fn=fn, tn=tn, recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1) if tp + fp else np.nan,
                             flagged=p.mean(), auc=roc_auc_score(yt, st), pr_auc=average_precision_score(yt, st), w_precision=balanced_prf(yt, p)[0], w_recall=balanced_prf(yt, p)[1], w_f1=balanced_prf(yt, p)[2], w_tp=wtp, w_fp=wfp, w_fn=wfn, w_tn=wtn, bal_acc=(wtp / max(wtp + wfn, 1e-9) + wtn / max(wtn + wfp, 1e-9)) / 2,
                             val_fp_over_neg=((sv >= thr[rule]) & (yv == 0)).sum() / (yv == 0).sum(), val_fdr=((sv >= thr[rule]) & (yv == 0)).sum() / max((sv >= thr[rule]).sum(), 1)))
R = pd.DataFrame(rows); R.to_csv("runs/threshold_rules_by_split.csv", index=False)
cols = ["thr", "tp", "fp", "fn", "tn", "recall", "precision", "flagged", "w_precision", "w_recall", "w_f1", "auc", "pr_auc", "bal_acc", "val_fp_over_neg", "val_fdr"]
A = R.groupby(["model", "rule"], sort=False)[cols].mean().round(3); A["n_nobody"] = R.assign(z=R.tp + R.fp == 0).groupby(["model", "rule"], sort=False).z.sum()
A.to_csv("runs/threshold_rules_summary.csv"); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
A.loc[(slice(None), ["wF1-balanced", "FPR<=5%"]), ["tp", "fp", "fn", "tn", "w_precision", "w_recall", "w_f1", "auc", "pr_auc"]].to_csv("runs/threshold_rules_main.csv")
print(A.loc[(slice(None), ["wF1-balanced", "FPR<=5%"]), ["tp", "fp", "fn", "tn", "recall", "precision", "w_precision", "w_recall", "w_f1", "auc", "pr_auc"]].to_string())
sd = R[R.rule == "wF1-balanced"].groupby("model", sort=False)[["w_precision", "w_recall", "w_f1", "auc"]].std().round(3); print("sd over splits (wF1-balanced):"); print(sd.to_string())
