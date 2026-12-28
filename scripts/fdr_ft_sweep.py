"""FDR evaluation of the full-fine-tune lr sweep (same rule/metrics as fdr_two_models.py; writes ONLY runs/ft_sweep/fdr_by_split.csv, fdr_summary.csv). Prof 11/05: only two models, FDR first.  (A) UNI2-h frozen + ABMIL   (B) UNI2-h FULL fine-tune + ABMIL (all backbone weights trained).
FDR rule (prof 11/05: uses negatives only, no class weights): threshold from the VALIDATION negatives = smallest t with  (# val negatives with score >= t) / (# val negatives) <= 5% / 1%.
Then the confusion matrix on the TEST split (raw counts), the class-balanced version (sample_weight = compute_sample_weight('balanced')),
balanced P/R/F1 (weighting.balanced_prf: all-negative -> 0.5/0.5/0.5) and ROC-AUC / PR-AUC both unweighted and with sample_weight.  Mean +- SD over the fixed splits 42-46.
    python scripts/fdr_two_models.py  ->  runs/ft_sweep/fdr_by_split.csv, runs/ft_sweep/fdr_summary.csv"""
import os, sys, numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support as prf, roc_auc_score, average_precision_score
from sklearn.utils.class_weight import compute_sample_weight
sys.path.insert(0, "src")
from deeppatho_gen.weighting import balanced_ap, balanced_auc, balanced_prf  # noqa: E402

import glob
SRC = [("UNI2-h frozen + ABMIL", "runs/egfr_prof_uni2h/splits_scores.csv", "abmil"), ("full FT lr 1e-6 (11/12)", "runs/egfr_uni2h_ft_full/scores.csv", "uni2h_ft_abmil")] + \
      [(f"full FT lr {d.rstrip('/').split('lr')[-1]}", d + "scores.csv", "uni2h_ft_abmil") for d in sorted(glob.glob("runs/ft_sweep/lr*/"), key=lambda p: -float(p.rstrip("/").split("lr")[-1]))]
SRC += [("A2 lr 1e-7 (best-val ckpt, 0.25-ep eval)", "runs/ft2/A2_finer_eval/scores.csv", "uni2h_ft_abmil"), ("A2 lr 3e-8 (best-val ckpt, 0.25-ep eval)", "runs/ft2/A2_lr3e-8/scores.csv", "uni2h_ft_abmil"), ("A2 lr 3e-7 (best-val ckpt, 0.25-ep eval)", "runs/ft2/A2_lr3e-7/scores.csv", "uni2h_ft_abmil")]
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label


def thr_for_fdr(yv, sv, alpha):
    neg = sv[yv == 0]
    for t in np.unique(np.r_[sv, 1.0 + 1e-9]):
        if (neg >= t).mean() <= alpha: return float(t)


rows = []
for label, path, meth in SRC:
    if not os.path.exists(path): print("missing", path); continue
    S = pd.read_csv(path); S = S[(S.method == meth) & S.role.isin(["val", "test"])].assign(y=lambda d: d.case.map(G).astype(int))
    for run, d in S.groupby("run"):
        if set(d.role) != {"val", "test"}: continue
        v, te = d[d.role == "val"], d[d.role == "test"]; yv, sv, yt, st = v.y.values, v.score.values, te.y.values, te.score.values
        w = compute_sample_weight("balanced", yt)
        for a in (0.05, 0.01):
            thr = thr_for_fdr(yv, sv, a); p = (st >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel(); wtn, wfp, wfn, wtp = confusion_matrix(yt, p, labels=[0, 1], sample_weight=w).ravel()
            bp, br, bf, _ = balanced_prf(yt, p); pp, pr, pf, _ = prf(yt, p, average="binary", zero_division=0)
            rows.append(dict(model=label, run=int(run), fdr=a, thr=thr, val_fp=int((sv[yv == 0] >= thr).sum()), val_neg=int((yv == 0).sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                             test_fpr=fp / max(fp + tn, 1), pos_recall=pr, pos_precision=pp, flagged=p.mean(), w_tp=wtp, w_fp=wfp, w_fn=wfn, w_tn=wtn, bal_precision=bp, bal_recall=br, bal_f1=bf,
                             auc=roc_auc_score(yt, st), pr_auc=average_precision_score(yt, st), auc_w=balanced_auc(yt, st), pr_auc_w=balanced_ap(yt, st)))
R = pd.DataFrame(rows); R.to_csv("runs/ft_sweep/fdr_by_split.csv", index=False)
cols = ["tp", "fp", "fn", "tn", "test_fpr", "pos_recall", "pos_precision", "bal_precision", "bal_recall", "bal_f1", "auc", "auc_w", "pr_auc", "pr_auc_w"]
g = R.groupby(["model", "fdr"], sort=False)[cols]; M, SD = g.mean(), g.std()
out = M.round(3).astype(str) + " ± " + SD.round(3).astype(str); out.insert(0, "n_splits", g.size()); out.to_csv("runs/ft_sweep/fdr_summary.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(out.T.to_string())
print(R[["model", "run", "fdr", "thr", "val_fp", "val_neg", "tp", "fp", "fn", "tn"]].round(3).to_string())
