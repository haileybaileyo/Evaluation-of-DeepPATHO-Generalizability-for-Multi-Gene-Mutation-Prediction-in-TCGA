"""Standard report for frozen-head base vs the variant chosen on VALIDATION (lowest mean minimum val loss): wd10. Checkpoint = lowest val loss.
Threshold = FDR 5% rule from validation negatives only. Patient score = mean patch probability (NOT ABMIL). Mean +- SD over seeds 42-46.
-> reports/overfit/frozen_test_{by_seed,summary}.csv"""
import numpy as np, pandas as pd, sys
from sklearn.metrics import confusion_matrix, average_precision_score
from sklearn.utils.class_weight import compute_sample_weight
sys.path.insert(0, "src")
from deeppatho_gen.weighting import balanced_ap, balanced_prf  # noqa: E402


def thr_for_fdr(yv, sv, a=0.05):
    neg = sv[yv == 0]
    for t in np.unique(np.r_[sv, 1.0 + 1e-9]):
        if (neg >= t).mean() <= a: return float(t)


rows = []
for tag in ("base", "wd10"):
    S = pd.read_csv(f"runs/overfit/frozen/{tag}/scores.csv.gz"); S = S[S.ckpt == "best_val_loss"]
    for level in ("patch", "patient_meanprob"):
        D = S if level == "patch" else S.groupby(["seed", "role", "case"], as_index=False).agg(y=("y", "first"), score=("score", "mean"))
        for seed, d in D.groupby("seed"):
            v, t = d[d.role == "val"], d[d.role == "test"]; thr = thr_for_fdr(v.y.values, v.score.values.astype(float)); y, s = t.y.values, t.score.values.astype(float); p = (s >= thr).astype(int)
            w = compute_sample_weight("balanced", y); tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel(); wtn, wfp, wfn, wtp = confusion_matrix(y, p, labels=[0, 1], sample_weight=w).ravel()
            bp, br, bf, _ = balanced_prf(y, p)
            rows.append(dict(model=tag, level=level, seed=seed, thr=thr, bal_precision=bp, bal_recall=br, bal_f1=bf, prauc_w=balanced_ap(y, s), prauc=average_precision_score(y, s), tp=tp, fp=fp, fn=fn, tn=tn, w_tp=wtp, w_fp=wfp, w_fn=wfn, w_tn=wtn))
R = pd.DataFrame(rows); R.to_csv("reports/overfit/frozen_test_by_seed.csv", index=False)
g = R.drop(columns="seed").groupby(["level", "model"], sort=False); M, SD = g.mean(), g.std()
(M.round(3).astype(str) + " ± " + SD.round(3).astype(str)).T.to_csv("reports/overfit/frozen_test_summary.csv")
pd.set_option("display.width", 200); print((M.round(3).astype(str) + " ± " + SD.round(3).astype(str)).T.to_string())
