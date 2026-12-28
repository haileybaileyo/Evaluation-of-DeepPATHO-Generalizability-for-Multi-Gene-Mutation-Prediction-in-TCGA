"""Per-run metrics for UNI v1 + ABMIL (5-fold CV x10, 50 runs) rebuilt from cv_scores.csv + the validation threshold of each run (cv_metrics_by_run.csv).
Adds accuracy, balanced accuracy, macro P/R/F1, specificity, confusion counts. Usage: python scripts/abmil_metrics_table.py [cv|splits]. Output: runs/egfr_prof/abmil_<mode>_metrics_by_run.csv, abmil_<mode>_metrics_summary.csv"""
import sys, numpy as np, pandas as pd
MODE = sys.argv[1] if len(sys.argv) > 1 else "cv"  # cv | splits
from sklearn.metrics import precision_recall_fscore_support as prf, roc_auc_score, average_precision_score, confusion_matrix
S = pd.read_csv(f"runs/egfr_prof/{MODE}_scores.csv"); S = S[(S.method == "abmil") & (S.role == "test")]
M = pd.read_csv(f"runs/egfr_prof/{MODE}_metrics_by_run.csv"); M = M[M.method == "abmil"].set_index("run")
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label
rows = []
for run, d in S.groupby("run"):
    y = d.case.map(G).values.astype(int); s = d.score.values; thr = M.loc[run, "thr"]; p = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    w = prf(y, p, average="weighted", zero_division=0); m = prf(y, p, average="macro", zero_division=0); b = prf(y, p, average="binary", zero_division=0)
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    r = dict(run=run, n=len(y), n_pos=int(y.sum()), thr=thr, auc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s), accuracy=(tp + tn) / len(y),
             balanced_acc=(sens + spec) / 2, specificity=spec, w_p=w[0], w_r=w[1], w_f1=w[2], m_p=m[0], m_r=m[1], m_f1=m[2], pos_p=b[0], pos_r=b[1], pos_f1=b[2], tp=tp, fp=fp, fn=fn, tn=tn, flagged=p.mean())
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f"runs/egfr_prof/abmil_{MODE}_metrics_by_run.csv", index=False)
chk = [(np.abs(R.set_index("run")[a] - M[b].astype(float)).max()) for a, b in (("auc", "auc"), ("w_f1", "w_f1"), ("pos_f1", "pos_f1"), ("w_p", "w_precision"), ("pos_r", "pos_recall"))]
print("max abs diff vs original metrics (auc,w_f1,pos_f1,w_p,pos_r):", np.round(chk, 6))
S2 = R.drop(columns="run").agg(["mean", "std"]).T; S2.to_csv(f"runs/egfr_prof/abmil_{MODE}_metrics_summary.csv"); print(S2.round(3).to_string())
