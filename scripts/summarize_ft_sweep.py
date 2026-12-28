"""Summary of the full fine-tune lr sweep. SELECTION uses VALIDATION only (best-epoch val patch loss, val ROC-AUC); test ROC-AUC is printed for information, never for choosing.
    PYTHONPATH=src python scripts/summarize_ft_sweep.py"""
import glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label
dirs = {"1e-6 (11/12)": "runs/egfr_uni2h_ft_full", **{os.path.basename(d.rstrip("/"))[2:]: d.rstrip("/") for d in sorted(glob.glob("runs/ft_sweep/lr*/"), key=lambda p: -float(p.rstrip("/").split("lr")[-1]))}}
rows = []
for lr, d in dirs.items():
    if not os.path.exists(f"{d}/scores.csv"): continue
    L, S = pd.read_csv(f"{d}/loss_curve.csv"), pd.read_csv(f"{d}/scores.csv"); S["y"] = S.case.map(G)
    for run, g in L.groupby("run"):
        r = dict(lr=lr, split=42 + run, best_ep=int(g.val_loss.idxmin() - g.index[0]) + 1, val_loss_ep1=g.val_loss.iloc[0], val_loss_min=g.val_loss.min(), val_loss_last=g.val_loss.iloc[-1], n_ep=len(g))
        for m in ("uni2h_ft_head", "uni2h_ft_abmil"):
            for role in ("val", "test"):
                s = S[(S.run == run) & (S.method == m) & (S.role == role)]
                r[f"{m[9:]}_{role}_auc"] = roc_auc_score(s.y, s.score) if len(s) and s.y.nunique() > 1 else np.nan
        rows.append(r)
R = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.round(3).to_string(index=False)); R.to_csv("runs/ft_sweep/summary_by_split.csv", index=False)
print("\nSame-split comparison on split 42 (selection = VAL columns):"); print(R[R.split == 42].round(3).to_string(index=False))
