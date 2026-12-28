"""Summary of the overfitting experiments (runs/ft2/<tag>/): loss curve by epoch fraction (val loss, patch-level val AUC), best point by VAL loss, and ABMIL/head VAL (selection) and TEST (information only) ROC-AUC.
Baseline = lr 1e-7 run in runs/ft_sweep/lr1e-7 (per-epoch val only).   PYTHONPATH=src python scripts/summarize_ft2.py"""
import glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
rows = []
for d in sorted(glob.glob("runs/ft2/*/")):
    tag = os.path.basename(d.rstrip("/"))
    if not os.path.exists(f"{d}loss_curve.csv"): continue
    L = pd.read_csv(f"{d}loss_curve.csv"); S = pd.read_csv(f"{d}scores.csv") if os.path.exists(f"{d}scores.csv") else pd.DataFrame(); 
    if len(S): S["y"] = S.case.map(G)
    for run, g in L.groupby("run"):
        b = g.loc[g.val_loss.idxmin()]
        r = dict(exp=tag, split=42 + run, best_epoch=b.epoch, val_loss_best=b.val_loss, val_loss_first=g.val_loss.iloc[0], val_loss_last=g.val_loss.iloc[-1], patch_val_auc_best=b.get("val_patch_auc", np.nan), patch_val_auc_last=g.val_patch_auc.iloc[-1])
        for m in ("uni2h_ft_head", "uni2h_ft_abmil"):
            for role in ("val", "test"):
                s = S[(S.run == run) & (S.method == m) & (S.role == role)] if len(S) else []
                r[f"{m[9:]}_{role}_auc"] = roc_auc_score(s.y, s.score) if len(s) and s.y.nunique() > 1 else np.nan
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv("runs/ft2/summary.csv", index=False)
print(R.round(3).to_string(index=False) if len(R) else "no finished experiments yet")
CUR = [pd.read_csv(f"{d}loss_curve.csv").assign(exp=os.path.basename(d.rstrip("/"))) for d in sorted(glob.glob("runs/ft2/*/")) if os.path.exists(f"{d}loss_curve.csv")]
for tag, g in (pd.concat(CUR).groupby(["exp", "run"]) if CUR else []):
    print(f"\n{tag}  (epoch: train / val / patch-val-AUC)"); print("  " + "  ".join(f"{e:.2f}: {t:.2f}/{v:.2f}/{a:.2f}" for e, t, v, a in zip(g.epoch, g.train_loss, g.val_loss, g.val_patch_auc)))
print("\nBaseline lr 1e-7 split 42 (runs/ft_sweep): epochs 1/2/3 val loss 1.655 / 1.926 / 2.421; ABMIL val AUC 0.895")
