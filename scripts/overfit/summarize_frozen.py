"""Validation-only comparison of the frozen-head variants -> reports/overfit/frozen_val_summary.csv (+ markdown on stdout). Test columns are not read here."""
import numpy as np, pandas as pd
from pathlib import Path
ORDER = ["base", "wd0.1", "wd1", "wd10", "wd30", "wd100", "drop0.25", "drop0.5", "lr1e-4", "lr1e-5", "bs256", "bs1024", "bal0.5", "ls0.05", "ls0.1", "ls0.2", "ls0.4"]
rows = []
for t in ORDER:
    C = pd.read_csv(f"runs/overfit/frozen/{t}/curve.csv")
    for s, d in C.groupby("seed"):
        d = d.reset_index(drop=True); b = d.loc[d.val_loss.idxmin()]; f = d.iloc[-1]
        rows.append(dict(tag=t, seed=s, first_val=d.val_loss.iloc[0], min_val=b.val_loss, epoch_min=b.epoch, final_val=f.val_loss, rise=f.val_loss - b.val_loss, final_train=f.train_loss_eval, final_cal=f.val_loss_calibrated, min_cal=d.val_loss_calibrated.min(),
                         patch_auc_best=b.val_patch_auc, patch_auc_final=f.val_patch_auc, patient_auc_best=b.val_patient_auc, patient_auc_final=f.val_patient_auc,
                         patch_ap_best=b.val_patch_prauc_w, patch_ap_final=f.val_patch_prauc_w, patient_ap_best=b.val_patient_prauc_w, patient_ap_final=f.val_patient_prauc_w))
R = pd.DataFrame(rows); R.to_csv("reports/overfit/frozen_val_by_seed.csv", index=False)
g = R.drop(columns="seed").groupby("tag", sort=False); M, S = g.mean(), g.std()
(M.round(3).astype(str) + " ± " + S.round(3).astype(str)).to_csv("reports/overfit/frozen_val_summary.csv")
pd.set_option("display.width", 250)
print(M.round(3).to_string()); print("SD"); print(S.round(3).to_string())
base = R[R.tag == "base"].set_index("seed")
print("\nseeds (of 5) better than base: final_val lower / min_val lower / best-ckpt patch AUC higher / best-ckpt patient wPRAUC higher")
for t in ORDER[1:]:
    d = R[R.tag == t].set_index("seed"); print(t, (d.final_val < base.final_val).sum(), (d.min_val < base.min_val).sum(), (d.patch_auc_best > base.patch_auc_best).sum(), (d.patient_ap_best > base.patient_ap_best).sum())
