"""Summarise runs/fast/<exp>/split<s>/test_result.json: slide AUC (train label), slide/patient AUC on the original `any` labels, epochs, per experiment.
    python scripts/summarize_fast.py  ->  runs/fast/summary.csv + printed table (mean over finished splits, with the previous arm-A numbers for reference)."""
import glob, json
import numpy as np, pandas as pd
rows = []
for f in sorted(glob.glob("runs/fast/*/split*/test_result.json")):
    e, s = f.split("/")[2], int(f.split("split")[1].split("/")[0]); r = json.load(open(f))
    rows.append(dict(exp=e, split=s, slide_auc=r["test_slide_metrics"]["roc_auc"], slide_auc_any=r["slide_auc_any_labels"], patient_auc_any=r["patient_auc_any_labels"],
                     epochs=r["n_epochs_run"], best_val_loss=r["best_val_loss"]))
df = pd.DataFrame(rows); df.to_csv("runs/fast/summary.csv", index=False)
A = {"mma": {42: .467, 43: .414, 44: .434, 45: .667, 46: .210}, "inception": {42: .410, 43: .322, 44: .321, 45: .659, 46: .173}}
pv = df.pivot(index="exp", columns="split", values="slide_auc_any")
pv["mean"] = pv.mean(1); pv["sd"] = pv.iloc[:, :-1].std(1); pv["n"] = pv.iloc[:, :-2].notna().sum(1)
pv["patient_auc"] = df.groupby("exp").patient_auc_any.mean(); pv["epochs"] = df.groupby("exp").epochs.mean()
print("slide AUC (original any labels) by split\n", pv.round(3).to_string())
print("\nreference arm A: DeepPATHO-style mean %.3f, Inception mean %.3f" % (np.mean(list(A["mma"].values())), np.mean(list(A["inception"].values()))))
