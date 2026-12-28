"""Aggregate the from-scratch runs over the 5 patient splits (seeds 42-46).

Reads each run's test_result.json and writes runs/egfr_cv_scratch/summary.csv plus a
printed table: per-split slide/patch AUC, mean +/- sd over splits, and the paired
(same split, same test patients) difference DeepPATHO-style minus Inception v3.

    python scripts/summarize_cv_scratch.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = {
    ("mma", 42): "runs/egfr_stratified/mma_from_scratch_posweight",
    ("inception", 42): "runs/egfr_inception_v3/scratch",
}
for m in ("mma", "inception"):
    for s in (43, 44, 45, 46):
        RUNS[(m, s)] = f"runs/egfr_cv_scratch/{m}/split{s}"

rows = []
for (m, s), p in RUNS.items():
    f = Path(p) / "test_result.json"
    if not f.exists():
        continue
    r = json.load(open(f))
    sm, pm = r["test_slide_metrics"], r["test_patch_metrics"]
    rows.append({"model": m, "split": s, "epochs": r.get("n_epochs_run"), "slide_auc": sm["roc_auc"], "slide_pr_auc": sm["pr_auc"],
                 "patch_auc": pm["roc_auc"], "patch_pr_auc": pm["pr_auc"], "n_pos_slides": sm["n_positive"], "n_slides": sm["n_slides"]})
df = pd.DataFrame(rows).sort_values(["model", "split"])
out = Path("runs/egfr_cv_scratch"); out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "summary.csv", index=False)

print(df.round(3).to_string(index=False))
print("\nmean +/- sd over splits (n splits = %d):" % df.groupby("model").size().iloc[0])
for m, g in df.groupby("model"):
    print(f"  {m:10s} slide AUC {g.slide_auc.mean():.3f} +/- {g.slide_auc.std(ddof=1):.3f} (min {g.slide_auc.min():.3f}, max {g.slide_auc.max():.3f})"
          f" | patch AUC {g.patch_auc.mean():.3f} +/- {g.patch_auc.std(ddof=1):.3f}"
          f" | slide PR-AUC {g.slide_pr_auc.mean():.3f}")
piv = df.pivot(index="split", columns="model", values="slide_auc")
d = piv["mma"] - piv["inception"]
print("\npaired slide-AUC difference (DeepPATHO-style minus Inception v3), per split:", d.round(3).to_dict())
print(f"  mean difference {d.mean():.3f}; DeepPATHO-style higher in {(d > 0).sum()}/{len(d)} splits")
print("note: the 5 test sets overlap (7-15 shared patients per pair), so these are repeated random splits, not independent folds.")
