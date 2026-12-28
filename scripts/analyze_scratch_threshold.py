"""Precision/recall of the from-scratch CNN runs under the SAME validation-fitted threshold rules used for UNI (F1-max, recall>=0.7, recall>=0.8).
Uses runs/fast/<exp>/split*/val_slide_scores.csv (saved by fast_train.py since 2026-10-20) and test_slide_scores.csv; any-EGFR labels; slide level.
    PYTHONPATH=src python scripts/analyze_scratch_threshold.py"""
import glob
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix
from deeppatho_gen.metrics import find_best_threshold, find_threshold_recall_first

RULES = {"F1 최대": find_best_threshold, "재현율>=0.7": lambda y, s: find_threshold_recall_first(y, s, "recall0.7"), "재현율>=0.8": lambda y, s: find_threshold_recall_first(y, s, "recall0.8")}
rows = []
for vf in sorted(glob.glob("runs/fast/*/split*/val_slide_scores.csv")):
    exp, sp = vf.split("/")[2], vf.split("split")[1].split("/")[0]
    if exp in ("act", "site_base", "site_inst"):
        continue
    v = pd.read_csv(vf); t = pd.read_csv(vf.replace("val_", "test_"))
    for name, fn in RULES.items():
        thr = fn(v.label_any.values, v.prob.values); pred = (t.prob.values >= thr).astype(int); y = t.label_any.values
        tn, fp, fn_, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append(dict(exp=exp, split=sp, rule=name, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn_, 1), flagged=pred.mean(), prevalence=y.mean()))
df = pd.DataFrame(rows); df.to_csv("runs/fast/threshold_summary_by_split.csv", index=False)
fam = {"base": "base", "base_s2": "base", "inst": "inst", "inst_s2": "inst", "inst_s3": "inst", "gn_inst": "gn_inst", "gn_inst_s2": "gn_inst",
       "inst_color": "inst_color", "inst_color_s2": "inst_color", "combo": "combo", "combo_s2": "combo", "combo_inst": "combo_inst", "bal": "bal", "lr1e5": "lr1e5"}
df["family"] = df.exp.map(fam).fillna(df.exp)
out = df.groupby(["family", "rule"])[["precision", "recall", "flagged", "prevalence"]].mean().round(3).unstack("rule")
pd.set_option("display.width", 250); print(out[["precision", "recall"]].to_string())
print("\nrun counts per family:", df.groupby("family").exp.nunique().to_dict()); print("mean prevalence (precision of flag-everything):", round(df.prevalence.mean(), 3))
