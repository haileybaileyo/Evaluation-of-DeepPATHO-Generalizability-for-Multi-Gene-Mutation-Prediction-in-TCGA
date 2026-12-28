"""P/R/F1 of UNI2-h frozen + ABMIL at FDR 5%/1% under different metric definitions (all on the same saved scores).
    binary + sample_weight | micro + sample_weight | macro (= weighted when classes are balanced) + sample_weight | weighted without sample_weight (old)
Mean +- SD over splits 42-46.   python scripts/metric_versions.py -> runs/metric_versions_frozen.csv, reports/lm7/versions.json"""
import json, numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support as prf
from sklearn.utils.class_weight import compute_sample_weight
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label
S = pd.read_csv("runs/egfr_prof_uni2h/splits_scores.csv"); S = S[(S.method == "abmil") & S.role.isin(["val", "test"])].assign(y=lambda d: d.case.map(G).astype(int))
def thr(yv, sv, a):
    neg = sv[yv == 0]
    for t in np.unique(np.r_[sv, 1.0 + 1e-9]):
        if (neg >= t).mean() <= a: return float(t)
V = {"binary (양성만) + 가중": ("binary", True), "micro + 가중": ("micro", True), "macro·weighted + 가중": ("macro", True), "weighted, 가중 없음 (예전)": ("weighted", False)}
rows = []
for run, d in S.groupby("run"):
    v, te = d[d.role == "val"], d[d.role == "test"]; yt, st = te.y.values, te.score.values; w = compute_sample_weight("balanced", yt)
    for a in (0.05, 0.01):
        p = (st >= thr(v.y.values, v.score.values, a)).astype(int)
        for name, (avg, sw) in V.items():
            P, R, F, _ = prf(yt, p, average=avg, zero_division=0, sample_weight=w if sw else None)
            rows.append(dict(run=run, fdr=a, version=name, P=P, R=R, F1=F))
R = pd.DataFrame(rows); R.to_csv("runs/metric_versions_frozen.csv", index=False)
out = {}
for (a, name), g in R.groupby(["fdr", "version"], sort=False):
    out[f"{name}|{a}"] = {k: f"{g[k].mean():.2f} ± {g[k].std():.2f}" for k in ("P", "R", "F1")}
json.dump(out, open("reports/lm7/versions.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=1))
