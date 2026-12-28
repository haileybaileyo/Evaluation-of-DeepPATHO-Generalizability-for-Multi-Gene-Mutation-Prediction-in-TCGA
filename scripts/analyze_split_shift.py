"""How different is each split's TEST set from its TRAIN set? (is split 46 hard because it is 'shifted'?)

For each patient split (seeds 42-46) it measures, on patient-level UNI embeddings and on hospital codes:
  hospital_tv        total-variation distance between the hospital distributions of train and test
  unseen_site_frac   share of test patients from a hospital with <5 training patients
  domain_auc         AUC of a classifier that tries to tell train patients from test patients (0.5 = no shift)
  kl_test_vs_train   Gaussian KL(test || train) on the first 10 principal components (0 = identical)
and puts them next to each split's slide AUC (from runs/egfr_uni_head_splits/paired_vs_scratch.csv).
With only 5 splits any correlation is anecdotal; this is a diagnostic, not a test.

    python scripts/analyze_split_shift.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402

d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = torch.cat([d["local_emb"], d["global_emb"]], 1).numpy(); case = np.array(d["case_id"])
pats = np.array(sorted(set(case)))
M = np.stack([X[case == p].mean(0) for p in pats]); y = np.array([int(d["label"].numpy()[case == p][0]) for p in pats])
site = np.array([p.split("-")[1] for p in pats])
P = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(M))
labels = dict(zip(pats, y))


def kl_gauss(a, b, ridge=1e-3):
    k = a.shape[1]
    ma, mb = a.mean(0), b.mean(0)
    Sa = np.cov(a.T) + ridge * np.eye(k); Sb = np.cov(b.T) + ridge * np.eye(k)
    Sbi = np.linalg.inv(Sb)
    return 0.5 * (np.trace(Sbi @ Sa) + (mb - ma) @ Sbi @ (mb - ma) - k + np.log(np.linalg.det(Sb) / np.linalg.det(Sa)))


rows = []
for s in (42, 43, 44, 45, 46):
    sp = stratified_case_level_split(list(pats), labels, 0.70, 0.15, s)
    part = np.array([sp[p] for p in pats]); tr, te = part == "train", part == "test"
    ps = pd.Series(site[tr]).value_counts(normalize=True); pt = pd.Series(site[te]).value_counts(normalize=True)
    allsites = ps.index.union(pt.index)
    tv = 0.5 * np.abs(ps.reindex(allsites, fill_value=0) - pt.reindex(allsites, fill_value=0)).sum()
    ctr = pd.Series(site[tr]).value_counts()
    unseen = float(np.mean([ctr.get(x, 0) < 5 for x in site[te]]))
    sel = tr | te; dom = te[sel].astype(int)
    pr = cross_val_predict(LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced"), P[sel], dom,
                           cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    rows.append({"split": s, "hospital_tv": tv, "unseen_site_frac": unseen, "domain_auc": roc_auc_score(dom, pr),
                 "kl_test_vs_train": kl_gauss(P[te][:, :10], P[tr][:, :10]), "test_pos": int(y[te].sum()), "test_n": int(te.sum())})

df = pd.DataFrame(rows).set_index("split")
auc = pd.read_csv("runs/egfr_uni_head_splits/paired_vs_scratch.csv").set_index("split")
df = df.join(auc[["inception_scratch", "deeppatho_style_scratch", "uni_20x+5x_mlp"]])
out = Path("runs/egfr_split_shift"); out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "summary.csv")
print(df.round(3).to_string())
print("\nSpearman correlation across the 5 splits (n=5, anecdotal):")
for c in ("hospital_tv", "unseen_site_frac", "domain_auc", "kl_test_vs_train"):
    print(f"  {c:18s} vs DeepPATHO-style AUC {df[c].corr(df['deeppatho_style_scratch'], method='spearman'):+.2f} | vs UNI-MLP AUC {df[c].corr(df['uni_20x+5x_mlp'], method='spearman'):+.2f}")
