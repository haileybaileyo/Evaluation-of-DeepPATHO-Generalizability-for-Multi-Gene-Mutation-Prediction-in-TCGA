"""Which EGFR+ test patients are scored low by every model? (per-patient diagnostic, all splits 42-46)

For each split and each EGFR+ test patient: percentile rank of the patient's mean slide score among all
test patients, for DeepPATHO-style (A), Inception v3 (A) and UNI+MLP (B, refit, 5 inits), plus the
patient's EGFR variants + category, #slides, #patches, and tissue-source site. Exploratory.

    PYTHONPATH=src python scripts/analyze_positive_patients.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402

f2c = pd.read_csv("data/raw/gdc_manifest.csv").set_index("file_id").case_id.to_dict()
det = pd.read_csv("data/raw/egfr_mutation_details.csv")
cat = pd.read_csv("data/raw/egfr_variant_categories.csv").drop_duplicates("proteinChange").set_index("proteinChange").category
det["cat"] = det.proteinChange.map(cat).fillna("?")
variants = det.groupby("patientId").apply(lambda g: "; ".join(f"{p}({c})" for p, c in zip(g.proteinChange, g.cat)))
SCRATCH = {("mma", 42): "runs/egfr_stratified/mma_from_scratch_posweight", ("inception", 42): "runs/egfr_inception_v3/scratch",
           **{(m, s): f"runs/egfr_cv_scratch/{m}/split{s}" for m in ("mma", "inception") for s in (43, 44, 45, 46)}}

d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float().to(dev)
case = np.array(d["case_id"]); fid = np.array(d["file_id"])
patients, pat_idx = np.unique(case, return_inverse=True)
y_pat = np.array([int(d["label"].numpy()[pat_idx == p][0]) for p in range(len(patients))])
y_patch = torch.from_numpy(y_pat[pat_idx]).float().unsqueeze(1).to(dev)
labels = dict(zip(patients, y_pat))
n_slides = pd.Series(fid).groupby(case).nunique(); n_patch = pd.Series(case).value_counts()

rows = []
for s in (42, 43, 44, 45, 46):
    sp = stratified_case_level_split(list(patients), labels, 0.70, 0.15, s)
    part = np.array([sp[c] for c in case])
    idx = {k: torch.from_numpy(np.where(part == k)[0]).to(dev) for k in ("train", "val", "test")}
    te = idx["test"].cpu().numpy()
    probs = np.mean([fit_predict(X, y_patch, idx["train"], idx["val"], idx["test"], "mlp", 1000 * s + k, dev) for k in range(5)], 0)
    per = {"UNI+MLP": pd.DataFrame({"file_id": fid[te], "prob": probs}).groupby("file_id").prob.mean().reset_index()}
    for m, nm in (("mma", "DeepPATHO"), ("inception", "Inception")):
        per[nm] = pd.read_csv(Path(SCRATCH[(m, s)]) / "test_slide_scores.csv")[["file_id", "prob"]]
    pct = {}
    for nm, p in per.items():
        p = p.assign(case=p.file_id.map(f2c)).groupby("case").prob.mean()
        pct[nm] = p.rank(pct=True)  # 1.0 = highest score in test set
    for c in (c for c, v in sp.items() if v == "test" and labels[c] == 1):
        rows.append({"split": s, "case": c, "site": c.split("-")[1], "n_slides": n_slides.get(c), "n_patches": n_patch.get(c),
                     "variants": variants.get(c, "?"), **{f"pct_{k}": v.get(c) for k, v in pct.items()}})
df = pd.DataFrame(rows)
df["pct_mean"] = df[[c for c in df if c.startswith("pct_") and c != "pct_mean"]].mean(axis=1)
df.to_csv("runs/egfr_split46_patients/positives_by_split.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
for s, g in df.groupby("split"):
    print(f"\n=== split {s} ===")
    print(g.sort_values("pct_mean").drop(columns="split").round(2).to_string(index=False))
print("\nmean percentile of positives per split (0.5 = chance):")
print(df.groupby("split")[["pct_DeepPATHO", "pct_Inception", "pct_UNI+MLP"]].mean().round(2))
