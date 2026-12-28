"""Does label noise (EGFR variants of unclear function) explain why some test splits are hard?

For each patient split (seeds 42-46, the same ones used by arm A and B) this counts how many
EGFR+ TEST patients carry only `other` variants (see data/raw/egfr_variant_categories.csv:
not classic/activating) and re-scores every model's saved slide predictions with the `other`-only
patients REMOVED from the test set (positives = activating EGFR vs. true negatives).
Models are not retrained; arm B (UNI 20x+5x, MLP) is re-fit because its predictions were not saved.

The variant classification is the analyst's, based on the literature, and still needs expert
review, so this is an exploratory diagnostic, not a result.

    python scripts/analyze_label_noise_by_split.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402

any_ = pd.read_csv("data/raw/egfr_variants/any.csv").set_index("case_id").EGFR
act = pd.read_csv("data/raw/egfr_variants/act_all.csv").set_index("case_id").EGFR
other_only = set(any_.index[(any_ == 1) & (act == 0)])
f2c = pd.read_csv("data/raw/gdc_manifest.csv").set_index("file_id").case_id.to_dict()

SCRATCH = {
    ("mma", 42): "runs/egfr_stratified/mma_from_scratch_posweight", ("inception", 42): "runs/egfr_inception_v3/scratch",
    **{(m, s): f"runs/egfr_cv_scratch/{m}/split{s}" for m in ("mma", "inception") for s in (43, 44, 45, 46)},
}

d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float().to(device)
case = np.array(d["case_id"]); fid = np.array(d["file_id"])
patients, pat_idx = np.unique(case, return_inverse=True)
y_pat = np.array([int(d["label"].numpy()[pat_idx == p][0]) for p in range(len(patients))])
y_patch = torch.from_numpy(y_pat[pat_idx]).float().unsqueeze(1).to(device)
labels = dict(zip(patients, y_pat))


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 else float("nan")


rows = []
for s in (42, 43, 44, 45, 46):
    sp = stratified_case_level_split(list(patients), labels, 0.70, 0.15, s)
    test_pos = [c for c, v in sp.items() if v == "test" and labels[c] == 1]
    n_other = sum(c in other_only for c in test_pos)
    part = np.array([sp[c] for c in case])
    idx = {k: torch.from_numpy(np.where(part == k)[0]).to(device) for k in ("train", "val", "test")}
    # arm B predictions (20x+5x MLP), mean over 5 inits
    te = idx["test"].cpu().numpy()
    probs = np.mean([fit_predict(X, y_patch, idx["train"], idx["val"], idx["test"], "mlp", 1000 * s + k, device) for k in range(5)], 0)
    b = pd.DataFrame({"file_id": fid[te], "prob": probs}).groupby("file_id").prob.mean().reset_index()
    preds = {"UNI+MLP (B)": b}
    for m in ("mma", "inception"):
        preds[{"mma": "DeepPATHO-style (A)", "inception": "Inception v3 (A)"}[m]] = pd.read_csv(Path(SCRATCH[(m, s)]) / "test_slide_scores.csv")[["file_id", "prob"]]
    for name, p in preds.items():
        p = p.copy(); p["case"] = p.file_id.map(f2c); p["y_any"] = p.case.map(labels)
        keep = ~p.case.isin(other_only)
        rows.append({"split": s, "model": name, "test_pos_patients": len(test_pos), "of_which_other_only": n_other,
                     "auc_original_labels": auc(p.y_any, p.prob), "auc_without_other_only_patients": auc(p.y_any[keep], p.prob[keep])})

df = pd.DataFrame(rows)
out = Path("runs/egfr_label_noise"); out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "by_split.csv", index=False)
print(df.round(3).to_string(index=False))
print("\nmean over splits:")
print(df.groupby("model")[["auc_original_labels", "auc_without_other_only_patients"]].mean().round(3).to_string())
print("\ncorrelation across splits between #other-only test positives and original AUC (all models pooled): %.2f"
      % np.corrcoef(df.of_which_other_only, df.auc_original_labels)[0, 1])
