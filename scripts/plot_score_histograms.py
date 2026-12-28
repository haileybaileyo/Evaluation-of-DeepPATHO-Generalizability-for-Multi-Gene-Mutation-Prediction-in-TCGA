"""Prediction-score histograms (slide-level mean probability, EGFR+ vs EGFR-) for the experiments shown in lab meeting.

  fig 1: UNI frozen + head (20x+5x MLP), A's splits 42-46 (refit, mean of 5 inits)
  fig 2: UNI frozen + head, patient-level 5-fold CV x20 (out-of-fold scores averaged over repeats)
  fig 3: Cox-pretrain transfer (split 42) vs. from-scratch baseline (saved test_slide_scores.csv)

    PYTHONPATH=src python scripts/plot_score_histograms.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402

OUT = Path("runs/egfr_score_hist"); OUT.mkdir(parents=True, exist_ok=True)
NEG, POS = "#7a8793", "#76172B"
BINS = np.linspace(0, 1, 11)

d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float().to(dev)
case = np.array(d["case_id"]); fid = np.array(d["file_id"])
patients, pat_idx = np.unique(case, return_inverse=True)
slides, slide_idx = np.unique(fid, return_inverse=True)
y_pat = np.array([int(d["label"].numpy()[pat_idx == p][0]) for p in range(len(patients))])
y_patch = torch.from_numpy(y_pat[pat_idx]).float().unsqueeze(1).to(dev)
labels = dict(zip(patients, y_pat))
slide_y = np.zeros(len(slides), int); slide_y[slide_idx] = y_pat[pat_idx]


def hist(ax, y, s, title):
    y = np.asarray(y); s = np.asarray(s)
    ax.hist(s[y == 0], BINS, density=True, color=NEG, alpha=.75, label=f"EGFR− (n={int((y == 0).sum())})")
    ax.hist(s[y == 1], BINS, density=True, color=POS, alpha=.65, label=f"EGFR+ (n={int((y == 1).sum())})")
    ax.plot(s[y == 1], np.full((y == 1).sum(), -0.05), "|", color=POS, ms=8, clip_on=False)
    ax.set_title(f"{title}\nAUC {roc_auc_score(y, s):.3f}", fontsize=9)
    ax.set_xlim(0, 1); ax.set_xlabel("slide score (mean patch prob.)", fontsize=8); ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)


def row_fig(items, fname, suptitle):
    fig, axs = plt.subplots(1, len(items), figsize=(3.1 * len(items), 3.1), sharey=False)
    for ax, (y, s, t) in zip(np.atleast_1d(axs), items):
        hist(ax, y, s, t)
    np.atleast_1d(axs)[0].set_ylabel("density", fontsize=8); np.atleast_1d(axs)[0].legend(fontsize=7, frameon=False)
    fig.suptitle(suptitle, fontsize=10); fig.tight_layout(); fig.savefig(fname, dpi=160); plt.close(fig)


# ---- fig 1: A's splits
items, rows = [], []
for s in (42, 43, 44, 45, 46):
    sp = stratified_case_level_split(list(patients), labels, 0.70, 0.15, s)
    part = np.array([sp[c] for c in case])
    idx = {k: torch.from_numpy(np.where(part == k)[0]).to(dev) for k in ("train", "val", "test")}
    te = idx["test"].cpu().numpy()
    p = np.mean([fit_predict(X, y_patch, idx["train"], idx["val"], idx["test"], "mlp", 1000 * s + k, dev) for k in range(5)], 0)
    g = pd.DataFrame({"slide": slide_idx[te], "prob": p}).groupby("slide").prob.mean()
    y, sc = slide_y[g.index.values], g.values
    items.append((y, sc, f"split {s}"))
    rows.append(pd.DataFrame({"split": s, "file_id": slides[g.index.values], "label": y, "prob": sc}))
pd.concat(rows).to_csv(OUT / "uni_mlp_splits_slide_scores.csv", index=False)
row_fig(items, "reports/EGFR_hist_uni_splits.png", "UNI frozen + MLP head (20x+5x), test slides, A's splits 42–46")

# ---- fig 2: 5-fold CV x20
n_pat, n_slide, R = len(patients), len(slides), 20
acc = np.zeros(n_slide)
for r in range(R):
    patch_p = np.zeros(len(case))
    for f, (tr_p, te_p) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(n_pat), y_pat)):
        tr_in, va_in = train_test_split(tr_p, test_size=0.15, stratify=y_pat[tr_p], random_state=42 + 100 * r + f)
        ix = lambda ps: torch.from_numpy(np.where(np.isin(pat_idx, ps))[0]).to(dev)
        te_i = ix(te_p)
        patch_p[te_i.cpu().numpy()] = fit_predict(X, y_patch, ix(tr_in), ix(va_in), te_i, "mlp", 42 + 1000 * r + f, dev)
    acc += pd.DataFrame({"s": slide_idx, "p": patch_p}).groupby("s").p.mean().reindex(range(n_slide)).values
acc /= R
pd.DataFrame({"file_id": slides, "label": slide_y, "prob": acc}).to_csv(OUT / "uni_mlp_cv_slide_scores.csv", index=False)
patient_s = pd.Series(acc).groupby(pat_idx[np.array([np.where(slide_idx == i)[0][0] for i in range(n_slide)])]).mean()
row_fig([(slide_y, acc, "slides (n=%d)" % n_slide), (y_pat[patient_s.index.values], patient_s.values, "patients (n=%d)" % len(patient_s))],
        "reports/EGFR_hist_uni_cv.png", "UNI frozen + MLP head (20x+5x), out-of-fold scores, patient-level 5-fold CV ×20")

# ---- fig 3: Cox transfer vs scratch
src = {"MMA scratch": "runs/egfr_stratified/mma_from_scratch_posweight", "MMA Cox→frozen": "runs/egfr_cox_transfer/mma/split42_frozen",
       "MMA Cox→full": "runs/egfr_cox_transfer/mma/split42_full", "Inception scratch": "runs/egfr_inception_v3/scratch",
       "Inception Cox→frozen": "runs/egfr_cox_transfer/inception/split42_frozen", "Inception Cox→full": "runs/egfr_cox_transfer/inception/split42_full"}
fig, axs = plt.subplots(2, 3, figsize=(9.3, 6.2))
order = ["MMA scratch", "MMA Cox→frozen", "MMA Cox→full", "Inception scratch", "Inception Cox→frozen", "Inception Cox→full"]
for ax, k in zip(axs.ravel(), order):
    t = pd.read_csv(Path(src[k]) / "test_slide_scores.csv"); hist(ax, t.label, t.prob, k)
axs[0, 0].set_ylabel("density", fontsize=8); axs[1, 0].set_ylabel("density", fontsize=8); axs[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Cox-pretraining transfer vs. from scratch (split 42, test slides)", fontsize=10); fig.tight_layout()
fig.savefig("reports/EGFR_hist_cox_transfer.png", dpi=160)
print("done")
