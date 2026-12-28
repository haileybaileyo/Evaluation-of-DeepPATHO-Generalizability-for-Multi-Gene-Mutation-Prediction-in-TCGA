"""Prediction-score histograms for the activating-only-label experiment: CV x20 out-of-fold slide scores (averaged over repeats) of UNI+MLP trained on
(a) the original label and (b) the activating-only label, both scored on the same slides (other-only patients removed; positives = classic/activating)."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
sys.path.insert(0, "src")
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402
plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
dev = torch.device("cuda")
d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float().to(dev)
case = np.array(d["case_id"]); patients, pat_idx = np.unique(case, return_inverse=True)
fid = np.unique(np.array(d["file_id"]), return_inverse=True); slide_idx = fid[1]; ns = slide_idx.max() + 1
y_any = np.array([int(d["label"].numpy()[pat_idx == p][0]) for p in range(len(patients))])
act = pd.read_csv("data/raw/egfr_variants/act_all.csv").set_index("case_id").EGFR
y_act = np.array([int(act.get(c, 0)) for c in patients]); other = (y_any == 1) & (y_act == 0)
slide_pat = np.zeros(ns, int); slide_pat[slide_idx] = pat_idx; keep = ~other[slide_pat]; ys = y_act[slide_pat]
res = {}
for name, ytr in (("기존 라벨로 학습", y_any), ("activating만 양성으로 학습", y_act)):
    yp = torch.from_numpy(ytr[pat_idx]).float().unsqueeze(1).to(dev); acc = np.zeros(ns)
    for r in range(20):
        pp = np.zeros(len(case))
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(len(y_any)), y_any)):
            a, b = train_test_split(tr, test_size=0.15, stratify=ytr[tr], random_state=42 + 100 * r + f)
            g = lambda ps: torch.from_numpy(np.where(np.isin(pat_idx, ps))[0]).to(dev); t = g(te)
            pp[t.cpu().numpy()] = fit_predict(X, yp, g(a), g(b), t, "mlp", 42 + 1000 * r + f, dev)
        acc += pd.DataFrame({"s": slide_idx, "p": pp}).groupby("s").p.mean().reindex(range(ns)).values
    res[name] = acc / 20
pd.DataFrame({"file_id": fid[0], "label_clean": ys, "keep": keep, **{k: v for k, v in res.items()}}).to_csv("runs/egfr_uni_act_threshold/oof_slide_scores.csv", index=False)
BINS = np.linspace(0, 1, 11); NEG, POS = "#8a949e", "#76172B"
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for ax, (name, sc) in zip(axs, res.items()):
    y, s = ys[keep], sc[keep]
    ax.hist(s[y == 0], BINS, density=True, color=NEG, alpha=.75, label=f"EGFR− (n={int((y == 0).sum())})")
    ax.hist(s[y == 1], BINS, density=True, color=POS, alpha=.65, label=f"EGFR+ (n={int((y == 1).sum())})")
    ax.plot(s[y == 1], np.full((y == 1).sum(), -0.05), "|", color=POS, ms=8, clip_on=False)
    ax.set_title(f"{name}\nAUC {roc_auc_score(y, s):.3f}", fontsize=13); ax.set_xlim(0, 1); ax.set_xlabel("슬라이드 점수 (패치 확률 평균)", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11)
axs[0].set_ylabel("밀도", fontsize=12); axs[0].legend(frameon=False, fontsize=11)
fig.tight_layout(); fig.savefig("reports/lm2/act_hist.png", dpi=200); print({k: round(roc_auc_score(ys[keep], v[keep]), 3) for k, v in res.items()})
