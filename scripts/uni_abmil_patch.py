"""Patient-level gated attention MIL (ABMIL) on the cached UNI patch embeddings (20x+5x concat, 2048-d); bag = one patient (all cached patches).
Patient-level stratified 5-fold CV x5. Compares to the patch-level MLP head (same folds family). Exploratory.

    PYTHONPATH=src python scripts/uni_abmil_patch.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

OUT = Path("runs/uni_abmil_patch"); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float()
case = np.array(d["case_id"]); patients, pat_idx = np.unique(case, return_inverse=True)
y = np.array([int(d["label"].numpy()[pat_idx == p][0]) for p in range(len(patients))])
bags = [X[torch.from_numpy(np.where(pat_idx == p)[0])] for p in range(len(patients))]


class ABMIL(nn.Module):
    def __init__(self, din=2048, h=256, drop=0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop))
        self.a, self.b, self.w = nn.Linear(h, 128), nn.Linear(h, 128), nn.Linear(128, 1)
        self.cls = nn.Linear(h, 1)

    def forward(self, x):
        h = self.fc(x); a = self.w(torch.tanh(self.a(h)) * torch.sigmoid(self.b(h))).softmax(0)
        return self.cls((a * h).sum(0, keepdim=True)).squeeze()


def fit_predict(tr, va, te, seed, max_epochs=60, patience=10, lr=2e-4, wd=1e-2, max_patches=1000):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu = torch.cat([bags[i] for i in tr]).mean(0); sd = torch.cat([bags[i] for i in tr]).std(0).clamp_min(1e-6)
    nz = lambda i, sub: ((bags[i][torch.from_numpy(rng.choice(len(bags[i]), min(max_patches, len(bags[i])), replace=False))] if sub else bags[i]) - mu) / sd
    m = ABMIL().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    pw = torch.tensor((len(tr) - y[tr].sum()) / max(y[tr].sum(), 1), dtype=torch.float32, device=dev)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw); best, left, state = 1e9, patience, None
    for ep in range(max_epochs):
        m.train()
        for i in rng.permutation(tr):
            opt.zero_grad(); lf(m(nz(i, True).to(dev)), torch.tensor(float(y[i]), device=dev)).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = np.mean([lf(m(nz(i, False).to(dev)), torch.tensor(float(y[i]), device=dev)).item() for i in va])
        if v < best: best, left, state = v, patience, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            left -= 1
            if left <= 0: break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return np.array([torch.sigmoid(m(nz(i, False).to(dev))).item() for i in te])


R = 5; oof = np.zeros((R, len(patients))); aucs = []
for r in range(R):
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(len(y)), y)):
        a, b = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=42 + 100 * r + f)
        oof[r, te] = fit_predict(a, b, te, 42 + 1000 * r + f)
    aucs.append(roc_auc_score(y, oof[r])); print(f"repeat {r}: patient AUC {aucs[-1]:.3f}", flush=True)
mean = oof.mean(0)
res = dict(patient_auc_mean_of_repeats=float(np.mean(aucs)), sd=float(np.std(aucs)), patient_auc_avg_scores=roc_auc_score(y, mean), pr_auc=average_precision_score(y, mean), prevalence=y.mean())
print(res); pd.Series(res).to_csv(OUT / "summary.csv"); pd.DataFrame({"case_id": patients, "label": y, "prob": mean}).to_csv(OUT / "oof_patient_scores.csv", index=False)
