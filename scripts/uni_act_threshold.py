"""Precision/recall of UNI + MLP trained on the ORIGINAL label (any EGFR variant) vs. the ACTIVATING-ONLY label (classic+activating = 1,
other-only patients = 0), patient-level 5-fold CV x20 with nested validation-fitted thresholds. Evaluation set for both: all patients except
the other-only ones, positives = classic/activating (so the two training labels are scored on identical slides).
    PYTHONPATH=src python scripts/uni_act_threshold.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
sys.path.insert(0, "src")
from deeppatho_gen.metrics import find_best_threshold, find_threshold_recall_first  # noqa: E402
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402

OUT = Path("runs/egfr_uni_act_threshold"); OUT.mkdir(parents=True, exist_ok=True); dev = torch.device("cuda")
d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float().to(dev)
case = np.array(d["case_id"]); patients, pat_idx = np.unique(case, return_inverse=True)
slide_idx = np.unique(np.array(d["file_id"]), return_inverse=True)[1]; ns = slide_idx.max() + 1
y_any = np.array([int(d["label"].numpy()[pat_idx == p][0]) for p in range(len(patients))])
act = pd.read_csv("data/raw/egfr_variants/act_all.csv").set_index("case_id").EGFR
y_act = np.array([int(act.get(c, 0)) for c in patients]); other = (y_any == 1) & (y_act == 0)
slide_pat = np.zeros(ns, int); slide_pat[slide_idx] = pat_idx
keep = ~other[slide_pat]; ys = y_act[slide_pat]
slide_mean = lambda p, idx: pd.DataFrame({"s": slide_idx[idx], "p": p}).groupby("s").p.mean()
RULES = {"F1 최대": lambda y, s: find_best_threshold(y, s), "재현율 ≥ 0.7 목표": lambda y, s: find_threshold_recall_first(y, s, "recall0.7"),
         "재현율 ≥ 0.8 목표": lambda y, s: find_threshold_recall_first(y, s, "recall0.8")}
rows = []
for name, ytr in (("기존 라벨 (변이 하나라도 있으면 양성)", y_any), ("activating만 양성 (other-only는 음성)", y_act)):
    yp = torch.from_numpy(ytr[pat_idx]).float().unsqueeze(1).to(dev); ytr_s = ytr[slide_pat]
    store = {r: [] for r in RULES}; aucs = []
    for r in range(20):
        pred = {k: np.zeros(ns, int) for k in RULES}; sc = np.zeros(ns)
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(len(y_any)), y_any)):
            a, b = train_test_split(tr, test_size=0.15, stratify=ytr[tr], random_state=42 + 100 * r + f)
            g = lambda ps: torch.from_numpy(np.where(np.isin(pat_idx, ps))[0]).to(dev); ib, it = g(b), g(te)
            p = fit_predict(X, yp, g(a), ib, torch.cat([ib, it]), "mlp", 42 + 1000 * r + f, dev)
            sv, st = slide_mean(p[:len(ib)], ib.cpu().numpy()), slide_mean(p[len(ib):], it.cpu().numpy())
            sc[st.index.values] = st.values
            for k, fn in RULES.items():
                pred[k][st.index.values] = (st.values >= fn(ytr_s[sv.index.values], sv.values)).astype(int)
        aucs.append((roc_auc_score(ys[keep], sc[keep]), average_precision_score(ys[keep], sc[keep])))
        for k in RULES:
            pr, y = pred[k][keep], ys[keep]; tp = ((pr == 1) & (y == 1)).sum()
            store[k].append(dict(precision=tp / max(pr.sum(), 1), recall=tp / y.sum(), flagged=pr.mean()))
    for k in RULES:
        g = pd.DataFrame(store[k]); rows.append(dict(train_label=name, rule=k, **g.mean().to_dict(), **{c + "_sd": g[c].std() for c in g}))
    rows.append(dict(train_label=name, rule="AUC/PR-AUC", auc=np.mean([a for a, _ in aucs]), pr_auc=np.mean([p for _, p in aucs])))
df = pd.DataFrame(rows); df.to_csv(OUT / "summary.csv", index=False); print(df.round(3).to_string())
print("eval set: %d slides, %d positives (prevalence %.3f)" % (keep.sum(), ys[keep].sum(), ys[keep].mean()))
