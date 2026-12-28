"""UNI-frozen + MLP head (20x+5x), patient-level 5-fold CV x10, for every gene in mutation_labels.csv with >=25 positive patients
(same 471 patients / cached embeddings as the EGFR runs). Exploratory: does the 'frozen UNI + small head' recipe work for other genes?

    PYTHONPATH=src python scripts/uni_other_genes.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
sys.path.insert(0, "src")
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402

OUT = Path("runs/uni_other_genes"); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float().to(dev)
case = np.array(d["case_id"]); patients, pat_idx = np.unique(case, return_inverse=True)
slide_idx = np.unique(np.array(d["file_id"]), return_inverse=True)[1]; ns = slide_idx.max() + 1
sp = np.zeros(ns, int); sp[slide_idx] = pat_idx
lab = pd.read_csv("data/raw/mutation_labels.csv"); genes = [c for c in lab.columns if c not in ("case_id", "sample_id")]
lab = lab.groupby("case_id")[genes].max()
rows = []
for g in genes:
    y = np.array([int(lab[g].get(c, 0)) for c in patients])
    if y.sum() < 25: continue
    yp = torch.from_numpy(y[pat_idx]).float().unsqueeze(1).to(dev); acc = np.zeros(ns); R = 10
    for r in range(R):
        pp = np.zeros(len(case))
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(len(y)), y)):
            a, b = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=42 + 100 * r + f)
            ix = lambda ps: torch.from_numpy(np.where(np.isin(pat_idx, ps))[0]).to(dev); t = ix(te)
            pp[t.cpu().numpy()] = fit_predict(X, yp, ix(a), ix(b), t, "mlp", 42 + 1000 * r + f, dev)
        acc += pd.DataFrame({"s": slide_idx, "p": pp}).groupby("s").p.mean().reindex(range(ns)).values
    acc /= R; ys = y[sp]
    pa = pd.DataFrame({"p": sp, "s": acc}).groupby("p").s.mean()
    rows.append(dict(gene=g, n_pos_patients=int(y.sum()), prevalence=y.mean(), slide_auc=roc_auc_score(ys, acc), slide_pr=average_precision_score(ys, acc),
                     patient_auc=roc_auc_score(y[pa.index.values], pa.values)))
    print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
