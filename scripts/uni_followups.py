"""Two CPU-cheap follow-ups on the UNI-frozen + MLP head (20x+5x), patient-level stratified 5-fold CV.

 A) label definition: train on {any EGFR variant | activating-only (other-only patients labelled negative) | activating-only
    with the other-only patients dropped from training}. All three are scored on the SAME patients (other-only patients
    removed, positives = classic/activating), so the AUCs are comparable. Also reported: AUC on the original `any` labels.
 B) learning curve: AUC vs. fraction of training patients used (any labels).
Exploratory; the variant classes are the analyst's, not expert-reviewed.

    PYTHONPATH=src python scripts/uni_followups.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, "src")
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402

OUT = Path("runs/egfr_uni_followups"); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float().to(dev)
case = np.array(d["case_id"])
patients, pat_idx = np.unique(case, return_inverse=True)
slide_idx = np.unique(np.array(d["file_id"]), return_inverse=True)[1]; n_slide = slide_idx.max() + 1
y_any = np.array([int(d["label"].numpy()[pat_idx == p][0]) for p in range(len(patients))])
act = pd.read_csv("data/raw/egfr_variants/act_all.csv").set_index("case_id").EGFR
y_act = np.array([int(act.get(c, 0)) for c in patients])
other = (y_any == 1) & (y_act == 0)
print(f"{len(patients)} patients: any+ {y_any.sum()}, activating+ {y_act.sum()}, other-only {other.sum()}", flush=True)
slide_pat = np.zeros(n_slide, int); slide_pat[slide_idx] = pat_idx
ix = lambda ps: torch.from_numpy(np.where(np.isin(pat_idx, ps))[0]).to(dev)


def oof_scores(y_train_pat, drop_train, R, frac=1.0, seed=42):
    """mean-over-repeats out-of-fold slide scores; folds stratified on y_any (identical across label variants)."""
    acc = np.zeros(n_slide); yt = torch.from_numpy(y_train_pat[pat_idx]).float().unsqueeze(1).to(dev)
    for r in range(R):
        pp = np.zeros(len(case)); rng = np.random.default_rng(seed + r)
        for f, (tr_p, te_p) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed + r).split(np.zeros(len(patients)), y_any)):
            tr_p = tr_p[~drop_train[tr_p]]
            tr_in, va_in = train_test_split(tr_p, test_size=0.15, stratify=y_train_pat[tr_p], random_state=seed + 100 * r + f)
            if frac < 1.0:
                tr_in = train_test_split(tr_in, train_size=frac, stratify=y_train_pat[tr_in], random_state=seed + 7 * r + f)[0]
            te = ix(te_p)
            pp[te.cpu().numpy()] = fit_predict(X, yt, ix(tr_in), ix(va_in), te, "mlp", seed + 1000 * r + f, dev)
        acc += pd.DataFrame({"s": slide_idx, "p": pp}).groupby("s").p.mean().reindex(range(n_slide)).values
    return acc / R


def evaluate(sc):
    keep_s = ~other[slide_pat]
    pat = pd.DataFrame({"p": slide_pat, "s": sc}).groupby("p").s.mean()
    pk = ~other[pat.index.values]
    return dict(slide_auc_clean=roc_auc_score(y_act[slide_pat][keep_s], sc[keep_s]),
                slide_pr_clean=average_precision_score(y_act[slide_pat][keep_s], sc[keep_s]),
                patient_auc_clean=roc_auc_score(y_act[pat.index.values][pk], pat.values[pk]),
                slide_auc_anylabels=roc_auc_score(y_any[slide_pat], sc),
                patient_auc_anylabels=roc_auc_score(y_any[pat.index.values], pat.values))


# ---- A) label definition
rows = []
for name, ytr, drop in (("any (train on all EGFR variants)", y_any, np.zeros(len(patients), bool)),
                        ("activating (other-only -> negative)", y_act, np.zeros(len(patients), bool)),
                        ("activating (other-only dropped)", y_act, other)):
    sc = oof_scores(ytr, drop, R=20)
    rows.append({"train_labels": name, **evaluate(sc)}); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "label_definition.csv", index=False)
# permutation control for the clean evaluation
rng = np.random.default_rng(1); yperm = y_any.copy(); yperm[~other] = rng.permutation(yperm[~other])
# ---- B) learning curve
rows = []
for frac in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
    sc = oof_scores(y_any, np.zeros(len(patients), bool), R=10, frac=frac)
    n_tr = int(round(frac * 0.85 * 0.8 * len(patients)))
    rows.append({"train_fraction": frac, "approx_train_patients": n_tr, "approx_train_positives": int(round(n_tr * y_any.mean())), **evaluate(sc)})
    print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(OUT / "learning_curve.csv", index=False)
print("done")
