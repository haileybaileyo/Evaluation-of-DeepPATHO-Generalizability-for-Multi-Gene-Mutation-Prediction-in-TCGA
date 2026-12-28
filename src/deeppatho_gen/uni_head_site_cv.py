"""Leave-hospital-out vs random cross-validation of small heads on frozen UNI embeddings.

Question (from a reviewer's advice): do the models learn EGFR morphology, or do they use the HOSPITAL
(tissue source site: stain, scanner, tissue handling) as a shortcut? UNI embeddings identify the hospital
with ~78% accuracy (majority class 24%), so the information is there.

Test: run the SAME head, SAME training recipe and SAME number of folds in two ways
  random   stratified 5-fold over patients (what uni_head_cv.py does)
  by-site  5 folds in which every hospital (the 2-character site code in the TCGA case id) is entirely
           in ONE fold, so each held-out patient comes from hospitals never seen in training
If the by-site AUC is clearly below the random-CV AUC, part of the random-CV signal is hospital leakage.
Site-to-fold assignment is randomised per repeat (greedy size balancing with noise).

    python -m deeppatho_gen.uni_head_site_cv --out-dir runs/egfr_uni_site_cv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from .uni_head_cv import INPUTS, fit_predict, safe_auc


def site_folds(sites: np.ndarray, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Assign whole sites to folds, balancing the number of patients per fold (randomised)."""
    uniq, counts = np.unique(sites, return_counts=True)
    order = np.argsort(-(counts * (1 + 0.35 * rng.random(len(uniq)))))
    load = np.zeros(n_folds); fold_of = {}
    for i in order:
        f = int(np.argmin(load + 0.01 * rng.random(n_folds))); fold_of[uniq[i]] = f; load[f] += counts[i]
    return np.array([fold_of[s] for s in sites])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", default="data/processed/uni_embeddings_egfr.pt")
    ap.add_argument("--out-dir", default="runs/egfr_uni_site_cv")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--heads", nargs="+", default=["linear", "mlp"])
    ap.add_argument("--inputs", nargs="+", default=["20x+5x"])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = torch.load(args.embeddings, map_location="cpu", weights_only=False)
    X_all = torch.cat([d["local_emb"], d["global_emb"]], dim=1).float().to(device)
    case = np.array(d["case_id"])
    patients, pat_idx = np.unique(case, return_inverse=True)
    y_patch_np = d["label"].numpy().astype(int)
    y_pat = np.array([y_patch_np[pat_idx == p][0] for p in range(len(patients))])
    site = np.array([p.split("-")[1] for p in patients])
    y_patch = torch.from_numpy(y_pat[pat_idx]).float().unsqueeze(1).to(device)
    n_pat = len(patients)
    print(f"{n_pat} patients, {len(np.unique(site))} hospitals, {int(y_pat.sum())} EGFR+", flush=True)

    def run(inp, head, scheme, rep):
        X = X_all[:, INPUTS[inp]]
        rng = np.random.default_rng(args.seed + rep)
        if scheme == "random":
            folds = np.zeros(n_pat, int)
            for f, (_, te) in enumerate(StratifiedKFold(args.n_folds, shuffle=True, random_state=args.seed + rep).split(np.zeros(n_pat), y_pat)):
                folds[te] = f
        else:
            folds = site_folds(site, args.n_folds, rng)
        score = np.zeros(n_pat); per_fold = []
        for f in range(args.n_folds):
            te_p = np.where(folds == f)[0]; tr_p = np.where(folds != f)[0]
            if y_pat[te_p].sum() == 0 or len(tr_p) == 0:
                continue
            tr_in, va_in = train_test_split(tr_p, test_size=0.15, stratify=y_pat[tr_p], random_state=args.seed + 100 * rep + f)
            idx = lambda ps: torch.from_numpy(np.where(np.isin(pat_idx, ps))[0]).to(device)
            te = idx(te_p)
            p = fit_predict(X, y_patch, idx(tr_in), idx(va_in), te, head, args.seed + 1000 * rep + f, device)
            s = pd.Series(p).groupby(pat_idx[te.cpu().numpy()]).mean()
            score[s.index.values] = s.values
            per_fold.append(safe_auc(y_pat[s.index.values], s.values))
        return safe_auc(y_pat, score), float(np.nanmean(per_fold)), int(np.bincount(folds, minlength=args.n_folds).min())

    rows = []
    for inp in args.inputs:
        for head in args.heads:
            for scheme in ("random", "by-site"):
                res = [run(inp, head, scheme, r) for r in range(args.n_repeats)]
                a = np.array([r[0] for r in res]); fa = np.array([r[1] for r in res])
                rows.append({"input": inp, "head": head, "scheme": scheme, "patient_auc_pooled_mean": float(a.mean()), "sd_over_repeats": float(a.std()),
                             "per_fold_auc_mean": float(fa.mean()), "auc_per_repeat": a.tolist()})
                print(f"{inp} {head:6s} {scheme:8s} | pooled patient AUC {a.mean():.3f} +/- {a.std():.3f} | mean per-fold AUC {fa.mean():.3f}", flush=True)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).drop(columns=["auc_per_repeat"]).to_csv(out / "summary.csv", index=False)
    (out / "results.json").write_text(json.dumps({"config": vars(args), "rows": rows}, indent=2))
    print(f"wrote {out}/summary.csv")


if __name__ == "__main__":
    main()
