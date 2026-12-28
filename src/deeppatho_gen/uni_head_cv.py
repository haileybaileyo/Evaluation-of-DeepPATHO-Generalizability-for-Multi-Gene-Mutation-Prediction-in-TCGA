"""Unified patient-level repeated cross-validation of SMALL HEADS trained from
scratch on FROZEN UNI patch embeddings (arm B of the EGFR plan).

Why this exists: the earlier UNI experiments used different inputs, splits and
metrics (one fixed split with 9 EGFR+ test patients, a 5-seed MLP on that same
split, pooled-feature CV in slide_level/). They cannot be put in one table.
This script runs every variant under ONE protocol so they can be compared:

  data     data/processed/uni_embeddings_egfr.pt  (cached by cache_uni_embeddings.py:
           pooled UNI embeddings of every tumor patch, <=300/slide, 20x and 5x)
  inputs   20x only | 5x only | 20x+5x concatenated        (how much does 5x add?)
  heads    linear | MLP (256-64), random init, trained on patches with the
           patient label copied to every patch (label broadcasting, as in the paper)
  CV       repeated stratified K-fold over PATIENTS (a patient is never in train
           and test); an inner patient-level split of the training fold is used
           for early stopping, so the held-out fold is never used for selection
  metrics  ROC-AUC and PR-AUC at patch, slide and patient level (MEAN and MAX
           aggregation), averaged over repeats, with a patient-level bootstrap 95% CI
  control  one label-permutation run (expected AUC ~0.5)

Usage:
    python -m deeppatho_gen.uni_head_cv --out-dir runs/egfr_uni_head_cv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

INPUTS = {"20x": slice(0, 1024), "5x": slice(1024, 2048), "20x+5x": slice(0, 2048)}
HEADS = ["linear", "mlp"]


def make_head(kind: str, in_dim: int) -> nn.Module:
    if kind == "linear":
        return nn.Linear(in_dim, 1)
    return nn.Sequential(
        nn.Linear(in_dim, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
        nn.Linear(256, 64), nn.ReLU(inplace=True), nn.Dropout(0.3),
        nn.Linear(64, 1),
    )


def fit_predict(X, y_patch, tr_idx, va_idx, te_idx, head_kind, seed, device,
                lr=1e-3, wd=1e-4, batch=2048, max_epochs=40, patience=5):
    """Train one head on tr_idx (early stop on va_idx), return probabilities for te_idx."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu = X[tr_idx].mean(0, keepdim=True)
    sd = X[tr_idx].std(0, keepdim=True).clamp_min(1e-6)
    Xn = lambda idx: (X[idx] - mu) / sd
    x_tr, y_tr = Xn(tr_idx), y_patch[tr_idx]
    x_va, y_va = Xn(va_idx), y_patch[va_idx]

    n_pos = float(y_tr.sum().item())
    pos_weight = torch.tensor((len(y_tr) - n_pos) / max(n_pos, 1.0), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = make_head(head_kind, X.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    best, best_state, left = float("inf"), None, patience
    for _ in range(max_epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(x_tr))).to(device)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(x_tr[b]), y_tr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(x_va), y_va).item()
        if v < best:
            best, left = v, patience
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            left -= 1
            if left <= 0:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(Xn(te_idx))).squeeze(1).cpu().numpy()


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def safe_ap(y, s):
    return float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def boot_ci(y_unit, score_unit, unit_patient, n_patients, n_boot, seed):
    """Patient-level bootstrap: resample PATIENTS, take all their units (slides)."""
    rng = np.random.default_rng(seed)
    by_patient = [[] for _ in range(n_patients)]
    for u, p in enumerate(unit_patient):
        by_patient[p].append(u)
    aucs = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_patients, n_patients)
        idx = np.concatenate([by_patient[p] for p in pick if by_patient[p]])
        if len(np.unique(y_unit[idx])) == 2:
            aucs.append(roc_auc_score(y_unit[idx], score_unit[idx]))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", default="data/processed/uni_embeddings_egfr.pt")
    ap.add_argument("--out-dir", default="runs/egfr_uni_head_cv")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inputs", nargs="+", default=list(INPUTS))
    ap.add_argument("--heads", nargs="+", default=HEADS)
    ap.add_argument("--perm-repeats", type=int, default=1, help="label-permutation control repeats (0 = skip)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    d = torch.load(args.embeddings, map_location="cpu", weights_only=False)
    X_all = torch.cat([d["local_emb"], d["global_emb"]], dim=1).float().to(device)
    case = np.array(d["case_id"]); fid = np.array(d["file_id"])
    patients, pat_idx = np.unique(case, return_inverse=True)
    slides, slide_idx = np.unique(fid, return_inverse=True)
    n_pat, n_slide = len(patients), len(slides)

    y_patch_np = d["label"].numpy().astype(int)
    y_pat = np.zeros(n_pat, int)
    for p in range(n_pat):
        v = np.unique(y_patch_np[pat_idx == p])
        assert len(v) == 1, f"patient {patients[p]} has conflicting patch labels"
        y_pat[p] = v[0]
    slide_pat = np.zeros(n_slide, int)
    slide_pat[slide_idx] = pat_idx
    print(f"{n_pat} patients ({int(y_pat.sum())} EGFR+), {n_slide} slides, {len(case)} patches", flush=True)

    def run_variant(inp, head, y_pat_use, repeats, tag):
        X = X_all[:, INPUTS[inp]]
        y_patch = torch.from_numpy(y_pat_use[pat_idx]).float().unsqueeze(1).to(device)
        oof = {k: [] for k in ["patch", "slide_mean", "slide_max", "pat_mean", "pat_max"]}
        for r in range(repeats):
            skf = StratifiedKFold(args.n_splits, shuffle=True, random_state=args.seed + r)
            patch_p = np.zeros(len(case))
            for f, (tr_p, te_p) in enumerate(skf.split(np.zeros(n_pat), y_pat_use)):
                tr_in, va_in = train_test_split(tr_p, test_size=0.15, stratify=y_pat_use[tr_p],
                                                random_state=args.seed + 100 * r + f)
                idx = lambda ps: torch.from_numpy(np.where(np.isin(pat_idx, ps))[0]).to(device)
                te_idx = idx(te_p)
                patch_p[te_idx.cpu().numpy()] = fit_predict(X, y_patch, idx(tr_in), idx(va_in), te_idx,
                                                            head, args.seed + 1000 * r + f, device)
            df = pd.DataFrame({"s": slide_idx, "p": pat_idx, "prob": patch_p})
            sl = df.groupby("s")["prob"].agg(["mean", "max"]).reindex(range(n_slide))
            pa = df.groupby("p")["prob"].agg(["mean", "max"]).reindex(range(n_pat))
            oof["patch"].append(patch_p)
            oof["slide_mean"].append(sl["mean"].values); oof["slide_max"].append(sl["max"].values)
            oof["pat_mean"].append(pa["mean"].values); oof["pat_max"].append(pa["max"].values)
        res = {}
        units = {"slide_mean": (y_pat_use[slide_pat], slide_pat), "slide_max": (y_pat_use[slide_pat], slide_pat),
                 "pat_mean": (y_pat_use, np.arange(n_pat)), "pat_max": (y_pat_use, np.arange(n_pat)),
                 "patch": (y_pat_use[pat_idx], pat_idx)}
        for k, (yy, up) in units.items():
            aucs = [safe_auc(yy, s) for s in oof[k]]
            aps = [safe_ap(yy, s) for s in oof[k]]
            res[k] = {"auc_mean": float(np.mean(aucs)), "auc_sd_over_repeats": float(np.std(aucs)),
                      "pr_auc_mean": float(np.mean(aps)), "pr_auc_chance": float(yy.mean()),
                      "auc_per_repeat": aucs}
            if k != "patch":  # patch-level bootstrap over 158k rows is slow; patch AUC is reported without CI
                res[k]["auc_ci95_bootstrap_over_patients"] = boot_ci(yy, np.mean(oof[k], 0), up, n_pat, args.n_boot, 0)
        return res

    results = {"config": vars(args), "n_patients": n_pat, "n_positive": int(y_pat.sum()),
               "n_slides": n_slide, "n_patches": int(len(case)), "variants": {}, "permutation_control": {}}
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for inp in args.inputs:
        for head in args.heads:
            r = run_variant(inp, head, y_pat, args.n_repeats, f"{inp}/{head}")
            results["variants"][f"{inp} | {head}"] = r
            s = r["slide_mean"]; pm = r["pat_mean"]; px = r["pat_max"]
            print(f"{inp:7s} {head:6s} | slide-MEAN AUC {s['auc_mean']:.3f} {s['auc_ci95_bootstrap_over_patients']} "
                  f"PR {s['pr_auc_mean']:.3f} (chance {s['pr_auc_chance']:.3f}) | patient-MEAN {pm['auc_mean']:.3f} "
                  f"| patient-MAX {px['auc_mean']:.3f} | patch {r['patch']['auc_mean']:.3f} | {time.time() - t0:.0f}s", flush=True)
            (out / "results.json").write_text(json.dumps(results, indent=2))

    if args.perm_repeats > 0:
        yp = np.random.default_rng(args.seed + 999).permutation(y_pat)
        r = run_variant("20x+5x", "linear", yp, args.perm_repeats, "perm")
        results["permutation_control"] = {"20x+5x | linear (labels permuted)": r}
        print(f"permuted-label control (20x+5x linear): slide-MEAN AUC {r['slide_mean']['auc_mean']:.3f} (expect ~0.5)", flush=True)

    rows = []
    for name, r in results["variants"].items():
        for k, label in [("slide_mean", "slide MEAN"), ("slide_max", "slide MAX"), ("pat_mean", "patient MEAN"),
                         ("pat_max", "patient MAX"), ("patch", "patch")]:
            lo, hi = r[k].get("auc_ci95_bootstrap_over_patients", [float("nan")] * 2)
            rows.append({"variant": name, "level": label, "auc": r[k]["auc_mean"], "ci_lo": lo, "ci_hi": hi,
                         "auc_sd_over_repeats": r[k]["auc_sd_over_repeats"], "pr_auc": r[k]["pr_auc_mean"],
                         "pr_auc_chance": r[k]["pr_auc_chance"]})
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out / 'results.json'} and summary.csv  (total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
