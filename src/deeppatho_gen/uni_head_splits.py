"""Arm B on EXACTLY the same patient splits as arm A (from-scratch CNNs).

uni_head_cv.py evaluates small heads on frozen UNI embeddings with repeated
patient-level K-fold. Arm A (runs/egfr_cv_scratch) used 5 fixed 70/15/15 patient
splits (stratified_case_level_split, seeds 42-46). This script trains the same
small heads on those same splits, so A and B can be compared on the SAME test
patients (a paired comparison):

  - train patients -> fit the head; val patients -> early stopping (as in A);
    test patients -> reported
  - several random initialisations per split (the head is tiny, so this is cheap)
  - metrics at patch / slide (MEAN, MAX) / patient level; slide MEAN is the number
    that arm A reports

Usage:
    python -m deeppatho_gen.uni_head_splits --out-dir runs/egfr_uni_head_splits
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import stratified_case_level_split
from .uni_head_cv import HEADS, INPUTS, fit_predict, safe_ap, safe_auc

SPLIT_SEEDS = [42, 43, 44, 45, 46]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", default="data/processed/uni_embeddings_egfr.pt")
    ap.add_argument("--out-dir", default="runs/egfr_uni_head_splits")
    ap.add_argument("--split-seeds", type=int, nargs="+", default=SPLIT_SEEDS)
    ap.add_argument("--n-init", type=int, default=5, help="random initialisations per split and variant")
    ap.add_argument("--scratch-summary", default="runs/egfr_cv_scratch/summary.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = torch.load(args.embeddings, map_location="cpu", weights_only=False)
    X_all = torch.cat([d["local_emb"], d["global_emb"]], dim=1).float().to(device)
    case = np.array(d["case_id"]); fid = np.array(d["file_id"])
    patients, pat_idx = np.unique(case, return_inverse=True)
    slides, slide_idx = np.unique(fid, return_inverse=True)
    y_patch_np = d["label"].numpy().astype(int)
    y_pat = np.array([y_patch_np[pat_idx == p][0] for p in range(len(patients))])
    case_labels = {c: int(y) for c, y in zip(patients, y_pat)}
    y_patch = torch.from_numpy(y_pat[pat_idx]).float().unsqueeze(1).to(device)
    print(f"{len(patients)} patients ({int(y_pat.sum())} EGFR+), {len(slides)} slides, {len(case)} patches", flush=True)

    rows, results = [], {"config": vars(args), "runs": []}
    for s in args.split_seeds:
        sp = stratified_case_level_split(list(patients), case_labels, 0.70, 0.15, s)
        part = np.array([sp[c] for c in case])  # split name per patch
        idx = {k: torch.from_numpy(np.where(part == k)[0]).to(device) for k in ("train", "val", "test")}
        te_np = idx["test"].cpu().numpy()
        te_pat = pat_idx[te_np]; te_slide = slide_idx[te_np]
        y_te = y_pat[te_pat]
        for inp in INPUTS:
            X = X_all[:, INPUTS[inp]]
            for head in HEADS:
                per_init = []
                for k in range(args.n_init):
                    p = fit_predict(X, y_patch, idx["train"], idx["val"], idx["test"], head, 1000 * s + k, device)
                    df = pd.DataFrame({"s": te_slide, "p": te_pat, "prob": p})
                    sl = df.groupby("s")["prob"].agg(["mean", "max"])
                    pa = df.groupby("p")["prob"].agg(["mean", "max"])
                    y_sl = y_pat[np.array([df.loc[df.s == i, "p"].iloc[0] for i in sl.index])]
                    per_init.append({
                        "slide_mean_auc": safe_auc(y_sl, sl["mean"].values), "slide_max_auc": safe_auc(y_sl, sl["max"].values),
                        "slide_mean_pr": safe_ap(y_sl, sl["mean"].values),
                        "patient_mean_auc": safe_auc(y_pat[pa.index.values], pa["mean"].values),
                        "patch_auc": safe_auc(y_te, p), "n_pos_slides": int(y_sl.sum()), "n_slides": int(len(y_sl)),
                    })
                m = {k: float(np.mean([r[k] for r in per_init])) for k in per_init[0]}
                sd = float(np.std([r["slide_mean_auc"] for r in per_init]))
                rows.append({"split": s, "input": inp, "head": head, **m, "slide_mean_auc_sd_over_inits": sd})
                print(f"split {s} | {inp:7s} {head:6s} | slide-MEAN AUC {m['slide_mean_auc']:.3f} (sd over inits {sd:.3f}) "
                      f"| slide-MAX {m['slide_max_auc']:.3f} | patient-MEAN {m['patient_mean_auc']:.3f} | patch {m['patch_auc']:.3f}", flush=True)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)

    # paired table against the from-scratch arm (same split = same test patients)
    sc = pd.read_csv(args.scratch_summary)
    piv = sc.pivot(index="split", columns="model", values="slide_auc")
    best = df[(df.input == "20x+5x") & (df["head"] == "mlp")].set_index("split")["slide_mean_auc"]
    lin = df[(df.input == "20x+5x") & (df["head"] == "linear")].set_index("split")["slide_mean_auc"]
    tab = pd.DataFrame({"inception_scratch": piv["inception"], "deeppatho_style_scratch": piv["mma"],
                        "uni_20x+5x_linear": lin, "uni_20x+5x_mlp": best})
    tab["uni_mlp_minus_deeppatho"] = tab["uni_20x+5x_mlp"] - tab["deeppatho_style_scratch"]
    tab.to_csv(out / "paired_vs_scratch.csv")
    print("\n=== slide-level AUC on the same splits (same test patients) ===")
    print(tab.round(3).to_string())
    print("\nmean over splits:\n" + tab.mean().round(3).to_string())
    print("\nUNI(20x+5x, MLP) higher than DeepPATHO-style scratch in %d/%d splits" % ((tab["uni_mlp_minus_deeppatho"] > 0).sum(), len(tab)))
    (out / "results.json").write_text(json.dumps({"config": vars(args), "rows": rows}, indent=2))
    print(f"\nWrote {out}/summary.csv, paired_vs_scratch.csv, results.json")


if __name__ == "__main__":
    main()
