"""Per-gene precision/recall/F1 for a finished Stage A run, with the threshold fit on VALIDATION slides.

train_multilabel.py stored the validation-threshold protocol for EGFR only. This script re-predicts the
validation tiles with the saved best_ema.pt (same split, same tiles, same slide aggregation = mean tile
probability), fits one F1-max threshold per gene on the validation slides (metrics.find_best_threshold),
and applies it to the stored TEST slide probabilities (test_slide_mean_probs.csv). Also reports 0.5.

Usage:
    python -m deeppatho_gen.deeppath_style.val_threshold_report --config configs/deeppath_style/stageA_dx.yaml
Writes <output_dir>/val_threshold_report.json and .csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ..metrics import binary_metrics, find_best_threshold
from ..slide_level.fixed_split_logreg import get_fixed_split
from .train_multilabel import GENES, build_model, predict_tiles, slide_table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    out, root = Path(cfg["output_dir"]), Path(cfg["tiles_dir"])
    device = torch.device("cuda")

    tiles = pd.read_csv(root / cfg["tile_index"])
    lab10 = pd.read_csv(cfg["labels_10gene"]).groupby("case_id")[GENES].max()
    tiles = tiles[tiles.case_id.isin(lab10.index)].reset_index(drop=True)
    split, _ = get_fixed_split(cfg["split_coords"], cfg["split_labels"], "EGFR",
                               cfg["train_frac"], cfg["val_frac"], cfg["split_seed"])
    tiles = tiles[tiles.case_id.isin(split)].reset_index(drop=True)
    tiles["split"] = tiles.case_id.map(split)
    val = tiles[tiles.split == "val"]
    Yv = lab10.loc[val.case_id, GENES].values.astype(np.float32)

    model = build_model(len(GENES), cfg["bn_momentum"]).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(out / "best_ema.pt", map_location=device))
    pv = predict_tiles(model, val, root, Yv, device, cfg["image_size"], cfg["num_workers"])
    mv, _, lv, _ = slide_table(val, pv, Yv)

    te = pd.read_csv(out / "test_slide_mean_probs.csv")
    rows = []
    for g in GENES:
        yv, sv = lv[f"y_{g}"].values.astype(int), mv[g].values
        yt, st = te[f"y_{g}"].values.astype(int), te[g].values
        thr = find_best_threshold(yv, sv)
        for name, t in [("val_threshold", thr), ("0.5", 0.5)]:
            m = binary_metrics(yt, st, t)
            (tn, fp), (fn, tp) = m["confusion_matrix"]
            rows.append(dict(gene=g, protocol=name, threshold=t, n_pos_test=int(yt.sum()), n_test=len(yt),
                             precision=m["precision"], recall=m["recall"], f1=m["f1"], roc_auc=m["roc_auc"],
                             pr_auc=m["pr_auc"], pred_pos_ratio=(tp + fp) / len(yt), tn=tn, fp=fp, fn=fn, tp=tp))
    df = pd.DataFrame(rows)
    df.to_csv(out / "val_threshold_report.csv", index=False)
    (out / "val_threshold_report.json").write_text(json.dumps(rows, indent=2))
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
