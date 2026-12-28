"""Sanity check of the survival labels: is there image signal for overall survival?

Patient-level features = mean of that patient's frozen UNI patch embeddings (20x+5x, 2048-d),
reduced by PCA fitted on the TRAIN patients only, then a ridge-penalised Cox proportional-hazards
model (lifelines). Penaliser is chosen on the validation patients; the reported number is the
concordance index (C-index; 0.5 = chance) on the test patients, for each of the five splits.
A clinical reference (age + stage) is reported next to it, because survival models often learn
stage/age rather than morphology.

    python -m deeppatho_gen.survival_uni_cox
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SPLIT_SEEDS = [42, 43, 44, 45, 46]


def stage_num(s):
    s = str(s).upper()
    for k, v in (("IV", 4), ("III", 3), ("II", 2), ("I", 1)):
        if f"STAGE {k}" in s:
            return v
    return np.nan


def fit_eval(Xtr, ttr, etr, Xva, tva, eva, Xte, tte, ete, penalizers=(0.01, 0.1, 1.0, 10.0)):
    best = None
    for pen in penalizers:
        d = pd.DataFrame(Xtr, columns=[f"f{i}" for i in range(Xtr.shape[1])]); d["t"], d["e"] = ttr, etr
        try:
            m = CoxPHFitter(penalizer=pen, l1_ratio=0.0).fit(d, "t", "e")
        except Exception:
            continue
        dv = pd.DataFrame(Xva, columns=d.columns[:-2])
        cv = concordance_index(tva, -m.predict_partial_hazard(dv).values, eva)
        if best is None or cv > best[0]:
            best = (cv, pen, m)
    cv, pen, m = best
    dt = pd.DataFrame(Xte, columns=[f"f{i}" for i in range(Xte.shape[1])])
    return concordance_index(tte, -m.predict_partial_hazard(dt).values, ete), cv, pen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", default="data/processed/uni_embeddings_egfr.pt")
    ap.add_argument("--survival", default="data/processed/survival_labels.csv")
    ap.add_argument("--n-pca", type=int, default=32)
    ap.add_argument("--out", default="runs/survival_uni_cox/summary.csv")
    args = ap.parse_args()

    d = torch.load(args.embeddings, map_location="cpu", weights_only=False)
    X = torch.cat([d["local_emb"], d["global_emb"]], 1).numpy()
    case = np.array(d["case_id"])
    surv = pd.read_csv(args.survival).set_index("case_id")
    surv = surv[surv.has_survival == 1]
    pats = [c for c in surv.index if c in set(case)]
    feat = pd.DataFrame({c: X[case == c].mean(0) for c in pats}).T  # patient mean embedding
    surv = surv.loc[pats]
    surv["stage_n"] = surv.stage.map(stage_num)
    print(f"{len(pats)} patients with survival + embeddings; {int(surv.os_event.sum())} deaths", flush=True)

    rows = []
    for s in SPLIT_SEEDS:
        sp = surv[f"split_{s}"]
        idx = {k: np.where(sp.values == k)[0] for k in ("train", "val", "test")}
        t, e = surv.os_months.values, surv.os_event.values.astype(int)
        sc = StandardScaler().fit(feat.values[idx["train"]]); Z = sc.transform(feat.values)
        pca = PCA(args.n_pca, random_state=0).fit(Z[idx["train"]]); P = pca.transform(Z)
        P = P / P[idx["train"]].std(0)
        c_img, c_val, pen = fit_eval(P[idx["train"]], t[idx["train"]], e[idx["train"]], P[idx["val"]], t[idx["val"]], e[idx["val"]],
                                     P[idx["test"]], t[idx["test"]], e[idx["test"]])
        # clinical reference: age + stage (patients with both)
        cl = surv[["age", "stage_n"]].copy(); ok = cl.notna().all(axis=1).values
        cl = cl.fillna(cl.median())
        cc = (cl - cl.iloc[idx["train"]].mean()) / cl.iloc[idx["train"]].std()
        c_cli, _, _ = fit_eval(cc.values[idx["train"]], t[idx["train"]], e[idx["train"]], cc.values[idx["val"]], t[idx["val"]], e[idx["val"]],
                               cc.values[idx["test"]], t[idx["test"]], e[idx["test"]])
        rows.append({"split": s, "n_test": len(idx["test"]), "deaths_test": int(e[idx["test"]].sum()),
                     "c_index_uni_image": c_img, "c_index_age_stage": c_cli, "penalizer": pen})
        print(f"split {s}: test {len(idx['test'])} pts / {int(e[idx['test']].sum())} deaths | C-index UNI image {c_img:.3f} | age+stage {c_cli:.3f} (pen {pen})", flush=True)

    df = pd.DataFrame(rows)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
    print("\nmean C-index over splits: UNI image %.3f | age+stage %.3f   (0.5 = chance)" % (df.c_index_uni_image.mean(), df.c_index_age_stage.mean()))


if __name__ == "__main__":
    main()
