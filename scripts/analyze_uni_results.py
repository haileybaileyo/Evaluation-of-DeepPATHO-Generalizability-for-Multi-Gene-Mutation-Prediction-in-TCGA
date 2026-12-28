"""Full metric table + follow-up analyses for the UNI-frozen + head experiment (20x+5x input, linear / MLP head).

Outputs go to runs/egfr_uni_analysis/. Everything is exploratory: test sets hold only ~9 EGFR+ patients per split.
  1. threshold metrics on A's splits 42-46 (threshold chosen on the VAL slides: Youden J; also fixed 0.5)
  2. operating points on the patient-level 5-fold CV x20 out-of-fold scores (no threshold picked on test data):
     sensitivity @ 90/80% specificity, precision & lift in the top 10/20% of slides (patient-bootstrap CI)
  3. calibration of the (pos_weight-inflated) scores
  4. AUC by EGFR variant class (classic / activating / other-only vs. all negatives)
  5. paired patient-bootstrap AUC difference UNI-MLP minus DeepPATHO-style scratch on the same test sets

    PYTHONPATH=src python scripts/analyze_uni_results.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, matthews_corrcoef,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402

OUT = Path("runs/egfr_uni_analysis"); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float().to(dev)
case = np.array(d["case_id"]); fid = np.array(d["file_id"])
patients, pat_idx = np.unique(case, return_inverse=True)
slides, slide_idx = np.unique(fid, return_inverse=True)
y_pat = np.array([int(d["label"].numpy()[pat_idx == p][0]) for p in range(len(patients))])
y_patch = torch.from_numpy(y_pat[pat_idx]).float().unsqueeze(1).to(dev)
labels = dict(zip(patients, y_pat))
slide_pat = np.zeros(len(slides), int); slide_pat[slide_idx] = pat_idx
slide_y = y_pat[slide_pat]
f2c = pd.read_csv("data/raw/gdc_manifest.csv").set_index("file_id").case_id.to_dict()


def thr_metrics(y, s, t):
    pred = s >= t
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    return dict(thr=t, TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=sens, specificity=spec,
                f1=2 * prec * sens / max(prec + sens, 1e-9), bal_acc=(sens + spec) / 2, accuracy=(tp + tn) / len(y),
                mcc=matthews_corrcoef(y, pred) if 0 < pred.sum() < len(pred) else 0.0)


def youden_thr(y, s):
    fpr, tpr, thr = roc_curve(y, s); return float(thr[np.argmax(tpr - fpr)])


def slide_scores(patch_p, idx):  # mean patch prob per slide
    return pd.DataFrame({"s": slide_idx[idx], "p": patch_p}).groupby("s").p.mean()


# ---------- 1. splits
rows, saved = [], []
for s in (42, 43, 44, 45, 46):
    sp = stratified_case_level_split(list(patients), labels, 0.70, 0.15, s)
    part = np.array([sp[c] for c in case])
    ix = {k: torch.from_numpy(np.where(part == k)[0]).to(dev) for k in ("train", "val", "test")}
    va, te = ix["val"].cpu().numpy(), ix["test"].cpu().numpy()
    for head in ("linear", "mlp"):
        pv, pt = [], []
        for k in range(5):  # same seeds as uni_head_splits / histograms; val+test probs from one fit
            both = torch.cat([ix["val"], ix["test"]])
            p = fit_predict(X, y_patch, ix["train"], ix["val"], both, head, 1000 * s + k, dev)
            pv.append(p[:len(va)]); pt.append(p[len(va):])
        sv, st = slide_scores(np.mean(pv, 0), va), slide_scores(np.mean(pt, 0), te)
        yv, yt = slide_y[sv.index.values], slide_y[st.index.values]
        thr = youden_thr(yv, sv.values)
        pat_t = pd.DataFrame({"p": slide_pat[st.index.values], "s": st.values}).groupby("p").s.mean()
        base = dict(split=s, head=head, n_slides=len(yt), n_pos=int(yt.sum()),
                    slide_auc=roc_auc_score(yt, st.values), slide_pr_auc=average_precision_score(yt, st.values),
                    prevalence=yt.mean(), patient_auc=roc_auc_score(y_pat[pat_t.index.values], pat_t.values),
                    brier=brier_score_loss(yt, st.values))
        rows.append({**base, "op": "val-Youden", **thr_metrics(yt, st.values, thr)})
        rows.append({**base, "op": "fixed-0.5", **thr_metrics(yt, st.values, 0.5)})
        saved.append(pd.DataFrame({"split": s, "head": head, "file_id": slides[st.index.values], "label": yt, "prob": st.values}))
sp_df = pd.DataFrame(rows); sp_df.to_csv(OUT / "splits_full_metrics.csv", index=False)
pd.concat(saved).to_csv(OUT / "splits_slide_scores.csv", index=False)
cols = ["slide_auc", "slide_pr_auc", "patient_auc", "precision", "recall", "specificity", "f1", "bal_acc", "accuracy", "mcc", "brier"]
agg = sp_df.groupby(["head", "op"])[cols].agg(["mean", "std"]).round(3)
agg.to_csv(OUT / "splits_summary_mean_sd.csv")
print("=== 1. A's splits 42-46, slide level, mean (sd) over 5 splits ===")
for (h, o), g in sp_df.groupby(["head", "op"]):
    print(f"{h:6s} {o:10s} " + "  ".join(f"{c}={g[c].mean():.3f}±{g[c].std():.3f}" for c in cols[3:10]))
print("\nper-split (MLP, val-Youden):")
print(sp_df[(sp_df["head"] == "mlp") & (sp_df.op == "val-Youden")][["split", "n_pos", "slide_auc", "patient_auc", "thr", "TP", "FP", "FN", "TN", "precision", "recall", "specificity", "f1"]].round(3).to_string(index=False))

# ---------- 2-4. CV x20 out-of-fold
n_pat, n_slide, R = len(patients), len(slides), 20
oof = {}
for head in ("linear", "mlp"):
    acc = np.zeros(n_slide)
    for r in range(R):
        pp = np.zeros(len(case))
        for f, (tr_p, te_p) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(n_pat), y_pat)):
            tr_in, va_in = train_test_split(tr_p, test_size=0.15, stratify=y_pat[tr_p], random_state=42 + 100 * r + f)
            g = lambda ps: torch.from_numpy(np.where(np.isin(pat_idx, ps))[0]).to(dev)
            te_i = g(te_p)
            pp[te_i.cpu().numpy()] = fit_predict(X, y_patch, g(tr_in), g(va_in), te_i, head, 42 + 1000 * r + f, dev)
        acc += pd.DataFrame({"s": slide_idx, "p": pp}).groupby("s").p.mean().reindex(range(n_slide)).values
    oof[head] = acc / R
pd.DataFrame({"file_id": slides, "label": slide_y, **{f"prob_{h}": v for h, v in oof.items()}}).to_csv(OUT / "cv_oof_slide_scores.csv", index=False)

rng = np.random.default_rng(0)


def op_points(y, s):
    o = np.argsort(-s); out = {}
    fpr, tpr, _ = roc_curve(y, s)
    for sp_ in (0.9, 0.8):
        out[f"sens@{int(sp_ * 100)}%spec"] = float(tpr[fpr <= 1 - sp_].max())
    for q in (0.1, 0.2):
        k = max(int(round(q * len(y))), 1); top = y[o[:k]]
        out[f"precision@top{int(q * 100)}%"] = top.mean(); out[f"lift@top{int(q * 100)}%"] = top.mean() / y.mean()
        out[f"recall@top{int(q * 100)}%"] = top.sum() / y.sum()
    return out


def boot(y, s, unit, n=1000):  # bootstrap over patients
    ups = np.unique(unit); by = {u: np.where(unit == u)[0] for u in ups}; res = []
    for _ in range(n):
        ii = np.concatenate([by[u] for u in rng.choice(ups, len(ups))])
        if 0 < y[ii].sum() < len(ii): res.append(op_points(y[ii], s[ii]))
    return pd.DataFrame(res)


print("\n=== 2. CV x20 out-of-fold operating points (no test-picked threshold), slide level, 95% patient-bootstrap CI ===")
rows2 = []
for head, sc in oof.items():
    pt = op_points(slide_y, sc); bt = boot(slide_y, sc, slide_pat)
    for k, v in pt.items():
        lo, hi = bt[k].quantile([.025, .975]); rows2.append(dict(head=head, metric=k, value=v, ci_lo=lo, ci_hi=hi))
    pa = pd.DataFrame({"p": slide_pat, "s": sc}).groupby("p").s.mean()
    rows2.append(dict(head=head, metric="patient_auc", value=roc_auc_score(y_pat[pa.index.values], pa.values)))
    rows2.append(dict(head=head, metric="slide_auc", value=roc_auc_score(slide_y, sc)))
    rows2.append(dict(head=head, metric="slide_pr_auc", value=average_precision_score(slide_y, sc)))
    rows2.append(dict(head=head, metric="slide_prevalence", value=slide_y.mean()))
t2 = pd.DataFrame(rows2); t2.to_csv(OUT / "cv_operating_points.csv", index=False)
print(t2.round(3).to_string(index=False))

print("\n=== 3. calibration (CV OOF, MLP; scores are inflated by pos_weight so mean score >> prevalence) ===")
sc = oof["mlp"]; q = pd.qcut(sc, 5, labels=False)
cal = pd.DataFrame({"quintile": q, "mean_score": sc, "frac_EGFR+": slide_y}).groupby("quintile").agg(
    n=("mean_score", "size"), mean_score=("mean_score", "mean"), frac_EGFR_pos=("frac_EGFR+", "mean"))
cal.to_csv(OUT / "cv_calibration_quintiles.csv"); print(cal.round(3).to_string())
print(f"mean score {sc.mean():.3f} vs prevalence {slide_y.mean():.3f}; Brier {brier_score_loss(slide_y, sc):.3f} "
      f"(constant-prevalence Brier {brier_score_loss(slide_y, np.full(n_slide, slide_y.mean())):.3f})")

print("\n=== 4. AUC by EGFR variant class (CV OOF, MLP; each class vs ALL negatives, slide level) ===")
det = pd.read_csv("data/raw/egfr_mutation_details.csv")
cat = pd.read_csv("data/raw/egfr_variant_categories.csv").drop_duplicates("proteinChange").set_index("proteinChange").category
det["cat"] = det.proteinChange.map(cat)
cls = det.groupby("patientId").cat.agg(lambda c: "classic" if "classic" in set(c) else ("activating" if "activating" in set(c) else "other-only"))
slide_cls = pd.Series(patients[slide_pat]).map(cls).fillna("negative").values
rows4 = []
for name in ("classic", "activating", "other-only"):
    m = (slide_cls == name) | (slide_cls == "negative"); yy = (slide_cls[m] == name).astype(int)
    ups = slide_pat[m]; bt = []
    for _ in range(1000):
        U = np.unique(ups); by = {u: np.where(ups == u)[0] for u in U}
        ii = np.concatenate([by[u] for u in rng.choice(U, len(U))])
        if 0 < yy[ii].sum() < len(ii): bt.append(roc_auc_score(yy[ii], sc[m][ii]))
    rows4.append(dict(variant_class=name, n_patients=len(set(slide_pat[slide_cls == name])), n_slides=int((slide_cls == name).sum()),
                      slide_auc=roc_auc_score(yy, sc[m]), ci_lo=np.quantile(bt, .025), ci_hi=np.quantile(bt, .975),
                      mean_score=sc[slide_cls == name].mean()))
rows4.append(dict(variant_class="negative", n_patients=len(set(slide_pat[slide_cls == "negative"])), n_slides=int((slide_cls == "negative").sum()),
                  mean_score=sc[slide_cls == "negative"].mean()))
t4 = pd.DataFrame(rows4); t4.to_csv(OUT / "cv_auc_by_variant_class.csv", index=False); print(t4.round(3).to_string(index=False))

print("\n=== 5. paired patient-bootstrap: slide AUC(UNI MLP) - slide AUC(DeepPATHO-style scratch), same test slides ===")
SC = {42: "runs/egfr_stratified/mma_from_scratch_posweight", **{s: f"runs/egfr_cv_scratch/mma/split{s}" for s in (43, 44, 45, 46)}}
mlp = pd.concat(saved); mlp = mlp[mlp["head"] == "mlp"]; rows5 = []
for s in (42, 43, 44, 45, 46):
    a = mlp[mlp.split == s].set_index("file_id"); b = pd.read_csv(Path(SC[s]) / "test_slide_scores.csv").set_index("file_id")
    j = a.join(b.prob.rename("scratch")); j["case"] = j.index.map(f2c)
    obs = roc_auc_score(j.label, j.prob) - roc_auc_score(j.label, j.scratch); U = j.case.unique(); by = {u: j[j.case == u] for u in U}; df_ = []
    for _ in range(1000):
        bb = pd.concat([by[u] for u in rng.choice(U, len(U))])
        if 0 < bb.label.sum() < len(bb): df_.append(roc_auc_score(bb.label, bb.prob) - roc_auc_score(bb.label, bb.scratch))
    rows5.append(dict(split=s, auc_uni=roc_auc_score(j.label, j.prob), auc_scratch=roc_auc_score(j.label, j.scratch), diff=obs,
                      ci_lo=np.quantile(df_, .025), ci_hi=np.quantile(df_, .975)))
t5 = pd.DataFrame(rows5); t5.to_csv(OUT / "paired_uni_vs_scratch.csv", index=False); print(t5.round(3).to_string(index=False))
