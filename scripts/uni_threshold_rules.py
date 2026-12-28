"""Same as uni_threshold_eval.py but with RECALL-FIRST rules (recall>=0.8 / recall>=0.7 / F2), threshold always fitted on validation data only.
(original docstring below)

Rule (same as the from-scratch runs in this repo): threshold = the validation-slide score that maximises F1
(deeppatho_gen.metrics.find_best_threshold), then applied unchanged to the test slides.
  A) A's splits 42-46: val = the split's val patients; test = its test patients (slide level, mean patch prob.), linear and MLP heads.
  B) patient-level 5-fold CV x20 (nested): per fold the threshold is fitted on the inner-val slides (15% of the training patients),
     applied to the held-out fold; precision/recall/F1 are computed on the pooled out-of-fold slides of each repeat -> mean +- sd over repeats.
Also reports the trivial "flag every slide" baseline (precision = prevalence, recall = 1) so F1 can be judged against it.

    PYTHONPATH=src python scripts/uni_threshold_eval.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.metrics import find_best_threshold, find_threshold_recall_first  # noqa: E402
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402

OUT = Path("runs/egfr_uni_threshold_rules"); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
d = torch.load("data/processed/uni_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = torch.cat([d["local_emb"], d["global_emb"]], 1).float().to(dev)
case = np.array(d["case_id"]); patients, pat_idx = np.unique(case, return_inverse=True)
slide_idx = np.unique(np.array(d["file_id"]), return_inverse=True)[1]; ns = slide_idx.max() + 1
y_pat = np.array([int(d["label"].numpy()[pat_idx == p][0]) for p in range(len(patients))])
yp = torch.from_numpy(y_pat[pat_idx]).float().unsqueeze(1).to(dev); labels = dict(zip(patients, y_pat))
slide_pat = np.zeros(ns, int); slide_pat[slide_idx] = pat_idx; slide_y = y_pat[slide_pat]
slide_mean = lambda p, idx: pd.DataFrame({"s": slide_idx[idx], "p": p}).groupby("s").p.mean()


def prf(y, s, t):
    pred = (s >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(thr=t, precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), specificity=tn / max(tn + fp, 1), flagged_frac=pred.mean(), TP=tp, FP=fp, FN=fn, TN=tn)


RULES = ("recall0.8", "recall0.7", "f2")
rows = []
for s in (42, 43, 44, 45, 46):
    sp = stratified_case_level_split(list(patients), labels, 0.70, 0.15, s); part = np.array([sp[c] for c in case])
    ix = {k: torch.from_numpy(np.where(part == k)[0]).to(dev) for k in ("train", "val", "test")}
    va, te = ix["val"].cpu().numpy(), ix["test"].cpu().numpy()
    for head in ("linear", "mlp"):
        pv, pt = [], []
        for k in range(5):
            p = fit_predict(X, yp, ix["train"], ix["val"], torch.cat([ix["val"], ix["test"]]), head, 1000 * s + k, dev)
            pv.append(p[:len(va)]); pt.append(p[len(va):])
        sv, st = slide_mean(np.mean(pv, 0), va), slide_mean(np.mean(pt, 0), te)
        yv, yt = slide_y[sv.index.values], slide_y[st.index.values]
        for rule in RULES:
            thr = find_threshold_recall_first(yv, sv.values, rule)
            rows.append(dict(rule=rule, split=s, head=head, n_pos=int(yt.sum()), n=len(yt), prevalence=yt.mean(), **prf(yt, st.values, thr)))
A = pd.DataFrame(rows); A.to_csv(OUT / "splits_rules.csv", index=False)
cols = ["thr", "precision", "recall", "f1", "specificity", "flagged_frac"]
print("=== A) splits 42-46, slide level; threshold fitted on VAL by rule; mean(sd) over 5 splits ===")
for (rule, h), g in A.groupby(["rule", "head"]):
    print(f"{rule:9s} {h:6s}", "  ".join(f"{c}={g[c].mean():.3f}({g[c].std():.3f})" for c in cols))
print("\nMLP, rule recall0.8, per split:")
print(A[(A["head"] == "mlp") & (A.rule == "recall0.8")][["split", "n_pos", "thr", "TP", "FP", "FN", "TN", "precision", "recall"]].round(3).to_string(index=False))
print("flag-everything baseline: precision=%.3f recall=1" % A.prevalence.mean())

R = 20; res = {}
for h in ("linear", "mlp"):
    store = {rule: [] for rule in RULES}
    for r in range(R):
        pred = {rule: np.zeros(ns, int) for rule in RULES}; thrs = {rule: [] for rule in RULES}
        for f, (tr, te_p) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(len(y_pat)), y_pat)):
            a, b = train_test_split(tr, test_size=0.15, stratify=y_pat[tr], random_state=42 + 100 * r + f)
            g = lambda ps: torch.from_numpy(np.where(np.isin(pat_idx, ps))[0]).to(dev)
            ib, it = g(b), g(te_p)
            p = fit_predict(X, yp, g(a), ib, torch.cat([ib, it]), h, 42 + 1000 * r + f, dev)
            sv = slide_mean(p[:len(ib)], ib.cpu().numpy()); st = slide_mean(p[len(ib):], it.cpu().numpy())
            for rule in RULES:
                t = find_threshold_recall_first(slide_y[sv.index.values], sv.values, rule); thrs[rule].append(t)
                pred[rule][st.index.values] = (st.values >= t).astype(int)
        for rule in RULES:
            m = prf(slide_y, pred[rule].astype(float), 0.5); m["thr"] = float(np.mean(thrs[rule])); store[rule].append(m)
    for rule in RULES: res[(rule, h)] = pd.DataFrame(store[rule])
B = pd.concat(res, names=["rule", "head", "repeat"]); B.to_csv(OUT / "cv_nested_rules.csv")
print("\n=== B) CV x20 nested, pooled out-of-fold slides, mean (sd over repeats) ===")
for (rule, h), g in res.items():
    print(f"{rule:9s} {h:6s}", "  ".join(f"{c}={g[c].mean():.3f}({g[c].std():.3f})" for c in cols))
print("prevalence %.3f -> flag-everything: precision %.3f recall 1" % (slide_y.mean(), slide_y.mean()))
