"""Binary WT vs E19del/L858R (professor's EGFR labels, data/raw/egfr_prof/groups.csv) on frozen UNI 20x patch embeddings, SLIDE-LEVEL (one slide per patient).

Methods (all take the cached UNI 20x patch embeddings of the patient's chosen slide, <=300 tumour patches):
  mean_lr    mean-pool embeddings -> standardise -> logistic regression (class_weight balanced, C by inner 3-fold CV)
  max_lr     max-pool embeddings  -> same
  patch_mlp  patch-level MLP head (as before), slide score = mean patch probability
  abmil      gated-attention MIL, one bag per slide
Evaluation: patient(=slide)-level ROC-AUC, PR-AUC, support-WEIGHTED precision/recall/F1 (+ positive-class values) at a threshold chosen on the VALIDATION
patients by maximising weighted F1 (never on test). Rare activating patients (never in train/val) are scored by every fold's model: sensitivity at that
threshold, AUC rare vs. test WT. 'unknown' patients (unclear function / ambiguous compounds) are excluded from training and evaluation and only scored.
Modes: --mode splits (patient-level stratified 70/15/15, seeds 42-46) | --mode cv (stratified 5-fold x --repeats, 15% of train as validation).
    PYTHONPATH=src python scripts/egfr_prof_mil.py --mode splits
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.weighting import balanced_prf, pos_weight  # noqa: E402
from deeppatho_gen.uni_head_cv import fit_predict  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["splits", "cv"], default="splits"); ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--methods", nargs="+", default=["mean_lr", "max_lr", "patch_mlp", "abmil"]); ap.add_argument("--out", default="runs/egfr_prof"); ap.add_argument("--emb", default="data/processed/uni_embeddings_egfr.pt")
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- data: one chosen slide per patient
d = torch.load(args.emb, map_location="cpu", weights_only=False)
X = d["local_emb"].float(); case = np.array(d["case_id"]); fid = np.array(d["file_id"])
man = pd.read_csv("data/raw/gdc_manifest.csv"); man["slide"] = man.file_name.str.split(".").str[0]; fid2slide = man.set_index("file_id").slide.to_dict()
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id")
chosen = {}
for c in np.unique(case):
    fids = sorted(set(fid[case == c])); prop = G.proper_slide_id.get(c, "")
    chosen[c] = next((f for f in fids if fid2slide.get(f) == prop), fids[0])
keep = np.array([chosen[c] == f for c, f in zip(case, fid)])
P = np.array(sorted(c for c in chosen if c in G.index)); pidx = {c: i for i, c in enumerate(P)}
grp = np.array([G.group[c] for c in P]); y = np.array([G.binary_label[c] for c in P], float)  # nan = rare / unknown
rows = {c: np.where((case == c) & keep)[0] for c in P}
bags = [X[rows[c]] for c in P]
pool = {"mean": torch.stack([b.mean(0) for b in bags]).numpy(), "max": torch.stack([b.max(0).values for b in bags]).numpy()}
elig = np.where(~np.isnan(y))[0]; rare = np.where(grp == "rare")[0]; unk = np.where(grp == "unknown")[0]
print(f"{len(P)} patients | eligible {len(elig)} (positives {int(np.nansum(y))}) | rare {len(rare)} | unknown {len(unk)}", flush=True)
Xg = X.to(dev); ypatch_all = torch.zeros(len(X), 1, device=dev)
for i, c in enumerate(P):
    if not np.isnan(y[i]):
        ypatch_all[rows[c]] = float(y[i])
bags_g = [b.to(dev) for b in bags]


# ---------- methods: each returns scores for the patients in S (array aligned with S)
def run_lr(kind, tr, va, S, seed):
    sc = StandardScaler().fit(pool[kind][tr]); Z = lambda ix: sc.transform(pool[kind][ix])
    m = LogisticRegressionCV(Cs=np.logspace(-4, 0, 9), cv=3, class_weight="balanced", scoring="roc_auc", max_iter=3000, random_state=seed).fit(Z(tr), y[tr])
    return m.predict_proba(Z(S))[:, 1]


def run_patch_mlp(tr, va, S, seed):
    cat = lambda ix: torch.from_numpy(np.concatenate([rows[P[i]] for i in ix])).to(dev)
    S_rows = [rows[P[i]] for i in S]; p = fit_predict(Xg, ypatch_all, cat(tr), cat(va), cat(S), "mlp", seed, dev)
    out, k = [], 0
    for r in S_rows:
        out.append(p[k:k + len(r)].mean()); k += len(r)
    return np.array(out)


class ABMIL(nn.Module):
    def __init__(s, din=1024, h=256, drop=0.25):
        super().__init__(); s.fc = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop))
        s.a, s.b, s.w, s.cls = nn.Linear(h, 128), nn.Linear(h, 128), nn.Linear(128, 1), nn.Linear(h, 1)

    def forward(s, x):
        h = s.fc(x); a = s.w(torch.tanh(s.a(h)) * torch.sigmoid(s.b(h))).softmax(0)
        return s.cls((a * h).sum(0, keepdim=True)).squeeze()


def run_abmil(tr, va, S, seed, max_epochs=60, patience=10):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu = torch.cat([bags_g[i] for i in tr]).mean(0); sd = torch.cat([bags_g[i] for i in tr]).std(0).clamp_min(1e-6)
    nz = lambda i: (bags_g[i] - mu) / sd
    m = ABMIL(din=X.shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-2)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(y[tr]), dtype=torch.float32, device=dev))
    best, left, state = 1e9, patience, None
    for _ in range(max_epochs):
        m.train()
        for i in rng.permutation(tr):
            opt.zero_grad(); lf(m(nz(i)), torch.tensor(float(y[i]), device=dev)).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = np.mean([lf(m(nz(i)), torch.tensor(float(y[i]), device=dev)).item() for i in va])
        if v < best:
            best, left, state = v, patience, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            left -= 1
            if left <= 0:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return np.array([torch.sigmoid(m(nz(i))).item() for i in S])


def weighted_f1_threshold(yt, s):
    best_t, best = 0.5, -1.0
    for t in np.unique(np.concatenate([[0.0, 1.0], s])):
        f = balanced_prf(yt, (s >= t).astype(int))[2]
        if f > best:
            best, best_t = f, float(t)
    return best_t


def evaluate(method, run, tr, va, te):
    S = np.concatenate([va, te, rare, unk]); seed = 1000 + run
    sc = {"mean_lr": lambda: run_lr("mean", tr, va, S, seed), "max_lr": lambda: run_lr("max", tr, va, S, seed),
          "patch_mlp": lambda: run_patch_mlp(tr, va, S, seed), "abmil": lambda: run_abmil(tr, va, S, seed)}[method]()
    s = dict(zip(S, sc)); sv = np.array([s[i] for i in va]); st = np.array([s[i] for i in te]); yv, yt = y[va], y[te]
    thr = weighted_f1_threshold(yv, sv); pred = (st >= thr).astype(int)
    wp, wr, wf, _ = balanced_prf(yt, pred)
    pp, pr, pf, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
    sr = np.array([s[i] for i in rare]); wt_te = st[yt == 0]
    r = dict(method=method, run=run, n_test=len(te), n_test_pos=int(yt.sum()), auc=roc_auc_score(yt, st), pr_auc=average_precision_score(yt, st), thr=thr,
             w_precision=wp, w_recall=wr, w_f1=wf, pos_precision=pp, pos_recall=pr, pos_f1=pf, flagged=pred.mean(),
             rare_sens=float((sr >= thr).mean()), rare_auc_vs_wt=roc_auc_score(np.r_[np.ones(len(sr)), np.zeros(len(wt_te))], np.r_[sr, wt_te]),
             rare_mean=sr.mean(), wt_mean=wt_te.mean(), pos_mean=st[yt == 1].mean(), unknown_mean=float(np.mean([s[i] for i in unk])))
    sc_rows = [dict(method=method, run=run, case=P[i], group=grp[i], role=role, score=s[i]) for role, ids in (("val", va), ("test", te), ("rare", rare), ("unknown", unk)) for i in ids]
    return r, sc_rows


# ---------- folds
folds = []
if args.mode == "splits":
    lab = {P[i]: int(y[i]) for i in elig}
    for seed in (42, 43, 44, 45, 46):
        sp = stratified_case_level_split([P[i] for i in elig], lab, 0.70, 0.15, seed)
        folds.append(tuple(np.array([i for i in elig if sp[P[i]] == k]) for k in ("train", "val", "test")))
else:
    for r in range(args.repeats):
        for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(elig, y[elig])):
            tr_all, te = elig[a], elig[b]
            tr, va = train_test_split(tr_all, test_size=0.15, stratify=y[tr_all], random_state=42 + 100 * r + f)
            folds.append((tr, va, te))
res, scores = [], []
for method in args.methods:
    t0 = time.time()
    for run, (tr, va, te) in enumerate(folds):
        r, sr = evaluate(method, run, tr, va, te); res.append(r); scores += sr
    print(f"{method}: {len(folds)} runs in {time.time() - t0:.0f}s", flush=True)
R = pd.DataFrame(res); R.to_csv(OUT / f"{args.mode}_metrics_by_run.csv", index=False); pd.DataFrame(scores).to_csv(OUT / f"{args.mode}_scores.csv", index=False)
cols = ["auc", "pr_auc", "w_precision", "w_recall", "w_f1", "pos_precision", "pos_recall", "pos_f1", "flagged", "rare_sens", "rare_auc_vs_wt"]
summ = R.groupby("method")[cols].agg(["mean", "std"]); summ.to_csv(OUT / f"{args.mode}_summary.csv")
pd.set_option("display.width", 250)
print(f"\n=== {args.mode}: mean over {len(folds)} runs (sd in next table) ==="); print(R.groupby("method")[cols].mean().round(3).to_string())
print("\nsd:"); print(R.groupby("method")[cols].std().round(3).to_string())
print("\ntest positives per run:", R[R.method == args.methods[0]].n_test_pos.tolist())
