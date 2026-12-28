"""CAMIL vs ABMIL on the SAME inputs: TRIDENT UNI2-h patch features (all tissue tiles, 1536-d, with grid coordinates) of the proper slide of every
WT / E19del / L858R patient (binary: WT vs E19del/L858R), fixed 70/15/15 patient-level splits (seeds 42-46) over the patients that have these features.
Threshold = weighted-F1 on validation. Output runs/egfr_camil/{metrics_by_run,scores}.csv.
    PYTHONPATH=src python scripts/egfr_camil.py --methods abmil camil
"""
import argparse, glob, os, sys, time
import h5py, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.weighting import balanced_prf, pos_weight  # noqa: E402
from deeppatho_gen.slide_level.camil import CAMIL, neighbour_index  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", default=["abmil", "camil"]); ap.add_argument("--out", default="runs/egfr_camil")
ap.add_argument("--features", default="/home/hailey/uncertainty-aware-histopathology-survival-analysis/data/processed/uni_v2/TCGA_LUAD/")
ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--limit", type=int, default=0, help="debug: only first N patients")
args = ap.parse_args(); OUT = __import__("pathlib").Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")

have = {os.path.basename(f)[:23]: f for f in glob.glob(args.features + "*.h5")}
G = pd.read_csv("data/raw/egfr_prof/groups.csv"); G = G[G.group.isin(["WT", "E19del", "L858R"]) & G.proper_slide_id.isin(have)]
cached = set(pd.read_csv("data/processed/patch_cache/index.csv", usecols=["case_id"]).case_id); G = G[G.case_id.isin(cached)]  # same 448-patient pool as the UNI v1 runs
if args.limit: G = G.iloc[:args.limit]
P = G.case_id.tolist(); y = G.binary_label.values.astype(float); print(f"{len(P)} patients, {int(y.sum())} positives", flush=True)
bags, nbrs = [], []
for c, sid in zip(P, G.proper_slide_id):
    h = h5py.File(have[sid]); bags.append(torch.from_numpy(h["features"][:]).half().to(dev)); nbrs.append(torch.from_numpy(neighbour_index(h["coords"][:])).to(dev))
print("bags loaded, patches/slide median", int(np.median([len(b) for b in bags])), "max", max(len(b) for b in bags), "| mean #neighbours/tile", float(np.mean([(n >= 0).sum(1).float().mean().item() for n in nbrs])), flush=True)
D = bags[0].shape[1]


class ABMIL(nn.Module):  # identical to scripts/egfr_prof_mil.py
    def __init__(s, din, h=256, drop=0.25):
        super().__init__(); s.fc = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop))
        s.a, s.b, s.w, s.cls = nn.Linear(h, 128), nn.Linear(h, 128), nn.Linear(128, 1), nn.Linear(h, 1)

    def forward(s, x, nbr=None):
        h = s.fc(x); a = s.w(torch.tanh(s.a(h)) * torch.sigmoid(s.b(h))).softmax(0)
        return s.cls((a * h).sum(0, keepdim=True)).squeeze()


def fit_predict(method, tr, va, S, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n = sum(len(bags[i]) for i in tr); mu = sum(bags[i].float().sum(0) for i in tr) / n
    sd = (sum(((bags[i].float() - mu) ** 2).sum(0) for i in tr) / n).sqrt().clamp_min(1e-6)
    nz = lambda i: (bags[i].float() - mu) / sd
    if method == "abmil":
        m = ABMIL(D).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-2); epochs, patience, sched = 60, 10, None
    else:
        m = CAMIL(D).to(dev); opt = torch.optim.Adam(m.parameters(), lr=2e-4, weight_decay=1e-5); epochs, patience = args.epochs, 20
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.2, patience=10)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(y[tr]), dtype=torch.float32, device=dev))
    best, left, state = 1e9, patience, None
    for ep in range(epochs):
        m.train()
        for i in rng.permutation(tr):
            opt.zero_grad(); lf(m(nz(i), nbrs[i]), torch.tensor(float(y[i]), device=dev)).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = np.mean([lf(m(nz(i), nbrs[i]), torch.tensor(float(y[i]), device=dev)).item() for i in va])
        if sched: sched.step(v)
        if v < best: best, left, state = v, patience, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            left -= 1
            if left <= 0: break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return np.array([torch.sigmoid(m(nz(i), nbrs[i])).item() for i in S]), ep + 1


def wf1_threshold(yt, s):
    best_t, best = 0.5, -1.0
    for t in np.unique(np.concatenate([[0.0, 1.0], s])):
        f = balanced_prf(yt, (s >= t).astype(int))[2]
        if f > best: best, best_t = f, float(t)
    return best_t


lab = {P[i]: int(y[i]) for i in range(len(P))}; folds = []
for seed in (42, 43, 44, 45, 46):
    sp = stratified_case_level_split(P, lab, 0.70, 0.15, seed)
    folds.append(tuple(np.array([i for i in range(len(P)) if sp[P[i]] == k]) for k in ("train", "val", "test")))
res, scores = [], []
for method in args.methods:
    for run, (tr, va, te) in enumerate(folds):
        t0 = time.time(); S = np.concatenate([va, te]); sc, ep = fit_predict(method, tr, va, S, 1000 + run); s = dict(zip(S, sc))
        sv, st = np.array([s[i] for i in va]), np.array([s[i] for i in te]); yv, yt = y[va], y[te]
        thr = wf1_threshold(yv, sv); pred = (st >= thr).astype(int)
        wp, wr, wf, _ = balanced_prf(yt, pred); pp, pr, pf, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
        r = dict(method=method, run=run, epochs=ep, n_test=len(te), n_test_pos=int(yt.sum()), auc=roc_auc_score(yt, st), pr_auc=average_precision_score(yt, st), thr=thr,
                 w_precision=wp, w_recall=wr, w_f1=wf, pos_precision=pp, pos_recall=pr, pos_f1=pf, flagged=pred.mean()); res.append(r)
        scores += [dict(method=method, run=run, case=P[i], group=G.group.iloc[i], role=role, score=s[i]) for role, ids in (("val", va), ("test", te)) for i in ids]
        print(f"{method} split {42 + run}: auc {r['auc']:.3f} pr {r['pr_auc']:.3f} posR {pr:.2f} posP {pp:.2f} thr {thr:.3f} epochs {ep} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(res).to_csv(OUT / "metrics_by_run.csv", index=False); pd.DataFrame(scores).to_csv(OUT / "scores.csv", index=False)
R = pd.DataFrame(res); cols = ["auc", "pr_auc", "w_f1", "pos_precision", "pos_recall", "pos_f1", "flagged"]
pd.set_option("display.width", 200); print(R.groupby("method")[cols].mean().round(3).to_string()); print(R.groupby("method")[cols].std().round(3).to_string())
