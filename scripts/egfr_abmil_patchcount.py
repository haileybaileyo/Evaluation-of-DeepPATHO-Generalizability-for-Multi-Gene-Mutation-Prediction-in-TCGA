"""Does the number of patches matter for slide-level ABMIL? Frozen UNI2-h, same patients / one slide per patient / seeds 42-46 / ABMIL / training settings as
scripts/egfr_prof_mil.py (--emb uni2h); ONLY the bag content changes:
  A  cached bag: <=300 tumour-filtered patches (the current baseline)
  B  300 patches drawn once (per seed) from ALL tissue patches of the slide (no tumour filter)
  C  ALL tissue patches
  D  training: 512 patches re-drawn from all patches at every step; validation / test: all patches
Checkpoint = lowest class-weighted validation loss (patience 10, max 60 epochs). Threshold = FDR 5% from VALIDATION negatives only. Test is never used for selection.
    PYTHONPATH=src python scripts/egfr_abmil_patchcount.py [--conds A B C D] [--seeds 42 43 44 45 46]
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.weighting import balanced_ap, balanced_prf, pos_weight  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--conds", nargs="+", default=list("ABCD")); ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46]); ap.add_argument("--out", default="runs/abmil_patchcount")
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.3)  # the GPU is shared

d = torch.load("data/processed/uni2h_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = d["local_emb"]; case = np.array(d["case_id"]); fid = np.array(d["file_id"])
man = pd.read_csv("data/raw/gdc_manifest.csv"); fid2slide = dict(zip(man.file_id, man.file_name.str.split(".").str[0]))
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id")
P = np.array(sorted(c for c in np.unique(case) if c in G.index))
chosen = {}
for c in P:
    fids = sorted(set(fid[case == c])); prop = G.proper_slide_id.get(c, "")
    chosen[c] = next((f for f in fids if fid2slide.get(f) == prop), fids[0])
y = np.array([G.binary_label[c] for c in P], float); elig = np.where(~np.isnan(y))[0]
lab = {P[i]: int(y[i]) for i in elig}
cached = {i: X[np.where((case == P[i]) & (fid == chosen[P[i]]))[0]].clone() for i in elig}
t0 = time.time()
full = {i: torch.from_numpy(np.load(f"data/processed/patch_all_20x/{chosen[P[i]]}.npz")["emb"]) for i in elig}  # fp16, kept in CPU memory
n_all = np.array([len(full[i]) for i in elig])
print(f"{len(elig)} patients (positives {int(y[elig].sum())}) | cached patches {sum(map(len, cached.values()))} | all patches {n_all.sum()} "
      f"(per slide median {np.median(n_all):.0f}, min {n_all.min()}, max {n_all.max()}) | loaded in {time.time() - t0:.0f}s", flush=True)


class ABMIL(nn.Module):  # identical to egfr_prof_mil.py
    def __init__(s, din, h=256, drop=0.25):
        super().__init__(); s.fc = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop))
        s.a, s.b, s.w, s.cls = nn.Linear(h, 128), nn.Linear(h, 128), nn.Linear(128, 1), nn.Linear(h, 1)

    def forward(s, x):
        h = s.fc(x); a = s.w(torch.tanh(s.a(h)) * torch.sigmoid(s.b(h))).softmax(0)
        return s.cls((a * h).sum(0, keepdim=True)).squeeze()


def moments(bags, ids):
    n, s1, s2 = 0, 0, 0
    for i in ids:
        x = bags[i].to(dev).double(); n += len(x); s1 = s1 + x.sum(0); s2 = s2 + (x * x).sum(0)
    mu = s1 / n; sd = ((s2 - n * mu * mu) / (n - 1)).clamp_min(0).sqrt().clamp_min(1e-6)
    return mu.float(), sd.float()


def run(cond, seed, tr, va, te, max_epochs=60, patience=10):
    k = seed - 42; torch.manual_seed(1000 + k); rng = np.random.default_rng(1000 + k)
    if cond == "A":
        bags = cached
    elif cond == "B":
        r = np.random.default_rng(seed)
        bags = {i: full[i][np.sort(r.choice(len(full[i]), min(300, len(full[i])), replace=False))] for i in elig}
    else:
        bags = full
    mu, sd = moments(bags, tr); sub = np.random.default_rng(5000 + k)
    nz = lambda x: (x.to(dev).float() - mu) / sd

    def train_bag(i):
        x = bags[i]
        if cond == "D" and len(x) > 512:
            x = x[sub.choice(len(x), 512, replace=False)]
        return nz(x)

    m = ABMIL(mu.numel()).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-2)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(y[tr]), dtype=torch.float32, device=dev))
    tgt = lambda i: torch.tensor(float(y[i]), device=dev)
    best, left, state, best_ep, log = 1e9, patience, None, 0, []
    for ep in range(1, max_epochs + 1):
        m.train(); tl = []
        for i in rng.permutation(tr):
            opt.zero_grad(); loss = lf(m(train_bag(i)), tgt(i)); loss.backward(); opt.step(); tl.append(loss.item())
        m.eval()
        with torch.no_grad():
            v = float(np.mean([lf(m(nz(bags[i])), tgt(i)).item() for i in va]))
        log.append(dict(cond=cond, seed=seed, epoch=ep, train_loss=float(np.mean(tl)), val_loss=v))
        if v < best:
            best, left, best_ep, state = v, patience, ep, {n: t.clone() for n, t in m.state_dict().items()}
        else:
            left -= 1
            if left <= 0:
                break
    m.load_state_dict(state); m.eval()
    S = np.r_[va, te]
    with torch.no_grad():
        sc = np.array([torch.sigmoid(m(nz(bags[i]))).item() for i in S])
    return sc, S, log, best_ep, best


def thr_for_fdr(yv, sv, alpha=0.05):  # as scripts/fdr_two_models.py
    neg = sv[yv == 0]
    for t in np.unique(np.r_[sv, 1.0 + 1e-9]):
        if (neg >= t).mean() <= alpha:
            return float(t)


for cond in args.conds:
    for seed in args.seeds:
        f = OUT / f"metrics_{cond}_{seed}.csv"
        if f.exists():
            continue
        t0 = time.time()
        sp = stratified_case_level_split([P[i] for i in elig], lab, 0.70, 0.15, seed)
        tr, va, te = (np.array([i for i in elig if sp[P[i]] == k]) for k in ("train", "val", "test"))
        sc, S, log, best_ep, best = run(cond, seed, tr, va, te)
        sv, st = sc[:len(va)], sc[len(va):]; yv, yt = y[va].astype(int), y[te].astype(int)
        thr = thr_for_fdr(yv, sv); pred = (st >= thr).astype(int); w = compute_sample_weight("balanced", yt)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel(); wtn, wfp, wfn, wtp = confusion_matrix(yt, pred, labels=[0, 1], sample_weight=w).ravel()
        bp, br, bf, _ = balanced_prf(yt, pred)
        pd.DataFrame(dict(cond=cond, seed=seed, case=P[S], role=["val"] * len(va) + ["test"] * len(te), y=y[S].astype(int), score=sc)).to_csv(OUT / f"scores_{cond}_{seed}.csv", index=False)
        pd.DataFrame(log).to_csv(OUT / f"curve_{cond}_{seed}.csv", index=False)
        pd.DataFrame([dict(cond=cond, seed=seed, best_epoch=best_ep, epochs=len(log), best_val_loss=best, thr=thr, bal_precision=bp, bal_recall=br, bal_f1=bf,
                           pos_recall=tp / max(tp + fn, 1), prauc_w=balanced_ap(yt, st), prauc=average_precision_score(yt, st),
                           val_prauc_w=balanced_ap(yv, sv), val_prauc=average_precision_score(yv, sv),
                           tp=tp, fp=fp, fn=fn, tn=tn, w_tp=wtp, w_fp=wfp, w_fn=wfn, w_tn=wtn, n_test=len(te), n_test_pos=int(yt.sum()), seconds=time.time() - t0)]).to_csv(f, index=False)
        print(f"{cond} seed {seed}: best epoch {best_ep}/{len(log)} val loss {best:.3f} | thr {thr:.3f} bal F1 {bf:.3f} PR-AUC w {balanced_ap(yt, st):.3f} | {time.time() - t0:.0f}s", flush=True)

R = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("metrics_*.csv"))]); R.to_csv(OUT / "by_seed.csv", index=False)
cols = [c for c in R.columns if c not in ("cond", "seed")]
g = R.groupby("cond")[cols]; S_ = (g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)).T; S_.to_csv(OUT / "summary.csv")
pd.set_option("display.width", 200); print(S_.to_string()); print("FINISHED", flush=True)
