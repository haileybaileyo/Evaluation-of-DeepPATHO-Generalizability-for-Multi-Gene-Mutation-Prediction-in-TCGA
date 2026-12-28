"""Regularising slide-level ABMIL (frozen UNI2-h). Same patients / folds / seeds 42-46 / loss as scripts/egfr_abmil_patchcount.py.
Every run trains a FIXED 60 epochs (so whole curves can be compared); checkpoint = lowest class-weighted validation loss.
Stage 1: one change at a time on bag A (tumour-filtered, <=300). Stage 2: combinations of the changes that beat the base on VALIDATION.
Selection rule (fixed before running): lowest mean-over-seeds best validation loss. Test is only reported afterwards for the base and the selected setting
(on bag A and on bag C = all patches).
    PYTHONPATH=src python scripts/egfr_abmil_reg.py
"""
import sys, time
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

OUT = Path("runs/abmil_reg"); OUT.mkdir(parents=True, exist_ok=True)
SEEDS, EPOCHS = [42, 43, 44, 45, 46], 60
BASE = dict(lr=2e-4, wd=1e-2, drop=0.25, indrop=0.0, h=256, ls=0.0)
SINGLES = {"base": {}, "lr5e-5": dict(lr=5e-5), "lr2e-5": dict(lr=2e-5), "lr1e-5": dict(lr=1e-5), "wd0.1": dict(wd=0.1), "wd1": dict(wd=1.0), "wd10": dict(wd=10.0),
           "drop0.5": dict(drop=0.5), "drop0.75": dict(drop=0.75), "indrop0.5": dict(indrop=0.5), "h64": dict(h=64), "h16": dict(h=16), "ls0.1": dict(ls=0.1)}
FAMILY = {k: ("lr" if k.startswith("lr") else "wd" if k.startswith("wd") else "drop" if k.startswith("drop") else "size" if k.startswith("h") else k) for k in SINGLES}

dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(0.3)
d = torch.load("data/processed/uni2h_embeddings_egfr.pt", map_location="cpu", weights_only=False)
X = d["local_emb"]; case = np.array(d["case_id"]); fid = np.array(d["file_id"])
man = pd.read_csv("data/raw/gdc_manifest.csv"); fid2slide = dict(zip(man.file_id, man.file_name.str.split(".").str[0]))
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id")
P = np.array(sorted(c for c in np.unique(case) if c in G.index))
chosen = {}
for c in P:
    fids = sorted(set(fid[case == c])); prop = G.proper_slide_id.get(c, "")
    chosen[c] = next((f for f in fids if fid2slide.get(f) == prop), fids[0])
y = np.array([G.binary_label[c] for c in P], float); elig = np.where(~np.isnan(y))[0]; lab = {P[i]: int(y[i]) for i in elig}
BAGS = {"A": {i: X[np.where((case == P[i]) & (fid == chosen[P[i]]))[0]].to(dev) for i in elig}}


def load_full():
    if "C" not in BAGS:
        BAGS["C"] = {i: torch.from_numpy(np.load(f"data/processed/patch_all_20x/{chosen[P[i]]}.npz")["emb"]) for i in elig}


def folds(seed):
    sp = stratified_case_level_split([P[i] for i in elig], lab, 0.70, 0.15, seed)
    return tuple(np.array([i for i in elig if sp[P[i]] == k]) for k in ("train", "val", "test"))


class ABMIL(nn.Module):
    def __init__(s, din, h, drop, indrop):
        super().__init__(); s.fc = nn.Sequential(nn.Dropout(indrop), nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop))
        s.a, s.b, s.w, s.cls = nn.Linear(h, h // 2), nn.Linear(h, h // 2), nn.Linear(h // 2, 1), nn.Linear(h, 1)

    def forward(s, x):
        h = s.fc(x); a = s.w(torch.tanh(s.a(h)) * torch.sigmoid(s.b(h))).softmax(0)
        return s.cls((a * h).sum(0, keepdim=True)).squeeze()


def moments(bags, ids):
    n, s1, s2 = 0, 0, 0
    for i in ids:
        x = bags[i].to(dev).double(); n += len(x); s1 = s1 + x.sum(0); s2 = s2 + (x * x).sum(0)
    mu = s1 / n; sd = ((s2 - n * mu * mu) / (n - 1)).clamp_min(0).sqrt().clamp_min(1e-6)
    return mu.float(), sd.float()


def one(tag, bag, cfg, seed):
    f = OUT / f"{bag}_{tag}_{seed}.csv"
    if f.exists():
        return
    t0 = time.time(); c = {**BASE, **cfg}; k = seed - 42; torch.manual_seed(1000 + k); rng = np.random.default_rng(1000 + k)
    tr, va, te = folds(seed); bags = BAGS[bag]; mu, sd = moments(bags, tr)
    nz = lambda i: (bags[i].to(dev).float() - mu) / sd
    m = ABMIL(mu.numel(), c["h"], c["drop"], c["indrop"]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=c["lr"], weight_decay=c["wd"])
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(y[tr]), dtype=torch.float32, device=dev))
    tgt = lambda i, ls=0.0: torch.tensor(float(y[i]) * (1 - ls) + 0.5 * ls, device=dev)
    yv = y[va].astype(int); best, state, log = 1e9, None, []
    for ep in range(1, EPOCHS + 1):
        m.train(); tl = []
        for i in rng.permutation(tr):
            opt.zero_grad(); loss = lf(m(nz(i)), tgt(i, c["ls"])); loss.backward(); opt.step(); tl.append(loss.detach())
        m.eval()
        with torch.no_grad():
            z = torch.stack([m(nz(i)) for i in va]); v = float(np.mean([lf(z[j], tgt(i)).item() for j, i in enumerate(va)])); sv = torch.sigmoid(z).cpu().numpy()
        log.append(dict(bag=bag, tag=tag, seed=seed, epoch=ep, train_loss=float(torch.stack(tl).mean()), val_loss=v, val_prauc_w=balanced_ap(yv, sv), val_prauc=average_precision_score(yv, sv)))
        if v < best:
            best, state = v, {n: t.clone() for n, t in m.state_dict().items()}
    m.load_state_dict(state); m.eval(); S = np.r_[va, te]
    with torch.no_grad():
        sc = np.array([torch.sigmoid(m(nz(i))).item() for i in S])
    pd.DataFrame(dict(case=P[S], role=["val"] * len(va) + ["test"] * len(te), y=y[S].astype(int), score=sc)).to_csv(OUT / f"scores_{bag}_{tag}_{seed}.csv", index=False)
    pd.DataFrame(log).to_csv(f, index=False)
    print(f"{bag} {tag} seed {seed}: best val loss {best:.3f} final {log[-1]['val_loss']:.3f} | {time.time() - t0:.0f}s", flush=True)


def val_table(bag, tags):
    rows = []
    for t in tags:
        for s in SEEDS:
            L = pd.read_csv(OUT / f"{bag}_{t}_{s}.csv"); b = L.val_loss.idxmin()
            rows.append(dict(tag=t, seed=s, best_val_loss=L.val_loss[b], best_epoch=L.epoch[b], final_val_loss=L.val_loss.iloc[-1], final_train_loss=L.train_loss.iloc[-1],
                             val_prauc_w=L.val_prauc_w[b], val_prauc=L.val_prauc[b], final_val_prauc_w=L.val_prauc_w.iloc[-1]))
    R = pd.DataFrame(rows); g = R.drop(columns="seed").groupby("tag", sort=False)
    (g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)).to_csv(OUT / f"val_summary_{bag}.csv")
    return R, g.mean()


def test_metrics(bag, tag, seed):
    S = pd.read_csv(OUT / f"scores_{bag}_{tag}_{seed}.csv"); v, t = S[S.role == "val"], S[S.role == "test"]
    yv, sv, yt, st = v.y.values, v.score.values, t.y.values, t.score.values
    thr = next(float(x) for x in np.unique(np.r_[sv, 1.0 + 1e-9]) if (sv[yv == 0] >= x).mean() <= 0.05)
    p = (st >= thr).astype(int); w = compute_sample_weight("balanced", yt)
    tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel(); wtn, wfp, wfn, wtp = confusion_matrix(yt, p, labels=[0, 1], sample_weight=w).ravel()
    bp, br, bf, _ = balanced_prf(yt, p)
    return dict(bag=bag, tag=tag, seed=seed, thr=thr, bal_precision=bp, bal_recall=br, bal_f1=bf, pos_recall=tp / max(tp + fn, 1), prauc_w=balanced_ap(yt, st),
                prauc=average_precision_score(yt, st), tp=tp, fp=fp, fn=fn, tn=tn, w_tp=wtp, w_fp=wfp, w_fn=wfn, w_tn=wtn)


for tag, cfg in SINGLES.items():
    for s in SEEDS:
        one(tag, "A", cfg, s)
_, M = val_table("A", SINGLES)
base_v = M.best_val_loss["base"]; winners = {}
for t in M.sort_values("best_val_loss").index:
    if t != "base" and M.best_val_loss[t] < base_v and FAMILY[t] not in winners:
        winners[FAMILY[t]] = t
order = sorted(winners.values(), key=lambda t: M.best_val_loss[t])
combos = {}
if len(order) >= 2:
    combos["combo_top2"] = {**SINGLES[order[0]], **SINGLES[order[1]]}
if len(order) >= 3:
    combos["combo_all"] = {k: v for t in order for k, v in SINGLES[t].items()}
print("winners on validation:", order, "| combos:", combos, flush=True)
for tag, cfg in combos.items():
    for s in SEEDS:
        one(tag, "A", cfg, s)
ALL = {**SINGLES, **combos}
_, M = val_table("A", ALL)
sel = M.best_val_loss.idxmin(); print("SELECTED on validation:", sel, ALL[sel], flush=True)
load_full()
for tag in dict.fromkeys(["base", sel]):
    for s in SEEDS:
        one(tag, "C", ALL[tag], s)
val_table("C", list(dict.fromkeys(["base", sel])))
T = pd.DataFrame([test_metrics(b, t, s) for b in "AC" for t in dict.fromkeys(["base", sel]) for s in SEEDS]); T.to_csv(OUT / "test_by_seed.csv", index=False)
g = T.drop(columns="seed").groupby(["bag", "tag"], sort=False); S_ = (g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)).T; S_.to_csv(OUT / "test_summary.csv")
(OUT / "selected.txt").write_text(f"{sel} {ALL[sel]}\n")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pd.read_csv(OUT / "val_summary_A.csv").to_string()); print(pd.read_csv(OUT / "val_summary_C.csv").to_string()); print(S_.to_string()); print("FINISHED", flush=True)
