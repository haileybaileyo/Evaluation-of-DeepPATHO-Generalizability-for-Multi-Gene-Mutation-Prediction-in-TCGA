"""Diagnostics for 'is the early val-loss minimum + rise caused by patch-label noise (patient label copied to every patch)?'  All on FROZEN UNI2-h embeddings
(158,629 patches, same slide choice / patient splits 42-46 / pos_weight BCE / AdamW as scripts/patch_clf_frozen.py).  One mode per call, resumable (skips finished runs):

  abmil_curve  frozen ABMIL, fixed 30 epochs (no early stop): train/val loss + val/test AUC per epoch                        -> runs/label_noise_diag/abmil_curve.csv
  shuffle      patient labels permuted within train+val (null: no real signal) -> linear patch clf + ABMIL curves          -> shuffle_linear.csv, shuffle_abmil.csv
  samplesize   linear patch clf with 25/50/75/100 % of the TRAIN patients (stratified)                                      -> samplesize.csv
  topk         HC-FT-style cleaning: ABMIL (train split only) -> top-K% patches by attention*prob of each POSITIVE train patient kept as positives,
               other patches of positive patients dropped; random-K control with the same number of patches                    -> topk.csv
  synth        synthetic controlled-noise test on the same patients/embeddings: clean patch label c = (random linear teacher score > top 20 %),
               patient label = top-8 % patients by fraction of c; train/val patch label = patient label with prob rho else c  (rho=0 clean ... 1 = our setting) -> synth.csv

    PYTHONPATH=src python scripts/label_noise_diag.py <mode> [--splits 42 43 ...]
"""
import argparse, copy, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.weighting import pos_weight  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["abmil_curve", "shuffle", "samplesize", "topk", "synth", "real"])
ap.add_argument("--splits", nargs="+", type=int, default=[42, 43, 44, 45, 46]); ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--nperm", type=int, default=3); ap.add_argument("--reps", type=int, default=2)
args = ap.parse_args(); OUT = Path("runs/label_noise_diag"); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")

# ---------------- data (identical to patch_classifier_frozen.py)
D = torch.load("data/processed/uni2h_embeddings_egfr.pt", map_location="cpu", weights_only=False)
idx = pd.read_csv("data/processed/patch_cache/index.csv"); assert len(idx) == len(D["local_emb"]) and list(idx.case_id) == list(D["case_id"]) and list(idx.file_id) == list(D["file_id"])
man = pd.read_csv("data/raw/gdc_manifest.csv"); man["slide"] = man.file_name.str.split(".").str[0]; fid2slide = man.set_index("file_id").slide.to_dict()
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id"); chosen = {}
for c, g in idx.groupby("case_id"):
    fids = sorted(set(g.file_id)); prop = G.proper_slide_id.get(c, ""); chosen[c] = next((f for f in fids if fid2slide.get(f) == prop), fids[0])
idx = idx[[chosen[c] == f for c, f in zip(idx.case_id, idx.file_id)]]
elig = [c for c in sorted(chosen) if c in G.index and not np.isnan(G.binary_label[c])]; lab = {c: int(G.binary_label[c]) for c in elig}
rows_of = {c: g.index.values for c, g in idx.groupby("case_id")}
E = D["local_emb"].to(dev)          # fp16 on GPU
print(len(elig), "patients,", sum(lab.values()), "positive;", args.mode, flush=True)


def splits_for(seed):
    sp = stratified_case_level_split(elig, lab, 0.70, 0.15, seed); return {k: [c for c in elig if sp[c] == k] for k in ("train", "val", "test")}


def cat_rows(pats): return np.concatenate([rows_of[c] for c in pats])
def seg_of(pats): return np.repeat(np.arange(len(pats)), [len(rows_of[c]) for c in pats])


def const_val_loss(ytr, yva, pw):
    """val loss of the best CONSTANT predictor fitted on train (reference: 'learned nothing')."""
    zs = torch.linspace(-8, 8, 801); ytr_t = torch.tensor(ytr, dtype=torch.float32); sp = nn.functional.softplus
    tr = (pw * ytr_t[None] * sp(-zs[:, None]) + (1 - ytr_t[None]) * sp(zs[:, None])).mean(1); z = zs[tr.argmin()]
    yv = torch.tensor(yva, dtype=torch.float32); return float((pw * yv * sp(-z) + (1 - yv) * sp(z)).mean())


def patient_mean(p, seg, n): return np.bincount(seg, weights=p, minlength=n) / np.bincount(seg, minlength=n)


def safe_auc(y, s):
    y = np.asarray(y); return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def fit_linear(tr_rows, tr_y, va_rows, va_y, va_seg, va_py, te_rows=None, te_seg=None, te_py=None, va_clean=None, seed=0, epochs=4, bs=64, lr=1e-3, every=0.25):
    """linear head on frozen embeddings; returns one dict per eval point (every 0.25 epoch)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    pw = pos_weight(tr_y); lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev, dtype=torch.float32))
    ytr = torch.tensor(tr_y, dtype=torch.float32, device=dev); yva = torch.tensor(va_y, dtype=torch.float32, device=dev)
    m = nn.Linear(1536, 1).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    n_b = int(np.ceil(len(tr_rows) / bs)); n_ev = round(1 / every); ev = {max(1, round(n_b * k / n_ev)): k / n_ev for k in range(1, n_ev + 1)}
    out, trr = [], torch.from_numpy(tr_rows).to(dev)

    def logits(rows):
        with torch.no_grad(): return torch.cat([m(E[torch.from_numpy(rows[i:i + 8192]).to(dev)].float()).squeeze(1) for i in range(0, len(rows), 8192)])
    cv = const_val_loss(tr_y, va_y, pw)
    for ep in range(epochs):
        m.train(); perm = rng.permutation(len(tr_rows)); tl = nb = 0
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(np.sort(perm[i:i + bs])).to(dev); loss = lf(m(E[trr[b]].float()).squeeze(1), ytr[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl += loss.item(); nb += 1
            if nb in ev:
                m.eval(); lv = logits(va_rows); p = torch.sigmoid(lv).cpu().numpy()
                r = dict(epoch=ep + ev[nb], train_loss=tl / nb, val_loss=lf(lv, yva).item(), const_val_loss=cv, val_patch_auc=safe_auc(va_y, p), val_patient_auc=safe_auc(va_py, patient_mean(p, va_seg, len(va_py))))
                if va_clean is not None: r["val_patch_auc_clean"] = safe_auc(va_clean, p)
                if te_rows is not None: r["test_patient_auc"] = safe_auc(te_py, patient_mean(torch.sigmoid(logits(te_rows)).cpu().numpy(), te_seg, len(te_py)))
                out.append(r); m.train()
    return out


# ---------------- ABMIL on frozen embeddings (same architecture/optimiser as scripts/egfr_prof_mil.py, din=1536)
class ABMIL(nn.Module):
    def __init__(s, din=1536, h=256, drop=0.25):
        super().__init__(); s.fc = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop))
        s.a, s.b, s.w, s.cls = nn.Linear(h, 128), nn.Linear(h, 128), nn.Linear(128, 1), nn.Linear(h, 1)

    def parts(s, x):
        h = s.fc(x); a = s.w(torch.tanh(s.a(h)) * torch.sigmoid(s.b(h))).squeeze(1).softmax(0); return a, h

    def forward(s, x):
        a, h = s.parts(x); return s.cls((a[:, None] * h).sum(0, keepdim=True)).squeeze()


class Bags:
    def __init__(s, tr):
        r = torch.from_numpy(cat_rows(tr)).to(dev); x = E[r].float(); s.mu, s.sd = x.mean(0), x.std(0).clamp_min(1e-6); del x

    def get(s, c): return (E[torch.from_numpy(rows_of[c]).to(dev)].float() - s.mu) / s.sd


def abmil_fit(S, ylab, seed, max_epochs=30, patience=None, log=None):
    """S: dict train/val/test of patient lists, ylab: dict patient -> label (train/val labels used for training/selection).  patience=None -> run all epochs, log curve."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); bg = Bags(S["train"]); m = ABMIL().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-2)
    pw = pos_weight([ylab[c] for c in S["train"]]); lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev, dtype=torch.float32)); T = lambda v: torch.tensor(float(v), device=dev)
    cache = {c: bg.get(c) for c in S["train"] + S["val"] + S["test"]}
    best, left, state, curve = 1e9, patience, None, []
    ev_loss = lambda ps: float(np.mean([lf(m(cache[c]), T(ylab[c])).item() for c in ps]))
    for ep in range(1, max_epochs + 1):
        m.train()
        for i in rng.permutation(len(S["train"])):
            c = S["train"][i]; opt.zero_grad(); lf(m(cache[c]), T(ylab[c])).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = ev_loss(S["val"])
            if log is not None:
                sc = lambda ps: np.array([torch.sigmoid(m(cache[c])).item() for c in ps])
                curve.append(dict(epoch=ep, train_loss=ev_loss(S["train"]), val_loss=vl, val_auc=safe_auc([ylab[c] for c in S["val"]], sc(S["val"])),
                                  test_auc=safe_auc([lab[c] for c in S["test"]], sc(S["test"]))))
        if vl < best: best, left, state = vl, patience, copy.deepcopy(m.state_dict())
        elif patience is not None:
            left -= 1
            if left <= 0: break
    if patience is not None: m.load_state_dict(state)
    m.eval(); return m, cache, curve


def append(path, rows):
    df = pd.DataFrame(rows); df.to_csv(path, mode="a", header=not path.exists(), index=False)


def done_keys(path, cols):
    return set(map(tuple, pd.read_csv(path)[cols].drop_duplicates().values.tolist())) if path.exists() else set()


SP = args.splits[:1] if args.smoke else args.splits; EP = 1 if args.smoke else args.epochs
if args.smoke: OUT = OUT / "smoke"; OUT.mkdir(exist_ok=True)
t0 = time.time()

# ================================================================= modes
if args.mode == "abmil_curve":
    path = OUT / "abmil_curve.csv"; dk = done_keys(path, ["run"])
    for seed in SP:
        run = seed - 42
        if (run,) in dk: continue
        S = splits_for(seed); _, _, cv = abmil_fit(S, lab, seed=1000 + run, max_epochs=3 if args.smoke else 30, log=True)
        append(path, [dict(run=run, **r) for r in cv]); print("abmil_curve split", seed, f"{time.time() - t0:.0f}s", flush=True)

elif args.mode == "shuffle":
    pl, pa = OUT / "shuffle_linear.csv", OUT / "shuffle_abmil.csv"; dl, da = done_keys(pl, ["run", "perm"]), done_keys(pa, ["run", "perm"])
    for seed in SP:
        run = seed - 42; S = splits_for(seed)
        for perm in range(1 if args.smoke else args.nperm):
            rng = np.random.default_rng(7000 + 10 * run + perm); pool = S["train"] + S["val"]; vals = rng.permutation([lab[c] for c in pool]); yl = {c: int(v) for c, v in zip(pool, vals)}; yl.update({c: lab[c] for c in S["test"]})
            if (run, perm) not in dl:
                tr, va, te = cat_rows(S["train"]), cat_rows(S["val"]), cat_rows(S["test"])
                ytr = np.concatenate([np.full(len(rows_of[c]), yl[c], float) for c in S["train"]]); yva = np.concatenate([np.full(len(rows_of[c]), yl[c], float) for c in S["val"]])
                r = fit_linear(tr, ytr, va, yva, seg_of(S["val"]), [yl[c] for c in S["val"]], seed=run, epochs=EP)
                append(pl, [dict(run=run, perm=perm, **x) for x in r])
            if (run, perm) not in da:
                _, _, cv = abmil_fit(S, yl, seed=2000 + run, max_epochs=3 if args.smoke else 30, log=True)
                append(pa, [dict(run=run, perm=perm, **x) for x in cv])
            print("shuffle", seed, perm, f"{time.time() - t0:.0f}s", flush=True)

elif args.mode == "samplesize":
    path = OUT / "samplesize.csv"; dk = done_keys(path, ["run", "frac", "rep"])
    for seed in SP:
        run = seed - 42; S = splits_for(seed)
        for frac in (0.25, 0.5, 0.75):
            for rep in range(1 if args.smoke else args.reps):
                if (run, frac, rep) in dk: continue
                rng = np.random.default_rng(9000 + 100 * run + rep); sub = []
                for k in (0, 1):
                    pool = [c for c in S["train"] if lab[c] == k]; sub += list(rng.choice(pool, max(1, int(round(frac * len(pool)))), replace=False))
                tr = cat_rows(sub); ytr = np.concatenate([np.full(len(rows_of[c]), lab[c], float) for c in sub]); va = cat_rows(S["val"]); yva = np.concatenate([np.full(len(rows_of[c]), lab[c], float) for c in S["val"]])
                r = fit_linear(tr, ytr, va, yva, seg_of(S["val"]), [lab[c] for c in S["val"]], cat_rows(S["test"]), seg_of(S["test"]), [lab[c] for c in S["test"]], seed=run, epochs=EP)
                append(path, [dict(run=run, frac=frac, rep=rep, n_pos=sum(lab[c] for c in sub), n_train=len(sub), **x) for x in r]); print("samplesize", seed, frac, rep, f"{time.time() - t0:.0f}s", flush=True)

elif args.mode == "real":      # real EGFR labels, same code path as the other modes (const baseline, patient AUCs)
    path = OUT / "real_linear.csv"; dk = done_keys(path, ["run"])
    for seed in SP:
        run = seed - 42; S = splits_for(seed)
        if (run,) in dk: continue
        tr, va, te = cat_rows(S["train"]), cat_rows(S["val"]), cat_rows(S["test"]); ytr = np.concatenate([np.full(len(rows_of[c]), lab[c], float) for c in S["train"]]); yva = np.concatenate([np.full(len(rows_of[c]), lab[c], float) for c in S["val"]])
        r = fit_linear(tr, ytr, va, yva, seg_of(S["val"]), [lab[c] for c in S["val"]], te, seg_of(S["test"]), [lab[c] for c in S["test"]], seed=run, epochs=EP)
        append(path, [dict(run=run, **x) for x in r]); print("real", seed, f"{time.time() - t0:.0f}s", flush=True)

elif args.mode == "topk":
    path = OUT / "topk.csv"; dk = done_keys(path, ["run", "cond"])
    for seed in SP:
        run = seed - 42; S = splits_for(seed); m, cache, _ = abmil_fit(S, lab, seed=1000 + run, max_epochs=3 if args.smoke else 60, patience=10)
        conf = {}
        with torch.no_grad():
            for c in S["train"]:
                if lab[c] == 1: a, h = m.parts(cache[c]); conf[c] = (a * torch.sigmoid(m.cls(h)).squeeze(1)).cpu().numpy()
        va, te = cat_rows(S["val"]), cat_rows(S["test"]); yva = np.concatenate([np.full(len(rows_of[c]), lab[c], float) for c in S["val"]])
        for K, how in [(100, "all"), (50, "top"), (25, "top"), (10, "top"), (5, "top"), (25, "random"), (10, "random")]:
            cond = f"{how}{K}"
            if (run, cond) in dk: continue
            rng = np.random.default_rng(31 * run + K); tr_rows, tr_y = [], []
            for c in S["train"]:
                r = rows_of[c]
                if lab[c] == 0: tr_rows.append(r); tr_y.append(np.zeros(len(r)))
                else:
                    n = max(1, int(round(len(r) * K / 100)))
                    sel = np.argsort(-conf[c])[:n] if how != "random" else rng.choice(len(r), n, replace=False)
                    tr_rows.append(r[sel]); tr_y.append(np.ones(n))
            r = fit_linear(np.concatenate(tr_rows), np.concatenate(tr_y), va, yva, seg_of(S["val"]), [lab[c] for c in S["val"]], te, seg_of(S["test"]), [lab[c] for c in S["test"]], seed=run, epochs=EP)
            append(path, [dict(run=run, cond=cond, n_train_pos_patches=int(sum(len(x) for x, y in zip(tr_rows, tr_y) if y[0] == 1)), **x) for x in r]); print("topk", seed, cond, f"{time.time() - t0:.0f}s", flush=True)

elif args.mode == "synth":
    path = OUT / "synth.csv"; dk = done_keys(path, ["run", "teacher", "rho"])
    for tseed in (0, 1):
        g = torch.Generator().manual_seed(500 + tseed); w = torch.randn(1536, generator=g).to(dev); w /= w.norm()
        with torch.no_grad():
            s = torch.cat([(E[i:i + 20000].float() @ w) for i in range(0, len(E), 20000)]); s = (s - s.mean()) / s.std()
        cthr = torch.quantile(s[torch.randperm(len(s))[:200000].to(dev)], 0.80).item(); c_all = (s > cthr).cpu().numpy().astype(float)   # clean patch label: top 20 % of patches
        frac = {c: c_all[rows_of[c]].mean() for c in elig}; order = sorted(elig, key=lambda c: -frac[c]); npos = int(round(0.08 * len(elig))); py = {c: int(i < npos) for i, c in enumerate(order)}
        print(f"teacher {tseed}: clean-pos patch frac in synthetic-positive patients {np.mean([frac[c] for c in elig if py[c]]):.2f}, in negatives {np.mean([frac[c] for c in elig if not py[c]]):.2f}", flush=True)
        for seed in SP:
            run = seed - 42; sp = stratified_case_level_split(elig, py, 0.70, 0.15, seed); S = {k: [c for c in elig if sp[c] == k] for k in ("train", "val", "test")}
            for rho in ((0.0, 1.0) if args.smoke else (0.0, 0.25, 0.5, 0.75, 1.0)):
                if (run, tseed, rho) in dk: continue
                rng = np.random.default_rng(100 * run + tseed); lbl = lambda pats: np.concatenate([np.where(rng.random(len(rows_of[c])) < rho, py[c], c_all[rows_of[c]]) for c in pats])
                tr, va, te = cat_rows(S["train"]), cat_rows(S["val"]), cat_rows(S["test"]); ytr, yva = lbl(S["train"]), lbl(S["val"]); clean_va = c_all[va]
                r = fit_linear(tr, ytr, va, yva, seg_of(S["val"]), [py[c] for c in S["val"]], te, seg_of(S["test"]), [py[c] for c in S["test"]], va_clean=clean_va, seed=run, epochs=EP)
                append(path, [dict(run=run, teacher=tseed, rho=rho, n_pos_pat=sum(py[c] for c in S["train"]), noise_frac_train=float((ytr != c_all[tr]).mean()), **x) for x in r])
                print("synth", tseed, seed, rho, f"{time.time() - t0:.0f}s", flush=True)
print("DONE", args.mode, f"{time.time() - t0:.0f}s", flush=True)
