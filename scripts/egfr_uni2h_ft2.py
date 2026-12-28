"""[ft2 = overfitting experiments on top of egfr_uni2h_ft.py; defaults reproduce it except the extra logging]
NEW flags: --eval-every FRAC (validate every FRAC of an epoch, best checkpoint by val loss, also logs patch-level val ROC-AUC), --max-patches-per-slide N (resample N patches per training slide each epoch),
  --drop-path R (stochastic depth 0->R over the blocks; backbone in train() mode while training), --llrd D (layer-wise lr decay, top layer lr = --lr),
  --color-aug (per-patch brightness/contrast/saturation/channel-gain jitter on top of flips/rot90).
UNI2-h fine-tuning on 20x tumor patches (prof 10/30: "assume all patches of an EGFR-positive slide are positive, fine-tune, then MIL"), new labels WT vs E19del/L858R,
SAME 448 patients and fixed 70/15/15 patient splits (seeds 42-46) as the UNI v1 / UNI2-h-frozen / Inception runs. Per split (no leakage: only train patients update weights):
  1. last --blocks transformer blocks + final norm + linear head are trained on patch labels (= patient label), BCE with pos_weight = n_neg/n_pos, best epoch by val patch loss;
  2. slide score A "uni2h_ft_head" = mean patch probability; 3. the fine-tuned backbone re-embeds all 448 patients' patches, then ABMIL (as in egfr_camil.py) -> "uni2h_ft_abmil".
Threshold = weighted F1 on validation. Output runs/egfr_uni2h_ft/{metrics_by_run,scores}.csv (same columns as the other runs).
    PYTHONPATH=src python scripts/egfr_uni2h_ft.py [--splits 42] [--max-batches 20]  (smoke test)
"""
import argparse, copy, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.weighting import balanced_ap, balanced_auc, balanced_prf, pos_weight  # noqa: E402
from deeppatho_gen.cache_uni2_embeddings import load_uni2h  # noqa: E402
from deeppatho_gen.ft_utils import llrd_groups, set_drop_path  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", type=int, default=[42, 43, 44, 45, 46]); ap.add_argument("--out", default="runs/egfr_uni2h_ft")
ap.add_argument("--blocks", type=int, default=2, help="number of last transformer blocks to fine-tune"); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--head-lr", type=float, default=1e-3); ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--full", action="store_true", help="prof 11/05: train ALL backbone parameters (initialised from the pretrained UNI2-h), with gradient checkpointing; overrides --blocks")
ap.add_argument("--eval-every", type=float, default=1.0); ap.add_argument("--max-patches-per-slide", type=int, default=0); ap.add_argument("--color-aug", action="store_true"); ap.add_argument("--drop-path", type=float, default=0.0); ap.add_argument("--llrd", type=float, default=1.0)
ap.add_argument("--max-batches", type=int, default=0, help="smoke test: batches per epoch / eval")
args = ap.parse_args(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
import os
if os.environ.get("FT2_MEM_FRACTION"): torch.cuda.set_per_process_memory_fraction(float(os.environ["FT2_MEM_FRACTION"]))  # smoke tests while another job runs: our process OOMs itself instead of squeezing the others
dev = torch.device("cuda"); CACHE, P_ = Path("data/processed/patch_cache"), 256

# ---------- patients, chosen (proper) slide, patches  (same logic as scripts/egfr_inception_ft.py)
idx = pd.read_csv(CACHE / "index.csv"); n_rows = len(idx)
man = pd.read_csv("data/raw/gdc_manifest.csv"); man["slide"] = man.file_name.str.split(".").str[0]; fid2slide = man.set_index("file_id").slide.to_dict()
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id")
chosen = {}
for c, g in idx.groupby("case_id"):
    fids = sorted(set(g.file_id)); prop = G.proper_slide_id.get(c, ""); chosen[c] = next((f for f in fids if fid2slide.get(f) == prop), fids[0])
idx = idx[[chosen[c] == f for c, f in zip(idx.case_id, idx.file_id)]]
Pall = sorted(c for c in chosen if c in G.index); yall = {c: G.binary_label[c] for c in Pall}
elig = [c for c in Pall if not np.isnan(yall[c])]; lab = {c: int(yall[c]) for c in elig}
rows_of = {c: g.index.values for c, g in idx.groupby("case_id")}
all_rows = np.sort(np.concatenate([rows_of[c] for c in elig]))
print(f"{len(elig)} patients ({sum(lab.values())} positive), {len(all_rows)} patches", flush=True)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


class Batches(torch.utils.data.Dataset):
    def __init__(self, batches): self.b, self.mm = batches, None
    def __len__(self): return len(self.b)
    def __getitem__(self, i):
        if self.mm is None: self.mm = np.memmap(CACHE / "local.u8", dtype=np.uint8, mode="r", shape=(n_rows, P_, P_, 3))
        r = np.sort(self.b[i]); return torch.from_numpy(self.mm[r]), torch.from_numpy(r)


def loader(rows, shuffle, seed=0):
    rows = np.asarray(rows); rows = np.random.default_rng(seed).permutation(rows) if shuffle else np.sort(rows)
    bs = [rows[i:i + args.batch_size] for i in range(0, len(rows), args.batch_size)]
    if args.max_batches: bs = bs[:args.max_batches]
    return torch.utils.data.DataLoader(Batches(bs), batch_size=None, shuffle=False, num_workers=6, prefetch_factor=4)


def prep(x, train):
    x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    if train:
        if torch.rand(1).item() < .5: x = x.flip(-1)
        if torch.rand(1).item() < .5: x = x.flip(-2)
        x = torch.rot90(x, int(torch.randint(0, 4, (1,))), (-2, -1))
        if args.color_aug:
            n = x.shape[0]; r = lambda a: (1 + (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * a)
            x = x * r(0.15) * (1 + (torch.rand(n, 3, 1, 1, device=x.device) * 2 - 1) * 0.05)  # brightness, per-channel gain
            m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * r(0.2) + m  # contrast
            g = x.mean(1, keepdim=True); x = (x - g) * r(0.2) + g  # saturation
            x = x.clamp(0, 1)
    return (F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) - mean) / std  # same preprocessing as cache_uni2_embeddings


def wf1_threshold(yt, s):
    best_t, best = 0.5, -1.0
    for t in np.unique(np.concatenate([[0.0, 1.0], s])):
        f = balanced_prf(yt, (s >= t).astype(int))[2]
        if f > best: best, best_t = f, float(t)
    return best_t


class ABMIL(nn.Module):  # identical to scripts/egfr_camil.py
    def __init__(s, din, h=256, drop=0.25):
        super().__init__(); s.fc = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop))
        s.a, s.b, s.w, s.cls = nn.Linear(h, 128), nn.Linear(h, 128), nn.Linear(128, 1), nn.Linear(h, 1)

    def forward(s, x):
        h = s.fc(x); a = s.w(torch.tanh(s.a(h)) * torch.sigmoid(s.b(h))).softmax(0)
        return s.cls((a * h).sum(0, keepdim=True)).squeeze()


def abmil_fit_predict(bags, y, tr, va, S, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n = sum(len(bags[i]) for i in tr); mu = sum(bags[i].float().sum(0) for i in tr) / n
    sd = (sum(((bags[i].float() - mu) ** 2).sum(0) for i in tr) / n).sqrt().clamp_min(1e-6); nz = lambda i: (bags[i].float() - mu) / sd
    m = ABMIL(bags[0].shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-2)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(y[tr]), dtype=torch.float32, device=dev))
    best, left, state = 1e9, 10, None
    for ep in range(60):
        m.train()
        for i in rng.permutation(tr): opt.zero_grad(); lf(m(nz(i)), torch.tensor(float(y[i]), device=dev)).backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = np.mean([lf(m(nz(i)), torch.tensor(float(y[i]), device=dev)).item() for i in va])
        if v < best: best, left, state = v, 10, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            left -= 1
            if left <= 0: break
    m.load_state_dict(state); m.eval()
    with torch.no_grad(): return np.array([torch.sigmoid(m(nz(i))).item() for i in S]), ep + 1


backbone = load_uni2h().to(dev)
if args.drop_path > 0: set_drop_path(backbone, args.drop_path)
for p in backbone.parameters(): p.requires_grad = False
train_mods = [backbone] if args.full else list(backbone.blocks[-args.blocks:]) + [backbone.norm]
snap = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}  # CPU copies: a full backbone does not fit twice on the GPU next to Adam states
init_state = [snap(m) for m in train_mods]
if args.full: backbone.set_grad_checkpointing(True)
head = nn.Linear(1536, 1).to(dev)
for m in train_mods:
    for p in m.parameters(): p.requires_grad = True
print("trainable backbone params (M):", sum(p.numel() for m in train_mods for p in m.parameters()) / 1e6, flush=True)


def forward(x):
    with torch.autocast("cuda", dtype=torch.bfloat16): f = backbone(x)
    return head(f.float()).squeeze(1), f


def embed(rows):
    backbone.eval(); out = torch.empty(len(rows), 1536, dtype=torch.float16); lg = torch.empty(len(rows)); pos = {int(r): i for i, r in enumerate(rows)}
    with torch.no_grad():
        for x, r in loader(rows, False):
            l, f = forward(prep(x, False)); ii = [pos[int(k)] for k in r]; out[ii] = f.float().cpu().half(); lg[ii] = l.float().cpu()
    return out, lg


res, scores = [], []
prev = OUT / "metrics_by_run.csv"
if prev.exists() and not args.max_batches: res = pd.read_csv(prev).to_dict("records"); scores = pd.read_csv(OUT / "scores.csv").to_dict("records")
done = {(r["method"], r["run"]) for r in res}
y_all = np.array([lab[c] for c in elig], float); ylab = np.zeros(n_rows, np.float32)
for c in elig: ylab[rows_of[c]] = lab[c]
ytr_t = torch.from_numpy(ylab)
for seed in args.splits:
    run = seed - 42
    if ("uni2h_ft_abmil", run) in done: continue
    t0 = time.time(); torch.manual_seed(1000 + run)
    for m, s in zip(train_mods, init_state): m.load_state_dict(s)
    nn.init.xavier_uniform_(head.weight); nn.init.zeros_(head.bias)
    sp = stratified_case_level_split(elig, lab, 0.70, 0.15, seed); S = {k: [c for c in elig if sp[c] == k] for k in ("train", "val", "test")}
    tr_rows = np.concatenate([rows_of[c] for c in S["train"]]); va_rows = np.concatenate([rows_of[c] for c in S["val"]])
    pw = pos_weight(ylab[tr_rows]); lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    bb_groups = llrd_groups(backbone, args.lr, args.llrd) if (args.llrd < 1 and args.full) else [dict(params=[p for m in train_mods for p in m.parameters()], lr=args.lr)]
    opt = torch.optim.AdamW(bb_groups + [dict(params=head.parameters(), lr=args.head_lr)], weight_decay=1e-2)
    best, bstate = 1e9, None; curve_path = OUT / "loss_curve.csv"; rng_p = np.random.default_rng(777 + run)
    n_ev = max(1, round(1 / args.eval_every))

    def validate():
        vl = nv = 0; lgs, ys = [], []; backbone.eval()
        with torch.no_grad():
            for x, r in loader(va_rows, False):
                lo = forward(prep(x, False))[0]; yb = ytr_t[r].to(dev); vl += lf(lo, yb).item(); nv += 1; lgs.append(lo.float().cpu()); ys.append(yb.cpu())
        lg_, y_ = torch.cat(lgs).numpy(), torch.cat(ys).numpy()
        if args.drop_path > 0: backbone.train()
        return vl / max(nv, 1), (roc_auc_score(y_, lg_) if len(set(y_)) > 1 else float("nan"))

    for ep in range(args.epochs):
        (backbone.train() if args.drop_path > 0 else backbone.eval()); te0 = time.time(); tl = nb = 0
        rows_ep = tr_rows if not args.max_patches_per_slide else np.concatenate([rng_p.choice(rows_of[c], min(args.max_patches_per_slide, len(rows_of[c])), replace=False) for c in S["train"]])
        n_b = int(np.ceil(len(rows_ep) / args.batch_size)); n_b = min(n_b, args.max_batches) if args.max_batches else n_b; ev_steps = {max(1, round(n_b * k / n_ev)): k / n_ev for k in range(1, n_ev + 1)}
        for x, r in loader(rows_ep, True, seed=1000 * run + ep):
            lo, _ = forward(prep(x, True)); loss = lf(lo, ytr_t[r].to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl += loss.item(); nb += 1
            if nb in ev_steps:
                vl, vauc = validate(); epf = ep + ev_steps[nb]
                print(f"split {seed} ep {epf:.2f}: train {tl / nb:.4f} val {vl:.4f} patch-val-AUC {vauc:.3f} ({time.time() - te0:.0f}s)", flush=True)
                if not args.max_batches: pd.DataFrame([dict(run=run, epoch=epf, train_loss=tl / nb, val_loss=vl, val_patch_auc=vauc)]).to_csv(curve_path, mode="a", header=not curve_path.exists(), index=False)
                if vl < best: best, bstate = vl, ([snap(m) for m in train_mods], copy.deepcopy(head.state_dict()), epf)
    assert bstate is not None, 'no validation point was reached (check --eval-every / --max-batches)'
    for m, s in zip(train_mods, bstate[0]): m.load_state_dict(s)
    head.load_state_dict(bstate[1]); ep_best = bstate[2]
    emb, lg = embed(all_rows if not args.max_batches else np.sort(np.concatenate([rows_of[c] for c in elig]))[:args.max_batches * args.batch_size])
    pos = {int(r): i for i, r in enumerate(all_rows if not args.max_batches else np.sort(np.concatenate([rows_of[c] for c in elig]))[:args.max_batches * args.batch_size])}
    prob = torch.sigmoid(lg).numpy(); have = lambda c: [pos[int(r)] for r in rows_of[c] if int(r) in pos]
    cases = S["val"] + S["test"]; hs = {c: float(np.mean(prob[have(c)])) if have(c) else 0.0 for c in cases}
    sv_h, st_h = np.array([hs[c] for c in S["val"]]), np.array([hs[c] for c in S["test"]]); yv, yt = np.array([lab[c] for c in S["val"]]), np.array([lab[c] for c in S["test"]])
    bags = [emb[have(c)].to(dev) if have(c) else torch.zeros(1, 1536, dtype=torch.float16, device=dev) for c in elig]; ci = {c: i for i, c in enumerate(elig)}
    tr_i, va_i, te_i = (np.array([ci[c] for c in S[k]]) for k in ("train", "val", "test"))
    sa, ep_mil = abmil_fit_predict(bags, y_all, tr_i, va_i, np.concatenate([va_i, te_i]), 1000 + run); sd_ = dict(zip(np.concatenate([va_i, te_i]), sa))
    sv_a, st_a = np.array([sd_[i] for i in va_i]), np.array([sd_[i] for i in te_i])
    for name, sv, st, ep_used in (("uni2h_ft_head", sv_h, st_h, ep_best), ("uni2h_ft_abmil", sv_a, st_a, ep_mil)):
        thr = wf1_threshold(yv, sv); pred = (st >= thr).astype(int)
        wp, wr, wf, _ = balanced_prf(yt, pred); pp, pr, pf, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
        r = dict(method=name, run=run, epochs=ep_used, n_test=len(yt), n_test_pos=int(yt.sum()), auc=roc_auc_score(yt, st), pr_auc=average_precision_score(yt, st), auc_w=balanced_auc(yt, st), pr_auc_w=balanced_ap(yt, st), thr=thr,
                 w_precision=wp, w_recall=wr, w_f1=wf, pos_precision=pp, pos_recall=pr, pos_f1=pf, flagged=pred.mean()); res.append(r)
        scores += [dict(method=name, run=run, case=c, group=G.group[c], role=role, score=float(s)) for role, cs, ss in (("val", S["val"], sv), ("test", S["test"], st)) for c, s in zip(cs, ss)]
        print(f"== split {seed} {name}: auc {r['auc']:.3f} pr {r['pr_auc']:.3f} posR {pr:.2f} posP {pp:.2f} thr {thr:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if not args.max_batches: pd.DataFrame(res).to_csv(OUT / "metrics_by_run.csv", index=False); pd.DataFrame(scores).to_csv(OUT / "scores.csv", index=False)
    del bags, emb; torch.cuda.empty_cache()
R = pd.DataFrame(res); cols = ["auc", "pr_auc", "w_f1", "pos_precision", "pos_recall", "pos_f1", "flagged"]
pd.set_option("display.width", 200); print(R.groupby("method")[cols].mean().round(3).to_string()); print(R.groupby("method")[cols].std().round(3).to_string())
