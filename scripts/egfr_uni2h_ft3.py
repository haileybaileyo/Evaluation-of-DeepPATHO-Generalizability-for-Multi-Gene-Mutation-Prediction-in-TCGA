"""[ft3 = re-tuning (prof 11/19: val loss must go down and converge, learning curves, lr decay/momentum, positives in every batch). Built on ft2; with default flags it behaves like ft2
 except for the richer log. NEW flags: --sched cosine|const, --warmup-frac, --min-lr-frac (cosine annealing with linear warmup, per step), --optim adamw|sgd (+ --momentum, --wd),
 --balanced-frac F (every batch has a fraction F of positive-patient patches; BCE pos_weight becomes (1-F)/F so the expected class balance is unchanged; val loss ALWAYS uses the
 original n_neg/n_pos pos_weight so it stays comparable with earlier runs), --select val_loss|patient_auc|last (checkpoint rule), --curve-only (training curves only, skip re-embedding+ABMIL),
 --log-test (log test loss/AUC in the curve; for looking only, never used for selection), --lr-range LO HI --range-steps N (LR range test: backbone lr rises exponentially, logs train loss).
 Curve columns: run,epoch,step,lr,train_loss(window mean),val_loss,val_patch_auc,val_patient_auc,val_patient_prauc_w[,test_*].
[ft2 description follows]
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
import argparse, copy, math, sys, time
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
ap.add_argument("--sched", default="const", choices=["const", "cosine"]); ap.add_argument("--warmup-frac", type=float, default=0.0); ap.add_argument("--min-lr-frac", type=float, default=0.01)
ap.add_argument("--optim", default="adamw", choices=["adamw", "sgd"]); ap.add_argument("--momentum", type=float, default=0.9); ap.add_argument("--wd", type=float, default=-1.0, help="default 1e-2 (adamw) / 1e-4 (sgd)")
ap.add_argument("--lora-rank", type=int, default=0, help="LoRA on attn.qkv and attn.proj of every block (backbone weights frozen; --lr is the LoRA lr)")
ap.add_argument("--l2sp", type=float, default=0.0, help="with --full: after every step pull backbone weights toward the pretrained ones, w <- w + min(1, lr_now*A)*(w0 - w); replaces weight decay on the backbone")
ap.add_argument("--head-wd", type=float, default=-1.0, help="weight decay of the linear head only (default: same as --wd)"); ap.add_argument("--accum", type=int, default=1, help="gradient accumulation: one optimizer step per N micro-batches of --batch-size (effective batch = N x batch-size, same GPU memory; ViT has no batch norm)"); ap.add_argument("--balanced-frac", type=float, default=0.0); ap.add_argument("--select", default="val_loss", choices=["val_loss", "patient_auc", "last"])
ap.add_argument("--eval-max-per-patient", type=int, default=0, help="curve evaluation on a FIXED random subset of at most N patches per val/test patient (0 = all patches); the final ABMIL stage always uses all patches")
ap.add_argument("--curve-only", action="store_true"); ap.add_argument("--log-test", action="store_true"); ap.add_argument("--lr-range", nargs=2, type=float, default=None); ap.add_argument("--range-steps", type=int, default=300)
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


def loader_b(bs):
    return torch.utils.data.DataLoader(Batches(bs), batch_size=None, shuffle=False, num_workers=6, prefetch_factor=4)


def make_batches(rows, seed):
    rng = np.random.default_rng(seed); rows = np.asarray(rows); B = args.batch_size; n_ = int(np.ceil(len(rows) / B))
    if args.balanced_frac <= 0:
        perm = rng.permutation(rows); return [perm[i:i + B] for i in range(0, len(perm), B)]
    pos, neg = rows[ylab[rows] == 1], rows[ylab[rows] == 0]; k = max(1, int(round(args.balanced_frac * B))); nk = B - k
    pp, pq, np_, ptr = rng.permutation(pos), 0, rng.permutation(neg), 0; out = []
    for _ in range(n_):
        if pq + k > len(pp): pp = np.concatenate([pp[pq:], rng.permutation(pos)]); pq = 0
        pb = pp[pq:pq + k]; pq += k
        if ptr + nk > len(np_): np_ = rng.permutation(neg); ptr = 0
        out.append(np.concatenate([pb, np_[ptr:ptr + nk]])); ptr += nk
    return out


def lr_mult(step, total):
    w = int(args.warmup_frac * total)
    if w > 0 and step < w: return (step + 1) / w
    if args.sched == "const": return 1.0
    prog = (step - w) / max(1, total - w); return args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))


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
if args.lora_rank > 0:
    assert not args.full and args.llrd == 1.0


    class LoRALinear(nn.Module):                      # frozen base + trainable low-rank update B(A(x)); B starts at zero -> the model starts exactly at the pretrained one
        def __init__(s, base, r):
            super().__init__(); s.base = base; s.A = nn.Linear(base.in_features, r, bias=False); s.B = nn.Linear(r, base.out_features, bias=False); nn.init.zeros_(s.B.weight)

        def forward(s, x): return s.base(x) + s.B(s.A(x))


    torch.manual_seed(1234)
    for blk in backbone.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, args.lora_rank); blk.attn.proj = LoRALinear(blk.attn.proj, args.lora_rank)
    backbone.to(dev); lora_params = [p for m_ in backbone.modules() if isinstance(m_, LoRALinear) for l_ in (m_.A, m_.B) for p in l_.parameters()]
train_mods = [backbone] if (args.full or args.lora_rank > 0) else (list(backbone.blocks[len(backbone.blocks) - args.blocks:]) + [backbone.norm] if args.blocks > 0 else [])      # --blocks 0 = head only
snap = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}  # CPU copies: a full backbone does not fit twice on the GPU next to Adam states
init_state = [snap(m) for m in train_mods]
if args.full or args.lora_rank > 0: backbone.set_grad_checkpointing(True)
head = nn.Linear(1536, 1).to(dev)
bb_train = lora_params if args.lora_rank > 0 else [p for m in train_mods for p in m.parameters()]
for p in bb_train: p.requires_grad = True
print("trainable backbone params (M):", sum(p.numel() for p in bb_train) / 1e6, flush=True)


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
case_of = np.empty(n_rows, dtype=object)
for c in elig: case_of[rows_of[c]] = c
for seed in args.splits:
    run = seed - 42
    if ("uni2h_ft_abmil", run) in done: continue
    t0 = time.time(); torch.manual_seed(1000 + run)
    for m, s in zip(train_mods, init_state): m.load_state_dict(s)
    nn.init.xavier_uniform_(head.weight); nn.init.zeros_(head.bias)
    sp = stratified_case_level_split(elig, lab, 0.70, 0.15, seed); S = {k: [c for c in elig if sp[c] == k] for k in ("train", "val", "test")}
    tr_rows = np.concatenate([rows_of[c] for c in S["train"]]); va_rows = np.concatenate([rows_of[c] for c in S["val"]])
    pw_eval = pos_weight(ylab[tr_rows]); pw_train = ((1 - args.balanced_frac) / args.balanced_frac) if args.balanced_frac > 0 else pw_eval
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw_train, device=dev))                      # training loss
    bb_groups = llrd_groups(backbone, args.lr, args.llrd) if (args.llrd < 1 and args.full) else [dict(params=bb_train, lr=args.lr)]
    gs = bb_groups + [dict(params=head.parameters(), lr=args.head_lr)]; wd = args.wd if args.wd >= 0 else (1e-2 if args.optim == "adamw" else 1e-4)
    if args.head_wd >= 0: gs[-1]["weight_decay"] = args.head_wd
    opt = torch.optim.AdamW(gs, weight_decay=wd) if args.optim == "adamw" else torch.optim.SGD(gs, momentum=args.momentum, weight_decay=wd)
    for g in opt.param_groups: g["base_lr"] = g["lr"]
    ref = [p.detach().clone() for p in bb_train] if (args.full and bb_train) else []      # pretrained values (this run has just been restored to them)
    if args.l2sp > 0:
        assert args.full
        for g in opt.param_groups[:-1]: g["weight_decay"] = 0.0
    ref_norm = math.sqrt(sum(float(p.pow(2).sum()) for p in ref)) if ref else float("nan")
    curve_path = OUT / "loss_curve.csv"; rng_p = np.random.default_rng(777 + run); n_ev = max(1, round(1 / args.eval_every))
    te_rows = np.concatenate([rows_of[c] for c in S["test"]])
    if args.eval_max_per_patient > 0:                 # fixed subsets (same patches at every evaluation) -> comparable curves, much cheaper
        er = np.random.default_rng(4242 + run); cap_ = lambda cs: np.sort(np.concatenate([er.choice(rows_of[c], min(args.eval_max_per_patient, len(rows_of[c])), replace=False) for c in cs]))
        va_rows, te_rows = cap_(S["val"]), cap_(S["test"])
    if args.curve_only and (OUT / f"curve_done_{seed}").exists(): continue

    def evaluate(rows, cases):          # loss with the ORIGINAL pos_weight (comparable across runs), patch AUC, patient AUC / weighted PR-AUC of the mean patch probability
        backbone.eval(); lgs, rs = [], []
        with torch.no_grad():
            for x, r in loader(rows, False): lgs.append(forward(prep(x, False))[0].float().cpu()); rs.append(r.cpu())
        lg_, r_ = torch.cat(lgs), torch.cat(rs).numpy(); y_ = ytr_t[r_]
        loss = F.binary_cross_entropy_with_logits(lg_, y_, pos_weight=torch.tensor(pw_eval)).item()
        pr_ = torch.sigmoid(lg_).numpy(); df = pd.DataFrame(dict(c=case_of[r_], p=pr_)).groupby("c").p.mean(); yy = np.array([lab[c] for c in df.index]); pa = bap = float("nan")
        if len(set(yy)) > 1: pa = roc_auc_score(yy, df.values); bap = balanced_ap(yy, df.values)
        if args.drop_path > 0: backbone.train()
        pwt = torch.tensor(pw_eval); per = F.binary_cross_entropy_with_logits(lg_, y_, pos_weight=pwt, reduction="none")
        a_, b_ = torch.ones((), requires_grad=True), torch.zeros((), requires_grad=True); lb = torch.optim.LBFGS([a_, b_], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")
        def cl():                       # diagnostic only: refit scale + bias of the logits on these rows; if this stays flat while the loss rises, the rise is mis-scaled confidence
            lb.zero_grad(); v_ = F.binary_cross_entropy_with_logits(a_ * lg_ + b_, y_, pos_weight=pwt); v_.backward(); return v_
        lb.step(cl)
        with torch.no_grad(): cal = F.binary_cross_entropy_with_logits(a_ * lg_ + b_, y_, pos_weight=pwt).item()
        return dict(extra=dict(val_loss_calibrated=cal, cal_scale=a_.item(), val_loss_pos_part=(per * y_).sum().item() / len(y_), val_loss_neg_part=(per * (1 - y_)).sum().item() / len(y_)), loss=loss, patch_auc=(roc_auc_score(y_.numpy(), lg_.numpy()) if len(set(y_.numpy())) > 1 else float("nan")), patient_auc=pa, patient_prauc_w=bap)

    if args.lr_range:                   # ---- LR range test: backbone lr rises exponentially from LO to HI over N steps, head lr fixed, no validation
        lo_, hi_ = args.lr_range; N = args.range_steps; rows_ep = tr_rows if not args.max_patches_per_slide else np.concatenate([rng_p.choice(rows_of[c], min(args.max_patches_per_slide, len(rows_of[c])), replace=False) for c in S["train"]])
        bs_ = make_batches(rows_ep, 1000 * run)[:N]; ema = None; best_ema = 1e9; out_rows = []; (backbone.train() if args.drop_path > 0 else backbone.eval())
        for i, (x, r) in enumerate(loader_b(bs_)):
            lr_i = lo_ * (hi_ / lo_) ** (i / max(1, len(bs_) - 1))
            for g in opt.param_groups[:-1]: g["lr"] = lr_i
            lo, _ = forward(prep(x, True)); loss = lf(lo, ytr_t[r].to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); l_ = loss.item(); ema = l_ if ema is None else 0.9 * ema + 0.1 * l_
            best_ema = min(best_ema, ema); out_rows.append(dict(run=run, step=i, lr=lr_i, loss=l_, loss_ema=ema))
            if i % 10 == 0: print(f"range step {i} lr {lr_i:.2e} loss {l_:.4f} ema {ema:.4f}", flush=True)
            if not math.isfinite(l_) or (i > 30 and ema > 4 * best_ema): print("diverged -> stop", flush=True); break
        pd.DataFrame(out_rows).to_csv(OUT / f"lr_range_{seed}.csv", index=False); continue

    best_key, bstate, step, win, hist = None, None, 0, [], []; total_steps = None
    for ep in range(args.epochs):
        (backbone.train() if args.drop_path > 0 else backbone.eval()); te0 = time.time()
        rows_ep = tr_rows if not args.max_patches_per_slide else np.concatenate([rng_p.choice(rows_of[c], min(args.max_patches_per_slide, len(rows_of[c])), replace=False) for c in S["train"]])
        bs_ = make_batches(rows_ep, 1000 * run + ep)
        if args.max_batches: bs_ = bs_[:args.max_batches]
        n_b = len(bs_); total_steps = total_steps or args.epochs * int(np.ceil(n_b / args.accum)); ev_steps = {max(1, round(n_b * k / n_ev)): k / n_ev for k in range(1, n_ev + 1)}; nb = 0
        for x, r in loader_b(bs_):
            g0 = nb - nb % args.accum; n_grp = sum(len(b) for b in bs_[g0:g0 + args.accum])      # samples in this accumulation group -> gradient = mean over the effective batch
            if nb == g0:
                for g in opt.param_groups: g["lr"] = g["base_lr"] * lr_mult(step, total_steps)
                opt.zero_grad(set_to_none=True)
            lo, _ = forward(prep(x, True)); loss = lf(lo, ytr_t[r].to(dev)); (loss * (len(r) / n_grp)).backward(); win.append(loss.item()); nb += 1
            if nb % args.accum == 0 or nb == n_b:
                opt.step(); step += 1
                if args.l2sp > 0:
                    with torch.no_grad(): torch._foreach_lerp_(bb_train, ref, min(1.0, opt.param_groups[0]["lr"] * args.l2sp))
            if nb in ev_steps:
                v = evaluate(va_rows, None); epf = ep + ev_steps[nb]; row = dict(run=run, epoch=epf, step=step, lr=opt.param_groups[0]["lr"], train_loss=float(np.mean(win)), val_loss=v["loss"], val_patch_auc=v["patch_auc"],
                                                                                 val_patient_auc=v["patient_auc"], val_patient_prauc_w=v["patient_prauc_w"]); win = []
                row.update(v['extra'])
                if ref:
                    with torch.no_grad(): row['backbone_rel_change'] = math.sqrt(sum(float((p - q).pow(2).sum()) for p, q in zip(bb_train, ref))) / ref_norm
                if args.log_test: t_ = evaluate(te_rows, None); row.update(test_loss=t_["loss"], test_patch_auc=t_["patch_auc"], test_patient_auc=t_["patient_auc"], test_patient_prauc_w=t_["patient_prauc_w"])
                print(f"split {seed} ep {epf:.2f} lr {row['lr']:.2e}: train {row['train_loss']:.4f} val {v['loss']:.4f} patch-AUC {v['patch_auc']:.3f} patient-AUC {v['patient_auc']:.3f} ({time.time() - te0:.0f}s)", flush=True)
                hist.append(row)
                if not args.max_batches: pd.DataFrame([row]).to_csv(curve_path, mode="a", header=not curve_path.exists(), index=False)
                va_ = -1.0 if not math.isfinite(v["patient_auc"]) else v["patient_auc"]
                key = (-v["loss"],) if args.select == "val_loss" else ((va_, -v["loss"]) if args.select == "patient_auc" else (step,))
                if (best_key is None or key > best_key) and (args.select != "last" or step >= total_steps):
                    best_key, bstate = key, ([snap(m) for m in train_mods], copy.deepcopy(head.state_dict()), epf)
    assert bstate is not None or args.curve_only, 'no validation point was reached (check --eval-every / --max-batches)'
    if args.curve_only:
        H = pd.DataFrame(hist); b_ = H.loc[H.val_loss.idxmin()]; pd.DataFrame([dict(run=run, lr=args.lr, min_val_loss=H.val_loss.min(), epoch_of_min=b_.epoch, final_val_loss=H.val_loss.iloc[-1], final_train_loss=H.train_loss.iloc[-1],
            best_patient_auc=H.val_patient_auc.max(), final_patient_auc=H.val_patient_auc.iloc[-1])]).to_csv(OUT / "curve_summary.csv", mode="a", header=not (OUT / "curve_summary.csv").exists(), index=False)
        (OUT / f"curve_done_{seed}").write_text("ok"); continue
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
if not res: print("curve-only / range-test run finished (see loss_curve.csv, curve_summary.csv, lr_range_*.csv)"); sys.exit(0)
R = pd.DataFrame(res); cols = ["auc", "pr_auc", "w_f1", "pos_precision", "pos_recall", "pos_f1", "flagged"]
pd.set_option("display.width", 200); print(R.groupby("method")[cols].mean().round(3).to_string()); print(R.groupby("method")[cols].std().round(3).to_string())
