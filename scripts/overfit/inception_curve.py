"""Step 4 (prof 11/26: try a small model): Inception v3 (ImageNet-pretrained, all weights trained) with the SAME protocol as ft3 q2: seed 42, same patients / splits, the same 32 fresh patches per
training patient per epoch (same rng seeds), the same fixed <=64 validation patches per patient, batch 64, AdamW wd 1e-2, cosine + 5% linear warmup, flips/rot90, bf16, curves only.
Differences forced by the model: input resized to 299, BatchNorm in train mode while training, one lr for the whole network (1e-4, the value of the earlier Inception runs), dropout 0.5 before the head.
    PYTHONPATH=src python scripts/overfit/inception_curve.py -> runs/overfit/inception_cosine_1e-4/loss_curve.csv"""
import argparse, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.weighting import balanced_ap, pos_weight  # noqa: E402
from deeppatho_gen.model.inception_v3_baseline import InceptionV3Classifier  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--out", default="runs/overfit/inception_cosine_1e-4")
args = ap.parse_args(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True); dev = torch.device("cuda"); CACHE, P_, B = Path("data/processed/patch_cache"), 256, 64
idx = pd.read_csv(CACHE / "index.csv"); n_rows = len(idx)
man = pd.read_csv("data/raw/gdc_manifest.csv"); man["slide"] = man.file_name.str.split(".").str[0]; fid2slide = man.set_index("file_id").slide.to_dict()
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id"); chosen = {}
for c, g in idx.groupby("case_id"):
    fids = sorted(set(g.file_id)); prop = G.proper_slide_id.get(c, ""); chosen[c] = next((f for f in fids if fid2slide.get(f) == prop), fids[0])
idx = idx[[chosen[c] == f for c, f in zip(idx.case_id, idx.file_id)]]
elig = [c for c in sorted(chosen) if c in G.index and not np.isnan(G.binary_label[c])]; lab = {c: int(G.binary_label[c]) for c in elig}
rows_of = {c: g.index.values for c, g in idx.groupby("case_id")}
ylab = np.zeros(n_rows, np.float32); case_of = np.empty(n_rows, dtype=object)
for c in elig: ylab[rows_of[c]] = lab[c]; case_of[rows_of[c]] = c
ytr_t = torch.from_numpy(ylab)


class Batches(torch.utils.data.Dataset):
    def __init__(self, b): self.b, self.mm = b, None
    def __len__(self): return len(self.b)
    def __getitem__(self, i):
        if self.mm is None: self.mm = np.memmap(CACHE / "local.u8", dtype=np.uint8, mode="r", shape=(n_rows, P_, P_, 3))
        r = np.sort(self.b[i]); return torch.from_numpy(self.mm[r]), torch.from_numpy(r)


def loader(bs): return torch.utils.data.DataLoader(Batches(bs), batch_size=None, shuffle=False, num_workers=6, prefetch_factor=4)


def prep(x, train):
    x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    if train:
        if torch.rand(1).item() < .5: x = x.flip(-1)
        if torch.rand(1).item() < .5: x = x.flip(-2)
        x = torch.rot90(x, int(torch.randint(0, 4, (1,))), (-2, -1))
    return F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)


seed = args.seed; run = seed - 42; torch.manual_seed(1000 + run)
sp = stratified_case_level_split(elig, lab, 0.70, 0.15, seed); S = {k: [c for c in elig if sp[c] == k] for k in ("train", "val", "test")}
tr_rows = np.concatenate([rows_of[c] for c in S["train"]]); pw = pos_weight(ylab[tr_rows])
er = np.random.default_rng(4242 + run); va_rows = np.sort(np.concatenate([er.choice(rows_of[c], min(64, len(rows_of[c])), replace=False) for c in S["val"]]))
model = InceptionV3Classifier(num_classes=1, pretrained=True).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
lf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev)); rng_p = np.random.default_rng(777 + run); step = 0; total = None


def evaluate():
    model.eval(); lg, rs = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, r in loader([va_rows[i:i + B] for i in range(0, len(va_rows), B)]): lg.append(model(prep(x, False)).float().squeeze(1).cpu()); rs.append(r)
    lg, r = torch.cat(lg), torch.cat(rs).numpy(); y = ytr_t[r]; pwt = torch.tensor(pw, dtype=torch.float32); per = F.binary_cross_entropy_with_logits(lg, y, pos_weight=pwt, reduction="none")
    a, b = torch.ones((), requires_grad=True), torch.zeros((), requires_grad=True); o = torch.optim.LBFGS([a, b], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

    def cl():
        o.zero_grad(); v = F.binary_cross_entropy_with_logits(a * lg + b, y, pos_weight=pwt); v.backward(); return v
    o.step(cl)
    with torch.no_grad(): cal = F.binary_cross_entropy_with_logits(a * lg + b, y, pos_weight=pwt).item()
    pm = pd.DataFrame(dict(c=case_of[r], p=torch.sigmoid(lg).numpy())).groupby("c").p.mean(); yy = np.array([lab[c] for c in pm.index])
    return dict(val_loss=per.mean().item(), val_patch_auc=roc_auc_score(y.numpy(), lg.numpy()), val_patient_auc=roc_auc_score(yy, pm.values), val_patient_prauc_w=balanced_ap(yy, pm.values),
                val_loss_calibrated=cal, cal_scale=a.item(), val_loss_pos_part=(per * y).sum().item() / len(y), val_loss_neg_part=(per * (1 - y)).sum().item() / len(y))


path = OUT / "loss_curve.csv"; path.unlink(missing_ok=True)
for ep in range(args.epochs):
    t0 = time.time(); model.train()
    rows_ep = np.concatenate([rng_p.choice(rows_of[c], min(32, len(rows_of[c])), replace=False) for c in S["train"]])
    perm = np.random.default_rng(1000 * run + ep).permutation(rows_ep); bs = [perm[i:i + B] for i in range(0, len(perm), B)]; total = total or args.epochs * len(bs); w = int(0.05 * total); win = []
    for x, r in loader(bs):
        mult = (step + 1) / w if step < w else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min((step - w) / max(1, total - w), 1.0)))
        for g in opt.param_groups: g["lr"] = args.lr * mult
        x = prep(x, True)
        if len(r) < 2: continue                         # BatchNorm needs more than one sample
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = model(x).float().squeeze(1)
        loss = lf(lo, ytr_t[r].to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1; win.append(loss.item())
    v = evaluate(); row = dict(run=run, epoch=ep + 1.0, step=step, lr=opt.param_groups[0]["lr"], train_loss=float(np.mean(win)), **v)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"ep {ep + 1}: train {row['train_loss']:.4f} val {v['val_loss']:.4f} cal {v['val_loss_calibrated']:.4f} patch-AUC {v['val_patch_auc']:.3f} patient-AUC {v['val_patient_auc']:.3f} ({time.time() - t0:.0f}s)", flush=True)
(OUT / "done").write_text("ok")
