"""Inception v3 (torchvision, ImageNet-pretrained, fully fine-tuned) on 20x tumor patches, new labels: WT vs E19del/L858R (data/raw/egfr_prof/groups.csv),
SAME 448 patients and fixed 70/15/15 patient-level splits (seeds 42-46) as the UNI v1 / UNI2-h MIL runs. Every patch of a patient gets the patient's label
("assume all patches of a positive slide are positive", prof 10/30). Loss: BCE with pos_weight = n_neg/n_pos over the training patches (= sklearn 'balanced' ratio).
Slide score = mean patch probability; threshold = weighted F1 on validation. Output runs/egfr_inception/{metrics_by_run,scores}.csv (same columns as egfr_prof_mil.py).
    PYTHONPATH=src python scripts/egfr_inception_ft.py [--splits 42 43] [--max-batches 50]  (smoke test)
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.weighting import balanced_prf, pos_weight  # noqa: E402
from deeppatho_gen.model.inception_v3_baseline import InceptionV3Classifier  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", type=int, default=[42, 43, 44, 45, 46]); ap.add_argument("--out", default="runs/egfr_inception")
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--batch-size", type=int, default=64); ap.add_argument("--max-batches", type=int, default=0, help="smoke test: batches per epoch / eval")
args = ap.parse_args(); OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda"); CACHE, P_ = Path("data/processed/patch_cache"), 256

# ---------- patients, chosen (proper) slide, patches  (same logic as scripts/egfr_prof_mil.py)
idx = pd.read_csv(CACHE / "index.csv"); n_rows = len(idx)
man = pd.read_csv("data/raw/gdc_manifest.csv"); man["slide"] = man.file_name.str.split(".").str[0]; fid2slide = man.set_index("file_id").slide.to_dict()
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id")
chosen = {}
for c, g in idx.groupby("case_id"):
    fids = sorted(set(g.file_id)); prop = G.proper_slide_id.get(c, ""); chosen[c] = next((f for f in fids if fid2slide.get(f) == prop), fids[0])
idx = idx[[chosen[c] == f for c, f in zip(idx.case_id, idx.file_id)]]
Pall = sorted(c for c in chosen if c in G.index); yall = {c: G.binary_label[c] for c in Pall}
elig = [c for c in Pall if not np.isnan(yall[c])]; lab = {c: int(yall[c]) for c in elig}
rows_of = {c: g.index.values for c, g in idx.groupby("case_id")}  # index.csv row_id == positional row
print(f"{len(elig)} patients ({sum(lab.values())} positive), {sum(len(rows_of[c]) for c in elig)} patches", flush=True)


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


def prep(x, train, gen=None):
    x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    if train:
        if torch.rand(1).item() < .5: x = x.flip(-1)
        if torch.rand(1).item() < .5: x = x.flip(-2)
        x = torch.rot90(x, int(torch.randint(0, 4, (1,))), (-2, -1))
    return x.contiguous(memory_format=torch.channels_last)


def predict(model, rows):
    model.eval(); r_all, p_all = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, r in loader(rows, False):
            p_all.append(torch.sigmoid(model(prep(x, False)).float().squeeze(1)).cpu()); r_all.append(r)
    return torch.cat(r_all).numpy(), torch.cat(p_all).numpy()


def wf1_threshold(yt, s):
    best_t, best = 0.5, -1.0
    for t in np.unique(np.concatenate([[0.0, 1.0], s])):
        f = balanced_prf(yt, (s >= t).astype(int))[2]
        if f > best: best, best_t = f, float(t)
    return best_t


def slide_scores(model, cases):
    rr = np.concatenate([rows_of[c] for c in cases]); r, p = predict(model, rr)
    pm = dict(zip(r, p)); return np.array([np.mean([pm[i] for i in rows_of[c] if i in pm]) for c in cases])


res, scores = [], []
prev = pd.read_csv(OUT / "metrics_by_run.csv") if (OUT / "metrics_by_run.csv").exists() and not args.max_batches else pd.DataFrame()
if len(prev): res = prev.to_dict("records"); scores = pd.read_csv(OUT / "scores.csv").to_dict("records")
done = {r["run"] for r in res}
for seed in args.splits:
    run = seed - 42
    if run in done: continue
    t0 = time.time(); torch.manual_seed(1000 + run)
    sp = stratified_case_level_split(elig, lab, 0.70, 0.15, seed); S = {k: [c for c in elig if sp[c] == k] for k in ("train", "val", "test")}
    tr_rows = np.concatenate([rows_of[c] for c in S["train"]]); va_rows = np.concatenate([rows_of[c] for c in S["val"]])
    ylab = np.zeros(n_rows, np.float32)
    for c in elig: ylab[rows_of[c]] = lab[c]
    pw = pos_weight(ylab[tr_rows]); lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    model = InceptionV3Classifier(num_classes=1, pretrained=True).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr); best, left, state = 1e9, args.patience, None; ytr = torch.from_numpy(ylab)
    for ep in range(args.epochs):
        model.train(); te0 = time.time(); tl = 0.0; nb = 0
        for x, r in loader(tr_rows, True, seed=1000 * run + ep):
            with torch.autocast("cuda", dtype=torch.bfloat16): lo = model(prep(x, True)).float().squeeze(1)
            loss = lf(lo, ytr[r].to(dev)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl += loss.item(); nb += 1
        model.eval(); vl, nv = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, r in loader(va_rows, False): vl += lf(model(prep(x, False)).float().squeeze(1), ytr[r].to(dev)).item(); nv += 1
        vl /= max(nv, 1)
        print(f"split {seed} ep {ep + 1}: train {tl / nb:.4f} val {vl:.4f} ({time.time() - te0:.0f}s)", flush=True)
        if vl < best: best, left, state = vl, args.patience, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            left -= 1
            if left <= 0: break
    model.load_state_dict(state)
    sv, st = slide_scores(model, S["val"]), slide_scores(model, S["test"]); yv, yt = np.array([lab[c] for c in S["val"]]), np.array([lab[c] for c in S["test"]])
    thr = wf1_threshold(yv, sv); pred = (st >= thr).astype(int)
    wp, wr, wf, _ = balanced_prf(yt, pred); pp, pr, pf, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
    r = dict(method="inception", run=run, epochs=ep + 1, n_test=len(yt), n_test_pos=int(yt.sum()), auc=roc_auc_score(yt, st), pr_auc=average_precision_score(yt, st), thr=thr,
             w_precision=wp, w_recall=wr, w_f1=wf, pos_precision=pp, pos_recall=pr, pos_f1=pf, flagged=pred.mean()); res.append(r)
    scores += [dict(method="inception", run=run, case=c, group=G.group[c], role=role, score=float(s)) for role, cs, ss in (("val", S["val"], sv), ("test", S["test"], st)) for c, s in zip(cs, ss)]
    print(f"== split {seed}: auc {r['auc']:.3f} pr {r['pr_auc']:.3f} posR {pr:.2f} posP {pp:.2f} thr {thr:.3f} epochs {ep + 1} ({time.time() - t0:.0f}s)", flush=True)
    if not args.max_batches: pd.DataFrame(res).to_csv(OUT / "metrics_by_run.csv", index=False); pd.DataFrame(scores).to_csv(OUT / "scores.csv", index=False)
R = pd.DataFrame(res); cols = ["auc", "pr_auc", "w_f1", "pos_precision", "pos_recall", "pos_f1", "flagged"]
pd.set_option("display.width", 200); print(R[cols].mean().round(3).to_dict()); print(R[cols].std().round(3).to_dict())
