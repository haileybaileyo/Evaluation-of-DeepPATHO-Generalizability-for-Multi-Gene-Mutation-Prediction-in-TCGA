"""Patch-level classifier on FROZEN UNI2-h embeddings (control for the full fine-tune, same patches / patient splits / labels / loss).
Question: does fine-tuning add anything at PATCH level beyond a head on frozen features?  Patch label = patient label (prof 10/30), BCE with pos_weight = n_neg/n_pos (train),
val loss + val patch ROC-AUC every 0.25 epoch (same logging as egfr_uni2h_ft2.py, comparable to runs/ft2/*/loss_curve.csv), best checkpoint by val loss, patient score = mean patch prob.
    PYTHONPATH=src python scripts/patch_classifier_frozen.py [--head linear|mlp] -> runs/patch_clf_frozen/<head>/{loss_curve,metrics_by_run}.csv"""
import argparse, copy, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.weighting import pos_weight  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--head", default="linear", choices=["linear", "mlp"]); ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch-size", type=int, default=64); ap.add_argument("--eval-every", type=float, default=0.25); ap.add_argument("--splits", nargs="+", type=int, default=[42, 43, 44, 45, 46])
ap.add_argument("--out", default=""); ap.add_argument("--save-scores", action="store_true", help="also save patch-level val/test scores (for patch-level FDR/balanced metrics)")
args = ap.parse_args(); OUT = Path(args.out) if args.out else Path("runs/patch_clf_frozen") / args.head; OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
D = torch.load("data/processed/uni2h_embeddings_egfr.pt", map_location="cpu", weights_only=False)
idx = pd.read_csv("data/processed/patch_cache/index.csv"); assert len(idx) == len(D["local_emb"]) and list(idx.case_id) == list(D["case_id"]) and list(idx.file_id) == list(D["file_id"]), "embedding rows != patch index"
man = pd.read_csv("data/raw/gdc_manifest.csv"); man["slide"] = man.file_name.str.split(".").str[0]; fid2slide = man.set_index("file_id").slide.to_dict()
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id"); chosen = {}   # same slide choice as egfr_uni2h_ft2.py
for c, g in idx.groupby("case_id"):
    fids = sorted(set(g.file_id)); prop = G.proper_slide_id.get(c, ""); chosen[c] = next((f for f in fids if fid2slide.get(f) == prop), fids[0])
idx = idx[[chosen[c] == f for c, f in zip(idx.case_id, idx.file_id)]]
elig = [c for c in sorted(chosen) if c in G.index and not np.isnan(G.binary_label[c])]; lab = {c: int(G.binary_label[c]) for c in elig}
rows_of = {c: g.index.values for c, g in idx.groupby("case_id")}
E = D["local_emb"].to(dev); ylab = torch.zeros(len(E), device=dev)
for c in elig: ylab[torch.from_numpy(rows_of[c]).to(dev)] = lab[c]
print(len(elig), "patients", flush=True)
curve = OUT / "loss_curve.csv"; resf = OUT / "metrics_by_run.csv"
for p in (curve, resf, OUT / "patch_scores.csv"): p.unlink(missing_ok=True)


def mk(): return (nn.Linear(1536, 1) if args.head == "linear" else nn.Sequential(nn.Linear(1536, 256), nn.ReLU(), nn.Dropout(0.25), nn.Linear(256, 1))).to(dev)


def logits(m, rows):
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 8192): out.append(m(E[torch.from_numpy(rows[i:i + 8192]).to(dev)].float()).squeeze(1))
    return torch.cat(out)


for seed in args.splits:
    run = seed - 42; torch.manual_seed(1000 + run); rng = np.random.default_rng(1000 + run)
    sp = stratified_case_level_split(elig, lab, 0.70, 0.15, seed); S = {k: [c for c in elig if sp[c] == k] for k in ("train", "val", "test")}
    rw = {k: np.concatenate([rows_of[c] for c in S[k]]) for k in S}; tr, va = rw["train"], rw["val"]
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(ylab[torch.from_numpy(tr).to(dev)].cpu().numpy()), device=dev, dtype=torch.float32))
    m = mk(); opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-2); n_b = int(np.ceil(len(tr) / args.batch_size)); n_ev = round(1 / args.eval_every)
    ev = {max(1, round(n_b * k / n_ev)): k / n_ev for k in range(1, n_ev + 1)}; best, bst = 1e9, None; yva = ylab[torch.from_numpy(va).to(dev)]
    for ep in range(args.epochs):
        m.train(); perm = rng.permutation(tr); tl = nb = 0
        for i in range(0, len(perm), args.batch_size):
            r = torch.from_numpy(np.sort(perm[i:i + args.batch_size])).to(dev); loss = lf(m(E[r].float()).squeeze(1), ylab[r]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl += loss.item(); nb += 1
            if nb in ev:
                m.eval(); lv = logits(m, va); vl = lf(lv, yva).item(); vauc = roc_auc_score(yva.cpu().numpy(), lv.cpu().numpy()); epf = ep + ev[nb]; m.train()
                pd.DataFrame([dict(run=run, epoch=epf, train_loss=tl / nb, val_loss=vl, val_patch_auc=vauc)]).to_csv(curve, mode="a", header=not curve.exists(), index=False)
                if vl < best: best, bst = vl, (copy.deepcopy(m.state_dict()), epf, vauc)
    m.load_state_dict(bst[0]); m.eval(); r = dict(run=run, best_epoch=bst[1], best_val_loss=best, best_val_patch_auc=bst[2])
    for k in ("val", "test"):                                   # patient score = mean patch prob (same as 'uni2h_ft_head'); also patch-level AUC on test
        p = torch.sigmoid(logits(m, rw[k])).cpu().numpy(); yp = ylab[torch.from_numpy(rw[k]).to(dev)].cpu().numpy(); r[f"{k}_patch_auc"] = roc_auc_score(yp, p); pos = 0; sc = []
        for c in S[k]: n = len(rows_of[c]); sc.append(p[pos:pos + n].mean()); pos += n
        r[f"{k}_patient_auc"] = roc_auc_score([lab[c] for c in S[k]], sc)
        if args.save_scores:
            cs = np.concatenate([[c] * len(rows_of[c]) for c in S[k]]); pd.DataFrame(dict(run=run, role=k, case=cs, y=yp.astype(int), score=p)).to_csv(OUT / "patch_scores.csv", mode="a", header=not (OUT / "patch_scores.csv").exists(), index=False)
    pd.DataFrame([r]).to_csv(resf, mode="a", header=not resf.exists(), index=False); print(r, flush=True)
