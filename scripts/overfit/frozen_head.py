"""Step 1b + 2: linear head on FROZEN UNI2-h patch embeddings (same patients / patch labels / splits / pos_weight loss as scripts/patch_classifier_frozen.py).
Diagnostics per evaluation (every 0.25 epoch): val loss split by class and by patient, patch/patient ranking metrics, and "calibrated val loss" = val loss after refitting only
scale+bias of the logits on val itself (oracle, diagnostic only: if it does not rise, the rise is mis-scaled confidence, not worse ranking).
One-change-at-a-time regularisers: --lr --wd --dropout (on the embedding) --batch-size --balanced-frac. Checkpoint = lowest val loss (never test).
    PYTHONPATH=src python scripts/overfit/frozen_head.py --tag base  -> runs/overfit/frozen/<tag>/{curve,patient_val,scores}.csv"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split  # noqa: E402
from deeppatho_gen.weighting import balanced_ap, pos_weight  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--dropout", type=float, default=0.0)
ap.add_argument("--batch-size", type=int, default=64); ap.add_argument("--balanced-frac", type=float, default=0.0); ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--label-smooth", type=float, default=0.0, help="training targets y*(1-e)+e/2; every validation/test loss keeps hard labels")
ap.add_argument("--eval-every", type=float, default=0.25); ap.add_argument("--splits", nargs="+", type=int, default=[42, 43, 44, 45, 46])
args = ap.parse_args(); OUT = Path("runs/overfit/frozen") / args.tag; OUT.mkdir(parents=True, exist_ok=True); dev = torch.device("cuda")
D = torch.load("data/processed/uni2h_embeddings_egfr.pt", map_location="cpu", weights_only=False)
idx = pd.read_csv("data/processed/patch_cache/index.csv"); assert len(idx) == len(D["local_emb"]) and list(idx.case_id) == list(D["case_id"]) and list(idx.file_id) == list(D["file_id"])
man = pd.read_csv("data/raw/gdc_manifest.csv"); man["slide"] = man.file_name.str.split(".").str[0]; fid2slide = man.set_index("file_id").slide.to_dict()
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id"); chosen = {}
for c, g in idx.groupby("case_id"):
    fids = sorted(set(g.file_id)); prop = G.proper_slide_id.get(c, ""); chosen[c] = next((f for f in fids if fid2slide.get(f) == prop), fids[0])
idx = idx[[chosen[c] == f for c, f in zip(idx.case_id, idx.file_id)]]
elig = [c for c in sorted(chosen) if c in G.index and not np.isnan(G.binary_label[c])]; lab = {c: int(G.binary_label[c]) for c in elig}
rows_of = {c: g.index.values for c, g in idx.groupby("case_id")}
E = D["local_emb"].to(dev); ylab = torch.zeros(len(E), device=dev)
for c in elig: ylab[torch.from_numpy(rows_of[c]).to(dev)] = lab[c]


def logits(m, rows):
    with torch.no_grad(): return torch.cat([m(E[torch.from_numpy(rows[i:i + 8192]).to(dev)].float()).squeeze(1) for i in range(0, len(rows), 8192)])


def calibrated_loss(lg, y, pw):
    a = torch.ones((), device=dev, requires_grad=True); b = torch.zeros((), device=dev, requires_grad=True); x = lg.detach()
    o = torch.optim.LBFGS([a, b], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

    def cl():
        o.zero_grad(); v = F.binary_cross_entropy_with_logits(a * x + b, y, pos_weight=pw); v.backward(); return v
    o.step(cl)
    with torch.no_grad(): return F.binary_cross_entropy_with_logits(a * x + b, y, pos_weight=pw).item(), a.item(), b.item()


curve, pat, sc = [], [], []
for seed in args.splits:
    run = seed - 42; torch.manual_seed(1000 + run); rng = np.random.default_rng(1000 + run)
    sp = stratified_case_level_split(elig, lab, 0.70, 0.15, seed); S = {k: [c for c in elig if sp[c] == k] for k in ("train", "val", "test")}
    rw = {k: np.concatenate([rows_of[c] for c in S[k]]) for k in S}; tr, va = rw["train"], rw["val"]
    yt_ = {k: ylab[torch.from_numpy(rw[k]).to(dev)] for k in rw}; pw_eval = torch.tensor(pos_weight(yt_["train"].cpu().numpy()), device=dev, dtype=torch.float32)
    fr = args.balanced_frac; pw_train = torch.tensor((1 - fr) / fr, device=dev, dtype=torch.float32) if fr > 0 else pw_eval
    lf = nn.BCEWithLogitsLoss(pos_weight=pw_train)
    lin = nn.Linear(1536, 1).to(dev); m = nn.Sequential(nn.Dropout(args.dropout), lin) if args.dropout > 0 else lin
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=args.wd); B = args.batch_size; n_b = int(np.ceil(len(tr) / B)); n_ev = round(1 / args.eval_every)
    ev = {max(1, round(n_b * k / n_ev)): k / n_ev for k in range(1, n_ev + 1)}
    pos_r, neg_r = tr[ylab.cpu().numpy()[tr] == 1], tr[ylab.cpu().numpy()[tr] == 0]; k_pos = int(round(fr * B))
    cs_va = np.concatenate([[c] * len(rows_of[c]) for c in S["val"]]); best, bst = 1e9, None; tl = []
    for ep in range(args.epochs):
        m.train(); perm = rng.permutation(tr)
        if fr > 0: pp = np.concatenate([rng.permutation(pos_r) for _ in range(int(np.ceil(n_b * k_pos / len(pos_r))) + 1)]); pn = np.concatenate([rng.permutation(neg_r) for _ in range(int(np.ceil(n_b * (B - k_pos) / len(neg_r))) + 1)])
        for nb in range(1, n_b + 1):
            b_ = perm[(nb - 1) * B:nb * B] if fr <= 0 else np.r_[pp[(nb - 1) * k_pos:nb * k_pos], pn[(nb - 1) * (B - k_pos):nb * (B - k_pos)]]
            r = torch.from_numpy(np.sort(b_)).to(dev); loss = lf(m(E[r].float()).squeeze(1), ylab[r] * (1 - args.label_smooth) + 0.5 * args.label_smooth); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl.append(loss.detach())
            if nb in ev:
                m.eval(); lv = logits(m, va); y = yt_["val"]; per = F.binary_cross_entropy_with_logits(lv, y, pos_weight=pw_eval, reduction="none"); raw = F.binary_cross_entropy_with_logits(lv, y, reduction="none")
                vl = per.mean().item(); cal, ca, cb = calibrated_loss(lv, y, pw_eval); ynp = y.cpu().numpy(); p = torch.sigmoid(lv).cpu().numpy()
                tr_eval = F.binary_cross_entropy_with_logits(logits(m, tr), yt_["train"], pos_weight=pw_eval).item()
                pm = pd.Series(p).groupby(cs_va).mean(); yy = np.array([lab[c] for c in pm.index]); epf = ep + ev[nb]
                curve.append(dict(seed=seed, epoch=epf, train_loss=torch.stack(tl).mean().item(), train_loss_eval=tr_eval, val_loss=vl, val_loss_calibrated=cal, cal_scale=ca, cal_bias=cb,
                                  val_loss_pos_part=(per * y).sum().item() / len(y), val_loss_neg_part=(per * (1 - y)).sum().item() / len(y),
                                  val_bce_pos_mean=raw[y == 1].mean().item(), val_bce_neg_mean=raw[y == 0].mean().item(),
                                  val_patch_auc=roc_auc_score(ynp, p), val_patch_prauc_w=balanced_ap(ynp, p), val_patient_auc=roc_auc_score(yy, pm.values), val_patient_prauc_w=balanced_ap(yy, pm.values))); tl = []
                part = pd.Series(per.cpu().numpy()).groupby(cs_va).sum() / len(y)
                pat += [dict(seed=seed, epoch=epf, case=c, y=lab[c], loss_part=float(part[c]), mean_prob=float(pm[c])) for c in pm.index]
                if vl < best: best, bst = vl, ({k: v.clone() for k, v in m.state_dict().items()}, epf)
                m.train()
    for ck, state, epf in (("best_val_loss", bst[0], bst[1]), ("last", {k: v.clone() for k, v in m.state_dict().items()}, float(args.epochs))):
        m.load_state_dict(state); m.eval()
        for role in ("val", "test"):
            p = torch.sigmoid(logits(m, rw[role])).cpu().numpy(); cs = np.concatenate([[c] * len(rows_of[c]) for c in S[role]])
            sc.append(pd.DataFrame(dict(seed=seed, ckpt=ck, epoch=epf, role=role, case=cs, y=yt_[role].cpu().numpy().astype(int), score=p.astype(np.float32))))
    print(f"{args.tag} seed {seed}: best val loss {best:.3f} @ ep {bst[1]}  final val loss {curve[-1]['val_loss']:.3f}", flush=True)
pd.DataFrame(curve).to_csv(OUT / "curve.csv", index=False); pd.DataFrame(pat).to_csv(OUT / "patient_val.csv", index=False)
pd.concat(sc).to_csv(OUT / "scores.csv.gz", index=False); pd.Series(vars(args)).to_json(OUT / "args.json")
