"""Frozen UNI2-h + linear head, validation only: does more patches per patient reduce overfitting, compared with more patients?
Same patients/splits/loss as frozen_head.py. Every setting gets the SAME number of optimizer steps (= 4 epochs of the full data), evaluated 16 times.
Subsets are nested per seed. Output: runs/overfit/patches_vs_patients/curve.csv
    PYTHONPATH=src python scripts/overfit/patches_vs_patients.py"""
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
src = Path("scripts/overfit/frozen_head.py").read_text()
import sys; sys.path.insert(0, "src")
from deeppatho_gen.dataset import stratified_case_level_split
from deeppatho_gen.weighting import balanced_ap, pos_weight
dev = torch.device("cuda"); OUT = Path("runs/overfit/patches_vs_patients"); OUT.mkdir(parents=True, exist_ok=True)
exec(src[src.index("D = torch.load"):src.index("def logits")])   # identical data loading / patient selection
curve = []
SETTINGS = [("patches", n, 1.0) for n in (10, 30, 100, 300)] + [("patients", 300, f) for f in (0.25, 0.5, 0.75)]
for wd in (0.01, 10.0):
    for seed in (42, 43, 44, 45, 46):
        sp = stratified_case_level_split(elig, lab, 0.70, 0.15, seed); tr_c = [c for c in elig if sp[c] == "train"]; va_c = [c for c in elig if sp[c] == "val"]
        va = np.concatenate([rows_of[c] for c in va_c]); yv = ylab[torch.from_numpy(va).to(dev)]; ynp = yv.cpu().numpy(); cs = np.concatenate([[c] * len(rows_of[c]) for c in va_c])
        full_tr = np.concatenate([rows_of[c] for c in tr_c]); pw_eval = torch.tensor(pos_weight(ylab[torch.from_numpy(full_tr).to(dev)].cpu().numpy()), device=dev, dtype=torch.float32)
        STEPS = 4 * int(np.ceil(len(full_tr) / 64)); marks = {round(STEPS * k / 16) for k in range(1, 17)}
        g = np.random.default_rng(777 + seed); order = {c: g.permutation(rows_of[c]) for c in tr_c}
        porder = {y: list(g.permutation([c for c in tr_c if lab[c] == y])) for y in (0, 1)}
        for kind, n, frac in SETTINGS:
            use = [c for y in (0, 1) for c in porder[y][:int(round(frac * len(porder[y])))]]
            tr = np.concatenate([order[c][:n] for c in use]); ytr = ylab[torch.from_numpy(tr).to(dev)]
            pw = torch.tensor(pos_weight(ytr.cpu().numpy()), device=dev, dtype=torch.float32); lf = nn.BCEWithLogitsLoss(pos_weight=pw)
            torch.manual_seed(1000 + seed - 42); rng = np.random.default_rng(1000 + seed - 42)
            m = nn.Linear(1536, 1).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd); buf = np.empty(0, int)
            for st in range(1, STEPS + 1):
                if len(buf) < 64: buf = np.r_[buf, rng.permutation(tr)]
                r = torch.from_numpy(np.sort(buf[:64])).to(dev); buf = buf[64:]
                loss = lf(m(E[r].float()).squeeze(1), ylab[r]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                if st in marks:
                    with torch.no_grad():
                        lv = m(E[torch.from_numpy(va).to(dev)].float()).squeeze(1); lt = m(E[torch.from_numpy(tr).to(dev)].float()).squeeze(1)
                        vl = F.binary_cross_entropy_with_logits(lv, yv, pos_weight=pw_eval).item(); tl = F.binary_cross_entropy_with_logits(lt, ytr, pos_weight=pw).item()
                    p = torch.sigmoid(lv).cpu().numpy(); pm = pd.Series(p).groupby(cs).mean(); yy = np.array([lab[c] for c in pm.index])
                    curve.append(dict(wd=wd, kind=kind, patches=n, patient_frac=frac, seed=seed, step=st, train_patients=len(use), train_pos=sum(lab[c] for c in use), train_patches=len(tr),
                                      train_loss=tl, val_loss=vl, val_patch_auc=roc_auc_score(ynp, p), val_patient_auc=roc_auc_score(yy, pm.values), val_patient_prauc_w=balanced_ap(yy, pm.values)))
        print("wd", wd, "seed", seed, "done", flush=True)
d = pd.DataFrame(curve); d.to_csv(OUT / "curve.csv", index=False)
rows = []
for (wd, n, f, s), x in d.groupby(["wd", "patches", "patient_frac", "seed"]):
    x = x.sort_values("step"); b = x.loc[x.val_loss.idxmin()]; l = x.iloc[-1]
    rows.append(dict(wd=wd, patches=n, patient_frac=f, seed=s, train_patients=l.train_patients, train_pos=l.train_pos, train_loss_final=l.train_loss, val_loss_min=b.val_loss, val_loss_final=l.val_loss,
                     patch_auc_at_min=b.val_patch_auc, patch_auc_final=l.val_patch_auc, patient_auc_at_min=b.val_patient_auc, patient_prauc_w_at_min=b.val_patient_prauc_w))
t = pd.DataFrame(rows); t.to_csv(OUT / "summary_by_seed.csv", index=False)
a = t.drop(columns="seed").groupby(["wd", "patient_frac", "patches"]).agg(["mean", "std"]).round(3); a.to_csv(OUT / "summary.csv")
for c in ["train_patients", "train_pos", "train_loss_final", "val_loss_min", "val_loss_final", "patch_auc_at_min", "patch_auc_final", "patient_auc_at_min", "patient_prauc_w_at_min"]: print(c); print(a[c].to_string())
