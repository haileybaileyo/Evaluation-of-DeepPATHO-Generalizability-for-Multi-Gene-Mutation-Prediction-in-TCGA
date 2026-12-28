"""Fast from-scratch EGFR training on the decoded patch cache (cache_patches.py), with switchable ingredients.

Same task, split logic (stratified_case_level_split on the `any EGFR` label), model classes and outputs as
egfr_stratified_train.py / inception_v3_egfr_train.py; what differs is (a) patches come from uint8 memmaps instead of .svs,
(b) bf16 autocast, (c) optional, config-selected changes:

  model.backbone: deeppatho_mma_scratch | inception_v3_scratch
  model.norm:     batch (default) | group          BatchNorm2d -> GroupNorm everywhere
  color_aug:      none | jitter | od               GPU colour augmentation (same params for the 20x and 5x patch of a pair)
  color_norm:     none | instance                 per-patch per-channel standardisation (train and eval)
  rot90:          bool                            random 90-degree rotations on top of flips
  sampler:        slide_capped (default, all cached rows/epoch) | patient_balanced (patches_per_patient random patches per patient, resampled every epoch)
  train_label:    any (default) | act_all         label used for the loss; evaluation also stores the `any` label
  site_holdout:   null | [TSS codes...]           test = these tissue-source sites (all patients), val/train split patient-level on the rest
  lr, weight_decay, dropout_scale, batch_size, max_epochs, early_stopping_patience, seed, split_seed, output_dir

    PYTHONPATH=src python -m deeppatho_gen.fast_train --config configs/fast/xyz.yaml
Resumable (resume_checkpoint.pt); a finished run has test_result.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .dataset import stratified_case_level_split
from .metrics import find_best_threshold, patch_level_metrics, slide_level_metrics
from .model.backbone import DeepPATHOClassifier
from .model.inception_v3_baseline import InceptionV3Classifier

CACHE = Path("data/processed/patch_cache")
P = 256


def to_groupnorm(m: nn.Module) -> nn.Module:
    for name, ch in list(m.named_children()):
        if isinstance(ch, nn.BatchNorm2d):
            c = ch.num_features
            g = next(g for g in (32, 16, 8, 4, 2, 1) if c % g == 0)
            setattr(m, name, nn.GroupNorm(g, c, affine=True))
        else:
            to_groupnorm(ch)
    return m


class Cache(Dataset):
    """batch-level dataset: __getitem__(array of row ids) -> uint8 tensors (B,P,P,3) x2."""

    def __init__(self, n):
        self.n, self.loc, self.glo = n, None, None

    def __len__(self):
        return self.n

    def __getitem__(self, ids):
        if self.loc is None:
            self.loc = np.memmap(CACHE / "local.u8", dtype=np.uint8, mode="r", shape=(self.n, P, P, 3))
            self.glo = np.memmap(CACHE / "global.u8", dtype=np.uint8, mode="r", shape=(self.n, P, P, 3))
        ids = np.sort(np.asarray(ids))  # sorted reads are friendlier to the page cache; labels are looked up by id below
        return torch.from_numpy(self.loc[ids]), torch.from_numpy(self.glo[ids]), torch.from_numpy(ids)


class BatchIter(torch.utils.data.Sampler):
    def __init__(self, fn, bs):
        self.fn, self.bs = fn, bs

    def __iter__(self):
        ids = self.fn()
        for i in range(0, len(ids), self.bs):
            yield ids[i:i + self.bs]

    def __len__(self):
        return (len(self.fn()) + self.bs - 1) // self.bs


def augment(l, g, cfg, gen):
    B = l.shape[0]; dev = l.device
    flip = lambda x, m, d: torch.where(m.view(-1, 1, 1, 1), x.flip(d), x)
    mh = torch.rand(B, device=dev, generator=gen) < .5; mv = torch.rand(B, device=dev, generator=gen) < .5
    l, g = flip(l, mh, -1), flip(g, mh, -1); l, g = flip(l, mv, -2), flip(g, mv, -2)
    if cfg.get("rot90"):
        k = int(torch.randint(0, 4, (1,), device=dev, generator=gen))  # batch-wise rotation (cheap, still random per step)
        l, g = torch.rot90(l, k, (-2, -1)), torch.rot90(g, k, (-2, -1))
    ca = cfg.get("color_aug", "none")
    if ca == "none":
        return l, g
    u = lambda a, shape=(B, 1, 1, 1): (torch.rand(shape, device=dev, generator=gen) * 2 - 1) * a
    if ca == "jitter":
        b, c, s = 1 + u(.2), 1 + u(.2), 1 + u(.2); gain = 1 + u(.05, (B, 3, 1, 1))
        def f(x):
            x = x * b
            m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * c + m
            gr = x.mean(1, keepdim=True); x = (x - gr) * s + gr
            return (x * gain).clamp(0, 1)
    else:  # od: scale / shift optical density per channel (an RGB-space stand-in for HED stain jitter)
        sc, sh = 1 + u(.2, (B, 3, 1, 1)), u(.05, (B, 3, 1, 1))
        f = lambda x: torch.exp(-(-torch.log(x.clamp_min(1 / 255)) * sc + sh).clamp_min(0)).clamp(0, 1)
    return f(l), f(g)


def inst_norm(x):
    m = x.mean((2, 3), keepdim=True); s = x.std((2, 3), keepdim=True).clamp_min(1e-3)
    return ((x - m) / s * 0.15 + 0.7).clamp(0, 1)  # fixed target mean/std so downstream [0,1] input convention holds


def prep(l, g, cfg, train, gen):
    l = l.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255; g = g.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255
    if train:
        l, g = augment(l, g, cfg, gen)
    if cfg.get("color_norm") == "instance":
        l, g = inst_norm(l), inst_norm(g)
    return l, g


def build_model(cfg):
    bb = cfg["model"]["backbone"]
    m = DeepPATHOClassifier(num_classes=1) if bb == "deeppatho_mma_scratch" else InceptionV3Classifier(num_classes=1, pretrained=False)
    if cfg["model"].get("norm", "batch") == "group":
        to_groupnorm(m)
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = Path(cfg["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"]); gen = torch.Generator(device="cuda"); gen.manual_seed(cfg["seed"])
    torch.set_num_threads(2)

    idx = pd.read_csv(CACHE / "index.csv")
    lab = pd.read_csv(cfg["labels"]).groupby("case_id")["EGFR"].max()
    cases = sorted(idx.case_id.unique()); y_any = {c: int(lab[c]) for c in cases}
    ho = cfg.get("site_holdout")
    if ho:
        tss = {c: c.split("-")[1] for c in cases}
        test_c = [c for c in cases if tss[c] in ho]; rest = [c for c in cases if tss[c] not in ho]
        tr_c, va_c = train_test_split(rest, test_size=0.18, stratify=[y_any[c] for c in rest], random_state=cfg["split_seed"])
        split = {**{c: "train" for c in tr_c}, **{c: "val" for c in va_c}, **{c: "test" for c in test_c}}
    else:
        split = stratified_case_level_split(cases, y_any, cfg["train_frac"], cfg["val_frac"], cfg["split_seed"])
    idx["split"] = idx.case_id.map(split); idx["label_any"] = idx.case_id.map(y_any)
    if cfg.get("train_label", "any") == "act_all":
        act = pd.read_csv("data/raw/egfr_variants/act_all.csv").set_index("case_id").EGFR
        idx["label"] = idx.case_id.map(lambda c: int(act.get(c, 0)))
    else:
        idx["label"] = idx.label_any
    summ = idx.groupby("split").agg(patients=("case_id", "nunique"), patches=("row_id", "size"), pos_patches=("label", "sum"))
    print(summ, flush=True); summ.to_csv(out / "split_summary.csv")
    rows = {k: idx.index[idx.split == k].values for k in ("train", "val", "test")}
    ylab = idx.label.values.astype(np.float32)
    by_pat = {c: g.index.values for c, g in idx[idx.split == "train"].groupby("case_id")}

    n = len(idx); ds = Cache(n); nw = cfg.get("num_workers", 6)
    bs = cfg["batch_size"]

    def train_ids():
        if cfg.get("sampler", "slide_capped") == "patient_balanced":
            K = cfg["patches_per_patient"]
            ids = np.concatenate([rng.choice(v, K, replace=len(v) < K) for v in by_pat.values()])
        else:
            ids = rows["train"].copy()
        return rng.permutation(ids)

    mk = lambda fn: DataLoader(ds, batch_size=None, sampler=BatchIter(fn, bs), num_workers=nw, pin_memory=True, persistent_workers=False, prefetch_factor=4)
    ev = lambda r: mk(lambda: np.sort(r))
    model = build_model(cfg).cuda()
    print(f"model params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, norm={cfg['model'].get('norm', 'batch')}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    ytr = idx.label.values[rows["train"]]; pw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device="cuda"), reduction="none")
    print(f"pos_weight {pw:.3f}", flush=True)

    def run(loader, train):
        model.train(train); tot, nb = 0.0, 0; recs = []
        with torch.set_grad_enabled(train):
            for l, g, ids in loader:
                ids_np = ids.numpy(); y = torch.from_numpy(ylab[ids_np]).cuda().unsqueeze(1)
                l, g = prep(l, g, cfg, train, gen)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit = model(l, g)
                loss = lossf(logit.float(), y).mean()
                if train:
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                tot += loss.item(); nb += 1
                recs.append(pd.DataFrame({"row_id": ids_np, "prob": torch.sigmoid(logit.float())[:, 0].detach().cpu().numpy()}))
        df = pd.concat(recs).merge(idx[["row_id", "file_id", "case_id", "label", "label_any"]], on="row_id")
        return tot / max(nb, 1), df

    best, left, hist, ep0 = float("inf"), cfg["early_stopping_patience"], [], 0
    rp = out / "resume_checkpoint.pt"
    if rp.exists():
        ck = torch.load(rp, map_location="cuda"); model.load_state_dict(ck["m"]); opt.load_state_dict(ck["o"])
        best, left, ep0 = ck["best"], ck["left"], ck["ep"] + 1; hist = json.loads((out / "history.json").read_text())
        print(f"resumed at epoch {ep0}", flush=True)
    t0 = time.time()
    for ep in range(ep0, cfg["max_epochs"]):
        trl, trdf = run(mk(train_ids), True); vl, vdf = run(ev(rows["val"]), False)
        vs, _ = slide_level_metrics(vdf[["file_id", "case_id", "prob", "label"]])
        hist.append({"epoch": ep, "train_loss": trl, "val_loss": vl, "val_slide_auc": vs["roc_auc"], "val_patch_auc": patch_level_metrics(vdf)["roc_auc"], "hours": (time.time() - t0) / 3600})
        (out / "history.json").write_text(json.dumps(hist, indent=1)); print(hist[-1], flush=True)
        if vl < best:
            best, left = vl, cfg["early_stopping_patience"]; torch.save(model.state_dict(), out / "best_model.pt")
        else:
            left -= 1
            if left <= 0:
                print("early stop", flush=True); break
        torch.save({"m": model.state_dict(), "o": opt.state_dict(), "best": best, "left": left, "ep": ep}, rp)

    model.load_state_dict(torch.load(out / "best_model.pt", map_location="cuda"))
    _, vdf = run(ev(rows["val"]), False); _, tdf = run(ev(rows["test"]), False)
    pthr = find_best_threshold(vdf.label.values, vdf.prob.values)
    vdf.groupby("file_id").agg(prob=("prob", "mean"), label=("label", "first"), label_any=("label_any", "first"), case_id=("case_id", "first")).reset_index().to_csv(out / "val_slide_scores.csv", index=False)  # for post-hoc threshold rules
    vsl = vdf.groupby("file_id").agg(prob=("prob", "mean"), label=("label", "first")); sthr = find_best_threshold(vsl.label.values, vsl.prob.values)
    tp = patch_level_metrics(tdf, threshold=pthr); ts, tsl = slide_level_metrics(tdf[["file_id", "case_id", "prob", "label"]], threshold=sthr)
    tdf.to_csv(out / "test_patch_scores.csv", index=False)
    sl = tdf.groupby("file_id").agg(prob=("prob", "mean"), label=("label", "first"), label_any=("label_any", "first"), case_id=("case_id", "first")).reset_index()
    sl.to_csv(out / "test_slide_scores.csv", index=False)
    pat = sl.groupby("case_id").agg(prob=("prob", "mean"), label=("label_any", "max"))
    auc_any = roc_auc_score(sl.label_any, sl.prob) if sl.label_any.nunique() == 2 else float("nan")
    res = {"config": cfg, "n_epochs_run": len(hist), "best_val_loss": best, "pos_weight": pw, "patch_threshold": pthr, "slide_threshold": sthr,
           "test_patch_metrics": tp, "test_slide_metrics": ts, "slide_auc_any_labels": auc_any,
           "patient_auc_any_labels": roc_auc_score(pat.label, pat.prob) if pat.label.nunique() == 2 else float("nan")}
    (out / "test_result.json").write_text(json.dumps(res, indent=2, default=float))
    print("TEST slide AUC (train label) %.3f | any-label slide AUC %.3f | patient AUC %.3f" % (ts["roc_auc"], auc_any, res["patient_auc_any_labels"]), flush=True)


if __name__ == "__main__":
    main()
