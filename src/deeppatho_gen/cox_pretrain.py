"""Cox (overall-survival) pretraining of a from-scratch CNN, to be transferred to the EGFR task.

Idea (the first author's suggestion for genes with little data): before learning EGFR, learn
the backbone on survival, for which every patient has a label, then reuse those weights.

How it works
  * the model is the same DeepPATHO-style twin-tower network (or Inception v3) as in the EGFR arms,
    with a single output that is read as a RISK SCORE (higher = worse survival)
  * every training step samples P patients and K patches per patient; a patient's risk is the MEAN of
    its K patch scores; the loss is the Cox negative partial log-likelihood over the P patients
    (Breslow risk sets, ties ignored), so patients are compared with each other inside the batch
  * only TRAIN patients of the chosen split are used (survival_labels.csv, split_<seed>); validation
    patients select the checkpoint by C-index; test patients are scored once at the end, so nothing
    from the EGFR test set is seen during pretraining
  * output: best_model.pt, backbone_init.pt (weights WITHOUT the output layer, to initialise the EGFR
    model), history.json, results.json (val/test C-index)

Usage:
    python -m deeppatho_gen.cox_pretrain --config configs/cox_pretrain/mma_split42.yaml
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from lifelines.utils import concordance_index
from torch.utils.data import DataLoader, Dataset, RandomSampler
from tqdm import tqdm

from .dataset import PatchPairDataset
from .diagnostics.fixed_validation import cap_patches_per_slide
from .model.backbone import DeepPATHOClassifier
from .model.inception_v3_baseline import InceptionV3Classifier
from .train import get_device, limit_cpu_threads

HEAD_PREFIX = {"mma": "head.", "inception": "net.fc."}


def cox_nll(risk: torch.Tensor, time_: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Negative Cox partial log-likelihood of one batch (risk set of i = patients with time >= t_i)."""
    order = torch.argsort(time_, descending=True)
    r, e = risk[order], event[order]
    log_risk_set = torch.logcumsumexp(r, dim=0)
    return -((r - log_risk_set) * e).sum() / e.sum().clamp_min(1.0)


def build_model(name: str) -> torch.nn.Module:
    if name == "mma":
        return DeepPATHOClassifier(num_classes=1)
    if name == "inception":
        return InceptionV3Classifier(num_classes=1, pretrained=False)
    raise ValueError(name)


def build_index(cfg: dict) -> pd.DataFrame:
    coords = pd.read_csv(cfg["patch_coords"])
    surv = pd.read_csv(cfg["survival"])
    surv = surv[surv.has_survival == 1][["case_id", "os_months", "os_event", f"split_{cfg['split_seed']}"]]
    surv = surv.rename(columns={f"split_{cfg['split_seed']}": "split"})
    df = coords.merge(surv, on="case_id", how="inner")
    return cap_patches_per_slide(df, cfg["max_patches_per_slide"], cfg["seed"])


class BagDataset(Dataset):
    """One item = K random patch pairs of one patient + that patient's survival time/event."""

    def __init__(self, index_df: pd.DataFrame, k: int):
        self.base = PatchPairDataset(index_df.assign(label=0.0), ["label"], augment=True)
        self.k = k
        df = self.base.df
        self.patients = sorted(df.case_id.unique())
        self.rows = {p: np.where(df.case_id.values == p)[0].tolist() for p in self.patients}
        one = df.drop_duplicates("case_id").set_index("case_id")
        self.time = one.os_months.to_dict()
        self.event = one.os_event.to_dict()

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, i):
        p = self.patients[i]
        rows = self.rows[p]
        pick = random.sample(rows, self.k) if len(rows) >= self.k else random.choices(rows, k=self.k)
        items = [self.base[j] for j in pick]
        return (torch.stack([it[0] for it in items]), torch.stack([it[1] for it in items]),
                torch.tensor(float(self.time[p])), torch.tensor(float(self.event[p])))


def fixed_eval_set(index_df: pd.DataFrame, k: int, seed: int) -> PatchPairDataset:
    """k fixed patches per patient (seeded) for validation / test scoring."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in index_df.groupby("case_id"):
        parts.append(g.iloc[rng.choice(len(g), size=min(k, len(g)), replace=False)])
    return PatchPairDataset(pd.concat(parts).assign(label=0.0), ["label"], augment=False)


@torch.no_grad()
def score_patients(model, ds: PatchPairDataset, device, batch_size=64, num_workers=4) -> pd.DataFrame:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    rows = []
    for local_t, global_t, _, meta in tqdm(loader, leave=False):
        r = model(local_t.to(device), global_t.to(device)).squeeze(1).cpu().numpy()
        rows += list(zip(meta["case_id"], r))
    s = pd.DataFrame(rows, columns=["case_id", "risk"]).groupby("case_id").risk.mean()
    one = ds.df.drop_duplicates("case_id").set_index("case_id")
    return pd.DataFrame({"risk": s, "time": one.loc[s.index, "os_months"], "event": one.loc[s.index, "os_event"]})


def c_index(sc: pd.DataFrame) -> float:
    return float(concordance_index(sc.time.values, -sc.risk.values, sc.event.values))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    limit_cpu_threads(cfg["torch_threads"])
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = get_device()
    out = Path(cfg["output_dir"]); out.mkdir(parents=True, exist_ok=True)

    idx = build_index(cfg)
    tr, va, te = (idx[idx.split == s] for s in ("train", "val", "test"))
    for name, d in (("train", tr), ("val", va), ("test", te)):
        one = d.drop_duplicates("case_id")
        print(f"{name}: {len(one)} patients, {int(one.os_event.sum())} deaths, {len(d)} patches", flush=True)

    P, K = cfg["patients_per_step"], cfg["patches_per_patient"]
    train_ds = BagDataset(tr, K)
    sampler = RandomSampler(train_ds, replacement=True, num_samples=cfg["steps_per_epoch"] * P)
    train_loader = DataLoader(train_ds, batch_size=P, sampler=sampler, num_workers=cfg["num_workers"],
                              pin_memory=(device.type == "cuda"), drop_last=True)
    val_ds = fixed_eval_set(va, cfg["val_patches_per_patient"], cfg["seed"])
    test_ds = fixed_eval_set(te, cfg["val_patches_per_patient"], cfg["seed"] + 1)

    model = build_model(cfg["model"]).to(device)
    print(f"model {cfg['model']}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    best, patience_left, history, start = -1.0, cfg["early_stopping_patience"], [], 0
    ck = out / "resume_checkpoint.pt"
    if ck.exists():
        c = torch.load(ck, map_location=device)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        best, patience_left, history, start = c["best"], c["patience_left"], c["history"], c["epoch"] + 1
        print(f"resumed at epoch {start}", flush=True)

    t0 = time.time()
    for epoch in range(start, cfg["max_epochs"]):
        model.train()
        losses, skipped = [], 0
        for local_t, global_t, t_, e_ in tqdm(train_loader, leave=False):
            if e_.sum() < 2:
                skipped += 1
                continue
            b, k = local_t.shape[:2]
            logits = model(local_t.flatten(0, 1).to(device), global_t.flatten(0, 1).to(device))
            risk = logits.view(b, k).mean(1)
            loss = cox_nll(risk, t_.to(device), e_.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        sc = score_patients(model, val_ds, device, num_workers=cfg["num_workers"])
        ci = c_index(sc)
        history.append({"epoch": epoch, "train_cox_loss": float(np.mean(losses)), "val_c_index": ci, "skipped_steps": skipped,
                        "elapsed_min": round((time.time() - t0) / 60, 1)})
        print(f"epoch {epoch:03d} train_cox_loss={np.mean(losses):.4f} val_C-index={ci:.4f} ({history[-1]['elapsed_min']} min)", flush=True)
        if ci > best:
            best, patience_left = ci, cfg["early_stopping_patience"]
            torch.save(model.state_dict(), out / "best_model.pt")
        else:
            patience_left -= 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "best": best, "patience_left": patience_left,
                    "history": history, "epoch": epoch}, ck)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        if patience_left <= 0:
            print("early stopping", flush=True)
            break

    model.load_state_dict(torch.load(out / "best_model.pt", map_location=device))
    val_c, test_c = c_index(score_patients(model, val_ds, device, num_workers=cfg["num_workers"])), \
        c_index(score_patients(model, test_ds, device, num_workers=cfg["num_workers"]))
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith(HEAD_PREFIX[cfg["model"]])}
    torch.save(sd, out / "backbone_init.pt")
    res = {"config": cfg, "n_epochs_run": len(history), "best_val_c_index": best, "val_c_index": val_c, "test_c_index": test_c,
           "n_backbone_tensors": len(sd)}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(f"\nDONE: val C-index {val_c:.3f} | test C-index {test_c:.3f} (0.5 = chance) | backbone saved: {out / 'backbone_init.pt'}", flush=True)


if __name__ == "__main__":
    main()
