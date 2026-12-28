"""Figures that summarise the diagnostics of the EGFR from-scratch vs UNI experiments.

  reports/EGFR_fig1_training_diagnostics.png   loss curves + best validation loss vs a constant predictor
  reports/EGFR_fig2_model_and_site_diagnostics.png  A vs B per split, split shift, leave-hospital-out CV

    python scripts/plot_analysis_figures.py
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, "src")
from deeppatho_gen.egfr_stratified_train import build_index  # noqa: E402

MAROON, NAVY, GRAY, LIGHT = "#800000", "#1E2761", "#9CA3AF", "#E5E7EB"
SEEDS = [42, 43, 44, 45, 46]
HIST = {("mma", 42): "runs/egfr_stratified/mma_from_scratch_posweight", ("inception", 42): "runs/egfr_inception_v3/scratch",
        **{(m, s): f"runs/egfr_cv_scratch/{m}/split{s}" for m in ("mma", "inception") for s in (43, 44, 45, 46)}}
cfg = yaml.safe_load(open("configs/egfr_inception_v3/scratch_config.yaml"))

# constant-predictor validation loss per split (same weighted BCE as the training runs)
base = {}
for s in SEEDS:
    c = dict(cfg); c["split_seed"] = s
    idx = build_index(c)
    tr, va = idx[idx.split == "train"], idx[idx.split == "val"]
    w = (tr.label == 0).sum() / (tr.label == 1).sum(); p = float((va.label == 1).mean())
    q = np.linspace(0.01, 0.99, 981); f = -(w * p * np.log(q) + (1 - p) * np.log(1 - q))
    base[s] = {"const_q05": float(-(w * p * np.log(0.5) + (1 - p) * np.log(0.5))), "best_const": float(f.min())}
hist = {k: json.load(open(v + "/history.json")) for k, v in HIST.items()}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# ---------------- Figure 1
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=170)
for (m, col, name) in (("inception", GRAY, "Inception v3"), ("mma", MAROON, "DeepPATHO-style")):
    h = hist[(m, 42)]; ep = [e["epoch"] for e in h]
    ax[0].plot(ep, [e["train_loss"] for e in h], color=col, lw=2, label=f"{name} train")
    ax[0].plot(ep, [e["val_loss"] for e in h], color=col, lw=2, ls="--", label=f"{name} validation")
ax[0].axhline(base[42]["const_q05"], color="k", lw=1.2, ls=":")
ax[0].text(0.1, base[42]["const_q05"] - 0.1, "constant predictor (no information): %.2f" % base[42]["const_q05"], fontsize=8)
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("weighted BCE loss"); ax[0].set_title("Split 42: train loss falls, validation loss never beats a constant", fontsize=9.5, color=MAROON)
ax[0].legend(fontsize=7.5, frameon=False, ncol=2, loc="upper left")
x = np.arange(len(SEEDS)); w = 0.36
for j, (m, col, name) in enumerate((("inception", GRAY, "Inception v3"), ("mma", MAROON, "DeepPATHO-style"))):
    best = [min(e["val_loss"] for e in hist[(m, s)]) for s in SEEDS]
    ax[1].bar(x + (j - 0.5) * w, best, w, color=col, label=name)
ax[1].scatter(x, [base[s]["const_q05"] for s in SEEDS], marker="_", s=900, color="k", lw=2, label="constant predictor", zorder=5)
ax[1].set_xticks(x); ax[1].set_xticklabels([f"split {s}" for s in SEEDS]); ax[1].set_ylim(0.8, 1.75)
ax[1].set_ylabel("lowest validation loss over epochs"); ax[1].legend(fontsize=7.5, frameon=False, loc="upper left", ncol=3)
ax[1].set_title("Best validation loss vs. constant predictor (all 10 runs)", fontsize=9.5, color=MAROON)
plt.tight_layout(); plt.savefig("reports/EGFR_fig1_training_diagnostics.png"); plt.close()

# ---------------- Figure 2
pair = pd.read_csv("runs/egfr_uni_head_splits/paired_vs_scratch.csv").set_index("split")
shift = pd.read_csv("runs/egfr_split_shift/summary.csv").set_index("split")
site = pd.read_csv("runs/egfr_uni_site_cv/summary.csv")
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=170, gridspec_kw={"width_ratios": [1.6, 1.0, 1.0]})
w = 0.2
series = [("inception_scratch", GRAY, "Inception v3 (scratch)"), ("deeppatho_style_scratch", MAROON, "DeepPATHO-style (scratch)"),
          ("uni_20x+5x_linear", "#7B8CDE", "UNI + linear"), ("uni_20x+5x_mlp", NAVY, "UNI + MLP")]
for j, (c, col, name) in enumerate(series):
    ax[0].bar(x + (j - 1.5) * w, pair[c].values, w, color=col, label=name)
ax[0].axhline(0.5, color="k", lw=1, ls="--"); ax[0].text(4.45, 0.51, "chance", fontsize=7.5, ha="right")
ax[0].set_xticks(x); ax[0].set_xticklabels([f"split {s}" for s in SEEDS]); ax[0].set_ylim(0, 0.85); ax[0].set_ylabel("slide-level AUC (same test patients)")
ax[0].legend(fontsize=7, frameon=False, ncol=2, loc="upper left"); ax[0].set_title("From scratch vs. UNI on the same splits", fontsize=9.5, color=MAROON)
ax[1].bar(x, shift["domain_auc"].values, 0.55, color=GRAY); ax[1].axhline(0.5, color="k", lw=1, ls="--")
ax[1].set_ylim(0.3, 0.8); ax[1].set_xticks(x); ax[1].set_xticklabels([str(s) for s in SEEDS]); ax[1].set_xlabel("split")
ax[1].set_ylabel("train-vs-test classifier AUC"); ax[1].set_title("Train/test shift per split\n(0.5 = indistinguishable)", fontsize=9.5, color=MAROON)
sub = site[site.input == "20x+5x"]; k = 0
for head, col in (("linear", "#7B8CDE"), ("mlp", NAVY)):
    for j, scheme in enumerate(("random", "by-site")):
        r = sub[(sub["head"] == head) & (sub.scheme == scheme)].iloc[0]
        ax[2].bar(k, r.patient_auc_pooled_mean, 0.7, yerr=r.sd_over_repeats, color=col if scheme == "by-site" else LIGHT, edgecolor=col, lw=1.5, capsize=3)
        k += 1
    k += 0.6
ax[2].axhline(0.5, color="k", lw=1, ls="--"); ax[2].set_ylim(0.3, 0.8)
ax[2].set_xticks([0.5, 3.1]); ax[2].set_xticklabels(["linear", "MLP"]); ax[2].set_ylabel("patient-level AUC")
ax[2].set_title("UNI heads: random CV (light) vs.\nleave-hospital-out (dark)", fontsize=9.5, color=MAROON)
plt.tight_layout(); plt.savefig("reports/EGFR_fig2_model_and_site_diagnostics.png"); plt.close()

print("baseline losses per split:", {s: round(v["const_q05"], 3) for s, v in base.items()})
print("best val loss per run:", {f"{m}-{s}": round(min(e["val_loss"] for e in hist[(m, s)]), 3) for (m, s) in HIST})
print("wrote 2 figures in reports/")
