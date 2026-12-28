"""English figures / tables-as-images for this week's lab-meeting deck (professor-provided EGFR labels, slide-level MIL on UNI 20x). Output: reports/lm3/."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd
plt.rcParams["font.family"] = "DejaVu Sans"
B, G, K, LG, BL, GO = "#76172B", "#8a949e", "#1F2937", "#E5E7EB", "#2a6f97", "#c58b00"
OUT = "reports/lm3/"; ORDER = ["mean_lr", "max_lr", "patch_mlp", "abmil"]
NAME = {"mean_lr": "Mean-pool + LR", "max_lr": "Max-pool + LR", "patch_mlp": "Patch MLP", "abmil": "ABMIL"}


def table_img(fname, rows, colw, fs=14, rowh=0.5, hl_rows=(), hdr_h=None, left_cols=1):
    n = len(rows); W = sum(colw); hdr_h = hdr_h or rowh; H = (n - 1) * rowh + hdr_h
    fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    for i, r in enumerate(rows):
        rh = hdr_h if i == 0 else rowh; y = H - (hdr_h + (i - 1) * rowh if i else 0) - rh; x = 0
        if i == 0:
            ax.add_patch(plt.Rectangle((0, y), W, rh, color=B))
        elif i % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y), W, rh, color="#F4F4F5"))
        if i in hl_rows:
            ax.add_patch(plt.Rectangle((0, y), W, rh, color="#F3E4E8"))
        for j, c in enumerate(r):
            left = j < left_cols
            ax.text(x + (0.15 if left else colw[j] / 2), y + rh / 2, c, ha="left" if left else "center", va="center", fontsize=fs,
                    color="white" if i == 0 else K, fontweight="bold" if (i == 0 or j == 0) else "normal")
            x += colw[j]
    ax.plot([0, W], [0, 0], color=LG, lw=1.5)
    fig.savefig(OUT + fname, dpi=200, bbox_inches="tight", pad_inches=0.04); plt.close(fig)


# 1 label table
table_img("labels_table.png", [["Group", "Definition (from the variant strings)", "In file", "With patches"],
    ["WT", "No EGFR variant listed", "457", "412"], ["E19del", "Exon 19 deletion", "20", "18"], ["L858R", "L858R (also with T790M or L62R)", "21", "18"],
    ["Rare activating", "E20ins, E18ins, G719X, L861Q alone", "9", "8"], ["Unknown / ambiguous", "Unclear function, other compounds", "15", "15"]],
    [3.2, 5.8, 1.7, 2.3], fs=14, rowh=0.52, hl_rows=(2, 3))

# 2 pipeline
fig, ax = plt.subplots(figsize=(12.3, 1.9)); ax.set_xlim(-0.1, 12.4); ax.set_ylim(0, 1.9); ax.axis("off")
items = [("Slide = bag of\nUNI 20x patch\nembeddings (≤300)", False), ("MIL aggregation\n(4 methods)", True), ("Slide score", False), ("Threshold\nmax weighted F1\n(validation only)", False)]
bw, gap = 2.7, 0.5
for i, (t, fill) in enumerate(items):
    x = i * (bw + gap) + 0.02
    ax.add_patch(FancyBboxPatch((x, 0.25), bw, 1.4, boxstyle="round,pad=0.02,rounding_size=0.08", fc=B if fill else "white", ec=B, lw=2))
    ax.text(x + bw / 2, 0.95, t, ha="center", va="center", fontsize=12, color="white" if fill else K, fontweight="bold" if fill else "normal", linespacing=1.5)
    if i < 3:
        ax.annotate("", xy=(x + bw + gap - 0.03, 0.95), xytext=(x + bw + 0.03, 0.95), arrowprops=dict(arrowstyle="-|>", color=B, lw=2))
fig.savefig(OUT + "pipeline.png", dpi=200, bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# 3 CV AUC / PR-AUC
R = pd.read_csv("runs/egfr_prof/cv_metrics_by_run.csv")
fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.4))
for ax, col, lab, chance in ((axs[0], "auc", "ROC-AUC", 0.5), (axs[1], "pr_auc", "PR-AUC", 0.08)):
    mu = R.groupby("method")[col].mean().loc[ORDER]; sd = R.groupby("method")[col].std().loc[ORDER]
    bars = ax.bar(range(4), mu.values, yerr=sd.values, color=[G, G, B, G], capsize=4, width=0.62, error_kw=dict(ecolor=K, lw=1.2))
    bars[2].set_color(B)
    for i, (v, s) in enumerate(zip(mu.values, sd.values)):
        ax.text(i, v + s + 0.02, f"{v:.3f}", ha="center", fontsize=11, color=K)
    ax.axhline(chance, color=K, ls="--", lw=1); ax.text(3.45, chance + 0.015, f"chance {chance}", ha="right", fontsize=9, color=K)
    ax.set_xticks(range(4)); ax.set_xticklabels([NAME[m] for m in ORDER], fontsize=10); ax.set_title(lab, fontsize=13); ax.set_ylim(0, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Mean ± sd over 50 runs (5-fold CV × 10)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "cv_auc.png", dpi=200); plt.close(fig)

# 4 fixed splits table
Rs = pd.read_csv("runs/egfr_prof/splits_metrics_by_run.csv"); pv = Rs.pivot(index="method", columns="run", values="auc").loc[ORDER]
rows = [["Method (AUC)", "42", "43", "44", "45", "46", "Mean ± sd"]]
for m in ORDER:
    v = pv.loc[m].values; rows.append([NAME[m]] + [f"{x:.2f}" for x in v] + [f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"])
table_img("splits_table.png", rows, [3.2, 1.1, 1.1, 1.1, 1.1, 1.1, 2.4], fs=14, rowh=0.52)

# 5 mean score by group
mu = R.groupby("method")[["wt_mean", "pos_mean", "rare_mean", "unknown_mean"]].mean().loc[ORDER]
fig, ax = plt.subplots(figsize=(7.2, 4.4)); w = 0.2; x = np.arange(4)
for k, (col, lab, c) in enumerate((("wt_mean", "WT", G), ("pos_mean", "E19del / L858R", B), ("rare_mean", "Rare activating", BL), ("unknown_mean", "Unknown", GO))):
    ax.bar(x + (k - 1.5) * w, mu[col].values, w, color=c, label=lab)
ax.set_xticks(x); ax.set_xticklabels([NAME[m] for m in ORDER], fontsize=10); ax.set_ylabel("Mean slide score", fontsize=11); ax.set_ylim(0, 0.7)
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT + "group_scores.png", dpi=200); plt.close(fig)

# 6 rare table
g = R.groupby("method")[["auc", "rare_auc_vs_wt", "rare_sens"]].mean().loc[ORDER]
rows = [["Method", "AUC (test)", "Rare vs WT AUC", "Rare sensitivity"]] + [[NAME[m], f"{g.auc[m]:.2f}", f"{g.rare_auc_vs_wt[m]:.2f}", f"{g.rare_sens[m]:.2f}"] for m in ORDER]
table_img("rare_table.png", rows, [3.0, 1.9, 2.4, 2.3], fs=13, rowh=0.48)

# 7 precision / recall definitions (CV, mean over 50 runs)
vals = {"patch_mlp": ("0.31 / 0.23 / 0.23", "0.62 / 0.60 / 0.59", "0.89 / 0.91 / 0.89", "0.60"), "abmil": ("0.26 / 0.21 / 0.20", "0.60 / 0.58 / 0.57", "0.88 / 0.90 / 0.89", "0.58"),
        "mean_lr": ("0.24 / 0.17 / 0.17", "0.59 / 0.57 / 0.56", "0.88 / 0.90 / 0.88", "0.57"), "max_lr": ("0.09 / 0.06 / 0.06", "0.50 / 0.52 / 0.50", "0.86 / 0.90 / 0.88", "0.52")}
rows = [["Precision / Recall / F1", "Positive class", "Balanced (macro)", "Weighted", "Balanced acc."]]
rows += [[NAME[m]] + list(vals[m]) for m in ("patch_mlp", "abmil", "mean_lr", "max_lr")]
rows += [["All negative (baseline)", "0.00 / 0.00 / 0.00", "0.46 / 0.50 / 0.48", "0.85 / 0.92 / 0.88", "0.50"]]
table_img("metrics_table.png", rows, [3.3, 2.7, 2.7, 2.7, 2.1], fs=12.5, rowh=0.5, hl_rows=(5,))
print("ok")
