"""English figures / tables-as-images for the final lab-meeting deck (UNI + MLP, activating-only label). Output: reports/lm2_en/."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
plt.rcParams["font.family"] = "DejaVu Sans"
B, G, K, LG = "#76172B", "#8a949e", "#1F2937", "#E5E7EB"
OUT = "reports/lm2_en/"


def table_img(fname, rows, colw, fs=15, rowh=0.52, hl_rows=(), hdr_h=None):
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
            ax.text(x + (0.15 if j == 0 else colw[j] / 2), y + rh / 2, c, ha="left" if j == 0 else "center", va="center", fontsize=fs,
                    color="white" if i == 0 else K, fontweight="bold" if (i == 0 or j == 0) else "normal")
            x += colw[j]
    ax.plot([0, W], [0, 0], color=LG, lw=1.5)
    fig.savefig(OUT + fname, dpi=200, bbox_inches="tight", pad_inches=0.04); plt.close(fig)


# pipeline
fig, ax = plt.subplots(figsize=(12.3, 1.7)); ax.set_xlim(-0.1, 12.4); ax.set_ylim(0, 1.7); ax.axis("off")
items = [("Patch pair\n20x · 5x", False), ("UNI v1\nfrozen", False), ("Embeddings\n20x 1024-d\n5x 1024-d", False), ("Head (trained)\nlinear or MLP", True), ("Slide score\nmean of patch\nprobabilities", False)]
bw, gap = 2.1, 0.45
for i, (t, fill) in enumerate(items):
    x = i * (bw + gap) + 0.02
    ax.add_patch(FancyBboxPatch((x, 0.2), bw, 1.3, boxstyle="round,pad=0.02,rounding_size=0.08", fc=B if fill else "white", ec=B, lw=2))
    ax.text(x + bw / 2, 0.85, t, ha="center", va="center", fontsize=12, color="white" if fill else K, fontweight="bold" if fill else "normal", linespacing=1.5)
    if i < 4:
        ax.annotate("", xy=(x + bw + gap - 0.03, 0.85), xytext=(x + bw + 0.03, 0.85), arrowprops=dict(arrowstyle="-|>", color=B, lw=2))
fig.savefig(OUT + "pipeline.png", dpi=200, bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# splits
sp = ["42", "43", "44", "45", "46", "mean"]; lin = [.585, .719, .734, .615, .472, .625]; mlp = [.612, .726, .720, .665, .437, .632]
fig, ax = plt.subplots(figsize=(8.2, 4.8)); x = np.arange(6); w = 0.36
for off, v, c, lab in ((-w / 2, lin, G, "UNI + linear"), (w / 2, mlp, B, "UNI + MLP")):
    bars = ax.bar(x + off, v, w, color=c, label=lab)
    for b_, val in zip(bars, v):
        ax.text(b_.get_x() + b_.get_width() / 2, val + 0.012, f"{val:.2f}", ha="center", fontsize=10.5, color=K)
ax.axhline(0.5, color=K, ls="--", lw=1, label="chance 0.5")
ax.set_xticks(x); ax.set_xticklabels(sp, fontsize=12); ax.set_xlabel("Split seed", fontsize=12); ax.set_ylabel("Slide AUC", fontsize=13); ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=11, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.1)); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11)
fig.savefig(OUT + "splits.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# CV table
table_img("cv_table.png", [["Input · head", "Slide AUC [95% CI]", "Patient AUC"],
    ["20x · linear", "0.628 [0.565–0.717]", "0.653"], ["20x · MLP", "0.640 [0.590–0.738]", "0.666"], ["5x · linear", "0.649 [0.584–0.742]", "0.675"],
    ["5x · MLP", "0.665 [0.610–0.759]", "0.684"], ["20x+5x · linear", "0.657 [0.599–0.757]", "0.681"], ["20x+5x · MLP", "0.658 [0.609–0.760]", "0.680"]],
    [3.0, 4.0, 2.2], fs=15, rowh=0.55, hl_rows=(6,))
# threshold table
table_img("thr_table.png", [["Threshold rule (fitted on validation)", "Recall", "Precision", "Flagged slides"],
    ["Max F1", "0.43", "0.22", "28%"], ["Recall ≥ 0.7 target", "0.60", "0.20", "42%"], ["Recall ≥ 0.8 target", "0.75", "0.18", "60%"], ["Flag everything (baseline)", "1.00", "0.14", "100%"]],
    [4.9, 1.4, 1.5, 2.0], fs=13, rowh=0.46)
# label definition table
table_img("labels_table.png", [["", "Original label", "Activating-only label"],
    ["Positive if", "Any EGFR variant", "Classic or activating variant"], ["Positive patients", "60", "49"],
    ["Other-only patients (11)", "Positive", "Treated as negative"]], [3.3, 3.8, 4.6], fs=15, rowh=0.55)
# activating bars
fig, ax = plt.subplots(figsize=(6.0, 4.6)); a = [0.708, 0.262]; b = [0.741, 0.305]; x = np.arange(2); w = 0.36
for off, v, c, lab in ((-w / 2, a, G, "Original label"), (w / 2, b, B, "Activating-only label")):
    bars = ax.bar(x + off, v, w, color=c, label=lab)
    for b_, val in zip(bars, v):
        ax.text(b_.get_x() + b_.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", fontsize=12, color=K)
ax.hlines(0.121, 0.5, 1.5, colors=K, linestyles="--", lw=1, label="PR-AUC chance 0.12")
ax.set_xticks(x); ax.set_xticklabels(["AUC", "PR-AUC"], fontsize=14); ax.set_ylim(0, 1); ax.set_ylabel("Slide level, mean of 20 CV repeats", fontsize=11)
ax.legend(frameon=False, fontsize=11, loc="upper right"); ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT + "act_bars.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
# activating threshold table
table_img("act_thr_table.png", [["Threshold rule", "Original label\nrecall / precision", "Activating-only\nrecall / precision"],
    ["Max F1", "0.47 / 0.21", "0.42 / 0.28"], ["Recall ≥ 0.7 target", "0.66 / 0.19", "0.72 / 0.21"], ["Recall ≥ 0.8 target", "0.80 / 0.16", "0.78 / 0.19"], ["Flag everything (baseline)", "1.00 / 0.12", "1.00 / 0.12"]],
    [3.4, 2.9, 3.1], fs=13, rowh=0.5, hdr_h=0.85)

# activating histograms from the saved out-of-fold scores (no retraining)
d = pd.read_csv("runs/egfr_uni_act_threshold/oof_slide_scores.csv"); d = d[d["keep"]]
cols = [c for c in d.columns if c not in ("file_id", "label_clean", "keep")]
names = ["Trained on original label", "Trained on activating-only label"]; BINS = np.linspace(0, 1, 11)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for ax, c, nm in zip(axs, cols, names):
    y, s = d.label_clean.values, d[c].values
    ax.hist(s[y == 0], BINS, density=True, color=G, alpha=.75, label=f"EGFR− (n={int((y == 0).sum())})")
    ax.hist(s[y == 1], BINS, density=True, color=B, alpha=.65, label=f"EGFR+ (n={int((y == 1).sum())})")
    ax.plot(s[y == 1], np.full((y == 1).sum(), -0.05), "|", color=B, ms=8, clip_on=False)
    ax.set_title(f"{nm}\nAUC {roc_auc_score(y, s):.3f}", fontsize=13); ax.set_xlim(0, 1); ax.set_xlabel("Slide score (mean patch probability)", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11)
axs[0].set_ylabel("Density", fontsize=12); axs[0].legend(frameon=False, fontsize=11)
fig.tight_layout(); fig.savefig(OUT + "act_hist.png", dpi=200); print("ok", [round(roc_auc_score(d.label_clean, d[c]), 3) for c in cols])
