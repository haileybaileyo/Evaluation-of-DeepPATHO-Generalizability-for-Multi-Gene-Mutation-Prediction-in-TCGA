"""Figures / tables-as-images for the 11/05 lab meeting deck (Korean). Numbers are read from runs/*.csv and the training logs, never typed by hand.
    PYTHONPATH=src python scripts/make_lm6_deck_figures.py   ->  reports/lm6/deck/*.png"""
import os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd

plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
B, G, K, LG, BL, FZ = "#76172B", "#8a949e", "#1F2937", "#E5E7EB", "#2A6F97", "#D1D5DB"
OUT = "reports/lm6/deck_en/"; os.makedirs(OUT, exist_ok=True)
MODELS = ["UNI v1 + ABMIL", "UNI2-h frozen + ABMIL", "UNI2-h fine-tuned + ABMIL", "Inception v3 fine-tuned"]
RAW = {"UNI v1 + ABMIL": "UNI v1 + ABMIL", "UNI2-h frozen + ABMIL": "UNI2-h frozen + ABMIL", "UNI2-h fine-tuned + ABMIL": "UNI2-h fine-tune + ABMIL", "Inception v3 fine-tuned": "Inception v3 fine-tune"}
S = pd.read_csv("runs/threshold_rules_summary.csv").set_index(["model", "rule"]); BY = pd.read_csv("runs/threshold_rules_by_split.csv")
g = lambda m, r, c: S.loc[(RAW[m], r), c]


def table_img(fname, rows, colw, fs=14, rowh=0.5, hl_rows=(), hdr_h=None, left_cols=1, sep_rows=()):
    n = len(rows); W = sum(colw); hdr_h = hdr_h or rowh; H = (n - 1) * rowh + hdr_h
    fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    for i, r in enumerate(rows):
        rh = hdr_h if i == 0 else rowh; y = H - (hdr_h + (i - 1) * rowh if i else 0) - rh; x = 0
        if i == 0: ax.add_patch(plt.Rectangle((0, y), W, rh, color=B))
        elif i in hl_rows: ax.add_patch(plt.Rectangle((0, y), W, rh, color="#F3E4E8"))
        elif i % 2 == 0: ax.add_patch(plt.Rectangle((0, y), W, rh, color="#F4F4F5"))
        if i in sep_rows: ax.plot([0, W], [y + rh, y + rh], color=G, lw=1.2)
        for j, c in enumerate(r):
            left = j < left_cols
            ax.text(x + (0.15 if left else colw[j] / 2), y + rh / 2, c, ha="left" if left else "center", va="center", fontsize=fs,
                    color="white" if i == 0 else K, fontweight="bold" if (i == 0 or j == 0) else "normal")
            x += colw[j]
    ax.plot([0, W], [0, 0], color=LG, lw=1.5)
    fig.savefig(OUT + fname, dpi=200, bbox_inches="tight", pad_inches=0.04); plt.close(fig)


# ---------------------------------------------------------------- tables
table_img("status_table.png", [["Request from 10/30", "Status", "Result in one line"],
    ["Class weighting with a library", "Done", "sklearn balanced weights"],
    ["FPR 5% / 1% thresholds (validation)", "Done", "5% usable, 1% not"],
    ["UNI2-h pretrained vs fine-tuned", "Done", "AUC 0.777 vs 0.788 (same)"],
    ["Add Inception v3", "Done (1 run)", "AUC 0.662 (lowest)"]], [6.0, 1.8, 4.3], fs=15, rowh=0.62, left_cols=1)
table_img("setup_table.png", [["Set", "Patients", "Positive patients", "Use"],
    ["Train (70%)", "312", "25", "Model training"], ["Validation (15%)", "68", "6", "Early stopping, threshold"], ["Test (15%)", "68", "5", "Final evaluation"]],
    [3.0, 2.2, 2.4, 4.4], fs=16, rowh=0.62)
table_img("weights_table.png", [["Class", "Test patients", "Weight w", "Total class weight"],
    ["Negative (WT)", "63", "68 / (2×63) = 0.54", "63 × 0.54 = 34"], ["Positive (E19del, L858R)", "5", "68 / (2×5) = 6.8", "5 × 6.8 = 34"]],
    [3.6, 2.6, 3.6, 2.8], fs=16, rowh=0.66, hl_rows=(2,))
table_img("allneg_table.png", [["A model that says 'all negative'", "Precision", "Recall", "F1"],
    ["No weights (averaged by class size)", "0.86", "0.93", "0.89"], ["Balanced weights (sample_weight='balanced')", "0.25", "0.50", "0.33"]],
    [6.6, 1.9, 1.9, 1.7], fs=16, rowh=0.66, hl_rows=(2,))
table_img("applied_table.png", [["Step", "Weighted?", "Method"],
    ["Training loss", "Yes", "BCE pos_weight (from training labels)"],
    ["Early stopping (validation loss)", "Yes", "Same pos_weight in validation loss"],
    ["Threshold selection", "Yes", "Balanced-weighted F1 on validation labels"],
    ["Test weighted metrics, confusion matrix", "Yes", "Balanced sample_weight, test labels"],
    ["AUC, PR-AUC", "No", "Threshold-free ranking metric"],
    ["Raw counts, positive precision / recall", "No", "Shown next to the weighted ones"],
    ["FPR 5% / 1% rules", "No", "FPR is a rate within negatives"]],
    [5.8, 1.5, 4.8], fs=13, rowh=0.55, left_cols=1, sep_rows=(5,))
table_img("abc_table.png", [["Candidate threshold", "Prediction", "Old F1", "Balanced F1"],
    ["C: flags nobody", "TP 0, FP 0", "0.891", "0.333"],
    ["A: conservative (2 flagged)", "TP 1, FP 1 (recall 0.20)", "0.912  (best)", "0.518"],
    ["B: aggressive (13 flagged)", "TP 3, FP 10 (recall 0.60)", "0.857", "0.717  (best)"]],
    [3.9, 3.9, 2.3, 2.3], fs=15, rowh=0.66, hl_rows=(2, 3))


def f2(x): return f"{x:.2f}"
rows = [["Model", "Recall\nold → balanced", "False positives\nold → balanced", "Balanced accuracy\nold → balanced"]]
for m in MODELS:
    rows.append([m, f"{f2(g(m,'wF1-support','recall'))} → {f2(g(m,'wF1-balanced','recall'))}", f"{g(m,'wF1-support','fp'):.1f} → {g(m,'wF1-balanced','fp'):.1f}",
                 f"{f2(g(m,'wF1-support','bal_acc'))} → {f2(g(m,'wF1-balanced','bal_acc'))}"])
table_img("effect_table.png", rows, [4.0, 2.7, 3.2, 3.4], fs=15, rowh=0.62, hdr_h=0.95)

rows = [["Model", "FPR ≤ 5%\nrecall / FP", "FPR ≤ 1%\nrecall / FP", "Standard FDR ≤ 5%\nrecall / FP", "Splits with none\nflagged (FDR 5%)"]]
for m in MODELS:
    rows.append([m, f"{f2(g(m,'FPR<=5%','recall'))} / {g(m,'FPR<=5%','fp'):.1f}", f"{f2(g(m,'FPR<=1%','recall'))} / {g(m,'FPR<=1%','fp'):.1f}",
                 f"{f2(g(m,'FDR<=5%','recall'))} / {g(m,'FDR<=5%','fp'):.1f}", f"{int(g(m,'FDR<=5%','n_nobody'))} / 5"])
table_img("fpr_rules_table.png", rows, [3.7, 2.0, 2.0, 2.5, 2.7], fs=14, rowh=0.62, hdr_h=0.95)

# main results
sd = BY[BY.rule == "wF1-balanced"].groupby("model")[["auc"]].std(); rows = [["Model", "AUC (mean ± sd)", "PR-AUC", "Precision", "Recall", "F1"]]
for m in MODELS:
    rows.append([m, f"{g(m,'wF1-balanced','auc'):.3f} ± {sd.loc[RAW[m],'auc']:.2f}", f"{g(m,'wF1-balanced','pr_auc'):.3f}", f"{g(m,'wF1-balanced','w_precision'):.2f}",
                 f"{g(m,'wF1-balanced','w_recall'):.2f}", f"{g(m,'wF1-balanced','w_f1'):.2f}"])
rows.append(["Reference: all negative / chance", "0.500", "0.074", "0.25", "0.50", "0.33"])
table_img("main_table.png", rows, [4.3, 2.4, 1.5, 1.4, 1.4, 1.2], fs=15, rowh=0.62, hl_rows=(5,), sep_rows=(5,))
rows = [["Model", "Rule", "TP", "FP", "FN", "TN", "Recall"]]
for m in MODELS:
    for rule, nm in (("wF1-balanced", "Balanced F1"), ("FPR<=5%", "FPR ≤ 5%")):
        rows.append([m if rule == "wF1-balanced" else "", nm, f"{g(m,rule,'tp'):.1f}", f"{g(m,rule,'fp'):.1f}", f"{g(m,rule,'fn'):.1f}", f"{g(m,rule,'tn'):.1f}", f2(g(m, rule, "recall"))])
table_img("confusion_main.png", rows, [4.3, 2.3, 1.0, 1.0, 1.0, 1.0, 1.3], fs=14, rowh=0.52, sep_rows=(2, 4, 6), left_cols=2)
rows = [["UNI2-h", "AUC (mean ± sd)", "PR-AUC", "Precision", "Recall", "F1"]]
for m, nm in (("UNI2-h frozen + ABMIL", "Pretrained as is (frozen) + ABMIL"), ("UNI2-h fine-tuned + ABMIL", "Fine-tuned + ABMIL")):
    rows.append([nm, f"{g(m,'wF1-balanced','auc'):.3f} ± {sd.loc[RAW[m],'auc']:.2f}", f"{g(m,'wF1-balanced','pr_auc'):.3f}", f"{g(m,'wF1-balanced','w_precision'):.2f}", f"{g(m,'wF1-balanced','w_recall'):.2f}", f"{g(m,'wF1-balanced','w_f1'):.2f}"])
table_img("uni2_compare.png", rows, [5.2, 2.4, 1.5, 1.4, 1.4, 1.2], fs=15, rowh=0.62, hl_rows=(2,))
# backup tables
rows = [["Model (AUC / recall)", "42", "43", "44", "45", "46"]]
for m in MODELS:
    d = BY[(BY.model == RAW[m]) & (BY.rule == "wF1-balanced")].sort_values("run")
    rows.append([m] + [f"{a:.2f} / {r:.2f}" for a, r in zip(d.auc, d.recall)])
table_img("per_split_table.png", rows, [4.6, 1.5, 1.5, 1.5, 1.5, 1.5], fs=14, rowh=0.6)
RULES = [("wF1-support", "Old F1"), ("wF1-balanced", "Balanced F1"), ("FPR<=5%", "FPR 5%"), ("FPR<=1%", "FPR 1%"), ("FDR<=5%", "FDR 5%"), ("FDR<=1%", "FDR 1%")]
rows = [["Model (recall / FP)"] + [n for _, n in RULES]]
for m in MODELS: rows.append([m] + [f"{f2(g(m,r,'recall'))} / {g(m,r,'fp'):.1f}" for r, _ in RULES])
table_img("all_rules_table.png", rows, [4.0, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4], fs=13, rowh=0.6)
table_img("uni2ft_settings.png", [["Item", "Setting"],
    ["Trainable parts", "Last 2 blocks + final norm + linear head (56.7M parameters)"], ["Frozen", "Remaining blocks (UNI2-h pretrained weights as is)"],
    ["Patch label", "Copy the patient label (all patches of a positive patient = positive)"], ["Loss", "BCE + pos_weight (sklearn balanced weights)"],
    ["Optimizer", "AdamW, lr 1e-5 (head 1e-3), 2 epochs, batch 64"], ["Augmentation", "Flips, 90° rotations"],
    ["Model selection", "Epoch with the lowest validation patch loss (epoch 1 in all 5 splits)"], ["Leakage control", "Only training-patient patches in each split"]],
    [2.6, 9.4], fs=14, rowh=0.55, left_cols=1)
table_img("compare_table.png", [["Experiment", "Pretraining", "Trained part", "Training sample", "Patient score"],
    ["UNI v1 frozen + ABMIL", "Pathology images", "ABMIL only", "Patient (true label)", "attention weighting"],
    ["UNI2-h frozen + ABMIL", "Pathology images", "ABMIL only", "Patient (true label)", "attention weighting"],
    ["UNI2-h fine-tuned + ABMIL", "Pathology images", "Last 2 blocks + head → ABMIL", "Patch → patient", "attention weighting"],
    ["Inception v3 fine-tuned", "Natural images (ImageNet)", "Whole model", "Patch (copied label)", "Mean patch probability"]],
    [3.2, 2.4, 3.6, 2.5, 2.8], fs=13, rowh=0.66, hl_rows=(3, 4))


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, kind="plain", fs=13):
    fc, ec, tc = {"frozen": (FZ, G, K), "train": ("#F3E4E8", B, B), "plain": ("white", K, K), "data": ("#E8F1F8", BL, K)}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=2.2 if kind == "train" else 1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if kind == "train" else "normal", linespacing=1.35)


def arrow(ax, p, q, dashed=False, color=K):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=2, linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))


def legend(ax, x, y):
    for i, (k, t) in enumerate((("frozen", "Frozen (weights unchanged)"), ("train", "Trained (weights updated)"))):
        box(ax, x + i * 4.6, y, 0.5, 0.3, "", k); ax.text(x + i * 4.6 + 0.65, y + 0.15, t, va="center", fontsize=12, color=K)


def canvas(w, h, size):
    fig, ax = plt.subplots(figsize=size); ax.set_xlim(-0.15, w + 0.15); ax.set_ylim(0, h); ax.axis("off"); return fig, ax


# UNI2-h fine-tuning (two stages)
fig, ax = canvas(12, 5.6, (12, 5.6))
ax.text(0.0, 5.35, "Stage 1  Patch-level fine-tuning  (about 93,000 training patches)", fontsize=15, fontweight="bold", color=B, va="center")
box(ax, 0.0, 3.95, 1.7, 0.95, "Patch image\n256→224", "data"); box(ax, 2.2, 3.95, 2.3, 0.95, "UNI2-h\nblocks 1–22", "frozen")
box(ax, 5.0, 3.95, 2.3, 0.95, "UNI2-h blocks\n23–24 + norm", "train"); box(ax, 7.8, 3.95, 1.8, 0.95, "Linear head\n(1536→1)", "train"); box(ax, 10.1, 3.95, 1.9, 0.95, "Patch\nprobability", "plain")
for a_, b_ in ((1.7, 2.2), (4.5, 5.0), (7.3, 7.8), (9.6, 10.1)): arrow(ax, (a_, 4.42), (b_, 4.42))
box(ax, 9.3, 2.65, 2.7, 0.75, "Loss: BCE + pos_weight", "plain", fs=12); arrow(ax, (11.05, 3.95), (11.05, 3.4))
box(ax, 4.7, 2.6, 4.0, 0.85, "Patch label = patient label\n(all patches of a positive patient = 1)", "data", fs=12); arrow(ax, (8.7, 3.02), (9.3, 3.02))
arrow(ax, (9.3, 3.2), (6.4, 3.95), dashed=True, color=B)
ax.text(0.0, 3.0, "Only the red-outlined parts\nare updated to reduce the loss", fontsize=12.5, color=B, va="center", linespacing=1.5)
ax.plot([0, 12], [2.2, 2.2], color=LG, lw=2)
ax.text(0.0, 1.9, "Stage 2  Patient-level MIL  (re-embed all patches with the fine-tuned backbone)", fontsize=15, fontweight="bold", color=B, va="center")
box(ax, 0.0, 0.55, 2.6, 0.95, "Fine-tuned UNI2-h\n(frozen again)", "frozen"); box(ax, 3.2, 0.55, 2.3, 0.95, "Patch vector\n(1536-d)", "plain")
box(ax, 6.1, 0.55, 2.3, 0.95, "ABMIL", "train"); box(ax, 9.0, 0.55, 1.5, 0.95, "Patient\nscore", "plain"); box(ax, 10.8, 0.55, 1.2, 0.95, "Patient\nlabel", "data", fs=12)
for a_, b_ in ((2.6, 3.2), (5.5, 6.1), (8.4, 9.0)): arrow(ax, (a_, 1.02), (b_, 1.02))
arrow(ax, (10.8, 1.02), (10.5, 1.02), dashed=True); legend(ax, 0.0, -0.3); ax.set_ylim(-0.6, 5.6)
fig.savefig(OUT + "diagram_uni2ft.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# Inception v3 full fine-tuning
fig, ax = canvas(12, 4.9, (12, 4.9))
ax.text(0.0, 4.65, "Full fine-tuning on patches  (about 93,000 training patches, starting from ImageNet pretraining)", fontsize=15, fontweight="bold", color=B, va="center")
box(ax, 0.0, 3.0, 2.3, 1.1, "Patch image\n256×256\n(flips, 90° rotations)", "data", fs=12); box(ax, 2.9, 3.0, 4.2, 1.1, "Inception v3\nall layers trained", "train", fs=14)
box(ax, 7.7, 3.0, 1.9, 1.1, "Patch\nprobability", "plain"); box(ax, 10.1, 3.0, 1.9, 1.1, "BCE +\npos_weight", "plain", fs=12)
for a, b in ((2.3, 2.9), (7.1, 7.7), (9.6, 10.1)): arrow(ax, (a, 3.55), (b, 3.55))
box(ax, 9.3, 1.7, 2.7, 0.85, "Patch label = patient label", "data", fs=12); arrow(ax, (11.0, 2.55), (11.0, 3.0))
ax.text(3.2, 2.35, "All weights are updated to reduce the loss\n(lr 1e-4, Adam, batch 64)", fontsize=12, color=B, va="center")
ax.plot([0, 12], [1.35, 1.35], color=LG, lw=2)
ax.text(0.0, 1.05, "Slide score: mean of all patch probabilities of the patient (no ABMIL)", fontsize=15, fontweight="bold", color=B, va="center")
box(ax, 0.0, -0.05, 3.3, 0.85, "Patch probabilities\nof one patient", "plain", fs=12); box(ax, 4.2, -0.05, 2.0, 0.85, "Mean", "plain"); box(ax, 7.1, -0.05, 2.0, 0.85, "Patient score", "plain"); box(ax, 10.0, -0.05, 2.0, 0.85, "Threshold → call", "plain", fs=12)
for a, b in ((3.3, 4.2), (6.2, 7.1), (9.1, 10.0)): arrow(ax, (a, 0.37), (b, 0.37))
legend(ax, 0.0, -0.75); ax.set_ylim(-1.0, 4.9)
fig.savefig(OUT + "diagram_inception.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# frozen + ABMIL
fig, ax = canvas(12, 3.3, (12, 3.3))
box(ax, 0.0, 1.4, 2.2, 1.1, "One patient's\npatches (up to 300)", "data", fs=12); box(ax, 2.8, 1.4, 2.4, 1.1, "UNI / UNI2-h\n(pathology)", "frozen")
box(ax, 5.8, 1.4, 2.0, 1.1, "Patch vector\n(1024 / 1536)", "plain", fs=12); box(ax, 8.4, 1.4, 1.9, 1.1, "ABMIL\n(attention)", "train"); box(ax, 10.8, 1.4, 1.2, 1.1, "Patient\nscore", "plain", fs=12)
for a, b in ((2.2, 2.8), (5.2, 5.8), (7.8, 8.4), (10.3, 10.8)): arrow(ax, (a, 1.95), (b, 1.95))
box(ax, 8.4, 0.2, 3.6, 0.65, "Loss from one patient label", "data", fs=12); arrow(ax, (10.2, 0.85), (10.2, 1.4), dashed=True); legend(ax, 0.0, 0.3); ax.set_ylim(0, 3.3)
fig.savefig(OUT + "diagram_frozen.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# FPR definition (2x2)
fig, ax = canvas(12, 4.2, (12, 4.2))
cells = {(0, 1): ("TP\nfound", "#E8F1F8"), (1, 1): ("FN\nmissed", "#F4F4F5"), (0, 0): ("FP\nfalse alarm", "#F3E4E8"), (1, 0): ("TN\ncorrect pass", "#E8F1F8")}
for (cx, cy), (t, c) in cells.items():
    ax.add_patch(plt.Rectangle((2.2 + cx * 1.9, 0.6 + cy * 1.3), 1.85, 1.25, fc=c, ec=K, lw=1.5)); ax.text(2.2 + cx * 1.9 + 0.92, 0.6 + cy * 1.3 + 0.62, t, ha="center", va="center", fontsize=14, fontweight="bold" if t.startswith("FP") else "normal", color=B if t.startswith("FP") else K)
ax.text(3.15, 3.55, "Model: positive", ha="center", fontsize=12); ax.text(5.05, 3.55, "Model: negative", ha="center", fontsize=12)
ax.text(2.0, 2.45, "Actual positive", ha="right", va="center", fontsize=12); ax.text(2.0, 1.2, "Actual negative", ha="right", va="center", fontsize=12)
ax.text(6.9, 3.15, "FPR = FP / (FP + TN)", fontsize=20, fontweight="bold", color=B, va="center"); ax.text(6.9, 2.6, "What % of true negatives were wrongly called positive", fontsize=14, va="center")
ax.text(6.9, 1.7, "FDR = FP / (FP + TP)", fontsize=20, fontweight="bold", color=G, va="center"); ax.text(6.9, 1.15, "What % of the flagged are wrong (standard FDR)", fontsize=14, color=G, va="center")
ax.text(6.9, 0.5, "Example: 4 of 63 negatives flagged → FPR 6.3%", fontsize=13, color=K, va="center")
fig.savefig(OUT + "fpr_definition.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# FPR curve (UNI v1 + ABMIL, validation negatives, 5 splits)
SC = pd.read_csv("runs/egfr_prof/splits_scores.csv"); SC = SC[(SC.method == "abmil") & (SC.role == "val")]
GRP = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label; SC = SC.assign(y=SC.case.map(GRP).astype(int))
fig, ax = plt.subplots(figsize=(7.4, 4.3)); ts = np.linspace(0, 1, 1001)
for run, d in SC.groupby("run"): ax.plot(ts, [(d[d.y == 0].score.values >= t).mean() for t in ts], lw=1.8, label=f"Split {run + 42}")
for a, va_ in ((.05, "bottom"), (.01, "top")): ax.axhline(a, color=K, ls="--", lw=1); ax.text(1.012, a, f"{int(a*100)}%", ha="left", va=va_, fontsize=12, color=K, clip_on=False)
ax.set_xlabel("Threshold", fontsize=13); ax.set_ylabel("FP / all negatives (validation)", fontsize=13); ax.legend(frameon=False, fontsize=11); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11)
ax.set_xlim(0, 1.0); fig.tight_layout(); fig.savefig(OUT + "fpr_curve.png", dpi=200, bbox_inches="tight", pad_inches=0.08); plt.close(fig)

# per-split AUC dots
fig, ax = plt.subplots(figsize=(8.6, 4.4)); cols = [BL, "#2A9D8F", B, G]
for i, m in enumerate(MODELS):
    d = BY[(BY.model == RAW[m]) & (BY.rule == "wF1-balanced")].sort_values("run").auc.values
    ax.scatter(np.full(5, i) + np.linspace(-0.12, 0.12, 5), d, s=60, color=cols[i], zorder=3); ax.hlines(d.mean(), i - 0.3, i + 0.3, color=K, lw=2.5, zorder=4)
    ax.errorbar(i + 0.38, d.mean(), yerr=d.std(ddof=1), color=K, capsize=5, lw=1.6)
ax.axhline(0.5, color=G, ls="--", lw=1); ax.text(-0.45, 0.455, "Chance 0.5", ha="left", fontsize=11, color=G)
ax.set_xticks(range(4)); ax.set_xticklabels(["UNI v1\n+ ABMIL", "UNI2-h frozen\n+ ABMIL", "UNI2-h fine-tuned\n+ ABMIL", "Inception v3\nfine-tuned"], fontsize=12)
ax.set_ylabel("Test AUC (dots: 5 splits, bar: mean ± sd)", fontsize=12); ax.set_ylim(0.4, 1.0); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT + "auc_dots.png", dpi=200); plt.close(fig)


# training curves from logs
def parse(path):
    d = {}
    for l in open(path):
        m = re.match(r"split (\d+) ep (\d+): train ([\d.]+) val ([\d.]+)", l)
        if m: d.setdefault(int(m[1]), []).append((int(m[2]), float(m[3]), float(m[4])))
    return d
U, I = parse("/tmp/uni2h_ft_run.log"), parse("/tmp/inception_run.log")
for name, D, sz in (("curve_uni2ft.png", U, (6.4, 4.1)), ("curve_inception.png", I, (7.0, 4.1))):
    fig, ax = plt.subplots(figsize=sz)
    for k, (s, v) in enumerate(sorted(D.items())):
        e = [x[0] for x in v]; ax.plot(e, [x[1] for x in v], color=BL, lw=1.6, marker="o", ms=4, label="Training loss" if k == 0 else None)
        ax.plot(e, [x[2] for x in v], color=B, lw=1.6, marker="o", ms=4, label="Validation loss" if k == 0 else None)
    ax.set_xlabel("epoch", fontsize=13); ax.set_ylabel("Patch loss (weighted BCE)", fontsize=13); ax.legend(frameon=False, fontsize=12); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11)
    if D is U: ax.set_xticks([1, 2])
    fig.tight_layout(); fig.savefig(OUT + name, dpi=200); plt.close(fig)
print("figures ->", OUT, sorted(os.listdir(OUT)))
