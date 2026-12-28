"""Figures / tables-as-images for the UNI v1 + ABMIL lab-meeting deck. Output: reports/lm4/."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde
plt.rcParams["font.family"] = "DejaVu Sans"
B, G, K, LG = "#76172B", "#8a949e", "#1F2937", "#E5E7EB"
OUT = "reports/lm4/"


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


# 1 labels
table_img("labels_table.png", [["Group", "Meaning", "Role in this analysis", "Patients"],
    ["WT", "No EGFR variant listed", "Negative class", "412"],
    ["E19del", "Exon 19 deletion", "Positive class", "18"],
    ["L858R", "Exon 21 L858R", "Positive class", "18"],
    ["Total used", "", "36 positive / 412 negative (8% positive)", "448"]],
    [2.6, 4.2, 5.0, 1.8], fs=15, rowh=0.58, hl_rows=(4,), sep_rows=(4,))

# 2 pipeline
fig, ax = plt.subplots(figsize=(12.3, 2.2)); ax.set_xlim(-0.1, 12.4); ax.set_ylim(0, 2.2); ax.axis("off")
items = [("One slide =\nbag of ≤300 tumor\npatches (20x)", False), ("Frozen UNI v1\n1024-d embedding\nper patch", False), ("Gated attention:\nweight patches,\nweighted sum", True), ("Linear classifier\n→ slide score", False), ("Threshold:\nmax weighted F1\n(validation only)", False)]
bw, gap = 2.15, 0.4
for i, (t, fill) in enumerate(items):
    x = i * (bw + gap) + 0.02
    ax.add_patch(FancyBboxPatch((x, 0.3), bw, 1.6, boxstyle="round,pad=0.02,rounding_size=0.08", fc=B if fill else "white", ec=B, lw=2))
    ax.text(x + bw / 2, 1.1, t, ha="center", va="center", fontsize=11.5, color="white" if fill else K, fontweight="bold" if fill else "normal", linespacing=1.5)
    if i < len(items) - 1:
        ax.annotate("", xy=(x + bw + gap - 0.03, 1.1), xytext=(x + bw + 0.03, 1.1), arrowprops=dict(arrowstyle="-|>", color=B, lw=2))
fig.savefig(OUT + "pipeline.png", dpi=200, bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# 3 metrics table (ABMIL vs all-negative baseline)
Rr = pd.read_csv("runs/egfr_prof/abmil_cv_metrics_by_run.csv"); mu, sd = Rr.mean(), Rr.std()
f = lambda c: f"{mu[c]:.2f} ({sd[c]:.2f})"
n0, n1 = 412, 36; N = n0 + n1; p0 = n0 / N; f10 = 2 * p0 / (1 + p0)
base = dict(acc=p0, w_p=p0 * p0, w_r=p0, w_f1=p0 * f10, m_p=p0 / 2, m_r=0.5, m_f1=f10 / 2)
rows = [["Metric", "ABMIL  mean (sd)", "Predict all negative"],
    ["ROC-AUC", f("auc"), "0.50"], ["PR-AUC", f("pr_auc"), f"{n1 / N:.2f}"],
    ["Weighted precision", f("w_p"), f"{base['w_p']:.2f}"], ["Weighted recall (= accuracy)", f("w_r"), f"{base['w_r']:.2f}"], ["Weighted F1", f("w_f1"), f"{base['w_f1']:.2f}"],
    ["Balanced precision (macro)", f("m_p"), f"{base['m_p']:.2f}"], ["Balanced recall (= balanced accuracy)", f("m_r"), f"{base['m_r']:.2f}"], ["Balanced F1 (macro)", f("m_f1"), f"{base['m_f1']:.2f}"],
    ["Positive-class precision", f("pos_p"), "0.00"], ["Positive-class recall", f("pos_r"), "0.00"], ["Positive-class F1", f("pos_f1"), "0.00"]]
table_img("metrics_table.png", rows, [5.6, 3.2, 3.2], fs=13.5, rowh=0.44, hl_rows=(3, 4, 5), sep_rows=(3, 6, 9))

# 4 mean confusion matrix per CV test fold
cm = [["", "Predicted positive", "Predicted negative", "Total"],
      ["Actual positive (E19del/L858R)", f"{mu.tp:.1f}", f"{mu.fn:.1f}", f"{mu.n_pos:.1f}"],
      ["Actual negative (WT)", f"{mu.fp:.1f}", f"{mu.tn:.1f}", f"{mu.n - mu.n_pos:.1f}"],
      ["Total", f"{mu.tp + mu.fp:.1f}", f"{mu.fn + mu.tn:.1f}", f"{mu.n:.1f}"]]
table_img("confusion_table.png", cm, [4.6, 3.3, 3.3, 1.5], fs=14, rowh=0.62, hl_rows=(), sep_rows=(3,), hdr_h=0.62)

# 5 KDE curves only
S = pd.read_csv("runs/egfr_prof/cv_scores.csv"); S = S[(S.method == "abmil") & (S.role == "test")]
Gr = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").group
t = S.groupby("case").score.mean(); g = t.index.map(Gr)
V = [("WT", t[g == "WT"].values, G), ("E19del / L858R", t[g.isin(["E19del", "L858R"])].values, B)]
xs = np.linspace(0, 1, 400); fig, ax = plt.subplots(figsize=(7.4, 4.4))
for lab, v, c in V:
    ax.plot(xs, gaussian_kde(v)(xs), color=c, lw=3, label=f"{lab} (n={len(v)})")
ax.set_xlim(0, 1); ax.set_ylim(bottom=0); ax.set_xlabel("ABMIL slide score (mean over CV repeats)", fontsize=11); ax.set_ylabel("Density (KDE)", fontsize=11)
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=11)
fig.tight_layout(); fig.savefig(OUT + "abmil_kde.png", dpi=170); plt.close(fig)
print({l: (len(v), round(float(np.mean(v)), 3), round(float(np.median(v)), 3)) for l, v, _ in V}, base)
