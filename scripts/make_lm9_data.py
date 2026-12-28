"""Lab meeting 11/26 material (prof feedback 11/19), all from EXISTING results, no new training except the patch-level frozen scores
(runs/patch_clf_frozen_scores/linear/patch_scores.csv, produced by scripts/patch_classifier_frozen.py --save-scores).
Outputs in reports/lm9/:
  slide_metrics.csv/.md   slide(patient)-level, FDR 5% (threshold from VALIDATION negatives), balanced F1 (= class-weighted micro, all-negative = 0.5), positive recall, weighted/unweighted PR-AUC, confusion (raw + weighted); mean +- SD over 5 splits
  patch_metrics.csv/.md   same metrics at PATCH level for the frozen UNI2-h + linear head (patch label = patient label, prof 10/30)
  fnfp_analysis.csv/.md   where do the missed positives (FN) / false alarms (FP) sit relative to the threshold? (frozen + ABMIL, test)
  kde_hist_*.png          histogram + KDE + FDR-5% threshold, validation AND test, per split (frozen, full FT lr 1e-7)
    PYTHONPATH=src python scripts/make_lm9_data.py"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support as prf
from sklearn.utils.class_weight import compute_sample_weight
sys.path.insert(0, "src")
from deeppatho_gen.weighting import balanced_ap, balanced_prf  # noqa: E402
plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
OUT = Path("reports/lm9"); OUT.mkdir(parents=True, exist_ok=True)
GR = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id"); G = GR.binary_label


def thr_for_fdr(yv, sv, alpha):                       # same rule as scripts/fdr_ft_sweep.py: smallest t with (#val negatives >= t)/(#val negatives) <= alpha
    neg = sv[yv == 0]
    for t in np.unique(np.r_[sv, 1.0 + 1e-9]):
        if (neg >= t).mean() <= alpha: return float(t)


def pm(x, d=2): return f"{np.mean(x):.{d}f} ± {np.std(x, ddof=1):.{d}f}"


def metrics_row(yt, st, thr):
    p = (st >= thr).astype(int); w = compute_sample_weight("balanced", yt)
    tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel(); wtn, wfp, wfn, wtp = confusion_matrix(yt, p, labels=[0, 1], sample_weight=w).ravel()
    bf = balanced_prf(yt, p)[2]; _, rec, _, _ = prf(yt, p, average="binary", zero_division=0)
    return dict(bal_f1=bf, pos_recall=rec, pr_auc_w=balanced_ap(yt, st), pr_auc=average_precision_score(yt, st), tp=tp, fp=fp, fn=fn, tn=tn, w_tp=wtp, w_fp=wfp, w_fn=wfn, w_tn=wtn)


def table(R, keys):
    cols = ["bal_f1", "pos_recall", "pr_auc_w", "pr_auc", "w_tp", "w_fn", "w_fp", "w_tn", "tp", "fn", "fp", "tn"]
    rows = []
    for k, d in R.groupby(keys, sort=False):
        rows.append({**(dict(zip(keys, k if isinstance(k, tuple) else (k,)))), **{c: pm(d[c], 3 if c in ("bal_f1", "pos_recall", "pr_auc_w", "pr_auc") else 2 if c.startswith("w_") else 1) for c in cols}, "n_splits": len(d)})
    return pd.DataFrame(rows)


def md(df): return "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values)


# ---------------------------------------------------------------- 1. slide-level table (FDR 5% from validation negatives)
SRC = [("Frozen UNI2-h + ABMIL", "runs/egfr_prof_uni2h/splits_scores.csv", "abmil"), ("Full FT lr 1e-6 + ABMIL", "runs/egfr_uni2h_ft_full/scores.csv", "uni2h_ft_abmil"),
       ("Full FT lr 1e-7 + ABMIL", "runs/ft_sweep/lr1e-7/scores.csv", "uni2h_ft_abmil"), ("Full FT lr 3e-8 + ABMIL", "runs/ft_sweep/lr3e-8/scores.csv", "uni2h_ft_abmil")]
SC, rows = {}, []
for name, path, meth in SRC:
    S = pd.read_csv(path); S = S[(S.method == meth) & S.role.isin(["val", "test"])].assign(y=lambda d: d.case.map(G).astype(int)); SC[name] = S
    for run, d in S.groupby("run"):
        v, te = d[d.role == "val"], d[d.role == "test"]; thr = thr_for_fdr(v.y.values, v.score.values, 0.05)
        rows.append(dict(model=name, run=int(run), thr=thr, **metrics_row(te.y.values, te.score.values, thr)))
SL = pd.DataFrame(rows); SL.to_csv(OUT / "slide_metrics_by_split.csv", index=False); T = table(SL, ["model"]); T.to_csv(OUT / "slide_metrics.csv", index=False)
open(OUT / "slide_metrics.md", "w").write("Slide(patient)-level, test, FDR 5% threshold from validation negatives; mean ± SD over 5 splits (42-46).\nbal_f1 = class-weighted micro P/R/F1 = balanced accuracy (all-negative = 0.5); pos_recall = TPR of EGFR+ (unweighted by definition); pr_auc_w = PR-AUC with balanced sample_weight.\nw_* = class-weighted confusion counts, others raw counts.\n\n" + md(T) + "\n")
print(T.to_string())

# ---------------------------------------------------------------- 2. patch-level (frozen UNI2-h + linear head, patch label = patient label)
pp = Path("runs/patch_clf_frozen_scores/linear/patch_scores.csv")
if pp.exists():
    P = pd.read_csv(pp); rows = []
    for run, d in P.groupby("run"):
        v, te = d[d.role == "val"], d[d.role == "test"]
        if len(v) == 0 or len(te) == 0: continue
        thr = thr_for_fdr(v.y.values, v.score.values, 0.05); rows.append(dict(model="Frozen UNI2-h + linear head (patch)", run=int(run), thr=thr, n_test_patches=len(te), **metrics_row(te.y.values, te.score.values, thr)))
    PL = pd.DataFrame(rows); PL.to_csv(OUT / "patch_metrics_by_split.csv", index=False); PT = table(PL, ["model"]); PT.to_csv(OUT / "patch_metrics.csv", index=False)
    open(OUT / "patch_metrics.md", "w").write(f"PATCH-level (patch label = patient label, prof 10/30), test patches, FDR 5% threshold from validation negative patches; mean ± SD over {len(PL)} splits.\nCounts are patches. Same metric definitions as slide_metrics.md.\n\n" + md(PT) + "\n")
    print(PT.to_string())

# ---------------------------------------------------------------- 3. FN / FP analysis (frozen + ABMIL, test)
S = SC["Frozen UNI2-h + ABMIL"]; recs = []
for run, d in S.groupby("run"):
    v, te = d[d.role == "val"], d[d.role == "test"]; thr = thr_for_fdr(v.y.values, v.score.values, 0.05)
    for _, r in te.iterrows():
        pred = r.score >= thr; kind = "TP" if (r.y and pred) else "FN" if r.y else "FP" if pred else "TN"
        recs.append(dict(run=int(run), case=r.case, subtype=GR.group[r.case], y=r.y, score=r.score, thr=thr, gap=r.score - thr, kind=kind,
                         wt_rank=float((te[te.y == 0].score < r.score).mean())))   # fraction of WT test patients scoring BELOW this patient
F = pd.DataFrame(recs); F.to_csv(OUT / "fnfp_cases.csv", index=False)
fn, fp, tp = F[F.kind == "FN"], F[F.kind == "FP"], F[F.kind == "TP"]
neg_med = F[F.y == 0].groupby("run").score.median()
lines = [f"Frozen UNI2-h + ABMIL, FDR 5%, test, 5 splits: {int((F.y == 1).sum())} positive test patients -> TP {len(tp)}, FN {len(fn)}; WT test patients {int((F.y == 0).sum())} -> FP {len(fp)}.", "",
         f"FN (missed positives): score {fn.score.mean():.2f} (median {fn.score.median():.2f}); gap to threshold (score - thr) mean {fn.gap.mean():+.2f}, median {fn.gap.median():+.2f}.",
         f"  FN within 0.10 below threshold (near miss): {int((fn.gap > -0.10).sum())}/{len(fn)};  within 0.20: {int((fn.gap > -0.20).sum())}/{len(fn)};  far (gap <= -0.30): {int((fn.gap <= -0.30).sum())}/{len(fn)}.",
         f"  FN that still score above the median WT patient of their split: {int((fn.apply(lambda r: r.score > neg_med[r.run], axis=1)).sum())}/{len(fn)}.",
         f"  FN by subtype: {fn.subtype.value_counts().to_dict()};  TP by subtype: {tp.subtype.value_counts().to_dict()}.",
         f"FP (false alarms): score {fp.score.mean():.2f}; gap above threshold mean {fp.gap.mean():+.3f} (max {fp.gap.max():+.3f}) -> mostly just above the threshold.", "",
         "Per split thresholds: " + ", ".join(f"seed {42 + r}: {t:.3f}" for r, t in F.groupby("run").thr.first().items()), "", md(F.round(3).drop(columns=["wt_rank"]).sort_values(["run", "kind", "score"]))]
open(OUT / "fnfp_analysis.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines[:9]))


# ---------------------------------------------------------------- 4. histogram + KDE + threshold, validation AND test, per split
def hist_kde(name, fname, title, en=False):
    S = SC[name]; xs = np.linspace(0, 1, 300); C = {0: "#8a949e", 1: "#76172B"}; bins = np.linspace(0, 1, 21)
    fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharex=True)
    for r, role in enumerate(("val", "test")):
        for c in range(5):
            ax = axes[r, c]; d = S[(S.run == c) & (S.role == role)]; v_ = S[(S.run == c) & (S.role == "val")]; thr = thr_for_fdr(v_.y.values, v_.score.values, 0.05)
            for y, lab in ((0, "WT"), (1, "EGFR+")):
                s = d[d.y == y].score.values
                ax.hist(s, bins=bins, density=True, color=C[y], alpha=.35, label=f"{lab} (n={len(s)})")
                if len(s) > 2 and np.std(s) > 0: ax.plot(xs, gaussian_kde(s, bw_method=0.25)(xs), color=C[y], lw=2)
                ax.plot(s, np.full(len(s), -0.25 - 0.25 * y), "|", color=C[y], ms=9, alpha=.8)
            ax.axvline(thr, color="k", ls="--", lw=1.4); ax.text(thr, ax.get_ylim()[1] * .97, f" FDR5% thr {thr:.2f}", fontsize=8, va="top")
            ax.set_title((f"{'Validation' if role == 'val' else 'Test'} · seed {42 + c}") if en else f"{'검증' if role == 'val' else '테스트'} · seed {42 + c}", fontsize=11); ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(0, 1)
            if c == 0: ax.set_ylabel("Density (histogram + KDE)" if en else "밀도 (히스토그램 + KDE)"); ax.legend(frameon=False, fontsize=8)
            if r == 1: ax.set_xlabel("Patient score" if en else "환자 점수")
    fig.suptitle(title, fontsize=14); fig.tight_layout(); fig.savefig(OUT / fname, dpi=140); plt.close(fig)


hist_kde("Frozen UNI2-h + ABMIL", "kde_hist_frozen.png", "Frozen UNI2-h + ABMIL: 검증(위)·테스트(아래), 점선 = 검증 음성 FDR 5% 임계값 (환자 점수, 막대=히스토그램, 선=KDE, 아래 눈금=개별 환자)")
hist_kde("Full FT lr 1e-7 + ABMIL", "kde_hist_ft_1e-7.png", "Full fine-tune (lr 1e-7) + ABMIL: 검증(위)·테스트(아래), 점선 = FDR 5% 임계값")
hist_kde("Frozen UNI2-h + ABMIL", "kde_hist_frozen_en.png", "Frozen UNI2-h + ABMIL: validation (top) / test (bottom); dashed line = FDR 5% threshold from validation negatives (bars = histogram, line = KDE, ticks = individual patients)", en=True)
print("done ->", OUT)
