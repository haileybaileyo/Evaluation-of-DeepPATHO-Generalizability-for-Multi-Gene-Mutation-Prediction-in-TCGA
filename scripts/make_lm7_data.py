"""Data + figure for the 11/13 lab-meeting deck (scripts/deck_builders/build_lab_meeting7.js): FDR results of two models and the full fine-tune loss curve.
    PYTHONPATH=src python scripts/fdr_two_models.py && python scripts/make_lm7_data.py   ->  reports/lm7/data.json, reports/lm7/loss_full_ft.png
Re-run both after more splits of runs/egfr_uni2h_ft_full finish, then rebuild the deck."""
import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False  # Hangul glyphs

OUT = "reports/lm7"; os.makedirs(OUT, exist_ok=True)
R = pd.read_csv("runs/fdr_two_models_by_split.csv")
FROZEN, FULL = "UNI2-h frozen + ABMIL", "UNI2-h full fine-tune + ABMIL"


def fmt(x, d=2):
    m, s, n = x.mean(), x.std(), len(x)
    return f"{m:.{d}f} ± {s:.{d}f}" if n > 1 else f"{m:.{d}f}"


data = {"models": {}, "per_split": [], "example": {}}
for model in (FROZEN, FULL):
    for a in (0.05, 0.01):
        d = R[(R.model == model) & (np.isclose(R.fdr, a))]
        if d.empty: continue
        data["models"][f"{model}|{a}"] = dict(n=len(d), runs=[int(r) + 42 for r in d.run],
            tp=fmt(d.tp, 1), fp=fmt(d.fp, 1), fn=fmt(d.fn, 1), tn=fmt(d.tn, 1), test_fpr=fmt(d.test_fpr, 3), pos_recall=fmt(d.pos_recall), pos_precision=fmt(d.pos_precision),
            bal=fmt(d.bal_f1), auc=fmt(d.auc), auc_w=fmt(d.auc_w), pr_auc=fmt(d.pr_auc), pr_auc_w=fmt(d.pr_auc_w))
data["per_split"] = [dict(model=r.model, split=int(r.run) + 42, fdr=r.fdr, tp=int(r.tp), fp=int(r.fp), fn=int(r.fn), tn=int(r.tn), recall=round(r.pos_recall, 2), bal=round(r.bal_f1, 3), auc=round(r.auc, 3)) for r in R.itertuples()]
e = R[(R.model == FROZEN) & (R.run == 0) & np.isclose(R.fdr, 0.05)].iloc[0]
data["example"] = dict(tp=int(e.tp), fp=int(e.fp), fn=int(e.fn), tn=int(e.tn))
L = pd.read_csv("runs/egfr_uni2h_ft_full/loss_curve.csv"); data["loss"] = L.round(3).to_dict("records")
json.dump(data, open(f"{OUT}/data.json", "w"), ensure_ascii=False, indent=1)

fig, ax = plt.subplots(figsize=(6.2, 4.2)); cT, cV = "#2A6F97", "#D97706"
for i, (run, g) in enumerate(L.groupby("run")):
    ax.plot(g.epoch, g.train_loss, "-o", color=cT, lw=2, alpha=1 if i == 0 else .5); ax.plot(g.epoch, g.val_loss, "-o", color=cV, lw=2, alpha=1 if i == 0 else .5)
g = L[L.run == L.run.min()]
ax.annotate("검증 loss", (g.epoch.iloc[-1], g.val_loss.iloc[-1]), xytext=(-8, 8), textcoords="offset points", ha="right", color=cV, fontsize=13, fontweight="bold")
ax.annotate("학습 loss", (g.epoch.iloc[-1], g.train_loss.iloc[-1]), xytext=(-8, 10), textcoords="offset points", ha="right", color=cT, fontsize=13, fontweight="bold")
ax.set_xticks(sorted(L.epoch.unique())); ax.set_xlabel("epoch", fontsize=12); ax.set_ylabel("가중 BCE loss (pos_weight)", fontsize=12); ax.set_ylim(0, max(7, L.val_loss.max() * 1.1))
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11); fig.tight_layout(); fig.savefig(f"{OUT}/loss_full_ft.png", dpi=200)
print(json.dumps({k: v for k, v in data["models"].items()}, ensure_ascii=False, indent=1)[:1500]); print(data["example"])
