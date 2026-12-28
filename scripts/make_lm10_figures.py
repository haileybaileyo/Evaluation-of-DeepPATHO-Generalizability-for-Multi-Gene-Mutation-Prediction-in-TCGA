"""Figures for the 11/26 lab meeting (Korean + English): ft3 learning curves (q1/q2/q3, seed 42) and the LR range test (seed 42).
Test columns are NOT plotted (look-only, never for selection/report).   PYTHONPATH=src python scripts/make_lm10_figures.py"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Noto Sans CJK JP"
T = {"ko": dict(q1="q1  일정 3e-6", q2="q2  cosine 3e-6", q3="q3  cosine 1e-5", auc="val 환자 AUC", xl="학습률 (백본, 로그 눈금)", yl="train loss (EMA)", rt="LR range test (seed 42, 환자당 최대 64 패치)", sfx=""),
     "en": dict(q1="q1  const 3e-6", q2="q2  cosine 3e-6", q3="q3  cosine 1e-5", auc="val patient AUC", xl="backbone learning rate (log scale)", yl="train loss (EMA)", rt="LR range test (seed 42, up to 64 patches per patient)", sfx="_en")}
R = [("q1", "runs/ft3/q1_const_3e-6", "#6B7280", "-"), ("q2", "runs/ft3/q2_cosine_3e-6", "#76172B", "-"), ("q3", "runs/ft3/q3_cosine_1e-5", "#2A6F97", "--")]
for L, t in T.items():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for k, p, c, ls in R:
        d = pd.read_csv(p + "/loss_curve.csv")
        for a, col in zip(ax, ["train_loss", "val_loss", "val_patient_auc"]): a.plot(d.epoch, d[col], color=c, ls=ls, lw=2, label=t[k])
    for a, ttl in zip(ax, ["train loss", "val loss", t["auc"]]):
        a.set_title(ttl, fontsize=13, fontweight="bold"); a.set_xlabel("epoch"); a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False)
    ax[1].legend(frameon=False, fontsize=10); plt.tight_layout(); plt.savefig(f"reports/lm10/learning_curves{t['sfx']}.png", dpi=170); plt.close(fig)
    d = pd.read_csv("runs/ft3/lr_range/lr_range_42.csv"); fig, a = plt.subplots(figsize=(9.8, 5.6))
    a.plot(d.lr, d.loss, color="#d9d9d9", lw=1.5); a.plot(d.lr, d.loss_ema, color="#76172B", lw=2.2); a.set_xscale("log")
    a.set_xlabel(t["xl"]); a.set_ylabel(t["yl"]); a.set_title(t["rt"], fontsize=13); a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"reports/lm10/lr_range_test{t['sfx']}.png", dpi=130); plt.close(fig)
print("ok")
