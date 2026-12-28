"""Data + figures for the 11/19 lab-meeting deck (scripts/deck_builders/build_lab_meeting8.js):  frozen vs full fine-tune (FDR table, KDE of test scores, loss curves) + overfitting diagnostics.
    PYTHONPATH=src python scripts/make_lm8_data.py   ->  reports/lm8/data.json and reports/lm8/*.png  (Hangul font)"""
import json, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score
plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
EN = "--en" in sys.argv; SUF = "_en" if EN else ""   # --en: English figure labels (*_en.png), data.json untouched
TR = {"음성(WT)": "WT (negative)", "양성(EGFR)": "EGFR-positive", "5개 합산": "5 splits pooled", "환자 점수 (테스트)": "Patient score (test)", "밀도 (KDE)": "Density (KDE)",
      "환자 점수 (테스트, 5개 스플릿 합산)": "Patient score (test, 5 splits pooled)", "FT lr 3e-7 (초반 체크포인트)": "FT lr 3e-7 (early ckpt)", "FT lr 1e-7 (초반 체크포인트)": "FT lr 1e-7 (early ckpt)", "FT lr 3e-8 (초반 체크포인트)": "FT lr 3e-8 (early ckpt)",
      "FT lr 1e-6 (3 epoch)": "FT lr 1e-6 (epoch-1 ckpt)", "FT lr 1e-7 + ABMIL": "FT lr 1e-7 + ABMIL", "가중 BCE loss (패치 단위)": "Weighted BCE loss (patch level)", "실선: 검증 loss, 점선: 학습 loss (5개 스플릿 평균)": "Solid: validation loss, dashed: training loss (mean of 5 splits)",
      " 검증": " val", "검증 패치 ROC-AUC": "Validation patch ROC-AUC", "순위 능력(AUC)은 거의 변하지 않음": "Ranking ability (AUC) barely changes", "밀도": "Density"}
K = (lambda x: TR.get(x, x)) if EN else (lambda x: x)
OUT = "reports/lm8"; RED, GREY, BLUE = "#76172B", "#8a949e", "#2A6F97"
G = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label
SW = pd.read_csv("runs/ft_sweep/fdr_by_split.csv")
FZ = "UNI2-h frozen + ABMIL"
# ---- models shown (display name, model key in fdr_by_split.csv, scores csv, method)
MODELS = [("frozen", FZ, "runs/egfr_prof_uni2h/splits_scores.csv", "abmil"),
          ("FT lr 1e-6", "full FT lr 1e-6 (11/12)", "runs/egfr_uni2h_ft_full/scores.csv", "uni2h_ft_abmil"),
          ("FT lr 1e-7", "full FT lr 1e-7", "runs/ft_sweep/lr1e-7/scores.csv", "uni2h_ft_abmil"),
          ("FT lr 3e-8", "full FT lr 3e-8", "runs/ft_sweep/lr3e-8/scores.csv", "uni2h_ft_abmil"),
          ("A2 lr 3e-7", "A2 lr 3e-7 (best-val ckpt, 0.25-ep eval)", "runs/ft2/A2_lr3e-7/scores.csv", "uni2h_ft_abmil"),
          ("A2 lr 1e-7", "A2 lr 1e-7 (best-val ckpt, 0.25-ep eval)", "runs/ft2/A2_finer_eval/scores.csv", "uni2h_ft_abmil"),
          ("A2 lr 3e-8", "A2 lr 3e-8 (best-val ckpt, 0.25-ep eval)", "runs/ft2/A2_lr3e-8/scores.csv", "uni2h_ft_abmil")]
ms = lambda x, d=2: f"{x.mean():.{d}f} ± {x.std():.{d}f}"
data = {"models": {}, "per_split": {}, "reg": [], "curves": {}}
for disp, key, _, _ in MODELS:
    for a in (0.05, 0.01):
        d = SW[(SW.model == key) & np.isclose(SW.fdr, a)]; assert len(d) == 5, (key, a, len(d))
        data["models"][f"{disp}|{a}"] = dict(tp=ms(d.tp, 1), fp=ms(d.fp, 1), fn=ms(d.fn, 1), tn=ms(d.tn, 1), w_tp=ms(d.w_tp), w_fp=ms(d.w_fp), w_fn=ms(d.w_fn), w_tn=ms(d.w_tn), fpr=ms(d.test_fpr, 3), recall=ms(d.pos_recall),
                                             bal=ms(d.bal_f1), binP=ms(d.pos_precision), auc=ms(d.auc), pr=ms(d.pr_auc), prw=ms(d.pr_auc_w), thr=ms(d.thr))
    d = SW[(SW.model == key) & np.isclose(SW.fdr, 0.05)].sort_values("run"); data["per_split"][disp] = [dict(split=int(r.run) + 42, thr=round(r.thr, 3), tp=int(r.tp), fp=int(r.fp), fn=int(r.fn), tn=int(r.tn), w_tp=round(r.w_tp, 1), w_fp=round(r.w_fp, 2), w_fn=round(r.w_fn, 1), w_tn=round(r.w_tn, 2), recall=round(r.pos_recall, 2), bal=round(r.bal_f1, 3), auc=round(r.auc, 3)) for r in d.itertuples()]
# ---- regularisers (split 42 only)
R = pd.read_csv("runs/ft2/summary.csv"); R = R[R.split == 42]
for r in R.itertuples(): data["reg"].append(dict(exp=r.exp, best_ep=r.best_epoch, vl_best=round(r.val_loss_best, 3), vl_last=round(r.val_loss_last, 3), patch_auc=round(r.patch_val_auc_best, 3), abmil_test=round(r.abmil_test_auc, 3)))
# ---- curves (patch-level val loss) stats of A2 runs
for disp, p in (("A2 lr 3e-7", "runs/ft2/A2_lr3e-7"), ("A2 lr 1e-7", "runs/ft2/A2_finer_eval"), ("A2 lr 3e-8", "runs/ft2/A2_lr3e-8")):
    L = pd.read_csv(p + "/loss_curve.csv"); per = []
    for run, g in L.groupby("run"):
        i = g.val_loss.idxmin(); per.append(dict(min=g.val_loss.min(), ep=g.loc[i, "epoch"], last=g.val_loss.iloc[-1], tr_last=g.train_loss.iloc[-1], auc=g.loc[i, "val_patch_auc"]))
    P = pd.DataFrame(per); data["curves"][disp] = dict(min=ms(P["min"], 3), ep=f"{P.ep.mean():.2f}", last=ms(P["last"], 2), tr_last=ms(P.tr_last, 2), auc=ms(P.auc, 3))
if not EN: json.dump(data, open(f"{OUT}/data.json", "w"), ensure_ascii=False, indent=1)


def scores(path, meth):
    S = pd.read_csv(path); return S[(S.method == meth) & (S.role == "test")].assign(y=lambda d: d.case.map(G).astype(int))


def kde(ax, d, title, legend=True):
    xs = np.linspace(0, 1, 300)
    for y, lab, c in ((0, K("음성(WT)"), GREY), (1, K("양성(EGFR)"), RED)):
        v = d[d.y == y].score.values
        if len(v) > 2 and np.std(v) > 0: ax.plot(xs, gaussian_kde(v, bw_method=0.25)(xs), color=c, lw=2.6, label=f"{lab} n={len(v)}")
        ax.plot(v, np.full(len(v), -0.12 - 0.12 * y), "|", color=c, ms=8, alpha=.7)
    ax.set_title(f"{title}  (AUC {roc_auc_score(d.y, d.score):.2f})", fontsize=13); ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(0, 1); ax.tick_params(labelsize=11)
    if legend: ax.legend(frameon=False, fontsize=10)


# ---- fig 1: frozen KDE: 5 splits + pooled
Sz = scores(MODELS[0][2], MODELS[0][3]); fig, ax = plt.subplots(1, 6, figsize=(22, 3.9), sharex=True)
for c, run in enumerate([0, 1, 2, 3, 4, "all"]):
    kde(ax[c], Sz if run == "all" else Sz[Sz.run == run], K("5개 합산") if run == "all" else (f"Split {42 + run}" if EN else f"스플릿 {42 + run}"), legend=(c == 0)); ax[c].set_xlabel(K("환자 점수 (테스트)"), fontsize=12)
ax[0].set_ylabel(K("밀도 (KDE)"), fontsize=12); fig.tight_layout(); fig.savefig(f"{OUT}/kde_frozen{SUF}.png", dpi=170); plt.close(fig)
# ---- fig 2: pooled KDE frozen vs fine-tunes
sel = [MODELS[0], MODELS[1], MODELS[4], MODELS[5], MODELS[6]]
fig, ax = plt.subplots(1, 5, figsize=(21, 3.9), sharex=True)
names = ["frozen + ABMIL", K("FT lr 1e-6 (3 epoch)"), K("FT lr 3e-7 (초반 체크포인트)"), K("FT lr 1e-7 (초반 체크포인트)"), K("FT lr 3e-8 (초반 체크포인트)")]
for c, ((disp, _, p, m), nm) in enumerate(zip(sel, names)): kde(ax[c], scores(p, m), nm, legend=(c == 0)); ax[c].set_xlabel(K("환자 점수 (테스트, 5개 스플릿 합산)"), fontsize=11)
ax[0].set_ylabel(K("밀도 (KDE)"), fontsize=12); fig.tight_layout(); fig.savefig(f"{OUT}/kde_ft_pooled{SUF}.png", dpi=170); plt.close(fig)
# ---- fig 3: per split, frozen (top) vs FT A2 lr 1e-7 (bottom)
fig, axes = plt.subplots(2, 6, figsize=(22, 6.6), sharex=True)
for r, (nm, (disp, _, p, m)) in enumerate((("frozen + ABMIL", MODELS[0]), ("FT lr 1e-7 + ABMIL", MODELS[5]))):
    S = scores(p, m)
    for c, run in enumerate([0, 1, 2, 3, 4, "all"]):
        kde(axes[r, c], S if run == "all" else S[S.run == run], K("5개 합산") if run == "all" else (f"Split {42 + run}" if EN else f"스플릿 {42 + run}"), legend=(c == 0 and r == 0))
        if r == 1: axes[r, c].set_xlabel(K("환자 점수 (테스트)"), fontsize=12)
    axes[r, 0].set_ylabel(nm + "\n" + K("밀도"), fontsize=12)
fig.tight_layout(); fig.savefig(f"{OUT}/kde_frozen_vs_ft_by_split{SUF}.png", dpi=150); plt.close(fig)
# ---- fig 4: fine-tune loss curves (patch level, A2 runs mean over 5 splits)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4)); cols = {"A2 lr 3e-7": "#D97706", "A2 lr 1e-7": RED, "A2 lr 3e-8": BLUE}
for disp, p in (("A2 lr 3e-7", "runs/ft2/A2_lr3e-7"), ("A2 lr 1e-7", "runs/ft2/A2_finer_eval"), ("A2 lr 3e-8", "runs/ft2/A2_lr3e-8")):
    L = pd.read_csv(p + "/loss_curve.csv"); g = L.groupby("epoch")[["train_loss", "val_loss", "val_patch_auc"]].mean()
    ax[0].plot(g.index, g.val_loss, "-o", color=cols[disp], lw=2.2, ms=4, label=disp.replace("A2 ", "") + K(" 검증")); ax[0].plot(g.index, g.train_loss, "--", color=cols[disp], lw=1.6, alpha=.8)
    ax[1].plot(g.index, g.val_patch_auc, "-o", color=cols[disp], lw=2.2, ms=4, label=disp.replace("A2 ", ""))
ax[0].set_xlabel("epoch", fontsize=12); ax[0].set_ylabel(K("가중 BCE loss (패치 단위)"), fontsize=12); ax[0].set_title(K("실선: 검증 loss, 점선: 학습 loss (5개 스플릿 평균)"), fontsize=12); ax[0].legend(frameon=False, fontsize=11)
ax[1].set_xlabel("epoch", fontsize=12); ax[1].set_ylabel(K("검증 패치 ROC-AUC"), fontsize=12); ax[1].set_title(K("순위 능력(AUC)은 거의 변하지 않음"), fontsize=12); ax[1].set_ylim(0.6, 0.85); ax[1].legend(frameon=False, fontsize=11)
for a in ax: a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/ft_loss_curves{SUF}.png", dpi=170); plt.close(fig)
if not EN:
    # ---- fig 5: diagnostics
    D = "runs/label_noise_diag/"; fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
    a = pd.read_csv(D + "abmil_curve.csv"); m = a.groupby("epoch")[["train_loss", "val_loss"]].mean()
    for r, g in a.groupby("run"): ax[0].plot(g.epoch, g.val_loss, color=RED, alpha=.35); ax[0].plot(g.epoch, g.train_loss, color=GREY, alpha=.35)
    ax[0].plot(m.index, m.val_loss, color=RED, lw=3, label="검증 loss (평균)"); ax[0].plot(m.index, m.train_loss, color="#4b5563", lw=3, label="학습 loss (평균)"); ax[0].axhline(1.331, ls=":", c="k"); ax[0].text(30, 1.55, "상수 예측 1.33", ha="right", fontsize=11)
    ax[0].set_title("frozen ABMIL 30 epoch (조기종료 없음)", fontsize=13); ax[0].set_xlabel("epoch", fontsize=12); ax[0].set_ylabel("가중 BCE loss (환자 단위)", fontsize=12); ax[0].legend(frameon=False, fontsize=11, loc="center right")
    real = pd.read_csv(D + "real_linear.csv"); sh = pd.read_csv(D + "shuffle_linear.csv")
    g = sh.groupby("epoch").val_loss.agg(["mean", "std"]); ax[1].fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=GREY, alpha=.3); ax[1].plot(g.index, g["mean"], color=GREY, lw=3, label="라벨 셔플 (신호 없음, 50회)")
    g = real.groupby("epoch").val_loss.agg(["mean", "std"]); ax[1].fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=RED, alpha=.25); ax[1].plot(g.index, g["mean"], color=RED, lw=3, label="실제 EGFR 라벨 (5개 스플릿)")
    cv = pd.concat([real.groupby("run").const_val_loss.first()]).mean(); ax[1].axhline(cv, ls=":", c="k"); ax[1].text(4, cv - 0.18, "상수 예측(실제 라벨 기준)", ha="right", fontsize=11)
    ax[1].set_title("선형 패치 분류기: 신호가 없어도 같은 모양", fontsize=13); ax[1].set_xlabel("epoch", fontsize=12); ax[1].set_ylabel("검증 loss", fontsize=12); ax[1].legend(frameon=False, fontsize=11)
    y = pd.read_csv(D + "synth.csv"); pal = {0.0: BLUE, 0.25: "#6BA3C4", 0.5: GREY, 0.75: "#C77D7D", 1.0: RED}
    for rho, g in y.groupby("rho"): gg = g.groupby("epoch").val_loss.mean(); ax[2].plot(gg.index, gg.values, color=pal[rho], lw=2.8, label=f"rho={rho:g} (노이즈 {g.noise_frac_train.mean() * 100:.0f}%)")
    ax[2].set_title("합성 실험: 노이즈가 클수록 일찍 오른다", fontsize=13); ax[2].set_xlabel("epoch", fontsize=12); ax[2].set_ylabel("검증 loss", fontsize=12); ax[2].legend(frameon=False, fontsize=10, loc="center right")
    for a_ in ax: a_.spines[["top", "right"]].set_visible(False); a_.tick_params(labelsize=11)
    fig.tight_layout(); fig.savefig(f"{OUT}/diag_overfit.png", dpi=170); plt.close(fig)
    
print(json.dumps(data["models"]["frozen|0.05"], ensure_ascii=False)); print(json.dumps(data["curves"], ensure_ascii=False)); print(data["reg"][:3])
