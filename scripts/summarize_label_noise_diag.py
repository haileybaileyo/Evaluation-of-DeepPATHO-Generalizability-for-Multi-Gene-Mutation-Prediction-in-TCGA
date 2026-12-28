"""Tables + figure for runs/label_noise_diag/*.csv  ->  reports/label_noise_diag/{summary.md,curves.png}   PYTHONPATH=src python scripts/summarize_label_noise_diag.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from pathlib import Path
R = Path("runs/label_noise_diag"); O = Path("reports/label_noise_diag"); O.mkdir(parents=True, exist_ok=True); md = []
ms = lambda s: f"{s.mean():.3f}±{s.std():.3f}"


def per_run(df, keys, loss="val_loss"):
    """per run: min val loss, epoch of min, last, rise=last-min, const baseline, gap to const"""
    rows = []
    for k, d in df.groupby(keys):
        d = d.sort_values("epoch"); i = d[loss].idxmin(); r = dict(zip(keys if isinstance(keys, list) else [keys], k if isinstance(k, tuple) else [k]))
        r.update(min=d[loss].min(), best_ep=d.loc[i, "epoch"], last=d[loss].iloc[-1], rise=d[loss].iloc[-1] - d[loss].min(), final_ep=d.epoch.max(), n_pts=len(d))
        for c in ("const_val_loss", "val_patient_auc", "test_patient_auc", "val_patch_auc", "val_patch_auc_clean", "val_auc", "test_auc", "train_loss"):
            if c in d: r[c + "_at_min"] = d.loc[i, c]; r[c + "_last"] = d[c].iloc[-1]
        rows.append(r)
    return pd.DataFrame(rows)


def line(name, d, extra=()):
    s = f"| {name} | {ms(d['min'])} | {d.best_ep.mean():.2f} | {ms(d['last'])} | {ms(d['rise'])} |"
    for c in extra: s += f" {ms(d[c]) if c in d else '-'} |"
    return s + "\n"


fig, ax = plt.subplots(2, 3, figsize=(17, 9)); ax = ax.ravel()
# ---- 0. real frozen linear patch classifier (reference, scripts/patch_classifier_frozen.py)
real = pd.read_csv(R / "real_linear.csv"); rr = per_run(real, ["run"])
md.append("## 0. 기준: 실제 EGFR 라벨, frozen 선형 패치 분류기 (5 split)\n\n| 조건 | 최소 val loss | 최소 epoch | 마지막 loss | 상승폭(마지막-최소) |\n|---|---|---|---|---|\n" + line("EGFR 실제 라벨", rr) + "\n")
for r, d in real.groupby("run"): ax[0].plot(d.epoch, d.val_loss, color="#76172B", alpha=.5)
ax[0].set_title("real EGFR labels (linear patch clf) val loss"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("val loss")
# ---- 1. ABMIL curve
p = R / "abmil_curve.csv"
if p.exists():
    a = pd.read_csv(p); ar = per_run(a, ["run"]); m = a.groupby("epoch")[["train_loss", "val_loss", "val_auc", "test_auc"]].mean()
    md.append("## 1. frozen ABMIL 30 epoch 고정 학습 곡선 (조기종료 없음)\n\n| 조건 | 최소 val loss | 최소 epoch | epoch 30 loss | 상승폭 |\n|---|---|---|---|---|\n" + line("ABMIL 실제 라벨", ar) +
              f"\n상수 예측 기준(patient-level) val loss = 1.331 (이전 계산). epoch별 평균(5 split):\n\n" + "```\n" + m.loc[[1, 2, 3, 5, 10, 15, 20, 30]].round(3).to_string() + "\n```" + "\n\n")
    for r, d in a.groupby("run"): ax[1].plot(d.epoch, d.val_loss, color="#76172B", alpha=.4); ax[1].plot(d.epoch, d.train_loss, color="#8a949e", alpha=.4)
    ax[1].axhline(1.331, ls=":", c="k"); ax[1].set_title("frozen ABMIL: val (red) / train (grey) loss"); ax[1].set_xlabel("epoch")
# ---- 2. shuffle
pl = R / "shuffle_linear.csv"
if pl.exists():
    s = pd.read_csv(pl); sr = per_run(s, ["run", "perm"]); sr["gap_to_const"] = sr["min"] - sr["const_val_loss_at_min"]; rr["gap_to_const"] = rr["min"] - rr["const_val_loss_at_min"]
    md.append("## 2. 환자 라벨 셔플 (신호 없음) vs 실제 라벨 — 선형 패치 분류기\n\n| 조건 | 최소 val loss | 최소 epoch | 마지막 loss | 상승폭 | (최소 − 상수예측 loss) | 최소 지점 val patient AUC |\n|---|---|---|---|---|---|---|\n" +
              line("실제 라벨", rr, ["gap_to_const", "val_patient_auc_at_min"]) + line("셔플 라벨 (5 split×10)", sr, ["gap_to_const", "val_patient_auc_at_min"]) + "\n")
    for _, d in s.groupby(["run", "perm"]): ax[2].plot(d.epoch, d.val_loss, color="#8a949e", alpha=.4)
    for r, d in real.groupby("run"): ax[2].plot(d.epoch, d.val_loss, color="#76172B", alpha=.5)
    ax[2].set_title("val loss: real (red) vs shuffled labels (grey)"); ax[2].set_xlabel("epoch")
pa = R / "shuffle_abmil.csv"
if pa.exists():
    sa = pd.read_csv(pa); sar = per_run(sa, ["run", "perm"]); md.append("### 2b. 셔플 — ABMIL (30 epoch)\n\n| 조건 | 최소 val loss | 최소 epoch | epoch 30 loss | 상승폭 |\n|---|---|---|---|---|\n" + (line("ABMIL 실제", ar) if p.exists() else "") + line("ABMIL 셔플", sar) + "\n")
# ---- 3. sample size
p = R / "samplesize.csv"
if p.exists():
    z = pd.read_csv(p); zr = per_run(z, ["run", "frac", "rep"]); zr = zr.merge(z.groupby(["run", "frac", "rep"]).n_pos.first().reset_index())
    t = "## 3. 학습 환자 수 줄이기 (선형 패치 분류기, 실제 라벨)\n\n| 학습 환자 비율 (양성 환자 수) | 최소 val loss | 최소 epoch | 마지막 loss | 상승폭 | 최소 지점 test patient AUC |\n|---|---|---|---|---|---|\n"
    for f, d in zr.groupby("frac"): t += line(f"{int(f * 100)}% ({d.n_pos.mean():.1f}명)", d, ["test_patient_auc_at_min"])
    t += line("100% (≈25명)", rr, ["test_patient_auc_at_min"]) if "test_patient_auc_at_min" in rr else line("100% (≈25명)", rr); md.append(t + "\n")
    for f, d in z.groupby("frac"): g = d.groupby("epoch").val_loss.mean(); ax[3].plot(g.index, g.values, label=f"{int(f * 100)}%")
    ax[3].plot(real.groupby("epoch").val_loss.mean(), label="100%", color="k"); ax[3].legend(); ax[3].set_title("train-patient fraction: mean val loss"); ax[3].set_xlabel("epoch")
# ---- 4. topk
p = R / "topk.csv"
if p.exists():
    k = pd.read_csv(p); kr = per_run(k, ["run", "cond"]); t = "## 4. HC-FT식 정제: 양성 환자의 상위 K% 패치(어텐션×확률)만 양성으로 사용\n\n주의: val loss는 '환자 라벨을 모든 패치에 붙인' 기준이라 정제 모델에는 불리하게 측정됩니다. 비교 지표는 환자 단위 AUC.\n\n| 조건 | 양성 패치 수 | 최소 val loss | 최소 epoch | 상승폭 | val patient AUC (최소 val loss 지점) | test patient AUC (최소 val loss 지점) | test patient AUC (epoch 4) |\n|---|---|---|---|---|---|---|---|\n"
    order = ["all100", "top50", "top25", "top10", "top5", "random25", "random10"]
    for c in order:
        d = kr[kr.cond == c]
        if len(d): t += f"| {c} | {k[k.cond == c].groupby('run').n_train_pos_patches.first().mean():.0f} | {ms(d['min'])} | {d.best_ep.mean():.2f} | {ms(d.rise)} | {ms(d.val_patient_auc_at_min)} | {ms(d.test_patient_auc_at_min)} | {ms(d.test_patient_auc_last)} |\n"
    md.append(t + "\n")
    for c, col in zip(["all100", "top10", "random10"], ["#76172B", "#1b6ca8", "#8a949e"]):
        g = k[k.cond == c].groupby("epoch").test_patient_auc.mean()
        if len(g): ax[4].plot(g.index, g.values, label=c, color=col)
    ax[4].legend(); ax[4].set_title("test patient AUC vs epoch (cleaned vs all vs random)"); ax[4].set_xlabel("epoch")
# ---- 5. synth
p = R / "synth.csv"
if p.exists():
    y = pd.read_csv(p); yr = per_run(y, ["run", "teacher", "rho"]); yr = yr.merge(y.groupby(["run", "teacher", "rho"]).noise_frac_train.first().reset_index())
    t = "## 5. 통제된 합성 노이즈 실험 (같은 환자·임베딩, rho=환자 라벨 비중, 1=우리 설정)\n\n| rho | 학습 패치 라벨 노이즈 비율 | 최소 val loss | 최소 epoch | 마지막 loss | 상승폭 | 최소 지점 val patch AUC (깨끗한 라벨 기준) |\n|---|---|---|---|---|---|---|\n"
    for r_, d in yr.groupby("rho"): t += f"| {r_} | {d.noise_frac_train.mean():.2f} | {ms(d['min'])} | {d.best_ep.mean():.2f} | {ms(d['last'])} | {ms(d.rise)} | {ms(d.val_patch_auc_clean_at_min) if 'val_patch_auc_clean_at_min' in d else '-'} |\n"
    md.append(t + "\n")
    for r_, d in y.groupby("rho"): g = d.groupby("epoch").val_loss.mean(); ax[5].plot(g.index, g.values, label=f"rho={r_}")
    ax[5].legend(); ax[5].set_title("synthetic: mean val loss by noise level"); ax[5].set_xlabel("epoch")
fig.tight_layout(); fig.savefig(O / "curves.png", dpi=130); (O / "summary.md").write_text("# 라벨 노이즈 검증 실험 요약 (자동 생성)\n\n" + "".join(md)); print("".join(md))
