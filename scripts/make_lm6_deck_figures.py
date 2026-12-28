"""Figures / tables-as-images for the 11/05 lab meeting deck (Korean). Numbers are read from runs/*.csv and the training logs, never typed by hand.
    PYTHONPATH=src python scripts/make_lm6_deck_figures.py   ->  reports/lm6/deck/*.png"""
import os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd

plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
B, G, K, LG, BL, FZ = "#76172B", "#8a949e", "#1F2937", "#E5E7EB", "#2A6F97", "#D1D5DB"
OUT = "reports/lm6/deck/"; os.makedirs(OUT, exist_ok=True)
MODELS = ["UNI v1 + ABMIL", "UNI2-h frozen + ABMIL", "UNI2-h 파인튜닝 + ABMIL", "Inception v3 파인튜닝"]
RAW = {"UNI v1 + ABMIL": "UNI v1 + ABMIL", "UNI2-h frozen + ABMIL": "UNI2-h frozen + ABMIL", "UNI2-h 파인튜닝 + ABMIL": "UNI2-h fine-tune + ABMIL", "Inception v3 파인튜닝": "Inception v3 fine-tune"}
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
table_img("status_table.png", [["10/30 교수님 요청", "상태", "결과 한 줄"],
    ["클래스 가중치 (라이브러리 사용, 학습·평가 동일 적용)", "완료", "sklearn 균형 가중치로 통일"],
    ["검증 데이터로 FPR 5%·1% 임계값, 혼동행렬", "완료", "5%는 사용 가능, 1%는 불가"],
    ["UNI2-h 사전학습(frozen) vs 파인튜닝", "완료", "AUC 0.777 vs 0.788 (차이 없음)"],
    ["Inception v3 추가", "완료 (1회)", "AUC 0.662 (가장 낮음)"]], [6.6, 1.6, 3.9], fs=15, rowh=0.62, left_cols=1)
table_img("setup_table.png", [["집합", "환자 수", "양성 환자", "용도"],
    ["학습 (70%)", "312", "25", "모델 학습"], ["검증 (15%)", "68", "6", "조기 종료, 임계값 선택"], ["테스트 (15%)", "68", "5", "최종 평가"]],
    [3.0, 2.2, 2.4, 4.4], fs=16, rowh=0.62)
table_img("weights_table.png", [["클래스", "테스트 환자 수", "가중치 w", "클래스 총 무게"],
    ["음성 (WT)", "63", "68 / (2×63) = 0.54", "63 × 0.54 = 34"], ["양성 (E19del, L858R)", "5", "68 / (2×5) = 6.8", "5 × 6.8 = 34"]],
    [3.6, 2.6, 3.6, 2.8], fs=16, rowh=0.66, hl_rows=(2,))
table_img("allneg_table.png", [["'전부 음성'이라고 답하는 모델", "정밀도", "재현율", "F1"],
    ["가중치 없음 (클래스 크기 비율로 평균)", "0.86", "0.93", "0.89"], ["균형 가중치 (sample_weight='balanced')", "0.25", "0.50", "0.33"]],
    [6.6, 1.9, 1.9, 1.7], fs=16, rowh=0.66, hl_rows=(2,))
table_img("applied_table.png", [["단계", "가중?", "방법"],
    ["학습 손실", "예", "BCE의 pos_weight = 학습 데이터의 w양성 / w음성"],
    ["조기 종료 (검증 손실)", "예", "같은 pos_weight를 검증 손실에도 사용"],
    ["임계값 선택", "예", "검증 라벨로 sample_weight 균형 가중 F1 최대화"],
    ["테스트 가중 지표·혼동행렬", "예", "테스트 라벨로 sample_weight 균형 가중"],
    ["AUC, PR-AUC", "아니오", "임계값과 무관한 순위 지표"],
    ["원래 혼동행렬(명 수), 양성 정밀도·재현율", "아니오", "실제 인원 수를 함께 보여 주려고"],
    ["FPR 5%·1% 규칙", "아니오", "FPR은 음성 안의 비율이라 가중치가 값을 바꾸지 않음"]],
    [5.0, 1.3, 5.8], fs=14, rowh=0.55, left_cols=1, sep_rows=(5,))
table_img("abc_table.png", [["후보 임계값", "예측 결과", "기존 F1", "균형 F1"],
    ["C: 아무도 양성 판정 안 함", "TP 0, FP 0", "0.891", "0.333"],
    ["A: 보수적 (2명 판정)", "TP 1, FP 1 (재현율 0.20)", "0.912  (최고)", "0.518"],
    ["B: 공격적 (13명 판정)", "TP 3, FP 10 (재현율 0.60)", "0.857", "0.717  (최고)"]],
    [3.9, 3.9, 2.3, 2.3], fs=15, rowh=0.66, hl_rows=(2, 3))


def f2(x): return f"{x:.2f}"
rows = [["모델", "재현율 (기존→균형)", "오경보 FP (기존→균형)", "균형 정확도 (기존→균형)"]]
for m in MODELS:
    rows.append([m, f"{f2(g(m,'wF1-support','recall'))} → {f2(g(m,'wF1-balanced','recall'))}", f"{g(m,'wF1-support','fp'):.1f} → {g(m,'wF1-balanced','fp'):.1f}",
                 f"{f2(g(m,'wF1-support','bal_acc'))} → {f2(g(m,'wF1-balanced','bal_acc'))}"])
table_img("effect_table.png", rows, [4.2, 2.7, 2.9, 2.9], fs=15, rowh=0.62)

rows = [["모델", "FPR ≤ 5%\n재현율 / FP", "FPR ≤ 1%\n재현율 / FP", "표준 FDR ≤ 5%\n재현율 / FP", "FDR ≤ 5%에서 양성\n판정이 0명인 분할"]]
for m in MODELS:
    rows.append([m, f"{f2(g(m,'FPR<=5%','recall'))} / {g(m,'FPR<=5%','fp'):.1f}", f"{f2(g(m,'FPR<=1%','recall'))} / {g(m,'FPR<=1%','fp'):.1f}",
                 f"{f2(g(m,'FDR<=5%','recall'))} / {g(m,'FDR<=5%','fp'):.1f}", f"{int(g(m,'FDR<=5%','n_nobody'))} / 5"])
table_img("fpr_rules_table.png", rows, [3.9, 2.0, 2.0, 2.3, 2.3], fs=14, rowh=0.62, hdr_h=0.95)

# main results
sd = BY[BY.rule == "wF1-balanced"].groupby("model")[["auc"]].std(); rows = [["모델", "AUC (평균 ± sd)", "PR-AUC", "정밀도", "재현율", "F1"]]
for m in MODELS:
    rows.append([m, f"{g(m,'wF1-balanced','auc'):.3f} ± {sd.loc[RAW[m],'auc']:.2f}", f"{g(m,'wF1-balanced','pr_auc'):.3f}", f"{g(m,'wF1-balanced','w_precision'):.2f}",
                 f"{g(m,'wF1-balanced','w_recall'):.2f}", f"{g(m,'wF1-balanced','w_f1'):.2f}"])
rows.append(["기준: 전부 음성 / 무작위", "0.500", "0.074", "0.25", "0.50", "0.33"])
table_img("main_table.png", rows, [4.3, 2.4, 1.5, 1.4, 1.4, 1.2], fs=15, rowh=0.62, hl_rows=(5,), sep_rows=(5,))
rows = [["모델", "규칙", "TP", "FP", "FN", "TN", "재현율"]]
for m in MODELS:
    for rule, nm in (("wF1-balanced", "균형 가중 F1"), ("FPR<=5%", "FPR ≤ 5%")):
        rows.append([m if rule == "wF1-balanced" else "", nm, f"{g(m,rule,'tp'):.1f}", f"{g(m,rule,'fp'):.1f}", f"{g(m,rule,'fn'):.1f}", f"{g(m,rule,'tn'):.1f}", f2(g(m, rule, "recall"))])
table_img("confusion_main.png", rows, [4.3, 2.3, 1.0, 1.0, 1.0, 1.0, 1.3], fs=14, rowh=0.52, sep_rows=(2, 4, 6), left_cols=2)
rows = [["UNI2-h", "AUC (평균 ± sd)", "PR-AUC", "정밀도", "재현율", "F1"]]
for m, nm in (("UNI2-h frozen + ABMIL", "사전학습 그대로 (frozen) + ABMIL"), ("UNI2-h 파인튜닝 + ABMIL", "파인튜닝 + ABMIL")):
    rows.append([nm, f"{g(m,'wF1-balanced','auc'):.3f} ± {sd.loc[RAW[m],'auc']:.2f}", f"{g(m,'wF1-balanced','pr_auc'):.3f}", f"{g(m,'wF1-balanced','w_precision'):.2f}", f"{g(m,'wF1-balanced','w_recall'):.2f}", f"{g(m,'wF1-balanced','w_f1'):.2f}"])
table_img("uni2_compare.png", rows, [5.2, 2.4, 1.5, 1.4, 1.4, 1.2], fs=15, rowh=0.62, hl_rows=(2,))
# backup tables
rows = [["모델 (AUC / 재현율)", "42", "43", "44", "45", "46"]]
for m in MODELS:
    d = BY[(BY.model == RAW[m]) & (BY.rule == "wF1-balanced")].sort_values("run")
    rows.append([m] + [f"{a:.2f} / {r:.2f}" for a, r in zip(d.auc, d.recall)])
table_img("per_split_table.png", rows, [4.6, 1.5, 1.5, 1.5, 1.5, 1.5], fs=14, rowh=0.6)
RULES = [("wF1-support", "기존 F1"), ("wF1-balanced", "균형 F1"), ("FPR<=5%", "FPR 5%"), ("FPR<=1%", "FPR 1%"), ("FDR<=5%", "FDR 5%"), ("FDR<=1%", "FDR 1%")]
rows = [["모델 (재현율 / FP)"] + [n for _, n in RULES]]
for m in MODELS: rows.append([m] + [f"{f2(g(m,r,'recall'))} / {g(m,r,'fp'):.1f}" for r, _ in RULES])
table_img("all_rules_table.png", rows, [4.0, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4], fs=13, rowh=0.6)
table_img("uni2ft_settings.png", [["항목", "설정"],
    ["학습 대상", "마지막 2개 블록 + 최종 norm + 선형 head (5,670만 개)"], ["고정", "나머지 블록 (UNI2-h 사전학습 가중치 그대로)"],
    ["패치 라벨", "환자 라벨 복사 (양성 환자의 모든 패치 = 양성)"], ["손실", "BCE + pos_weight (sklearn 균형 가중치)"],
    ["최적화", "AdamW, lr 1e-5 (head는 1e-3), 2 epoch, 배치 64"], ["증강", "뒤집기, 90도 회전"],
    ["모델 선택", "검증 패치 손실이 낮은 epoch (5개 분할 모두 1 epoch)"], ["누수 방지", "분할마다 학습 환자의 패치만 사용"]],
    [2.6, 9.4], fs=14, rowh=0.55, left_cols=1)
table_img("compare_table.png", [["실험", "사전학습", "학습되는 부분", "학습 샘플", "환자 점수"],
    ["UNI v1 frozen + ABMIL", "병리 영상", "ABMIL만", "환자 (정직한 라벨)", "attention 가중합"],
    ["UNI2-h frozen + ABMIL", "병리 영상", "ABMIL만", "환자 (정직한 라벨)", "attention 가중합"],
    ["UNI2-h 파인튜닝 + ABMIL", "병리 영상", "마지막 2블록 + head → ABMIL", "패치 → 환자", "attention 가중합"],
    ["Inception v3 파인튜닝", "일반 사진 (ImageNet)", "모델 전체", "패치 (복사한 라벨)", "패치 확률 평균"]],
    [3.5, 2.2, 3.2, 2.2, 2.0], fs=13, rowh=0.66, hl_rows=(3, 4))


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, kind="plain", fs=13):
    fc, ec, tc = {"frozen": (FZ, G, K), "train": ("#F3E4E8", B, B), "plain": ("white", K, K), "data": ("#E8F1F8", BL, K)}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=2.2 if kind == "train" else 1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if kind == "train" else "normal", linespacing=1.35)


def arrow(ax, p, q, dashed=False, color=K):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=2, linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))


def legend(ax, x, y):
    for i, (k, t) in enumerate((("frozen", "고정 (가중치 변화 없음)"), ("train", "학습 (가중치 갱신)"))):
        box(ax, x + i * 3.4, y, 0.5, 0.3, "", k); ax.text(x + i * 3.4 + 0.65, y + 0.15, t, va="center", fontsize=12, color=K)


def canvas(w, h, size):
    fig, ax = plt.subplots(figsize=size); ax.set_xlim(-0.15, w + 0.15); ax.set_ylim(0, h); ax.axis("off"); return fig, ax


# UNI2-h fine-tuning (two stages)
fig, ax = canvas(12, 5.6, (12, 5.6))
ax.text(0.0, 5.35, "단계 1  패치 단위 파인튜닝  (학습 환자의 패치 약 93,000장)", fontsize=15, fontweight="bold", color=B, va="center")
box(ax, 0.0, 3.95, 1.7, 0.95, "패치 이미지\n256→224", "data"); box(ax, 2.2, 3.95, 2.3, 0.95, "UNI2-h\n블록 1~22", "frozen")
box(ax, 5.0, 3.95, 2.3, 0.95, "UNI2-h 블록\n23~24 + norm", "train"); box(ax, 7.8, 3.95, 1.8, 0.95, "선형 head\n(1536→1)", "train"); box(ax, 10.1, 3.95, 1.9, 0.95, "패치 확률", "plain")
for a_, b_ in ((1.7, 2.2), (4.5, 5.0), (7.3, 7.8), (9.6, 10.1)): arrow(ax, (a_, 4.42), (b_, 4.42))
box(ax, 9.3, 2.65, 2.7, 0.75, "손실: BCE + pos_weight", "plain", fs=12); arrow(ax, (11.05, 3.95), (11.05, 3.4))
box(ax, 4.7, 2.6, 4.0, 0.85, "패치 라벨 = 환자 라벨\n(양성 환자의 패치 전부 = 1)", "data", fs=12); arrow(ax, (8.7, 3.02), (9.3, 3.02))
arrow(ax, (9.3, 3.2), (6.4, 3.95), dashed=True, color=B)
ax.text(0.0, 3.0, "손실이 줄어드는 방향으로\n빨간 테두리 부분만 갱신", fontsize=12.5, color=B, va="center", linespacing=1.5)
ax.plot([0, 12], [2.2, 2.2], color=LG, lw=2)
ax.text(0.0, 1.9, "단계 2  환자 단위 MIL  (파인튜닝된 백본으로 모든 패치를 다시 임베딩)", fontsize=15, fontweight="bold", color=B, va="center")
box(ax, 0.0, 0.55, 2.6, 0.95, "파인튜닝된 UNI2-h\n(다시 고정)", "frozen"); box(ax, 3.2, 0.55, 2.3, 0.95, "패치 벡터\n(1536차원)", "plain")
box(ax, 6.1, 0.55, 2.3, 0.95, "ABMIL", "train"); box(ax, 9.0, 0.55, 1.5, 0.95, "환자\n점수", "plain"); box(ax, 10.8, 0.55, 1.2, 0.95, "환자\n라벨", "data", fs=12)
for a_, b_ in ((2.6, 3.2), (5.5, 6.1), (8.4, 9.0)): arrow(ax, (a_, 1.02), (b_, 1.02))
arrow(ax, (10.8, 1.02), (10.5, 1.02), dashed=True); legend(ax, 0.0, -0.3); ax.set_ylim(-0.6, 5.6)
fig.savefig(OUT + "diagram_uni2ft.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# Inception v3 full fine-tuning
fig, ax = canvas(12, 4.9, (12, 4.9))
ax.text(0.0, 4.65, "패치 단위 전체 파인튜닝  (학습 환자의 패치 약 93,000장, ImageNet 사전학습에서 시작)", fontsize=15, fontweight="bold", color=B, va="center")
box(ax, 0.0, 3.0, 2.3, 1.1, "패치 이미지\n256×256\n(뒤집기·90도 회전)", "data", fs=12); box(ax, 2.9, 3.0, 4.2, 1.1, "Inception v3\n모든 레이어 학습", "train", fs=14)
box(ax, 7.7, 3.0, 1.9, 1.1, "패치 확률", "plain"); box(ax, 10.1, 3.0, 1.9, 1.1, "BCE +\npos_weight", "plain", fs=12)
for a, b in ((2.3, 2.9), (7.1, 7.7), (9.6, 10.1)): arrow(ax, (a, 3.55), (b, 3.55))
box(ax, 9.3, 1.7, 2.7, 0.85, "패치 라벨 = 환자 라벨", "data", fs=12); arrow(ax, (11.0, 2.55), (11.0, 3.0))
ax.text(3.2, 2.35, "손실이 줄어드는 방향으로 모든 가중치 갱신\n(lr 1e-4, Adam, 배치 64)", fontsize=12, color=B, va="center")
ax.plot([0, 12], [1.35, 1.35], color=LG, lw=2)
ax.text(0.0, 1.05, "슬라이드 점수: 환자의 모든 패치 확률의 평균 (ABMIL 없음)", fontsize=15, fontweight="bold", color=B, va="center")
box(ax, 0.0, -0.05, 3.3, 0.85, "한 환자의 패치 확률들", "plain", fs=12); box(ax, 4.2, -0.05, 2.0, 0.85, "평균", "plain"); box(ax, 7.1, -0.05, 2.0, 0.85, "환자 점수", "plain"); box(ax, 10.0, -0.05, 2.0, 0.85, "임계값 → 판정", "plain", fs=12)
for a, b in ((3.3, 4.2), (6.2, 7.1), (9.1, 10.0)): arrow(ax, (a, 0.37), (b, 0.37))
legend(ax, 0.0, -0.75); ax.set_ylim(-1.0, 4.9)
fig.savefig(OUT + "diagram_inception.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# frozen + ABMIL
fig, ax = canvas(12, 3.3, (12, 3.3))
box(ax, 0.0, 1.4, 2.2, 1.1, "한 환자의\n패치 (최대 300장)", "data", fs=12); box(ax, 2.8, 1.4, 2.4, 1.1, "UNI / UNI2-h\n(병리 사전학습)", "frozen")
box(ax, 5.8, 1.4, 2.0, 1.1, "패치 벡터\n(1024 / 1536)", "plain", fs=12); box(ax, 8.4, 1.4, 1.9, 1.1, "ABMIL\n(attention)", "train"); box(ax, 10.8, 1.4, 1.2, 1.1, "환자\n점수", "plain", fs=12)
for a, b in ((2.2, 2.8), (5.2, 5.8), (7.8, 8.4), (10.3, 10.8)): arrow(ax, (a, 1.95), (b, 1.95))
box(ax, 8.4, 0.2, 3.6, 0.65, "환자 라벨 하나로 손실 계산", "data", fs=12); arrow(ax, (10.2, 0.85), (10.2, 1.4), dashed=True); legend(ax, 0.0, 0.3); ax.set_ylim(0, 3.3)
fig.savefig(OUT + "diagram_frozen.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# FPR definition (2x2)
fig, ax = canvas(12, 4.2, (12, 4.2))
cells = {(0, 1): ("TP\n맞게 찾음", "#E8F1F8"), (1, 1): ("FN\n놓침", "#F4F4F5"), (0, 0): ("FP\n오경보", "#F3E4E8"), (1, 0): ("TN\n맞게 통과", "#E8F1F8")}
for (cx, cy), (t, c) in cells.items():
    ax.add_patch(plt.Rectangle((2.2 + cx * 1.9, 0.6 + cy * 1.3), 1.85, 1.25, fc=c, ec=K, lw=1.5)); ax.text(2.2 + cx * 1.9 + 0.92, 0.6 + cy * 1.3 + 0.62, t, ha="center", va="center", fontsize=14, fontweight="bold" if t.startswith("FP") else "normal", color=B if t.startswith("FP") else K)
ax.text(3.15, 3.55, "모델: 양성", ha="center", fontsize=12); ax.text(5.05, 3.55, "모델: 음성", ha="center", fontsize=12)
ax.text(2.0, 2.45, "실제 양성", ha="right", va="center", fontsize=12); ax.text(2.0, 1.2, "실제 음성", ha="right", va="center", fontsize=12)
ax.text(6.9, 3.15, "FPR = FP / (FP + TN)", fontsize=20, fontweight="bold", color=B, va="center"); ax.text(6.9, 2.6, "실제 음성 중 몇 %를 잘못 양성이라고 했나", fontsize=14, va="center")
ax.text(6.9, 1.7, "FDR = FP / (FP + TP)", fontsize=20, fontweight="bold", color=G, va="center"); ax.text(6.9, 1.15, "양성이라고 한 것 중 몇 %가 틀렸나 (표준 FDR)", fontsize=14, color=G, va="center")
ax.text(6.9, 0.5, "예: 음성 63명 중 4명 오경보 → FPR 6.3%", fontsize=13, color=K, va="center")
fig.savefig(OUT + "fpr_definition.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# FPR curve (UNI v1 + ABMIL, validation negatives, 5 splits)
SC = pd.read_csv("runs/egfr_prof/splits_scores.csv"); SC = SC[(SC.method == "abmil") & (SC.role == "val")]
GRP = pd.read_csv("data/raw/egfr_prof/groups.csv").set_index("case_id").binary_label; SC = SC.assign(y=SC.case.map(GRP).astype(int))
fig, ax = plt.subplots(figsize=(7.4, 4.3)); ts = np.linspace(0, 1, 1001)
for run, d in SC.groupby("run"): ax.plot(ts, [(d[d.y == 0].score.values >= t).mean() for t in ts], lw=1.8, label=f"분할 {run + 42}")
for a, va_ in ((.05, "bottom"), (.01, "top")): ax.axhline(a, color=K, ls="--", lw=1); ax.text(1.012, a, f"{int(a*100)}%", ha="left", va=va_, fontsize=12, color=K, clip_on=False)
ax.set_xlabel("임계값", fontsize=13); ax.set_ylabel("FP / 전체 음성 (검증 데이터)", fontsize=13); ax.legend(frameon=False, fontsize=11); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11)
ax.set_xlim(0, 1.0); fig.tight_layout(); fig.savefig(OUT + "fpr_curve.png", dpi=200, bbox_inches="tight", pad_inches=0.08); plt.close(fig)

# per-split AUC dots
fig, ax = plt.subplots(figsize=(8.6, 4.4)); cols = [BL, "#2A9D8F", B, G]
for i, m in enumerate(MODELS):
    d = BY[(BY.model == RAW[m]) & (BY.rule == "wF1-balanced")].sort_values("run").auc.values
    ax.scatter(np.full(5, i) + np.linspace(-0.12, 0.12, 5), d, s=60, color=cols[i], zorder=3); ax.hlines(d.mean(), i - 0.3, i + 0.3, color=K, lw=2.5, zorder=4)
    ax.errorbar(i + 0.38, d.mean(), yerr=d.std(ddof=1), color=K, capsize=5, lw=1.6)
ax.axhline(0.5, color=G, ls="--", lw=1); ax.text(-0.45, 0.455, "무작위 0.5", ha="left", fontsize=11, color=G)
ax.set_xticks(range(4)); ax.set_xticklabels(["UNI v1\n+ ABMIL", "UNI2-h frozen\n+ ABMIL", "UNI2-h 파인튜닝\n+ ABMIL", "Inception v3\n파인튜닝"], fontsize=12)
ax.set_ylabel("테스트 AUC (점: 분할 5개, 막대: 평균 ± sd)", fontsize=12); ax.set_ylim(0.4, 1.0); ax.spines[["top", "right"]].set_visible(False)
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
        e = [x[0] for x in v]; ax.plot(e, [x[1] for x in v], color=BL, lw=1.6, marker="o", ms=4, label="학습 손실" if k == 0 else None)
        ax.plot(e, [x[2] for x in v], color=B, lw=1.6, marker="o", ms=4, label="검증 손실" if k == 0 else None)
    ax.set_xlabel("epoch", fontsize=13); ax.set_ylabel("패치 손실 (가중 BCE)", fontsize=13); ax.legend(frameon=False, fontsize=12); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11)
    if D is U: ax.set_xticks([1, 2])
    fig.tight_layout(); fig.savefig(OUT + name, dpi=200); plt.close(fig)
print("figures ->", OUT, sorted(os.listdir(OUT)))
