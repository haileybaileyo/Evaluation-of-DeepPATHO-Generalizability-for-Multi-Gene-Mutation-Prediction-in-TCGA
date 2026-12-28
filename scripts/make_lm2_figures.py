"""Figures/tables-as-images for the trimmed lab-meeting deck (UNI + MLP and activating-only-label experiments)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False
B, G, K, LG = "#76172B", "#8a949e", "#1F2937", "#E5E7EB"
OUT = "reports/lm2/"


def table_img(fname, rows, colw, fs=15, rowh=0.52, w=None, bold_first=True, hl_rows=(), hdr_h=None):
    n, m = len(rows), len(rows[0]); W = w or sum(colw); hdr_h = hdr_h or rowh; H = (n - 1) * rowh + hdr_h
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
                    color="white" if i == 0 else K, fontweight="bold" if (i == 0 or (j == 0 and bold_first)) else "normal")
            x += colw[j]
    ax.plot([0, W], [0, 0], color=LG, lw=1.5)
    fig.savefig(OUT + fname, dpi=200, bbox_inches="tight", pad_inches=0.04); plt.close(fig)


# 1 pipeline
fig, ax = plt.subplots(figsize=(12.3, 1.7)); ax.set_xlim(-0.1, 12.4); ax.set_ylim(0, 1.7); ax.axis("off")
items = [("패치 쌍\n20x · 5x", 0, False), ("UNI v1\n고정 (학습 안 함)", 1, False), ("임베딩\n20x 1024-d\n5x 1024-d", 2, False), ("출력층 (학습)\n선형 또는 MLP", 3, True), ("슬라이드 점수\n패치 확률 평균", 4, False)]
bw, gap = 2.1, 0.45
for t, i, fill in items:
    x = i * (bw + gap) + 0.02
    ax.add_patch(FancyBboxPatch((x, 0.2), bw, 1.3, boxstyle="round,pad=0.02,rounding_size=0.08", fc=B if fill else "white", ec=B, lw=2))
    ax.text(x + bw / 2, 0.85, t, ha="center", va="center", fontsize=13, color="white" if fill else K, fontweight="bold" if fill else "normal", linespacing=1.5)
    if i < 4:
        ax.annotate("", xy=(x + bw + gap - 0.03, 0.85), xytext=(x + bw + 0.03, 0.85), arrowprops=dict(arrowstyle="-|>", color=B, lw=2))
fig.savefig(OUT + "pipeline.png", dpi=200, bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# 2 splits bars
sp = ["42", "43", "44", "45", "46", "평균"]; lin = [.585, .719, .734, .615, .472, .625]; mlp = [.612, .726, .720, .665, .437, .632]
fig, ax = plt.subplots(figsize=(8.2, 4.8)); x = np.arange(6); w = 0.36
for off, v, c, lab in ((-w / 2, lin, G, "UNI + 선형"), (w / 2, mlp, B, "UNI + MLP")):
    bars = ax.bar(x + off, v, w, color=c, label=lab)
    for b_, val in zip(bars, v):
        ax.text(b_.get_x() + b_.get_width() / 2, val + 0.012, f"{val:.2f}", ha="center", fontsize=11, color=K)
ax.axhline(0.5, color=K, ls="--", lw=1, label="무작위 0.5")
ax.set_xticks(x); ax.set_xticklabels(sp, fontsize=13); ax.set_xlabel("split seed", fontsize=12); ax.set_ylabel("슬라이드 AUC", fontsize=13); ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=12, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.1)); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11)
fig.savefig(OUT + "splits.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# 3 CV table
table_img("cv_table.png", [["입력 · 출력층", "슬라이드 AUC [95% CI]", "환자 AUC"],
    ["20x · 선형", "0.628 [0.565–0.717]", "0.653"], ["20x · MLP", "0.640 [0.590–0.738]", "0.666"], ["5x · 선형", "0.649 [0.584–0.742]", "0.675"],
    ["5x · MLP", "0.665 [0.610–0.759]", "0.684"], ["20x+5x · 선형", "0.657 [0.599–0.757]", "0.681"], ["20x+5x · MLP", "0.658 [0.609–0.760]", "0.680"]],
    [3.0, 4.0, 2.2], fs=16, rowh=0.55, hl_rows=(6,))
# 4 threshold table (CV, any label)
table_img("thr_table.png", [["임계값 규칙 (검증 데이터로 자동 선택)", "재현율", "정밀도", "양성 판정 비율"],
    ["F1 최대", "0.43", "0.22", "28%"], ["재현율 ≥ 0.7 목표", "0.60", "0.20", "42%"], ["재현율 ≥ 0.8 목표", "0.75", "0.18", "60%"], ["전부 양성이라 함 (기준)", "1.00", "0.14", "100%"]],
    [4.6, 1.5, 1.5, 2.0], fs=14, rowh=0.46)
# 5 label definition table
table_img("labels_table.png", [["", "기존 라벨", "activating만 양성"],
    ["양성 기준", "EGFR 변이가 하나라도 있음", "classic 또는 activating 변이가 있음"], ["양성 환자", "60명", "49명"],
    ["other-only 환자 (11명)", "양성", "음성으로 처리"]],
    [2.9, 4.3, 4.6], fs=15, rowh=0.55)
# 6 results bars: AUC / PR-AUC for two labels
fig, ax = plt.subplots(figsize=(6.0, 4.6)); cats = ["AUC", "PR-AUC"]; a = [0.708, 0.262]; b = [0.741, 0.305]; x = np.arange(2); w = 0.36
for off, v, c, lab in ((-w / 2, a, G, "기존 라벨"), (w / 2, b, B, "activating만 양성")):
    bars = ax.bar(x + off, v, w, color=c, label=lab)
    for b_, val in zip(bars, v):
        ax.text(b_.get_x() + b_.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", fontsize=12, color=K)
ax.hlines(0.121, 0.5, 1.5, colors=K, linestyles="--", lw=1, label="PR-AUC 무작위 0.12")
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=14); ax.set_ylim(0, 1); ax.set_ylabel("슬라이드 단위, 환자 단위 CV ×20 평균", fontsize=11)
ax.legend(frameon=False, fontsize=12, loc="upper right"); ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT + "act_bars.png", dpi=200, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
# 7 act threshold table
table_img("act_thr_table.png", [["임계값 규칙", "기존 라벨\n재현율 / 정밀도", "activating만 양성\n재현율 / 정밀도"],
    ["F1 최대", "0.47 / 0.21", "0.42 / 0.28"], ["재현율 ≥ 0.7 목표", "0.66 / 0.19", "0.72 / 0.21"], ["재현율 ≥ 0.8 목표", "0.80 / 0.16", "0.78 / 0.19"], ["전부 양성이라 함 (기준)", "1.00 / 0.12", "1.00 / 0.12"]],
    [3.2, 2.9, 3.3], fs=14, rowh=0.5, hdr_h=0.85)
print("ok")
