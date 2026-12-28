// 11/26 lab meeting deck (Korean, short): LR re-tuning (ft3 q1-q3) + tuning-method questions + Sai advice interpretation. Same template as build_lab_meeting8.js.
//   NODE_PATH=/home/hailey/deeppatho_audit/ppt/node_modules node scripts/deck_builders/build_lab_meeting10.js reports/EGFR_LabMeeting_1126_KO.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const ROOT = "/home/hailey/DeepPATHO-Generalizability/";
const NOTES = require("./lab_meeting10_notes.js");
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "EGFR 변이 예측: 학습률 재튜닝과 튜닝 방법"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR Lab Meeting 1126", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "EGFR 변이 예측 (TCGA-LUAD): 학습률 재튜닝";
const NAME = { text: { text: "Heejae Kwon", options: { x: 0.5, y: 6.92, w: 3.5, h: 0.45, fontFace: "Times New Roman", fontSize: 14, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true } } };
pres.defineSlideMaster({ title: "TITLE_SLIDE", background: { color: "FFFFFF" }, objects: [
  { line: { x: 0.37, y: 1.13, w: 12.6, h: 0, line: { color: C.accent2, width: 3 } } }, { line: { x: 0.37, y: 1.2, w: 12.6, h: 0, line: { color: C.accent2, width: 1.5 } } },
  { line: { x: 0.37, y: 4.04, w: 12.6, h: 0, line: { color: C.accent2, width: 1.5 } } }, { line: { x: 0.37, y: 4.1, w: 12.6, h: 0, line: { color: C.accent2, width: 3 } } },
  { line: { x: 0.38, y: 6.86, w: 12.61, h: 0, line: { color: C.accent2, width: 1.5 } } }, NAME,
  { text: { text: FOOT, options: { x: 5.9, y: 6.95, w: 7.0, h: 0.35, fontSize: 10, color: C.text1, align: "right", margin: 0, valign: "middle", isTextBox: true } } },
  { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.45, w: 11.5, h: 2.4, fontSize: 40, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "subtitle", type: "body", x: 1.4, y: 4.35, w: 10.5, h: 1.9, fontSize: 20, color: C.text1, align: "center", valign: "top", margin: 0 }, text: "" } } ] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" }, objects: [
  { line: { x: 0.39, y: 1.13, w: 12.6, h: 0, line: { color: C.accent2, width: 3 } } }, { line: { x: 0.38, y: 6.86, w: 12.61, h: 0, line: { color: C.accent2, width: 1.5 } } }, NAME,
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.2, w: 12.1, h: 0.8, fontSize: 28, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0 }, text: "" } } ],
  slideNumber: { x: 12.15, y: 6.95, w: 0.7, h: 0.35, fontSize: 11, color: HEX.accent5, align: "right" } });

const X0 = 0.6, CW = 12.1, MAROON = "76172B", LIGHT = "F9FAFB", HL = "FBE9E7";
function bullets(s, items, o) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 10 } }));
  s.addText(runs, Object.assign({ color: C.text1, fontSize: 20, valign: "top", margin: 0, isTextBox: true }, o));
}
// formula lines: [formula, explanation] pairs, no bullets
function formulas(s, pairs, o) {
  const runs = []; pairs.forEach((p, i) => { runs.push({ text: p[0], options: { bold: true, breakLine: true, fontSize: o.fs || 20 } }); runs.push({ text: p[1], options: { color: HEX.accent5, breakLine: i < pairs.length - 1, paraSpaceAfter: 16, fontSize: (o.fs || 20) - 3 } }); });
  s.addText(runs, Object.assign({ color: C.text1, valign: "top", margin: 0, isTextBox: true }, o));
}
function note(s, text, y, o) { s.addText(text, Object.assign({ x: X0, y, w: CW, h: 0.4, fontSize: 13, color: C.accent5, margin: 0, isTextBox: true }, o || {})); }
// native table: first row = header; a cell may be a string or {text, options}
function table(s, rows, o) {
  const R = rows.map((r, i) => r.map((c, j) => {
    const cell = typeof c === "object" ? c : { text: String(c) };
    const op = Object.assign({ fontFace: "Malgun Gothic", fontSize: o.fs || 16, color: HEX.dk1, align: j === 0 && !o.centerFirst ? "left" : "center", valign: "middle", border: { type: "solid", pt: 0.75, color: "D1D5DB" } }, cell.options || {});
    if (i === 0 && !o.noHeader) Object.assign(op, { bold: true, color: "FFFFFF", fill: { color: MAROON } });
    return { text: cell.text, options: op };
  }));
  s.addTable(R, { x: o.x, y: o.y, w: o.w, colW: o.colW, rowH: o.rowH || 0.5 });
}
const hl = (t) => ({ text: String(t), options: { bold: true, fill: { color: HL } } });
const bd = (t) => ({ text: String(t), options: { bold: true } });
function card(s, x, y, w, h, title, lines, o) {
  o = o || {};
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: o.fill || LIGHT }, line: { color: "D1D5DB", width: 1 }, rectRadius: 0.08 });
  s.addText(title, { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: 0.5, fontSize: o.tfs || 20, bold: true, color: C.accent1, margin: 0, valign: "middle", isTextBox: true });
  const runs = lines.map((t, i) => ({ text: t, options: { breakLine: i < lines.length - 1, paraSpaceAfter: 9 } }));
  s.addText(runs, { x: x + 0.25, y: y + 0.75, w: w - 0.5, h: h - 0.9, fontSize: o.fs || 18, color: C.text1, valign: "top", margin: 0, isTextBox: true });
}
function code(s, text, x, y, w, h) {
  s.addShape(pres.ShapeType.rect, { x, y, w, h, fill: { color: "F3F4F6" }, line: { color: "D1D5DB", width: 1 } });
  s.addText(text, { x: x + 0.2, y: y + 0.08, w: w - 0.4, h: h - 0.16, fontFace: "Courier New", fontSize: 15, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
}
function stat(s, x, y, w, big, label) {
  s.addText(big, { x, y, w, h: 1.0, fontSize: 54, bold: true, color: C.accent1, align: "center", valign: "middle", margin: 0, isTextBox: true, fontFace: "Times New Roman" });
  s.addText(label, { x, y: y + 1.05, w, h: 1.0, fontSize: 17, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true });
}
let n = 0;
function slideOf(layout, section) {
  const s = pres.addSlide({ masterName: layout, sectionTitle: section });
  s.addNotes(NOTES[n].script); s.addText(NOTES[n].title, { placeholder: "title" }); n++; return s;
}


const IMG = (f) => ROOT + "reports/" + f;
const pic = (s, f, x, y, w, h) => s.addImage({ path: IMG(f), x, y, w, h });

// sections declared up front
["서론","11/19 후속","재튜닝","질문"].forEach((x) => pres.addSection({ title: x }));
// 1. 제목
{ const s = slideOf("TITLE_SLIDE", "서론");
  s.addText("학습률 재튜닝 결과와 튜닝 방법 질문", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon  |  2026.11.26", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
// 2. 오늘 다룰 내용
{ const s = slideOf("CONTENT", "서론");
  table(s, [["지난 회의(11/19) 요청", "이번 작업", "상태"],
    ["balanced 이름, ROC-AUC 제외", "지표를 balanced F1/recall/precision, PR-AUC(가중·비가중)로 정리", hl("완료")],
    ["패치/슬라이드 단위 따로, FP/FN 위치", "frozen 기준 두 단위 비교, 5개 스플릿 합산 FP/FN 분석", hl("완료")],
    ["파인튜닝 재튜닝, 학습 곡선", "학습률 3가지 × 20 epoch (seed 42), train/val 곡선", hl("완료")],
    ["Sai 조언 (미니배치)", "\"cosine affinity with SGD style\" 해석 확인 필요", hl("질문")]], { x: X0, y: 1.7, w: CW, colW: [3.9, 6.2, 2.0], fs: 17, rowH: 0.8 });
  note(s, "환자 448명(양성 36명), 고정 5개 스플릿(seed 42~46), FDR 5% (검증 음성만), 평균±SD. test는 선택에 쓰지 않음.", 5.95); }
// 2a. Data
{ const s = slideOf("CONTENT", "서론");
  table(s, [["항목", "확정 내용", "날짜"],
    ["코호트", "TCGA-LUAD DX(FFPE) 슬라이드, 환자당 1장", "10/26"],
    ["인원", "448명 = WT 412 + 양성 36 (E19del 18, L858R 18)", "10/26"],
    ["제외", "rare 8, unknown 15: 학습/검증/임계값에 쓰지 않음", "10/26"],
    ["배율", "20x (40x는 너무 큼, 5x는 불필요)", "10/22"],
    ["패치", "256×256, 종양 패치만", "—"],
    ["패치 라벨", "환자 라벨을 모든 패치에 부여", "10/30"],
    ["분할", "환자 단위 고정 5개(seed 42~46), 70/15/15. 테스트 ≈ 음성 63 / 양성 5, 검증 ≈ 62 / 6", "10/8"],
    ["표기", "\"TCGA-only, 외부 검증 아님\"", "—"]], { x: X0, y: 1.35, w: CW, colW: [2.0, 8.6, 1.5], fs: 16, rowH: 0.58 }); }
// 2b. Metrics
{ const s = slideOf("CONTENT", "서론");
  table(s, [["항목", "확정 내용"],
    ["가중치", "w_c = n / (K·n_c) (sklearn balanced). 테스트 63 : 5 → 음성 0.54, 양성 6.8. 학습은 pos_weight = n_neg / n_pos"],
    ["balanced P/R/F1", "가중 혼동행렬 기준 micro (P = R = F1). 전부 음성이면 0.5"],
    ["임계값", "검증 음성만으로 FDR 5% (음성 중 점수 ≥ t 비율이 5% 이하가 되는 가장 작은 t), 테스트에 그대로 적용. 1%는 사용 안 함"],
    ["PR-AUC", "가중과 가중 없음 둘 다 (ROC-AUC는 발표 제외)"],
    ["혼동행렬", "TP / FP / FN / TN을 인원수와 가중값 둘 다"],
    ["단위", "슬라이드(MIL)와 패치 단위를 항상 따로 (frozen 포함)"],
    ["표기", "5개 seed(42~46) 평균 ± SD. negative recall, negative FPR은 표에서 뺌"]], { x: X0, y: 1.35, w: CW, colW: [2.6, 9.5], fs: 15, rowH: 0.62 });
  note(s, "11/13 확정, 11/19 이름 정리 (micro → balanced).", 6.35, { fontSize: 14 }); }
// 2c. Reporting and figures
{ const s = slideOf("CONTENT", "서론");
  table(s, [["항목", "확정 내용", "날짜"],
    ["점수 분포 그림", "히스토그램 + KDE + 개별 환자 눈금 + FDR 5% 임계값 선, validation과 test 모두", "11/19"],
    ["학습 곡선", "train/val loss(와 성능)를 epoch마다 그려서 확인, 수십 epoch", "11/19"],
    ["test 사용 규칙", "test 곡선은 보기만 하고 선택·보고에는 쓰지 않음", "11/19"],
    ["FP/FN 분석", "놓친 양성과 잘못 잡은 음성의 점수가 임계값에서 얼마나 떨어져 있는지", "11/19"],
    ["그림 규칙", "train/val/test를 구분해서 그리고, 데이터 출처를 명시", "11/19"],
    ["가중치 수식 문서", "docs/weighting_equations.md (sklearn 결과와 대조)", "10/30"]], { x: X0, y: 1.4, w: CW, colW: [2.6, 8.1, 1.4], fs: 16, rowH: 0.72 }); }
// 3. 패치 vs 슬라이드 (확정 지표 전부: balanced P/R/F1, 기준선, PR-AUC 가중·비가중, TP/FP/FN/TN 인원수·가중값, 패치·슬라이드 따로)
{ const s = slideOf("CONTENT", "11/19 후속");
  table(s, [["frozen UNI2-h, FDR 5%, 테스트", "패치 단위 (선형 헤드)", "슬라이드 단위 (ABMIL)"],
    ["기준선 (검증 음성 FDR 5%)", "0.779 ± 0.049", "0.842 ± 0.058"],
    [bd("balanced P = R = F1 (전부 음성 = 0.5)"), "0.583 ± 0.040", hl("0.643 ± 0.117")],
    ["양성 recall", "0.217 ± 0.095", "0.320 ± 0.228"],
    ["PR-AUC 가중 / 가중 없음", "0.707 ± 0.034 / 0.218 ± 0.062", hl("0.822 ± 0.083 / 0.446 ± 0.200")],
    ["TP / FP / FN / TN (인원수, 패치 단위는 패치 수)", "325.6 / 954.0 / 1174.4 / 17840.0", "1.6 / 2.2 / 3.4 / 60.8"],
    ["TP / FP / FN / TN (가중값)", "2210.4 / 515.0 / 7936.6 / 9632.0", "10.88 / 1.19 / 23.12 / 32.81"]], { x: X0, y: 1.35, w: CW, colW: [4.6, 3.75, 3.75], fs: 14, rowH: 0.6 });
  note(s, "5개 스플릿 평균 ± SD (세부 SD는 노트). 패치 단위는 패치 라벨 = 환자 라벨로 채점, 슬라이드 단위는 환자 패치를 ABMIL로 합쳐 점수 1개.", 5.65, { h: 0.5, fontSize: 13 });
  bullets(s, ["FN/FP (슬라이드, 5 스플릿 합산): 양성 25명 중 TP 8 / FN 17, 음성 315명 중 FP 11. 놓친 양성 17명 중 12명은 점수가 음성 중앙값보다 높음 (임계값이 높아 놓친 경우가 많음, 추정)"], { x: X0, y: 6.1, w: CW, h: 0.7, fontSize: 14 }); }
// 3a. 점수 분포 (히스토그램 + KDE, 검증과 테스트)
{ const s = slideOf("CONTENT", "11/19 후속");
  pic(s, "lm9/kde_hist_frozen.png", X0, 1.3, 12.1, 4.236);
  bullets(s, ["막대 = 히스토그램, 선 = KDE, 아래 눈금 = 환자 한 명씩 (회색 음성, 적갈색 양성), 점선 = 검증 음성 FDR 5% 임계값", "위 줄은 검증, 아래 줄은 테스트 (seed 42~46). 임계값은 검증에서 정해 테스트에 그대로 적용", "양성이 seed당 5~6명뿐이라 KDE 모양은 불안정해서 눈금과 함께 봄"], { x: X0, y: 5.65, w: CW, h: 1.2, fontSize: 14 }); }
// 3b. 하이퍼파라미터 튜닝 방법 (제 이해)
{ const s = slideOf("CONTENT", "재튜닝");
  table(s, [["단계", "하는 일", "이유"],
    ["① 후보 범위", "LR range test: lr을 지수적으로 올리며 train loss 관찰, 내려가기 시작하는 곳부터 최저 직전까지", "너무 작으면 안 움직이고 너무 크면 발산. 후보 범위용 (누적 효과가 섞임)"],
    ["② 후보 비교", "로그 간격(약 3배) 후보 몇 개를 같은 조건으로 학습, 검증으로만 비교", "학습률은 자릿수가 중요해서 로그 간격. 한 번에 하나만 변경"],
    ["③ 스케줄", "warmup(처음 천천히 올림) + cosine 감쇠", "초반 불안정 완화, 후반 곡선 안정. ViT 파인튜닝에서 흔한 설정"],
    ["④ 길이와 곡선", "수십 epoch, train/val 곡선으로 판단", "train 안 내려감 = lr 작음, 튐 = lr 큼, train↓ val↑ = 과적합 의심"],
    ["⑤ 보조 설정", "백본 lr은 작게, 헤드 lr은 크게. 층별 lr 감쇠(LLRD) 고려", "사전학습 특징을 덜 흔듦 (우리는 헤드 1e-3, 백본 3e-6~1e-5)"],
    ["⑥ 선택 규칙", "선택은 검증으로만, test는 곡선 보기만", "test로 고르면 성능이 부풀려짐"]], { x: X0, y: 1.3, w: CW, colW: [1.9, 5.6, 4.6], fs: 13, rowH: 0.7 });
  s.addText("→ 이 순서와 탐색 범위·횟수가 적절한지 여쭙고 싶습니다.", { x: X0, y: 6.3, w: CW, h: 0.45, fontSize: 18, bold: true, color: C.accent1, margin: 0, isTextBox: true }); }
// 4. 학습률 숫자 + LR range test
{ const s = slideOf("CONTENT", "재튜닝");
  pic(s, "lm10/lr_range_test.png", X0, 1.5, 7.0, 4.0);
  bullets(s, ["학습률 = 한 번 갱신에 가중치를 움직이는 크기 (1e-8 = 0.00000001)", "LR range test: lr을 1e-8 → 1e-4로 올리며 train loss 관찰 (seed 42, 300 step, 환자당 최대 64 패치)", "loss가 약 2e-6부터 내려가고 1e-5~3e-5 구간에서 가장 낮음 (잡음이 커서 정확한 위치는 ±)", "이전 lr(3e-8~1e-6)은 내려가기 시작하는 구간보다 낮았음", "학습이 누적되므로 최적값이 아니라 후보 범위용"], { x: 7.9, y: 1.5, w: 5.0, h: 4.6, fontSize: 16 }); }
// 5. 재튜닝 설계 + 결과
{ const s = slideOf("CONTENT", "재튜닝");
  table(s, [["", "q1", "q2", "q3"],
    ["학습률", "3e-6", "3e-6", "1e-5"],
    ["스케줄", "일정", "warmup 5% + cosine", "warmup 5% + cosine"],
    ["train loss", "0.857 → 0.076", "1.09 → 0.062", "0.939 → 0.038"],
    ["val loss", "1.50 → 6.76", hl("1.34 → 5.41"), "1.78 → 7.05"],
    ["val 환자 AUC", "0.823 → 0.618", hl("0.809 → 0.710"), "0.715 → 0.589"]], { x: X0, y: 1.5, w: CW, colW: [2.6, 3.0, 3.3, 3.2], fs: 17, rowH: 0.65 });
  note(s, "공통: UNI2-h 전체 파인튜닝, seed 42, 20 epoch (1 epoch = 환자당 패치 32개), AdamW, 배치 64, 마지막 체크포인트. 값은 epoch 1 → 20.", 5.55, { h: 0.55 });
  note(s, "q1→q2는 스케줄만, q2→q3는 학습률만 변경. test 곡선은 보기만 하고 선택·보고에 쓰지 않음. 곡선 확인용이라 임계값 기반 지표(balanced F1 등)는 최종 설정 확정 후 5 스플릿으로 보고.", 6.2, { h: 0.55 }); }
// 6. 학습 곡선
{ const s = slideOf("CONTENT", "재튜닝");
  pic(s, "lm10/learning_curves.png", X0, 1.35, 12.1, 3.35);
  bullets(s, ["세 실험 모두 train loss는 계속 내려가는데 val loss는 epoch 1(첫 측정)이 최저이고 이후 상승", "cosine(q2)이 일정(q1)보다 덜 오름(5.4 vs 6.8): 단일 seed이라 효과 단정 불가", "이전 3e-8~1e-6 포함, 학습률 3e-8~1e-5 어디서도 상승이 사라지지 않음 (AdamW, seed 42 한정)"], { x: X0, y: 4.9, w: CW, h: 1.9, fontSize: 17 }); }
// 7. 해석과 다음 실험
{ const s = slideOf("CONTENT", "재튜닝");
  table(s, [["val loss 상승의 가능한 원인 (추정)", "확인 방법"],
    ["① 최적화 문제 (학습률, 옵티마이저)", "SGD+momentum, 평가 간격 0.25 epoch"],
    ["② 환자 라벨을 모든 패치에 복사한 약한 라벨 → 환자를 외움", "양성 포함 배치, 패치 정리"],
    ["③ val 패치 loss가 선택 기준으로 부적절", "환자 단위 지표(환자 AUC, PR-AUC)로 모니터링"]], { x: X0, y: 1.5, w: CW, colW: [6.5, 5.6], fs: 17, rowH: 0.8 });
  bullets(s, ["다음 실험 (한 번에 하나씩): ① 평가 간격 0.25 epoch → ② 양성 포함 배치 → ③ SGD+momentum (먼저 SGD용 LR range test)"], { x: X0, y: 5.0, w: CW, h: 1.2, fontSize: 18 }); }
// 8. 질문
{ const s = slideOf("CONTENT", "질문");
  card(s, X0, 1.35, 12.1, 1.6, "질문 1. 튜닝 방법", ["range test → 로그 간격(약 3배) 비교(검증으로만) → warmup + cosine → 수십 epoch 곡선 확인, 이 방식과 탐색 횟수가 적절할까요?"], { fs: 16, tfs: 19 });
  card(s, X0, 3.1, 12.1, 1.6, "질문 2. 체크포인트 선택 기준", ["val 패치 loss는 계속 오르고, 환자 AUC는 검증 양성 6명이라 흔들립니다. 무엇을 보고 고르는 것이 맞을까요?"], { fs: 16, tfs: 19 });
  card(s, X0, 4.85, 12.1, 1.9, "질문 3. Sai 조언의 해석", ["원문: \"Do cosine affinity with SGD style of learning.\"", "저는 A(cosine annealing + SGD 방식)로 해석했고 cosine 감쇠만 적용했습니다. 이 해석이 맞을까요? (다른 해석: cosine 유사도 분류기, 패치 affinity 구조)"], { fs: 16, tfs: 19 }); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT, "slides:", n, "notes:", NOTES.length); })();
