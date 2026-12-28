// 11/13 lab meeting deck (Korean): class-weighted metrics explained step by step with one real example, FDR of UNI2-h frozen + ABMIL (full fine-tune removed this week).
// Same template as build_lab_meeting6.js. Data: PYTHONPATH=src python scripts/fdr_two_models.py && python scripts/make_lm7_data.py (reports/lm7/).
//   NODE_PATH=/home/hailey/deeppatho_audit/ppt/node_modules node scripts/deck_builders/build_lab_meeting7.js reports/EGFR_LabMeeting_1113_KO.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const ROOT = "/home/hailey/DeepPATHO-Generalizability/";
const D = JSON.parse(fs.readFileSync(ROOT + "reports/lm7/data.json", "utf8"));
const NOTES = require("./lab_meeting7_notes.js")(D);
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "EGFR 변이 예측: 가중 지표와 FDR"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR Lab Meeting 1113", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "EGFR 변이 예측 (TCGA-LUAD): 가중 지표와 FDR";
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
const FZ = "UNI2-h frozen + ABMIL";
const M = (name, a) => D.models[`${name}|${a}`];
const e = D.example;

pres.addSection({ title: "서론" });
{ const s = slideOf("TITLE_SLIDE", "서론");
  s.addText("클래스 가중 지표의 계산 방식과 FDR 평가 (UNI2-h 사전학습 + ABMIL)", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon  |  2026.11.13", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "서론");
  table(s, [["지난 회의(11/05) 요청", "이번 작업", "상태"],
    ["모두 음성이면 정밀도·재현율·F1이 0.5", "sklearn average 옵션별로 계산해 확인", hl("정리 완료, 정의 확인 필요")],
    ["가중 지표를 어디에 적용하는가", "학습·검증·혼동행렬·AUC 적용 위치 점검", hl("정리 완료")],
    ["음성만 쓰는 FDR 5%·1%", "UNI2-h 사전학습 + ABMIL, 5개 스플릿", hl("완료")]], { x: X0, y: 1.7, w: CW, colW: [4.6, 4.5, 3.0], fs: 18, rowH: 0.8 });
  note(s, "모든 결과는 환자 448명(양성 36명), 고정 5개 스플릿(seed 42~46)에서 평균±표준편차로 표시.", 6.1); }

pres.addSection({ title: "평가 지표" });
{ const s = slideOf("CONTENT", "평가 지표");
  stat(s, 0.6, 1.5, 3.8, "63 : 5", "테스트 환자 수 (음성 : 양성)");
  stat(s, 4.75, 1.5, 3.8, "92.6%", "전부 '음성'이라고 답해도 맞는 비율\n(정확도)");
  stat(s, 8.9, 1.5, 3.8, "0 / 5", "그때 찾은 양성 수\n(양성 재현율 0)");
  bullets(s, ["정확도가 높아도 양성을 한 명도 못 찾을 수 있음", "예전 평가 방식(weighted, 가중 없음)은 이 모델에 0.89를 줬음 → 교수님이 지적하신 부분 (11/05)"], { x: X0, y: 4.2, w: CW, h: 2.2, fontSize: 22 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  table(s, [["", "예측 음성", "예측 양성"], ["실제 음성", "TN: 음성을 음성이라고 맞힘", "FP: 음성인데 양성이라고 함 (헛경보)"], ["실제 양성", "FN: 양성을 놓침", "TP: 양성을 찾음"]], { x: X0, y: 1.7, w: 6.4, colW: [1.6, 2.4, 2.4], fs: 16, rowH: 1.1 });
  formulas(s, [["재현율 = TP / (TP + FN)", "진짜 양성 중 찾은 비율"], ["정밀도 = TP / (TP + FP)", "양성이라고 한 것 중 진짜 양성의 비율"], ["F1 = 2 × 정밀도 × 재현율 / (정밀도 + 재현율)", "둘의 조화평균 (표준 정의, 계산은 sklearn)"]], { x: 7.4, y: 1.7, w: 5.4, h: 4.6, fs: 20 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  s.addText("UNI2-h 사전학습 + ABMIL  |  스플릿 42  |  FDR 5% 임계값", { x: X0, y: 1.45, w: CW, h: 0.45, fontSize: 20, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  table(s, [["", "예측 음성", "예측 양성"], ["실제 음성 63명", String(e.tn), String(e.fp)], ["실제 양성 5명", String(e.fn), String(e.tp)]], { x: X0, y: 2.1, w: 6.2, colW: [2.4, 1.9, 1.9], fs: 20, rowH: 0.8 });
  bullets(s, [`음성 63명 중 ${e.fp}명을 양성이라고 함 (헛경보 FP = ${e.fp})`, `양성 5명 중 ${e.tp}명을 찾음 (TP = ${e.tp}), ${e.fn}명을 놓침 (FN = ${e.fn})`], { x: 7.2, y: 2.1, w: 5.6, h: 2.6, fontSize: 20 });
  note(s, "이 예시 하나로 다음 장들의 모든 계산을 이어갑니다.", 5.2, { fontSize: 16 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  table(s, [["", "예측 음성", "예측 양성"], ["실제 음성 (63명)", String(e.tn), String(e.fp)], ["실제 양성 (5명)", String(e.fn), String(e.tp)]], { x: X0, y: 1.8, w: 4.8, colW: [2.4, 1.2, 1.2], fs: 16, rowH: 0.7 });
  s.addText("음성 칸 × 0.54\n양성 칸 × 6.8\n⟶", { x: 5.55, y: 1.85, w: 2.3, h: 2.1, fontSize: 19, bold: true, color: C.accent1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  const w = (v, k) => (v * k).toFixed(1);
  table(s, [["", "예측 음성", "예측 양성"], ["실제 음성 (합 34.0)", w(e.tn, 0.5397), w(e.fp, 0.5397)], ["실제 양성 (합 34.0)", w(e.fn, 6.8), w(e.tp, 6.8)]], { x: 7.9, y: 1.8, w: 4.8, colW: [2.4, 1.2, 1.2], fs: 16, rowH: 0.7 });
  bullets(s, ["가중치: compute_sample_weight('balanced')  →  음성 0.54, 양성 6.8", "음성 쪽 합 = 양성 쪽 합 = 34.0: 두 클래스를 같은 무게로 센다"], { x: X0, y: 4.5, w: CW, h: 2.0, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  card(s, X0, 1.55, 5.9, 3.5, "양성을 찾는 시각", ["'양성이라고 한 것' = 예측 양성 열", "정밀도 = 13.6 / (13.6 + 1.6) = 0.89", "재현율 = 13.6 / (13.6 + 20.4) = 0.40", "F1 = 0.55"], { fs: 21 });
  card(s, X0 + 6.2, 1.55, 5.9, 3.5, "음성을 찾는 시각", ["'음성이라고 한 것' = 예측 음성 열", "정밀도 = 32.4 / (32.4 + 20.4) = 0.61", "재현율 = 32.4 / (32.4 + 1.6) = 0.95", "F1 = 0.75"], { fs: 19 });
  bullets(s, ["두 줄을 어떻게 하나의 숫자로 만들까? → sklearn의 average 옵션이 이것을 정한다"], { x: X0, y: 5.4, w: CW, h: 1.2, fontSize: 22 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  table(s, [["클래스", "실제 개수", "찾은 수 (TP)", "놓친 수 (FN)", "재현율"], ["A", "10", "8", "2", "0.80"], ["B", "6", "5", "1", "0.83"], ["C", "4", "1", "3", "0.25"]], { x: X0, y: 1.5, w: CW, colW: [2.1, 2.5, 2.5, 2.5, 2.5], fs: 17, rowH: 0.5 });
  table(s, [["합치는 방법", "계산", "전체 재현율"], ["macro", "(0.80 + 0.83 + 0.25) / 3", "0.63"], ["weighted", "클래스 크기(10, 6, 4)로 가중 평균", "0.70"], ["micro", "(8 + 5 + 1) / (10 + 6 + 4) = 14 / 20", "0.70"]], { x: X0, y: 3.75, w: CW, colW: [2.6, 6.0, 3.5], fs: 17, rowH: 0.5 });
  bullets(s, ["가상의 3클래스 예시. 클래스마다 혼동행렬이 생겨서 '합치는 방법'이 필요", "클래스가 2개이면 혼동행렬이 하나뿐 → macro·micro·weighted 모두 필요 없다 (교수님 10/30, 11/05)"], { x: X0, y: 5.95, w: CW, h: 0.9, fontSize: 17 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  card(s, X0, 1.55, 5.9, 3.5, "binary: 양성 줄만 사용", ["정밀도 0.89 / 재현율 0.40 / F1 0.55", "음성 줄은 버림", "'양성을 얼마나 잘 찾나'만 봄", "sklearn 기본값 (pos_label=1)"], { fs: 21 });
  card(s, X0 + 6.2, 1.55, 5.9, 3.5, "macro·weighted: 두 줄을 평균", ["정밀도 (0.89 + 0.61) / 2 = 0.75", "재현율 (0.40 + 0.95) / 2 = 0.68", "F1 (0.55 + 0.75) / 2 = 0.65", "가중 후 두 클래스 무게가 34로 같아서 macro = weighted"], { fs: 20 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  card(s, X0, 1.55, 5.9, 3.5, "micro: 환자 전체를 한꺼번에", ["맞힌 무게 = TN 32.4 + TP 13.6 = 46.0", "전체 무게 = 68", "46.0 / 68 = 0.68", "정밀도 = 재현율 = F1 = 0.68"], { fs: 21 });
  card(s, X0 + 6.2, 1.55, 5.9, 3.5, "예전 방식: weighted, 가중치 없음", ["클래스 인원수(63 : 5)로 평균", "→ 0.91 / 0.91 / 0.91", "음성이 거의 전부를 차지", "아무것도 못 찾아도 0.89가 나온 이유"], { fs: 21 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  s.addText("모두 음성으로 예측한 모델  |  가중 혼동행렬 (음성 34, 양성 34)", { x: X0, y: 1.4, w: CW, h: 0.45, fontSize: 18, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  table(s, [["", "예측 음성", "예측 양성"], ["실제 음성 (합 34)", "TN = 34", "FP = 0"], ["실제 양성 (합 34)", "FN = 34", "TP = 0"]], { x: X0, y: 1.95, w: 5.6, colW: [2.2, 1.7, 1.7], fs: 16, rowH: 0.5 });
  table(s, [["클래스별로 보면", "TP", "FP", "FN", "정밀도", "재현율", "F1"], ["음성을 찾는 대상으로", "34", "34", "0", "34/68 = 0.5", "34/34 = 1.0", "0.667"], ["양성을 찾는 대상으로", "0", "0", "34", "0/0 → 0", "0/34 = 0", "0"]], { x: X0, y: 3.75, w: CW, colW: [3.0, 1.0, 1.0, 1.0, 2.2, 2.2, 1.7], fs: 16, rowH: 0.55 });
  bullets(s, ["음성 줄: 음성이라고 한 68 중 진짜 음성은 34 (양성 34명을 음성이라고 함 = FP 34)", "양성 줄: 양성이라고 한 환자가 없어서 정밀도는 0/0 (zero_division=0 → 0)", "이 두 줄을 어떻게 합치느냐(average)에 따라 값이 달라짐 → 다음 장"], { x: X0, y: 5.55, w: CW, h: 1.3, fontSize: 15 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  table(s, [["average", "계산", "정밀도", "재현율", "F1"],
    ["binary", "양성 줄만 사용", "0", "0", "0"],
    ["binary, pos_label=0", "음성 줄만 사용", "0.50", "1.00", "0.67"],
    ["macro", "두 줄 단순 평균: (0.5+0)/2, (1+0)/2, (0.667+0)/2", "0.25", "0.50", "0.33"],
    ["weighted", "클래스 무게(34 : 34)로 가중 평균 → macro와 같음", "0.25", "0.50", "0.33"],
    [bd("micro"), "TP 합 34, FP 합 34, FN 합 34 → 34/(34+34)", hl("0.50"), hl("0.50"), hl("0.50")]], { x: X0, y: 1.5, w: CW, colW: [2.6, 5.3, 1.4, 1.4, 1.4], fs: 16, rowH: 0.65 });
  bullets(s, ["교수님이 기대한 0.5 / 0.5 / 0.5는 micro에서만 나옴", "binary + sample_weight는 0 / 0 / 0: 아무것도 못 찾는 모델은 0점"], { x: X0, y: 5.6, w: CW, h: 1.2, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  card(s, X0, 1.5, 5.9, 3.6, "micro는 왜 항상 P = R = F1인가", ["환자 한 명을 틀리면 한 클래스에는 FP, 다른 클래스에는 FN", "클래스를 합치면 FP 합 = FN 합", "정밀도 TP/(TP+FP) = 재현율 TP/(TP+FN) → F1도 같은 값", "= 맞힌 무게 ÷ 전체 무게 (가중 정확도, 클래스 같은 무게면 균형 정확도)"], { fs: 17, tfs: 19 });
  card(s, X0 + 6.2, 1.5, 5.9, 3.6, "같은 모델을 가중 없이 (63 : 5)", ["micro: 63 / 68 = 0.93 / 0.93 / 0.93", "weighted: P 0.86 / R 0.93 / F1 0.89 (예전에 0.89가 나온 이유)", "macro: 0.46 / 0.50 / 0.48", "음성이 63명이라 가중 없이는 높은 점수가 나옴"], { fs: 17, tfs: 19 });
  bullets(s, ["가중 없음 → 가중: 모두 음성 0.93 → 0.50 (micro 기준)"], { x: X0, y: 5.5, w: CW, h: 1.0, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  table(s, [["방식 (같은 예시)", "정밀도", "재현율", "F1"], ["예전: weighted, 가중 없음", "0.91", "0.91", "0.91"], ["binary (양성만)", "0.89", "0.40", "0.55"], ["macro·weighted + 가중", "0.75", "0.68", "0.65"], [bd("micro + 가중"), hl("0.68"), hl("0.68"), hl("0.68")]], { x: X0, y: 1.5, w: CW, colW: [5.2, 2.3, 2.3, 2.3], fs: 18, rowH: 0.6 });
  code(s, "precision_recall_fscore_support(y, pred, average=<옵션>,\n    sample_weight=compute_sample_weight(\"balanced\", y))", X0, 4.85, CW, 1.1);
  note(s, "재현율은 macro와 micro가 같다 (둘 다 (양성 재현율 + 음성 재현율) / 2 = 0.68). 정밀도와 F1은 합치는 순서가 달라서 다르다.", 6.15, { fontSize: 14 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  [["① 센다: sample_weight", "환자 한 명을 몇 명으로 셀지 정함 (TP, FP, FN, TN에 반영)"], ["② 점수 계산", "클래스별 정밀도, 재현율, F1"], ["③ 합친다: average", "클래스별 점수를 하나의 숫자로 만듦"]].forEach((c, i) => {
    const y = 1.5 + i * 1.55; s.addShape(pres.ShapeType.roundRect, { x: X0, y, w: 5.4, h: 1.4, fill: { color: i === 1 ? "FFFFFF" : HL }, line: { color: "D1D5DB", width: 1 }, rectRadius: 0.08 });
    s.addText(c[0], { x: X0 + 0.2, y: y + 0.12, w: 5.0, h: 0.45, fontSize: 19, bold: true, color: C.accent1, margin: 0, isTextBox: true });
    s.addText(c[1], { x: X0 + 0.2, y: y + 0.62, w: 5.0, h: 0.7, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true }); });
  table(s, [["모두 음성일 때\nP / R / F1", "sample_weight 없음", "sample_weight\n= 'balanced'"], ["binary", "0 / 0 / 0", "0 / 0 / 0"], ["macro", "0.46 / 0.50 / 0.48", "0.25 / 0.50 / 0.33"], ["weighted", "0.86 / 0.93 / 0.89", "0.25 / 0.50 / 0.33"], [bd("micro"), "0.93 / 0.93 / 0.93", hl("0.50 / 0.50 / 0.50")]], { x: 6.3, y: 1.5, w: 6.4, colW: [1.6, 2.4, 2.4], fs: 15, rowH: 0.75 });
  note(s, "가중 후 weighted와 macro가 같은 이유: 두 클래스 크기가 34 : 34로 같아져서.", 5.45, { x: 6.3, w: 6.4, h: 0.7, fontSize: 14 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  card(s, X0, 1.5, 6.4, 3.7, "교수님 말씀 (녹취 요약)", ["10/30: 클래스가 두 개일 때는 micro를 안 쓴다. 매트릭스가 하나이면 macro 평균을 낼 이유가 없다", "11/05: micro·macro·weighted는 멀티클래스에서 쓰는 것. 우리는 바이너리. sample_weight로 가중", "11/05: 모두 음성이면 정밀도·재현율·F1이 0.5일 것"], { fs: 17, tfs: 19 });
  table(s, [["모두 음성일 때", "P / R / F1"], [bd("binary + sample_weight"), hl("0 / 0 / 0")], ["음성만", "0.50 / 1.00 / 0.67"], ["macro·weighted", "0.25 / 0.50 / 0.33"], ["micro (코드의 임시 선택)", "0.5 / 0.5 / 0.5"]], { x: 7.3, y: 1.5, w: 5.4, colW: [2.4, 3.0], fs: 16, rowH: 0.6 });
  bullets(s, ["교수님 논리(2클래스는 혼동행렬 하나)를 따르면 binary + sample_weight: 모두 음성이 0 / 0 / 0이라 '아무것도 못 하는 모델이 높은 점수'는 해결", "그러나 기대하신 0.5와 다름 → 어떤 값이 0.5여야 하는지 확인 필요. 코드는 임시로 micro 사용 중"], { x: X0, y: 5.4, w: CW, h: 1.4, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "평가 지표");
  table(s, [["적용 위치", "가중", "방법"],
    ["학습 loss", "적용", "BCE pos_weight = n_neg / n_pos (학습 라벨 기준)"],
    ["검증 loss", "적용", "같은 pos_weight"],
    ["얼리 스토핑", "적용", "가중 검증 loss가 최소인 epoch 선택"],
    ["임계값 선택 (FDR)", "해당 없음", "검증 음성만 사용, 가중치 불필요"],
    ["테스트 혼동행렬", "적용", "confusion_matrix(sample_weight)"],
    ["정밀도·재현율·F1", "적용", "sample_weight 적용, average 옵션은 확정 필요 (binary 또는 micro)"],
    ["ROC-AUC·PR-AUC", "적용", "가중 값과 가중 없는 값을 함께 계산"]], { x: X0, y: 1.5, w: CW, colW: [3.0, 1.8, 7.3], fs: 16, rowH: 0.58 });
  note(s, "이전에 저장된 결과의 F1 열은 옛 방식이라, 이번 표는 저장된 점수에서 다시 계산한 값.", 6.3, { fontSize: 14 }); }

function resultTable(s, name, y) {
  const a = M(name, 0.05), b = M(name, 0.01); if (!a) return;
  const row = (lab, r) => [bd(lab), r.tp, r.fp, r.fn, r.tn, r.pos_recall];
  table(s, [["", "TP", "FP", "FN", "TN", "양성 recall"], row("FDR 5%", a), row("FDR 1%", b)], { x: X0, y, w: CW, colW: [2.0, 1.9, 1.9, 1.9, 1.9, 2.5], fs: 18, rowH: 0.65 });
  table(s, [["ROC-AUC (기준선과 무관, FDR 5%·1% 공통)"], [a.auc]], { x: X0, y: y + 2.1, w: CW, colW: [CW], fs: 18, rowH: 0.65, centerFirst: true });
}

pres.addSection({ title: "FDR" });
{ const s = slideOf("CONTENT", "FDR");
  [["① 패치", "환자의 슬라이드를 작은 패치 여러 개로 자름"], ["② 특징", "UNI2-h가 패치마다 1536차원 특징을 뽑음 (사전학습, 고정)"], ["③ ABMIL", "패치마다 중요도(attention)를 주고 가중 합쳐 환자 1명당 벡터 1개"], ["④ 환자 점수", "분류기를 통과한 값 (0~1). 높을수록 양성에 가깝다고 봄"]].forEach((c, i) => {
    const x = X0 + i * 3.08; s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w: 2.85, h: 2.4, fill: { color: i === 3 ? HL : LIGHT }, line: { color: "D1D5DB", width: 1 }, rectRadius: 0.08 });
    s.addText(c[0], { x: x + 0.2, y: 1.6, w: 2.45, h: 0.5, fontSize: 20, bold: true, color: C.accent1, margin: 0, isTextBox: true });
    s.addText(c[1], { x: x + 0.2, y: 2.15, w: 2.45, h: 1.65, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true }); });
  bullets(s, ["양성이라고 '부르려면' 기준선(임계값)이 필요: 예) 점수 0.835 이상이면 양성", "기준선을 올리면 헛경보는 줄지만 진짜 양성도 더 놓침, 내리면 반대", "FDR 규칙은 이 기준선을 어디에 둘지 정하는 방법"], { x: X0, y: 4.3, w: CW, h: 2.4, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "FDR");
  const steps = [["1", "검증 환자 중\n음성만 모아\n점수를 본다"], ["2", "기준선 t를 바꿔 가며\n'음성 중 점수가\nt 이상인 비율'을 계산"], ["3", "그 비율이 5%(1%)\n이하가 되는\n가장 낮은 t 선택"], ["4", "그 t를 테스트에\n그대로 적용해\n혼동행렬 작성"]];
  steps.forEach((st, i) => { const x = X0 + i * 3.08;
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w: 2.85, h: 2.2, fill: { color: LIGHT }, line: { color: "D1D5DB", width: 1 }, rectRadius: 0.08 });
    s.addText(st[0], { x: x + 0.15, y: 1.55, w: 0.5, h: 0.5, fontSize: 24, bold: true, color: C.accent1, margin: 0, isTextBox: true, fontFace: "Times New Roman" });
    s.addText(st[1], { x: x + 0.2, y: 2.05, w: 2.45, h: 1.55, fontSize: 17, color: C.text1, valign: "top", margin: 0, isTextBox: true }); });
  bullets(s, ["아이디어: '음성 100명 중 5명까지는 양성이라고 잘못 불러도 괜찮다'고 먼저 정함", "한도를 넘지 않는 가장 낮은 기준선을 고르는 이유: 한도 안에서 양성을 최대한 많이 찾기 위해", "음성만 보므로 양성 쪽 정보는 기준선 결정에 쓰이지 않음 (교수님 11/05)"], { x: X0, y: 4.1, w: CW, h: 2.5, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "FDR");
  s.addText("예시 ①  UNI2-h 사전학습 + ABMIL  |  스플릿 42  |  검증 음성 62명에서 기준선 고르기", { x: X0, y: 1.4, w: CW, h: 0.45, fontSize: 18, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  const ok = (t) => hl(t);
  table(s, [["기준선", "기준선 이상인 음성", "비율", "5% 이하?"], ["0.5", "15 / 62", "24%", "아니오"], ["0.7", "7 / 62", "11%", "아니오"], ["0.799", "4 / 62", "6.5%", "아니오"], [ok("0.835"), ok("3 / 62"), ok("4.8%"), ok("예: 선택")], ["0.9", "1 / 62", "1.6%", "예 (더 높아서 탈락)"]], { x: X0, y: 2.0, w: 7.4, colW: [1.5, 2.3, 1.3, 2.3], fs: 17, rowH: 0.62, centerFirst: true });
  bullets(s, ["검증 음성 점수 상위 4명: 0.914, 0.844, 0.835, 0.799", "0.835이면 상위 3명이 기준선 이상 → 3/62 = 4.8%", "0.799이면 4명 → 6.5%로 5% 초과", "5% 이하를 만족하는 가장 낮은 기준선 = 0.835"], { x: 8.4, y: 2.0, w: 4.4, h: 4.2, fontSize: 17 });
  note(s, "비율은 62명 중 점수가 기준선 이상인 음성의 수 ÷ 62.", 6.15, { fontSize: 14 }); }
{ const s = slideOf("CONTENT", "FDR");
  s.addText("예시 ②  같은 기준선 0.835를 테스트에 적용", { x: X0, y: 1.4, w: CW, h: 0.45, fontSize: 18, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  table(s, [["", "예측 음성", "예측 양성"], ["실제 음성 63명", String(e.tn), String(e.fp)], ["실제 양성 5명", String(e.fn), String(e.tp)]], { x: X0, y: 2.0, w: 5.6, colW: [2.2, 1.7, 1.7], fs: 19, rowH: 0.75 });
  bullets(s, ["음성 중 기준선 이상: 0.967, 0.915, 0.848 → FP = 3", "양성 5명의 점수: 0.973, 0.872, 0.685, 0.636, 0.347 → 기준선 이상 2명 (TP = 2), 놓친 3명 (FN = 3)", "양성 recall = 2 / 5 = 0.40"], { x: 6.7, y: 2.0, w: 6.1, h: 2.6, fontSize: 18 });
  card(s, X0, 4.3, CW, 2.2, "FDR 1%는 왜 쓸 수 없나", ["검증 음성 62명 × 1% = 0.62명 → 헛경보를 한 명도 허용할 수 없음", "기준선이 검증 음성 최고점(0.914)보다 높아야 하고, 코드는 1.0으로 잡음 → 아무도 양성이라고 부르지 않아 양성도 못 찾음 (이 스플릿 TP = 0)"], { fs: 17, tfs: 18 }); }
{ const s = slideOf("CONTENT", "FDR");
  table(s, [["이름", "식", "의미"], ["오경보 비율 (구현한 것)", "FP / (FP + TN)", "음성 중 몇 %를 양성이라고 했나. 통계에서는 보통 FPR"], ["통계의 FDR", "FP / (FP + TP)", "양성이라고 한 것 중 틀린 비율"]], { x: X0, y: 1.5, w: CW, colW: [3.2, 2.8, 6.1], fs: 17, rowH: 0.75 });
  bullets(s, ["교수님 11/05 설명: 음성만 쓰는 실험 → 구현은 FP / (FP + TN). 이 이해가 맞는지 질문 슬라이드에서 확인", "가중치 불필요: 음성 한 명을 모두 같은 w_neg로 세므로 분자와 분모에서 약분됨", "FPR만으로 모델을 평가할 수는 없음: 기준선을 올리면 FPR과 재현율이 함께 내려가는 트레이드오프 (교수님 말씀)"], { x: X0, y: 3.9, w: CW, h: 2.8, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "FDR");
  s.addText("UNI2-h 사전학습 + ABMIL  |  5개 스플릿 평균 ± 표준편차  |  테스트 음성 63 / 양성 5", { x: X0, y: 1.4, w: CW, h: 0.4, fontSize: 16, color: C.accent5, margin: 0, isTextBox: true });
  resultTable(s, FZ, 1.9);
  const a = M(FZ, 0.05), b = M(FZ, 0.01);
  bullets(s, [`FDR 5%: 테스트 오경보 평균 ${a.fp}명 (음성 중 ${a.test_fpr}), 양성 5명 중 평균 ${a.tp}명 발견 (recall ${a.pos_recall})`, `FDR 1%: 오경보 0건이지만 양성도 평균 ${b.tp}명뿐`], { x: X0, y: 5.6, w: CW, h: 1.2, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "FDR");
  const VS = JSON.parse(fs.readFileSync(ROOT + "reports/lm7/versions.json", "utf8"));
  const names = ["binary (양성만) + 가중", "micro + 가중", "macro·weighted + 가중", "weighted, 가중 없음 (예전)"];
  const rows = [["같은 점수, 다른 지표 정의", "FDR 5%\n정밀도", "FDR 5%\n재현율", "FDR 5%\nF1", "FDR 1%\n정밀도", "FDR 1%\n재현율", "FDR 1%\nF1"]];
  names.forEach((nm) => { const a = VS[nm + "|0.05"], c = VS[nm + "|0.01"]; rows.push([bd(nm), a.P, a.R, a.F1, c.P, c.R, c.F1]); });
  table(s, rows, { x: X0, y: 1.5, w: CW, colW: [3.5, 1.43, 1.43, 1.43, 1.43, 1.43, 1.45], fs: 14, rowH: 0.62 });
  bullets(s, ["UNI2-h 사전학습 + ABMIL, 5개 스플릿 평균 ± 표준편차: 점수와 기준선은 같고 계산 정의만 다름", "binary는 양성을 얼마나 찾았는지만 반영 → FDR 1%에서 0에 가까움", "micro는 음성·양성을 같은 무게로 반영 → 아무것도 못 찾아도 0.5 부근", "가중 없는 weighted는 음성이 지배해서 0.9 정도로 높게 나옴"], { x: X0, y: 4.9, w: CW, h: 1.9, fontSize: 16 }); }
{ const s = slideOf("CONTENT", "FDR");
  bullets(s, ["기준선이 검증 음성 단 3명(0.914, 0.844, 0.835)의 점수로 정해짐: 그 3명이 바뀌면 기준선이 크게 달라짐", "테스트 오경보는 스플릿마다 1~3명으로 흔들림: 목표 5%가 테스트에서 보장되지는 않음", "ROC-AUC와 PR-AUC는 기준선과 무관한 값이라 FDR 5%와 1%에서 같음 (모든 기준선을 훑어 계산)", "스플릿당 테스트 양성이 5명뿐이라 recall의 표준편차가 큼"], { x: X0, y: 1.6, w: CW, h: 4.8, fontSize: 22 }); }

pres.addSection({ title: "마무리" });
{ const s = slideOf("CONTENT", "마무리");
  bullets(s, ["클래스가 2개이면 macro·micro·weighted 없이, 가중 혼동행렬에서 양성 클래스의 정밀도·재현율·F1(binary + sample_weight)을 쓰는 것이 맞습니까? 이때 모두 음성은 0/0/0인데, 0.5가 나와야 하는 값은 무엇입니까?", "FDR을 '검증 음성 중 오경보 비율 5%, 1% 이하'(FP / (FP + TN))로 이해했는데 맞습니까?", "AUC·PR-AUC는 가중 값과 가중 없는 값 중 무엇을 기본으로 보고할까요?"], { x: X0, y: 1.6, w: CW, h: 5.0, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "마무리");
  bullets(s, ["교수님 답에 따라 지표 정의 확정, 저장된 점수로 모든 결과 재계산 (재학습 불필요)", "테스트 점수 히스토그램", "다음 모델 실험은 한 번에 하나씩"], { x: X0, y: 1.6, w: CW, h: 4.8, fontSize: 24 }); }

pres.addSection({ title: "부록" });
{ const s = slideOf("CONTENT", "부록");
  const rows = [["스플릿", "TP", "FP", "FN", "TN", "양성 recall", "균형 P=R=F1", "ROC-AUC"]];
  D.per_split.filter((r) => r.model === FZ && Math.abs(r.fdr - 0.05) < 1e-9).forEach((r) => rows.push([r.split, r.tp, r.fp, r.fn, r.tn, r.recall, r.bal, r.auc]));
  table(s, rows, { x: X0, y: 1.5, w: CW, colW: [1.6, 1.2, 1.2, 1.2, 1.2, 1.9, 2.0, 1.8], fs: 17, rowH: 0.55, centerFirst: true });
  note(s, "UNI2-h 사전학습 + ABMIL, FDR 5%. FDR 1% 결과는 runs/fdr_two_models_by_split.csv.", 5.3); }
{ const s = slideOf("CONTENT", "부록");
  bullets(s, ["클래스 가중치: w_c = n / (K · n_c), K = 2  (테스트 63 : 5 → 음성 0.54, 양성 6.8)", "학습: BCEWithLogitsLoss(pos_weight = n_neg / n_pos) = sklearn 가중 BCE에 상수 w_neg를 곱한 형태 (수치로 확인)", "가중 혼동행렬: TP_w = w_pos·TP, FN_w = w_pos·FN, TN_w = w_neg·TN, FP_w = w_neg·FP"], { x: X0, y: 1.5, w: CW, h: 2.6, fontSize: 18 });
  code(s, "w = compute_sample_weight(\"balanced\", y)\nconfusion_matrix(y, pred, sample_weight=w)\nprecision_recall_fscore_support(y, pred, average=<옵션>, sample_weight=w)\nroc_auc_score(y, score, sample_weight=w)\naverage_precision_score(y, score, sample_weight=w)", X0, 4.3, CW, 2.2); }
{ const s = slideOf("CONTENT", "부록");
  bullets(s, ["지표 함수: src/deeppatho_gen/weighting.py (pos_weight, balanced_prf, balanced_auc, balanced_ap)", "FDR 평가: scripts/fdr_two_models.py → runs/fdr_two_models_by_split.csv, fdr_two_models_summary.csv", "UNI2-h 사전학습 + ABMIL 점수: runs/egfr_prof_uni2h/splits_scores.csv (method = abmil)", "덱 데이터: scripts/make_lm7_data.py → reports/lm7/"], { x: X0, y: 1.6, w: CW, h: 4.6, fontSize: 19 }); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT, "slides:", n, "notes:", NOTES.length); })();
