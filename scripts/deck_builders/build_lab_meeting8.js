// 11/19 lab meeting deck (Korean): frozen results with the agreed metrics, full fine-tune method + results (FDR, KDE, loss curves), overfitting diagnostics. Same template as build_lab_meeting7.js.
// Data: PYTHONPATH=src python scripts/make_lm8_data.py (reports/lm8/data.json + figures).
//   NODE_PATH=/home/hailey/deeppatho_audit/ppt/node_modules node scripts/deck_builders/build_lab_meeting8.js reports/EGFR_LabMeeting_1119_KO.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const ROOT = "/home/hailey/DeepPATHO-Generalizability/";
const D = JSON.parse(fs.readFileSync(ROOT + "reports/lm8/data.json", "utf8"));
const NOTES = require("./lab_meeting8_notes.js")(D);
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "EGFR 변이 예측: frozen과 파인튜닝 비교"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR Lab Meeting 1119", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "EGFR 변이 예측 (TCGA-LUAD): frozen vs 파인튜닝";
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

const M = (name, a) => D.models[`${name}|${a}`];
const IMG = (f) => ROOT + "reports/lm8/" + f;
const pic = (s, f, x, y, w, h) => s.addImage({ path: IMG(f), x, y, w, h });
const f5 = M("frozen", 0.05);
const NM = [["frozen + ABMIL", "frozen"], ["FT 1e-6 (1 epoch 시점)", "FT lr 1e-6"], ["FT 1e-7 (1 epoch 시점)", "FT lr 1e-7"], ["FT 3e-8 (1 epoch 시점)", "FT lr 3e-8"], ["FT 3e-7 (초반 ckpt)", "A2 lr 3e-7"], ["FT 1e-7 (초반 ckpt)", "A2 lr 1e-7"], ["FT 3e-8 (초반 ckpt)", "A2 lr 3e-8"]];

// ---------------------------------------------------------------- 서론
pres.addSection({ title: "서론" });
{ const s = slideOf("TITLE_SLIDE", "서론");
  s.addText("UNI2-h 사전학습(frozen) vs 전체 파인튜닝 + ABMIL: FDR 평가와 KDE", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon  |  2026.11.19", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "서론");
  table(s, [["지난 회의(11/13) 요청", "이번 작업", "상태"],
    ["확정한 지표로 frozen 결과 정리", "가중 micro P/R/F1, FDR 5%, ROC-AUC와 가중 PR-AUC, 5개 스플릿 평균±SD", hl("완료")],
    ["UNI2-h 전체 파인튜닝, lr을 바꿔 가며", "lr 1e-6, 3e-7, 1e-7, 3e-8 (한 번에 하나씩 변경), 같은 평가", hl("완료")],
    ["점수 분포는 KDE로 (10/22)", "frozen과 파인튜닝 모두 KDE (테스트 점수)", hl("완료")]], { x: X0, y: 1.7, w: CW, colW: [4.0, 5.9, 2.2], fs: 17, rowH: 0.9 });
  note(s, "모든 결과는 환자 448명(양성 36명), 고정 5개 스플릿(seed 42~46)에서 평균±표준편차로 표시.", 5.6); }
{ const s = slideOf("CONTENT", "서론");
  table(s, [["항목", "정의 (11/13 확정)"],
    ["가중치", "sample_weight = compute_sample_weight('balanced'): 테스트 63 : 5 → 음성 0.54, 양성 6.8 (클래스별 합 34.0)"],
    ["기준선 (FDR 5%)", "검증 음성만 사용: 음성 중 점수 ≥ t인 비율이 5% 이하가 되는 가장 낮은 t → 테스트에 적용"],
    ["혼동행렬", "가중 혼동행렬 (TP, FN, FP, TN)"],
    ["정밀도·재현율·F1", "가중 혼동행렬 기준 micro (모두 음성이면 0.5 / 0.5 / 0.5), 양성 recall 병기"],
    ["AUC", "ROC-AUC (가중 불필요), PR-AUC는 가중 버전 (가중 없는 값도 병기)"],
    ["표기", "5개 스플릿 평균 ± 표준편차"]], { x: X0, y: 1.5, w: CW, colW: [2.7, 9.4], fs: 16, rowH: 0.7 });
  note(s, "micro 0.68 vs 양성만 F1 0.55 중 어느 쪽이 기준인지는 교수님 확인 대기 중 (질문 슬라이드).", 6.45, { fontSize: 14 }); }
{ const s = slideOf("CONTENT", "서론");
  s.addText("예시: split 42, FDR 5%  |  가중 혼동행렬 (음성 × 0.54, 양성 × 6.8)", { x: X0, y: 1.3, w: CW, h: 0.4, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  table(s, [["", "예측 양성", "예측 음성"], ["실제 양성", "TP = 13.60", "FN = 20.40"], ["실제 음성", "FP = 1.62", "TN = 32.38"]], { x: X0, y: 1.8, w: 5.0, colW: [1.6, 1.7, 1.7], fs: 15, rowH: 0.5 });
  table(s, [["찾는 대상", "TP", "FP", "FN"], ["양성", "13.60", "1.62", "20.40"], ["음성 (역할이 뒤집힘)", "32.38", "20.40", "1.62"], [bd("합 (micro)"), hl("45.98"), hl("22.02"), hl("22.02")]], { x: X0, y: 3.5, w: 5.0, colW: [2.3, 0.9, 0.9, 0.9], fs: 14, rowH: 0.45 });
  formulas(s, [["정밀도 = 45.98 / (45.98 + 22.02) = 0.68", "합친 TP를 합친 TP + FP로 나눔"], ["재현율 = 45.98 / (45.98 + 22.02) = 0.68", "합친 TP를 합친 TP + FN으로 나눔"], ["F1 = 2PR / (P + R) = 0.68", ""]], { x: 5.9, y: 1.7, w: 6.9, h: 2.2, fs: 15 });
  bullets(s, ["환자 한 명을 틀리면 한 클래스에 FP, 다른 클래스에 FN → 합치면 FP 합 = FN 합이라서 P = R = F1", "= (TP_w + TN_w) / 전체 가중 합 = 맞힌 무게 / 전체 무게 (가중 정확도 = 균형 정확도)", "모두 음성이면 34 / 68 = 0.5"], { x: 5.9, y: 3.95, w: 6.9, h: 1.5, fontSize: 13 });
  code(s, "# scikit-learn 1.8.0  |  우리 코드: src/deeppatho_gen/weighting.py  balanced_prf\nw = compute_sample_weight(\"balanced\", y)   # sklearn.utils.class_weight\nprecision_recall_fscore_support(y, pred, average=\"micro\", sample_weight=w)   # sklearn.metrics", X0, 5.5, CW, 1.3); }

// ---------------------------------------------------------------- frozen
pres.addSection({ title: "frozen 결과" });
{ const s = slideOf("CONTENT", "frozen 결과");
  [["① 패치", "슬라이드를 20x 패치로 자름 (환자 1명 = 슬라이드 1장)"], ["② 특징", "UNI2-h(사전학습, 고정)가 패치마다 1536차원 특징 추출"], ["③ ABMIL", "패치 중요도(attention)로 가중 합쳐 환자 1명당 벡터 1개, 학습은 이 부분만"], ["④ 환자 점수", "0~1 점수. 기준선은 검증 음성의 FDR 5%로 결정"]].forEach((c, i) => {
    const x = X0 + i * 3.08; s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w: 2.85, h: 2.5, fill: { color: i === 3 ? HL : LIGHT }, line: { color: "D1D5DB", width: 1 }, rectRadius: 0.08 });
    s.addText(c[0], { x: x + 0.2, y: 1.6, w: 2.45, h: 0.5, fontSize: 20, bold: true, color: C.accent1, margin: 0, isTextBox: true });
    s.addText(c[1], { x: x + 0.2, y: 2.15, w: 2.45, h: 1.75, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true }); });
  bullets(s, ["데이터: TCGA-LUAD 환자 448명 = 음성(WT) 412 + 양성(E19del 18 + L858R 18). 희귀 변이 8, 미확인 15는 제외 (교수님 라벨, 10/26)", "스플릿: 환자 단위 70/15/15, 고정 5개(seed 42~46). 스플릿당 테스트는 음성 63명 + 양성 5명, 검증은 음성 62 + 양성 6", "교수님 10/30 지시: 양성 환자의 모든 패치에 양성 라벨 (파인튜닝 쪽에 해당)"], { x: X0, y: 4.35, w: CW, h: 2.4, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "frozen 결과");
  s.addText("UNI2-h 사전학습 + ABMIL  |  FDR 5%  |  가중 혼동행렬 (5개 스플릿 평균 ± SD)", { x: X0, y: 1.35, w: CW, h: 0.4, fontSize: 17, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  table(s, [["", "예측 양성 (T)", "예측 음성 (F)"], [bd("실제 양성 (T)"), hl("TP = " + f5.w_tp), "FN = " + f5.w_fn], [bd("실제 음성 (F)"), "FP = " + f5.w_fp, hl("TN = " + f5.w_tn)]], { x: X0, y: 1.95, w: 7.6, colW: [2.2, 2.7, 2.7], fs: 20, rowH: 0.95 });
  bullets(s, ["가중값 = 인원수 × 가중치 (음성 0.54, 양성 6.8)", `인원수로는 TP ${f5.tp}, FN ${f5.fn}, FP ${f5.fp}, TN ${f5.tn}`, "양성 5명 중 평균 1.6명을 찾고, 놓친 양성이 가중값으로 가장 큰 칸"], { x: 8.5, y: 1.95, w: 4.3, h: 3.4, fontSize: 16 });
  bullets(s, ["음성 쪽 합(FP + TN) = 양성 쪽 합(TP + FN) = 34: 두 클래스를 같은 무게로 센 값", "TP를 늘리려면 기준선을 낮춰야 하고, 그러면 FP도 함께 늘어남 (FDR 5%가 그 한도를 정함)"], { x: X0, y: 5.2, w: CW, h: 1.5, fontSize: 17 }); }
{ const s = slideOf("CONTENT", "frozen 결과");
  table(s, [["지표 (FDR 5%)", "값", "설명"], ["기준선 (평균)", f5.thr, "검증 음성 FDR 5%로 정한 임계값"], ["양성 recall", f5.recall, "양성 5명 중 찾은 비율"], ["테스트 음성 FPR", f5.fpr, "FP / (FP + TN): 목표 5% 안"], [bd("micro P = R = F1 (가중)"), hl(f5.bal), "예전 weighted(가중 없음) 0.91은 음성이 많아 높게 나온 값"], ["양성 정밀도 (가중 없음)", f5.binP, "양성이라고 한 것 중 진짜 양성"], ["ROC-AUC", f5.auc, "다음 슬라이드에서 설명"], ["PR-AUC (가중)", f5.prw, "다음 슬라이드에서 설명"]],
    { x: X0, y: 1.5, w: CW, colW: [3.8, 2.3, 6.0], fs: 16, rowH: 0.58 });
  note(s, "UNI2-h 사전학습 + ABMIL, 5개 스플릿 평균 ± SD.", 6.3, { fontSize: 14 }); }
{ const s = slideOf("CONTENT", "frozen 결과");
  table(s, [["", "ROC-AUC", "PR-AUC"],
    ["곡선의 축", "세로 TPR (재현율), 가로 FPR", "세로 정밀도, 가로 재현율"],
    ["의미", "양성 1명과 음성 1명을 뽑았을 때 양성 점수가 더 높을 확률", "재현율을 올려 갈 때 정밀도가 얼마나 유지되나 (양성 찾기에 초점)"],
    ["랜덤 예측 기준선", "0.5", "가중 없음: 양성 비율 약 0.07 (5/68) / 가중: 0.5 (이론)"],
    ["클래스 가중의 영향", hl("없음: TPR·FPR은 각 클래스 안에서 나눈 비율이라 가중치가 약분됨"), hl("있음: 정밀도의 분모에 양성(TP)과 음성(FP)이 섞여 있음")],
    ["우리의 보고", "가중 없이 (가중해도 같은 값)", "가중 버전 + 가중 없는 값 병기"]], { x: X0, y: 1.5, w: CW, colW: [2.6, 4.7, 4.8], fs: 15, rowH: 0.75 });
  code(s, "roc_auc_score(y, score)\naverage_precision_score(y, score, sample_weight=compute_sample_weight(\"balanced\", y))", X0, 6.0, CW, 0.75); }
{ const s = slideOf("CONTENT", "frozen 결과");
  const rows = [["모델", "ROC-AUC", "PR-AUC\n(가중 없음)", "PR-AUC\n(가중)"]];
  NM.forEach(([lab, k], i) => { const a = M(k, 0.05); const f = (t) => (i === 0 ? hl(t) : t); rows.push([i === 0 ? hl(lab) : lab, f(a.auc), f(a.pr), f(a.prw)]); });
  table(s, rows, { x: X0, y: 1.4, w: 7.2, colW: [3.0, 1.3, 1.45, 1.45], fs: 13, rowH: 0.45 });
  bullets(s, ["ROC-AUC: 0.75~0.79로 모델 간 차이가 SD(0.10~0.12) 안", "PR-AUC가 가중 없음 0.45, 가중 0.82로 크게 다른 것은 기준선이 0.07에서 0.5로 바뀌었기 때문: 두 값을 서로 비교하지 않음", "가중 없는 0.45는 기준선 0.07의 약 6배, 가중 0.82는 기준선 0.5(이론)보다 높음", "같은 지표 안에서 모델 간 차이는 SD 안이라 순위를 매기기 어려움"], { x: 8.0, y: 1.4, w: 4.8, h: 4.7, fontSize: 15 });
  note(s, "frozen 행이 기준. 5개 스플릿 평균 ± SD. 가중 PR-AUC의 기준선 0.5는 이론값이며 실제 데이터에서는 확인하지 않음.", 5.6, { w: 7.2, h: 0.7, fontSize: 13 }); }
{ const s = slideOf("CONTENT", "frozen 결과");
  const rows = [["스플릿", "기준선", "TP", "FP", "FN", "TN", "양성 recall", "micro F1 (가중)", "ROC-AUC"]];
  D.per_split["frozen"].forEach((r) => rows.push([r.split, r.thr, r.tp, r.fp, r.fn, r.tn, r.recall, r.bal, r.auc]));
  table(s, rows, { x: X0, y: 1.5, w: CW, colW: [1.4, 1.4, 1.0, 1.0, 1.0, 1.0, 1.7, 2.1, 1.5], fs: 17, rowH: 0.6, centerFirst: true });
  bullets(s, ["스플릿마다 재현율이 0(스플릿 45)에서 0.60(스플릿 43)까지 크게 흔들림: 테스트 양성이 5명뿐이라 한 명 차이가 0.2", "스플릿 44는 ROC-AUC가 0.60으로 낮음 (양성과 음성 점수가 겹침)"], { x: X0, y: 5.4, w: CW, h: 1.4, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "frozen 결과");
  pic(s, "kde_frozen.png", X0, 1.5, 12.1, 2.145);
  bullets(s, ["KDE: 테스트 환자 점수 분포 (회색 음성, 적갈색 양성). 눈금은 환자 한 명씩", "5개 합산에서 음성은 0.1~0.5, 양성은 0.6~1.0에 몰려 분리됨 (AUC 0.77)", "양성 일부(스플릿마다 1~2명)는 음성 분포 안의 낮은 점수에 있어 놓침 → 낮은 recall의 원인", "양성이 스플릿당 5명뿐이라 스플릿별 KDE 모양은 불안정, 합산 그림을 기준으로 해석"], { x: X0, y: 3.9, w: CW, h: 2.9, fontSize: 18 }); }

// ---------------------------------------------------------------- 파인튜닝 방법
pres.addSection({ title: "파인튜닝 방법" });
{ const s = slideOf("CONTENT", "파인튜닝 방법");
  [["① 라벨", "양성 환자의 모든 패치 = 양성, 음성 환자의 모든 패치 = 음성 (교수님 10/30)"], ["② 학습", "UNI2-h 백본 전체(6.8억 파라미터) + 선형 헤드를 패치 분류로 학습. pos_weight BCE"], ["③ 체크포인트", "검증 loss가 최소인 시점의 가중치를 저장"], ["④ 평가", "그 백본으로 모든 패치를 다시 임베딩 → frozen과 같은 ABMIL → 같은 FDR 평가"]].forEach((c, i) => {
    const x = X0 + i * 3.08; s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w: 2.85, h: 2.7, fill: { color: i === 3 ? HL : LIGHT }, line: { color: "D1D5DB", width: 1 }, rectRadius: 0.08 });
    s.addText(c[0], { x: x + 0.2, y: 1.6, w: 2.45, h: 0.5, fontSize: 20, bold: true, color: C.accent1, margin: 0, isTextBox: true });
    s.addText(c[1], { x: x + 0.2, y: 2.15, w: 2.45, h: 1.95, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true }); });
  bullets(s, ["frozen과 같은 점: 환자·스플릿·ABMIL 구조·FDR 규칙·평가 지표 (모델 차이만 비교)", "교수님 11/05 지시 반영: 마지막 몇 블록이 아니라 백본 전체를 학습"], { x: X0, y: 4.55, w: CW, h: 2.2, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "파인튜닝 방법");
  table(s, [["단계", "내용"],
    ["입력", "256px 20x 패치 158,629개 (환자 448명, 슬라이드 1장씩) → 224px로 리사이즈, ImageNet 정규화. 학습 증강: 상하좌우 뒤집기, 90도 회전"],
    ["시작점", "스플릿마다 사전학습 UNI2-h로 초기화, 선형 헤드(1536 → 1)는 Xavier 초기화"],
    ["학습", "학습 환자(약 313명)의 모든 패치, 배치 64, BCE + pos_weight, AdamW (weight decay 1e-2), 백본 lr 고정(스케줄러·warmup 없음), 헤드 lr 1e-3, bf16 + gradient checkpointing"],
    ["체크포인트", "검증 환자의 모든 패치 loss가 최저인 시점의 백본·헤드를 저장. 얼리 스탑 없이 끝까지 돌리고 최저 시점으로 복원"],
    ["평가", "저장한 백본으로 448명의 패치를 다시 임베딩(1536차원) → ABMIL (은닉 256, 드롭아웃 0.25, AdamW lr 2e-4, 최대 60 epoch, patience 10) → 환자 점수 → FDR 5% 평가"]],
    { x: X0, y: 1.45, w: CW, colW: [1.9, 10.2], fs: 15, rowH: 0.85 }); }
{ const s = slideOf("CONTENT", "파인튜닝 방법");
  table(s, [["실행", "백본 lr", "학습 epoch", "검증 간격", "선택된 체크포인트"],
    ["FT 1e-6", "1e-6", "3", "epoch 끝마다", "5개 스플릿 모두 epoch 1"], ["FT 1e-7", "1e-7", "3", "epoch 끝마다", "5개 스플릿 모두 epoch 1"], ["FT 3e-8", "3e-8", "3", "epoch 끝마다", "5개 스플릿 모두 epoch 1"],
    ["초반 ckpt 3e-7", "3e-7", "2", "0.25 epoch마다", "5개 스플릿 모두 0.25 epoch"], ["초반 ckpt 1e-7", "1e-7", "2", "0.25 epoch마다", "4개 스플릿 0.25, 스플릿 44는 0.75"], ["초반 ckpt 3e-8", "3e-8", "2", "0.25 epoch마다", "4개 스플릿 0.25, 스플릿 44는 0.75"]],
    { x: X0, y: 1.45, w: CW, colW: [2.6, 1.4, 1.7, 2.4, 4.0], fs: 15, rowH: 0.55 });
  bullets(s, ["위 세 줄은 lr만 바꾼 스윕 (교수님 11/13: 한 번에 한 가지). epoch 2, 3은 돌렸지만 선택된 체크포인트가 아니라 결과에는 쓰이지 않음", "아래 세 줄: 검증 loss 최저가 첫 epoch 안에 있어서 검증 간격만 1/4 epoch로 촘촘히 바꿈", "3e-7을 epoch 단위로 돌린 실행은 스플릿 42만 끝나 제외, 초반 ckpt 3e-7로 대체"], { x: X0, y: 5.35, w: CW, h: 1.45, fontSize: 14 }); }

// ---------------------------------------------------------------- 파인튜닝 결과
pres.addSection({ title: "파인튜닝 결과" });
{ const s = slideOf("CONTENT", "파인튜닝 결과");
  const rows = [["모델 (FDR 5%)", "TP", "FP", "양성 recall", "micro F1\n(가중)", "ROC-AUC", "PR-AUC\n(가중)"]];
  NM.forEach(([lab, k], i) => { const a = M(k, 0.05); const f = (t) => (i === 0 ? hl(t) : t); rows.push([i === 0 ? hl(lab) : lab, f(a.tp), f(a.fp), f(a.recall), f(a.bal), f(a.auc), f(a.prw)]); });
  table(s, rows, { x: X0, y: 1.4, w: CW, colW: [3.5, 1.2, 1.2, 1.6, 1.6, 1.5, 1.5], fs: 14, rowH: 0.48 });
  bullets(s, ["5개 스플릿 평균 ± SD. 어떤 lr에서도 frozen보다 일관되게 좋은 파인튜닝 모델은 없고, 차이는 모두 SD 안", "lr 1e-6이 가장 나쁨 (FP 3.6, recall 0.24, PR-AUC 0.77). lr 3e-8은 frozen과 거의 같음 (백본이 거의 안 바뀐 것으로 추정)", "'1 epoch 시점' = 에폭 단위 검증 실행에서 선택된 체크포인트, '초반 ckpt' = 0.25 epoch 간격 검증 실행의 최저 loss 시점"], { x: X0, y: 5.4, w: CW, h: 1.4, fontSize: 14 }); }
{ const s = slideOf("CONTENT", "파인튜닝 결과");
  pic(s, "kde_ft_pooled.png", X0, 1.5, 12.1, 2.25);
  bullets(s, ["KDE: 5개 스플릿 테스트 점수 합산 (음성 315명, 양성 25명). 왼쪽 frozen, 오른쪽으로 파인튜닝 4종", "lr 3e-7·1e-7·3e-8: frozen과 거의 같은 분포. 음성 0.1~0.5, 양성 0.6~1.0에 몰림 (AUC 0.77~0.78)", "lr 1e-6: 음성 점수가 0.05 근처로 몰리고 양성도 낮은 점수로 퍼져 분리가 나빠짐 (AUC 0.74)", "파인튜닝이 분포를 더 갈라놓지 못함: 표에서 본 '차이 없음'을 그림으로도 확인"], { x: X0, y: 4.0, w: CW, h: 2.8, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "파인튜닝 결과");
  pic(s, "kde_frozen_vs_ft_by_split.png", X0 + 0.6, 1.4, 10.9, 3.27);
  bullets(s, ["위: frozen + ABMIL, 아래: FT lr 1e-7 (초반 체크포인트) + ABMIL. 같은 환자·같은 스플릿의 테스트 점수", "스플릿 42, 43, 45, 46에서 두 행이 거의 같은 모양. 스플릿 44만 AUC 0.60 → 0.63으로 다름", "백본을 바꿨는데도 환자 점수 분포가 거의 그대로 → 파인튜닝이 새 정보를 주지 못함"], { x: X0, y: 4.85, w: CW, h: 1.95, fontSize: 17 }); }
{ const s = slideOf("CONTENT", "파인튜닝 결과");
  const c = D.curves;
  pic(s, "ft_loss_curves.png", X0, 1.4, 7.4, 2.6);
  table(s, [["lr", "최소 검증 loss", "최소 epoch (평균)", "epoch 2 검증 loss", "epoch 2 학습 loss"], ["3e-7", c["A2 lr 3e-7"].min, c["A2 lr 3e-7"].ep, c["A2 lr 3e-7"].last, c["A2 lr 3e-7"].tr_last], ["1e-7", c["A2 lr 1e-7"].min, c["A2 lr 1e-7"].ep, c["A2 lr 1e-7"].last, c["A2 lr 1e-7"].tr_last], ["3e-8", c["A2 lr 3e-8"].min, c["A2 lr 3e-8"].ep, c["A2 lr 3e-8"].last, c["A2 lr 3e-8"].tr_last]], { x: X0, y: 4.2, w: 7.4, colW: [0.9, 1.7, 1.7, 1.6, 1.5], fs: 13, rowH: 0.42 });
  bullets(s, ["5개 스플릿 모두 검증 loss 최저가 0.25~0.75 epoch (평균 0.25~0.35)", "그 뒤로 검증 loss는 오르고 학습 loss는 계속 내려감", "lr이 작을수록 덜 오르지만(1.64 vs 2.83) 최저점 자체는 1.2 부근으로 같음", "검증 패치 AUC는 0.75 → 0.72로 거의 유지: 순위가 아니라 확률이 과신되는 쪽", "원인은 추가 확인이 필요함"], { x: 8.2, y: 1.45, w: 4.6, h: 4.9, fontSize: 15 });
  note(s, "정규화 5종(color aug, 패치 상한, head lr, DropPath, LLRD)도 스플릿 42에서 같은 결과 (부록).", 6.4, { fontSize: 13 }); }

// ---------------------------------------------------------------- 마무리
pres.addSection({ title: "마무리" });
{ const s = slideOf("CONTENT", "마무리");
  bullets(s, [`frozen + ABMIL (FDR 5%): recall ${f5.recall}, 가중 micro F1 ${f5.bal}, ROC-AUC ${f5.auc}, 가중 PR-AUC ${f5.prw}`, "전체 파인튜닝은 lr 4종 모두에서 frozen을 일관되게 넘지 못함 (차이는 SD 안), KDE도 분리가 더 나아지지 않음", "파인튜닝의 모든 실행에서 검증 loss가 0.25~0.35 epoch(평균)에서 최저 후 상승하고 검증 패치 AUC는 거의 유지됨", "이 현상의 원인은 아직 확인이 필요함"], { x: X0, y: 1.6, w: CW, h: 4.9, fontSize: 22 }); }
{ const s = slideOf("CONTENT", "마무리");
  card(s, X0, 1.4, 12.1, 1.55, "질문 1. 평가 기준", ["micro 가중 P/R/F1 (예시 0.68)과 양성 클래스만의 F1 (0.55) 중 어느 쪽을 기준으로 할까요? (11/13에서 확인하기로 한 것)"], { fs: 16, tfs: 19 });
  card(s, X0, 3.1, 12.1, 2.75, "질문 2. 다음 방향 (제안)", ["A. frozen + ABMIL을 최종 모델로 하고, 파인튜닝은 '개선 없음' 결과로 정리 (제 기본 제안)", "B. HC-FT식 패치 정제 후 파인튜닝: '환자 라벨을 모든 패치에' 규칙을 바꿔야 해서 승인이 필요합니다", "C. 슬라이드 단위 end-to-end 학습"], { fs: 16, tfs: 19 });
  note(s, "참고: DeepPATHO 사전학습 모델 파일과 학습 곡선(epoch, 학습률)은 Sai 교수님께 요청 중. 논문·보충자료·공개 코드에는 epoch 수가 없음.", 6.0, { fontSize: 14, h: 0.7 }); }

// ---------------------------------------------------------------- 부록
pres.addSection({ title: "부록" });
{ const s = slideOf("CONTENT", "부록");
  const rows = [["스플릿", "기준선", "TP", "FP", "FN", "TN", "양성 recall", "micro F1 (가중)", "ROC-AUC"]];
  D.per_split["A2 lr 1e-7"].forEach((r) => rows.push([r.split, r.thr, r.tp, r.fp, r.fn, r.tn, r.recall, r.bal, r.auc]));
  table(s, rows, { x: X0, y: 1.5, w: CW, colW: [1.4, 1.4, 1.0, 1.0, 1.0, 1.0, 1.7, 2.1, 1.5], fs: 17, rowH: 0.6, centerFirst: true });
  note(s, "FT lr 1e-7 (초반 체크포인트) + ABMIL, FDR 5%. 다른 모델은 runs/ft_sweep/fdr_by_split.csv.", 5.3); }
{ const s = slideOf("CONTENT", "부록");
  const rows = [["실험 (스플릿 42, lr 1e-7 기준)", "최소 검증 loss", "최소 epoch", "마지막 loss", "ABMIL 테스트 AUC"]];
  const nm = { A2_finer_eval: "기준 (A2 lr 1e-7)", "A2_lr3e-8": "기준 (A2 lr 3e-8)", A3_very_fine: "검증 간격 1/20 epoch", B_color_aug: "+ 색 증강", C_cap100: "+ 슬라이드당 패치 100개", "D_head1e-4": "+ 헤드 lr 1e-4", E1_droppath: "+ DropPath 0.1", E2_llrd: "+ 층별 lr 감쇠 0.8 (lr 3e-7)" };
  D.reg.forEach((r) => rows.push([nm[r.exp] || r.exp, r.vl_best, r.best_ep, r.vl_last, r.abmil_test]));
  table(s, rows, { x: X0, y: 1.5, w: CW, colW: [4.6, 2.0, 1.6, 1.8, 2.1], fs: 15, rowH: 0.5 });
  note(s, "스플릿 42만 시험. 정규화 5종 모두 최소 검증 loss 1.25~1.32, 최소 epoch 0.25~0.5로 기준과 같고 이후 상승.", 6.1, { fontSize: 14 }); }
{ const s = slideOf("CONTENT", "부록");
  bullets(s, ["지표 함수: src/deeppatho_gen/weighting.py (pos_weight, balanced_prf, balanced_auc, balanced_ap)", "FDR 평가: scripts/fdr_ft_sweep.py → runs/ft_sweep/fdr_by_split.csv, fdr_summary.csv", "파인튜닝: scripts/egfr_uni2h_ft.py (--full), scripts/egfr_uni2h_ft2.py (초반 ckpt), 점수는 runs/ft_sweep/, runs/ft2/", "frozen 점수: runs/egfr_prof_uni2h/splits_scores.csv (method = abmil)", "덱 데이터·그림: scripts/make_lm8_data.py → reports/lm8/"], { x: X0, y: 1.6, w: CW, h: 4.6, fontSize: 19 }); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT, "slides:", n, "notes:", NOTES.length); })();
