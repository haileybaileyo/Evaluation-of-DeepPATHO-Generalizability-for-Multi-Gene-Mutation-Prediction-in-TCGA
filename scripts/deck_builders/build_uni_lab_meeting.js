// Lab-meeting deck: UNI-frozen EGFR experiments + Cox pre-training. Same frame as the reference deck (maroon, Times titles, rules, name footer).
//   node scripts/deck_builders/build_uni_lab_meeting.js reports/EGFR_UNI_LabMeeting.pptx   (needs pptxgenjs: NODE_PATH=<dir>/node_modules)
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const NOTES = require("./uni_lab_meeting_notes.js");
const R = "/home/hailey/DeepPATHO-Generalizability/reports/";

const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5, same as the reference deck
pres.title = "UNI-based EGFR mutation prediction";
pres.author = "Heejae Kwon";

const THEME = {
  name: "EGFR UNI Lab Meeting",
  headFontFace: "Times New Roman",
  bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97",
    accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" },
};
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const HEX = THEME.colors;
const FOOT = "UNI-based EGFR mutation prediction from H&E images (TCGA-LUAD)";

const NAME = { text: { text: "Heejae Kwon", options: { x: 0.5, y: 6.92, w: 3.5, h: 0.45, fontFace: "Times New Roman", fontSize: 14, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true } } };
pres.defineSlideMaster({
  title: "TITLE_SLIDE", background: { color: "FFFFFF" },
  objects: [
    { line: { x: 0.37, y: 1.13, w: 12.6, h: 0, line: { color: C.accent2, width: 3 } } },
    { line: { x: 0.37, y: 1.2, w: 12.6, h: 0, line: { color: C.accent2, width: 1.5 } } },
    { line: { x: 0.37, y: 4.04, w: 12.6, h: 0, line: { color: C.accent2, width: 1.5 } } },
    { line: { x: 0.37, y: 4.1, w: 12.6, h: 0, line: { color: C.accent2, width: 3 } } },
    { line: { x: 0.38, y: 6.86, w: 12.61, h: 0, line: { color: C.accent2, width: 1.5 } } },
    NAME,
    { text: { text: FOOT, options: { x: 5.9, y: 6.95, w: 7.0, h: 0.35, fontSize: 10, color: C.text1, align: "right", margin: 0, valign: "middle", isTextBox: true } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.45, w: 11.5, h: 2.4, fontSize: 40, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 1.4, y: 4.35, w: 10.5, h: 1.9, fontSize: 20, color: C.text1, align: "center", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" },
  objects: [
    { line: { x: 0.39, y: 1.13, w: 12.6, h: 0, line: { color: C.accent2, width: 3 } } },
    { line: { x: 0.38, y: 6.86, w: 12.61, h: 0, line: { color: C.accent2, width: 1.5 } } },
    NAME,
    { placeholder: { options: { name: "title", type: "title", x: 0.87, y: 0.2, w: 11.6, h: 0.8, fontSize: 34, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.15, y: 6.95, w: 0.7, h: 0.35, fontSize: 11, color: HEX.accent5, align: "right" },
});

const X0 = 0.5, CW = 12.33;
const T = { color: C.text1, fontSize: 15, valign: "top", margin: 0, isTextBox: true };
const text = (s, str, o) => s.addText(str, Object.assign({}, T, o));
const head = (s, str, x, y, w, size) => text(s, str, { x, y, w, h: 0.4, fontSize: size || 18, bold: true, color: C.accent1 });
const panel = (s, x, y, w, h, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: C.background2 }, line: { color: C.accent6, width: 1 }, objectName: name || "Panel" });
function bullets(s, items, o) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6 } }));
  text(s, runs, o);
}
function box(s, str, x, y, w, h, o) {
  o = o || {};
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: o.filled ? C.accent1 : C.background1 }, line: { color: C.accent1, width: 1.5 }, objectName: o.name || "Box" });
  s.addText(str, { x: x + 0.06, y, w: w - 0.12, h, align: "center", valign: "middle", fontSize: o.size || 14, bold: !!o.bold, color: o.filled ? C.background1 : C.text1, margin: 0, isTextBox: true });
}
const arrow = (s, x, y, w, h) => s.addShape(pres.shapes.LINE, { x, y, w, h, line: { color: C.accent2, width: 2, endArrowType: "triangle" }, objectName: "Arrow" });
function table(s, rows, o) {
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.accent1 }, fontSize: o.fontSize || 14, valign: "middle", align: "center" } });
  const body = rows.slice(1).map((r, i) => r.map((c, j) => ({ text: String(c), options: { bold: j === 0, color: HEX.dk1, fill: { color: i % 2 === 0 ? "F9FAFB" : "FFFFFF" }, fontSize: o.fontSize || 14, valign: "middle", align: j === 0 ? "left" : "center" } })));
  s.addTable([rows[0].map(hdr)].concat(body), { x: o.x, y: o.y, w: o.w, colW: o.colW, rowH: o.rowH, border: { type: "solid", pt: 1, color: HEX.accent6 }, margin: [0.03, 0.08, 0.03, 0.08] });
}
function stat(s, big, label, x, y, w, color) {
  panel(s, x, y, w, 1.45, "Stat " + label);
  text(s, big, { x, y: y + 0.12, w, h: 0.75, fontSize: 36, bold: true, color: color || C.accent1, align: "center", valign: "middle", fontFace: "Times New Roman" });
  text(s, label, { x: x + 0.1, y: y + 0.88, w: w - 0.2, h: 0.5, fontSize: 13, color: C.accent5, align: "center", valign: "top" });
}
const chartBase = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.accent5, valAxisLabelColor: HEX.accent5, dataLabelColor: HEX.dk1, titleColor: HEX.accent1,
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11, legendFontSize: 12,
  valGridLine: { color: HEX.accent6, size: 0.75 }, catGridLine: { style: "none" },
};

let n = 0;
function slideOf(layout, section) {
  const s = pres.addSlide({ masterName: layout, sectionTitle: section });
  s.addNotes(NOTES[n].script); s.addText(NOTES[n].title, { placeholder: "title" }); n++;
  return s;
}

// 1 ---------- title
pres.addSection({ title: "Introduction" });
{
  const s = slideOf("TITLE_SLIDE", "Introduction");
  s.addText("Frozen pathology foundation-model (UNI) features with a small trained head, and Cox survival pre-training", { placeholder: "subtitle" });
  text(s, "Lab meeting  |  Heejae Kwon", { x: 1.4, y: 5.45, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center" });
}
// 2 ---------- intro
{
  const s = slideOf("CONTENT", "Introduction");
  panel(s, X0, 1.45, 5.9, 5.1, "Question panel");
  head(s, "연구 질문", X0 + 0.3, 1.7, 5.3, 20);
  text(s, "DeepPATHO의 접근을 ALK가 아닌 다른 변이(EGFR 우선)에도 쓸 수 있는가?", { x: X0 + 0.3, y: 2.25, w: 5.3, h: 1.5, fontSize: 22, bold: true });
  bullets(s, ["논문 데이터와 가중치는 비공개 → 공개 TCGA-LUAD로 일반화 연구", "교수님 가이드: UNI 같은 파운데이션 모델 사용 가능", "오늘의 질문: UNI 특징에 EGFR 신호가 있는가, 있다면 얼마나 강한가?"], { x: X0 + 0.3, y: 4.0, w: 5.3, h: 2.4, fontSize: 16, color: C.accent5 });
  head(s, "오늘 발표", 6.9, 1.5, 6.0, 20);
  ["UNI 고정 + 출력층 학습 (설계와 평가 방법)", "결과: 같은 split 5개, 환자 단위 5-fold CV ×20", "점수 분포(Prediction Score Histogram)와 정밀도·재현율", "후속 분석: 변이 종류, 라벨 정의, 학습 곡선, 다른 유전자", "Cox 생존 사전학습 파일럿", "정리와 논의할 점"].forEach((t, i) => {
    const y = 2.1 + i * 0.7;
    s.addShape(pres.shapes.OVAL, { x: 6.9, y, w: 0.46, h: 0.46, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: "Number " + (i + 1) });
    s.addText(String(i + 1), { x: 6.9, y, w: 0.46, h: 0.46, align: "center", valign: "middle", fontSize: 15, bold: true, color: C.background1, margin: 0, isTextBox: true });
    text(s, t, { x: 7.55, y, w: 5.3, h: 0.46, fontSize: 16, valign: "middle" });
  });
}
// 3 ---------- data
pres.addSection({ title: "Method" });
{
  const s = slideOf("CONTENT", "Method");
  stat(s, "534", "TCGA-LUAD 진단(DX) FFPE 슬라이드", X0, 1.5, 2.85);
  stat(s, "471", "환자 (종양 패치가 있는 환자)", X0 + 3.16, 1.5, 2.85);
  stat(s, "60", "EGFR 양성 환자 (12.7%)", X0 + 6.32, 1.5, 2.85);
  stat(s, "158,629", "패치 쌍 (20x + 5x, 256×256)", X0 + 9.48, 1.5, 2.85);
  panel(s, X0, 3.2, 6.05, 3.4, "Label panel"); head(s, "라벨", X0 + 0.25, 3.35, 5.5);
  bullets(s, ["cBioPortal(PanCancer Atlas) 변이 기록: EGFR 변이가 하나라도 있으면 양성", "변이 종류 분류(classic / activating / other)는 문헌 기준으로 직접 분류 — 전문가 검토 전", "종양 분류기로 거른 패치, 슬라이드당 최대 300개"], { x: X0 + 0.25, y: 3.85, w: 5.55, h: 2.7, fontSize: 17 });
  panel(s, 6.78, 3.2, 6.05, 3.4, "Split panel"); head(s, "분할 방식 (모두 환자 단위, 양성 비율 유지)", 7.03, 3.35, 5.6);
  bullets(s, ["고정 split ×5 (seed 42~46): 학습 329 / 검증 71 / 테스트 71명 (테스트 양성 9명)", "환자 단위 층화 5-fold × 20회 반복 교차검증", "같은 환자의 패치는 서로 다른 split에 섞이지 않음"], { x: 7.03, y: 3.85, w: 5.55, h: 2.7, fontSize: 17 });
}
// 4 ---------- method 1
{
  const s = slideOf("CONTENT", "Method");
  const y = 1.7, h = 1.35;
  box(s, "패치 쌍\n20x · 5x\n256×256", X0, y, 2.0, h, { size: 14 });
  box(s, "UNI v1\n(ViT-L, 303M)\n고정 · 학습 안 함", 3.0, y, 2.35, h, { filled: true, size: 14, bold: true });
  box(s, "임베딩\n20x 1024-d\n5x 1024-d", 6.35, y, 2.0, h, { size: 14 });
  box(s, "출력층 (학습)\n선형 또는 MLP", 9.35, y, 2.0, h, { filled: true, size: 14, bold: true });
  box(s, "EGFR\n확률", 12.0, y, 0.85, h, { size: 13 });
  [[2.5, 0.5], [5.35, 1.0], [8.35, 1.0], [11.35, 0.65]].forEach(([x, w]) => arrow(s, x, y + h / 2, w, 0));
  text(s, "슬라이드 점수 = 슬라이드 내 패치 확률의 평균", { x: X0, y: 3.2, w: CW, h: 0.4, fontSize: 16, bold: true, color: C.accent1, align: "center" });
  panel(s, X0, 3.85, 6.05, 2.75, "UNI panel"); head(s, "UNI 임베딩", X0 + 0.25, 4.0, 5.5);
  bullets(s, ["MahmoodLab UNI v1 (timm vit_large_patch16_224)", "256→224 리사이즈, ImageNet 정규화", "CLS 토큰 대신 14×14 패치 토큰 평균 → 1024-d", "임베딩은 한 번만 뽑아 캐시 (학습은 수 분)"], { x: X0 + 0.25, y: 4.45, w: 5.55, h: 2.1, fontSize: 16 });
  panel(s, 6.78, 3.85, 6.05, 2.75, "Head panel"); head(s, "출력층 (무작위 초기화)", 7.03, 4.0, 5.6);
  bullets(s, ["선형: Linear(입력 → 1)", "MLP: 입력 → 256 → 64 → 1 (ReLU, Dropout 0.3)", "입력 변형: 20x / 5x / 20x+5x 이어붙임(2048-d)", "환자 라벨을 그 환자의 모든 패치에 복사해 패치 단위 학습"], { x: 7.03, y: 4.45, w: 5.55, h: 2.1, fontSize: 16 });
}
// 5 ---------- method 2
{
  const s = slideOf("CONTENT", "Method");
  panel(s, X0, 1.45, 6.05, 5.15, "Train panel"); head(s, "학습 설정 (튜닝 없음, 고정값)", X0 + 0.25, 1.6, 5.6);
  bullets(s, ["입력 표준화: 학습 패치의 평균·표준편차", "손실: BCE + pos_weight (음성/양성 ≈ 6)", "Adam, lr 1e-3, weight decay 1e-4", "배치 2048, 최대 40 epoch", "검증 손실 5 epoch 개선 없으면 중단, 최저 시점 가중치 사용", "하이퍼파라미터 탐색 없음 → 테스트에 맞춘 조정 없음"], { x: X0 + 0.25, y: 2.1, w: 5.55, h: 4.4, fontSize: 18 });
  panel(s, 6.78, 1.45, 6.05, 5.15, "Eval panel"); head(s, "평가 설계", 7.03, 1.6, 5.6);
  bullets(s, ["① 같은 split 42~46 (초기값 5개 평균): 기존 실험과 같은 테스트 환자로 비교", "② 환자 단위 5-fold ×20: 반복 평균, 환자 단위 부트스트랩 95% CI", "대조군: 환자 라벨을 섞어 같은 절차 → AUC 0.492 (누수·버그 없음)", "임계값은 검증 데이터로만 자동 선택, 테스트에는 사용하지 않음", "지표: AUC, PR-AUC(무작위 = 양성 비율 0.14), 정밀도·재현율"], { x: 7.03, y: 2.1, w: 5.55, h: 4.4, fontSize: 17 });
}
// 6 ---------- result 1: splits
pres.addSection({ title: "Results" });
{
  const s = slideOf("CONTENT", "Results");
  s.addChart(pres.charts.BAR, [
    { name: "UNI 선형", labels: ["42", "43", "44", "45", "46", "평균"], values: [0.585, 0.719, 0.734, 0.615, 0.472, 0.625] },
    { name: "UNI MLP", labels: ["42", "43", "44", "45", "46", "평균"], values: [0.612, 0.726, 0.720, 0.665, 0.437, 0.632] },
    { name: "기존 DeepPATHO 스타일 (처음부터)", labels: ["42", "43", "44", "45", "46", "평균"], values: [0.467, 0.414, 0.434, 0.667, 0.210, 0.438] },
  ], Object.assign({}, chartBase, { x: X0, y: 1.4, w: 7.7, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent3, HEX.accent1, "9CA3AF"],
    showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", dataLabelFontSize: 9, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25,
    showLegend: true, legendPos: "b", showTitle: true, title: "슬라이드 AUC (split seed별 테스트)", titleFontSize: 14, catAxisTitle: "split seed", showCatAxisTitle: true, catAxisTitleFontSize: 11, catAxisTitleColor: HEX.accent5 }));
  panel(s, 8.45, 1.45, 4.38, 5.15, "Reading panel"); head(s, "읽는 법", 8.7, 1.6, 3.9);
  bullets(s, ["UNI MLP는 5개 중 4개 split에서 기존 모델보다 높고, 45번은 동일", "평균: UNI 0.63 vs 기존 0.44", "split 46은 UNI도 낮음(0.44~0.47)", "테스트 양성이 9~16 슬라이드라 split마다 ±0.17 흔들림 → 평균과 방향으로 판단"], { x: 8.7, y: 2.1, w: 3.9, h: 4.4, fontSize: 16 });
}
// 7 ---------- result 2: CV
{
  const s = slideOf("CONTENT", "Results");
  table(s, [["입력 · 출력층", "슬라이드 AUC [95% CI]", "환자 AUC"],
    ["20x · 선형", "0.628 [0.565–0.717]", "0.653"], ["20x · MLP", "0.640 [0.590–0.738]", "0.666"],
    ["5x · 선형", "0.649 [0.584–0.742]", "0.675"], ["5x · MLP", "0.665 [0.610–0.759]", "0.684"],
    ["20x+5x · 선형", "0.657 [0.599–0.757]", "0.681"], ["20x+5x · MLP", "0.658 [0.609–0.760]", "0.680"]],
    { x: X0, y: 1.5, w: 7.6, colW: [2.4, 3.3, 1.9], rowH: 0.58, fontSize: 15 });
  text(s, "환자 단위 5-fold × 20회, 반복 평균. CI는 환자 단위 부트스트랩. 반복마다 얻은 점수를 평균해서 AUC를 구하면 20x+5x MLP는 슬라이드 0.687, 환자 0.709.", { x: X0, y: 5.75, w: 7.6, h: 1.0, fontSize: 12, color: C.accent5 });
  stat(s, "0.28", "PR-AUC (무작위 기준 0.14)", 8.5, 1.5, 4.33);
  stat(s, "0.492", "라벨 섞기 대조군 AUC (신호 없을 때 기대값 0.5)", 8.5, 3.15, 4.33);
  text(s, "5x가 20x와 같거나 약간 높지만 CI가 겹쳐 확정할 수 없음", { x: 8.5, y: 4.85, w: 4.33, h: 1.2, fontSize: 16, color: C.text1 });
}
// 8 ---------- result 3: histograms
{
  const s = slideOf("CONTENT", "Results");
  s.addImage({ path: R + "EGFR_hist_uni_splits.png", x: 0.5, y: 1.4, w: 12.33, h: 12.33 * 496 / 2480, altText: "Score histograms per split" });
  s.addImage({ path: R + "EGFR_hist_uni_cv.png", x: 0.5, y: 4.05, w: 5.3, h: 5.3 * 496 / 992, altText: "CV out-of-fold score histogram" });
  head(s, "Prediction Score Histogram", 6.2, 4.05, 6.6, 18);
  bullets(s, ["빨강 = EGFR+, 회색 = EGFR− 슬라이드 (밀도로 정규화)", "split 43·44: 양성이 오른쪽(0.4~0.7)으로 이동", "split 46: 양성과 음성이 거의 겹침", "CV(오른쪽 아래): 양성 분포가 오른쪽으로 치우치지만 많이 겹침"], { x: 6.2, y: 4.5, w: 6.6, h: 2.2, fontSize: 14 });
}
// 9 ---------- result 4: precision / recall
{
  const s = slideOf("CONTENT", "Results");
  s.addImage({ path: R + "EGFR_uni_pr_roc.png", x: 1.5, y: 1.3, w: 10.3, h: 10.3 * 656 / 2080, altText: "ROC, PR curve and threshold sweep" });
  table(s, [["임계값 규칙 (검증 데이터로 선택)", "재현율", "정밀도", "양성 판정 비율"],
    ["F1 최대", "0.43", "0.22", "28%"], ["재현율 ≥ 0.7 목표", "0.60", "0.20", "42%"], ["재현율 ≥ 0.8 목표", "0.75", "0.18", "60%"], ["전부 양성이라 함 (기준)", "1.00", "0.14", "100%"]],
    { x: 0.9, y: 4.75, w: 7.4, colW: [3.4, 1.2, 1.2, 1.6], rowH: 0.34, fontSize: 13 });
  text(s, [{ text: "상위 10% 슬라이드의 정밀도 0.36", options: { bold: true, breakLine: true } }, { text: "무작위(0.14)의 2.6배", options: { breakLine: true } }, { text: "재현율 0.75를 얻으려면 슬라이드의 60%를 양성으로 불러야 하고 정밀도는 0.18" }],
    { x: 8.7, y: 4.75, w: 4.2, h: 1.9, fontSize: 14 });
}
// 10 ---------- result 5: variant class
{
  const s = slideOf("CONTENT", "Results");
  s.addChart(pres.charts.BAR, [{ name: "슬라이드 AUC", labels: ["classic\n(39명)", "activating\n(10명)", "other-only\n(11명)"], values: [0.736, 0.825, 0.358] }],
    Object.assign({}, chartBase, { x: X0, y: 1.4, w: 6.6, h: 5.3, barDir: "col", chartColors: [HEX.accent1], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", dataLabelFontSize: 13,
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, showLegend: false, showTitle: true, title: "변이 종류별 AUC (각 종류 vs 전체 음성)", titleFontSize: 14 }));
  panel(s, 7.4, 1.45, 5.43, 5.15, "Variant panel"); head(s, "해석", 7.65, 1.6, 4.9);
  bullets(s, ["classic 0.74 [0.66–0.82], activating 0.83 [0.69–0.93]", "other-only(기능 불분명한 변이만 가진 환자)는 0.36 [0.21–0.53] — 음성보다 점수가 낮음", "신호는 활성화 변이에 집중되고, 라벨에 병과 무관한 변이가 섞여 있다는 해석과 일치", "탐색적: 변이 분류는 전문가 검토 전, 환자 10~11명이라 CI가 넓음"], { x: 7.65, y: 2.1, w: 4.95, h: 4.4, fontSize: 16 });
}
// 11 ---------- result 6: extra analyses
{
  const s = slideOf("CONTENT", "Results");
  s.addChart(pres.charts.LINE, [{ name: "슬라이드 AUC", labels: ["32", "64", "112", "160", "240", "320"], values: [0.638, 0.664, 0.729, 0.747, 0.761, 0.737] }],
    Object.assign({}, chartBase, { x: X0, y: 1.4, w: 6.0, h: 3.7, chartColors: [HEX.accent1], lineSize: 3, lineDataSymbolSize: 8, showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "t", dataLabelFontSize: 11,
      valAxisMinVal: 0.5, valAxisMaxVal: 0.85, valAxisMajorUnit: 0.1, showLegend: false, showTitle: true, title: "학습 곡선: 학습 환자 수 → AUC", titleFontSize: 14, catAxisTitle: "학습 환자 수", showCatAxisTitle: true, catAxisTitleFontSize: 11, catAxisTitleColor: HEX.accent5 }));
  s.addChart(pres.charts.BAR, [{ name: "슬라이드 AUC", labels: ["STK11", "TP53", "EGFR", "KRAS", "ALK", "FAT1", "SETBP1"], values: [0.721, 0.710, 0.675, 0.661, 0.647, 0.541, 0.477] }],
    Object.assign({}, chartBase, { x: 6.85, y: 1.4, w: 6.0, h: 3.7, barDir: "col", chartColors: [HEX.accent1], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", dataLabelFontSize: 11,
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, showLegend: false, showTitle: true, title: "다른 유전자 (같은 UNI + MLP, CV)", titleFontSize: 14 }));
  panel(s, X0, 5.3, 12.33, 1.35, "Notes panel");
  bullets(s, ["라벨 정의: activating만 양성으로 학습하면 AUC 0.750 → 0.774 (other-only 제외 0.764), 차이 작음 (other-only 환자를 뺀 집단 기준)", "학습 곡선: 약 160명까지 오르고 그 뒤 평평 → 이 구조에서는 환자 수가 병목이 아님", "환자 단위 ABMIL(UNI 패치 임베딩): 환자 AUC 0.68~0.71로 패치 단위 MLP와 비슷"], { x: X0 + 0.25, y: 5.38, w: 11.85, h: 1.2, fontSize: 13 });
}
// 12 ---------- Cox 1
pres.addSection({ title: "Cox pre-training" });
{
  const s = slideOf("CONTENT", "Cox pre-training");
  const y = 1.6, h = 1.2;
  box(s, "TCGA-LUAD 생존\n458명 (사망 161)", X0, y, 2.7, h, { size: 14 });
  box(s, "Cox 손실로\nCNN 사전학습", 3.9, y, 2.7, h, { filled: true, size: 14, bold: true });
  box(s, "몸통 가중치 저장\n(출력층 제외)", 7.3, y, 2.7, h, { size: 14 });
  box(s, "EGFR 학습\n고정 / 전체", 10.7, y, 2.13, h, { filled: true, size: 14, bold: true });
  [[3.2, 0.7], [6.6, 0.7], [10.0, 0.7]].forEach(([x, w]) => arrow(s, x, y + h / 2, w, 0));
  panel(s, X0, 3.15, 6.05, 3.45, "Cox method panel"); head(s, "사전학습 방법", X0 + 0.25, 3.3, 5.6);
  bullets(s, ["환자 32명 × 패치 4개를 한 묶음, 환자 평균 위험도로 Cox 부분우도 계산", "검증 C-index로 체크포인트·조기 종료, 학습 환자만 사용", "참고: UNI 특징 + Cox는 테스트 C-index 0.606 (나이+병기 0.676)"], { x: X0 + 0.25, y: 3.8, w: 5.55, h: 2.7, fontSize: 16 });
  table(s, [["사전학습 모델", "검증 C-index", "테스트 C-index"], ["DeepPATHO 스타일", "0.638", "0.677"], ["Inception v3", "0.629", "0.538"]],
    { x: 6.78, y: 3.3, w: 6.05, colW: [2.6, 1.7, 1.75], rowH: 0.5, fontSize: 14 });
  text(s, "C-index 0.5 = 무작위. 테스트 69명(사망 23명)이라 오차가 큼. 검증 C-index가 epoch마다 0.48~0.64로 흔들림.", { x: 6.78, y: 5.0, w: 6.05, h: 1.2, fontSize: 14, color: C.accent5 });
}
// 13 ---------- Cox 2
{
  const s = slideOf("CONTENT", "Cox pre-training");
  s.addChart(pres.charts.BAR, [
    { name: "처음부터 학습 (기준)", labels: ["DeepPATHO 스타일", "Inception v3"], values: [0.467, 0.410] },
    { name: "Cox → 몸통 고정", labels: ["DeepPATHO 스타일", "Inception v3"], values: [0.341, 0.515] },
    { name: "Cox → 전체 학습", labels: ["DeepPATHO 스타일", "Inception v3"], values: [0.370, 0.310] },
  ], Object.assign({}, chartBase, { x: X0, y: 1.4, w: 5.8, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: ["9CA3AF", HEX.accent3, HEX.accent1], showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", dataLabelFontSize: 11,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, showLegend: true, legendPos: "b", showTitle: true, title: "EGFR 슬라이드 AUC (split 42)", titleFontSize: 14 }));
  s.addImage({ path: R + "EGFR_hist_cox_transfer.png", x: 6.65, y: 1.35, w: 6.2, h: 6.2 * 992 / 1488, altText: "Score histograms Cox transfer vs scratch" });
  bullets(s, ["Cox 전이 4개 중 기준보다 높은 것은 Inception 몸통 고정(0.515) 하나", "점수가 좁은 구간(0.3~0.6)에 몰리고 양성이 음성 위로 올라가지 않음", "단일 split, 양성 11 슬라이드 → 이득의 증거가 없다는 뜻이지 효과가 없다는 확정은 아님"], { x: 6.65, y: 5.6, w: 6.2, h: 1.2, fontSize: 12 });
}
// 14 ---------- summary
pres.addSection({ title: "Summary" });
{
  const s = slideOf("CONTENT", "Summary");
  const cards = [
    ["1", "UNI 고정 + 작은 층: 약하지만 실재하는 신호", "AUC 0.63~0.69, PR-AUC 0.28 (기준 0.14), 라벨 섞기 0.49"],
    ["2", "신호는 활성화 변이에 집중", "classic 0.74 · activating 0.83, other-only는 0.36 (음성보다 낮음)"],
    ["3", "재현율을 높이면 정밀도가 무작위 수준으로", "재현율 0.75 → 정밀도 0.18 (기준 0.14), 상위 10%는 정밀도 0.36"],
    ["4", "Cox 생존 사전학습은 이득 증거 없음", "EGFR 전이 4개 중 3개가 기준 이하, 단일 split 파일럿"],
  ];
  cards.forEach(([num, t, d], i) => {
    const x = X0 + (i % 2) * 6.28, y = 1.5 + Math.floor(i / 2) * 2.6;
    panel(s, x, y, 6.05, 2.4, "Card " + num);
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.55, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: "Number " + num });
    s.addText(num, { x: x + 0.25, y: y + 0.25, w: 0.55, h: 0.55, align: "center", valign: "middle", fontSize: 18, bold: true, color: C.background1, margin: 0, isTextBox: true });
    text(s, t, { x: x + 1.0, y: y + 0.2, w: 4.85, h: 0.95, fontSize: 17, bold: true, color: C.accent1, valign: "middle" });
    text(s, d, { x: x + 0.3, y: y + 1.3, w: 5.5, h: 1.0, fontSize: 16, color: C.text1 });
  });
}
// 15 ---------- limitations & discussion
{
  const s = slideOf("CONTENT", "Summary");
  panel(s, X0, 1.45, 6.05, 5.15, "Limits panel"); head(s, "한계", X0 + 0.25, 1.6, 5.6, 20);
  bullets(s, ["양성 환자 60명, 테스트 양성 9~16 슬라이드 → split마다 AUC ±0.17", "5개 split의 테스트 환자가 겹쳐 p값은 부적절", "변이 종류 분류는 전문가 검토 전 (탐색적)", "임계값을 검증 양성 9명으로 정해 불안정: 목표 재현율 0.8이 테스트에서 0.55~1.0", "점수는 확률이 아님(pos_weight로 부풀려짐), 순위용"], { x: X0 + 0.25, y: 2.1, w: 5.55, h: 4.4, fontSize: 17 });
  panel(s, 6.78, 1.45, 6.05, 5.15, "Discuss panel"); head(s, "논의하고 싶은 것", 7.03, 1.6, 5.6, 20);
  bullets(s, ["재현율 우선 용도에서 목표 재현율을 어디에 둘지 (예: 0.6 / 0.7 / 0.8)", "변이 정의: activating만 양성으로 볼지, 전문가 검토 요청", "생존 사전학습을 계속할지", "다음 단계: 다른 유전자(STK11 등), UNI-2 비교"], { x: 7.03, y: 2.1, w: 5.55, h: 4.4, fontSize: 17 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
