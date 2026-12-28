// 11/05 lab meeting deck (Korean): class weighting, FPR thresholds, UNI2-h and Inception v3 fine-tuning. Same template as build_lab_meeting5.js.
// Figures: PYTHONPATH=src python scripts/make_lm6_deck_figures.py (reports/lm6/deck/).
//   NODE_PATH=<dir>/node_modules node scripts/deck_builders/build_lab_meeting6.js reports/EGFR_LabMeeting_1105_KO.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const NOTES = require("./lab_meeting6_notes.js");
const R = "/home/hailey/DeepPATHO-Generalizability/reports/lm6/deck/";
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "EGFR 변이 예측: 가중치, FPR 임계값, 파인튜닝"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR Lab Meeting 1105", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "EGFR 변이 예측 (TCGA-LUAD): 10/30 피드백 반영";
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
  { placeholder: { options: { name: "title", type: "title", x: 0.87, y: 0.2, w: 11.6, h: 0.8, fontSize: 32, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0 }, text: "" } } ],
  slideNumber: { x: 12.15, y: 6.95, w: 0.7, h: 0.35, fontSize: 11, color: HEX.accent5, align: "right" } });

const X0 = 0.6, CW = 12.1;
function png(path) { const b = fs.readFileSync(path); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
function img(s, file, x, y, w, h) { const d = png(R + file); const hh = h || w * d.h / d.w; s.addImage({ path: R + file, x, y, w, h: hh, altText: file }); return hh; }
function bullets(s, items, o) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 10 } }));
  s.addText(runs, Object.assign({ color: C.text1, fontSize: 20, valign: "top", margin: 0, isTextBox: true }, o));
}
function note(s, text, y) { s.addText(text, { x: X0, y, w: CW, h: 0.35, fontSize: 12, color: C.accent5, margin: 0, isTextBox: true }); }
let n = 0;
function slideOf(layout, section) {
  const s = pres.addSlide({ masterName: layout, sectionTitle: section });
  s.addNotes(NOTES[n].script); s.addText(NOTES[n].title, { placeholder: "title" }); n++; return s;
}
const BASE = "기준선: UNI2-h frozen + ABMIL, AUC 0.777, PR-AUC 0.446";

pres.addSection({ title: "서론" });
{ const s = slideOf("TITLE_SLIDE", "서론");
  s.addText("클래스 가중치, 검증 데이터 FPR 5%·1% 임계값, UNI2-h·Inception v3 파인튜닝", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon  |  2026.11.05", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "서론");
  const h = img(s, "status_table.png", X0, 1.55, CW);
  bullets(s, ["한 줄 결론: 모델을 바꿔도 성능이 비슷했고, 병목은 양성 환자 36명이라는 데이터 규모일 가능성이 큼 (추정)"], { x: X0, y: 1.55 + h + 0.45, w: CW, h: 1.2, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "서론");
  bullets(s, ["라벨: 양정욱 교수님 라벨, 음성 WT vs 양성 E19del / L858R", "환자 448명: 음성 412명, 양성 36명 (8%)", "환자 단위 층화 분할 70/15/15, seed 42~46의 5개 고정 분할을 모든 실험이 공유"], { x: X0, y: 1.55, w: CW, h: 2.4, fontSize: 21 });
  img(s, "setup_table.png", X0 + 0.9, 4.15, 10.3); }

pres.addSection({ title: "가중치와 임계값" });
{ const s = slideOf("CONTENT", "가중치와 임계값");
  bullets(s, ["양성이 8%뿐이라 그대로 학습·평가하면 다수인 음성이 모든 점수를 지배", "가중치  w_c = n / (2 × n_c): 클래스마다 총 무게를 같게 만듦", "양성 1명 = 음성 12.6명 (테스트 63 / 5 기준)", "라이브러리: scikit-learn  compute_class_weight, compute_sample_weight"], { x: X0, y: 1.5, w: CW, h: 2.9, fontSize: 20 });
  img(s, "weights_table.png", X0, 4.55, CW); }
{ const s = slideOf("CONTENT", "가중치와 임계값");
  const h = img(s, "allneg_table.png", X0, 1.6, CW);
  bullets(s, ["'전부 음성'이라고 답하면 정확도 92.6%이지만 양성은 한 명도 못 찾음", "가중치 없이 클래스 크기 비율로 평균하면 0.86 / 0.93 / 0.89로 좋아 보임", "균형 가중치에서는 재현율 0.5 = 찍는 수준이 기준선"], { x: X0, y: 1.6 + h + 0.45, w: CW, h: 2.6, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "가중치와 임계값");
  img(s, "applied_table.png", X0, 1.5, CW); }
{ const s = slideOf("CONTENT", "가중치와 임계값");
  const h = img(s, "abc_table.png", X0, 1.55, CW);
  bullets(s, ["기존: sklearn weighted 평균 (sample_weight 없음) → 음성 클래스가 점수를 지배", "균형: sample_weight='balanced' → 양성 1명을 음성 12.6명으로 계산", "기존 방식에서는 '아무도 못 찾는 후보'(0.891)가 양성 3명을 찾는 후보(0.857)보다 높음"], { x: X0, y: 1.55 + h + 0.4, w: CW, h: 2.5, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "가중치와 임계값");
  const h = img(s, "effect_table.png", X0, 1.55, CW);
  bullets(s, ["재현율 0.16~0.32 → 0.60~0.68, 대신 오경보 FP가 음성 63명 중 12~28명으로 증가", "검증 양성이 6명뿐이라 임계값 자체가 불안정"], { x: X0, y: 1.55 + h + 0.4, w: CW, h: 1.8, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "가중치와 임계값");
  const h = img(s, "fpr_definition.png", X0 + 0.5, 1.45, 11.1);
  bullets(s, ["교수님 설명(음성 샘플만 사용, 전체 음성 중 오경보 비율)은 FPR에 해당해서 FPR로 구현", "표준 FDR도 따로 계산해 비교함. 이 해석이 맞는지 확인 부탁드립니다"], { x: X0, y: 1.45 + h + 0.2, w: CW, h: 1.4, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "가중치와 임계값");
  img(s, "fpr_curve.png", X0, 1.5, 7.4);
  bullets(s, ["UNI v1 + ABMIL, 검증 음성 약 62명, 분할 5개", "임계값을 올리면 오경보 비율이 감소", "5% 또는 1% 아래로 내려오는 가장 낮은 임계값을 선택", "1%는 62명 중 0.6명: 오경보가 1명만 있어도 초과"], { x: 8.3, y: 1.7, w: 4.6, h: 4.8, fontSize: 17 }); }
{ const s = slideOf("CONTENT", "가중치와 임계값");
  const h = img(s, "fpr_rules_table.png", X0, 1.5, CW);
  bullets(s, ["FPR 5%: 재현율 0.24~0.32, 오경보 2~5명 (사용 가능)", "FPR 1%: 재현율 0~0.08 (사실상 불가)", "표준 FDR 5%: 검증 양성 6명뿐이라 오경보 0명을 요구하는 조건이 되어 거의 양성을 못 찾음"], { x: X0, y: 1.5 + h + 0.35, w: CW, h: 1.9, fontSize: 18 }); }

pres.addSection({ title: "실험 구성" });
{ const s = slideOf("CONTENT", "실험 구성");
  const h = img(s, "compare_table.png", X0, 1.6, CW);
  bullets(s, ["같은 환자 448명, 같은 5개 분할, 같은 가중치·임계값 규칙으로 평가", "가장 큰 차이: 학습 샘플이 환자인가, 패치인가 (패치 라벨은 환자 라벨을 복사)"], { x: X0, y: 1.6 + h + 0.4, w: CW, h: 1.6, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "실험 구성");
  const h = img(s, "diagram_frozen.png", X0, 1.5, CW);
  bullets(s, ["파운데이션 모델은 고정, 학습되는 것은 ABMIL(gated attention)뿐", "ABMIL: Ilse 2018의 gated attention 수식을 PyTorch로 구현", "손실은 환자 라벨 하나로 계산"], { x: X0, y: 1.5 + h + 0.3, w: CW, h: 1.8, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "실험 구성");
  const w = 10.6; img(s, "diagram_uni2ft.png", (13.333 - w) / 2, 1.5, w); }
{ const s = slideOf("CONTENT", "실험 구성");
  bullets(s, ["파인튜닝 + ABMIL: AUC 0.788 ± 0.04, PR-AUC 0.444", "사전학습 그대로(frozen) 대비 차이는 분할 간 표준편차보다 작음 → 파인튜닝의 이득은 확인되지 않음", "설정은 한 가지만 시도: 학습률 1e-5, 마지막 2블록, 2 epoch"], { x: X0, y: 1.55, w: CW, h: 2.6, fontSize: 21 });
  img(s, "uni2_compare.png", X0, 4.35, CW);
  note(s, "임계값: 검증 균형 가중 F1 최대, 정밀도·재현율·F1은 균형 가중, 5개 분할 평균.  " + BASE, 6.4); }
{ const s = slideOf("CONTENT", "실험 구성");
  img(s, "curve_uni2ft.png", X0, 1.6, 6.3);
  bullets(s, ["학습 손실: 약 0.4 → 0.14", "검증 손실: 2.3~4.1 → 3.7~5.8 (상승)", "5개 분할 모두 1 epoch에서 검증 손실이 최소", "양성 환자의 모든 패치를 양성으로 가정해서 생긴 라벨 노이즈 때문으로 추정"], { x: 7.3, y: 1.7, w: 5.6, h: 4.8, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "실험 구성");
  img(s, "diagram_inception.png", X0, 1.55, CW); }
{ const s = slideOf("CONTENT", "실험 구성");
  img(s, "curve_inception.png", X0, 1.55, 6.9);
  bullets(s, ["AUC 0.662 ± 0.11, PR-AUC 0.254 (가장 낮음)", "분할 3개는 AUC 0.56~0.66", "검증 손실이 1 epoch 이후 상승 → 9~11 epoch에서 조기 종료", "ALK 논문의 파인튜닝 절차를 그대로 재현한 것은 아님, 한 가지 설정만 시도"], { x: 7.8, y: 1.65, w: 5.1, h: 4.4, fontSize: 17 });
  note(s, BASE, 6.4); }

pres.addSection({ title: "결과" });
{ const s = slideOf("CONTENT", "결과");
  const h = img(s, "main_table.png", X0, 1.55, CW);
  note(s, "임계값: 검증 균형 가중 F1 최대. 정밀도·재현율·F1은 균형 가중, 5개 분할 평균. 분할 간 표준편차보다 작은 차이는 구분할 수 없음.", 1.55 + h + 0.15);
  bullets(s, ["UNI v1, UNI2-h frozen, UNI2-h 파인튜닝: AUC 0.77~0.79로 서로 구분되지 않음", "Inception v3: AUC 0.66으로 낮음"], { x: X0, y: 1.55 + h + 0.7, w: CW, h: 1.6, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "결과");
  img(s, "auc_dots.png", X0, 1.5, 7.9);
  bullets(s, ["테스트 양성이 분할당 5명이라 같은 모델도 AUC가 0.54~0.89로 변동", "UNI 계열 세 모델 사이의 순위는 의미 없음", "Inception만 낮은 쪽"], { x: 8.8, y: 1.7, w: 4.1, h: 4.6, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "결과");
  const h = img(s, "confusion_main.png", X0 + 0.3, 1.45, 11.5);
  note(s, "테스트 5 양성 / 63 음성, 5개 분할 평균 인원 수.", 1.45 + h + 0.1); }

pres.addSection({ title: "요약" });
{ const s = slideOf("CONTENT", "요약");
  bullets(s, ["UNI v1 → UNI2-h로 바꾸거나 파인튜닝해도 AUC는 0.77~0.79로 비슷함 (표준편차 0.04~0.14)", "패치 단위 파인튜닝(UNI2-h, Inception v3)은 검증 손실이 올라가는 과적합을 보임", "임계값을 균형 가중 F1로 정하면 재현율이 0.16~0.32 → 0.60~0.68로 오르지만 오경보도 늘어남", "FPR 5%는 사용 가능, 1%와 표준 FDR은 검증 양성 6명 규모에서 불안정", "한계: 양성 36명, 파인튜닝은 한 가지 설정만 시도"], { x: X0, y: 1.6, w: CW, h: 5.0, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "요약");
  s.addText("질문", { x: X0, y: 1.45, w: 6.3, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["FPR을 FP / 전체 음성으로 정의한 것이 맞습니까?", "임계값 선택까지 균형 가중을 적용하는 것이 맞습니까? 오경보 12~28명을 감수하고 재현율 0.6~0.7을 택해도 됩니까?", "말씀하신 FDR correction은 임계값 제어와 같은 뜻입니까?", "양성 36명 한계를 외부 데이터 등으로 보완해야 합니까?"], { x: X0, y: 1.95, w: 6.5, h: 4.7, fontSize: 18 });
  s.addText("다음 단계", { x: 7.5, y: 1.45, w: 5.4, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["파인튜닝 변형: 학습률, 학습 블록 수, 증강", "Inception v3를 ALK 논문의 파인튜닝 절차에 맞춰 확인"], { x: 7.5, y: 1.95, w: 5.4, h: 4.7, fontSize: 18 }); }

pres.addSection({ title: "부록" });
{ const s = slideOf("CONTENT", "부록");
  const h = img(s, "per_split_table.png", X0, 1.6, CW);
  note(s, "각 칸: 테스트 AUC / 균형 가중 F1 규칙에서의 재현율. 양성이 분할당 5명이라 재현율은 0.2 단위로 변함.", 1.6 + h + 0.15); }
{ const s = slideOf("CONTENT", "부록");
  const h = img(s, "all_rules_table.png", X0, 1.6, CW);
  note(s, "각 칸: 재현율 / 오경보 FP (5개 분할 평균). FPR 1%와 표준 FDR은 검증에서 오경보 0명인 지점으로 모여 결과가 같음.", 1.6 + h + 0.15); }
{ const s = slideOf("CONTENT", "부록");
  bullets(s, ["클래스 가중치: w_c = n / (K · n_c), K = 2  (음성 0.54, 양성 6.8)", "학습 손실: L = −(1/N) Σ w(y_i) [ y_i log p_i + (1−y_i) log(1−p_i) ], 코드는 BCEWithLogits(pos_weight = n_neg / n_pos)로 같은 손실에 상수 w_neg를 곱한 형태 (수치로 확인)", "가중 혼동행렬: TP_w = w_pos·TP, FN_w = w_pos·FN, TN_w = w_neg·TN, FP_w = w_neg·FP", "균형 가중 재현율 = (TPR + TNR) / 2 = balanced accuracy", "FPR = FP / (FP + TN), 표준 FDR = FP / (FP + TP)"], { x: X0, y: 1.55, w: CW, h: 5.0, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "부록");
  bullets(s, ["모든 CNN 실험이 같은 패치 캐시 사용: 환자당 최대 300개, 총 133,045개", "슬라이드 534장 중 522장이 정확히 300개, 나머지 12장은 89~211개", "300개 초과 시 무작위로 중복 없이 300개 추출 (분할과 무관, 시드 고정)"], { x: X0, y: 1.6, w: CW, h: 4.5, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "부록");
  img(s, "uni2ft_settings.png", X0, 1.5, CW); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT, "slides:", n); })();
