// Trimmed lab-meeting deck (UNI + MLP, activating-only label). Minimal design: reference frame + text + images (tables/graphs are PNGs made with matplotlib).
//   NODE_PATH=<dir>/node_modules node scripts/deck_builders/build_uni_lab_meeting2.js reports/EGFR_UNI_LabMeeting_v2.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const NOTES = require("./uni_lab_meeting2_notes.js");
const R = "/home/hailey/DeepPATHO-Generalizability/reports/";
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "UNI-based EGFR mutation prediction"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR UNI Lab Meeting", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "UNI-based EGFR mutation prediction from H&E images (TCGA-LUAD)";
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
  { placeholder: { options: { name: "title", type: "title", x: 0.87, y: 0.2, w: 11.6, h: 0.8, fontSize: 34, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0 }, text: "" } } ],
  slideNumber: { x: 12.15, y: 6.95, w: 0.7, h: 0.35, fontSize: 11, color: HEX.accent5, align: "right" } });

const X0 = 0.6, CW = 12.1;
function png(path) { const b = fs.readFileSync(path); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
function img(s, file, x, y, w, h) { const d = png(file); const hh = h || w * d.h / d.w; s.addImage({ path: file, x, y, w, h: hh, altText: file.split("/").pop() }); return hh; }
function bullets(s, items, o) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 10 } }));
  s.addText(runs, Object.assign({ color: C.text1, fontSize: 20, valign: "top", margin: 0, isTextBox: true }, o));
}
let n = 0;
function slideOf(layout, section) {
  const s = pres.addSlide({ masterName: layout, sectionTitle: section });
  s.addNotes(NOTES[n].script); s.addText(NOTES[n].title, { placeholder: "title" }); n++; return s;
}
const L = "reports/lm2/".replace("reports/", R);

pres.addSection({ title: "Introduction" });
{ const s = slideOf("TITLE_SLIDE", "Introduction");
  s.addText("UNI + MLP and activating-only label experiments", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "Introduction");
  bullets(s, ["연구 질문: DeepPATHO의 접근을 ALK 외 변이(EGFR 우선)에도 쓸 수 있는가?", "논문 데이터·가중치 비공개 → 공개 TCGA-LUAD로 일반화 연구", "교수님 가이드: UNI 같은 파운데이션 모델 사용 가능", "오늘 발표:  ① UNI + MLP 실험   ② activating 변이만 양성으로 학습한 실험"], { x: X0, y: 1.7, w: CW, h: 4.6, fontSize: 24 }); }
pres.addSection({ title: "Method" });
{ const s = slideOf("CONTENT", "Method");
  bullets(s, ["TCGA-LUAD 진단 슬라이드 534장, 환자 471명, EGFR 양성 60명 (12.7%)", "패치: 20x · 5x 쌍(같은 중심) 158,629개, 슬라이드당 최대 300개", "라벨: cBioPortal 변이 기록, EGFR 변이가 하나라도 있으면 양성", "분할: 환자 단위·양성 비율 유지 — 고정 split 5개(seed 42~46: 학습 329 / 검증 71 / 테스트 71명, 테스트 양성 9명)와 5-fold CV × 20회"], { x: X0, y: 1.6, w: CW, h: 5.0, fontSize: 22 }); }
{ const s = slideOf("CONTENT", "Method");
  img(s, L + "pipeline.png", X0, 1.55, CW);
  bullets(s, ["UNI v1 (ViT-L, 303M): CLS 대신 패치 토큰 평균 → 1024-d, 임베딩은 한 번만 뽑아 캐시", "MLP: 입력 → 256 → 64 → 1 (ReLU, Dropout 0.3), 입력은 20x+5x 이어붙임(2048-d)", "환자 라벨을 그 환자의 모든 패치에 복사해 패치 단위로 학습"], { x: X0, y: 3.9, w: CW, h: 2.8, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "Method");
  bullets(s, ["학습: 입력 표준화, BCE + pos_weight, Adam lr 1e-3, weight decay 1e-4, 배치 2048", "검증 손실이 5 epoch 개선 없으면 중단, 최저 시점 사용 — 하이퍼파라미터 탐색 없음", "평가: 환자 단위 5-fold × 20회 (환자 단위 부트스트랩 95% CI), 고정 split 5개", "대조군: 환자 라벨을 섞어 같은 절차 → AUC 0.492", "임계값: 검증 데이터로만 자동 선택, 테스트에는 사용하지 않음"], { x: X0, y: 1.6, w: CW, h: 5.0, fontSize: 22 }); }
pres.addSection({ title: "Results" });
{ const s = slideOf("CONTENT", "Results");
  img(s, L + "splits.png", X0, 1.4, 7.4);
  bullets(s, ["평균 AUC: 선형 0.625, MLP 0.632", "split 43·44는 0.72 이상, split 46은 0.44~0.47", "테스트 양성이 9~16 슬라이드라 split마다 ±0.17 흔들림 → 평균으로 판단"], { x: 8.4, y: 1.7, w: 4.4, h: 4.6, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Results");
  const h = img(s, L + "cv_table.png", X0, 1.7, 7.6);
  s.addText("환자 단위 5-fold × 20회, 반복 평균. CI: 환자 단위 부트스트랩.", { x: X0, y: 1.7 + h + 0.15, w: 7.6, h: 0.4, fontSize: 13, color: C.accent5, margin: 0, isTextBox: true });
  bullets(s, ["PR-AUC 0.28 (무작위 0.14)", "라벨 섞기 대조군 AUC 0.492", "반복 점수를 평균하면 20x+5x MLP: 슬라이드 0.687, 환자 0.709", "5x와 20x는 CI가 겹쳐 우열 확정 불가"], { x: 8.7, y: 1.7, w: 4.1, h: 4.6, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Results");
  const h1 = img(s, R + "EGFR_hist_uni_splits.png", X0, 1.4, CW);
  img(s, R + "EGFR_hist_uni_cv.png", X0, 1.4 + h1 + 0.1, 4.9);
  bullets(s, ["빨강 = EGFR+, 회색 = EGFR− (밀도로 정규화)", "split 43·44: 양성이 오른쪽(0.4~0.7)으로 이동", "split 46: 양성과 음성이 거의 겹침", "CV 전체: 양성이 오른쪽으로 치우치지만 많이 겹침"], { x: 5.9, y: 1.4 + h1 + 0.2, w: 6.8, h: 2.5, fontSize: 16 }); }
{ const s = slideOf("CONTENT", "Results");
  const h1 = img(s, R + "EGFR_uni_pr_roc.png", 1.7, 1.3, 9.9);
  const h2 = img(s, L + "thr_table.png", X0, 1.3 + h1 + 0.15, 7.2);
  bullets(s, ["상위 10% 슬라이드의 정밀도 0.36 (무작위의 2.6배)", "재현율 0.75 → 슬라이드의 60%를 양성으로 불러야 하고 정밀도 0.18"], { x: 8.2, y: 1.3 + h1 + 0.2, w: 4.6, h: 1.9, fontSize: 15 }); }
pres.addSection({ title: "Activating-only" });
{ const s = slideOf("CONTENT", "Activating-only");
  const h = img(s, L + "labels_table.png", X0, 1.55, 10.2);
  bullets(s, ["동기: other-only 환자(기능이 불분명한 변이만 가진 11명)는 모델 점수가 음성보다 낮았음 (AUC 0.36)", "같은 UNI + MLP, 같은 CV × 20 — 라벨만 변경", "비교는 other-only 환자를 뺀 460명(슬라이드 522장, 양성 63장)에서 두 라벨을 같은 기준으로 평가", "변이 분류는 문헌 기준으로 직접 분류, 전문가 검토 전"], { x: X0, y: 1.55 + h + 0.35, w: CW, h: 3.2, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "Activating-only");
  img(s, L + "act_bars.png", X0, 1.4, 4.9);
  const h2 = img(s, L + "act_thr_table.png", 5.9, 1.55, 6.8);
  bullets(s, ["AUC 0.708 → 0.741, PR-AUC 0.262 → 0.305", "재현율 0.7 목표: 정밀도 0.19 → 0.21", "재현율 0.8 목표: 재현율은 비슷(0.80 / 0.78), 정밀도 0.16 → 0.19", "개선 폭은 작고 방향은 일관됨"], { x: 5.9, y: 1.55 + h2 + 0.3, w: 6.9, h: 2.8, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Activating-only");
  const h = img(s, L + "act_hist.png", 1.5, 1.35, 10.3);
  bullets(s, ["activating만 양성으로 학습하면 양성(빨강)이 0.5~0.6 쪽으로 더 몰림", "두 분포는 여전히 많이 겹침 — AUC 0.750 → 0.774"], { x: X0, y: 1.35 + h + 0.15, w: CW, h: 1.0, fontSize: 17 });
  s.addText("AUC는 20회 반복의 점수를 평균한 값 기준 (앞 슬라이드 막대는 반복별 AUC의 평균). other-only 환자를 뺀 같은 슬라이드에서 평가.", { x: X0, y: 6.45, w: CW, h: 0.35, fontSize: 12, color: C.accent5, margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "Activating-only");
  s.addText("요약", { x: X0, y: 1.45, w: 5.8, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["UNI + MLP: 약하지만 실재하는 신호 (AUC 0.63~0.69, PR-AUC 0.28)", "재현율을 높이면 정밀도가 무작위 수준으로 하락", "activating만 양성: AUC·정밀도 소폭 상승"], { x: X0, y: 1.95, w: 5.8, h: 4.6, fontSize: 18 });
  s.addText("논의", { x: 6.9, y: 1.45, w: 5.8, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["목표 재현율을 어디에 둘지 (0.6 / 0.7 / 0.8)", "activating 정의의 전문가 검토", "다른 유전자로 확장할지", "한계: 양성 60명, split마다 AUC ±0.17"], { x: 6.9, y: 1.95, w: 5.8, h: 4.6, fontSize: 18 }); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT); })();
