// Trimmed lab-meeting deck (UNI + MLP, activating-only label). Minimal design: reference frame + text + images (tables/graphs are PNGs made with matplotlib).
//   NODE_PATH=<dir>/node_modules node scripts/deck_builders/build_uni_lab_meeting2.js reports/EGFR_UNI_LabMeeting_v2.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const NOTES = require("./uni_lab_meeting_en_notes.js");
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
const L = R + "lm2_en/";

pres.addSection({ title: "Introduction" });
{ const s = slideOf("TITLE_SLIDE", "Introduction");
  s.addText("UNI + MLP and activating-only label experiments", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "Introduction");
  bullets(s, ["Question: can DeepPATHO's approach, built for ALK, be applied to other mutations (EGFR first)?", "The paper's data and weights are not public → generalization study on public TCGA-LUAD", "Professor's guidance: foundation models such as UNI may be used", "Today:  ① UNI + MLP experiment   ② training with activating variants only as positives"], { x: X0, y: 1.7, w: CW, h: 4.6, fontSize: 24 }); }
pres.addSection({ title: "Method" });
{ const s = slideOf("CONTENT", "Method");
  bullets(s, ["TCGA-LUAD diagnostic slides: 534 slides, 471 patients, 60 EGFR+ patients (12.7%)", "Patches: 20x · 5x pairs (same center), 158,629 pairs, up to 300 per slide", "Label: cBioPortal mutation records — positive if any EGFR variant", "Splits: patient-level, stratified — 5 fixed splits (seeds 42–46: 329 train / 71 val / 71 test patients, 9 positive test patients) and 5-fold CV × 20 repeats"], { x: X0, y: 1.6, w: CW, h: 5.0, fontSize: 22 }); }
{ const s = slideOf("CONTENT", "Method");
  img(s, L + "pipeline.png", X0, 1.55, CW);
  bullets(s, ["UNI v1 (ViT-L, 303M): mean of patch tokens instead of CLS → 1024-d; embeddings extracted once and cached", "Two heads trained separately: linear (input → 1) and MLP (input → 256 → 64 → 1; ReLU, Dropout 0.3); input = 20x+5x concatenated (2048-d)", "Patient label copied to all of the patient's patches (patch-level training)"], { x: X0, y: 3.9, w: CW, h: 2.8, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "Method");
  bullets(s, ["Training: input standardization, BCE + pos_weight, Adam lr 1e-3, weight decay 1e-4, batch 2048", "Stop when validation loss has not improved for 5 epochs, use the best epoch — no hyperparameter search", "Evaluation: patient-level 5-fold × 20 repeats (patient-level bootstrap 95% CI) and 5 fixed splits", "Control: shuffled patient labels, same procedure → AUC 0.492", "Thresholds: chosen automatically on validation data only, never on test data"], { x: X0, y: 1.6, w: CW, h: 5.0, fontSize: 22 }); }
pres.addSection({ title: "Results" });
{ const s = slideOf("CONTENT", "Results");
  img(s, L + "splits.png", X0, 1.4, 7.4);
  bullets(s, ["Mean AUC: linear 0.625, MLP 0.632", "Splits 43 and 44 reach ≥ 0.72; split 46 is 0.44–0.47", "Only 9–16 positive test slides per split → AUC varies by ±0.17; judge by the mean"], { x: 8.4, y: 1.7, w: 4.4, h: 4.6, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Results");
  const h = img(s, L + "cv_table.png", X0, 1.7, 7.6);
  s.addText("Patient-level 5-fold CV × 20 repeats, mean over repeats. CI: patient-level bootstrap.", { x: X0, y: 1.7 + h + 0.15, w: 7.6, h: 0.4, fontSize: 13, color: C.accent5, margin: 0, isTextBox: true });
  bullets(s, ["PR-AUC 0.28 (chance 0.14)", "Shuffled-label control AUC 0.492", "Averaging out-of-fold scores over repeats: 20x+5x MLP slide 0.687, patient 0.709", "5x vs 20x: CIs overlap, no clear winner"], { x: 8.7, y: 1.7, w: 4.1, h: 4.6, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Results");
  const h1 = img(s, R + "EGFR_hist_uni_splits.png", X0, 1.4, CW);
  img(s, R + "EGFR_hist_uni_cv.png", X0, 1.4 + h1 + 0.1, 4.9);
  bullets(s, ["Red = EGFR+, gray = EGFR− slides (density-normalized)", "Splits 43 and 44: positives shift to the right (0.4–0.7)", "Split 46: positives and negatives largely overlap", "CV overall: positives skew right but overlap heavily"], { x: 5.9, y: 1.4 + h1 + 0.2, w: 6.8, h: 2.5, fontSize: 16 }); }
{ const s = slideOf("CONTENT", "Results");
  const h1 = img(s, R + "EGFR_uni_pr_roc.png", 1.7, 1.3, 9.9);
  const h2 = img(s, L + "thr_table.png", X0, 1.3 + h1 + 0.15, 7.3);
  bullets(s, ["Top 10% of slides: precision 0.36 (2.6× chance)", "Recall 0.75 requires flagging 60% of slides; precision 0.18"], { x: 8.3, y: 1.3 + h1 + 0.2, w: 4.5, h: 1.9, fontSize: 15 }); }
pres.addSection({ title: "Activating-only" });
{ const s = slideOf("CONTENT", "Activating-only");
  const h = img(s, L + "labels_table.png", X0, 1.55, 10.2);
  bullets(s, ["Motivation: patients with only variants of unclear function (\"other-only\", 11 patients) scored lower than negatives (AUC 0.36)", "Same UNI + MLP, same CV × 20 — only the label changes", "Both labels are evaluated on the same 460 patients (522 slides, 63 positive slides) after removing other-only patients", "Variant classes were assigned from the literature by me, not yet expert-reviewed"], { x: X0, y: 1.55 + h + 0.35, w: CW, h: 3.2, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "Activating-only");
  img(s, L + "act_bars.png", X0, 1.4, 4.9);
  const h2 = img(s, L + "act_thr_table.png", 5.9, 1.55, 6.8);
  bullets(s, ["AUC 0.708 → 0.741, PR-AUC 0.262 → 0.305", "Recall ≥ 0.7 target: precision 0.19 → 0.21", "Recall ≥ 0.8 target: recall similar (0.80 / 0.78), precision 0.16 → 0.19", "Gains are small but consistent in direction"], { x: 5.9, y: 1.55 + h2 + 0.3, w: 6.9, h: 2.8, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Activating-only");
  const h = img(s, L + "act_hist.png", 1.5, 1.35, 10.3);
  bullets(s, ["Training on activating-only labels moves positives (red) toward 0.5–0.6", "Distributions still overlap heavily — AUC 0.750 → 0.774"], { x: X0, y: 1.35 + h + 0.15, w: CW, h: 1.0, fontSize: 17 });
  s.addText("AUC of out-of-fold scores averaged over 20 repeats (previous slide: mean of per-repeat AUCs). Same slides, other-only patients removed.", { x: X0, y: 6.38, w: CW, h: 0.3, fontSize: 12, color: C.accent5, margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "Activating-only");
  s.addText("Summary", { x: X0, y: 1.45, w: 5.8, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["UNI + MLP: weak but real signal (AUC 0.63–0.69, PR-AUC 0.28)", "Raising recall drops precision toward chance", "Activating-only labels: small gains in AUC and precision"], { x: X0, y: 1.95, w: 5.8, h: 4.6, fontSize: 18 });
  s.addText("Discussion", { x: 6.9, y: 1.45, w: 5.8, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["Where to set the target recall (0.6 / 0.7 / 0.8)", "Expert review of the activating-only definition", "Extend to other genes?", "Limitations: 60 positive patients; AUC varies by ±0.17 across splits"], { x: 6.9, y: 1.95, w: 5.8, h: 4.6, fontSize: 18 }); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT); })();
