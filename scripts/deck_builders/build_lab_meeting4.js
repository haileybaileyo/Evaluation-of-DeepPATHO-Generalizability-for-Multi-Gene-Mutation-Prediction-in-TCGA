// UNI v1 + ABMIL lab-meeting deck. Minimal design: reference frame + text + images (tables/graphs are PNGs made with matplotlib).
//   NODE_PATH=<dir>/node_modules node scripts/deck_builders/build_lab_meeting4.js reports/EGFR_LabMeeting_ABMIL_EN.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const NOTES = require("./lab_meeting4_notes.js");
const R = "/home/hailey/DeepPATHO-Generalizability/reports/";
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "Slide-level MIL (ABMIL) on frozen UNI embeddings"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR UNI Lab Meeting", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "UNI v1 + ABMIL, EGFR mutation prediction (TCGA-LUAD)";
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


const L = R + "lm4/";
pres.addSection({ title: "Introduction" });
{ const s = slideOf("TITLE_SLIDE", "Introduction");
  s.addText("Frozen UNI v1 embeddings + attention-based MIL (ABMIL), slide-level evaluation", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "Introduction");
  bullets(s, ["Feedback from the last meeting: weighted metrics, MIL on frozen embeddings, 20x only, slide-level evaluation only, KDE instead of binned histograms, automatic threshold", "This talk: one basic experiment that follows these instructions", "Labels: EGFR labels from Prof. Yang for TCGA-LUAD; model: gated-attention MIL (ABMIL) on UNI v1 20x embeddings", "All results are cross-validation inside TCGA — not an external validation"], { x: X0, y: 1.7, w: CW, h: 4.6, fontSize: 22 }); }
pres.addSection({ title: "Data and Method" });
{ const s = slideOf("CONTENT", "Data and Method");
  const h = img(s, L + "labels_table.png", X0, 1.6, 11.0);
  bullets(s, ["Negative: WT (no EGFR variant listed). Positive: E19del or L858R", "The file lists 20 E19del and 21 L858R patients; 18 each have tumor patches in my cache", "One slide per patient (the professor's 'proper slide' when available)", "Rare activating and unknown-function variants are not used in this analysis"], { x: X0, y: 1.6 + h + 0.4, w: CW, h: 3.0, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "Data and Method");
  img(s, L + "pipeline.png", X0, 1.5, CW);
  bullets(s, ["UNI v1 is frozen: no fine-tuning, 20x patches only (up to 300 tumor patches per slide)", "ABMIL: a gated attention layer gives each patch a weight; the weighted sum is the slide vector; a linear layer gives the slide score", "Only the slide-level label is used: no patch labels are needed", "Loss: BCE with positive weight (negatives / positives); AdamW (lr 2e-4); early stopping on validation loss"], { x: X0, y: 4.05, w: CW, h: 2.7, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Data and Method");
  bullets(s, ["Patient-level stratified 5-fold cross-validation, repeated 10 times (50 runs); a test set has ~90 patients, ~7 positive", "15% of the training patients are the validation set: early stopping and threshold selection only", "Threshold: the score that maximizes weighted F1 on the validation patients, then fixed for the test set", "Weighted = averaged with class-size weights (weighted recall = accuracy)", "Balanced = both classes averaged with equal weight (balanced recall = balanced accuracy)", "Positive class = precision / recall / F1 for E19del / L858R only"], { x: X0, y: 1.6, w: CW, h: 5.0, fontSize: 21 }); }
pres.addSection({ title: "Results" });
{ const s = slideOf("CONTENT", "Results");
  const h = img(s, L + "metrics_table.png", X0, 1.4, 8.2);
  s.addText("Mean (sd) over 50 runs; the 'all negative' column uses the 8% prevalence.", { x: X0, y: 1.4 + h + 0.1, w: 8.2, h: 0.35, fontSize: 12, color: C.accent5, margin: 0, isTextBox: true });
  bullets(s, ["AUC 0.79, PR-AUC 0.34 (chance 0.08)", "Weighted P/R/F1 are close to the all-negative values: 92% of patients are WT", "Balanced P/R/F1 0.60 / 0.58 / 0.57 vs 0.46 / 0.50 / 0.48", "Positive class: precision 0.26, recall 0.21", "sd is large (36 positives)"], { x: 9.0, y: 1.5, w: 3.9, h: 5.0, fontSize: 15 }); }
{ const s = slideOf("CONTENT", "Results");
  const h = img(s, L + "confusion_table.png", X0 + 0.4, 1.6, 10.6);
  s.addText("Average confusion matrix of one test set (~90 patients), threshold from validation.", { x: X0 + 0.4, y: 1.6 + h + 0.1, w: 10.6, h: 0.35, fontSize: 12, color: C.accent5, margin: 0, isTextBox: true });
  bullets(s, ["Only 5.1 of ~90 patients (about 5%) are called positive", "1.5 of 7.2 positives found, 5.7 missed; 3.6 false positives", "The weighted-F1 threshold is high (mean 0.83), so positives are called rarely: low recall", "Recall-oriented threshold rules are the next step"], { x: X0, y: 1.6 + h + 0.65, w: CW, h: 2.4, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "Results");
  img(s, L + "abmil_kde.png", X0, 1.4, 7.8);
  bullets(s, ["Gray = WT, dark red = E19del / L858R", "Mean score: WT 0.29, positive 0.57", "WT peaks near 0.15, positives near 0.7", "Wide overlap between 0.3 and 0.6", "Score = mean of the patient's test scores over the 10 repeats; kernel density estimate"], { x: 8.7, y: 1.6, w: 4.2, h: 4.9, fontSize: 16 }); }
pres.addSection({ title: "Summary" });
{ const s = slideOf("CONTENT", "Summary");
  s.addText("Summary", { x: X0, y: 1.45, w: 5.8, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["UNI v1 + ABMIL separates WT from E19del / L858R (AUC 0.79, PR-AUC 0.34 vs 0.08)", "Weighted metrics ≈ the all-negative baseline; balanced and positive-class metrics show the actual signal", "The weighted-F1 threshold flags ~5% of patients: positive recall 0.21", "Limits: 36 positives, TCGA only"], { x: X0, y: 1.95, w: 5.8, h: 4.6, fontSize: 18 });
  s.addText("Discussion", { x: 6.9, y: 1.45, w: 5.8, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["Which weighting is meant by 'weighted': class-size weights or equal (balanced) weights?", "Threshold rule: weighted F1 now; recall-first or other rules later?", "Next: other MIL methods and the latest foundation model with the same protocol"], { x: 6.9, y: 1.95, w: 5.8, h: 4.6, fontSize: 18 }); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT); })();
