// Trimmed lab-meeting deck (UNI + MLP, activating-only label). Minimal design: reference frame + text + images (tables/graphs are PNGs made with matplotlib).
//   NODE_PATH=<dir>/node_modules node scripts/deck_builders/build_uni_lab_meeting2.js reports/EGFR_UNI_LabMeeting_v2.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const NOTES = require("./lab_meeting3_notes.js");
const R = "/home/hailey/DeepPATHO-Generalizability/reports/";
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "EGFR mutation prediction with professor-provided labels"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR UNI Lab Meeting", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "EGFR mutation prediction with professor-provided labels (TCGA-LUAD)";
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
const L = R + "lm3/";

pres.addSection({ title: "Introduction" });
{ const s = slideOf("TITLE_SLIDE", "Introduction");
  s.addText("Slide-level MIL on frozen UNI embeddings: WT vs E19del / L858R and rare activating mutations", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "Introduction");
  bullets(s, ["Last week's feedback: weighted metrics, MIL on frozen embeddings, 20x only, slide-level evaluation only, KDE instead of histograms", "New this week: EGFR labels from Prof. Yang for TCGA-LUAD (E19del / L858R / rare activating / unknown)", "Question: does a model trained on WT vs E19del/L858R recognize rare activating mutations it never saw?", "Setting: frozen UNI features (20x), slide-level MIL, TCGA only — not an external validation"], { x: X0, y: 1.7, w: CW, h: 4.6, fontSize: 22 }); }
pres.addSection({ title: "Labels and Method" });
{ const s = slideOf("CONTENT", "Labels and Method");
  const h = img(s, L + "labels_table.png", X0, 1.55, 11.2);
  bullets(s, ["The file lists raw EGFR variant strings (65 patients); the groups are assigned by my rule", "E19del 20 and L858R 21 match the professor's tally exactly; rare 9 (tally 10) and unknown 15 (tally 13) need confirmation", "Only 36 positive patients have tumor patches in my cache (prevalence 8%) — the previous label (any variant) had 60 positives"], { x: X0, y: 1.55 + h + 0.35, w: CW, h: 2.6, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "Labels and Method");
  bullets(s, ["Binary task: WT (412) vs E19del / L858R (36); one slide per patient (the professor's 'proper slide' when available)", "Rare activating (8) and unknown (15): never used for training, validation, or threshold — only scored", "Patient-level splits: 5 fixed splits (seeds 42–46) and stratified 5-fold CV × 10 repeats (15% of training for validation)", "Threshold: maximize weighted F1 on the validation patients, fixed before looking at the test set", "TCGA only: no external cohort, rare mutations are held out within TCGA"], { x: X0, y: 1.6, w: CW, h: 5.0, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "Labels and Method");
  img(s, L + "pipeline.png", X0, 1.55, CW);
  bullets(s, ["Frozen UNI v1, 20x patch embeddings (1024-d), up to 300 tumor patches per slide", "Four aggregators: mean-pool + logistic regression, max-pool + logistic regression, patch-level MLP (slide score = mean patch probability), gated-attention MIL (ABMIL)", "Logistic regression: standardized, class-balanced, C chosen by inner 3-fold CV; MLP and ABMIL: BCE with positive weight, early stopping on validation loss"], { x: X0, y: 3.95, w: CW, h: 2.8, fontSize: 19 }); }
pres.addSection({ title: "Results" });
{ const s = slideOf("CONTENT", "Results");
  const hh = img(s, L + "cv_auc.png", X0, 1.4, 8.0);
  s.addText("Error bars: sd over 50 runs (5-fold CV × 10 repeats); dashed line = chance.", { x: X0, y: 1.4 + hh + 0.1, w: 8.0, h: 0.35, fontSize: 12, color: C.accent5, margin: 0, isTextBox: true });
  bullets(s, ["AUC 0.80 (mean-pool LR), 0.80 (patch MLP), 0.79 (ABMIL), 0.71 (max-pool LR)", "PR-AUC 0.22–0.36 vs chance 0.08", "sd over 50 runs ≈ 0.10: the three best methods cannot be separated", "Not comparable to last week's AUC (0.69): 36 vs 60 positives, different label"], { x: 8.8, y: 1.6, w: 4.1, h: 4.9, fontSize: 16 }); }
{ const s = slideOf("CONTENT", "Results");
  const h = img(s, L + "splits_table.png", X0, 1.7, 9.2);
  s.addText("Slide AUC on the 5 fixed splits (test set: 68 patients, 5 positives).", { x: X0, y: 1.7 + h + 0.12, w: 9.2, h: 0.35, fontSize: 13, color: C.accent5, margin: 0, isTextBox: true });
  bullets(s, ["Only 5 positive test patients per split → the same method ranges from 0.50 to 0.89", "Seed 44 is the hardest split for all four methods (0.50–0.67)", "Conclusions are drawn from the cross-validation, not from single splits"], { x: X0, y: 4.35, w: CW, h: 2.3, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "Results");
  img(s, R + "EGFR_prof_kde.png", X0, 1.35, 8.0);
  bullets(s, ["Gray = WT, dark red = E19del/L858R, blue = rare activating, gold = unknown", "Rare shifts toward E19del/L858R (mean-pool, patch MLP, ABMIL)", "Unknown sits with WT", "Only 8 rare patients; default KDE bandwidth, same for all methods"], { x: 8.8, y: 1.6, w: 4.1, h: 4.9, fontSize: 16 }); }
{ const s = slideOf("CONTENT", "Results");
  img(s, L + "group_scores.png", X0, 1.4, 6.2);
  const h2 = img(s, L + "rare_table.png", 7.0, 1.6, 5.8);
  bullets(s, ["Rare vs WT AUC 0.74–0.83 (max-pool: 0.58)", "Rare scores lie between WT and E19del/L858R; unknown scores like WT", "Sensitivity is only 0.03–0.15 at the validation threshold, which flags ~5% of patients"], { x: 7.0, y: 1.6 + h2 + 0.3, w: 5.8, h: 3.0, fontSize: 16 }); }
{ const s = slideOf("CONTENT", "Results");
  const h = img(s, L + "metrics_table.png", X0, 1.5, CW);
  bullets(s, ["Weighted F1 0.88–0.89 equals the 'predict all negative' baseline (0.88): 92% of patients are WT", "Positive class (patch MLP): precision 0.31, recall 0.23 vs precision 0.08 for random calls", "Balanced accuracy 0.60 (patch MLP) vs 0.50 for the baseline", "The weighted-F1 threshold flags only ~5% of patients → low recall"], { x: X0, y: 1.5 + h + 0.3, w: CW, h: 3.0, fontSize: 18 }); }
pres.addSection({ title: "Summary" });
{ const s = slideOf("CONTENT", "Summary");
  s.addText("Summary", { x: X0, y: 1.45, w: 5.8, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["WT vs E19del/L858R is separable from UNI features (AUC ≈ 0.80, PR-AUC ≈ 0.36 vs 0.08)", "Rare activating mutations score between WT and E19del/L858R (AUC vs WT 0.74–0.83); unknown-function variants score like WT", "Weighted metrics ≈ trivial baseline → report positive-class and balanced metrics too", "Limits: 36 positives, 8 rare, TCGA only"], { x: X0, y: 1.95, w: 5.8, h: 4.6, fontSize: 17 });
  s.addText("Discussion", { x: 6.9, y: 1.45, w: 5.8, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["Confirm group assignment (compound variants, TCGA-71-8520, rare 9 vs 10, unknown 15 vs 13)", "Weighted vs balanced metrics; threshold rule (FDR?)", "Next: TransMIL / CAMIL, a second foundation model, AI-Hub EGFR check"], { x: 6.9, y: 1.95, w: 5.8, h: 4.6, fontSize: 17 }); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT); })();
