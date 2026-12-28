// 11/26 lab meeting deck (English version of build_lab_meeting10.js): LR re-tuning (ft3 q1-q3), tuning-method questions, interpretation of Sai advice. Same template.
//   NODE_PATH=/home/hailey/deeppatho_audit/ppt/node_modules node scripts/deck_builders/build_lab_meeting10_en.js reports/EGFR_LabMeeting_1126_EN.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const ROOT = "/home/hailey/DeepPATHO-Generalizability/";
const NOTES = require("./lab_meeting10_notes_en.js");
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "EGFR Mutation Prediction: Learning-Rate Re-tuning"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR Lab Meeting 1126 EN", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "EGFR mutation prediction (TCGA-LUAD): learning-rate re-tuning";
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

["Intro", "Follow-up to 11/19", "Re-tuning", "Questions"].forEach((x) => pres.addSection({ title: x }));
// 1
{ const s = slideOf("TITLE_SLIDE", "Intro");
  s.addText("Learning-rate re-tuning results and questions on the tuning method", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon  |  2026.11.26", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
// 2
{ const s = slideOf("CONTENT", "Intro");
  table(s, [["Request at last meeting (11/19)", "This week", "Status"],
    ["balanced naming, drop ROC-AUC", "Metrics reorganized: balanced F1/recall/precision, PR-AUC (weighted and unweighted)", hl("Done")],
    ["Patch- and slide-level separately, FP/FN positions", "Both levels compared for frozen; FP/FN analysis pooled over 5 splits", hl("Done")],
    ["Re-tune fine-tuning, learning curves", "3 learning-rate settings × 20 epochs (seed 42), train/val curves", hl("Done")],
    ["Sai's advice (mini-batch)", "Meaning of \"cosine affinity with SGD style\" needs confirmation", hl("Question")]], { x: X0, y: 1.7, w: CW, colW: [3.9, 6.2, 2.0], fs: 16, rowH: 0.8 });
  note(s, "448 patients (36 positive), 5 fixed splits (seeds 42–46), FDR 5% (validation negatives only), mean ± SD. Test never used for selection.", 5.95); }
// 3 Data
{ const s = slideOf("CONTENT", "Intro");
  table(s, [["Item", "Decision", "Date"],
    ["Cohort", "TCGA-LUAD DX (FFPE) slides, one slide per patient", "10/26"],
    ["Patients", "448 = WT 412 + 36 positive (E19del 18, L858R 18)", "10/26"],
    ["Excluded", "8 rare, 15 unknown: not used for training, validation, or thresholds", "10/26"],
    ["Magnification", "20x (40x too large, 5x unnecessary)", "10/22"],
    ["Patches", "256×256, tumor patches only", "—"],
    ["Patch label", "Patient label applied to every patch", "10/30"],
    ["Splits", "5 fixed patient-level splits (seeds 42–46), 70/15/15; test ≈ 63 negative / 5 positive, validation ≈ 62 / 6", "10/8"],
    ["Labeling", "\"TCGA-only, not external validation\"", "—"]], { x: X0, y: 1.35, w: CW, colW: [2.2, 8.4, 1.5], fs: 16, rowH: 0.58 }); }
// 4 Metrics
{ const s = slideOf("CONTENT", "Intro");
  table(s, [["Item", "Decision"],
    ["Weights", "w_c = n / (K·n_c) (sklearn balanced). Test 63 : 5 → negative 0.54, positive 6.8. Training uses pos_weight = n_neg / n_pos"],
    ["balanced P/R/F1", "Micro average on the weighted confusion matrix (P = R = F1); all-negative = 0.5"],
    ["Threshold", "FDR 5% from validation negatives only (smallest t with ≤ 5% of negatives scoring ≥ t), applied unchanged to test; 1% not used"],
    ["PR-AUC", "Both weighted and unweighted (ROC-AUC dropped from talks)"],
    ["Confusion matrix", "TP / FP / FN / TN as both patient counts and weighted values"],
    ["Level", "Slide-level (MIL) and patch-level always reported separately (frozen included)"],
    ["Reporting", "Mean ± SD over 5 seeds (42–46). Negative recall and negative FPR removed from tables"]], { x: X0, y: 1.35, w: CW, colW: [2.6, 9.5], fs: 15, rowH: 0.62 });
  note(s, "Fixed 11/13, naming cleaned up 11/19 (micro → balanced).", 6.35, { fontSize: 14 }); }
// 5 Reporting and figures
{ const s = slideOf("CONTENT", "Intro");
  table(s, [["Item", "Decision", "Date"],
    ["Score-distribution figure", "Histogram + KDE + per-patient ticks + FDR 5% threshold line, for both validation and test", "11/19"],
    ["Learning curves", "Plot train/val loss (and performance) per epoch; dozens of epochs", "11/19"],
    ["Test-set rule", "Test curves may be viewed, never used for selection or reporting", "11/19"],
    ["FP/FN analysis", "How far missed positives and false alarms lie from the threshold", "11/19"],
    ["Figure rules", "Separate train/val/test and state the data source", "11/19"],
    ["Weighting document", "docs/weighting_equations.md (cross-checked with sklearn)", "10/30"]], { x: X0, y: 1.4, w: CW, colW: [2.9, 7.8, 1.4], fs: 16, rowH: 0.72 }); }
// 6 patch vs slide
{ const s = slideOf("CONTENT", "Follow-up to 11/19");
  table(s, [["Frozen UNI2-h, FDR 5%, test", "Patch-level (linear head)", "Slide-level (ABMIL)"],
    ["Threshold (validation-negative FDR 5%)", "0.779 ± 0.049", "0.842 ± 0.058"],
    [bd("balanced P = R = F1 (all-negative = 0.5)"), "0.583 ± 0.040", hl("0.643 ± 0.117")],
    ["Positive recall", "0.217 ± 0.095", "0.320 ± 0.228"],
    ["PR-AUC weighted / unweighted", "0.707 ± 0.034 / 0.218 ± 0.062", hl("0.822 ± 0.083 / 0.446 ± 0.200")],
    ["TP / FP / FN / TN (counts; patches for patch-level)", "325.6 / 954.0 / 1174.4 / 17840.0", "1.6 / 2.2 / 3.4 / 60.8"],
    ["TP / FP / FN / TN (weighted)", "2210.4 / 515.0 / 7936.6 / 9632.0", "10.88 / 1.19 / 23.12 / 32.81"]], { x: X0, y: 1.35, w: CW, colW: [4.6, 3.75, 3.75], fs: 14, rowH: 0.6 });
  note(s, "Mean ± SD over 5 seeds. Patch-level: each patch scored against its patient's label; slide-level: a patient's patches pooled by ABMIL into one score.", 5.65, { h: 0.5, fontSize: 13 });
  bullets(s, ["FN/FP (slide-level, pooled over 5 seeds): of 25 positives TP 8 / FN 17; of 315 negatives FP 11. 12 of the 17 missed positives score above the median negative (many are missed because the threshold is high; inference)"], { x: X0, y: 6.1, w: CW, h: 0.7, fontSize: 14 }); }
// 7 histogram
{ const s = slideOf("CONTENT", "Follow-up to 11/19");
  pic(s, "lm9/kde_hist_frozen_en.png", X0, 1.3, 12.1, 4.236);
  bullets(s, ["Bars = histogram, line = KDE, ticks = individual patients (grey negative, maroon positive), dashed line = FDR 5% threshold from validation negatives", "Top row validation, bottom row test (seeds 42–46); threshold set on validation, applied unchanged to test", "Only 5–6 positives per seed, so KDE shape is unstable; read it together with the ticks"], { x: X0, y: 5.65, w: CW, h: 1.2, fontSize: 14 }); }
// 8 tuning method
{ const s = slideOf("CONTENT", "Re-tuning");
  table(s, [["Step", "What to do", "Why"],
    ["① Candidate range", "LR range test: raise the lr exponentially while watching train loss; take the range from where loss starts to fall to just before its minimum", "Too small: no movement; too large: divergence. Only a candidate range (cumulative training is mixed in)"],
    ["② Compare candidates", "Train a few log-spaced values (about 3× apart) under identical conditions; compare on validation only", "lr matters by order of magnitude; change one thing at a time"],
    ["③ Schedule", "Warmup (start slowly) + cosine decay", "Reduces early instability, smooths the end of training; common in ViT fine-tuning"],
    ["④ Length and curves", "Dozens of epochs; judge from train/val curves", "train flat = lr too small, spiky = too large, train↓ val↑ = suspect overfitting"],
    ["⑤ Extra settings", "Small lr for the backbone, large for the head; consider layer-wise lr decay (LLRD)", "Disturbs pretrained features less (ours: head 1e-3, backbone 3e-6 to 1e-5)"],
    ["⑥ Selection rule", "Select on validation only; test curves for viewing", "Selecting on test inflates performance"]], { x: X0, y: 1.3, w: CW, colW: [2.1, 5.5, 4.5], fs: 12, rowH: 0.7 });
  s.addText("→ Is this procedure, and the search range and number of runs, appropriate?", { x: X0, y: 6.3, w: CW, h: 0.45, fontSize: 18, bold: true, color: C.accent1, margin: 0, isTextBox: true }); }
// 9 LR range test
{ const s = slideOf("CONTENT", "Re-tuning");
  pic(s, "lm10/lr_range_test_en.png", X0, 1.5, 7.0, 4.0);
  bullets(s, ["Learning rate = how far the weights move per update (1e-8 = 0.00000001)", "LR range test: raise lr from 1e-8 to 1e-4 while watching train loss (seed 42, 300 steps, up to 64 patches per patient)", "Loss starts to fall around 2e-6 and is lowest between 1e-5 and 3e-5 (noisy, so the exact position is approximate)", "Earlier lrs (3e-8 to 1e-6) were below where loss starts to fall", "Cumulative training is mixed in: use as a candidate range, not an optimum"], { x: 7.9, y: 1.5, w: 5.0, h: 4.8, fontSize: 15 }); }
// 10 design + results
{ const s = slideOf("CONTENT", "Re-tuning");
  table(s, [["", "q1", "q2", "q3"],
    ["Learning rate", "3e-6", "3e-6", "1e-5"],
    ["Schedule", "constant", "5% warmup + cosine", "5% warmup + cosine"],
    ["train loss", "0.857 → 0.076", "1.09 → 0.062", "0.939 → 0.038"],
    ["val loss", "1.50 → 6.76", hl("1.34 → 5.41"), "1.78 → 7.05"],
    ["val patient AUC", "0.823 → 0.618", hl("0.809 → 0.710"), "0.715 → 0.589"]], { x: X0, y: 1.5, w: CW, colW: [2.6, 3.0, 3.3, 3.2], fs: 17, rowH: 0.65 });
  note(s, "Common: full UNI2-h fine-tune, seed 42, 20 epochs (1 epoch = 32 fresh patches per patient), AdamW, batch 64, last checkpoint. Values are epoch 1 → 20.", 5.55, { h: 0.55 });
  note(s, "q1→q2 changes only the schedule, q2→q3 only the lr. Test curves viewed only. These are curve-only runs, so threshold-based metrics (balanced F1 etc.) will be reported over 5 splits once the setting is final.", 6.2, { h: 0.55 }); }
// 11 curves
{ const s = slideOf("CONTENT", "Re-tuning");
  pic(s, "lm10/learning_curves_en.png", X0, 1.35, 12.1, 3.35);
  bullets(s, ["In all three runs train loss keeps falling, while val loss is lowest at epoch 1 (first measurement) and then rises", "Cosine (q2) rises less than constant (q1): 5.4 vs 6.8; single seed, so no claim of an effect", "Including earlier runs, the rise does not disappear for lr from 3e-8 to 1e-5 (AdamW, seed 42 only)"], { x: X0, y: 4.9, w: CW, h: 1.9, fontSize: 17 }); }
// 12 interpretation
{ const s = slideOf("CONTENT", "Re-tuning");
  table(s, [["Possible causes of the val-loss rise (inference)", "How to check"],
    ["① Optimization (learning rate, optimizer)", "SGD + momentum, evaluate every 0.25 epoch"],
    ["② Weak labels (patient label copied to all patches) → memorizing patients", "Batches with guaranteed positives, patch cleaning"],
    ["③ Validation patch loss is a poor selection criterion", "Monitor patient-level metrics (patient AUC, PR-AUC)"]], { x: X0, y: 1.5, w: CW, colW: [6.9, 5.2], fs: 16, rowH: 0.8 });
  bullets(s, ["Next experiments, one change at a time: ① evaluate every 0.25 epoch → ② positive-guaranteed batches → ③ SGD + momentum (after an SGD LR range test)"], { x: X0, y: 5.0, w: CW, h: 1.2, fontSize: 18 }); }
// 13 questions
{ const s = slideOf("CONTENT", "Questions");
  card(s, X0, 1.35, 12.1, 1.6, "Question 1. Tuning method", ["Range test → log-spaced comparison (about 3×, validation only) → warmup + cosine → read curves over dozens of epochs. Is this procedure, and the number of runs, appropriate?"], { fs: 15, tfs: 19 });
  card(s, X0, 3.1, 12.1, 1.6, "Question 2. Checkpoint selection criterion", ["Validation patch loss keeps rising, and patient AUC is unstable with only 6 validation positives. What should we select on?"], { fs: 15, tfs: 19 });
  card(s, X0, 4.85, 12.1, 1.9, "Question 3. Interpreting Sai's advice", ["Original: \"Do cosine affinity with SGD style of learning.\"", "I read it as A (cosine annealing + SGD-style training) and have applied only the cosine decay. Is this reading right? (Other readings: cosine-similarity classifier, patch-affinity structure)"], { fs: 15, tfs: 19 }); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT, "slides:", n, "notes:", NOTES.length); })();
