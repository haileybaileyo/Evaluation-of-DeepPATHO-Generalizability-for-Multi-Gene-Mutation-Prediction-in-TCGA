// 11/05 lab meeting deck (English): class weighting, FPR thresholds, UNI2-h and Inception v3 fine-tuning. Same template as build_lab_meeting5.js.
// Figures: PYTHONPATH=src python scripts/make_lm6_deck_figures.py (reports/lm6/deck/).
//   NODE_PATH=<dir>/node_modules node scripts/deck_builders/build_lab_meeting6_en.js reports/EGFR_LabMeeting_1105_EN.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const NOTES = require("./lab_meeting6_notes_en.js");
const R = "/home/hailey/DeepPATHO-Generalizability/reports/lm6/deck_en/";
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "EGFR Mutation Prediction: Weighting, FPR Thresholds and Fine-tuning"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR Lab Meeting 1105 EN", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "EGFR mutation prediction (TCGA-LUAD): response to 10/30 feedback";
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
const BASE = "Baseline: UNI2-h frozen + ABMIL, AUC 0.777, PR-AUC 0.446";

pres.addSection({ title: "Introduction" });
{ const s = slideOf("TITLE_SLIDE", "Introduction");
  s.addText("Class weighting, FPR 5% / 1% thresholds on validation data, and UNI2-h / Inception v3 fine-tuning", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon  |  Nov 5, 2026", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "Introduction");
  const h = img(s, "status_table.png", X0, 1.55, CW);
  bullets(s, ["In one line: changing the model gave similar performance; the bottleneck is probably the data size, only 36 positive patients (inference)"], { x: X0, y: 1.55 + h + 0.45, w: CW, h: 1.2, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "Introduction");
  bullets(s, ["Labels from Prof. Yang: negative WT vs positive E19del / L858R", "448 patients: 412 negative, 36 positive (8%)", "Patient-level stratified 70/15/15 splits; the 5 fixed splits (seeds 42–46) are shared by all experiments"], { x: X0, y: 1.55, w: CW, h: 2.4, fontSize: 21 });
  img(s, "setup_table.png", X0 + 0.9, 4.15, 10.3); }

pres.addSection({ title: "Weighting and Thresholds" });
{ const s = slideOf("CONTENT", "Weighting and Thresholds");
  bullets(s, ["With only 8% positives, training and evaluating as is lets the majority negatives dominate every score", "Weight  w_c = n / (2 × n_c): gives each class the same total weight", "1 positive = 12.6 negatives (test set 63 / 5)", "Library: scikit-learn  compute_class_weight, compute_sample_weight"], { x: X0, y: 1.5, w: CW, h: 2.9, fontSize: 20 });
  img(s, "weights_table.png", X0, 4.55, CW); }
{ const s = slideOf("CONTENT", "Weighting and Thresholds");
  const h = img(s, "allneg_table.png", X0, 1.6, CW);
  bullets(s, ["Saying 'all negative' gives 92.6% accuracy but finds no positive at all", "Without weights (averaged by class size) it looks good: 0.86 / 0.93 / 0.89", "With balanced weights, recall 0.5 = chance level is the baseline"], { x: X0, y: 1.6 + h + 0.45, w: CW, h: 2.6, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "Weighting and Thresholds");
  img(s, "applied_table.png", X0, 1.5, CW); }
{ const s = slideOf("CONTENT", "Weighting and Thresholds");
  const h = img(s, "abc_table.png", X0, 1.55, CW);
  bullets(s, ["Old: sklearn weighted average (no sample_weight) → the negative class dominates the score", "Balanced: sample_weight='balanced' → 1 positive counts as 12.6 negatives", "Under the old rule the candidate that finds nobody (0.891) beats the one that finds 3 positives (0.857)"], { x: X0, y: 1.55 + h + 0.4, w: CW, h: 2.5, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "Weighting and Thresholds");
  const h = img(s, "effect_table.png", X0, 1.55, CW);
  bullets(s, ["Recall 0.16–0.32 → 0.60–0.68, but false positives rise to 12–28 of 63 negatives", "Validation has only 6 positives, so the threshold itself is unstable"], { x: X0, y: 1.55 + h + 0.4, w: CW, h: 1.8, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "Weighting and Thresholds");
  const h = img(s, "fpr_definition.png", X0 + 0.5, 1.45, 11.1);
  bullets(s, ["Your description (negatives only, false-alarm share of all negatives) matches the FPR, so I implemented the FPR", "I also computed the standard FDR for comparison. Please confirm that this reading is right"], { x: X0, y: 1.45 + h + 0.2, w: CW, h: 1.4, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "Weighting and Thresholds");
  img(s, "fpr_curve.png", X0, 1.5, 7.4);
  bullets(s, ["UNI v1 + ABMIL, about 62 validation negatives, 5 splits", "A higher threshold lowers the false-alarm rate", "Choose the lowest threshold where the curve falls below 5% or 1%", "1% of 62 is 0.6 patients: a single false alarm already exceeds it"], { x: 8.3, y: 1.7, w: 4.6, h: 4.8, fontSize: 17 }); }
{ const s = slideOf("CONTENT", "Weighting and Thresholds");
  const h = img(s, "fpr_rules_table.png", X0, 1.5, CW);
  bullets(s, ["FPR 5%: recall 0.24–0.32, 2–5 false alarms (usable)", "FPR 1%: recall 0–0.08 (practically unusable)", "Standard FDR 5%: with only 6 validation positives it requires zero false alarms, so almost no positive is found"], { x: X0, y: 1.5 + h + 0.35, w: CW, h: 1.9, fontSize: 18 }); }

pres.addSection({ title: "Experiments" });
{ const s = slideOf("CONTENT", "Experiments");
  const h = img(s, "compare_table.png", X0, 1.6, CW);
  bullets(s, ["Same 448 patients, same 5 splits, same weighting and threshold rules", "Biggest difference: is the training sample a patient or a patch (patch labels are copied from the patient)?"], { x: X0, y: 1.6 + h + 0.4, w: CW, h: 1.6, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "Experiments");
  const h = img(s, "diagram_frozen.png", X0, 1.5, CW);
  bullets(s, ["The foundation model is frozen; only ABMIL (gated attention) is trained", "ABMIL: gated attention equations of Ilse 2018, implemented in PyTorch", "The loss comes from one patient label"], { x: X0, y: 1.5 + h + 0.3, w: CW, h: 1.8, fontSize: 19 }); }
{ const s = slideOf("CONTENT", "Experiments");
  const w = 10.6; img(s, "diagram_uni2ft.png", (13.333 - w) / 2, 1.5, w); }
{ const s = slideOf("CONTENT", "Experiments");
  bullets(s, ["Fine-tuned + ABMIL: AUC 0.788 ± 0.04, PR-AUC 0.444", "The difference to frozen is smaller than the standard deviation between splits → no benefit of fine-tuning confirmed", "Only one setting tried: learning rate 1e-5, last 2 blocks, 2 epochs"], { x: X0, y: 1.55, w: CW, h: 2.6, fontSize: 21 });
  img(s, "uni2_compare.png", X0, 4.35, CW);
  note(s, "Balanced-weighted metrics, mean of 5 splits.  " + BASE, 6.4); }
{ const s = slideOf("CONTENT", "Experiments");
  img(s, "curve_uni2ft.png", X0, 1.6, 6.3);
  bullets(s, ["Training loss: about 0.4 → 0.14", "Validation loss: 2.3–4.1 → 3.7–5.8 (rises)", "Validation loss is lowest at epoch 1 in all 5 splits", "Probably due to label noise from assuming all patches of a positive patient are positive"], { x: 7.3, y: 1.7, w: 5.6, h: 4.8, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Experiments");
  img(s, "diagram_inception.png", X0, 1.55, CW); }
{ const s = slideOf("CONTENT", "Experiments");
  img(s, "curve_inception.png", X0, 1.55, 6.9);
  bullets(s, ["AUC 0.662 ± 0.11, PR-AUC 0.254 (lowest)", "Three splits have AUC 0.56–0.66", "Validation loss rises after epoch 1 → early stopping at 9–11 epochs", "Not an exact reproduction of the ALK paper procedure; only one setting tried"], { x: 7.8, y: 1.65, w: 5.1, h: 4.4, fontSize: 17 });
  note(s, BASE, 6.4); }

pres.addSection({ title: "Results" });
{ const s = slideOf("CONTENT", "Results");
  const h = img(s, "main_table.png", X0, 1.55, CW);
  note(s, "Threshold: balanced F1 on validation; balanced-weighted metrics; mean of 5 splits. Differences below the split-to-split sd cannot be distinguished.", 1.55 + h + 0.15);
  bullets(s, ["UNI v1, UNI2-h frozen, fine-tuned UNI2-h: AUC 0.77–0.79, not distinguishable", "Inception v3: lower, AUC 0.66"], { x: X0, y: 1.55 + h + 0.7, w: CW, h: 1.6, fontSize: 20 }); }
{ const s = slideOf("CONTENT", "Results");
  img(s, "auc_dots.png", X0, 1.5, 7.9);
  bullets(s, ["With 5 positive test patients per split, the AUC of one model varies from 0.54 to 0.89", "The ranking among the three UNI models is meaningless", "Only Inception is on the lower side"], { x: 8.8, y: 1.7, w: 4.1, h: 4.6, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Results");
  const h = img(s, "confusion_main.png", X0 + 0.3, 1.45, 11.5);
  note(s, "Test set 5 positive / 63 negative, mean patient counts over 5 splits.", 1.45 + h + 0.1); }

pres.addSection({ title: "Summary" });
{ const s = slideOf("CONTENT", "Summary");
  bullets(s, ["Switching UNI v1 → UNI2-h or fine-tuning gives a similar AUC of 0.77–0.79 (sd 0.04–0.14)", "Patch-level fine-tuning (UNI2-h, Inception v3) overfits: the validation loss rises", "A balanced-F1 threshold raises recall from 0.16–0.32 to 0.60–0.68, but false alarms also increase", "FPR 5% is usable; 1% and the standard FDR are unstable with 6 validation positives", "Limitations: 36 positives; only one fine-tuning setting tried"], { x: X0, y: 1.6, w: CW, h: 5.0, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "Summary");
  s.addText("Questions", { x: X0, y: 1.45, w: 6.3, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["Is defining FPR as FP / all negatives correct?", "Should balanced weighting also apply to threshold selection? May we accept 12–28 false alarms for a recall of 0.6–0.7?", "Does the FDR correction you mentioned mean this threshold control?", "Should the limit of 36 positives be compensated with external data?"], { x: X0, y: 1.95, w: 6.5, h: 4.7, fontSize: 18 });
  s.addText("Next steps", { x: 7.5, y: 1.45, w: 5.4, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  bullets(s, ["Fine-tuning variants: learning rate, number of trained blocks, augmentation", "Check Inception v3 against the fine-tuning procedure of the ALK paper"], { x: 7.5, y: 1.95, w: 5.4, h: 4.7, fontSize: 18 }); }

pres.addSection({ title: "Appendix" });
{ const s = slideOf("CONTENT", "Appendix");
  const h = img(s, "per_split_table.png", X0, 1.6, CW);
  note(s, "Each cell: test AUC / recall under the balanced F1 rule. With 5 positives per split, recall moves in steps of 0.2.", 1.6 + h + 0.15); }
{ const s = slideOf("CONTENT", "Appendix");
  const h = img(s, "all_rules_table.png", X0, 1.6, CW);
  note(s, "Each cell: recall / false positives (mean of 5 splits). FPR 1% and the standard FDR converge to the point with zero validation false alarms, so results are the same.", 1.6 + h + 0.15); }
{ const s = slideOf("CONTENT", "Appendix");
  bullets(s, ["Class weight: w_c = n / (K · n_c), K = 2  (negative 0.54, positive 6.8)", "Training loss: L = −(1/N) Σ w(y_i) [ y_i log p_i + (1−y_i) log(1−p_i) ]; the code uses BCEWithLogits(pos_weight = n_neg / n_pos), the same loss times the constant w_neg (checked numerically)", "Weighted confusion matrix: TP_w = w_pos·TP, FN_w = w_pos·FN, TN_w = w_neg·TN, FP_w = w_neg·FP", "Balanced-weighted recall = (TPR + TNR) / 2 = balanced accuracy", "FPR = FP / (FP + TN),  standard FDR = FP / (FP + TP)"], { x: X0, y: 1.55, w: CW, h: 5.0, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Appendix");
  bullets(s, ["All CNN experiments use the same patch cache: at most 300 per patient, 133,045 in total", "Of 534 slides, 522 have exactly 300 patches; the other 12 have 89–211", "Above 300, 300 patches are sampled at random without replacement (independent of the splits, fixed seed)"], { x: X0, y: 1.6, w: CW, h: 4.5, fontSize: 21 }); }
{ const s = slideOf("CONTENT", "Appendix");
  img(s, "uni2ft_settings.png", X0, 1.5, CW); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT, "slides:", n); })();
