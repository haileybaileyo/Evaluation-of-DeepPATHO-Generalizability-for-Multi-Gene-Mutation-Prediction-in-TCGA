// 11/19 lab meeting deck (English, condensed from build_lab_meeting8.js): frozen results with the agreed metrics, full fine-tune pipeline + results (FDR, KDE, loss curves). Same template.
// Data: PYTHONPATH=src python scripts/make_lm8_data.py (reports/lm8/data.json + figures).
//   NODE_PATH=/home/hailey/deeppatho_audit/ppt/node_modules node scripts/deck_builders/build_lab_meeting8_en.js reports/EGFR_LabMeeting_1119_EN.pptx
const fs = require("fs");
const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const ROOT = "/home/hailey/DeepPATHO-Generalizability/";
const D = JSON.parse(fs.readFileSync(ROOT + "reports/lm8/data.json", "utf8"));
const NOTES = require("./lab_meeting8_notes_en.js")(D);
const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "EGFR Mutation Prediction: Frozen vs. Fine-tuned UNI2-h"; pres.author = "Heejae Kwon";
const THEME = { name: "EGFR Lab Meeting 1119 EN", headFontFace: "Times New Roman", bodyFontFace: "Malgun Gothic",
  colors: { dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB", accent1: "800000", accent2: "76172B", accent3: "2A6F97", accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB", hlink: "800000", folHlink: "6B7280" } };
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, HEX = THEME.colors;
const FOOT = "EGFR mutation prediction (TCGA-LUAD): frozen vs. fine-tuning";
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
const NM = [["frozen + ABMIL", "frozen"], ["FT 1e-6 (epoch-1 ckpt)", "FT lr 1e-6"], ["FT 1e-7 (epoch-1 ckpt)", "FT lr 1e-7"], ["FT 3e-8 (epoch-1 ckpt)", "FT lr 3e-8"], ["FT 3e-7 (early ckpt)", "A2 lr 3e-7"], ["FT 1e-7 (early ckpt)", "A2 lr 1e-7"], ["FT 3e-8 (early ckpt)", "A2 lr 3e-8"]];

pres.addSection({ title: "Intro" });
{ const s = slideOf("TITLE_SLIDE", "Intro");
  s.addText("Frozen vs. full fine-tuning of UNI2-h + ABMIL: FDR evaluation and KDE", { placeholder: "subtitle" });
  s.addText("Lab meeting  |  Heejae Kwon  |  2026.11.19", { x: 1.4, y: 5.1, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center", margin: 0, isTextBox: true }); }
{ const s = slideOf("CONTENT", "Intro");
  table(s, [["Request (11/13)", "This week", "Status"],
    ["Report frozen results with the agreed metrics", "Weighted micro P/R/F1, FDR 5%, ROC-AUC and weighted PR-AUC, mean ± SD over 5 splits", hl("Done")],
    ["Full fine-tune of UNI2-h, vary the lr", "lr 1e-6, 3e-7, 1e-7, 3e-8 (one change at a time), same evaluation", hl("Done")],
    ["Show score distributions as KDE (10/22)", "KDE of test scores, frozen and fine-tuned", hl("Done")]], { x: X0, y: 1.7, w: CW, colW: [4.3, 5.9, 1.9], fs: 17, rowH: 0.9 });
  note(s, "All results: 448 patients (36 positive), 5 fixed splits (seeds 42-46), mean ± SD.", 5.6); }
{ const s = slideOf("CONTENT", "Intro");
  table(s, [["Item", "Definition (agreed 11/13)"],
    ["Weights", "sample_weight = compute_sample_weight('balanced'): test 63 : 5 → negative 0.54, positive 6.8 (each class sums to 34.0)"],
    ["Threshold (FDR 5%)", "Validation negatives only: lowest t such that ≤ 5% of negatives score ≥ t; applied to the test set"],
    ["Confusion matrix", "Weighted (TP, FN, FP, TN)"],
    ["Precision / recall / F1", "Micro over the weighted confusion matrix (all-negative → 0.5 / 0.5 / 0.5); positive-class recall also shown"],
    ["AUC", "ROC-AUC (no weights needed); PR-AUC weighted (unweighted value also shown)"],
    ["Reporting", "Mean ± SD over 5 splits"]], { x: X0, y: 1.5, w: CW, colW: [2.9, 9.2], fs: 16, rowH: 0.7 });
  note(s, "Open question for the professor: reference = micro 0.68 or positive-class-only F1 0.55 (see questions slide).", 6.45, { fontSize: 14 }); }
{ const s = slideOf("CONTENT", "Intro");
  s.addText("Example: split 42, FDR 5%  |  weighted confusion matrix (negative × 0.54, positive × 6.8)", { x: X0, y: 1.3, w: CW, h: 0.4, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  table(s, [["", "Pred. positive", "Pred. negative"], ["Actual positive", "TP = 13.60", "FN = 20.40"], ["Actual negative", "FP = 1.62", "TN = 32.38"]], { x: X0, y: 1.8, w: 5.0, colW: [1.7, 1.65, 1.65], fs: 15, rowH: 0.5 });
  table(s, [["Class of interest", "TP", "FP", "FN"], ["Positive", "13.60", "1.62", "20.40"], ["Negative (roles flip)", "32.38", "20.40", "1.62"], [bd("Sum (micro)"), hl("45.98"), hl("22.02"), hl("22.02")]], { x: X0, y: 3.5, w: 5.0, colW: [2.3, 0.9, 0.9, 0.9], fs: 14, rowH: 0.45 });
  formulas(s, [["Precision = 45.98 / (45.98 + 22.02) = 0.68", "pooled TP over pooled TP + FP"], ["Recall = 45.98 / (45.98 + 22.02) = 0.68", "pooled TP over pooled TP + FN"], ["F1 = 2PR / (P + R) = 0.68", ""]], { x: 5.9, y: 1.7, w: 6.9, h: 2.2, fs: 15 });
  bullets(s, ["One misclassified patient is an FP in one class and an FN in the other → pooled FP = pooled FN, so P = R = F1", "= (TP_w + TN_w) / total weight = weighted accuracy = balanced accuracy", "All-negative prediction: 34 / 68 = 0.5"], { x: 5.9, y: 3.95, w: 6.9, h: 1.5, fontSize: 13 });
  code(s, "# scikit-learn 1.8.0  |  our code: src/deeppatho_gen/weighting.py  balanced_prf\nw = compute_sample_weight(\"balanced\", y)   # sklearn.utils.class_weight\nprecision_recall_fscore_support(y, pred, average=\"micro\", sample_weight=w)   # sklearn.metrics", X0, 5.5, CW, 1.3); }

pres.addSection({ title: "Frozen results" });
{ const s = slideOf("CONTENT", "Frozen results");
  [["1. Patches", "Slide cut into 20x patches (1 patient = 1 slide)"], ["2. Features", "UNI2-h (pretrained, frozen) gives a 1536-d feature per patch"], ["3. ABMIL", "Attention-weighted pooling gives one vector per patient; only this part is trained"], ["4. Score", "Patient score in 0-1; threshold from the validation-negative FDR 5%"]].forEach((c, i) => {
    const x = X0 + i * 3.08; s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w: 2.85, h: 2.5, fill: { color: i === 3 ? HL : LIGHT }, line: { color: "D1D5DB", width: 1 }, rectRadius: 0.08 });
    s.addText(c[0], { x: x + 0.2, y: 1.6, w: 2.45, h: 0.5, fontSize: 20, bold: true, color: C.accent1, margin: 0, isTextBox: true });
    s.addText(c[1], { x: x + 0.2, y: 2.15, w: 2.45, h: 1.75, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true }); });
  bullets(s, ["Data: TCGA-LUAD, 448 patients = 412 WT + 36 positive (E19del 18, L858R 18); 8 rare and 15 unknown variants excluded (professor's labels, 10/26)", "Splits: patient-level 70/15/15, 5 fixed (seeds 42-46); test = 63 negative + 5 positive, validation = 62 + 6", "Per 10/30: every patch of a positive patient is labeled positive (used in fine-tuning)"], { x: X0, y: 4.35, w: CW, h: 2.4, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Frozen results");
  s.addText("UNI2-h frozen + ABMIL  |  FDR 5%  |  weighted confusion matrix (mean ± SD over 5 splits)", { x: X0, y: 1.35, w: CW, h: 0.4, fontSize: 17, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  table(s, [["", "Pred. positive (T)", "Pred. negative (F)"], [bd("Actual positive (T)"), hl("TP = " + f5.w_tp), "FN = " + f5.w_fn], [bd("Actual negative (F)"), "FP = " + f5.w_fp, hl("TN = " + f5.w_tn)]], { x: X0, y: 1.95, w: 7.6, colW: [2.4, 2.6, 2.6], fs: 20, rowH: 0.95 });
  bullets(s, ["Weighted value = count × weight (negative 0.54, positive 6.8)", `Raw counts: TP ${f5.tp}, FN ${f5.fn}, FP ${f5.fp}, TN ${f5.tn}`, "Of 5 positives, 1.6 are found on average; the missed positives are the largest weighted cell"], { x: 8.5, y: 1.95, w: 4.3, h: 3.4, fontSize: 16 });
  bullets(s, ["Negative side (FP + TN) = positive side (TP + FN) = 34: both classes carry equal weight", "Raising TP means lowering the threshold, which also raises FP (FDR 5% sets the limit)"], { x: X0, y: 5.2, w: CW, h: 1.5, fontSize: 17 }); }
{ const s = slideOf("CONTENT", "Frozen results");
  table(s, [["Metric (FDR 5%)", "Value", "Note"], ["Threshold (mean)", f5.thr, "Set by validation-negative FDR 5%"], ["Positive recall", f5.recall, "Share of the 5 positives found"], ["Test negative FPR", f5.fpr, "FP / (FP + TN): within the 5% target"], [bd("Micro P = R = F1 (weighted)"), hl(f5.bal), "The old unweighted F1 (0.91) was inflated by the many negatives"], ["Positive precision (unweighted)", f5.binP, "Share of predicted positives that are truly positive"], ["ROC-AUC", f5.auc, "Explained on the next slides"], ["PR-AUC (weighted)", f5.prw, "Explained on the next slides"]],
    { x: X0, y: 1.5, w: CW, colW: [3.9, 2.2, 6.0], fs: 16, rowH: 0.58 });
  note(s, "UNI2-h frozen + ABMIL, mean ± SD over 5 splits.", 6.3, { fontSize: 14 }); }
{ const s = slideOf("CONTENT", "Frozen results");
  table(s, [["", "ROC-AUC", "PR-AUC"],
    ["Curve axes", "y: TPR (recall), x: FPR", "y: precision, x: recall"],
    ["Meaning", "Probability that a random positive scores higher than a random negative", "How well precision holds as recall rises (focus on finding positives)"],
    ["Random baseline", "0.5", "Unweighted: prevalence ≈ 0.07 (5/68); weighted: 0.5 (theory)"],
    ["Effect of class weights", hl("None: TPR and FPR are ratios within one class, so weights cancel"), hl("Yes: precision mixes positives (TP) and negatives (FP) in its denominator")],
    ["What we report", "Unweighted (weighted gives the same value)", "Weighted, with the unweighted value alongside"]], { x: X0, y: 1.5, w: CW, colW: [2.6, 4.7, 4.8], fs: 15, rowH: 0.75 });
  code(s, "roc_auc_score(y, score)\naverage_precision_score(y, score, sample_weight=compute_sample_weight(\"balanced\", y))", X0, 6.0, CW, 0.75); }
{ const s = slideOf("CONTENT", "Frozen results");
  const rows = [["Model", "ROC-AUC", "PR-AUC\n(unweighted)", "PR-AUC\n(weighted)"]];
  NM.forEach(([lab, k], i) => { const a = M(k, 0.05); const f = (t) => (i === 0 ? hl(t) : t); rows.push([i === 0 ? hl(lab) : lab, f(a.auc), f(a.pr), f(a.prw)]); });
  table(s, rows, { x: X0, y: 1.4, w: 7.2, colW: [3.0, 1.3, 1.45, 1.45], fs: 13, rowH: 0.45 });
  bullets(s, ["ROC-AUC is 0.75-0.79; model differences are within the SD (0.10-0.12)", "PR-AUC differs between unweighted (0.45) and weighted (0.82) because the baseline moves from 0.07 to 0.5: do not compare the two", "Unweighted 0.45 is about 6× its baseline (0.07); weighted 0.82 is above its theoretical baseline (0.5)", "Within one metric, model differences are within the SD, so no ranking"], { x: 8.0, y: 1.4, w: 4.8, h: 4.7, fontSize: 15 });
  note(s, "Frozen row = reference. Mean ± SD over 5 splits. The weighted-PR baseline of 0.5 is theoretical and was not checked on the data.", 5.6, { w: 7.2, h: 0.7, fontSize: 13 }); }
{ const s = slideOf("CONTENT", "Frozen results");
  const rows = [["Split", "Threshold", "TP", "FP", "FN", "TN", "Pos. recall", "Micro F1 (w)", "ROC-AUC"]];
  D.per_split["frozen"].forEach((r) => rows.push([r.split, r.thr, r.tp, r.fp, r.fn, r.tn, r.recall, r.bal, r.auc]));
  table(s, rows, { x: X0, y: 1.5, w: CW, colW: [1.4, 1.5, 1.0, 1.0, 1.0, 1.0, 1.7, 2.0, 1.5], fs: 17, rowH: 0.6, centerFirst: true });
  bullets(s, ["Recall swings from 0 (split 45) to 0.60 (split 43): with only 5 test positives, one patient moves recall by 0.2", "Split 44 has a low ROC-AUC (0.60): positive and negative scores overlap"], { x: X0, y: 5.4, w: CW, h: 1.4, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Frozen results");
  pic(s, "kde_frozen_en.png", X0, 1.5, 12.1, 2.145);
  bullets(s, ["KDE of test patient scores (grey = negative, red = positive); ticks mark individual patients", "Pooled: negatives sit at 0.1-0.5, positives at 0.6-1.0, so they separate (AUC 0.77)", "A few positives per split (1-2) fall inside the negative range and are missed: the cause of the low recall", "With only 5 positives per split the per-split KDEs are unstable; read the pooled panel"], { x: X0, y: 3.9, w: CW, h: 2.9, fontSize: 18 }); }

pres.addSection({ title: "Fine-tuning" });
{ const s = slideOf("CONTENT", "Fine-tuning");
  table(s, [["Step", "Details"],
    ["Input", "158,629 20x patches (256 px, 448 patients, 1 slide each) → resized to 224 px, ImageNet normalization; augmentation: flips and 90° rotations"],
    ["Labels", "Patient label copied to every patch (10/30 instruction)"],
    ["Start", "Per split: pretrained UNI2-h weights (all 681M parameters trainable, 11/05 instruction) + new linear head (Xavier init)"],
    ["Training", "All patches of ~313 training patients, batch 64, pos-weighted BCE, AdamW (wd 1e-2), constant backbone lr (no scheduler or warmup), head lr 1e-3, bf16 + gradient checkpointing"],
    ["Checkpoint", "Run to the end without early stopping; restore the weights with the lowest validation patch loss"],
    ["Evaluation", "Re-embed all patches with the saved backbone → same ABMIL as frozen (hidden 256, dropout 0.25, AdamW lr 2e-4, max 60 epochs, patience 10) → patient score → FDR 5% evaluation"]],
    { x: X0, y: 1.4, w: CW, colW: [1.9, 10.2], fs: 14, rowH: 0.7 }); }
{ const s = slideOf("CONTENT", "Fine-tuning");
  table(s, [["Run", "Backbone lr", "Epochs", "Validation", "Checkpoint selected"],
    ["FT 1e-6", "1e-6", "3", "every epoch", "epoch 1 in all 5 splits"], ["FT 1e-7", "1e-7", "3", "every epoch", "epoch 1 in all 5 splits"], ["FT 3e-8", "3e-8", "3", "every epoch", "epoch 1 in all 5 splits"],
    ["Early ckpt 3e-7", "3e-7", "2", "every 0.25 epoch", "0.25 epoch in all 5 splits"], ["Early ckpt 1e-7", "1e-7", "2", "every 0.25 epoch", "0.25 in 4 splits, 0.75 in split 44"], ["Early ckpt 3e-8", "3e-8", "2", "every 0.25 epoch", "0.25 in 4 splits, 0.75 in split 44"]],
    { x: X0, y: 1.45, w: CW, colW: [2.6, 1.7, 1.4, 2.5, 3.9], fs: 14, rowH: 0.52 });
  bullets(s, ["Top three: lr sweep, only the lr changed (11/13: one change at a time). Epochs 2-3 were run but never selected, so they do not affect the results", "Bottom three: validation loss was lowest within epoch 1, so only the validation interval was refined to 1/4 epoch", "3e-7 with per-epoch validation finished only split 42 and is left out; the early-ckpt 3e-7 run replaces it"], { x: X0, y: 5.5, w: CW, h: 1.3, fontSize: 13 }); }
{ const s = slideOf("CONTENT", "Fine-tuning");
  const rows = [["Model (FDR 5%)", "TP", "FP", "Pos. recall", "Micro F1\n(weighted)", "ROC-AUC", "PR-AUC\n(weighted)"]];
  NM.forEach(([lab, k], i) => { const a = M(k, 0.05); const f = (t) => (i === 0 ? hl(t) : t); rows.push([i === 0 ? hl(lab) : lab, f(a.tp), f(a.fp), f(a.recall), f(a.bal), f(a.auc), f(a.prw)]); });
  table(s, rows, { x: X0, y: 1.4, w: CW, colW: [3.5, 1.2, 1.2, 1.6, 1.6, 1.5, 1.5], fs: 14, rowH: 0.48 });
  bullets(s, ["Mean ± SD over 5 splits. No fine-tuned model is consistently better than frozen; all differences are within the SD", "lr 1e-6 is worst (FP 3.6, recall 0.24); lr 3e-8 matches frozen (presumably the backbone barely moved)", "epoch-1 ckpt: chosen in the per-epoch runs; early ckpt: lowest-loss point in the 0.25-epoch runs"], { x: X0, y: 5.45, w: CW, h: 1.35, fontSize: 13 }); }
{ const s = slideOf("CONTENT", "Fine-tuning");
  pic(s, "kde_ft_pooled_en.png", X0, 1.5, 12.1, 2.25);
  bullets(s, ["KDE of test scores pooled over 5 splits (315 negative, 25 positive); frozen on the left, four fine-tuned models to the right", "lr 3e-7, 1e-7, 3e-8: nearly the same distribution as frozen (AUC 0.77-0.78)", "lr 1e-6: negatives pile up near 0.05 and positives spread to low scores, so separation worsens (AUC 0.74)", "Fine-tuning does not separate the classes better, matching the table"], { x: X0, y: 4.0, w: CW, h: 2.8, fontSize: 18 }); }
{ const s = slideOf("CONTENT", "Fine-tuning");
  pic(s, "kde_frozen_vs_ft_by_split_en.png", X0 + 0.6, 1.4, 10.9, 3.27);
  bullets(s, ["Top: frozen + ABMIL; bottom: FT lr 1e-7 (early ckpt) + ABMIL; same patients and splits", "Splits 42, 43, 45, 46 look nearly identical in both rows; only split 44 differs (AUC 0.60 → 0.63)", "Changing the backbone barely changed the patient scores: fine-tuning added little new information"], { x: X0, y: 4.85, w: CW, h: 1.95, fontSize: 17 }); }
{ const s = slideOf("CONTENT", "Fine-tuning");
  const c = D.curves;
  pic(s, "ft_loss_curves_en.png", X0, 1.4, 7.4, 2.6);
  table(s, [["lr", "Min val. loss", "Min epoch (mean)", "Val. loss, epoch 2", "Train loss, epoch 2"], ["3e-7", c["A2 lr 3e-7"].min, c["A2 lr 3e-7"].ep, c["A2 lr 3e-7"].last, c["A2 lr 3e-7"].tr_last], ["1e-7", c["A2 lr 1e-7"].min, c["A2 lr 1e-7"].ep, c["A2 lr 1e-7"].last, c["A2 lr 1e-7"].tr_last], ["3e-8", c["A2 lr 3e-8"].min, c["A2 lr 3e-8"].ep, c["A2 lr 3e-8"].last, c["A2 lr 3e-8"].tr_last]], { x: X0, y: 4.2, w: 7.4, colW: [0.9, 1.6, 1.7, 1.6, 1.6], fs: 12, rowH: 0.42 });
  bullets(s, ["Validation loss is lowest at 0.25-0.75 epoch in every split (mean 0.25-0.35), then rises while training loss keeps falling", "A smaller lr rises less (1.64 vs 2.83), but the minimum is about 1.2 for all lrs", "Validation patch AUC stays about 0.75 → 0.72: ranking holds, the probabilities become over-confident", "The cause still needs to be investigated"], { x: 8.2, y: 1.45, w: 4.6, h: 4.9, fontSize: 15 });
  note(s, "Five regularizers (color aug, patch cap, head lr, DropPath, LLRD) gave the same result on split 42 (appendix).", 6.4, { fontSize: 13 }); }

pres.addSection({ title: "Wrap-up" });
{ const s = slideOf("CONTENT", "Wrap-up");
  bullets(s, [`Frozen + ABMIL (FDR 5%): recall ${f5.recall}, weighted micro F1 ${f5.bal}, ROC-AUC ${f5.auc}, weighted PR-AUC ${f5.prw}`, "Full fine-tuning does not consistently beat frozen at any of the 4 learning rates (differences within the SD); KDE shows no better separation either", "In every fine-tuning run validation loss is lowest at 0.25-0.35 epoch (mean), then rises, while validation patch AUC holds", "The cause of this pattern still needs to be checked"], { x: X0, y: 1.6, w: CW, h: 4.9, fontSize: 22 }); }
{ const s = slideOf("CONTENT", "Wrap-up");
  card(s, X0, 1.4, 12.1, 1.55, "Question 1. Reference metric", ["Should the reference be micro weighted P/R/F1 (example 0.68) or the positive-class-only F1 (0.55)? (to be confirmed since 11/13)"], { fs: 16, tfs: 19 });
  card(s, X0, 3.1, 12.1, 2.75, "Question 2. Next direction (proposal)", ["A. Make frozen + ABMIL the final model and report fine-tuning as 'no improvement' (my default proposal)", "B. HC-FT-style patch cleaning before fine-tuning: needs your approval, since it breaks the 'patient label on every patch' rule", "C. Slide-level end-to-end training"], { fs: 16, tfs: 19 });
  note(s, "Note: the DeepPATHO pretrained model file and training curves (epochs, lr) are requested from Prof. Sai; the paper, supplement and public code do not state the epoch count.", 6.0, { fontSize: 14, h: 0.7 }); }

pres.addSection({ title: "Appendix" });
{ const s = slideOf("CONTENT", "Appendix");
  const rows = [["Run (split 42, lr 1e-7 baseline)", "Min val. loss", "Min epoch", "Last loss", "ABMIL test AUC"]];
  const nm = { A2_finer_eval: "Baseline (early ckpt, lr 1e-7)", "A2_lr3e-8": "Baseline (early ckpt, lr 3e-8)", A3_very_fine: "Validation every 1/20 epoch", B_color_aug: "+ color augmentation", C_cap100: "+ 100 patches per slide", "D_head1e-4": "+ head lr 1e-4", E1_droppath: "+ DropPath 0.1", E2_llrd: "+ layer-wise lr decay 0.8 (lr 3e-7)" };
  D.reg.forEach((r) => rows.push([nm[r.exp] || r.exp, r.vl_best, r.best_ep, r.vl_last, r.abmil_test]));
  table(s, rows, { x: X0, y: 1.5, w: CW, colW: [4.6, 2.0, 1.6, 1.8, 2.1], fs: 15, rowH: 0.5 });
  note(s, "Split 42 only. All five regularizers: min val. loss 1.25-1.32 at 0.25-0.5 epoch, same as baseline, then rising.", 6.1, { fontSize: 14 }); }
(async () => { await pres.writeFile({ fileName: OUT }); await applyTheme(OUT, THEME); console.log("wrote", OUT, "slides:", n, "notes:", NOTES.length); })();
