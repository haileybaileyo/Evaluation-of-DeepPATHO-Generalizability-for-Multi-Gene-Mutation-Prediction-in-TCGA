const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");

const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Experiment Plan Review";
pres.author = "Heejae Kwon";

const THEME = {
  name: "DeepPATHO Plan Review",
  headFontFace: "Times New Roman",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2937", lt1: "FFFFFF", dk2: "76172B", lt2: "F9FAFB",
    accent1: "800000", accent2: "76172B", accent3: "1E2761",
    accent4: "DC2626", accent5: "6B7280", accent6: "E5E7EB",
    hlink: "800000", folHlink: "6B7280",
  },
};
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const HEX = THEME.colors;

const NAME = { text: { text: "Heejae Kwon", options: { x: 0.5, y: 6.92, w: 3.5, h: 0.45, fontFace: "Times New Roman", fontSize: 14, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true } } };
pres.defineSlideMaster({
  title: "TITLE_SLIDE",
  background: { color: "FFFFFF" },
  objects: [
    { line: { x: 0.37, y: 1.13, w: 12.6, h: 0, line: { color: C.accent2, width: 3 } } },
    { line: { x: 0.37, y: 1.2, w: 12.6, h: 0, line: { color: C.accent2, width: 1.5 } } },
    { line: { x: 0.37, y: 4.04, w: 12.6, h: 0, line: { color: C.accent2, width: 1.5 } } },
    { line: { x: 0.37, y: 4.1, w: 12.6, h: 0, line: { color: C.accent2, width: 3 } } },
    { line: { x: 0.38, y: 6.86, w: 12.61, h: 0, line: { color: C.accent2, width: 1.5 } } },
    NAME,
    { text: { text: "DeepPATHO generalization study on TCGA-LUAD", options: { x: 7.4, y: 6.95, w: 5.5, h: 0.35, fontSize: 11, color: C.text1, align: "right", margin: 0, valign: "middle", isTextBox: true } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.45, w: 11.5, h: 2.4, fontSize: 38, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 1.4, y: 4.4, w: 10.5, h: 1.8, fontSize: 20, color: C.text1, align: "center", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { line: { x: 0.39, y: 1.13, w: 12.6, h: 0, line: { color: C.accent2, width: 3 } } },
    { line: { x: 0.38, y: 6.86, w: 12.61, h: 0, line: { color: C.accent2, width: 1.5 } } },
    NAME,
    { placeholder: { options: { name: "title", type: "title", x: 0.87, y: 0.2, w: 11.6, h: 0.8, fontSize: 36, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.15, y: 6.95, w: 0.7, h: 0.35, fontSize: 11, color: HEX.accent5, align: "right" },
});

const X0 = 0.5, CW = 12.33;
const T = { color: C.text1, fontSize: 16, valign: "top", margin: 0, isTextBox: true };
function text(slide, s, o) { slide.addText(s, Object.assign({}, T, o)); }
function head(slide, s, x, y, w, size) { text(slide, s, { x, y, w, h: 0.4, fontSize: size || 18, bold: true, color: C.accent1 }); }
function panel(slide, x, y, w, h, name) {
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, line: { color: C.accent6, width: 1 }, objectName: name || "Panel" });
}
function circleNum(slide, n, x, y, d) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: "Number " + n });
  slide.addText(String(n), { x, y, w: d, h: d, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true });
}
function arrow(slide, x, y, w, h) {
  slide.addShape(pres.shapes.LINE, { x, y, w, h, line: { color: C.accent2, width: 2.5, endArrowType: "triangle" }, objectName: "Arrow" });
}
function table(slide, rows, o) {
  const hdr = (s) => ({ text: s, options: { bold: true, color: "FFFFFF", fill: { color: HEX.accent1 }, fontSize: 14, valign: "middle" } });
  const body = rows.slice(1).map((r, i) => r.map((c, j) => ({
    text: String(c),
    options: { bold: j === 0 || (o.boldRows || []).includes(i), color: HEX.dk1, fill: { color: (o.hiRows || []).includes(i) ? "F3E8EA" : (i % 2 === 0 ? "F9FAFB" : "FFFFFF") }, fontSize: o.fontSize || 14, valign: "middle" },
  })));
  slide.addTable([rows[0].map(hdr)].concat(body), {
    x: o.x, y: o.y, w: o.w, colW: o.colW, rowH: o.rowH,
    border: { type: "solid", pt: 1, color: HEX.accent6 }, margin: [0.04, 0.1, 0.04, 0.1],
  });
}

function slideOf(layout, title, notes) {
  const s = pres.addSlide({ masterName: layout });
  s.addNotes(notes);
  s.addText(title, { placeholder: "title" });
  return s;
}

// ===== 1. Title
{
  const s = slideOf("TITLE_SLIDE", "Experiment Plan: Survival Pretraining, Then Gene Mutation", "This is the experiment plan I would like you to review. It follows the advice from the DeepPATHO authors: train from scratch, and for genes with little data, pretrain on survival first.");
  s.addText("Plan review: does DeepPATHO's method generalize to EGFR on public TCGA-LUAD?", { placeholder: "subtitle" });
}

// ===== 2. Goal and advice
{
  const s = slideOf("CONTENT", "Goal and Advice from the Authors", "Our question is whether DeepPATHO's method generalizes beyond ALK. The first author advised two things: train from scratch because fine-tuning from the ALK model did not converge, and for genes with less data, pretrain on survival and then reuse the weights.");
  panel(s, X0, 1.5, 5.7, 5.0, "Question panel");
  head(s, "Research question", X0 + 0.3, 1.7, 5.1);
  text(s, "Does DeepPATHO's method, developed for ALK, also work for EGFR on public TCGA-LUAD?", { x: X0 + 0.3, y: 2.3, w: 5.1, h: 1.9, fontSize: 24, bold: true });
  text(s, "A fair test: same patients, same patches, same evaluation. The paper's data and weights are not public.", { x: X0 + 0.3, y: 4.5, w: 5.1, h: 1.6, fontSize: 18, color: C.accent5 });
  head(s, "Advice from the first author (Sai)", 6.75, 1.5, 6.0);
  circleNum(s, 1, 6.75, 2.2, 0.5);
  text(s, "Train from scratch. Fine-tuning from the ALK model did not converge, because the ALK dataset is much larger.", { x: 7.5, y: 2.15, w: 5.3, h: 1.6, fontSize: 18 });
  circleNum(s, 2, 6.75, 4.1, 0.5);
  text(s, "For other genes (less data): pretrain on survival, then reuse the weights to train on the gene.", { x: 7.5, y: 4.05, w: 5.3, h: 1.6, fontSize: 18 });
  text(s, "Personal communication, October 2026", { x: 6.75, y: 6.15, w: 6.0, h: 0.35, fontSize: 12, color: C.accent5 });
}

// ===== 3. Design 2x2
{
  const s = slideOf("CONTENT", "Design: 2 × 2 Comparison", "We compare two models, each trained from scratch or after survival pretraining. The from-scratch cells are already done and are near chance. Survival pretraining is applied to both models, so we can tell whether any gain comes from the architecture or from pretraining.");
  const cx = [4.05, 8.55], cw = 4.28;
  [["A. From scratch", false], ["B. Survival pretraining → EGFR", true]].forEach((c, i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx[i], y: 1.5, w: cw, h: 0.7, rectRadius: 0.08, fill: { color: c[1] ? C.accent1 : C.background2 }, line: { color: C.accent1, width: 1.5 }, objectName: "Column header " + (i + 1) });
    s.addText(c[0], { x: cx[i], y: 1.5, w: cw, h: 0.7, align: "center", valign: "middle", fontSize: 18, bold: true, color: c[1] ? C.background1 : C.accent1, margin: 0, isTextBox: true });
  });
  const rows = [["Inception v3", "20x only", "0.410"], ["DeepPATHO-style", "20x + 5x + MMA", "0.415–0.467"]];
  rows.forEach((r, i) => {
    const y = 2.45 + i * 1.75;
    text(s, [{ text: r[0], options: { bold: true, fontSize: 20, breakLine: true } }, { text: r[1], options: { fontSize: 15, color: C.accent5 } }], { x: X0, y, w: 3.3, h: 1.5, valign: "middle" });
    panel(s, cx[0], y, cw, 1.5, "Done " + (i + 1));
    text(s, [{ text: r[2], options: { bold: true, fontSize: 36, color: C.accent1, breakLine: true } }, { text: "done: slide AUC", options: { fontSize: 14, color: C.accent5 } }], { x: cx[0], y, w: cw, h: 1.5, align: "center", valign: "middle" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx[1], y, w: cw, h: 1.5, rectRadius: 0.08, fill: { color: C.background1 }, line: { color: C.accent1, width: 2.5 }, objectName: "To do " + (i + 1) });
    text(s, [{ text: "To do", options: { bold: true, fontSize: 30, color: C.accent1, breakLine: true } }, { text: "this plan", options: { fontSize: 14, color: C.accent5 } }], { x: cx[1], y, w: cw, h: 1.5, align: "center", valign: "middle" });
  });
  text(s, [
    { text: "Same patient split, patches and evaluation in every cell; survival pretraining is applied to both models.", options: { bullet: true, breakLine: true } },
    { text: "Caution: one split with 9 EGFR+ test patients, so the from-scratch numbers are not statistically distinguishable.", options: { bullet: true } },
  ], { x: X0, y: 5.95, w: CW, h: 0.85, fontSize: 15, paraSpaceAfter: 3 });
}

// ===== 4. Pipeline
{
  const s = slideOf("CONTENT", "Pipeline: Two Stages", "Stage one trains the backbone on survival, using only training patients. Stage two starts from those backbone weights, adds a new head, and trains on EGFR. Our main result freezes the backbone because full fine-tuning collapsed in earlier experiments.");
  panel(s, X0, 1.5, 5.3, 2.6, "Stage 1");
  head(s, "Stage 1: survival pretraining", X0 + 0.25, 1.65, 4.8);
  text(s, [
    { text: "Training patients with survival data only", options: { bullet: true, breakLine: true } },
    { text: "Survival label copied to every patch", options: { bullet: true, breakLine: true } },
    { text: "Backbone + survival head", options: { bullet: true } },
  ], { x: X0 + 0.25, y: 2.2, w: 4.8, h: 1.8, fontSize: 17, paraSpaceAfter: 6 });
  arrow(s, 5.9, 2.9, 1.0, 0);
  text(s, "backbone weights\n(head discarded)", { x: 5.75, y: 2.15, w: 1.4, h: 0.7, fontSize: 13, color: C.accent5, align: "center" });
  panel(s, 7.2, 1.5, 5.63, 2.6, "Stage 2");
  head(s, "Stage 2: EGFR training", 7.45, 1.65, 5.1);
  text(s, [
    { text: "Start from the Stage 1 backbone, new head", options: { bullet: true, breakLine: true } },
    { text: "Main: backbone frozen, head trained", options: { bullet: true, breakLine: true } },
    { text: "Secondary: low-learning-rate fine-tuning", options: { bullet: true } },
  ], { x: 7.45, y: 2.2, w: 5.1, h: 1.8, fontSize: 17, paraSpaceAfter: 6 });
  const cards = [
    ["Training patients only", "Validation and test patients are never used in pretraining"],
    ["Validation for selection", "Checkpoint and threshold chosen on validation only"],
    ["Same recipe for both models", "Inception v3 and DeepPATHO-style get identical treatment"],
  ];
  const w = 3.95;
  cards.forEach((c, i) => {
    const x = X0 + i * (w + 0.24);
    panel(s, x, 4.5, w, 2.0, "Rule " + (i + 1));
    text(s, c[0], { x: x + 0.25, y: 4.65, w: w - 0.5, h: 0.5, fontSize: 19, bold: true, color: C.accent1 });
    text(s, c[1], { x: x + 0.25, y: 5.25, w: w - 0.5, h: 1.1, fontSize: 16 });
  });
}

// ===== 5. Data and label
{
  const s = slideOf("CONTENT", "Data and Survival Label", "The patient split is the same one used in all earlier experiments. Survival data exist for 462 of 471 patients, with 162 deaths, but heavy censoring: the median follow-up is 21.6 months. I propose a 3-year binary label to start, because it is balanced and reuses our existing code. A Cox loss would use censored patients but is more complex.");
  head(s, "Patient split (stratified on EGFR, seed 42)", X0, 1.45, 6.0, 17);
  table(s, [
    ["Split", "Patients", "With survival", "Deaths", "EGFR+"],
    ["Train", "329", "325", "120", "42"],
    ["Val", "71", "68", "19", "9"],
    ["Test", "71", "69", "23", "9"],
  ], { x: X0, y: 1.95, w: 5.9, colW: [1.1, 1.1, 1.4, 1.1, 1.2], rowH: 0.5, fontSize: 15 });
  head(s, "Survival label options", 6.7, 1.45, 6.0, 17);
  table(s, [
    ["Option", "All patients", "Train", "Comment"],
    ["3-year binary (proposed)", "242 (122 / 120)", "177 (88 / 89)", "balanced; drops censored"],
    ["2-year binary", "295 (94 / 201)", "209 (67 / 142)", "imbalanced"],
    ["5-year binary", "202 (155 / 47)", "n/a", "too imbalanced"],
    ["Cox loss", "462 (162 events)", "325 (120)", "keeps censored; more complex"],
  ], { x: 6.7, y: 1.95, w: 6.13, colW: [1.85, 1.45, 1.28, 1.55], rowH: 0.52, fontSize: 12, hiRows: [0], boldRows: [0] });
  panel(s, X0, 5.2, CW, 1.35, "Note panel");
  text(s, [
    { text: "Proposed: ", options: { bold: true, color: C.accent1 } },
    { text: "3-year binary survival, copied to every patch (died within 3 years vs. survived beyond).", options: { breakLine: true } },
    { text: "Caution: ", options: { bold: true, color: C.accent4 } },
    { text: "median follow-up is 21.6 months and 300 of 462 patients are censored, so binary labels drop patients lost before 3 years.", options: {} },
  ], { x: X0 + 0.3, y: 5.3, w: CW - 0.6, h: 1.2, fontSize: 16, paraSpaceAfter: 4 });
}

// ===== 6. Evaluation and rules
{
  const s = slideOf("CONTENT", "Evaluation and Pre-set Rules", "We evaluate at patch and slide level with confidence intervals. The rules are fixed before running, so results cannot steer the settings. Because there are only nine EGFR-positive test patients, the first stage is a pilot on the fixed split, and repeated cross-validation is used only for promising arms.");
  head(s, "Evaluation", X0, 1.5, 5.8, 20);
  text(s, [
    { text: "Patch-level AUC and PR-AUC", options: { bullet: true, breakLine: true } },
    { text: "Slide-level AUC (MEAN and MAX aggregation)", options: { bullet: true, breakLine: true } },
    { text: "Precision / recall at a validation-chosen threshold", options: { bullet: true, breakLine: true } },
    { text: "Patient-level bootstrap 95% confidence intervals", options: { bullet: true } },
  ], { x: X0, y: 2.1, w: 5.8, h: 2.8, fontSize: 18, paraSpaceAfter: 10 });
  head(s, "Rules fixed before running", 6.8, 1.5, 6.0, 20);
  text(s, [
    { text: "Test set untouched until the end", options: { bullet: true, breakLine: true } },
    { text: "Checkpoint and threshold chosen on validation only", options: { bullet: true, breakLine: true } },
    { text: "Frozen backbone is the main result; fine-tuning is secondary", options: { bullet: true, breakLine: true } },
    { text: "Survival label fixed first (3-year binary)", options: { bullet: true } },
  ], { x: 6.8, y: 2.1, w: 6.0, h: 2.8, fontSize: 18, paraSpaceAfter: 10 });
  panel(s, X0, 5.0, CW, 1.5, "Pilot panel");
  text(s, [
    { text: "Pilot first: ", options: { bold: true, color: C.accent1 } },
    { text: "4 runs on the fixed split (about 20–30 GPU-hours, rough estimate), then repeated patient-level cross-validation only for promising arms (about 5× the cost).", options: {} },
  ], { x: X0 + 0.3, y: 5.2, w: CW - 0.6, h: 1.2, fontSize: 18 });
}

// ===== 7. Decisions
{
  const s = slideOf("CONTENT", "Decisions Needed", "I would like your guidance on three decisions: which genes to include, whether to start with a three-year binary survival label, and how strong the pilot signal must be before we invest in repeated cross-validation. I am also waiting for the authors' model file, which may refine the DeepPATHO-style model.");
  const cards = [
    ["Gene scope", "EGFR only, or add STK11 / KRAS / TP53 to test generalization across genes?"],
    ["Survival label", "Start with 3-year binary (balanced, simple)? Add a Cox loss later?"],
    ["Cross-validation budget", "How strong must the pilot signal be before investing in repeated CV (about 5× the cost)?"],
  ];
  const w = 3.95;
  cards.forEach((c, i) => {
    const x = X0 + i * (w + 0.24);
    panel(s, x, 1.55, w, 3.3, "Decision " + (i + 1));
    circleNum(s, i + 1, x + 0.3, 1.8, 0.55);
    text(s, c[0], { x: x + 1.0, y: 1.82, w: w - 1.25, h: 0.55, fontSize: 20, bold: true, color: C.accent1, valign: "middle" });
    text(s, c[1], { x: x + 0.3, y: 2.7, w: w - 0.6, h: 2.4, fontSize: 19 });
  });
  panel(s, X0, 5.2, CW, 1.2, "Pending panel");
  text(s, [
    { text: "Pending: ", options: { bold: true, color: C.accent1 } },
    { text: "the authors' model file (architecture and hyperparameters) may refine the DeepPATHO-style model.", options: {} },
  ], { x: X0 + 0.3, y: 5.3, w: CW - 0.6, h: 1.0, fontSize: 18, valign: "middle" });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
