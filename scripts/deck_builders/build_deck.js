const SK = "/home/hailey/.claude/skills/synced/ea1cab51-c2e7-4a42-9aed-e57b1fb2e333_22b1469b-0ecb-4d9c-a96e-76ffd9257629/pptx";
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const SCRIPTS = require("./scripts_data.js");

const OUT = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5, same as the reference deck
pres.title = "DeepPATHO Paper Study";
pres.author = "Heejae Kwon";

// ---- theme: palette taken from the reference deck (maroon / burgundy on white)
const THEME = {
  name: "DeepPATHO Lab Meeting",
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
const HEX = THEME.colors; // hex-only options (tables, charts, slide numbers)
const PAPER = "Evidential deep learning-based ALK-expression screening using H&E-stained histopathological images";

// ---- layouts (the "frame" of the reference deck)
const NAME = {
  text: { text: "Heejae Kwon", options: { x: 0.5, y: 6.92, w: 3.5, h: 0.45, fontFace: "Times New Roman", fontSize: 14, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true } },
};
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
    { text: { text: PAPER, options: { x: 5.9, y: 6.95, w: 7.0, h: 0.35, fontSize: 10, color: C.text1, align: "right", margin: 0, valign: "middle", isTextBox: true } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.45, w: 11.5, h: 2.4, fontSize: 40, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 1.4, y: 4.35, w: 10.5, h: 1.9, fontSize: 20, color: C.text1, align: "center", valign: "top", margin: 0 }, text: "" } },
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

// ---- helpers
const X0 = 0.5, CW = 12.33; // content left edge / width
const T = { color: C.text1, fontSize: 15, valign: "top", margin: 0, isTextBox: true };
function text(slide, s, o) { slide.addText(s, Object.assign({}, T, o)); }
function head(slide, s, x, y, w, size) { text(slide, s, { x, y, w, h: 0.4, fontSize: size || 18, bold: true, color: C.accent1 }); }
function panel(slide, x, y, w, h, name) {
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, line: { color: C.accent6, width: 1 }, objectName: name || "Panel" });
}
function circleNum(slide, n, x, y, d) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0.5 }, objectName: "Number " + n });
  slide.addText(String(n), { x, y, w: d, h: d, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true });
}
function box(slide, s, x, y, w, h, o) {
  o = o || {};
  const filled = !!o.filled;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08,
    fill: { color: filled ? C.accent1 : C.background1 },
    line: { color: C.accent1, width: 1.5 }, objectName: o.name || "Box",
  });
  slide.addText(s, { x: x + 0.08, y, w: w - 0.16, h, align: "center", valign: "middle", fontSize: o.size || 14, bold: !!o.bold, color: filled ? C.background1 : C.text1, margin: 0, isTextBox: true });
}
function arrow(slide, x, y, w, h) {
  slide.addShape(pres.shapes.LINE, { x, y, w, h, line: { color: C.accent2, width: 2, endArrowType: "triangle" }, objectName: "Arrow" });
}
function table(slide, rows, o) {
  const hdr = (s) => ({ text: s, options: { bold: true, color: "FFFFFF", fill: { color: HEX.accent1 }, fontSize: 14, valign: "middle" } });
  const body = rows.slice(1).map((r, i) => r.map((c, j) => ({
    text: String(c),
    options: { bold: j === 0, color: HEX.dk1, fill: { color: i % 2 === 0 ? "F9FAFB" : "FFFFFF" }, fontSize: o.fontSize || 13, valign: "middle" },
  })));
  slide.addTable([rows[0].map(hdr)].concat(body), {
    x: o.x, y: o.y, w: o.w, colW: o.colW, rowH: o.rowH,
    border: { type: "solid", pt: 1, color: HEX.accent6 }, margin: [0.04, 0.1, 0.04, 0.1],
  });
}
const chartFonts = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  catAxisLabelColor: HEX.accent5, valAxisLabelColor: HEX.accent5, dataLabelColor: HEX.dk1, titleColor: HEX.accent1,
  valGridLine: { color: HEX.accent6, size: 0.75 }, catGridLine: { style: "none" }, showLegend: false,
};

let n = 0;
function slideOf(layout, section) {
  const s = pres.addSlide({ masterName: layout, sectionTitle: section });
  s.addNotes(SCRIPTS[n].en);
  const title = SCRIPTS[n].title;
  n++;
  s.addText(title, { placeholder: "title" });
  return s;
}

// ========== 1. Title
pres.addSection({ title: "Introduction" });
{
  const s = slideOf("TITLE_SLIDE", "Introduction");
  s.addText("Method, Repository Gaps, and Implications for EGFR Generalization", { placeholder: "subtitle" });
  text(s, "Kosaraju et al., npj Digital Medicine 8:610 (2025)", { x: 1.4, y: 5.35, w: 10.5, h: 0.4, fontSize: 16, color: C.accent5, align: "center" });
}

// ========== 2. Why this paper
{
  const s = slideOf("CONTENT", "Introduction");
  panel(s, X0, 1.5, 5.7, 5.0, "Question panel");
  head(s, "Our research question", X0 + 0.3, 1.75, 5.1);
  text(s, "Does DeepPATHO's method, developed for ALK, also work for other gene mutations (starting with EGFR) on public TCGA-LUAD?", { x: X0 + 0.3, y: 2.3, w: 5.1, h: 2.0, fontSize: 22, bold: true });
  text(s, [
    { text: "The paper's training data and weights are not public.", options: { breakLine: true } },
    { text: "So this is a generalization study, not an exact reproduction.", options: {} },
  ], { x: X0 + 0.3, y: 4.45, w: 5.1, h: 1.8, fontSize: 18, color: C.accent5 });
  head(s, "Outline", 6.75, 1.5, 6.0);
  const items = [
    "Background and framework", "Data and model architecture", "Training and slide-level MIL",
    "Results and interpretation", "Critical reading", "Public GitHub vs. the paper", "Implications and next steps",
  ];
  items.forEach((t, i) => {
    const y = 2.1 + i * 0.64;
    circleNum(s, i + 1, 6.75, y, 0.44);
    text(s, t, { x: 7.4, y, w: 5.4, h: 0.44, fontSize: 18, valign: "middle" });
  });
}

// ========== 3. Background
pres.addSection({ title: "Background" });
{
  const s = slideOf("CONTENT", "Background");
  const labels = ["H&E slide", "AI pre-screening", "ALK-positive candidates", "Confirmatory test\n(FISH / CDx IHC)", "ALK-targeted therapy"];
  const w = 2.2, gap = 0.3325;
  labels.forEach((t, i) => {
    const x = X0 + i * (w + gap);
    box(s, t, x, 1.55, w, 1.1, { filled: i === 1, bold: i === 1, size: 15, name: "Flow " + (i + 1) });
    if (i < labels.length - 1) arrow(s, x + w + 0.03, 2.1, gap - 0.06, 0);
  });
  const stats = [
    ["≤5%", "of NSCLC carry ALK rearrangement (paper: “up to 5%”)"],
    ["~95%", "of confirmatory tests are negative, an unnecessary cost"],
    ["~70%", "of patients are diagnosed at an advanced stage, with limited tissue"],
  ];
  const sw = 3.95;
  stats.forEach((st, i) => {
    const x = X0 + i * (sw + 0.24);
    panel(s, x, 3.0, sw, 2.2, "Stat " + (i + 1));
    text(s, st[0], { x: x + 0.25, y: 3.1, w: sw - 0.5, h: 1.0, fontSize: 54, bold: true, color: C.accent1, valign: "middle" });
    text(s, st[1], { x: x + 0.25, y: 4.15, w: sw - 0.5, h: 0.95, fontSize: 15 });
  });
  text(s, [
    { text: "AI pre-screens candidates; it does not replace confirmatory tests. ", options: { bold: true } },
    { text: "For screening, recall matters most: a missed positive never reaches confirmation.", options: {} },
  ], { x: X0, y: 5.55, w: CW, h: 1.0, fontSize: 18 });
}

// ========== 4. Framework
{
  const s = slideOf("CONTENT", "Background");
  const steps = [
    "Whole slide image (WSI)",
    "Patch extraction\n20x local + 5x global\n256×256, same center",
    "DeepPATHO\ninstance-level backbone",
    "Patch score\nand embedding",
    "MIL aggregation",
    "Slide score\nPr(ALK+ | WSI)",
  ];
  const w = 1.85, gap = 0.246;
  steps.forEach((t, i) => {
    const x = X0 + i * (w + gap);
    box(s, t, x, 1.55, w, 1.4, { filled: i === 2, bold: i === 2, size: 14, name: "Step " + (i + 1) });
    if (i < steps.length - 1) arrow(s, x + w + 0.02, 2.25, gap - 0.04, 0);
  });
  const x3 = X0 + 2 * (w + gap);
  arrow(s, x3 + w / 2, 2.98, 0, 0.5);
  box(s, "PATHO-CAM\nmorphological evidence", x3 - 0.2, 3.5, w + 0.4, 1.0, { size: 14, name: "PATHO-CAM" });
  panel(s, 7.4, 3.35, 5.43, 1.4, "Claim panel");
  text(s, [
    { text: "Claimed novelty: ", options: { bold: true, color: C.accent1 } },
    { text: "the patch-level backbone. The MIL methods (MAX, MEAN, RF, HipoMap, CAMIL) already existed.", options: {} },
  ], { x: 7.65, y: 3.5, w: 4.95, h: 1.15, fontSize: 16 });
  panel(s, X0, 5.0, CW, 1.5, "Evaluation panel");
  text(s, [
    { text: "Two evaluation levels", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "Patch AUC: every patch of an ALK-positive slide is assumed positive (label broadcasting).", options: { bullet: true, breakLine: true } },
    { text: "Slide AUC: patch outputs aggregated by MIL, one score per slide.", options: { bullet: true } },
  ], { x: X0 + 0.3, y: 5.12, w: CW - 0.6, h: 1.3, fontSize: 16, paraSpaceAfter: 4 });
}

// ========== 5. Data
{
  const s = slideOf("CONTENT", "Background");
  table(s, [
    ["Dataset", "Role", "ALK+ / ALK−", "Specimen", "Public"],
    ["SMC (+) / GNUH (−)", "Development, cross-validation", "158 / 130", "Resection", "No"],
    ["SMC", "Independent test", "26 / 66", "Biopsy", "No"],
    ["CGNUH", "External test", "5 / 5", "Resection and biopsy", "No"],
    ["TCGA-LUAD", "External test", "4 / 324", "Resection", "Yes"],
  ], { x: X0, y: 1.5, w: CW, colW: [3.0, 3.6, 2.0, 2.6, 1.13], rowH: 0.56, fontSize: 14 });
  const notes = [
    ["≈55% vs ≤5%", "ALK+ share in the development set (158 / 288) vs. real-world prevalence"],
    ["~10,000", "patches per slide (≥20% tissue), Aperio AT2 scanner at 40x"],
    ["TCGA only", "is public, so the paper's training data cannot be reused"],
  ];
  const nw = 3.95;
  notes.forEach((t, i) => {
    const x = X0 + i * (nw + 0.24);
    panel(s, x, 4.6, nw, 1.9, "Note " + (i + 1));
    text(s, t[0], { x: x + 0.25, y: 4.72, w: nw - 0.5, h: 0.7, fontSize: 28, bold: true, color: C.accent1, valign: "middle" });
    text(s, t[1], { x: x + 0.25, y: 5.5, w: nw - 0.5, h: 0.9, fontSize: 15 });
  });
}

// ========== 6. Architecture
pres.addSection({ title: "Method" });
{
  const s = slideOf("CONTENT", "Method");
  box(s, "20x local\npatch", X0, 1.95, 1.6, 1.0, { size: 15, name: "Input 20x" });
  box(s, "5x global\npatch", X0, 4.05, 1.6, 1.0, { size: 15, name: "Input 5x" });
  box(s, "Dilated stem\n+ Inception A–E", 2.6, 1.95, 2.5, 1.0, { size: 15, name: "Tower local" });
  box(s, "Dilated stem\n+ Inception A–E", 2.6, 4.05, 2.5, 1.0, { size: 15, name: "Tower global" });
  arrow(s, X0 + 1.6, 2.45, 0.5, 0); arrow(s, X0 + 1.6, 4.55, 0.5, 0);
  arrow(s, 5.1, 2.45, 0.8, 0); arrow(s, 5.1, 4.55, 0.8, 0);
  box(s, "Multi-Magnification\nAttention (MMA)\n\nglobal ↔ local\nattention exchange", 5.9, 1.6, 2.3, 3.8, { filled: true, bold: true, size: 17, name: "MMA" });
  arrow(s, 8.2, 3.5, 0.4, 0);
  box(s, "Concatenate\nR_L, R_G\n+ A_L, A_G", 8.6, 2.85, 1.7, 1.3, { size: 14, name: "Concat" });
  arrow(s, 10.3, 3.5, 0.4, 0);
  box(s, "Flatten →\nDense 1024 →\nsigmoid", 10.7, 2.85, 2.13, 1.3, { size: 14, name: "Head" });
  text(s, [
    { text: "5x field is 4× wider = 16 local (20x) patches", options: { bullet: true, breakLine: true } },
    { text: "Dilation rate 2×2; five Inception modules (A–E); output: ALK+ probability per patch", options: { bullet: true } },
  ], { x: X0, y: 5.75, w: CW, h: 0.9, fontSize: 16, paraSpaceAfter: 4 });
}

// ========== 7. MMA
{
  const s = slideOf("CONTENT", "Method");
  panel(s, X0, 1.5, 6.5, 5.0, "Equation panel");
  head(s, "Equations (1)–(5)", X0 + 0.3, 1.65, 5.9, 18);
  const eq = [
    ["(1)", "A^{q|k|v} = ReLU( A ⊗ W^{q|k|v} ),  W: 1×1 conv"],
    ["(2)", "G = (A_G^k)ᵀ · A_G^q     global attention"],
    ["(3)", "L = (A_L^k)ᵀ · A_L^q     local attention"],
    ["sync", "G: center crop + upsample;  L: avg-pool + zero-pad"],
    ["(4)", "R_L = ReLU( A_L^v ⊗ G )"],
    ["(5)", "R_G = ReLU( A_G^v ⊗ L )"],
  ];
  eq.forEach((e, i) => {
    const y = 2.2 + i * 0.7;
    text(s, e[0], { x: X0 + 0.3, y, w: 0.7, h: 0.55, fontSize: 16, bold: true, color: C.accent1, valign: "middle" });
    text(s, e[1], { x: X0 + 1.05, y, w: 5.3, h: 0.55, fontSize: 16, fontFace: "Cambria", valign: "middle" });
  });
  head(s, "Each magnification borrows the other's attention", 7.3, 1.5, 5.5, 18);
  box(s, "Global (5x)\nattention G", 7.3, 2.2, 2.0, 1.0, { size: 14, name: "G" });
  arrow(s, 9.3, 2.7, 0.5, 0);
  box(s, "crop + upsample\n→ gates local value", 9.8, 2.2, 3.03, 1.0, { filled: true, size: 14, bold: true, name: "G gate" });
  box(s, "Local (20x)\nattention L", 7.3, 3.7, 2.0, 1.0, { size: 14, name: "L" });
  arrow(s, 9.3, 4.2, 0.5, 0);
  box(s, "avg-pool + zero-pad\n→ gates global value", 9.8, 3.7, 3.03, 1.0, { filled: true, size: 14, bold: true, name: "L gate" });
  text(s, "Why a center crop? The 20x patch is the central quarter of the 5x field (b = 5/20).", { x: 7.3, y: 5.15, w: 5.5, h: 1.2, fontSize: 16 });
}

// ========== 8. Training
{
  const s = slideOf("CONTENT", "Method");
  const rows = [
    ["Loss", "binary cross-entropy, sigmoid output"],
    ["Tuning", "grid search (SGD / Adam, learning rate, λ) on validation loss → lr 1e-5, λ 0.85"],
    ["Magnification", "20x + 5x chosen (40x + 5x only ≈1.2% higher, costlier)"],
    ["Protocol", "from scratch, 8× A100, 20 repeated 80/20 splits"],
    ["Ensemble", "average of k models with random initialization"],
  ];
  rows.forEach((r, i) => {
    const y = 1.55 + i * 0.98;
    text(s, r[0], { x: X0, y, w: 1.8, h: 0.8, fontSize: 18, bold: true, color: C.accent1 });
    text(s, r[1], { x: X0 + 1.85, y, w: 4.5, h: 0.9, fontSize: 16 });
  });
  s.addChart(pres.charts.LINE, [{ name: "Patch AUC", labels: ["k = 0 (single)", "k = 5", "k = 10", "k = 15"], values: [0.904, 0.911, 0.922, 0.921] }], Object.assign({}, chartFonts, {
    x: 7.0, y: 1.5, w: 5.83, h: 4.2, chartColors: [HEX.accent1], lineSize: 3, lineDataSymbolSize: 10,
    showValue: true, dataLabelPosition: "t", dataLabelFormatCode: "0.000", dataLabelFontSize: 13,
    catAxisLabelFontSize: 13, valAxisLabelFontSize: 12, valAxisMinVal: 0.89, valAxisMaxVal: 0.93, valAxisMajorUnit: 0.01, valAxisLabelFormatCode: "0.00",
    showTitle: true, title: "Patch AUC vs. ensemble size", titleFontSize: 15,
  }));
  text(s, [
    { text: "Headline AUC 0.922 = 10-model ensemble; ", options: { bold: true } },
    { text: "a single model reaches 0.904 (Supplementary Note 4).", options: {} },
  ], { x: 7.0, y: 5.85, w: 5.83, h: 0.8, fontSize: 15 });
}

// ========== 9. MIL
{
  const s = slideOf("CONTENT", "Method");
  table(s, [
    ["Method", "What is aggregated", "Extra training", "Slide AUC", "Role in the paper"],
    ["MAX", "highest patch score", "No", "0.826", "Highest recall; sensitive to a few false patches"],
    ["MEAN", "mean patch score", "No", "0.855", "Simple baseline"],
    ["RF", "histogram features of patch scores", "Yes", "0.942", "Learns the score distribution"],
    ["HipoMap", "top-50 patch maps → small CNN", "Yes", "0.958", "Best precision/recall balance"],
    ["CAMIL", "top-150 patch embeddings (1024-d)", "Yes", "0.962", "Best CV AUC; recall 0.923 on biopsy"],
  ], { x: X0, y: 1.5, w: CW, colW: [1.6, 3.9, 1.6, 1.4, 3.83], rowH: 0.62, fontSize: 14 });
  text(s, [
    { text: "Why MAX for screening: ", options: { bold: true, color: C.accent1 } },
    { text: "in practice a slide is called ALK-positive even if only a few tumor cells stain positive, so one positive region is enough.", options: {} },
  ], { x: X0, y: 5.55, w: CW, h: 0.8, fontSize: 17 });
  text(s, "Slide AUC for DeepPATHO, cross-validation, 20 repeats (Supplementary Table S1).", { x: X0, y: 6.35, w: CW, h: 0.35, fontSize: 12, color: C.accent5 });
}

// ========== 10. Patch-level results
pres.addSection({ title: "Results" });
{
  const s = slideOf("CONTENT", "Results");
  const labels = ["DenseNet121", "ResNetV2", "MobileNetV2", "InceptionV3", "CATNet", "Deep-Hipo", "DeepPATHO"];
  const vals = [0.651, 0.698, 0.733, 0.756, 0.758, 0.807, 0.922];
  s.addChart(pres.charts.BAR, [{ name: "Patch AUC", labels, values: vals }], Object.assign({}, chartFonts, {
    x: X0, y: 1.5, w: 8.2, h: 5.0, barDir: "col", chartColors: ["9CA3AF", "9CA3AF", "9CA3AF", "9CA3AF", "9CA3AF", "9CA3AF", HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 13,
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
    barGapWidthPct: 40, showTitle: true, title: "Patch-level AUC, cross-validation (20 repeats)", titleFontSize: 15,
  }));
  text(s, "0.922", { x: 9.1, y: 1.6, w: 3.7, h: 1.2, fontSize: 72, bold: true, color: C.accent1, valign: "middle" });
  text(s, "vs. 0.807 for the next best model (+14%), Wilcoxon p = 4e-5", { x: 9.1, y: 2.85, w: 3.7, h: 1.0, fontSize: 16 });
  panel(s, 9.1, 4.2, 3.73, 2.3, "Caution panel");
  text(s, [
    { text: "Read with care", options: { bold: true, color: C.accent4, breakLine: true } },
    { text: "10-model ensemble value (single model: 0.904)", options: { bullet: true, breakLine: true } },
    { text: "Test slides share hospitals with training data", options: { bullet: true } },
  ], { x: 9.3, y: 4.35, w: 3.35, h: 2.05, fontSize: 16, paraSpaceAfter: 6 });
}

// ========== 11. External validation
{
  const s = slideOf("CONTENT", "Results");
  table(s, [
    ["Dataset", "ALK+ / ALK−", "Outcome (best MIL)", "How to read it"],
    ["SMC biopsy", "26 / 66", "MAX: recall 1.00; 2 false positives (ROS1 cases)", "Closest to clinical use"],
    ["CGNUH", "5 / 5", "MAX / HipoMap: recall 1.0; 1 false positive each", "Only 10 slides"],
    ["TCGA-LUAD", "4 / 324", "HipoMap / MAX: 3 of 4 detected; 0 false positives", "Weighted metrics dominated by 324 negatives"],
  ], { x: X0, y: 1.5, w: CW, colW: [2.2, 1.9, 4.6, 3.63], rowH: 0.75, fontSize: 14 });
  panel(s, X0, 4.85, CW, 1.65, "Baseline panel");
  text(s, [
    { text: "Baseline backbones were near chance on TCGA ", options: { bold: true, color: C.accent1 } },
    { text: "(e.g., Inception v3 slide AUC 0.36–0.49, Supplementary Table S4), while DeepPATHO reached 0.897–0.999.", options: { breakLine: true } },
    { text: "With four positives, one slide changes recall by 25 points, so these numbers cannot establish generalization.", options: {} },
  ], { x: X0 + 0.3, y: 5.0, w: CW - 0.6, h: 1.4, fontSize: 17, paraSpaceAfter: 6 });
}

// ========== 12. PATHO-CAM
{
  const s = slideOf("CONTENT", "Results");
  box(s, "Feature maps A^k\n(local attention block)", X0, 1.55, 5.3, 1.0, { size: 15, name: "Step 1" });
  arrow(s, X0 + 2.65, 2.58, 0, 0.4);
  box(s, "α^k = Σ ReLU( ∂P_ALK+ / ∂A^k_ij )", X0, 3.0, 5.3, 1.0, { size: 16, name: "Step 2" });
  arrow(s, X0 + 2.65, 4.03, 0, 0.4);
  box(s, "I = Σ_k α^k · A^k   →   heat map", X0, 4.45, 5.3, 1.0, { filled: true, bold: true, size: 16, name: "Step 3" });
  text(s, "Eq. (6)–(7). P_ALK+ is the patch score before the sigmoid.", { x: X0, y: 5.65, w: 5.3, h: 0.7, fontSize: 14, color: C.accent5 });
  head(s, "What the top patches showed", 6.3, 1.5, 6.5, 18);
  text(s, [
    { text: "Higher association: tumor-cell regions; non-inflamed fibrotic stroma", options: { bullet: true, breakLine: true } },
    { text: "Lower: hepatoid-feature tumors, inflammatory or loose stroma, extracellular mucin", options: { bullet: true, breakLine: true } },
    { text: "Heat maps vs. IHC (Fig. 4): qualitative agreement", options: { bullet: true } },
  ], { x: 6.3, y: 2.0, w: 6.5, h: 2.4, fontSize: 17, paraSpaceAfter: 8 });
  panel(s, 6.3, 4.55, 6.53, 1.9, "Limitation panel");
  text(s, [
    { text: "Limitation", options: { bold: true, color: C.accent4, breakLine: true } },
    { text: "The authors state the interpretation “remains qualitative”; figures show top patches of ALK-positive slides only.", options: {} },
  ], { x: 6.55, y: 4.7, w: 6.05, h: 1.6, fontSize: 16, paraSpaceAfter: 4 });
}

// ========== 13. Critical reading
pres.addSection({ title: "Critical reading" });
{
  const s = slideOf("CONTENT", "Critical reading");
  const hw = 6.05;
  panel(s, X0, 1.5, hw, 5.0, "Shown panel");
  head(s, "What the paper shows", X0 + 0.3, 1.65, hw - 0.6, 20);
  text(s, [
    { text: "Higher AUC than six backbones under the same conditions (20 repeats)", options: { bullet: true, breakLine: true } },
    { text: "Recall 1.0 on an independent biopsy set (26 ALK+)", options: { bullet: true, breakLine: true } },
    { text: "MAX aggregation fits the screening goal", options: { bullet: true, breakLine: true } },
    { text: "Heat maps consistent with known ALK morphology", options: { bullet: true } },
  ], { x: X0 + 0.3, y: 2.3, w: hw - 0.6, h: 4.0, fontSize: 19, paraSpaceAfter: 14 });
  const x2 = X0 + hw + 0.23;
  panel(s, x2, 1.5, hw, 5.0, "Concerns panel");
  head(s, "Open concerns", x2 + 0.3, 1.65, hw - 0.6, 20);
  text(s, [
    { text: "External sets are tiny (5 / 5 and 4 / 324)", options: { bullet: true, breakLine: true } },
    { text: "Headline AUC is a 10-model ensemble", options: { bullet: true, breakLine: true } },
    { text: "Development prevalence ≈55% vs. ≤5% real", options: { bullet: true, breakLine: true } },
    { text: "Positives from SMC, negatives from GNUH: site differences could be learned", options: { bullet: true, breakLine: true } },
    { text: "No MMA-removed ablation found; training data not shared", options: { bullet: true } },
  ], { x: x2 + 0.3, y: 2.3, w: hw - 0.6, h: 4.0, fontSize: 19, paraSpaceAfter: 12 });
}

// ========== 14. GitHub vs paper
pres.addSection({ title: "Repository" });
{
  const s = slideOf("CONTENT", "Repository");
  table(s, [
    ["Item", "Paper", "Public repository"],
    ["Depth", "Inception A, B, C, D, E", "A, B, D, E only (C commented out); 15×15×192 map"],
    ["Two-scale coupling", "Q/K/V attention, multiplicative gating (Eq. 1–5)", "Keras Attention + fixed blend 0.2/0.8, 0.3/0.7"],
    ["Upscale / downscale", "crop + upsample, avg-pool + zero-pad", "center-pixel copy / identity (by code reading)"],
    ["Head", "Flatten → Dense 1024 → sigmoid", "GAP → Dense 4096 → 1024 → 152 → sigmoid"],
    ["Optimizer", "lr 1e-5, “λ 0.85”", "Nadam, lr 1e-3, β₁ 0.85"],
    ["Data scale", "~10,000 patches/slide, ~18M", "~149k hard-coded (“ALK sample”)"],
    ["Baselines", "all trained from scratch", "Models.py loads ImageNet weights"],
  ], { x: X0, y: 1.45, w: CW, colW: [2.4, 4.6, 5.33], rowH: 0.55, fontSize: 13 });
  text(s, [
    { text: "Missing from the repo: ", options: { bold: true, color: C.accent1 } },
    { text: "data preparation and tiling, preprocessing, MIL, PATHO-CAM, evaluation, pretrained weights (README: “architecture only … version 2”).", options: {} },
  ], { x: X0, y: 6.0, w: CW, h: 0.8, fontSize: 15 });
}

// ========== 15. Correspondence
{
  const s = slideOf("CONTENT", "Repository");
  const cols = [
    ["Fixed by the authors", [
      "Missing downscale.py added",
      "Training script updated to unpack the three outputs of DeepPATHO.bulid()",
      "Reshape 4×4×192 → 15×15×192 (shallower public build)",
    ]],
    ["Our PR #1 (open since 09-24)", [
      "Generator names, typos, sys.path, deprecated Keras call",
      "Upstream main still contains these problems",
      "README is still two lines",
    ]],
    ["Still open", [
      "Which model produced the paper's results? A deeper 4×4×192 version was mentioned, but C and E are stride 1, so 15→4 is unexplained",
      "Intent of upscale / downscale",
      "Hyperparameters; pretrained weights",
    ]],
  ];
  const cw = 3.95;
  cols.forEach((c, i) => {
    const x = X0 + i * (cw + 0.24);
    panel(s, x, 1.5, cw, 4.0, "Column " + (i + 1));
    head(s, c[0], x + 0.25, 1.65, cw - 0.5, 18);
    text(s, c[1].map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < c[1].length - 1 } })), { x: x + 0.25, y: 2.25, w: cw - 0.5, h: 3.2, fontSize: 16, paraSpaceAfter: 10 });
  });
  text(s, [
    { text: "Planned request: ", options: { bold: true, color: C.accent1 } },
    { text: "model code matching the weights, input preprocessing, TensorFlow/Keras version, and the weights (or the version-2 timeline).", options: {} },
  ], { x: X0, y: 5.75, w: CW, h: 0.9, fontSize: 17 });
}

// ========== 16. Implications
pres.addSection({ title: "Our study" });
{
  const s = slideOf("CONTENT", "Our study");
  text(s, [
    { text: "ALK is not reproducible with our labels. ", options: { bold: true, color: C.accent1 } },
    { text: "TCGA-LUAD has exactly 5 EML4-ALK fusions (the paper's cases); our label file's ALK column (34) is point mutations, with no overlap.", options: { breakLine: true } },
    { text: "Expectations for FFPE. ", options: { bold: true, color: C.accent1 } },
    { text: "Coudray 2018: EGFR AUC 0.826 on frozen TCGA slides (CI 0.63–0.98) vs. 0.687 on FFPE (CI 0.55–0.81).", options: { breakLine: true } },
    { text: "So far: no EGFR signal learned from scratch. ", options: { bold: true, color: C.accent1 } },
    { text: "Training AUC reaches 0.88 while validation stays near 0.45.", options: {} },
  ], { x: X0, y: 1.5, w: 5.9, h: 5.1, fontSize: 18, paraSpaceAfter: 12 });
  s.addChart(pres.charts.BAR, [{ name: "Slide AUC", labels: ["Inception v3 (scratch)", "Twin-Inception + MMA (scratch)", "Inception v3 (ImageNet)", "Phikon-v2 + MMA (frozen)", "UNI + MMA (frozen)"], values: [0.410, 0.467, 0.504, 0.567, 0.615] }], Object.assign({}, chartFonts, {
    x: 6.6, y: 1.5, w: 6.23, h: 4.2, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [HEX.accent1, HEX.accent1, HEX.accent3, HEX.accent3, HEX.accent3],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 13,
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
    barGapWidthPct: 40, showTitle: true, title: "EGFR slide-level AUC (same split)", titleFontSize: 15,
  }));
  text(s, [
    { text: "Maroon = trained from scratch, navy = pretrained backbone. AUC 0.5 = chance. ", options: {} },
    { text: "One split, 9 EGFR+ test patients: differences are not statistically supported. Pooled UNI features with CV: 0.687 [0.61–0.78].", options: { bold: true } },
  ], { x: 6.6, y: 5.8, w: 6.23, h: 1.0, fontSize: 13 });
}

// ========== 17. Next steps
{
  const s = slideOf("CONTENT", "Our study");
  const steps = [
    "Get the exact model, hyperparameters and, if possible, weights from the authors",
    "Rebase PR #1 on the latest main; offer a README",
    "Fair comparison: from-scratch Inception v3 vs. DeepPATHO-style, plus a 20x-only ablation; repeated patient-level CV with CIs",
    "Test the frozen-section slides (250 downloaded) for EGFR",
    "If weights arrive: reproduce the paper's TCGA test (4 ALK+ DX slides)",
  ];
  steps.forEach((t, i) => {
    const y = 1.55 + i * 1.0;
    circleNum(s, i + 1, X0, y + 0.1, 0.5);
    text(s, t, { x: X0 + 0.75, y, w: 7.0, h: 0.9, fontSize: 17, valign: "middle" });
  });
  panel(s, 8.7, 1.5, 4.13, 5.0, "Decisions panel");
  head(s, "For your input", 8.95, 1.65, 3.6, 20);
  text(s, [
    { text: "Genes: EGFR only, or add STK11 / KRAS / TP53?", options: { bullet: true, breakLine: true } },
    { text: "Which DeepPATHO version to implement: paper text or public build?", options: { bullet: true, breakLine: true } },
    { text: "Compute budget for repeated cross-validation", options: { bullet: true } },
  ], { x: 8.95, y: 2.3, w: 3.65, h: 4.0, fontSize: 17, paraSpaceAfter: 12 });
}

// ========== 18. Questions
{
  const s = slideOf("TITLE_SLIDE", "Our study");
  s.addText("Gene scope  ·  DeepPATHO version  ·  Compute budget", { placeholder: "subtitle" });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, "slides:", n);
})();
