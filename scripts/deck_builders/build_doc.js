const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, BorderStyle, LevelFormat, ImageRun, Footer, PageNumber,
} = require("docx");

const OUT = process.argv[2];
const MAROON = "800000", INK = "1F2937", GRAY = "6B7280", LINE = "E5E7EB", PANEL = "F9FAFB", TINT = "FDF2F4";
const FONT = { ascii: "Calibri", hAnsi: "Calibri", eastAsia: "Malgun Gothic", cs: "Calibri" };
const W = 9026; // A4 with 1" margins, in DXA

// "**bold** normal" -> runs
function runs(str, base = {}) {
  return str.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((s) =>
    s.startsWith("**")
      ? new TextRun({ text: s.slice(2, -2), bold: true, font: FONT, ...base })
      : new TextRun({ text: s, font: FONT, ...base }));
}
const para = (s, o = {}) => new Paragraph({ children: runs(s, o.run || {}), spacing: { after: o.after ?? 120, line: 300 }, alignment: o.align, keepNext: o.keepNext });
const bullet = (s, o = {}) => new Paragraph({ children: runs(s, o.run || {}), numbering: { reference: "bullets", level: 0 }, spacing: { after: 70, line: 290 } });
const numbered = (s) => new Paragraph({ children: runs(s), numbering: { reference: "numbers", level: 0 }, spacing: { after: 110, line: 300 } });
const h1 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: s, font: FONT })], keepNext: true });
const h2 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: s, font: FONT })], keepNext: true });

const border = { style: BorderStyle.SINGLE, size: 4, color: LINE };
const borders = { top: border, bottom: border, left: border, right: border };
function cell(text, width, o = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA }, borders,
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 70, bottom: 70, left: 110, right: 110 },
    verticalAlign: "center",
    children: [new Paragraph({
      alignment: o.align || AlignmentType.LEFT,
      keepNext: !!o.keepNext,
      children: runs(text, { size: 19, color: o.color || INK, bold: o.bold }),
    })],
  });
}
function table(headers, rows, widths, o = {}) {
  const head = new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, widths[i], { keepNext: true, fill: MAROON, color: "FFFFFF", bold: true, align: i > 0 && o.centerNum ? AlignmentType.CENTER : AlignmentType.LEFT })) });
  const body = rows.map((r, ri) => new TableRow({
    cantSplit: true,
    children: r.map((c, i) => cell(c, widths[i], {
      keepNext: ri < rows.length - 1, // keep the whole table on one page
      fill: (o.hiRows || []).includes(ri) ? TINT : (ri % 2 === 0 ? PANEL : "FFFFFF"),
      bold: i === 0 || (o.boldRows || []).includes(ri),
      align: i > 0 && o.centerNum ? AlignmentType.CENTER : AlignmentType.LEFT,
    })),
  }));
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths, rows: [head, ...body] });
}
const spacer = (n = 120) => new Paragraph({ spacing: { after: n }, children: [] });

function callout(title, items) {
  const b = { style: BorderStyle.SINGLE, size: 8, color: MAROON };
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: [W],
    rows: [new TableRow({ children: [new TableCell({
      width: { size: W, type: WidthType.DXA }, borders: { top: b, bottom: b, left: b, right: b },
      shading: { fill: TINT, type: ShadingType.CLEAR, color: "auto" },
      margins: { top: 140, bottom: 100, left: 220, right: 220 },
      children: [
        new Paragraph({ spacing: { after: 90 }, children: [new TextRun({ text: title, bold: true, color: MAROON, size: 24, font: FONT })] }),
        ...items.map((s) => new Paragraph({ children: runs(s), numbering: { reference: "bullets", level: 0 }, spacing: { after: 70, line: 290 } })),
      ],
    })] })],
  });
}

const png = fs.readFileSync("fig_auc.png");
const children = [];

// ---- Title
children.push(new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: "EGFR 변이 예측 실험 정리와 조언 요청", bold: true, size: 44, color: MAROON, font: FONT })] }));
children.push(new Paragraph({
  spacing: { after: 200 },
  border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: MAROON, space: 6 } },
  children: [new TextRun({ text: "H&E 병리 슬라이드로 유전자 변이를 예측하기 (TCGA-LUAD)   |   Heejae Kwon, 2026.10", size: 20, color: GRAY, font: FONT })],
}));

children.push(callout("3줄 요약", [
  "병리 슬라이드 이미지(H&E)만 보고 **EGFR 유전자 변이 여부**를 예측하는 실험입니다. 공개 데이터인 TCGA-LUAD(환자 471명, 그중 EGFR 양성 60명)만 씁니다.",
  "**처음부터 학습한 CNN은 신호를 못 배웁니다**(슬라이드 AUC 0.38~0.44, 무작위 0.5보다 낮음). 병리 사전학습 모델 **UNI를 고정**하고 위에 작은 모델만 얹으면 **0.63~0.68**이 나옵니다.",
  "처음부터 학습이 왜 이렇게 나쁜지, 그리고 실험 설계가 타당한지에 대해 **조언**을 구하고 싶습니다.",
]));
children.push(spacer(160));

// ---- 1
children.push(h1("1. 배경과 목표"));
children.push(bullet("한 논문(DeepPATHO, npj Digital Medicine 2025)이 H&E 슬라이드로 **ALK 변이**를 AUC 0.92~0.96으로 예측한다고 주장합니다. 두 배율(20x, 5x)의 패치를 함께 보고, 어텐션으로 두 배율이 정보를 교환하는 모델입니다."));
children.push(bullet("제 연구 질문은 **“이 방법이 ALK가 아닌 다른 유전자(EGFR)에도 통하는가”**입니다."));
children.push(bullet("제약: 논문의 학습 데이터와 가중치는 비공개이고, 공개된 GitHub 코드는 일부만 있으며 논문과 다른 점이 많습니다. 그래서 공개 데이터(TCGA-LUAD)로 직접 구현해 공정하게 비교하는 방식입니다."));
children.push(bullet("지도교수님 가이드는 **“처음부터 학습(from scratch)해 보고, UNI 같은 파운데이션 모델을 써도 된다”**입니다. 논문 저자도 “ALK 모델에서의 파인튜닝은 수렴하지 않았으니 처음부터 학습하라”고 조언했습니다."));
children.push(spacer(60));

// ---- 2
children.push(h1("2. 용어"));
children.push(table(["용어", "뜻"], [
  ["WSI / H&E", "조직을 염색한 병리 슬라이드를 스캔한 거대 이미지(가로세로 수만 픽셀)"],
  ["패치", "WSI를 256×256 크기로 자른 조각. 20x(세포 수준)와 5x(조직 구조)를 같은 중심에서 한 쌍으로 뽑음"],
  ["라벨 복사", "환자 단위 라벨(변이 0/1)을 그 환자의 모든 패치에 복사해서 패치 단위로 학습 (진짜 MIL이 아님)"],
  ["UNI", "대규모 병리 이미지로 미리 학습된 파운데이션 모델(ViT-L, 3.03억 파라미터). 이번에는 고정하고 특징 벡터만 사용"],
  ["슬라이드 AUC", "슬라이드 안 패치 확률의 평균을 슬라이드 점수로 삼아 계산한 ROC-AUC (무작위 = 0.5)"],
], [2000, 7026]));
children.push(spacer(100));

// ---- 3
children.push(h1("3. 데이터"));
children.push(bullet("TCGA-LUAD 진단(DX) 슬라이드 534장, 환자 **471명**, 그중 EGFR 양성 **60명(12.7%)**. 변이 정보는 cBioPortal(시퀀싱)에서 가져왔습니다."));
children.push(bullet("라벨 정의: **EGFR 변이 기록이 하나라도 있으면 양성**. 병을 일으키는 활성화 변이(L858R 등)와 병과 무관해 보이는 변이가 섞여 있습니다."));
children.push(bullet("패치: 종양 부위만 걸러 약 33.6만 개, 슬라이드당 최대 300개로 제한했습니다."));
children.push(bullet("분할: **환자 단위**(같은 환자가 학습과 테스트에 섞이지 않음), EGFR로 층화. 기본 split은 학습 329명(양성 42), 검증 71명(양성 9), 테스트 71명(양성 9)입니다."));
children.push(spacer(60));

// ---- 4
children.push(h1("4. 한 실험들"));
children.push(h2("A. 처음부터 학습 (CNN을 무작위 초기값에서 전부 학습)"));
children.push(bullet("모델 두 가지: (1) 일반 Inception v3(2,180만 파라미터, 20x만), (2) 논문 스타일 소형 모델(188만 파라미터, 두 배율 + 어텐션)."));
children.push(bullet("설정: 패치 단위, BCE 손실(양성 가중치 5.74), Adam 학습률 1e-4, batch 32, 검증 손실 기준 조기 종료(patience 8). 증강은 상하좌우 뒤집기뿐이고 **색 정규화는 없음**."));
children.push(bullet("**환자 split 5개**(seed 42~46)에서 반복했고, 두 모델은 같은 테스트 환자로 짝 비교했습니다."));
children.push(h2("B. UNI를 고정하고 작은 모델만 처음부터 학습"));
children.push(bullet("UNI로 뽑은 패치 임베딩(20x와 5x 각 1024차원)을 캐시해 두고, 그 위에 **선형 층 또는 작은 MLP**를 무작위 초기값에서 학습했습니다."));
children.push(bullet("환자 단위 5-fold를 **20번 반복**, 입력 3가지(20x / 5x / 합침) × 출력층 2가지, 환자 단위 부트스트랩 95% 신뢰구간, **라벨을 섞은 대조군**을 포함합니다."));
children.push(h2("그 밖에 한 것"));
children.push(bullet("UNI / Phikon-v2를 고정하고 어텐션 모듈까지 얹은 모델(고정 split 1개): 슬라이드 AUC 0.615 / 0.567."));
children.push(bullet("UNI **전체 파인튜닝**: 5 epoch 만에 검증 AUC가 무작위 수준(0.48~0.54)으로 무너져 중단했습니다."));
children.push(bullet("환자별로 풀링한 UNI 특징 + 로지스틱 회귀(환자 단위 교차검증): **0.687 [0.61–0.78]**. 활성화 변이만 양성으로 정의하면 **0.76**(탐색적 결과)."));
children.push(bullet("Coudray 2018 방식(Inception v3를 10개 유전자 동시 학습) 재현: EGFR 0.51~0.62, STK11 0.72~0.77, KRAS 0.62~0.66. 같은 설정을 다시 돌려도 유전자별로 최대 ±0.14 흔들렸습니다."));
children.push(spacer(60));

// ---- 5
children.push(h1("5. 결과"));
children.push(h2("A. 처음부터 학습: 슬라이드 AUC (5개 split)"));
children.push(table(["split", "Inception v3", "논문 스타일 소형 모델"], [
  ["42", "0.410", "0.467"],
  ["43", "0.322", "0.414"],
  ["44", "0.321", "0.434"],
  ["45", "0.659", "0.667"],
  ["46", "0.173", "0.210"],
  ["평균 ± 표준편차", "0.377 ± 0.179", "0.438 ± 0.162"],
  ["패치 AUC 평균", "0.422", "0.462"],
], [3000, 3013, 3013], { centerNum: true, boldRows: [5], hiRows: [5] }));
children.push(spacer(100));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 60 },
  children: [new ImageRun({ type: "png", data: png, transformation: { width: 580, height: 282 }, altText: { title: "AUC per split", description: "Slide-level AUC of two from-scratch models on five splits, with chance line and the UNI band", name: "fig_auc" } })],
}));
children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [new TextRun({ text: "그림. 처음부터 학습한 두 모델의 split별 슬라이드 AUC. 음영은 UNI + 작은 모델(5-fold 교차검증)의 범위로, 평가 방식이 달라 참고용입니다.", size: 17, color: GRAY, font: FONT })] }));

children.push(h2("B. UNI 위의 작은 모델 (환자 단위 5-fold × 20 반복)"));
children.push(table(["입력", "출력층", "슬라이드 AUC [95% CI]", "환자 AUC", "PR-AUC (무작위 0.14)"], [
  ["20x", "선형", "0.628 [0.56–0.72]", "0.653", "0.225"],
  ["20x", "MLP", "0.640 [0.59–0.74]", "0.666", "0.245"],
  ["5x", "선형", "0.649 [0.58–0.74]", "0.675", "0.243"],
  ["5x", "MLP", "0.665 [0.61–0.76]", "0.684", "0.251"],
  ["20x + 5x", "선형", "0.657 [0.60–0.76]", "0.681", "0.258"],
  ["20x + 5x", "MLP", "0.658 [0.61–0.76]", "0.680", "0.260"],
], [1500, 1300, 2526, 1500, 2200], { centerNum: true }));
children.push(para("라벨을 섞은 대조군의 슬라이드 AUC는 **0.492**로 정상입니다(신호가 없으면 0.5).", { run: { size: 19, color: GRAY } }));
children.push(spacer(60));

children.push(h2("관찰"));
children.push(bullet("처음부터 학습한 모델은 **학습 AUC가 0.64에서 0.88까지 오르는데 검증 AUC는 0.4~0.5**에 머뭅니다. 10개 실행 모두 **검증 손실이 첫 1~2 epoch에서 이미 최저**였습니다(epoch 수가 9나 10이라는 사실에서 확인)."));
children.push(bullet("평균이 0.5 **아래**이고, 10개 실행 중 8개가 0.5 미만입니다."));
children.push(bullet("**두 모델이 같은 split에서 같은 방향**으로 움직입니다(45번은 둘 다 높고 46번은 둘 다 낮음). 모델 차이보다 **어떤 환자가 테스트에 들어갔는가**가 결과를 좌우합니다."));
children.push(bullet("논문 스타일 모델이 Inception보다 5개 split 모두에서 높았지만(평균 +0.06) 둘 다 무작위 이하라서, “덜 나쁘다”일 뿐 “잘 된다”는 근거는 아닙니다. 5개 테스트 세트가 서로 겹쳐(쌍마다 7~15명) p값은 쓰지 않았습니다."));
children.push(bullet("비교: Coudray 2018(Inception v3, TCGA 냉동 슬라이드)의 EGFR은 0.826(신뢰구간 0.63–0.98, 슬라이드 62개), 같은 연구진의 **FFPE 검증은 0.687 [0.55–0.81]**입니다. 제 데이터는 FFPE입니다."));
children.push(spacer(60));

// ---- 6
children.push(h1("6. 제 해석과 가설"));
children.push(table(["구분", "내용"], [
  ["확인됨", "처음부터 학습한 모델은 학습 환자를 외우고, 병리 사전학습 지식이 있는 UNI에서만 약한 신호(0.63~0.68)가 잡힙니다."],
  ["확인됨", "양성이 295명인 TP53에서도 처음부터 학습은 검증 AUC 0.46~0.56이었습니다. 양성 수만의 문제는 아닙니다."],
  ["가설", "라벨 노이즈(병과 무관한 변이 포함)"],
  ["가설", "환자 라벨을 모든 패치에 복사하는 방식"],
  ["가설", "색 정규화 부재, 병원·염색 차이를 학습하는 지름길"],
  ["가설", "논문과 다른 학습 조건(논문은 슬라이드당 약 1만 패치, 모델 10개 앙상블 등)"],
], [1500, 7526], { hiRows: [0, 1] }));
children.push(spacer(100));

// ---- 7
children.push(h1("7. 조언을 구하고 싶은 것"));
children.push(numbered("**AUC가 계속 0.5 아래로 나오는 이유.** 10개 중 8개입니다. 과적합으로 이렇게 될 수 있나요, 아니면 교차검증 구조에서 생기는 인위적 편향일 수도 있나요? 어떻게 진단하면 좋을까요(예: 처음부터 학습 모델에도 라벨 섞기 대조군, 예측 확률 분포 확인)?"));
children.push(numbered("**양성 환자 42명뿐인 상황**에서 처음부터 학습하는 CNN의 암기를 줄일 설계가 있을까요? 후보: 강한 증강, 색 정규화, 더 작은 모델, 환자당 패치 수 균형 샘플링, 환자 단위 MIL, mixup/라벨 스무딩, 앞쪽 층 고정."));
children.push(numbered("**공정한 비교 방법.** 양성 9명짜리 테스트라서 split마다 0.17~0.67로 흔들립니다. 겹치는 반복 분할 대신 어떤 프로토콜(중첩 교차검증, 환자 단위 부트스트랩 등)이 좋을까요?"));
children.push(numbered("**라벨 정의.** “변이 하나라도 있으면 양성”과 “활성화 변이만 양성”을 결과를 본 뒤에 고르면 사후 선택 문제가 생깁니다. 어떻게 정당화하거나 피할 수 있을까요?"));
children.push(numbered("**병원·염색 교란**을 검증하고 완화한 경험이 있으신가요(기관별 층화, 도메인 적대 학습 등)?"));
children.push(numbered("**우선순위.** 계산 자원이 제한적인데(GPU 공유, 한 번에 3~4시간), 값싼 실험(UNI 임베딩으로 몇 분)부터 한다면 무엇을 먼저 보시겠어요? 제 후보는 활성화 변이 라벨, 학습 환자 수를 늘려 가며 보는 학습 곡선, 기관별 점검입니다."));
children.push(numbered("**기대치.** FFPE 슬라이드와 환자 약 470명(양성 60명)으로 EGFR의 현실적인 AUC 상한은 어느 정도라고 보시나요?"));
children.push(spacer(60));

// ---- 8
children.push(h1("8. 제가 묻지 않는 것"));
children.push(para("코드 디버깅은 아닙니다. 파이프라인은 환자 겹침 점검과 라벨 섞기 대조군(0.492)으로 기본 검증을 했고, 질문은 **실험 설계와 해석**에 관한 것입니다."));

const doc = new Document({
  creator: "Heejae Kwon",
  title: "EGFR 변이 예측 실험 정리와 조언 요청",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: INK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, color: MAROON, font: FONT }, paragraph: { spacing: { before: 280, after: 120 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 23, bold: true, color: INK, font: FONT }, paragraph: { spacing: { before: 180, after: 90 }, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: GRAY, font: FONT })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
