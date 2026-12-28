// Speaker script: English (goes into speaker notes) + Korean (separate .md file).
// One entry per slide, in order. `min` = rough speaking time in minutes.
module.exports = [
  {
    title: "DeepPATHO Paper Study",
    min: 1,
    en: "Hello everyone. Today I will present what I learned from studying the DeepPATHO paper by Kosaraju and colleagues, what I found when I compared it with the public GitHub repository, and what this means for our EGFR study. I will go through the paper first, then the repository, and finish with our own results and next steps.",
    ko: "안녕하세요. 오늘은 Kosaraju 등이 쓴 DeepPATHO 논문을 공부하면서 알게 된 것, 공개된 GitHub 저장소와 비교해서 발견한 것, 그리고 그것이 우리 EGFR 연구에 의미하는 바를 발표하겠습니다. 먼저 논문을 살펴보고, 그다음 저장소, 마지막으로 우리 결과와 다음 단계를 말씀드리겠습니다.",
  },
  {
    title: "Why This Paper",
    min: 1,
    en: "Our research question is whether DeepPATHO's method, which was developed for ALK, also works for other gene mutations such as EGFR, using only the public TCGA-LUAD data. The paper's training data and weights are not public, so this is a generalization study rather than an exact reproduction. To do this properly I first wanted to understand the paper completely. This is the outline of the talk.",
    ko: "우리의 연구 질문은 ALK용으로 개발된 DeepPATHO의 방법이 공개 데이터인 TCGA-LUAD만으로 EGFR 같은 다른 유전자 변이에도 통하는가입니다. 논문의 학습 데이터와 가중치는 공개되어 있지 않아서, 정확한 재현이 아니라 일반화 연구가 됩니다. 이를 제대로 하려고 먼저 논문을 완전히 이해하고자 했습니다. 오늘 발표의 순서입니다.",
  },
  {
    title: "Background: ALK Screening",
    min: 1.5,
    en: "The clinical motivation is ALK screening. ALK rearrangement occurs in up to five percent of non-small cell lung cancers, so about ninety-five percent of the confirmatory tests come back negative and are wasted. Also, about seventy percent of patients are diagnosed at an advanced stage, where only a small biopsy is available. The paper proposes an AI pre-screening step on H and E slides: the model flags ALK-positive candidates, and only those go on to FISH or IHC. The AI does not replace the confirmatory test. For screening, recall matters most, because a missed positive never reaches confirmation.",
    ko: "임상적 동기는 ALK 선별입니다. ALK 재배열은 비소세포폐암의 최대 5%에서 나타나서, 확인 검사의 약 95%가 음성으로 나와 낭비됩니다. 또 환자의 약 70%는 진행기에 진단되어 작은 생검 조직만 얻을 수 있습니다. 논문은 H&E 슬라이드에서 AI가 먼저 ALK 양성 후보를 골라내고, 그 후보만 FISH나 IHC로 확인하자고 제안합니다. AI가 확인 검사를 대체하지는 않습니다. 선별에서는 양성을 놓치면 확인 기회 자체를 잃기 때문에 재현율이 가장 중요합니다.",
  },
  {
    title: "DeepPATHO Framework",
    min: 1.5,
    en: "This is the overall framework. A whole slide image is cut into 256 by 256 patches at two magnifications, 20x and 5x, sharing the same center. DeepPATHO is an instance-level backbone: it gives every patch a score and an embedding. Multiple instance learning then aggregates the patch outputs into one slide score, and PATHO-CAM provides morphological evidence. The authors claim that the novelty lies in the backbone, while the aggregation methods are existing ones. They evaluate at two levels: patch AUC, where all patches of an ALK-positive slide are assumed positive, and slide AUC.",
    ko: "전체 프레임워크입니다. 전체 슬라이드 이미지를 같은 중심을 가진 20x와 5x 두 배율의 256×256 패치로 자릅니다. DeepPATHO는 인스턴스 수준 백본으로, 패치마다 점수와 임베딩을 냅니다. 그다음 다중 인스턴스 학습(MIL)이 패치 결과를 합쳐 슬라이드 점수 하나를 만들고, PATHO-CAM이 형태학적 근거를 보여 줍니다. 저자들은 새로운 점이 백본에 있고 집계 방법은 기존 것이라고 주장합니다. 평가는 두 단계로, ALK 양성 슬라이드의 모든 패치를 양성으로 가정하는 패치 AUC와 슬라이드 AUC입니다.",
  },
  {
    title: "Data and Validation Design",
    min: 1.5,
    en: "Here is the data. The model was developed on 158 ALK-positive resection slides from Samsung Medical Center and 130 ALK-negative slides from Gyeongsang National University Hospital. It was then tested on SMC biopsies, on an external hospital, CGNUH, and on TCGA-LUAD. Two points to remember: the development set is about fifty-five percent positive, while real prevalence is at most five percent; and only TCGA is public, so we cannot reuse the paper's training data.",
    ko: "데이터입니다. 모델은 삼성서울병원(SMC)의 ALK 양성 절제 검체 158장과 경상국립대병원(GNUH)의 ALK 음성 슬라이드 130장으로 개발했습니다. 이후 SMC 생검, 외부 병원 CGNUH, TCGA-LUAD에서 검증했습니다. 기억할 점은 두 가지입니다. 개발 데이터는 양성이 약 55%인데 실제 유병률은 최대 5%라는 점, 그리고 공개된 것은 TCGA뿐이라 논문의 학습 데이터를 우리가 쓸 수 없다는 점입니다.",
  },
  {
    title: "Architecture: Two Towers + MMA",
    min: 1.5,
    en: "The architecture has two towers, one for each magnification. Each tower has a dilated-convolution stem followed by Inception modules A to E. The Multi-Magnification Attention module then exchanges information between the two towers. The synchronized maps and the original maps are concatenated, flattened, and passed through a dense layer to a sigmoid output. One 5x patch covers a field four times wider, which equals sixteen 20x patches.",
    ko: "구조는 배율마다 하나씩, 두 개의 타워로 이뤄져 있습니다. 각 타워는 dilated convolution 줄기와 Inception 모듈 A부터 E까지로 구성됩니다. 그다음 Multi-Magnification Attention 모듈이 두 타워 사이에서 정보를 교환합니다. 동기화된 맵과 원본 맵을 이어붙여 펼친 뒤 dense 층을 거쳐 sigmoid 출력을 냅니다. 5x 패치 하나는 시야가 4배 넓어서 20x 패치 16개에 해당합니다.",
  },
  {
    title: "Multi-Magnification Attention",
    min: 2,
    en: "This is the MMA, equations one to five. Query, key and value maps come from one-by-one convolutions. Each magnification computes its own attention matrix, G for global and L for local. To align them, G is cropped at the center and upsampled, and L is average-pooled and zero-padded. Then the local value map is gated by the global attention, and the global value map is gated by the local attention. Intuitively, each magnification borrows the other's attention. The center crop works because the 20x patch is the central quarter of the 5x field, b equals five over twenty.",
    ko: "MMA, 식 1~5입니다. query, key, value 맵은 1×1 합성곱으로 만듭니다. 각 배율이 자기 어텐션 행렬을 계산하는데 global은 G, local은 L입니다. 둘을 맞추기 위해 G는 중앙을 잘라 upsample하고 L은 평균 풀링한 뒤 zero-padding합니다. 그다음 local의 value 맵은 global 어텐션으로, global의 value 맵은 local 어텐션으로 게이팅합니다. 직관적으로 각 배율이 상대의 어텐션을 빌려 쓰는 것입니다. 중앙 crop이 가능한 이유는 20x 패치가 5x 시야의 중앙 1/4, 즉 b = 5/20이기 때문입니다.",
  },
  {
    title: "Training Recipe in the Paper",
    min: 1.5,
    en: "Training uses binary cross-entropy with a sigmoid output. Hyperparameters were chosen by grid search on validation loss, and the reported values are a learning rate of 1e-5 and a regularization lambda of 0.85. The 20x plus 5x combination was chosen because 40x plus 5x gave only about 1.2 percent more. Everything was trained from scratch on eight A100 GPUs and repeated twenty times. One important detail: the headline patch AUC of 0.922 is the average of a ten-model ensemble, while a single model gives 0.904.",
    ko: "학습은 sigmoid 출력과 이진 교차 엔트로피를 씁니다. 하이퍼파라미터는 검증 손실 기준 격자 탐색으로 정했고, 보고된 값은 학습률 1e-5와 regularization λ 0.85입니다. 20x+5x 조합은 40x+5x가 약 1.2%만 더 높아서 선택했습니다. 모두 A100 8장에서 처음부터 학습했고 20번 반복했습니다. 중요한 점은 헤드라인 패치 AUC 0.922가 10개 모델 앙상블의 평균이고, 단일 모델은 0.904라는 것입니다.",
  },
  {
    title: "Slide-level Aggregation (MIL)",
    min: 1.5,
    en: "For slide-level prediction the paper compares five aggregation methods. MAX and MEAN need no training. Random forest, HipoMap and CAMIL are trained on patch scores or embeddings. HipoMap uses the top fifty patches, and CAMIL uses the 1024-dimensional embeddings of the top 150 patches. HipoMap and CAMIL give the best AUC, around 0.96, while MAX gives the highest recall, which matches the screening goal. MAX is motivated by pathology practice: one positive region is enough to call the slide positive.",
    ko: "슬라이드 수준 예측에서 논문은 다섯 가지 집계 방법을 비교합니다. MAX와 MEAN은 학습이 필요 없습니다. 랜덤 포레스트, HipoMap, CAMIL은 패치 점수나 임베딩으로 추가 학습합니다. HipoMap은 상위 50개 패치를, CAMIL은 상위 150개 패치의 1024차원 임베딩을 씁니다. HipoMap과 CAMIL이 AUC 약 0.96으로 가장 높고, MAX는 재현율이 가장 높아서 선별 목적과 맞습니다. MAX는 병리 진료에서 양성 영역이 하나만 있어도 슬라이드를 양성으로 본다는 원리에서 나왔습니다.",
  },
  {
    title: "Results: Patch-level AUC",
    min: 1.5,
    en: "In cross-validation, DeepPATHO reaches a patch AUC of 0.922, compared with 0.807 for the next best model, Deep-Hipo. That is a 14 percent improvement, with a Wilcoxon p-value of 4e-5 over twenty repeats. All baselines were trained from scratch under the same conditions. Please remember that 0.922 is the ensemble value, and the cross-validation test slides come from the same hospitals as the training data, so this is the most optimistic evaluation.",
    ko: "교차검증에서 DeepPATHO의 패치 AUC는 0.922이고, 차점 모델인 Deep-Hipo는 0.807입니다. 약 14% 개선이고, 20회 반복에서 Wilcoxon p값은 4e-5입니다. 모든 비교 모델은 같은 조건에서 처음부터 학습했습니다. 0.922가 앙상블 값이고, 교차검증 테스트 슬라이드가 학습 데이터와 같은 병원 출신이라 가장 낙관적인 평가라는 점을 기억해 주세요.",
  },
  {
    title: "Results: External Validation",
    min: 1.5,
    en: "On independent and external data, the SMC biopsy set with 26 positives gave a recall of 1.0 with MAX, and its two false positives were ROS1-rearranged cases. CGNUH has only five positives and five negatives. On TCGA, the model found three of the four ALK-positive slides with no false positives, and the baseline models were near chance. But with four positives, and weighted metrics dominated by 324 negatives, these numbers cannot prove generalization.",
    ko: "독립 및 외부 데이터에서, 양성 26개의 SMC 생검 세트는 MAX로 재현율 1.0이 나왔고 위양성 2개는 ROS1 재배열 사례였습니다. CGNUH는 양성 5개, 음성 5개뿐입니다. TCGA에서는 ALK 양성 슬라이드 4개 중 3개를 찾았고 위양성은 없었으며, 비교 모델들은 우연 수준이었습니다. 하지만 양성이 4개뿐이고 가중 지표는 음성 324개가 지배하므로, 이 숫자로 일반화를 증명할 수는 없습니다.",
  },
  {
    title: "PATHO-CAM: Interpretation",
    min: 1.5,
    en: "PATHO-CAM explains the prediction. It weights the feature maps of the local attention block by the positive gradients of the ALK score, and sums them into a heat map. The heat maps agree qualitatively with IHC staining. The top patches highlight tumor cells and non-inflamed fibrotic stroma, while inflammatory stroma, extracellular mucin and hepatoid features scored lower. However, the authors themselves say the interpretation remains qualitative, and the figures only show top patches of positive slides.",
    ko: "PATHO-CAM은 예측의 근거를 설명합니다. local 어텐션 블록의 특징 맵을 ALK 점수의 양의 기울기로 가중해서 합쳐 히트맵을 만듭니다. 히트맵은 IHC 염색과 정성적으로 일치합니다. 상위 패치에서는 종양 세포와 염증이 없는 섬유성 간질이 높게, 염증성 간질, 세포외 점액, hepatoid 특징은 낮게 나타났습니다. 다만 저자들 스스로 해석이 정성적이라고 밝히고, 그림도 양성 슬라이드의 상위 패치만 보여 줍니다.",
  },
  {
    title: "Critical Reading",
    min: 1.5,
    en: "Reading the paper critically: it clearly shows a better AUC than six backbones under the same conditions, and a recall of 1.0 on an independent biopsy set. But the external sets are very small, the headline number is an ensemble, and the development prevalence differs from reality. Positives and negatives came from different hospitals, which could let a model learn site differences, and I could not find an ablation that removes MMA. These concerns are based on what I read in the main text and the supplement.",
    ko: "비판적으로 읽으면, 논문은 같은 조건에서 6개 백본보다 AUC가 높고 독립 생검 세트에서 재현율 1.0을 보여 줍니다. 하지만 외부 검증 세트가 매우 작고, 헤드라인 숫자는 앙상블 값이며, 개발 데이터의 양성 비율이 현실과 다릅니다. 양성과 음성이 서로 다른 병원에서 와서 모델이 병원 차이를 학습했을 가능성이 있고, MMA를 제거한 비교(ablation)는 찾지 못했습니다. 이 우려는 제가 읽은 본문과 Supplementary 범위에 근거한 것입니다.",
  },
  {
    title: "Public GitHub vs. the Paper",
    min: 2,
    en: "Now the public GitHub repository. It is described as architecture only, and it differs from the paper in several ways. The public build is shallower: Inception C is commented out and the output feature map is 15 by 15. The two-scale coupling is a Keras Attention layer with fixed blending weights, and by my reading of the code, the upscale step copies the center pixel and the downscale step is an identity. The head uses global average pooling and a larger dense stack. The training script uses Nadam with a learning rate of 1e-3 and beta-1 of 0.85, and 0.85 may be what the paper calls lambda. Patch counts are hard-coded, and the baselines load ImageNet weights. Data preparation, MIL, PATHO-CAM, evaluation and weights are missing.",
    ko: "이제 공개된 GitHub 저장소입니다. 모델 구조만 있다고 설명되어 있고, 논문과 여러 면에서 다릅니다. 공개된 build는 더 얕아서 Inception C가 주석 처리되어 있고 출력 feature map이 15×15입니다. 두 배율의 연결은 고정 가중치를 쓰는 Keras Attention 층이고, 제가 코드를 읽은 바로는 upscale은 중앙 한 칸을 복제하고 downscale은 항등입니다. 출력부는 global average pooling과 더 큰 dense 층입니다. 학습 스크립트는 Nadam, 학습률 1e-3, β₁ 0.85를 쓰는데 이 0.85가 논문의 λ일 수 있습니다. 패치 수는 하드코딩되어 있고 비교 모델은 ImageNet 가중치를 불러옵니다. 데이터 준비, MIL, PATHO-CAM, 평가, 가중치는 없습니다.",
  },
  {
    title: "Correspondence with the Authors",
    min: 1.5,
    en: "I contacted Sai, the first author, with Professor Kang's introduction. He added the missing downscale file, updated the training script to unpack the outputs of the build function, and fixed the reshape size. My pull request with mechanical fixes is still open, and the upstream main branch still contains those problems. Several questions remain: which model produced the paper's results, since he mentioned a deeper 4 by 4 by 192 version; what the upscale and downscale steps intend; the training hyperparameters; and the pretrained weights. My planned request is the model code matching the weights, the preprocessing, and the TensorFlow version.",
    ko: "Kang 교수님의 소개로 제1저자인 Sai 교수님께 연락했습니다. 빠져 있던 downscale 파일을 추가해 주셨고, 학습 스크립트가 build 함수의 출력 세 개를 받도록 고치고 reshape 크기도 고쳐 주셨습니다. 제가 올린 기계적 수정 PR은 아직 열려 있고, upstream main에는 그 문제들이 그대로 남아 있습니다. 남은 질문은 논문 결과를 만든 모델이 무엇인지(더 깊은 4×4×192 버전을 언급하셨습니다), upscale/downscale의 의도, 학습 하이퍼파라미터, 사전학습 가중치입니다. 요청할 계획인 것은 가중치에 맞는 모델 코드, 전처리, TensorFlow 버전입니다.",
  },
  {
    title: "Implications for Our EGFR Study",
    min: 2,
    en: "What does this mean for our study? First, TCGA-LUAD contains exactly five EML4-ALK fusion cases, the same ones the paper used. Our label file's ALK column has 34 point-mutation cases with no overlap, so we cannot train or reproduce ALK here. Second, Coudray's EGFR AUC of 0.826 came from frozen TCGA slides, with a wide interval, and the same group reached only 0.687 on FFPE slides, like ours. Third, our from-scratch models so far learn no EGFR signal: the training AUC rises to 0.88 while validation stays around 0.45. The chart shows slide-level AUC on one split with nine positive patients, so the differences are not statistically supported.",
    ko: "이것이 우리 연구에 의미하는 바입니다. 첫째, TCGA-LUAD에는 EML4-ALK 융합이 정확히 5명 있고 논문이 쓴 사례와 같습니다. 우리 라벨 파일의 ALK 컬럼은 점돌연변이 34명으로 겹치는 환자가 없어서, 여기서는 ALK를 학습하거나 재현할 수 없습니다. 둘째, Coudray의 EGFR AUC 0.826은 TCGA 냉동 슬라이드에서 나온 값이고 신뢰구간이 넓으며, 같은 연구진이 우리와 같은 FFPE 슬라이드에서는 0.687이었습니다. 셋째, 지금까지 처음부터 학습한 우리 모델은 EGFR 신호를 학습하지 못했습니다. 학습 AUC는 0.88까지 오르는데 검증은 0.45 근처에 머뭅니다. 차트는 양성 환자 9명인 한 번의 분할에서 슬라이드 AUC를 보여 주므로 차이가 통계적으로 뒷받침되지는 않습니다.",
  },
  {
    title: "Next Steps",
    min: 1.5,
    en: "Next steps. One, obtain the exact model, the hyperparameters and, if possible, the weights from the authors. Two, update my pull request on the latest main and offer a README. Three, run a fair comparison: from-scratch Inception v3 against a DeepPATHO-style model, plus a 20x-only ablation, with repeated patient-level cross-validation and confidence intervals. Four, test the frozen-section slides for EGFR. Five, if weights arrive, reproduce the paper's TCGA test. I would like your input on the three decisions on the right.",
    ko: "다음 단계입니다. 첫째, 저자에게 정확한 모델, 하이퍼파라미터, 가능하면 가중치를 받습니다. 둘째, 제 PR을 최신 main 위로 정리하고 README 작성을 제안합니다. 셋째, 처음부터 학습한 Inception v3와 DeepPATHO 스타일 모델, 그리고 20x만 쓰는 ablation을 환자 단위 반복 교차검증과 신뢰구간으로 공정하게 비교합니다. 넷째, 냉동 슬라이드로 EGFR을 확인합니다. 다섯째, 가중치를 받으면 논문의 TCGA 테스트를 재현합니다. 오른쪽의 세 가지 결정에 대해 의견을 듣고 싶습니다.",
  },
  {
    title: "Questions & Discussion",
    min: 0.5,
    en: "Thank you. I would welcome your questions and advice, especially on which genes to include, which DeepPATHO version to implement, and the compute budget.",
    ko: "감사합니다. 질문과 조언을 환영합니다. 특히 어떤 유전자를 포함할지, DeepPATHO의 어느 버전을 구현할지, 계산 예산을 어떻게 잡을지에 대한 의견을 듣고 싶습니다.",
  },
];
