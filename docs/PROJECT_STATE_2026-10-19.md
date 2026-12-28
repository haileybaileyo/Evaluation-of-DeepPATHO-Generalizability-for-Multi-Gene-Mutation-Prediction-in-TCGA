# 프로젝트 현황 인수인계 문서 (2026-10-19 16:30 KST 기준)

> 새 Claude Code 세션이 이 문서만 읽고 이어갈 수 있도록 쓴 문서입니다.
> 표기: **[확인]** = 직접 실행/파일로 확인한 사실, **[추정]** = 추론, **[미확인]** = 아직 확인 못 함.
> 작업 폴더: `/home/hailey/DeepPATHO-Generalizability` (Python 실행은 항상 `PYTHONPATH=src`).

---

## 0. 한 줄 요약

H&E 슬라이드로 **EGFR 변이**를 예측하는 TCGA-LUAD 실험. **처음부터 학습한 CNN은 신호를 못 배우고(슬라이드 AUC 0.38~0.44, 무작위 이하), 병리 사전학습 모델 UNI를 고정하고 작은 출력층만 학습하면 0.63~0.68**. 원인은 환자를 외우는 과적합 + 약한 신호 + 작은 데이터로 보이며 분포 차이/병원 지름길은 UNI 결과에는 영향이 없었다. 진행 중: Cox 생존 사전학습 → EGFR 파일럿(split 42). 사용자의 핵심 목표는 **"처음부터 학습한 모델 성능이 잘 나오게 하는 것"**.

---

## 1. 사용자와 작업 방식

- 사용자: 숙명여대 학부생(이름 Heejae Kwon), Mingon Kang 교수 연구실에 합류. **한국어로 대화**, 영어 메시지는 한국어 번역과 함께 제공.
- **검증된 사실만** 주장하길 원함. 추론은 추론이라고 표시, 이전 설명이 틀렸으면 정정. 간결하고 의사결정 중심 답변 선호.
- 파일/슬라이드보다 **채팅 텍스트** 선호(요청 시에만 문서 생성). 지금은 Claude Code를 **브라우저**에서 사용 중 → 파일은 `SendUserFile` 도구로 전달해야 다운로드 가능.
- 긴 작업은 연결이 끊겨도 살아남게 `setsid nohup ... & disown` + 재개 가능한 체크포인트.
- 교수님(Kang)·논문 제1저자(Sai, Cal Poly Pomona 교수)와의 대화가 있음. 개인 대화 내용 공유는 사용자 판단 필요.
- 슬라이드 요청 시 첨부한 버건디 스타일(흰 배경, `76172B`/`800000`, Times New Roman 제목)을 따라야 함. **PPT는 현재 "잊기로" 한 상태**.

---

## 2. 연구 질문과 배경

- **질문:** DeepPATHO의 방법(5x/20x 두 배율 + Multi-Magnification Attention, 패치 단위 학습 + MIL)이 ALK가 아닌 다른 유전자(EGFR 우선)에도 통하는가. 논문 결과 재현이 아니라 **일반화 연구**.
- 논문: Kosaraju et al., *npj Digital Medicine* 8:610 (2025), "Evidential deep learning-based ALK-expression screening using H&E-stained histopathological images". 학습 데이터(SMC, GNUH 병원)와 가중치는 **비공개**. 공개 데이터는 TCGA-LUAD뿐.
- 지도교수님 가이드(2026-10 랩미팅): **처음부터 학습해 보고, UNI 같은 파운데이션 모델을 써도 된다. 생존 사전학습은 무리해서 하지 말라.** (10/1 미팅: 환자 단위 층화 분할, 패치 단위 평가 후 슬라이드 단위, UNI/UNI-2 비교, EGFR이 주 대상.)
- Sai(제1저자)의 조언: ALK 모델에서의 파인튜닝은 수렴하지 않으니 **처음부터 학습**하라. 데이터가 적은 다른 유전자는 **생존으로 사전학습 후 가중치를 가져와서 학습**을 추천(Yes로 확인).
- 사용자 계획: 비교군(처음부터 학습 Inception/DeepPATHO 스타일)의 성능이 잘 나와야 함 → 그 방법으로 Cox 생존 사전학습 시도 중.

---

## 3. 데이터와 라벨

**[확인]**
- TCGA-LUAD 진단(DX) FFPE 슬라이드 534장, 환자 **471명**(종양 패치가 있는 환자), 그중 EGFR 양성 **60명(12.7%)**. 라벨 파일(`data/raw/mutation_labels.csv`)은 566명 중 70명 양성(전체, DX 슬라이드 없는 환자 포함).
- 라벨은 cBioPortal(`luad_tcga_pan_can_atlas_2018`) 변이 기록. **"EGFR 변이 기록이 하나라도 있으면 양성"**(소규모 서열 변이: 치환 + 짧은 결실/삽입 86건). 라벨 파일의 ALK 컬럼(34)은 **점돌연변이**이고 논문의 ALK(재배열)와 환자가 하나도 안 겹침.
- **ALK 재배열(EML4-ALK)은 TCGA-LUAD에 5명뿐**(TCGA-50-8460(DX 없음), 67-6215, 67-6216, 78-7163, 86-A4P8) = 논문의 TCGA 테스트 양성. → **ALK 학습/재현은 불가능**, 사용자도 ALK는 하지 않기로 결정.
- EGFR 변이 분류(분석자가 문헌 기준으로 분류, **전문가 검토 전**): classic 46건, activating 16건, other 24건 (환자 기준 other-only 12명). 파일: `data/raw/egfr_variant_categories.csv`, `data/raw/egfr_variants/{any,act_all,act_clean,classic_clean,other_only}.csv`, 상세 `data/raw/egfr_mutation_details.csv`.
- 패치: 256×256, 20x와 5x 쌍(같은 중심), 종양 분류기로 거른 `patch_coords_tumor_only.csv` 336,001개, 학습은 슬라이드당 최대 300개. 캐시된 UNI 임베딩 `data/processed/uni_embeddings_egfr.pt`(패치 158,629개: 20x/5x 각 1024-d, 라벨, 환자/슬라이드 ID).
- **환자 단위 층화 분할** `stratified_case_level_split`(70/15/15), seed 42 기준: train 329명(양성 42, 패치 110,378) / val 71(9, 22,451) / test 71(9, 25,800). split seed 42~46을 사용(테스트 세트끼리 7~15명 겹침, 5개 합쳐 고유 환자 254명).
- **생존 표** `data/processed/survival_labels.csv`(`src/deeppatho_gen/survival_data.py`): 458명 사용 가능(OS 시간>0), 사망 161, 중도절단 297, 추적 중앙값 21.9개월, `split_42`~`split_46` 컬럼 포함. 3년 이진 라벨은 학습 177명(88/89)로 감소.
- 슬라이드 메타데이터 주의: 23장은 `objective-power=20`인데 mpp 0.23(실제 약 40x). `tile_wsi.py`는 objective-power로 20x/5x를 계산 → 영향 **[미확인]**.
- 냉동 슬라이드 250장 다운로드(`data/raw/svs_tumor_frozen/`, Stage B용). 학습에는 아직 미사용.

---

## 4. 코드 구조 (핵심)

`src/deeppatho_gen/`
- 모델: `model/backbone.py`(`DeepPATHOClassifier`: 두 타워 + MMA, 16×16×192, GAP 후 4개 맵 이어붙임, head 1024→256→1, 188만 파라미터), `model/attention.py`(논문 Eq.1~5 구현, softmax·1/√d 추가 = 우리 선택), `model/inception_v3_baseline.py`(torchvision, 21.79M), UNI/Phikon 래퍼.
- 학습: `egfr_stratified_train.py`(DeepPATHO 스타일), `inception_v3_egfr_train.py`, `uni_egfr_train.py`, 평가 `metrics.py`, 데이터 `dataset.py`(`PatchPairDataset`, 분할 함수).
- **이번 기간에 새로 만든 것**
  - `uni_head_cv.py`: UNI 임베딩 + 작은 머리(선형/MLP), 환자 단위 반복 5-fold, 부트스트랩 CI, 라벨 섞기 대조군.
  - `uni_head_splits.py`: 같은 머리를 A와 **같은 split(42~46)**에서 평가, 짝 비교표.
  - `uni_head_site_cv.py`: 병원 단위 교차검증 vs 무작위 교차검증.
  - `survival_data.py`, `survival_uni_cox.py`(UNI 특징 + Cox C-index 점검), `cox_pretrain.py`(환자 묶음 Cox 손실 사전학습), `transfer_utils.py`(`init_from`, `freeze_backbone`; 두 EGFR 학습 스크립트에 연결).
- `scripts/`: `make_cv_scratch_configs.py`, `run_cv_scratch.sh`, `summarize_cv_scratch.py`, `analyze_label_noise_by_split.py`, `analyze_split_shift.py`, `plot_analysis_figures.py`, `make_cox_transfer_configs.py`, `run_cox_transfer.sh`.
- `configs/`: `egfr_cv_scratch/{mma,inception}/split43~46.yaml`, `cox_pretrain/*.yaml`, `egfr_cox_transfer/{mma,inception}/split42_{frozen,full}.yaml`, `egfr_inception_v3/scratch_config.yaml`(처음부터 Inception).
- 결과 폴더 `runs/`: `egfr_cv_scratch/`, `egfr_uni_head_cv/`, `egfr_uni_head_splits/`, `egfr_uni_site_cv/`, `egfr_split_shift/`, `egfr_label_noise/`, `survival_uni_cox/`, `cox_pretrain/`, `egfr_cox_transfer/`, `cox_transfer/`(러너 로그) 및 이전 실험들. 요약표는 각 폴더의 `summary.csv`/`paired_vs_scratch.csv`.
- 저장소 `RESULTS.md`/`results/`는 이전 실험(Stage A, slide-level 등)의 정리본.

---

## 5. 논문과 공식 GitHub 이해 (요약)

**논문 프레임워크:** WSI → 20x(local)/5x(global) 256×256 패치 쌍(5x는 시야 4배 = 20x 16개) → 인스턴스 수준 백본(DeepPATHO) → MIL(MAX, MEAN, RF, HipoMap, CAMIL)로 슬라이드 점수 → PATHO-CAM으로 근거. 학습 데이터 SMC(ALK+ 158) + GNUH(ALK− 130) 절제 검체, 슬라이드당 약 1만 패치(학습 약 1,840만), 80/20 분할 20회 반복, **10개 모델 앙상블**(단일 0.904 → 앙상블 0.922), lr 1e-5·"λ 0.85", 처음부터 학습, 8×A100.
**논문 성능:** 패치 AUC 0.922(차점 Deep-Hipo 0.807), 슬라이드 AUC 0.826(MAX)~0.962(CAMIL). SMC 생검 독립 검증(양성 26)에서 MAX 재현율 1.0. TCGA 외부 검증은 양성 4개뿐(3/4 검출, 위양성 0). **약점:** 외부 세트가 매우 작음, 개발 데이터 양성 55% vs 실제 ≤5%, 양성(SMC)/음성(GNUH) 병원이 달라 병원 지름길 가능, MMA 제거 ablation 못 찾음, PATHO-CAM은 정성적.
**공식 GitHub(datax-lab/DeepPATHO, `origin/main` 2026-09-23)와 논문의 차이 [확인]:** 공개 build는 얕은 버전(Inception A,B,D,E; C 주석 처리; 최종 15×15×192; Sai는 깊은 버전이 4×4×192라고 함, C/E는 stride 1이라 15→4 설명 안 됨), MMA는 Keras `Attention()` + 고정 가중치 합(0.2/0.8, 0.3/0.7)이고 upscale은 중앙 한 칸 복제·downscale은 항등(코드 읽기), 출력부는 GAP→Dense 4096→1024→152(논문은 Flatten→1024), 학습은 Nadam lr 1e-3·β1 0.85(논문 "λ 0.85"는 β1일 수 있음), 하드코딩된 패치 수는 "ALK sample"용, `Models.py` 비교모델은 ImageNet 가중치, **모든 BatchNorm이 axis=1**(channels_last에서는 높이 축). 데이터 준비/MIL/PATHO-CAM/평가/가중치 없음, README 2줄.
**Sai 소통:** `downscale.py`·학습 스크립트 호출·Reshape를 고쳐 줌. 사용자의 **PR #1**(기계적 수정)은 열려 있고 upstream main에 아직 반영 안 됨, 로컬 둘째 커밋은 푸시 안 됨. 10/15 "model을 파일로 내일 보내겠다"(가중치/전체 .h5/코드 중 무엇인지 불명, **받았는지 사용자에게 확인 필요**; 받으면 `h5py`로 먼저 열어 보고 `load_model` 금지). version 2 저장소는 "2nd study 이후".
**Coudray 2018(원문 PDF 확인):** Inception v3 처음부터, 512px@20x, TCGA **냉동** 슬라이드, 슬라이드 단위 분할, 테스트 62슬라이드(59환자, "변이 하나 이상 있는 슬라이드"). EGFR 슬라이드 AUC **0.826 [0.628–0.979]**(타일 0.754). **같은 연구진의 FFPE 독립 검증 EGFR 0.687 [0.554–0.811]**(63장), 5x 모델은 EGFR에서 무작위였다고 서술.

---

## 6. 실험 결과 전체

### 6.1 이전 실험(요약)
- 6유전자 다중과제 처음부터: epoch 0부터 과적합. TP53 진단(A–E): 코드는 암기 가능, 환자 단위 검증 AUC 0.46~0.56(**양성 295명인데도**), MMA 없는 baseline도 동일.
- EGFR(분할 42, 슬라이드 AUC): twin-Inception+MMA 처음부터 0.415(양성 가중치 없음)/**0.467**, Inception ImageNet 사전학습 0.504, Phikon 고정+MMA 0.567, **UNI 고정+MMA 0.615**(seed 2: 0.611), UNI 임베딩+MLP(MMA 없음, 5 seed) 0.593±0.017, UNI 전체 파인튜닝은 5 epoch 만에 val AUC 0.48~0.54로 붕괴해 중단.
- Coudray 방식 재현(Stage A, 10유전자, 512px, 326,190 타일): STK11 .765/.715, KRAS .619/.658, KEAP1 .648/.656, TP53 .685/.547, EGFR .509/.620, 나머지는 우연 수준 이하; 같은 설정 재실행 시 최대 ±0.14 변동.
- 슬라이드 단위(UNI-v2 풀링, 462명): 선형 교차검증 EGFR **0.687 [0.61–0.78]**, STK11 0.718, TP53 0.720; ABMIL 0.686(고정 split 0.700±0.028); **활성화 변이만 양성(act_all)이면 0.760 [0.70–0.86]**(탐색적, 사후 선택 문제); other_only 대조 0.585; 패치 단위 vs 환자 단위 차이 약 0.03.

### 6.2 A: 처음부터 학습, 5개 split (2026-10-17 01:07 ~ 10-18 05:59, 오류 없음) — 슬라이드 AUC
| split | Inception v3 | DeepPATHO 스타일 |
|---|---|---|
| 42 | 0.410 | 0.467 |
| 43 | 0.322 | 0.414 |
| 44 | 0.321 | 0.434 |
| 45 | 0.659 | 0.667 |
| 46 | 0.173 | 0.210 |
| 평균±sd | 0.377±0.179 | 0.438±0.162 |
DeepPATHO 스타일이 5/5 split에서 높음(평균 +0.061)이나 둘 다 무작위 이하. 패치 AUC 평균 0.422/0.462. 모든 실행이 9~10 epoch(최고 val loss가 epoch 0~1). 요약: `runs/egfr_cv_scratch/summary.csv`.

### 6.3 B: UNI 고정 + 작은 머리 (처음부터 학습한 머리)
- **환자 단위 5-fold × 20회**(`runs/egfr_uni_head_cv/`): 슬라이드 MEAN AUC — 20x 선형 0.628 [0.56–0.72], 20x MLP 0.640, 5x 선형 0.649, 5x MLP 0.665 [0.61–0.76], 20x+5x 선형 0.657 [0.60–0.76], 20x+5x MLP 0.658 [0.61–0.76]; 환자 MEAN 0.65~0.68; PR-AUC 0.23~0.26(무작위 0.14); 라벨 섞기 대조군 **0.492**. 5x ≥ 20x(CI 겹침).
- **A와 같은 split 42~46**(`runs/egfr_uni_head_splits/paired_vs_scratch.csv`), UNI 20x+5x 선형/MLP: 42: .585/.612, 43: .719/.726, 44: .734/.720, 45: .615/.665, 46: .472/.437; 평균 **0.625/0.632**. UNI MLP가 DeepPATHO 스타일보다 4/5 split에서 높음(45번만 동일).

### 6.4 진단
- **손실 진단 [확인]:** 상수 예측(정보 없음) 검증 손실 split별 1.074/1.066/1.291/1.160/1.211. 처음부터 학습 모델의 검증 손실 최저(epoch 0~1)는 대부분 이보다 높고(예: 42: 1.166/1.204) 이후 상승(마지막 1.82/2.76), 학습 손실은 1.1→0.7로 감소 → 환자 암기 과적합. 손실은 패치 단위 BCE + pos_weight 5.74(음성/양성), 환자 라벨 복사.
- **라벨 노이즈(other-only)** (`runs/egfr_label_noise/by_split.csv`): 테스트 양성 9명 중 other-only가 split별 3/1/0/1/2명. 그 환자를 테스트에서 빼면 UNI 평균 0.636→0.664, 처음부터 학습 약 +0.02. **46번 split은 오히려 낮아져(UNI 0.440→0.423) 라벨 노이즈로 설명 안 됨.**
- **분포 차이(split별)** (`runs/egfr_split_shift/`): 학습 vs 테스트 구분 분류기 AUC 0.455~0.542(≈0.5), 병원 분포 TV 0.22~0.28 → **46번 split이 어려운 이유는 분포 차이가 아님**(표본 5개라 상관은 의미 없음). 46번이 모든 모델에서 낮은 이유는 **미해결**(테스트 양성 환자 개별 특성 의심).
- **병원(기관) 지름길:** 33개 병원(14곳이 ≥10명). UNI 특징으로 병원 예측 정확도 **0.78**(다수 클래스 0.24), 같은 특징의 EGFR 예측 AUC 0.674. 병원별 EGFR+ 비율 0%~32%(표본 작음). t-SNE(`reports/EGFR_tsne_site_vs_label.png`)에서 병원 05, 86, 49가 덩어리로 분리되고 86번 한 덩어리에 EGFR+가 몰림. **병원을 통째로 가린 교차검증(UNI 머리)은 무작위 CV와 같거나 약간 높음**(선형 0.695 vs 0.671, MLP 0.682 vs 0.674) → UNI 신호는 병원 지름길이 아님. **처음부터 학습한 CNN의 병원 지름길은 미검증.**
- 그림: `reports/EGFR_fig1_training_diagnostics.png`, `reports/EGFR_fig2_model_and_site_diagnostics.png`.

### 6.5 Cox 생존 사전학습 (Sai 제안, 교수님은 "무리하지 말라")
- **UNI 특징 + Cox 점검:** 테스트 C-index 평균 0.606(split별 .557/.668/.656/.561/.588) vs 나이+병기 0.676 → 이미지 신호는 있으나 임상 정보보다 약함.
- `cox_pretrain.py`: 환자 32명 × 패치 4개를 한 배치로 묶어 환자 평균 위험도로 Cox 부분우도(Breslow, 동점 무시), 검증 C-index로 체크포인트/조기종료, 학습 환자만 사용, `backbone_init.pt`(출력층 제외) 저장.
- **파일럿(split 42만, 2026-10-19 10:31 시작):**
  - DeepPATHO 스타일 Cox 사전학습: 14 epoch, **테스트 C-index 0.677**(검증 최고 0.638, 검증 C-index가 epoch마다 0.48~0.64로 불안정, 테스트 69명/사망 23명이라 오차 큼).
  - EGFR 몸통 고정: **슬라이드 AUC 0.341**(패치 0.382, 검증 손실 1.152) → 처음부터 학습(0.467)보다 낮음.
  - EGFR 전체 학습: 진행 중(7번째 epoch). 이후 Inception v3 3단계(사전학습 → 고정 → 전체)가 남음. 예상 종료 **10/20 새벽 1~3시** [추정].

---

## 7. 해석과 가설

**[확인]** 처음부터 학습한 CNN은 첫 1~2 epoch 이후 환자를 외우며 검증 손실이 상수 예측보다 나쁘다. UNI 위의 작은 머리는 약한 신호(0.63~0.68, CI 하한 대부분 >0.5)를 잡는다. 평가 파이프라인은 라벨 섞기 대조군(0.492)으로 정상. 5개 split 분포 차이는 없다. UNI 신호는 병원 지름길이 아니다. 양성이 많은 TP53에서도 처음부터 학습은 실패 → 양성 수만의 문제가 아니다.
**[가설]** (1) 라벨 노이즈(병과 무관한 변이 포함): 활성화 변이로 정의하면 풀링 특징 CV가 0.687→0.760, (2) 환자 라벨을 모든 패치에 복사하는 약한 라벨, (3) BatchNorm(친구 조언: 배치 통계/병원 분포 민감; UNI는 LayerNorm), (4) 색 정규화 부재, (5) 처음부터 학습 CNN의 병원 지름길, (6) 논문과 다른 학습 조건(패치 수 약 160배 적음, 앙상블 없음, lr/정규화 불명), (7) 냉동 vs FFPE(우리는 FFPE, Coudray FFPE 0.687), (8) EGFR의 H&E 신호 자체가 약함.
**친구(외부 조언자) 답변 요약:** 검증 loss를 찍어 보고 loss 설계를 점검할 것 / BatchNorm·LayerNorm 사용 여부와 분포 차이 확인 / 데이터가 너무 적은 건 한계 / 라벨 정의는 분포 기반 KL로 검증 / t-SNE로 병원 교란 확인 / **검증을 먼저 하고 후보를 늘릴 것** / 기대치는 도메인 지식 필요 / 먼저 "모델 성능이 원래 나쁜지, 학습을 잘못했는지, 분포 KLD가 발산하는지"부터 뜯어볼 것.

---

## 8. 진행 중인 작업과 재개 방법

- **Cox 파일럿 러너:** `bash scripts/run_cox_transfer.sh mma:42 inception:42` (백그라운드: `setsid nohup ... > runs/cox_transfer/runner.log 2>&1 < /dev/null & disown`). 끝난 단계는 건너뛰고 중단된 학습은 이어서 한다. 확인: `cat runs/cox_transfer/runner.log`, 로그 `runs/cox_transfer/logs/`, 결과 `runs/cox_pretrain/*/split42/results.json`, `runs/egfr_cox_transfer/*/split42_{frozen,full}/test_result.json`. 현재 GPU는 이 러너가 사용 중(공유 서버, 다른 사용자도 사용).
- 5-split 처음부터 학습(A)은 완료. 재집계: `python scripts/summarize_cv_scratch.py`.
- 그림 재생성: `PYTHONPATH=src python scripts/plot_analysis_figures.py`.
- 파일 전달: 브라우저 환경이라 `SendUserFile`로 보내야 다운로드된다.

---

## 9. 남은 할 일 (우선순위)

**1. 값싼 진단(CPU, GPU와 충돌 없음, 친구 조언 기반)**
1. **46번 split 환자별 분석:** 어떤 테스트 양성 환자가 모든 모델에서 낮은 점수를 받는지(변이 종류, 슬라이드 수, 병원).
2. **KL 기반 라벨 정의 검증:** activating / other-only / 음성 환자의 UNI 특징 분포 비교(표본 작음 → 차원 축소나 분류기 기반 대안 병행).
3. **학습 곡선:** 학습 환자 수를 늘려 가며 UNI 머리 AUC 추적(데이터 한계 확인).
4. **활성화 변이 라벨로 B 재실행**(패치 단위, 같은 split).
**2. GPU 실험(파일럿 종료 후, 각 3~4시간, 5 split이면 약 17~29시간)**
GroupNorm 버전, 색 정규화, 환자 균형 샘플링/환자 단위 MIL 손실, 병원을 가린 학습 CNN(병원 지름길 검증). 진단 결과를 보고 우선순위 결정. 선택: DeepPATHO 20x 단독 ablation, 다른 유전자(STK11/KRAS/TP53), UNI-2(접근 승인 필요).
**3. 사용자 확인/결정 필요**
- Sai의 모델 파일 수령 여부(수령 시 `h5py`로 구조 먼저 확인), PR #1 정리(`origin/main` 위로 rebase, 푸시는 확인 후), 교수님과의 결정(유전자 범위, 교차검증 투자 기준, 생존 사전학습을 계속할지), 결과 정리 방식(보고서/슬라이드는 보류 중).

---

## 10. 산출물 목록 (`reports/`)

- `DeepPATHO_PaperStudy_LabMeeting.pptx`(18장 논문 공부 발표) + `_Script.md`(영·한 대본) — 논문 스터디 P0~P8 기반, 슬라이드 15~17은 현재 상태와 다름.
- `DeepPATHO_ExperimentPlan_Review.pptx`(7장 계획 점검용, **생존 사전학습 중심의 이전 계획이라 현재와 다름**).
- `EGFR_Experiment_Briefing_for_Advice.docx`(외부 조언 요청용 설명문, 6쪽).
- 그림 3개(위 참조). 이전 랩미팅 자료(`LabMeeting_1008_*`, `EGFR_LabMeeting_*`)도 있음.
- 덱/문서 생성 스크립트 사본: `scripts/deck_builders/`(pptxgenjs/docx 필요, 임시 폴더에 설치했던 것이라 재사용 시 `npm install pptxgenjs docx` 필요).

---

## 11. 환경과 함정

- Python: `~/miniconda3/bin/python`(torch 2.12 + cu130, GPU RTX PRO 5000 Blackwell 48GB, **서버 공유**). 패키지 설치 안 되어 있으므로 **`PYTHONPATH=src`** 필수. TF 2.3은 이 GPU에서 불가능할 가능성(공식 Keras 코드를 직접 실행하려면 문제) [추정].
- LibreOffice(문서 렌더링): `export PATH=$HOME/tools/lo/root/opt/libreoffice26.8/program:$PATH` 후 skill의 `soffice.py` 사용. 포어그라운드 `sleep`은 차단됨(Monitor나 백그라운드 사용).
- 디스크 91% 사용(약 185GB 남음), 외부에서 받은 파일은 새 폴더에 두고 열어 볼 때 `python3 -I`.
- 큰 실행은 한 번에 하나씩(GPU 공유). 패치 읽기가 병목이라 GPU 사용률이 낮게 보임(정상).
- 결과 해석 시 주의: 테스트 양성 9명이라 split별 AUC 변동이 ±0.17, 5개 split의 테스트 세트가 겹쳐 p값 부적절, 변이 분류와 `act_all` 사후 선택은 탐색적.
- 메모리 파일(`~/.claude/projects/-home-hailey-DeepPATHO-Generalizability/memory/`)에 요약이 있으나 `project_egfr_generalization_status.md`는 2026-09-25 기준으로 오래됨 → 이 문서를 우선.

---

## 12. 용어 설명: "UNI를 고정한다(frozen)"

- **고정 = UNI의 내부 가중치를 학습 중에 바꾸지 않고 그대로 쓴다.** UNI(ViT-L, 3.03억 파라미터, 병리 사전학습)는 패치 한 쌍을 요약 숫자(20x 1024-d, 5x 1024-d)로 바꾸는 **특징 추출기**로만 쓰고, 그 위의 **작은 출력층(선형 또는 MLP)만 무작위 초기값에서 학습**한다.
  `패치 → [UNI: 고정] → 임베딩 → [작은 출력층: 학습] → EGFR 확률`
- 비교: **파인튜닝** = UNI도 함께 조금씩 학습(5 epoch 만에 검증 AUC 0.48~0.54로 붕괴해 중단), **처음부터 학습** = 사전학습 없는 CNN 전체를 무작위에서 학습(0.38~0.44).
- 고정이 효과적인 이유 [추정]: 학습할 부분이 작아서(양성 환자 약 42명) 환자를 외울 여지가 적다. 또 임베딩을 한 번만 뽑아 `data/processed/uni_embeddings_egfr.pt`에 캐시해 두면 출력층 학습이 몇 분이면 끝난다(이미지를 다시 읽지 않음).
- 구분: Cox 파일럿의 "몸통 고정(frozen)"은 **Cox로 사전학습한 우리 CNN**의 몸통을 고정한 것(`freeze_backbone: true`, 고정부는 BatchNorm 통계와 dropout도 eval)이지 UNI와는 무관하다.

## 13. 외부 조언(친구) 제안별 확인 결과와 결론 (2026-10-19)

| # | 친구 제안 | 확인 방법 | 결과 | 결론 | 상태 |
|---|---|---|---|---|---|
| 1 | 검증 loss를 찍어 보고 loss 설계를 점검 | 손실 곡선 + 상수 예측 기준선(split별 1.066~1.291, split 42는 1.074) | 학습 손실 1.1→0.7로 하강, 검증 손실은 epoch 0~1이 최저이고 이후 상승(마지막 1.82/2.76). 최저값도 대부분 기준선보다 높음(예: split 42에서 1.166/1.204) | 환자를 외우는 과적합. 손실은 패치 단위 BCE + pos_weight 5.74 + 환자 라벨 복사(버그는 아니지만 암기를 쉽게 함) | 완료 |
| 2 | BatchNorm/LayerNorm 사용 여부, 분포 차이 | 코드 확인 | 우리 CNN은 BatchNorm(공식 코드도 BN, 단 axis=1), UNI는 LayerNorm | 배치 통계가 병원 분포에 민감하다는 가설 | **미검증**(GroupNorm 비교는 GPU 필요) |
| 3 | 데이터가 너무 적어 공정한 비교는 한계 | split 5개 비교 | split별 AUC 0.17~0.67, sd 약 ±0.17 | 동의. 한계로 명시하고 CI·반복으로 보고 | 확인 |
| 4 | 라벨 정의는 분포(KL) 기반으로 검증 | other-only 환자를 테스트에서 제외하고 재채점 (KL 자체는 아직 안 함) | UNI 평균 0.636→0.664, 처음부터 학습은 약 +0.02, 46번 split은 오히려 하락(0.440→0.423) | 라벨 노이즈는 일부 영향이 있으나 46번 split의 원인은 아님 | **KL 검증 미실시** |
| 5 | t-SNE로 병원 교란 확인 | t-SNE, 병원 예측 정확도, 병원을 가린 CV(UNI 머리) | 병원 05/86/49가 덩어리, UNI 특징으로 병원 예측 0.78(다수 클래스 0.24), 병원을 가린 CV AUC 0.682~0.695 ≥ 무작위 CV 0.671~0.674 | UNI 신호는 병원 지름길이 아님. 86번 병원 덩어리에 EGFR+가 몰림(지름길 위험은 남음) | UNI만 완료, **처음부터 학습 CNN은 미검증** |
| 6 | 검증 먼저, 후보는 나중에 | CPU 진단 먼저 수행 | 위 결과 | 우선순위 조언 수용(GPU 확장 실험 보류) | 진행 중 |
| 7 | 기대치는 도메인 지식 필요 | – | 참고값: Coudray FFPE 0.687, 냉동 0.826 | ML로 답 불가, 교수님·문헌 확인 | 보류 |
| 총평 | "모델 성능이 원래 나쁜가 / 학습을 잘못했나 / 분포 KLD가 발산하나" | 위 전부 + split별 분포 거리 | 학습–테스트 구분 분류기 AUC 0.455~0.542(≈0.5), Gaussian KL 0.94~2.36, 병원 분포 TV 0.22~0.28 | 분포 차이는 아님. 학습은 과적합, 모델은 약한 신호(UNI 0.63~0.68) | 완료 |

**종합 결론:** 처음부터 학습한 CNN이 안 되는 주원인은 양성 환자 수십 명의 영상을 외우는 과적합이며, split 수준의 분포 차이, UNI 기준 병원 지름길, 라벨 노이즈는 주원인이 아니다. EGFR의 H&E 신호 자체가 약한 것이 한계를 더한다.
**친구 조언 중 남은 것:** (a) BatchNorm→GroupNorm 비교(GPU), (b) KL 기반 라벨 정의 검증, (c) 처음부터 학습 CNN의 병원 지름길 검증(GPU), (d) 46번 split이 모든 모델에서 어려운 이유(환자별 분석).

---

## 14. "UNI 위의 작은 출력층"은 정확히 어떻게 학습했나 (코드 `uni_head_cv.py::fit_predict` 기준 [확인])

- **입력:** 캐시된 UNI 패치 임베딩(20x 1024-d, 5x 1024-d; 변형에 따라 20x만 / 5x만 / 둘을 이어붙인 2048-d). 환자 EGFR 라벨을 그 환자의 **모든 패치에 복사**한 패치 단위 학습.
- **표준화:** 학습 패치의 평균/표준편차(std는 최소 1e-6)로 모든 입력을 표준화.
- **출력층:** `linear` = `nn.Linear(in,1)`; `mlp` = in→256→ReLU→Dropout(0.3)→64→ReLU→Dropout(0.3)→1. 무작위 초기화.
- **손실/최적화:** `BCEWithLogitsLoss(pos_weight = n_neg/n_pos of the training patches)`, Adam(lr 1e-3, weight decay 1e-4), batch 2048(에폭마다 셔플), 최대 40 epoch, **검증 손실이 5번 연속 개선 없으면 중단**하고 최저 시점의 가중치 사용. **하이퍼파라미터 튜닝 없음**(고정값).
- **검증 환자:** 교차검증(`uni_head_cv.py`, `uni_head_site_cv.py`)은 학습 환자의 15%를 환자 단위로 층화해 따로 떼어 조기 종료에 사용. split 실험(`uni_head_splits.py`)은 그 split의 val 환자를 사용(A의 CNN도 val 환자로 조기 종료했으므로 같은 조건).
- **예측/평가:** 테스트 패치 확률(sigmoid) → 슬라이드별 평균·최댓값 → 환자별 평균·최댓값. AUC/PR-AUC는 패치·슬라이드·환자 수준 모두 계산. 환자 단위 부트스트랩 CI(1000회)는 반복 평균 OOF 점수에 대해 환자를 복원 추출. 라벨 섞기 대조군은 환자 라벨을 무작위로 섞어 같은 절차를 반복(AUC 0.492).
- **반복:** `uni_head_cv.py`는 환자 단위 층화 5-fold × 20회(입력 3 × 머리 2 = 6변형). `uni_head_splits.py`는 split 42~46 × 변형 6 × 무작위 초기값 5회.
- **다른 UNI 기반 실험과의 차이**
  - `uni_embedding_ablation.py`(초기): 표준화 없음, batch 512, 최대 200 epoch/patience 15, 같은 MLP(256-64), 5 seed, split 42 고정, 검증 F1로 임계값 선택.
  - `slide_level/`(UNI-v2, TRIDENT 특징 1536-d, 환자 462명): 환자별 평균 풀링 → `StandardScaler` + `LogisticRegressionCV`(Cs 1e-5~1e-1, 내부 3-fold, `class_weight=balanced`); ABMIL은 환자 단위 bag, lr 2e-4, wd 0.01, 최대 60 epoch/patience 10, 패치 최대 4000개, 5 seed. 입력 특징이 UNI v1이 아니라 **UNI-v2/UNI2-h**(다른 저장소에서 가져온 파일)이므로 두 계열을 섞어 비교하지 말 것.
  - `uni_egfr_train.py`(UNI 고정 + **MMA** + head, 8.46M 학습 파라미터): 이미지를 매번 다시 읽고 UNI를 통과(1회 약 3.5시간), lr 1e-4, wd 1e-4, batch 32, patience 8. 결과 0.615.

## 15. UNI 임베딩은 어떻게 만들었나 (`cache_uni_embeddings.py`, `model/uni_encoder.py` [확인])

- 모델: **UNI v1**(MahmoodLab/UNI, timm `vit_large_patch16_224`, 3.03억 파라미터, CC BY-NC-ND, HuggingFace 승인 필요; **UNI2-h는 접근 승인이 없음**). 가중치 고정, eval 모드.
- 전처리: 256×256 패치를 224×224로 bilinear 리사이즈, ImageNet 평균/표준편차로 정규화.
- 출력: ViT 마지막 층의 토큰 중 **CLS를 버리고 14×14 패치 토큰의 전역 평균**(AdaptiveAvgPool) = 1024-d. 20x와 5x 패치를 각각 통과시켜 `local_emb`, `global_emb`로 저장. (일반적인 UNI 사용은 CLS 토큰이므로 우리 선택이 다름.)
- 범위: `egfr_uni` 설정의 인덱스(종양 패치, 슬라이드당 ≤300, seed 20240924로 샘플링) 전체 158,629패치, 환자 471명. 캐시의 `split` 열은 seed 42 split이며 다른 split(43~46)은 환자 ID로 다시 계산해서 쓴다. 공간 맵(1024×14×14)은 용량 때문에 저장하지 않아 **MMA 실험에는 이 캐시를 쓸 수 없다**.

## 16. 개념과 용어 사전 (사용자에게 설명한 내용 모음)

- **패치 단위 vs 환자 단위 학습:** 패치 단위는 환자 라벨을 모든 패치에 복사해 패치마다 손실을 계산(논문도 동일). 환자 단위(MIL)는 패치들을 한 묶음으로 보고 묶음당 라벨 하나. 우리 비교에서 차이는 약 0.03.
- **슬라이드 AUC:** 슬라이드의 패치 확률 평균(MEAN) 또는 최댓값(MAX)으로 슬라이드 점수를 만든 뒤 ROC-AUC(0.5 = 무작위).
- **PR-AUC:** 정밀도-재현율 곡선 아래 면적. **무작위 기준은 양성 비율**(EGFR 약 0.13~0.14)이지 0.5가 아님.
- **환자 단위 부트스트랩 CI:** 환자를 복원 추출해 AUC를 반복 계산한 2.5~97.5 백분위. 같은 환자의 패치는 서로 독립이 아니므로 환자 단위로 뽑아야 정직한 구간이 나온다(Coudray: 타일 단위 CI 0.746–0.761 vs 슬라이드 단위 0.628–0.979).
- **C-index:** 생존 분석의 AUC 비슷한 지표(두 환자 중 위험 점수가 높은 쪽이 먼저 사망했는가, 0.5 = 무작위). **Cox 손실:** 시간과 사건(사망/중도절단)을 모두 쓰는 생존 손실. **중도절단(censoring):** 추적 종료 시점에 생존 중인 환자.
- **상수 예측 기준선:** 모든 패치에 같은 값을 내는 모델의 손실. 가중 BCE에서 학습 데이터 기준 최적 상수는 q=0.5이고 검증 손실은 split별 약 1.07~1.29. 모델의 검증 손실이 이보다 낮아야 "정보를 학습"한 것.
- **고정(frozen) / 파인튜닝 / 처음부터:** 12절 참조.
- **BatchNorm vs LayerNorm:** BatchNorm은 배치 통계로 정규화(배치 구성과 병원 분포에 민감), LayerNorm은 샘플 단위(배치 무관). 우리 CNN은 BatchNorm, UNI는 LayerNorm.
- **KL 발산:** 두 분포의 차이(0 = 동일, 비대칭). 고차원·소표본에서는 불안정해서 PCA 후 가우시안 근사나 분류기 기반 대안을 쓴다(`analyze_split_shift.py`는 PCA-10 가우시안 KL을 사용).
- **환자 겹침(leakage):** 같은 환자가 학습과 테스트에 섞이는 것. 모든 분할은 환자 단위.
- **MIL 집계(논문):** 인스턴스 기반(MAX, MEAN, RF)과 임베딩 기반(HipoMap, CAMIL). 우리는 MEAN/MAX와 ABMIL만 구현.

## 17. 의사결정 로그 (시간순)

- 10/1 랩미팅: 환자 단위 층화, 패치 단위 평가 후 슬라이드 단위, 파운데이션 모델 비교. 연구는 "재현이 아니라 일반화 연구".
- 10/14: 논문 본문·Supplementary·Coudray 2018 원문 정독. ALK는 TCGA에서 학습 불가(재배열 5명) → **ALK 하지 않기로 결정**. 비교군 설계: 처음부터 학습한 Inception v3 vs DeepPATHO 스타일. 단일 split 한계 → 반복 평가 도입.
- 10/15: Sai가 "처음부터 학습이 낫다, ALK 파인튜닝은 수렴 안 함", "다른 유전자는 생존 사전학습 추천". 교수님은 "처음부터 학습, UNI 써도 됨, 생존 사전학습은 무리하지 말 것". 사용자가 "소형 모델 + UNI(고정)"를 먼저 해 보자고 제안, **PPT는 잊기로** 함.
- 10/17: 배치 B(UNI 머리, 교차검증)와 A(처음부터 5 split, 약 29시간) 실행. 사용자가 A를 5 split로 설정하도록 지시(기존 seed 42 + 새 4개).
- 10/19: B를 A와 같은 split에서 실행, 라벨 노이즈·분포·병원 진단, 생존 전처리와 Cox 사전학습 파일럿 시작, 외부 조언 반영(검증 먼저). 사용자의 핵심 목표: **"(처음부터 학습) 기존 모델 성능이 잘 나와야 한다"**.

## 18. 분석 재현 명령 모음 (작업 폴더에서, 모두 `PYTHONPATH=src`)

```
python -m deeppatho_gen.uni_head_cv --out-dir runs/egfr_uni_head_cv --n-repeats 20 --perm-repeats 3     # B 교차검증
python -m deeppatho_gen.uni_head_splits                                                                  # B, A와 같은 split
python -m deeppatho_gen.uni_head_site_cv --n-repeats 10                                                  # 병원 단위 vs 무작위 CV
python scripts/summarize_cv_scratch.py                                                                   # A 5 split 집계
python scripts/analyze_label_noise_by_split.py                                                           # other-only 영향
python scripts/analyze_split_shift.py                                                                    # split별 분포 차이
python -m deeppatho_gen.survival_data                                                                    # 생존 표(네트워크 필요)
python -m deeppatho_gen.survival_uni_cox                                                                 # UNI + Cox C-index
python scripts/plot_analysis_figures.py                                                                  # 진단 그림
bash scripts/run_cv_scratch.sh        # A(처음부터 5 split) 재개용, 이미 완료 상태라 건너뜀
bash scripts/run_cox_transfer.sh mma:42 inception:42   # Cox 파일럿 재개
```
각 스크립트의 출력 폴더는 4절·6절 참조. 처음부터 학습 1회는 약 3.5시간(공유 GPU), B 계열은 수 분.

## 19. 사용자에게 아직 확인해야 하는 것(새 세션 첫 질문 후보)

1. Sai 교수님의 모델 파일을 받았는가(받았다면 `h5py`로 구조 확인부터; `load_model` 금지, 외부 파일은 새 폴더에서 `python3 -I`).
2. Cox 파일럿 결과가 나왔는가(`runs/cox_transfer/runner.log`), 생존 사전학습을 계속할지(교수님은 무리하지 말라고 함).
3. 다음 우선순위: 남은 진단 4개(46번 split 환자별 분석, KL 라벨 검증, 학습 곡선, 활성화 변이 라벨 B) 중 무엇부터, 그리고 GPU 실험(GroupNorm, 색 정규화, 환자 균형 샘플링/MIL, 병원 가린 CNN) 선택.
4. 교수님과 정한 결정(유전자 범위, 교차검증 투자 기준)과 PR #1(`origin/main` 위로 rebase, 푸시 전 확인)의 상태.
