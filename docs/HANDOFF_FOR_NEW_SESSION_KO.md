# 새 서버·새 대화 인수인계 (2026-12-06)

이 문서는 **새 서버에서 새 Claude Code 대화를 시작할 때 맨 처음 읽는 파일**입니다. 사실은 "확인함", 추정은 [추정], 확인 못한 것은 [미확인]으로 구분합니다.

## 0. 사용자와 작업 규칙 (반드시 지킬 것)
- 사용자: 강 교수님 연구실 학부 연구생. 한국어로, 가르치듯이 설명. **검증된 사실만** 쓰고 추정과 미확인은 표시.
- 파일은 마크다운 링크로 가리킴(VS Code). 남에게 줄 글은 답변 첫 줄에 "Written for: ..." 한 줄. 교수님께 가는 글은 영어 + 한국어.
- **사용자의 새 명시적 허락 없이는 아무것도 삭제하지 않는다.** push도 사용자가 직접.
- GitHub 커밋에 Claude 표시 금지 (Co-Authored-By 등 넣지 않음).
- 에이전트를 사용자가 요청하지 않으면 띄우지 않음.
- 평가는 항상 [STANDARD_SPEC_KO.md](/home/hailey/EGFR-feasibility/docs/STANDARD_SPEC_KO.md)의 표준을 따름 (아래 요약).

## 1. 연구 질문과 지금까지의 위치
- 질문: TCGA-LUAD H&E로 EGFR 변이(E19del + L858R 양성)를 예측할 수 있는가, 그리고 DeepPATHO(Kosaraju 2025)의 방법이 EGFR에도 통하는가.
- 코호트: 라벨이 있는 448명(양성 36), 환자당 슬라이드 1장. 라벨 `DeepPATHO-Generalizability/data/raw/egfr_prof/groups.csv` (교수님 엑셀 기반: WT 457, L858R 21, E19del 20, rare 9, unknown 15).
- 대표 결과(모두 TCGA-only, 5 seeds 평균 ± SD, slide-level ABMIL, frozen UNI2-h): balanced F1 0.643 ± 0.117, PR-AUC 가중 0.822 ± 0.083, 무가중 0.446 ± 0.200. 상세: `reports/abmil_patchcount/README_KO.md`, `reports/abmil_reg/README_KO.md`.
- 핵심 발견: 모든 파인튜닝과 ABMIL이 **과적합**(train loss → 0, val loss 상승). 원인 진단은 양성 패치에서 val loss가 오르는 것. 정규화로 곡선은 완화되지만 test 성능 향상은 확인되지 않음. 전체 정리 `reports/overfit/SUMMARY_KO.md`.
- 교수님께 드릴 중간보고 초안(영어 + 한국어): `reports/interim_2026-12/` (보냈는지는 사용자에게 확인).

## 2. 자산 위치 (옛 서버 기준 경로, 같은 경로로 복사)
| 무엇 | 경로 | 비고 |
|---|---|---|
| 기존 코드·결과 | `/home/hailey/DeepPATHO-Generalizability` | git 브랜치 reproducible-package, **커밋 안 된 변경 100여 개** |
| 모든 20x 패치(JPEG+UNI2-h 임베딩) | `data/processed/patch_all_20x` (187G) | 534장, 6,840,258패치 |
| 5x 이미지 블록 | `data/processed/patch_all_5x` (15G) | 20x와 정렬됨 |
| 캐시된 패치와 임베딩 | `data/processed/patch_cache`, `uni2h_embeddings_egfr.pt` | ABMIL 실험이 사용 |
| 원본 슬라이드 | **삭제됨 (12/05)** | GDC에서 재다운로드 가능(약 6~7시간 추정), md5 목록 `data/raw/*_md5.txt` |
| 새로 시작할 폴더 | `/home/hailey/EGFR-feasibility` | 아직 비어 있음 (docs/STANDARD_SPEC_KO.md만) |
| 공개 코드 참고 | `/home/hailey/replication/DeepPATH` | ncoudray/DeepPATH를 clone만 함 |

복사: `bash scripts/migrate_to_new_server.sh user@새서버 [go|verify]` (설명 `docs/SERVER_MIGRATION.md`). 로그인 정보와 토큰은 복사하지 않으니 새 서버에서 다시 로그인(Hugging Face UNI2-h는 승인된 계정 필요).

## 3. 평가 표준 요약 (교수님 지시)
고정 분할 seed 42~46, 환자 단위 층화 70/15/15 · balanced 가중치(학습과 평가, sklearn) · 임계값 = validation 음성의 FDR 5% · balanced P/R/F1(micro + sample_weight, 전부 음성이면 0.5) · PR-AUC 가중과 무가중 (ROC-AUC 제외) · TP/FP/FN/TN 개수와 가중값 · slide-level과 patch-level 따로 · test는 선택에 쓰지 않음 · "TCGA-only" 표기. 미확정 3가지는 STANDARD_SPEC_KO.md에 있음.

## 4. 이번 세션에서 확인한 사실
- **DeepPATH (Coudray 2018)와 DeepPATHO (Kosaraju 2025)는 다른 논문.** 기존 코드는 DeepPATHO를 **재구현**한 것이고(공식 코드를 그대로 실행한 것이 아님), `deeppath_style/`은 DeepPATH 절차를 따라 한 것.
- 공식 DeepPATH는 Python 3.6.5 + TensorFlow 1.9 + bazel. conda로 같은 환경(`/home/hailey/replication/envs/dp_tf19`)을 만들었으나 이 서버 GPU(RTX PRO 5000 Blackwell)에서 **cuBLAS GEMM 오류**로 실패. Docker, podman 없음(sudo 비밀번호 필요). 시험 코드 `replication/gpu_check.py` (placeholder로 입력해야 상수 폴딩을 피함).
- **EAGLE (Nature Medicine 2025):** 가중치와 코드는 Hugging Face `MCCPBR/EAGLE` (cc-by-nc-sa-4.0, GigaPath 초기화). 같은 이름의 arXiv 2502.13027은 다른 모델. 외부 AUC는 검색상 0.870(내부 0.847), 신속 PCR 검사 최대 43% 감소. **"TCGA 외부 0.860"과 "NeurIPS 2025 TCGA UNI+ABMIL 0.77"은 확인 못함.** EAGLE 학습 데이터의 TCGA 포함 여부 [미확인].
- Phikon-v2 사전학습에 TCGA 슬라이드 29,502장 포함(모델 카드) → TCGA 평가 누수 위험. 예전 Phikon-v2 EGFR 실험에 해당.
- **TRIDENT**: 공식 저장소 mahmoodlab/trident (로컬 메타데이터상 라이선스 CC BY-NC-ND 4.0). 이 서버의 conda 환경 `trident`는 삭제된 `~/solo-gbmlgg-paper/TRIDENT`를 가리키는 editable 설치라서 소스가 없음 [import 실패는 추정]. 슬라이드가 필요.
- 양성 수: 우리 라벨 41명(E19del 20 + L858R 21), 사용 가능 36명. 다른 곳의 "43명", "other 22명", "KRAS 171명"은 우리 값과 다름(미확정).

## 5. 결정된 방향 (사용자, 12/06)
기존 실험이 맥락 없이 쌓여 이해가 부족하다고 느껴 **새 폴더에서 처음부터 다시 시작**. 교수님이 정한 표준(임계값, 가중치, 분할 등)은 그대로. **공개된 검증 파이프라인을 먼저 재현한 뒤 바꾸고, 모든 단계를 사용자가 이해하며 진행.** 옛 폴더는 보관만 하고 지우지 않음.

## 6. 계획 (한 단계씩, 매 단계 설명하고 사용자 확인)
0. 새 서버 점검: GPU와 드라이버, 여유 공간(500GB 이상), Docker 유무, 복사 후 `docs/SERVER_MIGRATION.md`의 확인 절차.
1. 기존 코드 지도: 어떤 파일이 어떤 숫자로 이어졌는지 한 장으로 정리 (읽기만).
2. 재현 대상 선택(사용자 결정). 후보와 상태:
   - CLAM/TRIDENT 계열(UNI2-h + ABMIL과 같은 구조): 환경 문제 없음, 슬라이드 재다운로드 필요, 저장소 확인 안 함.
   - DeepPATH: 논문 EGFR 슬라이드 AUC 0.826과 비교 가능, 타일링은 그대로 가능, 학습은 최신 환경 이식 필요(새 서버 GPU가 구형이면 공식 환경 가능성).
   - EAGLE: 공개 가중치 추론, 라이선스와 TCGA 포함 여부 확인 필요.
3. 재현이 끝나면 위 평가 표준을 얹고, 바뀐 점을 모두 기록.
4. 이후 실험 확장.

## 7. 열려 있는 일
- 교수님께: 중간보고 전달, 질문(체크포인트 기준, 파인튜닝 중단 여부, balanced F1 정의, 새 방향 동의). 지난 미팅 요청 중 DeepPATHO 누락 파일 Slack 공유와 히스토그램 y축 수정은 확인 필요.
- 코드 백업: 커밋하지 않은 변경이 많음. GitHub 저장소 haileybaileyo/Evaluation-of-DeepPATHO-Generalizability-for-Multi-Gene-Mutation-Prediction-in-TCGA에 올릴지 사용자에게 물을 것(서버에 GitHub 자격증명 없음).
- `gbmlgg_features_uni_v2`(50G)는 서버에 하나뿐인 사본이며 계속 필요한지 사용자 미정.
