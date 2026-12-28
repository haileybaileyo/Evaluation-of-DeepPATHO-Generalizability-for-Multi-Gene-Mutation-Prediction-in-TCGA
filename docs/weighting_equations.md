# Class weighting and FDR thresholds: equations (EGFR, binary WT vs E19del/L858R)

Notation: n0 / n1 = number of negative / positive samples, n = n0 + n1, K = 2 classes. Example used below: test split with n0 = 63, n1 = 5 (n = 68).
Every number in section 4 was checked against scikit-learn (`compute_class_weight`, `compute_sample_weight`, `confusion_matrix`, `balanced_accuracy_score`, torch `binary_cross_entropy_with_logits`).

## 1. Class weights (scikit-learn "balanced")

    w_c = n / (K * n_c)        ->  w_neg = 68/(2*63) = 0.540,   w_pos = 68/(2*5) = 6.8,   w_pos / w_neg = n0 / n1 = 12.6

Each class then carries the same total weight: sum_i w_{y_i} over class c = n/2 (34.0 for both classes here).
Library calls: `compute_class_weight('balanced', ...)` (per class) and `compute_sample_weight('balanced', y)` (per sample).

## 2. Training: weighted binary cross-entropy

    L = - (1/N) * sum_i  w_{y_i} * [ y_i log p_i + (1 - y_i) log(1 - p_i) ]

Our code uses `BCEWithLogitsLoss(pos_weight = n0/n1)` computed on the training set. This is the same loss up to the constant factor w_neg
(checked: weighted BCE with sklearn weights / pos_weight BCE = 0.5397 = w_neg), so the gradient direction is identical.

## 3. Evaluation: the same weights applied to the test confusion matrix

Raw counts TP, FP, FN, TN. Weighted counts (sklearn `confusion_matrix(..., sample_weight=w)`):

    TP_w = w_pos * TP     FN_w = w_pos * FN     TN_w = w_neg * TN     FP_w = w_neg * FP

Because weights are constant inside a class, TPR and TNR do not change; only precision does:

    recall_w (positive)   = TP / (TP + FN)                                  (= TPR)
    precision_w (positive)= w_pos TP / (w_pos TP + w_neg FP)                (precision as if both classes were equally frequent)
    weighted-average recall (average='weighted', sample_weight=w) = (TPR + TNR) / 2 = balanced accuracy

Without `sample_weight`, sklearn's `average='weighted'` weights the two per-class scores by class SIZE (n_c / n), so the majority class dominates.
Example, classifier that predicts "negative" for everyone (63/5):

| metric | support-weighted (no sample_weight) | class-balanced (sample_weight) |
|---|---|---|
| precision / recall / F1 | 0.86 / 0.93 / 0.89 | 0.25 / 0.50 / 0.33 |

For two classes we therefore report the positive-class metrics and the weighted confusion matrix, not a macro average.

## 4. Worked example (63 negatives, 5 positives; classifier gives TP=2, FP=4, FN=3, TN=59)

| quantity | raw | weighted |
|---|---|---|
| TP / FP / FN / TN | 2 / 4 / 3 / 59 | 13.6 / 2.16 / 20.4 / 31.84 |
| positive precision | 0.333 | 0.863 |
| positive recall | 0.40 | 0.40 |
| balanced accuracy = (0.40 + 0.937) / 2 | 0.668 | 0.668 |

## 5. Threshold rules (all chosen on VALIDATION only; flag if score >= t)

    FPR(t) = FP(t) / (FP(t) + TN(t))    = FP / all negatives     <- the "FDR" as described at the 10/30 meeting (standard name: false positive rate)
    FDR(t) = FP(t) / (FP(t) + TP(t))    = FP / all flagged       <- standard false discovery rate (1 - precision)

* `FPR <= alpha`: smallest t with FPR(t) <= alpha (alpha = 5%, 1%).
* `FDR <= alpha`: smallest t with FDR(t) <= alpha (nobody flagged if no t qualifies).
* `wF1-balanced`: t maximising the sample-weighted F1 (`average='weighted', sample_weight=w`) on validation. `wF1-support` is the same without `sample_weight` (rule used in the earlier runs).

Caveat: validation has about 62 negatives and 6 positives, so a 1% FPR means 0.6 false positives and a 1-5% FDR needs a flagged set with (almost) no false positives. Both are unstable at this sample size.

## 6. Why the F1 averaging matters for choosing the threshold (support-weighted vs class-balanced), 63 neg / 5 pos

`wF1-support`: `precision_recall_fscore_support(average='weighted')`, i.e. score ~ 0.93 * F1(neg) + 0.07 * F1(pos).
`wF1-balanced`: same call plus `sample_weight=compute_sample_weight('balanced', y)`, i.e. score ~ 0.5 * F1(neg) + 0.5 * F1(pos) on weighted counts.

| candidate threshold | prediction | wF1-support | wF1-balanced |
|---|---|---|---|
| C: flag nobody | TP 0, FP 0 | 0.891 | 0.333 |
| A: conservative | TP 1, FP 1 (recall 0.20) | **0.912** (best) | 0.518 |
| B: aggressive | TP 3, FP 10 (recall 0.60) | 0.857 | **0.717** (best) |

Under the support-weighted score "flag nobody" (0.891) beats finding 3 of 5 positives (0.857), so the validation maximiser sits at a high threshold. Under the balanced score the same maximiser moves to the aggressive threshold.
Effect on the real runs (UNI v1 + ABMIL, mean of 5 splits): recall 0.32 -> 0.64, false positives 3.8 -> 11.8 of 63 negatives (`runs/threshold_rules_summary.csv`, scripts/threshold_rules_all.py).

## 7. Where the balanced weighting is applied

| Stage | Weighted? | How |
|---|---|---|
| Training loss (ABMIL: patients; Inception and UNI2-h fine-tuning: patches) | yes | `BCEWithLogitsLoss(pos_weight = pos_weight(y_train))`, value from sklearn `compute_class_weight('balanced')` on the TRAINING labels |
| Early stopping on validation loss | yes | same `pos_weight` (from the training labels) inside the validation loss |
| Threshold selection (`wF1-balanced`) | yes | validation labels, `sample_weight=compute_sample_weight('balanced')` |
| Test weighted P/R/F1, balanced accuracy, weighted confusion matrix | yes | test labels, `sample_weight=compute_sample_weight('balanced')` |
| AUC, PR-AUC | no | threshold-free, computed on the raw test scores |
| Raw confusion matrix, positive-class precision / recall | no | raw counts (shown next to the weighted ones) |
| FPR <= 5% / 1% threshold rules | no | FPR is a rate inside the negatives, so class weights do not change it |
| Sampling | no | no oversampling / undersampling; stratification only in the patient split |

---
# 한국어 요약
1. 가중치: w_c = n / (2·n_c) → 음성 0.54, 양성 6.8 (비율 12.6 = n_neg/n_pos). sklearn `balanced`와 동일.
2. 학습: 가중 BCE. 코드의 `pos_weight = n_neg/n_pos`는 sklearn 가중치 손실에 상수 w_neg를 곱한 것과 같다 (수치로 확인: 0.5397).
3. 평가: 같은 가중치를 혼동행렬에 적용. TPR/TNR은 불변이고 precision만 바뀐다. `average='weighted'`에 sample_weight를 주면 (TPR+TNR)/2 = balanced accuracy.
   sample_weight 없이 쓰면 클래스 크기 비율로 평균해서 다수 클래스(음성)가 지배한다 (전부 음성 예측: 0.86/0.93/0.89 vs 균형 가중 0.25/0.50/0.33).
4. 임계값: FPR = FP/전체 음성 (회의에서 말한 "FDR"), 표준 FDR = FP/(FP+TP). 검증 데이터만 사용.
