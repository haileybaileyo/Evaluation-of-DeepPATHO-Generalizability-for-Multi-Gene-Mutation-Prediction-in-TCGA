"""Class weighting through scikit-learn (prof 10/30 + 11/05: use a standard library, same weights in training and in the test metrics).
  pos_weight(y)       torch BCEWithLogitsLoss pos_weight = w_pos / w_neg from sklearn compute_class_weight('balanced'), w_c = n / (2 n_c)
  balanced_prf(y, p)  precision / recall / F1 with sample_weight = compute_sample_weight('balanced', y) and average='micro'
                      (prof 11/05: a classifier that predicts "negative" for everyone must score P = R = F1 = 0.5; with sample_weight, only
                      average='micro' gives that, 'weighted'/'macro' give 0.25/0.50/0.33. micro with sample_weight = weighted accuracy = balanced accuracy)
  balanced_auc / balanced_ap   roc_auc_score / average_precision_score with the same sample_weight (ROC-AUC is unchanged by class weights, PR-AUC is not)
Equations: docs/weighting_equations.md."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight


def pos_weight(y):
    y = np.asarray(y).astype(int); w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    return float(w[1] / w[0])


def balanced_prf(y, pred):
    y = np.asarray(y).astype(int)
    return precision_recall_fscore_support(y, pred, average="micro", zero_division=0, sample_weight=compute_sample_weight("balanced", y))


def balanced_auc(y, score):
    y = np.asarray(y).astype(int); return roc_auc_score(y, score, sample_weight=compute_sample_weight("balanced", y))


def balanced_ap(y, score):
    y = np.asarray(y).astype(int); return average_precision_score(y, score, sample_weight=compute_sample_weight("balanced", y))
