"""Text study helpers for the repeated stratified 5-fold cross-validation (Sec. 5.4)."""
import numpy as np


FOLDS, REPEATS = 5, 10


def agree(Lab, pred):
    return np.array([[float(pred[n] is not None and a == pred[n]) for a in Lab[n]] for n in range(len(Lab))])


def class_rows(Lab, y, labels, idx):
    X = np.array([[[float(a == c) for a in Lab[n]] for c in labels] for n in idx]).reshape(-1, Lab.shape[1])
    return X, np.array([[float(c == y[n]) for c in labels] for n in idx]).reshape(-1)
