from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# Thứ tự 26 nhãn của EMOTIC — cột thứ i trong {split}_cat.npy. Không được đổi thứ tự.
EMOTIC_CATEGORIES: List[str] = [
    "Affection", "Anger", "Annoyance", "Anticipation", "Aversion", "Confidence",
    "Disapproval", "Disconnection", "Disquietment", "Doubt/Confusion", "Embarrassment",
    "Engagement", "Esteem", "Excitement", "Fatigue", "Fear", "Happiness", "Pain",
    "Peace", "Pleasure", "Sadness", "Sensitivity", "Suffering", "Surprise", "Sympathy", 
    "Yearning",
]


def test_scikit_ap(cat_preds: np.ndarray, cat_labels: np.ndarray, ind2cat: Dict[int, str]) -> float:
    """
    Calculate average precision per emotion category using sklearn library.
    cat_preds and cat_labels must have shape [26, num_samples].
    """
    ap = np.zeros(26, dtype=np.float32)
    for i in range(26):
        if cat_labels[i, :].sum() == 0:
            ap[i] = 0.0
        else:
            ap[i] = average_precision_score(cat_labels[i, :], cat_preds[i, :])
    return float(ap.mean())


# Báo pytest không coi hàm này là test (tên bắt đầu bằng "test_").
test_scikit_ap.__test__ = False


def compute_class_ap(cat_preds, cat_labels, label_names=EMOTIC_CATEGORIES):
    cat_preds = np.asarray(cat_preds)
    cat_labels = np.asarray(cat_labels)
    num_labels = len(label_names)

    if cat_preds.shape[0] != num_labels:
        cat_preds = cat_preds.T
    if cat_labels.shape[0] != num_labels:
        cat_labels = cat_labels.T

    rows = []
    for i, name in enumerate(label_names):
        y_true = cat_labels[i, :]
        y_score = cat_preds[i, :]
        rows.append({
            "emotion": name,
            "ap": average_precision_score(y_true, y_score),
            "num_positive": int(y_true.sum()),
        })
    return pd.DataFrame(rows)
