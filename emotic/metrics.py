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


def _mean_ap_rows(preds: np.ndarray, labels: np.ndarray) -> float:
    """mAP theo cùng quy ước với test_scikit_ap: lớp không có mẫu dương thì AP = 0. preds/labels: [N, 26]."""
    aps = [
        average_precision_score(labels[:, k], preds[:, k]) if labels[:, k].sum() > 0 else 0.0
        for k in range(labels.shape[1])
    ]
    return float(np.mean(aps))


def paired_bootstrap_map(preds_a, preds_b, labels, groups=None, n_boot: int = 1000, seed: int = 0) -> Dict[str, float]:
    """Khoảng tin cậy 95% của mAP(b) - mAP(a) khi lấy mẫu lại cả hai mô hình trên cùng các mẫu.

    preds_a, preds_b: [N, 26] (một seed) hoặc [S, N, 26] (nhiều seed; mAP lấy trung bình qua seed).
    labels: [N, 26]. groups: [N] mã nhóm để lấy mẫu lại theo nhóm (ví dụ tên ảnh, vì một ảnh có thể
    có nhiều người); None thì lấy mẫu lại theo từng người.
    """
    preds_a = np.asarray(preds_a, dtype=np.float64)
    preds_b = np.asarray(preds_b, dtype=np.float64)
    labels = np.asarray(labels)
    if preds_a.ndim == 2:
        preds_a = preds_a[None]
    if preds_b.ndim == 2:
        preds_b = preds_b[None]
    n = labels.shape[0]
    if preds_a.shape[1:] != labels.shape or preds_b.shape[1:] != labels.shape:
        raise ValueError(f"Shape lệch: {preds_a.shape}, {preds_b.shape}, labels {labels.shape}")

    if groups is None:
        groups = np.arange(n)
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]

    def score(index):
        map_a = np.mean([_mean_ap_rows(p[index], labels[index]) for p in preds_a])
        map_b = np.mean([_mean_ap_rows(p[index], labels[index]) for p in preds_b])
        return map_a, map_b

    full_a, full_b = score(np.arange(n))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        picked = rng.integers(0, len(members), size=len(members))
        index = np.concatenate([members[g] for g in picked])
        map_a, map_b = score(index)
        diffs[i] = map_b - map_a
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "mAP_a": float(full_a),
        "mAP_b": float(full_b),
        "diff": float(full_b - full_a),
        "ci_low": float(low),
        "ci_high": float(high),
        "n_boot": int(n_boot),
        "n_groups": int(len(members)),
    }
