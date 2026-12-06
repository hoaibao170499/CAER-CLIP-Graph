from typing import Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from . import CAERS_CATEGORIES


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def to_class_indices(preds) -> np.ndarray:
    """Logits/xác suất [N, C] → argmax; one-hot [N, C] → argmax; chỉ số lớp [N] → giữ nguyên."""
    preds = _to_numpy(preds)
    if preds.ndim == 2:
        return preds.argmax(axis=1)
    if preds.ndim == 1:
        return preds.astype(np.int64)
    raise ValueError(f"Expected shape [N] or [N, C], got {preds.shape}")


def compute_metrics(preds, labels, average: str = "macro") -> Dict[str, float]:
    """Accuracy + precision/recall/F1 cho CAER-S.

    Args:
        preds: logits/xác suất [N, C] hoặc chỉ số lớp dự đoán [N].
        labels: chỉ số lớp thật [N] hoặc one-hot [N, C].
        average: "macro" (mặc định, mỗi lớp có trọng số như nhau), "weighted" hoặc "micro".
            Ghi rõ kiểu average khi báo cáo trong bài báo.
    """
    y_pred = to_class_indices(preds)
    y_true = to_class_indices(labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def compute_class_report(preds, labels, label_names: Sequence[str] = CAERS_CATEGORIES) -> pd.DataFrame:
    """Precision, recall, F1 và support cho từng lớp (giống compute_class_ap của EMOTIC)."""
    y_pred = to_class_indices(preds)
    y_true = to_class_indices(labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(label_names))), average=None, zero_division=0
    )
    return pd.DataFrame({
        "emotion": list(label_names),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support.astype(int),
    })


def compute_confusion_matrix(preds, labels, num_classes: int = len(CAERS_CATEGORIES)) -> np.ndarray:
    """Ma trận nhầm lẫn [C, C]: hàng = lớp thật, cột = lớp dự đoán."""
    y_pred = to_class_indices(preds)
    y_true = to_class_indices(labels)
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
