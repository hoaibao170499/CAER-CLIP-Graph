from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class CAERSLoss(nn.Module):
    """Cross-entropy cho CAER-S (single-label, 7 lớp).

    - `logits`: [B, C], đầu ra THÔ của model. Không áp softmax/sigmoid trước
      (khác model EMOTIC, vốn trả về sigmoid(z) cho DiscreteLoss).
    - `target`: [B] chỉ số lớp (long), hoặc one-hot [B, C] (sẽ được argmax).
    - Lấy trung bình theo batch (reduction="mean"), khác DiscreteLoss của EMOTIC
      (lấy tổng), nên giá trị loss hai dataset không so sánh trực tiếp được.

    Args:
        class_weights: trọng số cho từng lớp (độ dài C), dùng khi dữ liệu lệch lớp. Mặc định None.
        label_smoothing: trong [0, 1). Mặc định 0.0 = cross-entropy thuần.
    """

    def __init__(
        self,
        class_weights: Optional[Union[Sequence[float], torch.Tensor]] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        if class_weights is not None:
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
        # register_buffer: tự chuyển theo model.to(device), không bị coi là tham số train.
        self.register_buffer("class_weights", class_weights)
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == 2:
            target = target.argmax(dim=1)
        weight = None if self.class_weights is None else self.class_weights.to(logits.device)
        return F.cross_entropy(
            logits.float(),
            target.long(),
            weight=weight,
            label_smoothing=self.label_smoothing,
        )
