"""Đọc dữ liệu EMOTIC (ảnh npy, text csv, mặt đã trích), Dataset và DataLoader.

Nhánh mặt: chỉ mẫu có mặt rõ mới mang ảnh mặt. Mẫu không có mặt rõ không có ảnh mặt nào
(không điền 0, không điền nhiễu, không điền token thay thế); `collate_emotic` chỉ gom các mặt có thật
kèm `face_rows` là vị trí của chúng trong batch.
"""
import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import clip
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .utils import numpy_to_pil

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Chọn mặt rõ từ {split}_face_rows.csv (do emotic/face_extract.py sinh ra)
# ---------------------------------------------------------------------------

def select_valid_faces(rows: pd.DataFrame, conf_full: float, conf_partial: float, min_size: float) -> np.ndarray:
    """Vị trí mặt trong `{split}_faces.npy` cho từng người, hoặc -1 nếu không có mặt rõ.

    Mặt rõ: đã cắt được (face_index >= 0), cạnh ngắn của mặt trên ảnh gốc >= min_size, và
    conf >= conf_full (mặt toàn bộ) hoặc >= conf_partial (một phần mặt, ước lượng từ keypoint).
    """
    face_index = rows["face_index"].to_numpy(dtype=np.int64)
    kind = rows["kind"].fillna("").astype(str).to_numpy()
    conf = rows["conf"].to_numpy(dtype=np.float64)
    short_side = rows["short_side"].to_numpy(dtype=np.float64)
    threshold = np.where(kind == "full", conf_full, np.where(kind == "partial", conf_partial, np.inf))
    valid = (face_index >= 0) & (short_side >= min_size) & (conf >= threshold)
    return np.where(valid, face_index, -1)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class SplitData:
    context: np.ndarray
    body: np.ndarray
    labels: np.ndarray
    texts: List[str]
    faces: Optional[np.ndarray] = None        # [M, H, W, 3], chỉ các mặt cắt được
    face_index: Optional[np.ndarray] = None   # [N], vị trí trong `faces` hoặc -1 (không có mặt rõ)
    filenames: Optional[List[str]] = None     # [N], tên ảnh gốc (dùng cho bootstrap theo ảnh)

    def __post_init__(self):
        n = len(self.labels)
        if not (len(self.context) == len(self.body) == len(self.texts) == n):
            raise ValueError(
                "Context, body, labels và texts phải cùng số mẫu. "
                f"Got {len(self.context)}, {len(self.body)}, {n}, {len(self.texts)}."
            )
        if self.face_index is None:
            self.face_index = np.full(n, -1, dtype=np.int64)
        if len(self.face_index) != n:
            raise ValueError(f"face_index có {len(self.face_index)} dòng, cần {n}.")
        if (self.face_index >= 0).any():
            if self.faces is None:
                raise ValueError("Có mẫu mặt rõ nhưng không có mảng faces.")
            if int(self.face_index.max()) >= len(self.faces):
                raise ValueError("face_index trỏ ra ngoài mảng faces.")

    @property
    def face_valid_rate(self) -> float:
        return float((self.face_index >= 0).mean()) if len(self.face_index) else 0.0


class EmoticDataset(Dataset):
    def __init__(self, split: SplitData, preprocess: Callable, face_preprocess: Optional[Callable] = None):
        self.split = split
        self.labels = split.labels.astype(np.float32)
        self.preprocess = preprocess
        self.face_preprocess = face_preprocess or preprocess

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        split = self.split
        context = self.preprocess(numpy_to_pil(split.context[index]))
        body = self.preprocess(numpy_to_pil(split.body[index]))
        text = clip.tokenize(split.texts[index], truncate=True).squeeze(0)
        label = torch.from_numpy(self.labels[index])
        face_pos = int(split.face_index[index])
        face = self.face_preprocess(numpy_to_pil(split.faces[face_pos])) if face_pos >= 0 else None
        return context, body, text, face, label


def collate_emotic(batch):
    """Trả về (context, body, text, faces, face_rows, labels).

    faces: [F, 3, H, W] chỉ gồm các mặt có thật (F có thể bằng 0 → faces = None);
    face_rows: [F] vị trí trong batch của từng mặt.
    """
    contexts, bodies, texts, faces, labels = zip(*batch)
    rows = [i for i, face in enumerate(faces) if face is not None]
    face_tensor = torch.stack([faces[i] for i in rows], dim=0) if rows else None
    return (
        torch.stack(contexts, dim=0),
        torch.stack(bodies, dim=0),
        torch.stack(texts, dim=0),
        face_tensor,
        torch.tensor(rows, dtype=torch.long),
        torch.stack(labels, dim=0),
    )


# ---------------------------------------------------------------------------
# Đọc file và tạo DataLoader
# ---------------------------------------------------------------------------

def _load_split(split: str, data_root: str, text_root: str, face_root: Optional[str], face_rule: Optional[dict]) -> SplitData:
    texts_df = pd.read_csv(os.path.join(text_root, f"{split}.csv"))
    # context/body (~10 GB cả ba split) mở bằng memmap: chỉ đọc mẫu nào __getitem__ cần, không nạp hết vào RAM.
    # Nạp hết từng làm Kaggle hết RAM khi cell 8 gọi train_and_evaluate nhiều lần liên tiếp.
    data = SplitData(
        context=np.load(os.path.join(data_root, f"{split}_context.npy"), mmap_mode="r"),
        body=np.load(os.path.join(data_root, f"{split}_body.npy"), mmap_mode="r"),
        labels=np.load(os.path.join(data_root, f"{split}_cat.npy")),
        texts=texts_df["Output"].fillna("").tolist(),
        filenames=texts_df["Filename"].astype(str).tolist() if "Filename" in texts_df.columns else None,
    )
    if face_root:
        rows = pd.read_csv(os.path.join(face_root, f"{split}_face_rows.csv"))
        if len(rows) != len(data.labels):
            raise ValueError(f"[{split}] face_rows.csv có {len(rows)} dòng, npy có {len(data.labels)} dòng.")
        if data.filenames is not None and list(rows["Filename"].astype(str)) != data.filenames:
            raise ValueError(f"[{split}] Filename trong face_rows.csv không khớp thứ tự dòng của {split}.csv.")
        rule = face_rule or {}
        data.face_index = select_valid_faces(
            rows, rule.get("conf_full", 0.0), rule.get("conf_partial", 0.0), rule.get("min_size", 0.0)
        )
        data.faces = np.load(os.path.join(face_root, f"{split}_faces.npy"), mmap_mode="r")
        data.filenames = rows["Filename"].astype(str).tolist()
        data.__post_init__()
    return data


def load_data(
    data_root: str,
    text_root: str,
    face_root: Optional[str] = None,
    face_rule: Optional[dict] = None,
) -> Tuple[SplitData, SplitData, SplitData]:
    """face_root = None hoặc "" → không dùng mặt (mọi mẫu có face_index = -1)."""
    return tuple(_load_split(split, data_root, text_root, face_root, face_rule) for split in SPLITS)


def build_loader(
    split: SplitData,
    preprocess,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    face_preprocess=None,
) -> DataLoader:
    dataset = EmoticDataset(split, preprocess, face_preprocess)
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None:
        num_workers = 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=collate_emotic,
    )
