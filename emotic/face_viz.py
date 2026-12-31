"""Xem mẫu EMOTIC kèm mặt đã cắt, để kiểm tra bằng mắt kết quả của emotic/face_extract.py.

Mỗi mẫu gồm 2 ô:
- trái: ảnh gốc, khung xanh = bbox người được gán nhãn (cột BBox), vàng = người mà detector chọn là người
  được gán nhãn (person_box), đỏ = vùng thật sự được cắt (crop_box); tiêu đề có nhãn cảm xúc;
- phải: mặt trong faces.npy, hoặc chữ "không có mặt".

face_rows.csv cũ (trước khi có person_box/crop_box) vẫn xem được, chỉ thiếu khung vàng và đỏ.
Các thư viện nặng chỉ được import bên trong hàm.
"""
import ast
import math
import os
from typing import Dict, List, Optional, Sequence

from .face_extract import parse_bbox

BOX_COLORS = {"BBox": "lime", "person_box": "yellow", "crop_box": "red"}


def load_labels(csv_path: str) -> List[str]:
    """Nhãn cảm xúc của từng dòng trong CSV gốc (cột Categorical_Labels), tra theo cột `row` của face_rows."""
    import pandas as pd

    return [", ".join(ast.literal_eval(value)) for value in pd.read_csv(csv_path)["Categorical_Labels"]]


def read_box(value):
    """Ô toạ độ trong face_rows ("[x1, y1, x2, y2]", rỗng hoặc NaN) → box hoặc None."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return parse_bbox(value)


def sample_boxes(record: Dict) -> Dict[str, Optional[tuple]]:
    """Các khung cần vẽ của một dòng face_rows: tên cột → box (bỏ cột không có hoặc rỗng)."""
    boxes = {}
    for column in BOX_COLORS:
        box = read_box(record.get(column))
        if box is not None:
            boxes[column] = box
    return boxes


def _is_blank(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or value == ""


def sample_title(record: Dict, labels: Optional[Sequence[str]] = None, label_chars: int = 60) -> str:
    kind = record.get("kind")
    head = f"#{int(record['row'])} "
    if _is_blank(kind):
        head += "không có mặt"
    else:
        head += f"{kind} conf {float(record['conf']):.2f} | {float(record['short_side']):.0f}px"
    head += f" | {int(record['n_people'])} người"
    if labels is None:
        return head
    text = labels[int(record["row"])]
    if len(text) > label_chars:
        text = text[: label_chars - 1] + "…"
    return head + "\n" + text


def show_samples(
    rows,
    faces,
    image_root: str,
    labels: Optional[Sequence[str]] = None,
    n: Optional[int] = 12,
    seed: int = 0,
    title: str = "",
    cols: int = 3,
    show: bool = True,
):
    """Vẽ tối đa `n` dòng của `rows` (DataFrame face_rows), lấy mẫu ngẫu nhiên theo `seed`.

    rows: face_rows đã lọc (ví dụ chỉ kind == "full"); faces: mảng {split}_faces.npy (có thể mmap);
    labels: kết quả load_labels(...) của đúng split đó, hoặc None.
    Trả về các dòng đã vẽ (để tra lại #row). show=False: không gọi plt.show(), hình vẫn là plt.gcf().
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    if len(rows) == 0:
        print(f"{title}: không có mẫu nào")
        return rows
    if n is not None and len(rows) > n:
        rows = rows.sample(n, random_state=seed)

    n_rows = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(
        n_rows, 2 * cols, figsize=(4.5 * cols, 3.1 * n_rows), squeeze=False,
        gridspec_kw={"width_ratios": [2, 1] * cols},
    )
    flat = axes.ravel()
    for ax in flat:
        ax.axis("off")

    for k, record in enumerate(rows.to_dict("records")):
        ax_image, ax_face = flat[2 * k], flat[2 * k + 1]
        image = Image.open(os.path.join(image_root, record["Folder"], record["Filename"])).convert("RGB")
        ax_image.imshow(image)
        for column, (x1, y1, x2, y2) in sample_boxes(record).items():
            ax_image.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                             edgecolor=BOX_COLORS[column], linewidth=1.5, gid=column))
        ax_image.set_title(sample_title(record, labels), fontsize=7)

        face_index = int(record["face_index"])
        if face_index >= 0:
            ax_face.imshow(faces[face_index])
        else:
            ax_face.text(0.5, 0.5, "không có mặt", ha="center", va="center", fontsize=8, transform=ax_face.transAxes)

    fig.suptitle(f"{title}  (xanh = bbox gán nhãn, vàng = người được chọn, đỏ = vùng cắt)", fontsize=10)
    fig.tight_layout()
    if show:
        plt.show()
    return rows
