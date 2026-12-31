"""Test emotic/face_viz.py: vẽ được mẫu full / partial / không có mặt, khung vẽ đúng toạ độ.

Cần matplotlib (backend Agg, không mở cửa sổ). Chạy: .venv\\Scripts\\python.exe -m pytest tests/test_face_viz.py
"""
import os
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from emotic.face_extract import parse_bbox  # noqa: E402
from emotic.face_viz import load_labels, read_box, sample_title, show_samples  # noqa: E402
from test_extract_split import run_extract  # noqa: E402


def drawn_boxes(fig):
    """gid của khung → list toạ độ (x1, y1, x2, y2) đã vẽ trên hình."""
    out = {}
    for ax in fig.axes:
        for patch in ax.patches:
            x, y = patch.get_xy()
            out.setdefault(patch.get_gid(), []).append((x, y, x + patch.get_width(), y + patch.get_height()))
    return out


def test_show_samples_draws_all_kinds_and_correct_boxes():
    with tempfile.TemporaryDirectory() as tmp:
        _, out_dir, _ = run_extract(tmp)
        rows = pd.read_csv(os.path.join(out_dir, "train_face_rows.csv"))
        faces = np.load(os.path.join(out_dir, "train_faces.npy"), mmap_mode="r")
        labels = load_labels(os.path.join(tmp, "train.csv"))
        assert labels[1] == "Peace, Esteem"

        shown = show_samples(rows, faces, tmp, labels, n=None, title="tất cả", show=False)
        fig = plt.gcf()
        assert len(shown) == 5
        boxes = drawn_boxes(fig)
        assert sorted(boxes["BBox"]) == sorted(parse_bbox(v) for v in rows["BBox"])
        assert sorted(boxes["crop_box"]) == sorted(parse_bbox(v) for v in rows["crop_box"].dropna())
        assert sorted(boxes["person_box"]) == sorted(parse_bbox(v) for v in rows["person_box"].dropna())
        titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
        assert sum("không có mặt" in t for t in titles) == 2 and any("Peace, Esteem" in t for t in titles)
        plt.close(fig)
        del faces  # đóng mmap, nếu không Windows không xoá được thư mục tạm


def test_old_csv_without_new_columns_still_works():
    with tempfile.TemporaryDirectory() as tmp:
        _, out_dir, _ = run_extract(tmp)
        rows = pd.read_csv(os.path.join(out_dir, "train_face_rows.csv")).drop(columns=["person_box", "face_box", "crop_box"])
        faces = np.load(os.path.join(out_dir, "train_faces.npy"))
        show_samples(rows, faces, tmp, labels=None, n=3, seed=1, show=False)
        fig = plt.gcf()
        assert set(drawn_boxes(fig)) == {"BBox"}
        plt.close(fig)


def test_empty_rows_and_helpers():
    empty = pd.DataFrame(columns=["row", "Folder", "Filename"])
    assert len(show_samples(empty, None, "", show=False)) == 0
    assert read_box(float("nan")) is None and read_box("") is None and read_box("[1, 2, 3, 4]") == (1, 2, 3, 4)
    title = sample_title({"row": 7, "kind": float("nan"), "n_people": 2}, ["x"] * 8)
    assert title.startswith("#7 không có mặt | 2 người")


if __name__ == "__main__":
    for test in (test_show_samples_draws_all_kinds_and_correct_boxes, test_old_csv_without_new_columns_still_works,
                 test_empty_rows_and_helpers):
        test()
        print("OK  ", test.__name__)
