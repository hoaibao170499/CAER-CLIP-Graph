"""Test extract_split từ đầu đến cuối với detector giả (không cần ảnh EMOTIC, không tải model).

Cần numpy, pandas, PIL, tqdm. Chạy: .venv\\Scripts\\python.exe -m pytest tests/test_extract_split.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotic.face_extract import (  # noqa: E402
    FACE_ROWS_COLUMNS,
    crop_face,
    expand_and_clip,
    extract_split,
    parse_bbox,
    resize_region,
)

KP = 2.0
SIZE = 32
MARGIN = 0.2


def person(box, nose=None, leye=None, reye=None, lear=None, rear=None, score=9.0):
    points = [(0.0, 0.0, -5.0)] * 17
    for index, point in enumerate((nose, leye, reye, lear, rear)):
        if point is not None:
            points[index] = (float(point[0]), float(point[1]), score)
    return {"box": box, "score": 0.99, "keypoints": points}


# Ảnh a (320×240): người A có mặt rõ (YuNet), người B quay lưng.
PERSON_A = person((20, 20, 150, 230), nose=(80, 60), leye=(70, 50), reye=(90, 50))
FACE_A = {"box": (60, 35, 100, 80), "score": 0.9}
PERSON_B = person((170, 20, 300, 230), lear=(220, 50), rear=(250, 50))
# Ảnh b (200×300): người C nghiêng mặt, chỉ có mũi và một mắt → mặt partial từ keypoint.
PERSON_C = person((10, 10, 190, 290), nose=(100, 60), leye=(90, 50))
# Ảnh c (100×100): không có ai.
DETECTIONS = {
    (240, 320): ([PERSON_A, PERSON_B], [FACE_A]),
    (300, 200): ([PERSON_C], []),
    (100, 100): ([], []),
}


class FakeDetectors:
    def __init__(self):
        self.writable = []

    def detect(self, image_rgb):
        self.writable.append(bool(image_rgb.flags.writeable))
        return DETECTIONS[image_rgb.shape[:2]]


def make_dataset(root):
    rng = np.random.default_rng(0)
    images = {"a.png": (240, 320), "b.png": (300, 200), "c.png": (100, 100)}
    os.makedirs(os.path.join(root, "fake"), exist_ok=True)
    for name, (h, w) in images.items():
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(os.path.join(root, "fake", name))
    rows = [  # thứ tự cố ý xen kẽ ảnh để kiểm tra giữ đúng thứ tự dòng
        ("a.png", "[10, 10, 160, 235]", "['Happiness']"),       # 0: A → full
        ("b.png", "[0, 0, 200, 300]", "['Peace', 'Esteem']"),   # 1: C → partial
        ("a.png", "[165, 10, 310, 235]", "['Fatigue']"),        # 2: B quay lưng → không có mặt
        ("c.png", "[0, 0, 100, 100]", "['Pain']"),              # 3: không có ai → không có mặt
        ("a.png", "[15, 15, 155, 232]", "['Pleasure']"),        # 4: lại là A → dùng chung mặt với dòng 0
    ]
    csv_path = os.path.join(root, "train.csv")
    pd.DataFrame({"Folder": "fake", "Filename": [r[0] for r in rows], "BBox": [r[1] for r in rows],
                  "Categorical_Labels": [r[2] for r in rows]}).to_csv(csv_path, index=False)
    return csv_path


def run_extract(tmp):
    csv_path = make_dataset(tmp)
    out_dir = os.path.join(tmp, "out")
    detectors = FakeDetectors()
    rows = extract_split(csv_path, tmp, out_dir, "train", detectors, kp_thresh=KP, margin=MARGIN, size=SIZE)
    return rows, out_dir, detectors


def load_image(root, name):
    return np.array(Image.open(os.path.join(root, "fake", name)).convert("RGB"))


def test_extract_split_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        rows, out_dir, detectors = run_extract(tmp)
        saved = pd.read_csv(os.path.join(out_dir, "train_face_rows.csv"))
        faces = np.load(os.path.join(out_dir, "train_faces.npy"))

        assert list(saved.columns) == FACE_ROWS_COLUMNS
        assert saved["row"].tolist() == [0, 1, 2, 3, 4], "phải giữ đúng thứ tự dòng của CSV"
        assert saved["Filename"].tolist() == ["a.png", "b.png", "a.png", "c.png", "a.png"]
        assert saved["kind"].fillna("").tolist() == ["full", "partial", "", "", "full"]

        # 3 mặt cho 5 dòng: đúng ca từng gây ValueError khi chép buffer sang faces.npy.
        assert faces.shape == (3, SIZE, SIZE, 3)
        assert saved["face_index"].tolist() == [0, 2, -1, -1, 1]  # ảnh a xử lý trước (groupby theo thứ tự xuất hiện)
        assert not os.path.exists(os.path.join(out_dir, "train_faces.tmp.npy"))
        assert saved["face_shared"].tolist() == [False, False, False, False, True]
        assert all(detectors.writable), "ảnh đưa vào detector phải ghi được (tránh warning của torch.from_numpy)"

        assert parse_bbox(saved.loc[0, "person_box"]) == PERSON_A["box"]
        assert parse_bbox(saved.loc[2, "person_box"]) == PERSON_B["box"]
        assert saved["person_box"].isna()[3], "không có ai trong bbox thì person_box rỗng"
        assert parse_bbox(saved.loc[0, "face_box"]) == FACE_A["box"]
        assert saved["face_box"].isna()[[2, 3]].all() and saved["crop_box"].isna()[[2, 3]].all()


def test_faces_are_exactly_the_crop_box_pixels():
    with tempfile.TemporaryDirectory() as tmp:
        _, out_dir, _ = run_extract(tmp)
        saved = pd.read_csv(os.path.join(out_dir, "train_face_rows.csv"))
        faces = np.load(os.path.join(out_dir, "train_faces.npy"))
        for r in saved[saved.face_index >= 0].itertuples():
            image = load_image(tmp, r.Filename)
            region = tuple(int(v) for v in parse_bbox(r.crop_box))
            x1, y1, x2, y2 = region
            assert x2 - x1 == y2 - y1 and 0 <= x1 and 0 <= y1 and x2 <= image.shape[1] and y2 <= image.shape[0]
            np.testing.assert_array_equal(faces[r.face_index], resize_region(image, region, SIZE))
            fx1, fy1, fx2, fy2 = parse_bbox(r.face_box)  # lưu làm tròn 2 chữ số thập phân
            assert abs(r.short_side - min(fx2 - fx1, fy2 - fy1)) < 0.02
    # crop_face (dùng ở nơi khác) phải cắt đúng vùng expand_and_clip như extract_split.
    image = np.random.default_rng(1).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    np.testing.assert_array_equal(crop_face(image, FACE_A["box"], MARGIN, SIZE),
                                  resize_region(image, expand_and_clip(FACE_A["box"], MARGIN, (320, 240)), SIZE))


def test_no_face_at_all():
    # Chỉ lấy dòng 3 (ảnh không có ai): faces.npy rỗng nhưng vẫn ghi được và đọc lại được.
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = make_dataset(tmp)
        df = pd.read_csv(csv_path)
        df.iloc[[3]].to_csv(csv_path, index=False)
        out_dir = os.path.join(tmp, "out")
        rows = extract_split(csv_path, tmp, out_dir, "train", FakeDetectors(), kp_thresh=KP, margin=MARGIN, size=SIZE)
        assert rows["face_index"].tolist() == [-1]
        assert np.load(os.path.join(out_dir, "train_faces.npy")).shape == (0, SIZE, SIZE, 3)


if __name__ == "__main__":
    for test in (test_extract_split_end_to_end, test_faces_are_exactly_the_crop_box_pixels, test_no_face_at_all):
        test()
        print("OK  ", test.__name__)
