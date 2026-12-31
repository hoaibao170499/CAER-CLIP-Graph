"""Trích mặt của người được gán nhãn trong EMOTIC, từ ảnh gốc.

Quy tắc (đã thống nhất với người dùng):
- Trong bbox có từ 2 người trở lên: người có thân to nhất (phần box nằm trong bbox lớn nhất) là người
  được gán nhãn. Chỉ lấy mặt của người này; người này không thấy mặt thì mẫu không có mặt, không lấy
  mặt của người khác.
- Cắt đúng một phần hoặc toàn bộ mặt; không cố lấy mặt nhỏ (ngưỡng kích thước áp dụng lúc train).
- Không điền 0, không thêm viền đen: vùng cắt luôn nằm trong ảnh và luôn vuông.

Các hàm hình học viết bằng Python thuần để test được mà không cần torch/cv2/numpy. Các thư viện nặng
chỉ được import bên trong hàm cần dùng.

Quy ước dữ liệu:
- box: (x1, y1, x2, y2) theo pixel ảnh gốc, x2 > x1, y2 > y1.
- person: {"box": box, "score": float, "keypoints": [(x, y, score)] * 17} theo thứ tự COCO
  (0 mũi, 1 mắt trái, 2 mắt phải, 3 tai trái, 4 tai phải, ...). score của keypoint là đầu ra
  `keypoints_scores` của Keypoint R-CNN (torchvision), không phải xác suất.
- face: {"box": box, "score": float} từ YuNet (cv2.FaceDetectorYN), score trong [0, 1].
"""
import ast
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]

NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = 0, 1, 2, 3, 4
FACE_POINTS = (NOSE, LEFT_EYE, RIGHT_EYE)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)

FACE_ROWS_COLUMNS = [
    "row", "Folder", "Filename", "BBox", "face_index", "kind", "conf", "short_side",
    "n_people", "area_ratio", "face_shared",
    # Toạ độ trên ảnh gốc, dạng "[x1, y1, x2, y2]" như cột BBox (đọc lại bằng parse_bbox); rỗng nếu không có.
    # person_box: người được chọn là người được gán nhãn; face_box: box mặt (YuNet hoặc ước lượng từ keypoint);
    # crop_box: vùng thật sự được cắt (đã nới lề, vuông, nằm trong ảnh), tức đúng các pixel trong faces.npy.
    "person_box", "face_box", "crop_box",
]


# ---------------------------------------------------------------------------
# Hình học cơ bản
# ---------------------------------------------------------------------------

def box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersect(a: Box, b: Box) -> Box:
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def contains_point(box: Box, x: float, y: float, margin: float = 0.0) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] - margin * w <= x <= box[2] + margin * w) and (box[1] - margin * h <= y <= box[3] + margin * h)


def box_center(box: Box) -> Tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def visible_points(person: Dict, indices: Sequence[int], kp_thresh: float) -> List[Tuple[int, float, float, float]]:
    """Các keypoint (chỉ số, x, y, score) có score >= kp_thresh."""
    out = []
    for k in indices:
        x, y, s = person["keypoints"][k]
        if s >= kp_thresh:
            out.append((k, float(x), float(y), float(s)))
    return out


# ---------------------------------------------------------------------------
# Chọn người được gán nhãn và mặt của người đó
# ---------------------------------------------------------------------------

def pick_labeled_person(people: Sequence[Dict], bbox: Box, min_inside_frac: float = 0.3):
    """Chọn người có phần box nằm trong bbox lớn nhất.

    Một người được tính là "ở trong bbox" khi ít nhất `min_inside_frac` diện tích box của họ nằm trong bbox.
    Trả về (person hoặc None, số người trong bbox, tỉ lệ diện tích người thứ hai / người thứ nhất).
    """
    scored = []
    for person in people:
        own = box_area(person["box"])
        inside = box_area(intersect(person["box"], bbox))
        if own > 0 and inside / own >= min_inside_frac:
            scored.append((inside, person))
    if not scored:
        return None, 0, 0.0
    scored.sort(key=lambda item: item[0], reverse=True)
    ratio = scored[1][0] / scored[0][0] if len(scored) > 1 else 0.0
    return scored[0][1], len(scored), ratio


def head_center(person: Dict, kp_thresh: float) -> Optional[Tuple[float, float]]:
    """Tâm đầu: trung vị toạ độ các điểm mũi, mắt, tai nhìn thấy được (None nếu không có điểm nào)."""
    points = visible_points(person, (NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR), kp_thresh)
    if not points:
        return None
    xs = sorted(p[1] for p in points)
    ys = sorted(p[2] for p in points)
    mid = len(points) // 2
    median = lambda v: v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2
    return median(xs), median(ys)


def face_points(person: Dict, kp_thresh: float, max_spread: float = 0.35) -> List[Tuple[int, float, float, float]]:
    """Điểm mũi/mắt nhìn thấy được và nằm gần tâm đầu của chính người này.

    Keypoint R-CNN đôi khi đặt một mắt lên đầu người đứng cạnh. Điểm cách tâm đầu hơn
    `max_spread` × chiều rộng box người bị bỏ, để không kéo mặt của người khác vào.
    """
    points = visible_points(person, FACE_POINTS, kp_thresh)
    center = head_center(person, kp_thresh)
    if not points or center is None:
        return []
    width = max(1.0, person["box"][2] - person["box"][0])
    return [p for p in points if math.dist((p[1], p[2]), center) <= max_spread * width]


def nearest_head_owner(face: Dict, people: Sequence[Dict], kp_thresh: float) -> Optional[Dict]:
    """Người có tâm đầu gần tâm mặt nhất (mỗi mặt chỉ thuộc về một người)."""
    cx, cy = box_center(face["box"])
    best, best_dist = None, float("inf")
    for person in people:
        center = head_center(person, kp_thresh)
        if center is not None:
            dist = math.dist((cx, cy), center)
            if dist < best_dist:
                best, best_dist = person, dist
    return best


def match_face(
    faces: Sequence[Dict], person: Dict, kp_thresh: float, people: Optional[Sequence[Dict]] = None,
    contain_margin: float = 0.1,
) -> Optional[Dict]:
    """Mặt (toàn bộ) của đúng người này.

    - Box mặt phải chứa ít nhất một điểm mũi/mắt hợp lệ của người đó (xem face_points).
    - Nếu truyền `people`: mặt phải thuộc về người này, tức người này có tâm đầu gần mặt nhất.
    Người không có mũi/mắt nhìn thấy (quay lưng, bị che hết) thì trả về None, không lấy mặt khác.
    """
    points = face_points(person, kp_thresh)
    if not points:
        return None
    candidates = [
        face for face in faces
        if any(contains_point(face["box"], x, y, contain_margin) for _, x, y, _ in points)
        and (people is None or nearest_head_owner(face, people, kp_thresh) is person)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda face: face["score"])


def face_box_from_keypoints(person: Dict, kp_thresh: float) -> Optional[Tuple[Box, float]]:
    """Box mặt ước lượng từ keypoint, cho mặt nghiêng hoặc bị che một phần.

    Cần ít nhất 2 trong 3 điểm mũi, mắt trái, mắt phải. Chỉ thấy tai thì trả về None.
    Trả về (box, conf) với conf là score nhỏ nhất trong các điểm mũi/mắt được dùng.
    """
    points = face_points(person, kp_thresh)
    if len(points) < 2:
        return None
    ears = visible_points(person, (LEFT_EAR, RIGHT_EAR), kp_thresh)

    span = max(math.dist((a[1], a[2]), (b[1], b[2])) for i, a in enumerate(points) for b in points[i + 1:])
    side = 2.5 * span
    if len(ears) == 2:
        side = max(side, 1.2 * math.dist((ears[0][1], ears[0][2]), (ears[1][1], ears[1][2])))
    if side <= 0:
        return None
    cx = sum(p[1] for p in points) / len(points)
    cy = sum(p[2] for p in points) / len(points) + 0.1 * side  # mắt nằm trên tâm mặt
    conf = min(p[3] for p in points)
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2), conf


def expand_and_clip(box: Box, margin: float, image_size: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Vùng cắt vuông, đã nới lề, luôn nằm trong ảnh.

    - Nới lề `margin` mỗi phía (0.2 → cạnh vuông bằng 1.4 lần cạnh dài của box), cùng tâm.
    - Box tràn ra ngoài ảnh thì dời cả box vào trong, giữ nguyên cạnh, nên mặt không bị méo khi resize.
    - Chỉ khi cạnh vuông lớn hơn cạnh ngắn của ảnh mới thu hẹp về cạnh ngắn của ảnh (vẫn vuông).
    - Không bao giờ thêm viền: không có pixel nào nằm ngoài ảnh.
    """
    width, height = image_size
    cx, cy = box_center(box)
    side = max(box[2] - box[0], box[3] - box[1]) * (1.0 + 2.0 * margin)
    side = min(side, float(width), float(height))
    side = max(1.0, side)
    x1 = min(max(cx - side / 2, 0.0), width - side)
    y1 = min(max(cy - side / 2, 0.0), height - side)
    left, top = int(round(x1)), int(round(y1))
    size = int(math.floor(side))
    left = min(max(left, 0), width - size)
    top = min(max(top, 0), height - size)
    return left, top, left + size, top + size


def locate_face(people: Sequence[Dict], faces: Sequence[Dict], bbox: Box, kp_thresh: float, min_inside_frac: float = 0.3):
    """Áp dụng toàn bộ quy tắc cho một người được gán nhãn.

    Trả về dict gồm kind ("full" / "partial" / ""), box mặt (hoặc None), conf, n_people, area_ratio,
    face_key (để phát hiện hai người được gán nhãn khác nhau dùng chung một mặt),
    person_box (box của người được chọn là người được gán nhãn, hoặc None).
    """
    person, n_people, area_ratio = pick_labeled_person(people, bbox, min_inside_frac)
    result = {
        "kind": "", "box": None, "conf": float("nan"), "n_people": n_people, "area_ratio": area_ratio, "face_key": None,
        "person_box": tuple(person["box"]) if person is not None else None,
    }

    if person is not None:
        face = match_face(faces, person, kp_thresh, people)
        if face is not None:
            result.update(kind="full", box=tuple(face["box"]), conf=float(face["score"]), face_key=("face",) + tuple(face["box"]))
            return result
        estimated = face_box_from_keypoints(person, kp_thresh)
        if estimated is not None:
            box, conf = estimated
            result.update(kind="partial", box=box, conf=float(conf), face_key=("person",) + tuple(person["box"]))
        return result

    # Không tìm được người nào trong bbox: chỉ nhận khi có đúng một mặt nằm trong bbox.
    inside = [face for face in faces if contains_point(bbox, *box_center(face["box"]))]
    if len(inside) == 1:
        face = inside[0]
        result.update(kind="full", box=tuple(face["box"]), conf=float(face["score"]), face_key=("face",) + tuple(face["box"]))
    return result


def choose_threshold(confs: Sequence[float], correct: Sequence[bool], target: float = 0.95) -> Optional[float]:
    """Ngưỡng confidence thấp nhất sao cho trong các mẫu có conf >= ngưỡng, tỉ lệ cắt đúng >= target.

    Dùng cho bước xem tay: ngưỡng thấp nhất giữ được nhiều mẫu nhất. Trả về None nếu không ngưỡng nào đạt.
    """
    pairs = sorted(zip(confs, correct), key=lambda item: item[0])
    for i, (threshold, _) in enumerate(pairs):
        kept = [ok for _, ok in pairs[i:]]
        if kept and sum(kept) / len(kept) >= target:
            return float(threshold)
    return None


def parse_bbox(value) -> Box:
    x1, y1, x2, y2 = (float(v) for v in (ast.literal_eval(value) if isinstance(value, str) else value))
    return x1, y1, x2, y2


def format_box(box) -> str:
    """Box → chuỗi "[x1, y1, x2, y2]" (đọc lại bằng parse_bbox); None → chuỗi rỗng."""
    if box is None:
        return ""
    return "[" + ", ".join(f"{round(float(v), 2):g}" for v in box) + "]"


# ---------------------------------------------------------------------------
# Chạy detector trên ảnh gốc (cần torch, torchvision, cv2, numpy, pandas, PIL)
# ---------------------------------------------------------------------------

def check_label_alignment(csv_path: str, cat_npy_path: str) -> int:
    """Số dòng có nhãn trong CSV khác với `{split}_cat.npy` (phải bằng 0 trước khi trích mặt)."""
    import numpy as np
    import pandas as pd

    from .metrics import EMOTIC_CATEGORIES

    df = pd.read_csv(csv_path)
    labels = np.load(cat_npy_path)
    if len(df) != len(labels):
        raise ValueError(f"Số dòng lệch: CSV {len(df)} so với npy {len(labels)}")
    index = {name: i for i, name in enumerate(EMOTIC_CATEGORIES)}
    expected = np.zeros_like(labels)
    for row, names in enumerate(df["Categorical_Labels"]):
        for name in ast.literal_eval(names):
            expected[row, index[name]] = 1
    return int((expected != labels).any(axis=1).sum())


def download_yunet(path: str, url: str = YUNET_URL) -> str:
    if not os.path.isfile(path):
        import urllib.request

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


class FaceDetectors:
    """Keypoint R-CNN (người + keypoint) và YuNet (mặt), nạp một lần."""

    def __init__(self, yunet_path: str, device: str = "cpu", person_score: float = 0.5, face_score: float = 0.3):
        import cv2
        import torch
        from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn

        self.torch = torch
        self.device = torch.device(device)
        self.person_score = person_score
        self.keypoint_model = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).to(self.device).eval()
        self.face_model = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), face_score, 0.3, 5000)

    def detect(self, image_rgb):
        """image_rgb: numpy uint8 H×W×3. Trả về (people, faces) theo quy ước ở đầu file."""
        import cv2
        import numpy as np

        torch = self.torch
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(image_rgb)).permute(2, 0, 1).float().div(255.0).to(self.device)
            out = self.keypoint_model([tensor])[0]
        people = []
        for box, score, kps, kp_scores in zip(out["boxes"], out["scores"], out["keypoints"], out["keypoints_scores"]):
            if float(score) < self.person_score:
                continue
            people.append({
                "box": tuple(float(v) for v in box.tolist()),
                "score": float(score),
                "keypoints": [(float(k[0]), float(k[1]), float(s)) for k, s in zip(kps.tolist(), kp_scores.tolist())],
            })

        height, width = image_rgb.shape[:2]
        self.face_model.setInputSize((width, height))
        _, detections = self.face_model.detect(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        faces = []
        if detections is not None:
            for det in detections:
                x, y, w, h = (float(v) for v in det[:4])
                faces.append({"box": (x, y, x + w, y + h), "score": float(det[-1])})
        return people, faces


def crop_face(image_rgb, box: Box, margin: float = 0.2, size: int = 224):
    """Cắt vùng vuông quanh mặt (xem expand_and_clip) rồi resize về size×size."""
    height, width = image_rgb.shape[:2]
    return resize_region(image_rgb, expand_and_clip(box, margin, (width, height)), size)


def resize_region(image_rgb, region: Tuple[int, int, int, int], size: int = 224):
    """Cắt đúng vùng `region` = (x1, y1, x2, y2) (pixel nguyên, nằm trong ảnh) rồi resize về size×size."""
    import numpy as np
    from PIL import Image

    x1, y1, x2, y2 = region
    crop = Image.fromarray(image_rgb[y1:y2, x1:x2]).resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(crop, dtype=np.uint8)


def extract_split(
    csv_path: str,
    image_root: str,
    out_dir: str,
    split: str,
    detectors: "FaceDetectors",
    kp_thresh: float = 2.0,
    margin: float = 0.2,
    size: int = 224,
    min_inside_frac: float = 0.3,
    limit: Optional[int] = None,
):
    """Trích mặt cho mọi dòng của `{split}.csv`, giữ đúng thứ tự dòng.

    Ghi:
    - `{split}_faces.npy`: chỉ các mặt cắt được, M×size×size×3 uint8 (M <= N, không có ảnh giả);
    - `{split}_face_rows.csv`: N dòng, `face_index` = vị trí trong file trên hoặc -1.
    Mọi ứng viên đều được lưu kèm conf và kích thước; ngưỡng áp dụng lúc train (emotic/data.py).
    """
    import numpy as np
    import pandas as pd
    from PIL import Image
    from tqdm.auto import tqdm

    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.iloc[:limit]
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = os.path.join(out_dir, f"{split}_faces.tmp.npy")
    buffer = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(max(1, len(df)), size, size, 3))

    records = []
    face_owner = {}
    count = 0
    groups = df.groupby(["Folder", "Filename"], sort=False)
    for (folder, filename), rows in tqdm(groups, total=groups.ngroups, desc=f"faces {split}"):
        path = os.path.join(image_root, folder, filename)
        image = np.array(Image.open(path).convert("RGB"))  # np.array: bản ghi được, torch.from_numpy không cảnh báo
        people, faces = detectors.detect(image)
        for row, item in rows.iterrows():
            bbox = parse_bbox(item["BBox"])
            found = locate_face(people, faces, bbox, kp_thresh, min_inside_frac)
            record = {
                "row": int(row), "Folder": folder, "Filename": filename, "BBox": item["BBox"],
                "face_index": -1, "kind": found["kind"], "conf": found["conf"], "short_side": float("nan"),
                "n_people": found["n_people"], "area_ratio": found["area_ratio"], "face_shared": False,
                "person_box": format_box(found["person_box"]), "face_box": "", "crop_box": "",
            }
            if found["box"] is not None:
                box = found["box"]
                region = expand_and_clip(box, margin, (image.shape[1], image.shape[0]))
                buffer[count] = resize_region(image, region, size)
                record["face_box"] = format_box(box)
                record["crop_box"] = format_box(region)
                record["face_index"] = count
                record["short_side"] = float(min(box[2] - box[0], box[3] - box[1]))
                key = (folder, filename) + found["face_key"]
                owner = face_owner.setdefault(key, bbox)
                record["face_shared"] = owner != bbox
                count += 1
            records.append(record)

    rows_df = pd.DataFrame(records, columns=FACE_ROWS_COLUMNS).sort_values("row").reset_index(drop=True)
    shared_keys = {
        (r.Folder, r.Filename) for r in rows_df.itertuples() if r.face_shared
    }
    rows_df.to_csv(os.path.join(out_dir, f"{split}_face_rows.csv"), index=False)

    final = np.lib.format.open_memmap(os.path.join(out_dir, f"{split}_faces.npy"), mode="w+", dtype=np.uint8, shape=(count, size, size, 3))
    for start in range(0, count, 1024):
        end = min(start + 1024, count)
        final[start:end] = buffer[start:end]
    final.flush()
    del final, buffer
    os.remove(tmp_path)

    print(
        f"[{split}] {len(rows_df)} người | có mặt {count} ({count / max(1, len(rows_df)):.1%}) | "
        f"full {int((rows_df.kind == 'full').sum())} | partial {int((rows_df.kind == 'partial').sum())} | "
        f"dùng chung mặt: {int(rows_df.face_shared.sum())} dòng ở {len(shared_keys)} ảnh"
    )
    return rows_df
