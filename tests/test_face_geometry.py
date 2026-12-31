"""Test quy tắc chọn người và cắt mặt trong emotic/face_extract.py (Python thuần, không cần torch).

Chạy: python tests/test_face_geometry.py   (hoặc pytest tests/test_face_geometry.py)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotic.face_extract import (  # noqa: E402
    choose_threshold,
    expand_and_clip,
    face_box_from_keypoints,
    format_box,
    locate_face,
    match_face,
    parse_bbox,
    pick_labeled_person,
)

KP = 2.0  # ngưỡng keypoint dùng trong test


def person(box, nose=None, leye=None, reye=None, lear=None, rear=None, score=9.0):
    """Người với 17 keypoint; điểm không truyền vào thì có score âm (không nhìn thấy)."""
    points = [(0.0, 0.0, -5.0)] * 17
    for index, point in enumerate((nose, leye, reye, lear, rear)):
        if point is not None:
            points[index] = (float(point[0]), float(point[1]), score)
    return {"box": box, "score": 0.99, "keypoints": points}


def face(box, score=0.9):
    return {"box": box, "score": score}


def test_pick_largest_body_inside_bbox():
    big = person((10, 10, 110, 210))
    small = person((120, 10, 160, 90))
    chosen, n_people, ratio = pick_labeled_person([small, big], bbox=(0, 0, 200, 220))
    assert chosen is big and n_people == 2
    assert math.isclose(ratio, (40 * 80) / (100 * 200))


def test_area_measured_inside_bbox_only():
    # Người A to nhưng phần lớn nằm ngoài bbox; người B nhỏ hơn nhưng nằm trọn trong bbox.
    a = person((0, 0, 400, 400))
    b = person((300, 300, 400, 420))
    chosen, _, _ = pick_labeled_person([a, b], bbox=(300, 300, 420, 420), min_inside_frac=0.0)
    assert chosen is b


def test_person_mostly_outside_is_not_counted():
    passer = person((0, 0, 100, 100))  # chỉ 1% diện tích nằm trong bbox
    chosen, n_people, _ = pick_labeled_person([passer], bbox=(90, 90, 300, 300))
    assert chosen is None and n_people == 0


def test_no_face_of_other_person():
    # Người to nhất quay lưng (không thấy mũi/mắt); người nhỏ hơn có mặt rõ → không lấy mặt người nhỏ.
    back = person((0, 0, 200, 300), lear=(80, 40), rear=(120, 40))
    other = person((210, 0, 260, 100), nose=(235, 20), leye=(230, 15), reye=(240, 15))
    faces = [face((220, 5, 250, 35))]
    result = locate_face([back, other], faces, bbox=(0, 0, 270, 300), kp_thresh=KP)
    assert result["kind"] == "" and result["box"] is None


def test_full_face_matches_own_keypoints():
    target = person((0, 0, 200, 300), nose=(100, 50), leye=(90, 40), reye=(110, 40))
    own = face((70, 20, 130, 80), score=0.8)
    stranger = face((300, 20, 360, 80), score=0.99)
    assert match_face([stranger, own], target, KP) is own
    result = locate_face([target], [stranger, own], bbox=(0, 0, 210, 310), kp_thresh=KP)
    assert result["kind"] == "full" and result["box"] == own["box"] and result["conf"] == 0.8


def test_partial_face_from_keypoints():
    profile = person((0, 0, 200, 300), nose=(100, 60), leye=(90, 50))
    estimated = face_box_from_keypoints(profile, KP)
    assert estimated is not None
    box, conf = estimated
    assert box[0] < 90 < box[2] and box[1] < 50 < box[3] and conf == 9.0
    result = locate_face([profile], [], bbox=(0, 0, 210, 310), kp_thresh=KP)
    assert result["kind"] == "partial"


def test_only_ears_is_rejected():
    back = person((0, 0, 200, 300), lear=(80, 40), rear=(120, 40))
    assert face_box_from_keypoints(back, KP) is None
    one_eye = person((0, 0, 200, 300), leye=(90, 40), lear=(80, 40))
    assert face_box_from_keypoints(one_eye, KP) is None


def test_person_box_is_chosen_person():
    big = person((10, 10, 110, 210), nose=(60, 40), leye=(50, 30), reye=(70, 30))
    small = person((120, 10, 160, 90))
    result = locate_face([small, big], [], bbox=(0, 0, 200, 220), kp_thresh=KP)
    assert result["person_box"] == big["box"]
    # Người được chọn quay lưng: không có mặt nhưng vẫn biết đã chọn ai.
    back = person((0, 0, 200, 300), lear=(80, 40), rear=(120, 40))
    result = locate_face([back], [], bbox=(0, 0, 210, 310), kp_thresh=KP)
    assert result["kind"] == "" and result["person_box"] == back["box"]
    # Không có người nào trong bbox.
    result = locate_face([], [face((50, 50, 80, 80))], bbox=(0, 0, 200, 200), kp_thresh=KP)
    assert result["person_box"] is None


def test_format_box_round_trip():
    assert format_box(None) == ""
    assert format_box((80, 80, 220, 220)) == "[80, 80, 220, 220]"
    assert parse_bbox(format_box((1.5, 2.25, 300.0, 400.125))) == (1.5, 2.25, 300.0, 400.12)


def test_no_person_needs_exactly_one_face():
    one = locate_face([], [face((50, 50, 80, 80))], bbox=(0, 0, 200, 200), kp_thresh=KP)
    assert one["kind"] == "full"
    two = locate_face([], [face((50, 50, 80, 80)), face((120, 50, 150, 80))], bbox=(0, 0, 200, 200), kp_thresh=KP)
    assert two["kind"] == "" and two["box"] is None


def test_stray_eye_on_neighbour_is_ignored():
    # Ca thật (#1): người quay lưng có mắt phải bị đặt lên mặt người đứng cạnh.
    back = person((1005, 240, 1813, 1904), nose=(1195, 484), leye=(1205, 455), reye=(1686, 453),
                  lear=(1239, 479), rear=(1458, 453))
    neighbour = person((1625, 379, 1926, 1501), nose=(1706, 480), leye=(1728, 458), reye=(1684, 463),
                       lear=(1777, 446), rear=(1667, 468))
    neighbour_face = face((1668, 396, 1770, 537), score=0.92)
    assert match_face([neighbour_face], back, KP, [back, neighbour]) is None
    assert match_face([neighbour_face], neighbour, KP, [back, neighbour]) is neighbour_face
    result = locate_face([back, neighbour], [neighbour_face], bbox=(962, 251, 1881, 1942), kp_thresh=KP)
    assert result["box"] != neighbour_face["box"]


def test_face_belongs_to_nearest_head():
    a = person((0, 0, 200, 400), nose=(100, 50), leye=(90, 40), reye=(110, 40))
    b = person((150, 0, 350, 400), nose=(190, 50), leye=(180, 40), reye=(200, 40))
    # Box mặt rộng chứa cả mũi của a, nhưng tâm gần đầu b hơn → không phải mặt của a.
    wide = face((95, 10, 230, 90))
    assert match_face([wide], a, KP, [a, b]) is None
    assert match_face([wide], a, KP) is wide  # không có danh sách người thì không kiểm tra được


def _check_crop(crop, image_size):
    x1, y1, x2, y2 = crop
    width, height = image_size
    assert x2 - x1 == y2 - y1, "vùng cắt phải vuông"
    assert 0 <= x1 and 0 <= y1 and x2 <= width and y2 <= height, "vùng cắt phải nằm trong ảnh"


def test_expand_margin_centered():
    crop = expand_and_clip((100, 100, 200, 200), margin=0.2, image_size=(640, 480))
    _check_crop(crop, (640, 480))
    assert crop == (80, 80, 220, 220)


def test_box_near_edge_is_shifted_not_padded():
    crop = expand_and_clip((5, 300, 105, 400), margin=0.2, image_size=(640, 480))
    _check_crop(crop, (640, 480))
    assert crop[0] == 0 and crop[2] - crop[0] == 140  # dời vào trong, giữ nguyên cạnh 140
    crop = expand_and_clip((560, 400, 640, 480), margin=0.2, image_size=(640, 480))
    _check_crop(crop, (640, 480))
    assert crop[2] == 640 and crop[3] == 480 and crop[2] - crop[0] == 112


def test_face_larger_than_image_is_shrunk_square():
    crop = expand_and_clip((0, 0, 300, 400), margin=0.2, image_size=(320, 240))
    _check_crop(crop, (320, 240))
    assert crop[3] - crop[1] == 240


def test_choose_threshold_lowest_meeting_target():
    confs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    correct = [False, False, True, True, True, True, True, True, True, True]
    assert choose_threshold(confs, correct, target=0.95) == 0.3
    assert choose_threshold(confs, correct, target=0.8) == 0.1
    assert choose_threshold([0.5], [False]) is None


if __name__ == "__main__":
    tests = [value for key, value in sorted(globals().items())
             if key.startswith("test_") and callable(value) and getattr(value, "__module__", None) == __name__]
    for test in tests:
        test()
        print("OK  ", test.__name__)
    print(f"{len(tests)} test đều qua.")
