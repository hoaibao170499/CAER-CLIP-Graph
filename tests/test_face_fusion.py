"""Test nhánh mặt, collate và metric bằng dữ liệu giả (cần torch, numpy, pandas, scikit-learn; chạy trên CPU).

Chạy: .venv\\Scripts\\python.exe tests/test_face_fusion.py   (hoặc pytest tests/test_face_fusion.py)
"""
import gc
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotic.data import EmoticDataset, SplitData, collate_emotic, load_data, select_valid_faces  # noqa: E402
from emotic.metrics import paired_bootstrap_map, test_scikit_ap  # noqa: E402
from emotic.model import BodyContextFusion, FaceResidualFusion, count_trainable  # noqa: E402

D, DIM, HEADS = 512, 512, 8


def _features(batch=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, D, generator=g), torch.randn(batch, D, generator=g)


def test_zero_init_equals_body_context():
    torch.manual_seed(0)
    fusion = FaceResidualFusion(D, D, DIM, HEADS, dropout=0.0).eval()
    f_context, f_body = _features()
    rows = torch.tensor([1, 4])
    f_face = torch.randn(2, D)
    z, extra = fusion(f_context, f_body, f_face, rows)
    assert torch.equal(z, extra["z_bc"])


def test_face_only_changes_rows_with_face():
    torch.manual_seed(0)
    fusion = FaceResidualFusion(D, D, DIM, HEADS, dropout=0.0).eval()
    torch.nn.init.normal_(fusion.delta_head.weight, std=0.1)
    f_context, f_body = _features()
    rows = torch.tensor([1, 4])
    z, extra = fusion(f_context, f_body, torch.randn(2, D), rows)
    no_face = torch.tensor([0, 2, 3, 5])
    assert torch.equal(z[no_face], extra["z_bc"][no_face]), "dòng không có mặt rõ phải giữ nguyên z_bc"
    assert not torch.allclose(z[rows], extra["z_bc"][rows]), "dòng có mặt rõ phải thay đổi"
    # Đổi mặt của dòng 1 chỉ làm đổi dòng 1.
    z2, _ = fusion(f_context, f_body, torch.randn(2, D), rows)
    assert torch.equal(z[no_face], z2[no_face])


def test_batch_without_faces():
    fusion = FaceResidualFusion(D, D, DIM, HEADS, dropout=0.0).eval()
    f_context, f_body = _features()
    z, extra = fusion(f_context, f_body, None, torch.tensor([], dtype=torch.long))
    assert torch.equal(z, extra["z_bc"]) and torch.isfinite(z).all()


def test_gradient_reaches_delta_head():
    torch.manual_seed(0)
    fusion = FaceResidualFusion(D, D, DIM, HEADS, dropout=0.0)
    f_context, f_body = _features()
    z, _ = fusion(f_context, f_body, torch.randn(2, D), torch.tensor([0, 3]))
    z.sigmoid().sum().backward()
    assert fusion.delta_head.weight.grad.abs().sum() > 0


def test_parameter_counts_close():
    b = count_trainable(BodyContextFusion(D, DIM, HEADS, 0.1))
    c = count_trainable(FaceResidualFusion(D, D, DIM, HEADS, 0.1))
    print(f"    B = {b:,} tham số, C = {c:,} tham số, chênh {abs(c - b) / b:.1%}")
    assert abs(c - b) / b < 0.06


def test_collate_has_no_fake_faces():
    face = torch.ones(3, 8, 8)
    item = lambda f: (torch.zeros(3, 8, 8), torch.zeros(3, 8, 8), torch.zeros(77, dtype=torch.long), f, torch.zeros(26))
    context, body, text, faces, rows, labels = collate_emotic([item(None), item(face), item(None), item(face * 2)])
    assert faces.shape[0] == 2 and rows.tolist() == [1, 3]
    assert torch.equal(faces[1], face * 2)
    _, _, _, faces, rows, _ = collate_emotic([item(None), item(None)])
    assert faces is None and rows.numel() == 0


def test_select_valid_faces():
    rows = pd.DataFrame({
        "face_index": [0, 1, -1, 2, 3],
        "kind": ["full", "partial", "", "full", "partial"],
        "conf": [0.9, 3.0, float("nan"), 0.4, 1.0],
        "short_side": [40, 30, float("nan"), 50, 30],
    })
    out = select_valid_faces(rows, conf_full=0.5, conf_partial=2.0, min_size=24)
    assert out.tolist() == [0, 1, -1, -1, -1]
    out = select_valid_faces(rows, conf_full=0.3, conf_partial=0.5, min_size=35)
    assert out.tolist() == [0, -1, -1, 2, -1]


def test_split_data_checks_face_index():
    n = 3
    base = dict(context=np.zeros((n, 4, 4, 3)), body=np.zeros((n, 4, 4, 3)), labels=np.zeros((n, 26)), texts=[""] * n)
    assert SplitData(**base).face_valid_rate == 0.0
    try:
        SplitData(**base, faces=np.zeros((1, 4, 4, 3)), face_index=np.array([0, 1, -1]))
        raise AssertionError("phải báo lỗi khi face_index trỏ ra ngoài faces")
    except ValueError:
        pass


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    labels = (rng.random((300, 26)) < 0.2).astype(int)
    noisy = rng.random((300, 26))
    better = 0.7 * labels + 0.3 * noisy
    out = paired_bootstrap_map(noisy, better, labels, groups=np.arange(300) // 3, n_boot=200)
    assert out["diff"] > 0 and out["ci_low"] > 0
    ref = test_scikit_ap(better.T, labels.T, {})
    assert abs(out["mAP_b"] - ref) < 1e-9
    same = paired_bootstrap_map(noisy, noisy, labels, n_boot=50)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0


def test_load_data_uses_memmap():
    """context/body phải mở bằng memmap (không nạp hết vào RAM) mà Dataset vẫn đọc được từng mẫu."""
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        for split in ("train", "val", "test"):
            n = 3
            np.save(os.path.join(tmp, f"{split}_context.npy"), rng.integers(0, 255, (n, 16, 16, 3), dtype=np.uint8))
            np.save(os.path.join(tmp, f"{split}_body.npy"), rng.integers(0, 255, (n, 16, 16, 3), dtype=np.uint8))
            np.save(os.path.join(tmp, f"{split}_cat.npy"), np.zeros((n, 26), dtype=np.float32))
            pd.DataFrame({"Output": ["a person"] * n, "Filename": [f"{i}.jpg" for i in range(n)]}).to_csv(
                os.path.join(tmp, f"{split}.csv"), index=False)
        splits = load_data(tmp, tmp)
        train = splits[0]
        assert isinstance(train.context, np.memmap) and isinstance(train.body, np.memmap)
        expected = np.load(os.path.join(tmp, "train_body.npy"))
        assert np.array_equal(np.asarray(train.body), expected)

        preprocess = lambda image: torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
        context, body, text, face, label = EmoticDataset(train, preprocess)[1]
        assert context.shape == body.shape == (3, 16, 16) and face is None and label.shape == (26,)
        assert torch.equal(body, torch.from_numpy(expected[1]).permute(2, 0, 1).float())
        del train, splits, expected
        gc.collect()  # Windows khoá file đang mmap: phải đóng trước khi xoá thư mục tạm


if __name__ == "__main__":
    tests = [value for key, value in sorted(globals().items())
             if key.startswith("test_") and callable(value) and getattr(value, "__module__", None) == __name__]
    for test in tests:
        test()
        print("OK  ", test.__name__)
    print(f"{len(tests)} test đều qua.")
