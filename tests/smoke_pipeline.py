"""Smoke test: chạy train_and_evaluate trên dữ liệu giả cho A, B, C (CPU, 1 epoch).

Không kiểm tra độ chính xác, chỉ kiểm tra pipeline chạy hết và ghi đủ file output.
Lần đầu sẽ tải trọng số CLIP ViT-B/32 (~340 MB) về ~/.cache/clip.

Chạy: .venv\\Scripts\\python.exe tests/smoke_pipeline.py [thư_mục_tạm]
"""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotic.face_extract import FACE_ROWS_COLUMNS  # noqa: E402
from emotic.train import run_name, train_and_evaluate  # noqa: E402

SIZES = {"train": 24, "val": 8, "test": 8}


def make_fake_data(root: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    data_root, text_root, face_root = (os.path.join(root, name) for name in ("npy", "text", "faces"))
    for path in (data_root, text_root, face_root):
        os.makedirs(path, exist_ok=True)
    for split, n in SIZES.items():
        np.save(os.path.join(data_root, f"{split}_context.npy"), rng.integers(0, 255, (n, 64, 64, 3), dtype=np.uint8))
        np.save(os.path.join(data_root, f"{split}_body.npy"), rng.integers(0, 255, (n, 64, 64, 3), dtype=np.uint8))
        labels = (rng.random((n, 26)) < 0.3).astype(np.int32)
        labels[0] = 1  # mỗi lớp có ít nhất một mẫu dương
        np.save(os.path.join(data_root, f"{split}_cat.npy"), labels)
        filenames = [f"img_{split}_{i // 2}.jpg" for i in range(n)]  # 2 người mỗi ảnh
        pd.DataFrame({"Filename": filenames, "Output": [f"a person number {i}" for i in range(n)]}).to_csv(
            os.path.join(text_root, f"{split}.csv"), index=False)

        has_face = rng.random(n) < 0.5
        has_face[0], has_face[1] = True, False
        face_index = np.where(has_face, np.cumsum(has_face) - 1, -1)
        faces = rng.integers(0, 255, (int(has_face.sum()), 64, 64, 3), dtype=np.uint8)
        np.save(os.path.join(face_root, f"{split}_faces.npy"), faces)
        rows = pd.DataFrame({
            "row": np.arange(n), "Folder": "fake", "Filename": filenames, "BBox": "[0, 0, 10, 10]",
            "face_index": face_index, "kind": np.where(has_face, "full", ""),
            "conf": np.where(has_face, 0.9, np.nan), "short_side": np.where(has_face, 40.0, np.nan),
            "n_people": 1, "area_ratio": 0.0, "face_shared": False,
            "person_box": "[0, 0, 10, 10]", "face_box": np.where(has_face, "[2, 2, 8, 8]", ""),
            "crop_box": np.where(has_face, "[1, 1, 9, 9]", ""),
        })[FACE_ROWS_COLUMNS]
        rows.to_csv(os.path.join(face_root, f"{split}_face_rows.csv"), index=False)
    return data_root, text_root, face_root


def main(root: str):
    data_root, text_root, face_root = make_fake_data(root)
    base = {
        "fusion_case": "image_text", "image_fusion": "concat", "clip_model": "ViT-B/32", "loss_weight_type": "dynamic",
        "epochs": 1, "lr": 1e-4, "batch_size": 8, "weight_decay": 1e-4, "seed": 42,
        "fusion_dim": 64, "fusion_heads": 4, "fusion_dropout": 0.1,
        "face_root": face_root, "face_encoder": "clip", "face_conf_full": 0.5, "face_conf_partial": 2.0, "face_min_size": 24,
        "data_root": data_root, "text_root": text_root, "output_dir": "", "num_workers": 0,
    }
    for variant in ("concat", "body_context", "face_residual"):
        config = dict(base, image_fusion=variant, output_dir=os.path.join(root, "out", variant))
        result = train_and_evaluate(config)
        name = run_name(config)
        expected = [f"best_{name}.pt", f"last_{name}.pt", f"history_{name}.json", f"test_metrics_{name}.json",
                    f"test_class_ap_{name}.csv", f"test_preds_{name}.npy", "test_labels.npy", "test_filenames.json",
                    f"config_{name}.json", f"test_face_index_{name}.npy"]
        missing = [f for f in expected if not os.path.isfile(os.path.join(config["output_dir"], f))]
        assert not missing, f"{variant}: thiếu {missing}"
        preds = np.load(os.path.join(config["output_dir"], f"test_preds_{name}.npy"))
        assert preds.shape == (SIZES["test"], 26) and np.isfinite(preds).all()
        metrics = json.load(open(os.path.join(config["output_dir"], f"test_metrics_{name}.json"), encoding="utf-8"))
        print(f"OK   {variant}: test mAP {result['test_mAP']:.4f} | tham số {metrics['trainable_parameters']:,} | "
              f"mặt rõ {metrics['face_valid_rate']}")
    print("Smoke test xong.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        os.makedirs(sys.argv[1], exist_ok=True)
        main(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as tmp:
            main(tmp)
