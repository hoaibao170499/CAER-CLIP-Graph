"""Hàm hỗ trợ dùng chung cho emotic/: kiểm tra config, seed, checkpoint, chuyển ảnh, graph, CLIP."""
import difflib
import os
import random
from typing import Any, Dict

import clip
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .metrics import EMOTIC_CATEGORIES


# ---------------------------------------------------------------------------
# Config (thêm khóa mới: thêm vào REQUIRED_KEYS và vào CONFIG trong notebook)
# ---------------------------------------------------------------------------

REQUIRED_KEYS = (
    "fusion_case", "clip_model", "loss_weight_type", "epochs", "lr", "batch_size", "weight_decay", "seed",
    "graph_in_dim", "graph_hidden_dim", "graph_num_layers", "graph_dropout",
    "data_root", "text_root", "graph_root", "output_dir", "num_workers",
)
VALID_VALUES = {
    "fusion_case": ("image_graph", "image_text", "image_text_graph"),
    "loss_weight_type": ("mean", "static", "dynamic"),
}


def check_config(config: Dict[str, Any]) -> None:
    """Báo lỗi ngay (trước khi load CLIP/dữ liệu) nếu config thiếu khóa, có khóa lạ hoặc giá trị sai."""
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise KeyError(f"CONFIG thiếu khóa: {missing}")
    for key in config:
        if key not in REQUIRED_KEYS:
            hint = difflib.get_close_matches(key, REQUIRED_KEYS, n=1)
            raise KeyError(f"Khóa lạ trong CONFIG: {key!r}" + (f". Có phải ý bạn là {hint[0]!r}?" if hint else ""))
    for key, valid in VALID_VALUES.items():
        if config[key] not in valid:
            raise ValueError(f"CONFIG[{key!r}] = {config[key]!r} không hợp lệ. Chọn một trong: {list(valid)}")


# ---------------------------------------------------------------------------
# Huấn luyện: seed, lưu checkpoint
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def save_checkpoint(path, model, optimizer, epoch, val_map, config):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "val_map": val_map,
            "model_state_dict": model.trainable_state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "categories": EMOTIC_CATEGORIES,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Dữ liệu: mảng numpy -> ảnh PIL (đầu vào cho preprocess của CLIP)
# ---------------------------------------------------------------------------

def numpy_to_pil(image: np.ndarray) -> Image.Image:
    image = np.asarray(image)

    if image.ndim == 2:
        pass
    elif image.ndim == 3 and image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    elif image.ndim != 3:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
    return Image.fromarray(image).convert("RGB")


# ---------------------------------------------------------------------------
# Mô hình: node feature của DGL graph, số chiều embedding của CLIP
# ---------------------------------------------------------------------------

def get_graph_node_features(graph):
    candidate_keys = ["feat", "x", "h", "features", "node_feat", "ndata"]
    for key in candidate_keys:
        if key in graph.ndata:
            return graph.ndata[key].float()

    tensor_keys = [key for key, value in graph.ndata.items() if torch.is_tensor(value) and value.ndim == 2]
    if len(tensor_keys) == 1:
        return graph.ndata[tensor_keys[0]].float()

    raise KeyError(
        "Không tìm thấy node feature trong graph.ndata. "
        f"Các key hiện có: {list(graph.ndata.keys())}. "
        "Hãy đổi candidate_keys trong get_graph_node_features cho đúng key feature của graph."
    )


def infer_clip_embed_dim(clip_model: nn.Module, device: torch.device) -> int:
    input_resolution = clip_model.visual.input_resolution
    dummy_image = torch.zeros(1, 3, input_resolution, input_resolution, device=device)
    dummy_text = clip.tokenize([""], truncate=True).to(device)
    with torch.no_grad():
        image_dim = clip_model.encode_image(dummy_image).shape[-1]
        text_dim = clip_model.encode_text(dummy_text).shape[-1]
    if image_dim != text_dim:
        raise ValueError(f"Image embedding dim ({image_dim}) and text embedding dim ({text_dim}) differ.")
    return int(image_dim)
