"""Train → chọn checkpoint theo val mAP → test.

Config được viết đầy đủ trong notebook (cell CONFIG của notebooks/kaggle_emotic.ipynb):
    from emotic.train import train_and_evaluate
    results = train_and_evaluate(CONFIG)
"""
import gc
import json
import os
from typing import Any, Dict

import clip
import numpy as np
import torch
from tqdm.auto import tqdm

from .data import build_loader, load_data
from .losses import DiscreteLoss
from .metrics import EMOTIC_CATEGORIES, compute_class_ap, test_scikit_ap
from .model import FrozenClipEmotionClassifier, HFFaceEncoder, count_trainable
# check_config được import ở đây để notebook vẫn dùng được `from emotic.train import check_config`.
from .utils import check_config, infer_clip_embed_dim, save_checkpoint, set_seed


def run_name(config: Dict[str, Any]) -> str:
    """Tên dùng cho file output, để các cấu hình khác nhau không ghi đè nhau."""
    return f"{config['fusion_case']}_{config['image_fusion']}"


# ---------------------------------------------------------------------------
# Một epoch train / eval
# ---------------------------------------------------------------------------

def _to_device(batch, device):
    context, body, text, faces, face_rows, labels = batch
    return (
        context.to(device, non_blocking=True),
        body.to(device, non_blocking=True),
        text.to(device, non_blocking=True),
        faces.to(device, non_blocking=True) if faces is not None else None,
        face_rows.to(device),
        labels.to(device, non_blocking=True),
    )


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.set_mode(is_train)

    total_loss = 0.0
    preds_batches = []
    labels_batches = []

    progress = tqdm(loader, leave=False, desc="train" if is_train else "eval")
    for batch in progress:
        context, body, text, faces, face_rows, labels = _to_device(batch, device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            preds, outputs = model(context, body, text, faces, face_rows)
            loss = criterion(preds, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item()
        preds_batches.append(preds.detach().cpu().numpy())
        labels_batches.append(labels.detach().cpu().numpy())
        gate_value = float(outputs["active_gate"].mean().detach().cpu())
        progress.set_postfix(loss=total_loss / max(1, len(preds_batches) * batch_size), gate=gate_value)

    preds_np = np.concatenate(preds_batches, axis=0).T
    labels_np = np.concatenate(labels_batches, axis=0).T
    ind2cat = {i: category for i, category in enumerate(EMOTIC_CATEGORIES)}
    mean_ap = test_scikit_ap(preds_np, labels_np, ind2cat)
    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, mean_ap


@torch.no_grad()
def evaluate_with_outputs(model, loader, criterion, device):
    model.set_mode(False)

    total_loss = 0.0
    preds_batches = []
    labels_batches = []

    progress = tqdm(loader, leave=False, desc="test")
    for batch in progress:
        context, body, text, faces, face_rows, labels = _to_device(batch, device)
        preds, outputs = model(context, body, text, faces, face_rows)
        loss = criterion(preds, labels)

        total_loss += loss.item()
        preds_batches.append(preds.detach().cpu().numpy())
        labels_batches.append(labels.detach().cpu().numpy())

    preds_np = np.concatenate(preds_batches, axis=0)
    labels_np = np.concatenate(labels_batches, axis=0)
    ind2cat = {i: category for i, category in enumerate(EMOTIC_CATEGORIES)}
    mean_ap = test_scikit_ap(preds_np.T, labels_np.T, ind2cat)
    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, mean_ap, preds_np, labels_np


def _subset_map(preds: np.ndarray, labels: np.ndarray, mask: np.ndarray):
    if not mask.any():
        return None
    ind2cat = {i: category for i, category in enumerate(EMOTIC_CATEGORIES)}
    return test_scikit_ap(preds[mask].T, labels[mask].T, ind2cat)


# ---------------------------------------------------------------------------
# Toàn bộ pipeline
# ---------------------------------------------------------------------------

def train_and_evaluate(config: Dict[str, Any]) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline với config đầy đủ (đủ các khóa trong REQUIRED_KEYS)."""
    check_config(config)
    config = dict(config)
    name = run_name(config)
    os.makedirs(config["output_dir"], exist_ok=True)
    with open(os.path.join(config["output_dir"], f"config_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading CLIP: {config['clip_model']}")
    clip_model, preprocess = clip.load(config["clip_model"], device=device, jit=False)
    clip_model.eval()
    for parameter in clip_model.parameters():
        parameter.requires_grad = False

    uses_faces = config["image_fusion"] == "face_residual"
    face_encoder, face_preprocess = None, None
    if uses_faces and config["face_encoder"] != "clip":
        print(f"Loading face encoder: {config['face_encoder']}")
        face_encoder = HFFaceEncoder(config["face_encoder"]).to(device)
        face_preprocess = face_encoder.preprocess_fn()

    print("Loading data...")
    face_rule = {
        "conf_full": config["face_conf_full"],
        "conf_partial": config["face_conf_partial"],
        "min_size": config["face_min_size"],
    }
    train_data, val_data, test_data = load_data(
        config["data_root"], config["text_root"], config["face_root"] if uses_faces else None, face_rule
    )
    face_rates = {}
    for split_name, split in (("train", train_data), ("val", val_data), ("test", test_data)):
        face_rates[split_name] = split.face_valid_rate
        print(f"{split_name:5s}: context {split.context.shape} body {split.body.shape} labels {split.labels.shape} "
              f"texts {len(split.texts)} | mặt rõ {split.face_valid_rate:.1%}")

    loaders = {
        split_name: build_loader(split, preprocess, config["batch_size"], split_name == "train", config["num_workers"], face_preprocess)
        for split_name, split in (("train", train_data), ("val", val_data), ("test", test_data))
    }

    embed_dim = infer_clip_embed_dim(clip_model, device)
    model = FrozenClipEmotionClassifier(
        clip_model,
        embed_dim=embed_dim,
        fusion_case=config["fusion_case"],
        image_fusion=config["image_fusion"],
        fusion_dim=config["fusion_dim"],
        fusion_heads=config["fusion_heads"],
        fusion_dropout=config["fusion_dropout"],
        face_encoder=face_encoder,
        num_labels=26,
    ).to(device)
    criterion = DiscreteLoss(weight_type=config["loss_weight_type"], device=device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    trainable = count_trainable(model)
    print(f"CLIP embedding dim: {embed_dim}")
    print(f"Trainable parameters ({name}): {trainable:,}")

    # ---- Train ----
    best_val_map = -1.0
    best_path = os.path.join(config["output_dir"], f"best_{name}.pt")
    last_path = os.path.join(config["output_dir"], f"last_{name}.pt")
    history = []

    for epoch in range(1, config["epochs"] + 1):
        train_loss, train_map = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_map = run_epoch(model, loaders["val"], criterion, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_mAP": train_map,
            "val_loss": val_loss,
            "val_mAP": val_map,
        }
        history.append(row)
        with open(os.path.join(config["output_dir"], f"history_{name}.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print(
            f"Epoch {epoch:03d}/{config['epochs']} | "
            f"train_loss={train_loss:.6f} train_mAP={train_map:.5f} | "
            f"val_loss={val_loss:.6f} val_mAP={val_map:.5f}"
        )

        save_checkpoint(last_path, model, optimizer, epoch, val_map, config)
        if val_map > best_val_map:
            best_val_map = val_map
            save_checkpoint(best_path, model, optimizer, epoch, val_map, config)
            print(f"Saved best checkpoint: {best_path} (val_mAP={best_val_map:.5f})")

    # ---- Test với checkpoint val tốt nhất ----
    print(f"Loading best checkpoint for test evaluation: {best_path}")
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    missing = [key for key in missing if not key.startswith(("clip_model.", "face_encoder."))]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint không khớp mô hình. Thiếu: {missing}; thừa: {unexpected}")

    test_loss, test_map, test_preds, test_labels = evaluate_with_outputs(model, loaders["test"], criterion, device)
    class_ap_df = compute_class_ap(test_preds, test_labels, label_names=EMOTIC_CATEGORIES)

    has_face = test_data.face_index >= 0
    metrics = {
        "test_loss": test_loss,
        "test_mAP": test_map,
        "best_val_mAP": best_val_map,
        "best_epoch": checkpoint["epoch"],
        "trainable_parameters": trainable,
        "face_valid_rate": face_rates,
        "test_mAP_face": _subset_map(test_preds, test_labels, has_face),
        "test_mAP_no_face": _subset_map(test_preds, test_labels, ~has_face),
    }

    class_ap_path = os.path.join(config["output_dir"], f"test_class_ap_{name}.csv")
    metrics_path = os.path.join(config["output_dir"], f"test_metrics_{name}.json")
    class_ap_df.to_csv(class_ap_path, index=False)
    np.save(os.path.join(config["output_dir"], f"test_preds_{name}.npy"), test_preds)
    np.save(os.path.join(config["output_dir"], "test_labels.npy"), test_labels)
    np.save(os.path.join(config["output_dir"], f"test_face_index_{name}.npy"), test_data.face_index)
    if test_data.filenames is not None:
        with open(os.path.join(config["output_dir"], "test_filenames.json"), "w", encoding="utf-8") as f:
            json.dump(test_data.filenames, f)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Test | loss={test_loss:.6f} mAP={test_map:.5f}")
    print(f"Saved class AP: {class_ap_path}")

    result = {
        "config": config,
        "history": history,
        "best_val_mAP": best_val_map,
        "best_epoch": checkpoint["epoch"],
        "best_path": best_path,
        "test_loss": test_loss,
        "test_mAP": test_map,
        "class_ap": class_ap_df,
        "metrics": metrics,
    }

    # Giải phóng dữ liệu, model và CLIP ngay, không đợi gc tự chạy: cell 8 gọi hàm này nhiều lần liên tiếp,
    # nếu vòng tham chiếu (model, DataLoader, tqdm) giữ lại lần trước thì RAM/GPU bị cộng dồn.
    del model, optimizer, criterion, checkpoint, loaders, train_data, val_data, test_data, clip_model, face_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
