"""Train → chọn checkpoint theo val mAP → test (tương đương cell 12-15 của notebooks/clip-v3.ipynb).

Config được viết đầy đủ trong notebook (cell 4 của notebooks/kaggle_emotic.ipynb):
    from emotic.train import train_and_evaluate
    results = train_and_evaluate(CONFIG)
"""
import difflib
import json
import os
import random
from typing import Any, Dict

import clip
import numpy as np
import torch
from tqdm.auto import tqdm

from .data import build_loader, load_data
from .losses import DiscreteLoss
from .metrics import EMOTIC_CATEGORIES, compute_class_ap, test_scikit_ap
from .model import FrozenClipGraphEmotionClassifier, infer_clip_embed_dim


# ---------------------------------------------------------------------------
# Kiểm tra config (thêm khóa mới: thêm vào REQUIRED_KEYS và vào CONFIG trong notebook)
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
# Tiện ích: seed, lưu checkpoint
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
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
# Một epoch train / eval
# ---------------------------------------------------------------------------

def set_model_mode(model, is_train: bool):
    model.image_head.train(is_train)
    model.text_head.train(is_train)
    model.graph_prior.train(is_train)
    model.clip_model.eval()


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    set_model_mode(model, is_train)

    total_loss = 0.0
    preds_batches = []
    labels_batches = []

    progress = tqdm(loader, leave=False, desc="train" if is_train else "eval")
    for context, body, text, graphs, labels in progress:
        context = context.to(device, non_blocking=True)
        body = body.to(device, non_blocking=True)
        text = text.to(device, non_blocking=True)
        graphs = graphs.to(device)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            preds, outputs = model(context, body, text, graphs)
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
    set_model_mode(model, False)

    total_loss = 0.0
    preds_batches = []
    labels_batches = []

    progress = tqdm(loader, leave=False, desc="test")
    for context, body, text, graphs, labels in progress:
        context = context.to(device, non_blocking=True)
        body = body.to(device, non_blocking=True)
        text = text.to(device, non_blocking=True)
        graphs = graphs.to(device)
        labels = labels.to(device, non_blocking=True)

        preds, outputs = model(context, body, text, graphs)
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


# ---------------------------------------------------------------------------
# Toàn bộ pipeline
# ---------------------------------------------------------------------------

def train_and_evaluate(config: Dict[str, Any]) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline với config đầy đủ (đủ các khóa trong REQUIRED_KEYS)."""
    check_config(config)
    config = dict(config)
    os.makedirs(config["output_dir"], exist_ok=True)
    with open(os.path.join(config["output_dir"], "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading CLIP: {config['clip_model']}")
    clip_model, preprocess = clip.load(config["clip_model"], device=device, jit=False)
    clip_model.eval()
    for parameter in clip_model.parameters():
        parameter.requires_grad = False

    print("Loading data and graphs...")
    train_data, val_data, test_data = load_data(config["data_root"], config["text_root"], config["graph_root"])
    print("Train:", train_data.context.shape, train_data.body.shape, train_data.labels.shape, len(train_data.texts), len(train_data.graphs))
    print("Val:  ", val_data.context.shape, val_data.body.shape, val_data.labels.shape, len(val_data.texts), len(val_data.graphs))
    print("Test: ", test_data.context.shape, test_data.body.shape, test_data.labels.shape, len(test_data.texts), len(test_data.graphs))
    print("Graph ndata keys:", list(train_data.graphs[0].ndata.keys()))

    train_loader = build_loader(train_data, preprocess, config["batch_size"], True, config["num_workers"])
    val_loader = build_loader(val_data, preprocess, config["batch_size"], False, config["num_workers"])
    test_loader = build_loader(test_data, preprocess, config["batch_size"], False, config["num_workers"])

    embed_dim = infer_clip_embed_dim(clip_model, device)
    model = FrozenClipGraphEmotionClassifier(
        clip_model,
        embed_dim=embed_dim,
        graph_in_dim=config["graph_in_dim"],
        graph_hidden_dim=config["graph_hidden_dim"],
        graph_num_layers=config["graph_num_layers"],
        graph_dropout=config["graph_dropout"],
        fusion_case=config["fusion_case"],
        num_labels=26,
    ).to(device)
    criterion = DiscreteLoss(weight_type=config["loss_weight_type"], device=device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    print(f"CLIP embedding dim: {embed_dim}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # ---- Train ----
    os.makedirs(config["output_dir"], exist_ok=True)
    best_val_map = -1.0
    fusion_case_name = config["fusion_case"]
    best_path = os.path.join(config["output_dir"], f"best_{fusion_case_name}.pt")
    last_path = os.path.join(config["output_dir"], f"last_{fusion_case_name}.pt")
    history = []

    for epoch in range(1, config["epochs"] + 1):
        train_loss, train_map = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_map = run_epoch(model, val_loader, criterion, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_mAP": train_map,
            "val_loss": val_loss,
            "val_mAP": val_map,
        }
        history.append(row)
        with open(os.path.join(config["output_dir"], f"history_{fusion_case_name}.json"), "w", encoding="utf-8") as f:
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
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    test_loss, test_map, test_preds, test_labels = evaluate_with_outputs(model, test_loader, criterion, device)
    class_ap_df = compute_class_ap(test_preds, test_labels, label_names=EMOTIC_CATEGORIES)

    class_ap_path = os.path.join(config["output_dir"], f"test_class_ap_{fusion_case_name}.csv")
    metrics_path = os.path.join(config["output_dir"], f"test_metrics_{fusion_case_name}.json")
    class_ap_df.to_csv(class_ap_path, index=False)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"test_loss": test_loss, "test_mAP": test_map}, f, indent=2)

    print(f"Test | loss={test_loss:.6f} mAP={test_map:.5f}")
    print(f"Saved class AP: {class_ap_path}")

    return {
        "config": config,
        "history": history,
        "best_val_mAP": best_val_map,
        "best_epoch": checkpoint["epoch"],
        "best_path": best_path,
        "test_loss": test_loss,
        "test_mAP": test_map,
        "class_ap": class_ap_df,
    }
