import numpy as np
import torch
from tqdm.auto import tqdm

from .config import EMOTIC_CATEGORIES
from .metrics import test_scikit_ap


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
