"""Đọc dữ liệu EMOTIC (ảnh npy, text csv, graph DGL), Dataset và DataLoader."""
import os
from dataclasses import dataclass
from typing import List, Tuple

import clip
import dgl
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Dataset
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


class EmoticClipGraphDataset(Dataset):
    def __init__(self, context_images, body_images, labels, texts: List[str], graphs: List, preprocess):
        if not (len(context_images) == len(body_images) == len(labels) == len(texts) == len(graphs)):
            raise ValueError(
                "Context images, body images, labels, texts, and graphs must have the same number of samples. "
                f"Got {len(context_images)}, {len(body_images)}, {len(labels)}, {len(texts)}, {len(graphs)}."
            )
        self.context_images = context_images
        self.body_images = body_images
        self.labels = labels.astype(np.float32)
        self.texts = texts
        self.graphs = graphs
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        context = self.preprocess(numpy_to_pil(self.context_images[index]))
        body = self.preprocess(numpy_to_pil(self.body_images[index]))
        text = clip.tokenize(self.texts[index], truncate=True).squeeze(0)
        label = torch.from_numpy(self.labels[index])
        graph = self.graphs[index]
        return context, body, text, graph, label


def collate_emotic_graph(batch):
    contexts, bodies, texts, graphs, labels = zip(*batch)
    return (
        torch.stack(contexts, dim=0),
        torch.stack(bodies, dim=0),
        torch.stack(texts, dim=0),
        dgl.batch(list(graphs)),
        torch.stack(labels, dim=0),
    )


# ---------------------------------------------------------------------------
# Đọc file và tạo DataLoader
# ---------------------------------------------------------------------------

@dataclass
class SplitData:
    context: np.ndarray
    body: np.ndarray
    labels: np.ndarray
    texts: List[str]
    graphs: List


def load_graph_list(path: str) -> List:
    graphs, _ = dgl.data.utils.load_graphs(path)
    return graphs


def load_data(data_root: str, text_root: str, graph_root: str) -> Tuple[SplitData, SplitData, SplitData]:
    train = SplitData(
        context=np.load(os.path.join(data_root, "train_context.npy")),
        body=np.load(os.path.join(data_root, "train_body.npy")),
        labels=np.load(os.path.join(data_root, "train_cat.npy")),
        texts=pd.read_csv(os.path.join(text_root, "train.csv"))["Output"].fillna("").tolist(),
        graphs=load_graph_list(os.path.join(graph_root, "train_graphs.bin")),
    )
    val = SplitData(
        context=np.load(os.path.join(data_root, "val_context.npy")),
        body=np.load(os.path.join(data_root, "val_body.npy")),
        labels=np.load(os.path.join(data_root, "val_cat.npy")),
        texts=pd.read_csv(os.path.join(text_root, "val.csv"))["Output"].fillna("").tolist(),
        graphs=load_graph_list(os.path.join(graph_root, "val_graphs.bin")),
    )
    test = SplitData(
        context=np.load(os.path.join(data_root, "test_context.npy")),
        body=np.load(os.path.join(data_root, "test_body.npy")),
        labels=np.load(os.path.join(data_root, "test_cat.npy")),
        texts=pd.read_csv(os.path.join(text_root, "test.csv"))["Output"].fillna("").tolist(),
        graphs=load_graph_list(os.path.join(graph_root, "test_graphs.bin")),
    )
    return train, val, test


def build_loader(split: SplitData, preprocess, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    dataset = EmoticClipGraphDataset(split.context, split.body, split.labels, split.texts, split.graphs, preprocess)
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None:
        num_workers = 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=collate_emotic_graph,
    )
