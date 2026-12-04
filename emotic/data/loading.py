import os
from dataclasses import dataclass
from typing import List, Tuple

import dgl
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import EmoticClipGraphDataset, collate_emotic_graph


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
