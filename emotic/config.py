from typing import Any, Dict, List

EMOTIC_CATEGORIES: List[str] = [
    "Affection", "Anger", "Annoyance", "Anticipation", "Aversion", "Confidence",
    "Disapproval", "Disconnection", "Disquietment", "Doubt/Confusion", "Embarrassment",
    "Engagement", "Esteem", "Excitement", "Fatigue", "Fear", "Happiness", "Pain",
    "Peace", "Pleasure", "Sadness", "Sensitivity", "Suffering", "Surprise", "Sympathy", "Yearning",
]

DEFAULT_CONFIG: Dict[str, Any] = {
    "data_root": "/kaggle/input/datasets/baovodata/emotic-npy",
    "text_root": "/kaggle/input/datasets/baovodata/minh-emotic-texts",
    "graph_root": "/kaggle/input/datasets/baovodata/emotic-graphs",
    "output_dir": "/kaggle/working/emotic_clip_graph_outputs",
    # Có thể thay bằng đường dẫn checkpoint local, ví dụ: /kaggle/input/clip-weights/ViT-B-32.pt
    "clip_model": "ViT-B/32",
    "batch_size": 64,
    "epochs": 40,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "num_workers": 0,  # Kaggle/Jupyter ổn định hơn với 0 worker
    "loss_weight_type": "dynamic",  # mean, static, hoặc dynamic
    "fusion_case": "image_text",  # image_graph, image_text, hoặc image_text_graph
    "graph_in_dim": 300,
    "graph_hidden_dim": 512,
    "graph_num_layers": 1,
    "graph_dropout": 0.0,
    "seed": 42,
}
