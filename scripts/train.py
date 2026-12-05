"""Train + test frozen-CLIP emotion classifier trên EMOTIC (logic nằm ở emotic/train.py).

Ví dụ (chạy từ thư mục gốc repo):
    python scripts/train.py
    python scripts/train.py --fusion_case image_text_graph --epochs 20
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from emotic.config import DEFAULT_CONFIG  # noqa: E402
from emotic.train import train_and_evaluate  # noqa: E402


def parse_config():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, default in DEFAULT_CONFIG.items():
        parser.add_argument(f"--{key}", type=type(default), default=default)
    return vars(parser.parse_args())


def main():
    results = train_and_evaluate(parse_config())
    print(results["class_ap"].to_string(index=False))


if __name__ == "__main__":
    main()
