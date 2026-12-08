import os
from setuptools import setup, find_packages

HERE = os.path.dirname(os.path.abspath(__file__))


def read_requirements():
    with open(os.path.join(HERE, "requirements.txt"), encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


setup(
    name="caer-clip-graph",
    version="0.1.0",
    description="Frozen CLIP + text + graph cho context-aware emotion recognition (EMOTIC, CAER-S)",
    author="<tên tác giả>",              # TODO: điền tên của bạn
    url="https://github.com/hoaibao170499/CAER-CLIP-Graph",
    python_requires=">=3.8",
    # Thêm package mới (thư mục có __init__.py) vào danh sách này.
    packages=find_packages(include=["clip", "emotic", "caers"]),
    include_package_data=True,           # đi kèm MANIFEST.in để đóng gói vocab BPE của CLIP
    install_requires=read_requirements(),
)
