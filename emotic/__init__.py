"""Frozen-CLIP multi-label context-aware emotion recognition on EMOTIC.

Tách từ notebooks/clip-v3.ipynb.
"""
import os

# DGL phải biết backend trước khi được import lần đầu.
os.environ.setdefault("DGLBACKEND", "pytorch")
