"""Torch device selection: CUDA (cluster) > MPS (Mac) > CPU.

Set SHORTCUT_DEVICE (e.g. "cpu", "cuda:2") to override.
"""

import os

import torch


def default_device() -> torch.device:
    override = os.environ.get("SHORTCUT_DEVICE")
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
