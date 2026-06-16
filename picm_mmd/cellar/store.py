from __future__ import annotations

import os
import tempfile
from typing import Any

import torch


def save_atomic(payload: dict[str, Any], path: str) -> str:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    handle, staging = tempfile.mkstemp(dir=directory, suffix=".staging")
    os.close(handle)
    torch.save(payload, staging)
    os.replace(staging, path)
    return path


def load_checkpoint(path: str, map_location: str = "cpu") -> dict[str, Any]:
    loaded = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError("checkpoint payload is not a mapping")
    return loaded
