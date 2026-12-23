"""Torch-free batch statistics helpers shared by dataset and baseline runners.

Kept import-light (numpy + pathlib only) so unit tests do not pull in
torch/transformers.
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Directory names that identify a source dataset within an image path.
KNOWN_DATASETS = {"lexica_dataset", "celeba", "flickr8k", "relaion400m", "coco"}


def detect_dataset(image_path: str) -> str:
    """Infer dataset name from an image path by matching known directory names."""
    for part in Path(image_path).parts:
        if part in KNOWN_DATASETS:
            return part
    return "unknown"


def compute_stats(values: List[float]) -> Dict[str, Optional[float]]:
    """Compute mean/std/min/max for a list of values (None fields if empty)."""
    if not values:
        return {"mean": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
