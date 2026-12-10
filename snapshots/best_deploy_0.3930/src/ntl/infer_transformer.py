"""Inference helpers for the fine-tuned encoder checkpoints."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import MODELS
from .features import normalize


def predict_proba(texts: list[str], model_dirs: list[str | Path], batch_size: int = 32,
                  max_len: int = 320, tta: bool = True) -> np.ndarray:
    """Average probabilities over one or more saved fold checkpoints.

    ``tta`` averages the model over the full passage and a tail crop, which is
    cheap insurance against the CLS token missing the end of long passages.
    """
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = [normalize(t) for t in texts]
    views = [texts]
    if tta:
        views.append([t[len(t) // 4:] for t in texts])

    total = np.zeros((len(texts), len(MODELS)))
    for md in model_dirs:
        tokenizer = AutoTokenizer.from_pretrained(md)
        model = AutoModelForSequenceClassification.from_pretrained(md).to(device).eval()
        for view in views:
            for start in range(0, len(view), batch_size):
                chunk = view[start:start + batch_size]
                enc = tokenizer(chunk, truncation=True, max_length=max_len,
                                padding=True, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.no_grad(), torch.autocast(
                    device_type=device.type, enabled=device.type == "cuda"
                ):
                    logits = model(**enc).logits.float().cpu().numpy()
                p = np.exp(logits - logits.max(1, keepdims=True))
                total[start:start + len(chunk)] += p / p.sum(1, keepdims=True)
    return total / (len(model_dirs) * len(views))
