"""Prompt-grouped CV for the TF-IDF ensemble used in the blend and notebook.

    python -m src.ntl.tfidf_cv
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from .baseline_cv import load_train
from .config import EXPERIMENT_DIR, MODELS
from .tfidf_model import TfidfEnsemble


def main() -> None:
    df = load_train()
    y = df["model"].map({m: i for i, m in enumerate(MODELS)}).to_numpy()
    groups = df["prompt_id"].to_numpy()
    texts = df["text"].tolist()

    oof = np.zeros((len(df), len(MODELS)))
    t0 = time.time()
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=5).split(texts, y, groups)):
        ens = TfidfEnsemble().fit([texts[i] for i in tr], y[tr])
        oof[va] = ens.predict_proba([texts[i] for i in va])
        print(f"fold {fold + 1}: {balanced_accuracy_score(y[va], oof[va].argmax(1)):.4f}")

    ba = balanced_accuracy_score(y, oof.argmax(1))
    out = EXPERIMENT_DIR / "tfidf_ensemble"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof_probs.npy", oof)
    np.save(out / "y.npy", y)
    (out / "metrics.json").write_text(json.dumps({
        "config": {"name": "tfidf_ensemble"},
        "balanced_accuracy": float(ba),
        "accuracy": float((oof.argmax(1) == y).mean()),
        "fold_time_sec": (time.time() - t0) / 5,
        "n_train": len(df),
        "n_prompts": int(len(set(groups))),
        "split": "group",
    }, indent=2))
    print(f"TF-IDF ensemble OOF balanced accuracy = {ba:.4f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
