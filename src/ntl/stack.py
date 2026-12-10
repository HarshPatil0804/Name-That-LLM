"""Stack the grouped OOF probability matrices with a small logistic regression.

Greedy averaging only picks integer weights on a fixed grid of candidates. A
stacker can learn *per-class* trust (e.g. "believe the encoder on Claude, believe
char n-grams on GLM"), which is exactly the failure mode left after the blend.

Honesty: the stacker is trained inside the same ``GroupKFold`` split that
produced the base OOF matrices. That is not perfectly nested (base models saw
other folds' rows of the same prompt), but no prompt is shared between the
stacker's training rows and its validation rows, so the comparison against the
blend is like-for-like.

    python -m src.ntl.stack
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from .baseline_cv import load_train
from .blend import discover
from .config import ARTIFACT_DIR, MODELS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ARTIFACT_DIR))
    ap.add_argument("--out", default=str(ARTIFACT_DIR / "stack.json"))
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    found = discover(Path(args.root))
    y = next(iter(found.values()))[1]
    names = sorted(found)
    X = np.hstack([found[n][0] for n in names])
    X = np.log(np.clip(X, 1e-6, 1.0))
    print(f"{len(names)} members, X={X.shape}")

    df = load_train()
    groups = df["prompt_id"].to_numpy()
    if len(groups) != len(y):
        raise SystemExit("prompt groups do not match OOF rows")

    oof = np.zeros((len(y), len(MODELS)))
    for tr, va in GroupKFold(n_splits=5).split(X, y, groups):
        clf = LogisticRegression(C=args.C, max_iter=2000, class_weight="balanced")
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[va])
        oof[va][:, clf.classes_] = p
    score = balanced_accuracy_score(y, oof.argmax(1))
    print(f"stacked OOF balanced accuracy = {score:.4f}")
    np.save(ARTIFACT_DIR / "stack_oof_probs.npy", oof)
    Path(args.out).write_text(json.dumps(
        {"members": names, "C": args.C, "balanced_accuracy": float(score)}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
