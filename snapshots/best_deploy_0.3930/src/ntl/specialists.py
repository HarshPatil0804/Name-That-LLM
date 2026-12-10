"""Sibling-model specialists on top of the blend.

Most residual errors are inside a family (gemini flash variants, gpt-5.6
variants, glm-5.3 vs glm-5.3-flash). A binary/small-group classifier sees a much
easier problem than the 18-way one, so we train one small-group model per
confusable family and let it re-decide only the rows the base blend puts inside
that family.

Everything is scored with the same prompt-grouped OOF split as the blend, and a
specialist is kept only if it raises overall OOF balanced accuracy.

    python -m src.ntl.specialists
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from .baseline_cv import load_train
from .config import ARTIFACT_DIR, MODELS
from .tfidf_model import Member

# Confusable families taken from the blend confusion matrix.
GROUPS: dict[str, list[str]] = {
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "gpt56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "glm": ["glm-5.3", "glm-5.3-flash"],
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8",
               "claude-opus-5", "claude-sonnet-5"],
}


def group_oof(texts, y, groups, idx: list[int], member_factory, folds: int = 5):
    """OOF probabilities for the classes in ``idx`` only."""
    out = np.zeros((len(y), len(idx)))
    gkf = GroupKFold(n_splits=folds)
    for tr, va in gkf.split(texts, y, groups):
        sub = [t for t in tr if y[t] in idx]
        member = member_factory()
        member.fit([texts[t] for t in sub], [idx.index(y[t]) for t in sub])
        p = member.predict_proba([texts[t] for t in va])
        out[va] = p[:, idx]
    return out


def routed_probs(base: np.ndarray, y: np.ndarray, spec: dict[str, np.ndarray],
                 groups: dict[str, list[int]], weight: float) -> np.ndarray:
    """Replace the intra-family decision with the specialist's, keep the rest."""
    out = base.copy()
    for name, idx in groups.items():
        rows = np.isin(base.argmax(1), idx)
        if not rows.any() or name not in spec:
            continue
        sub = out[np.ix_(rows, idx)]
        mixed = (1.0 - weight) * sub + weight * spec[name][rows]
        mixed = mixed / np.maximum(mixed.sum(1, keepdims=True), 1e-12)
        out[np.ix_(rows, idx)] = mixed
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ARTIFACT_DIR / "blend_oof_probs.npy"))
    ap.add_argument("--out", default=str(ARTIFACT_DIR / "specialists.json"))
    args = ap.parse_args()

    df = load_train()
    texts = df["text"].tolist()
    y = df["model"].map({m: i for i, m in enumerate(MODELS)}).to_numpy()
    groups = df["prompt_id"].to_numpy()
    base = np.load(args.base)
    if base.shape[0] != len(y):
        raise SystemExit(f"base OOF rows {base.shape[0]} != train rows {len(y)}")

    base_score = balanced_accuracy_score(y, base.argmax(1))
    print(f"base blend OOF = {base_score:.4f}")

    idx_groups = {n: [MODELS.index(m) for m in ms] for n, ms in GROUPS.items()}
    spec: dict[str, np.ndarray] = {}
    for name, idx in idx_groups.items():
        spec[name] = group_oof(texts, y, groups, idx,
                               lambda: Member(classifier="lr", C=4.0, use_style=True))
        rows = np.isin(y, idx)
        acc = balanced_accuracy_score(
            [idx.index(v) for v in y[rows]], spec[name][rows].argmax(1))
        covered = np.isin(base.argmax(1), idx).sum()
        print(f"  {name:13s} in-group OOF bal_acc={acc:.4f} rows={rows.sum()} routed={covered}")

    best = (base_score, 0.0)
    for w in np.linspace(0.0, 1.0, 11):
        s = balanced_accuracy_score(y, routed_probs(base, y, spec, idx_groups, float(w)).argmax(1))
        print(f"  weight {w:.1f} -> {s:.4f}")
        if s > best[0] + 1e-9:
            best = (s, float(w))

    print(f"\nbest routed OOF = {best[0]:.4f} at weight {best[1]:.1f} "
          f"(delta {best[0] - base_score:+.4f})")
    report = {"base": base_score, "best": best[0], "weight": best[1],
              "groups": {k: GROUPS[k] for k in GROUPS}, "kept": best[1] > 0}
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
