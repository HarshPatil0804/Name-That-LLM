"""Blend OOF probability matrices with greedy forward selection.

Every candidate (a TF-IDF config, a transformer seed/fold model) is scored on
the *same* prompt-grouped OOF split, so the blend weight search is honest as
long as the candidates themselves were produced with GroupKFold.

    python -m src.ntl.blend
    python -m src.ntl.blend --rounds 12 --out artifacts/blend.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from .config import ARTIFACT_DIR, MODELS


def discover(root: Path, skip: tuple[str, ...] = ("__random_split",)) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    found = {}
    for p in sorted(root.rglob("oof_probs.npy")):
        if any(s in str(p) for s in skip):
            continue
        y_path = p.with_name("y.npy")
        if not y_path.exists():
            continue
        prob = np.load(p)
        y = np.load(y_path)
        if prob.shape[0] != y.shape[0]:
            continue
        name = str(p.parent.relative_to(root)).replace("\\", "/")
        found[name] = (prob, y)
    return found


def score(prob: np.ndarray, y: np.ndarray) -> float:
    return float(balanced_accuracy_score(y, prob.argmax(1)))


def greedy(cands: dict[str, np.ndarray], y: np.ndarray, rounds: int = 10):
    """Hill-climb the average, allowing repeats (i.e. integer weights)."""
    n_classes = next(iter(cands.values())).shape[1]
    current = np.zeros((len(y), n_classes), dtype=np.float64)
    chosen: list[str] = []
    best_score = 0.0
    history = []
    for _ in range(rounds):
        step_best = (-1.0, None)
        for name, prob in cands.items():
            trial = (current * len(chosen) + prob) / (len(chosen) + 1)
            s = score(trial, y)
            if s > step_best[0]:
                step_best = (s, name)
        if step_best[1] is None or step_best[0] <= best_score + 1e-6:
            break
        chosen.append(step_best[1])
        current = (current * (len(chosen) - 1) + cands[step_best[1]]) / len(chosen)
        best_score = step_best[0]
        history.append({"added": step_best[1], "balanced_accuracy": best_score})
        print(f"  + {step_best[1]:45s} -> {best_score:.4f}")
    weights: dict[str, float] = {}
    for name in chosen:
        weights[name] = weights.get(name, 0.0) + 1.0 / len(chosen)
    return weights, best_score, history


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ARTIFACT_DIR))
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--out", default=str(ARTIFACT_DIR / "blend.json"))
    args = ap.parse_args()

    found = discover(Path(args.root))
    if not found:
        raise SystemExit("no oof_probs.npy found - run baseline_cv / train_transformer first")
    sizes = {v[0].shape[0] for v in found.values()}
    if len(sizes) != 1:
        raise SystemExit(f"OOF matrices have different row counts: {sizes}")

    y = next(iter(found.values()))[1]
    print(f"{len(found)} candidates, {len(y)} OOF rows, {len(np.unique(y))} classes\n")
    singles = {name: score(prob, y) for name, (prob, _) in found.items()}
    for name, s in sorted(singles.items(), key=lambda kv: -kv[1]):
        print(f"  {name:45s} {s:.4f}")

    weights, best, history = greedy({k: v[0] for k, v in found.items()}, y, args.rounds)
    blend = sum(w * found[k][0] for k, w in weights.items())

    # Deployable two-member blend: exactly what src/ntl/predict.py and the Kaggle
    # notebook reconstruct at inference time (encoder + TF-IDF ensemble).
    deploy = None
    trans = [k for k in found if "transformer" in k]
    tfidf = [k for k in found if k.endswith("tfidf_ensemble")]
    if trans and tfidf:
        # Use the strongest encoder run, never whichever directory sorts first.
        trans = sorted(trans, key=lambda k: -singles[k])
        a, b = found[trans[0]][0], found[tfidf[0]][0]
        best_w, best_s = 1.0, -1.0
        for w in np.linspace(0.0, 1.0, 41):
            s = score(w * a + (1 - w) * b, y)
            if s > best_s:
                best_w, best_s = float(w), s
        deploy = {"transformer": trans[0], "tfidf_ensemble": tfidf[0],
                  "w_transformer": best_w, "balanced_accuracy": best_s,
                  "accuracy": float(((best_w * a + (1 - best_w) * b).argmax(1) == y).mean())}
        print(f"\ndeployable pair: transformer*{best_w:.2f} + tfidf*{1 - best_w:.2f} "
              f"-> {best_s:.4f}")

    report = {
        "deploy": deploy,
        "singles": singles,
        "weights": weights,
        "blend_balanced_accuracy": best,
        "blend_accuracy": float((blend.argmax(1) == y).mean()),
        "history": history,
        "per_class_recall": {
            MODELS[c]: float((blend.argmax(1)[y == c] == c).mean()) for c in range(len(MODELS))
        },
        "n_candidates": len(found),
        "n_rows": int(len(y)),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    np.save(Path(args.out).with_name("blend_oof_probs.npy"), blend)
    print(f"\nfull blend balanced accuracy = {best:.4f}  (acc {report['blend_accuracy']:.4f})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
