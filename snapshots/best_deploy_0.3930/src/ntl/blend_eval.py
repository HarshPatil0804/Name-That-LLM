"""Honest evaluation of the blending *procedure* itself.

``blend.py`` picks weights on the same OOF probabilities it scores, which makes
0.3986 / 0.4016 slightly optimistic. Here the weight search is re-fitted inside
GroupKFold: the weights for a held-out prompt fold are chosen using only the
other folds' OOF rows. Any gap between this number and ``blend.json`` is pure
selection bias.

    python -m src.ntl.blend_eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from .baseline_cv import load_train
from .blend import discover, greedy
from .config import ARTIFACT_DIR


def score(p, y):
    return balanced_accuracy_score(y, p.argmax(1))


def fit_greedy(cands, y, rows, rounds=8):
    sub = {k: v[rows] for k, v in cands.items()}
    weights, _, _ = greedy(sub, y[rows], rounds)
    return weights


def fit_coordinate(cands, y, rows, rounds=8, restarts=4, seed=0):
    """Random-restart hill climb on continuous weights."""
    rng = np.random.default_rng(seed)
    names = sorted(cands)
    M = np.stack([cands[n][rows] for n in names])
    yy = y[rows]

    def ev(w):
        return score(np.tensordot(w, M, axes=(0, 0)), yy)

    best_w, best_s = np.ones(len(names)) / len(names), ev(np.ones(len(names)) / len(names))
    for r in range(restarts):
        w = rng.dirichlet(np.ones(len(names))) if r else best_w.copy()
        s = ev(w)
        step = 0.25
        for _ in range(rounds * 4):
            improved = False
            for i in range(len(names)):
                for delta in (step, -step):
                    trial = w.copy()
                    trial[i] = max(0.0, trial[i] + delta)
                    if trial.sum() == 0:
                        continue
                    trial /= trial.sum()
                    ts = ev(trial)
                    if ts > s + 1e-9:
                        w, s, improved = trial, ts, True
            if not improved:
                step *= 0.5
                if step < 0.02:
                    break
        if s > best_s:
            best_w, best_s = w, s
    return {n: float(v) for n, v in zip(names, best_w) if v > 1e-4}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ARTIFACT_DIR))
    ap.add_argument("--out", default=str(ARTIFACT_DIR / "blend_eval.json"))
    args = ap.parse_args()

    found = discover(Path(args.root))
    y = next(iter(found.values()))[1]
    cands = {k: v[0] for k, v in found.items()}
    df = load_train()
    groups = df["prompt_id"].to_numpy()

    res = {}
    for name, fit in (("greedy", fit_greedy), ("coordinate", fit_coordinate)):
        oof = np.zeros((len(y), next(iter(cands.values())).shape[1]))
        for tr, va in GroupKFold(n_splits=5).split(y, y, groups):
            w = fit(cands, y, tr)
            oof[va] = sum(wt * cands[k][va] for k, wt in w.items()) / sum(w.values())
        res[name] = score(oof, y)
        print(f"{name:11s} nested grouped OOF = {res[name]:.4f}")

    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"wrote {args.out}  (compare with blend.json, which is fitted on all OOF rows)")


if __name__ == "__main__":
    main()
