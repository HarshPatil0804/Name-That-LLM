"""Diagnostics and error analysis for the OOF predictions.

    python -m src.ntl.analyze                 # dataset report + blend errors
    python -m src.ntl.analyze --probs artifacts/blend_oof_probs.npy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .baseline_cv import load_train
from .config import ARTIFACT_DIR, MODELS


def dataset_report(df: pd.DataFrame) -> dict:
    wc = df["text"].str.split().str.len()
    per_prompt = df.groupby("prompt_id").size()
    report = {
        "n_rows": int(len(df)),
        "n_prompts": int(df["prompt_id"].nunique()),
        "per_prompt_min": int(per_prompt.min()),
        "per_prompt_max": int(per_prompt.max()),
        "words_mean": float(wc.mean()),
        "words_p10": float(wc.quantile(0.10)),
        "words_p50": float(wc.quantile(0.50)),
        "words_p90": float(wc.quantile(0.90)),
        "duplicate_texts": int(df["text"].duplicated().sum()),
        "models": int(df["model"].nunique()),
        "rows_per_model": {k: int(v) for k, v in df["model"].value_counts().items()},
        "mean_words_per_model": {k: round(float(v), 1) for k, v in
                                 df.groupby("model")["text"].apply(
                                     lambda s: s.str.split().str.len().mean()).items()},
    }
    return report


def error_analysis(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=list(range(len(MODELS))))
    recalls = {MODELS[c]: round(float((pred[y == c] == c).mean()), 3) for c in range(len(MODELS))}
    pairs = []
    for i in range(len(MODELS)):
        for j in range(len(MODELS)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), MODELS[i], MODELS[j]))
    pairs.sort(reverse=True)
    conf = probs.max(1)
    correct = pred == y
    return {
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "accuracy": round(float(correct.mean()), 4),
        "mean_confidence": round(float(conf.mean()), 4),
        "mean_confidence_correct": round(float(conf[correct].mean()), 4),
        "mean_confidence_wrong": round(float(conf[~correct].mean()) if (~correct).any() else 0.0, 4),
        "per_class_recall": recalls,
        "top_confusions": [{"true": t, "predicted": p, "count": n} for n, t, p in pairs[:15]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default=str(ARTIFACT_DIR / "blend_oof_probs.npy"))
    ap.add_argument("--out", default=str(ARTIFACT_DIR / "analysis.json"))
    args = ap.parse_args()

    df = load_train()
    y = df["model"].map({m: i for i, m in enumerate(MODELS)}).to_numpy()
    report = {"dataset": dataset_report(df)}

    print(f"rows={len(df)} prompts={df['prompt_id'].nunique()} "
          f"dup_texts={df['text'].duplicated().sum()}")
    ds = report["dataset"]
    print(f"words: mean={ds['words_mean']:.0f} p10={ds['words_p10']:.0f} "
          f"p50={ds['words_p50']:.0f} p90={ds['words_p90']:.0f}")

    p = Path(args.probs)
    if p.exists():
        probs = np.load(p)
        if probs.shape[0] == len(df):
            err = error_analysis(probs, y)
            report["errors"] = err
            print(f"\nOOF balanced accuracy: {err['balanced_accuracy']} "
                  f"(accuracy {err['accuracy']})")
            print("weakest classes:")
            for k, v in sorted(err["per_class_recall"].items(), key=lambda kv: kv[1])[:6]:
                print(f"  {k:24s} recall={v:.3f}")
            print("top confusions:")
            for c in err["top_confusions"][:8]:
                print(f"  {c['true']} -> {c['predicted']}: {c['count']}")
    else:
        print(f"\n(no OOF probs at {p}; skipping error analysis)")

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
