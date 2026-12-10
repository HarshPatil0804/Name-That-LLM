"""Validate a submission against the competition rules.

Rules enforced:
  * columns exactly ``id`` and ``model``
  * one row per test id, no duplicates, no missing ids
  * no nulls
  * every label is one of the 18 candidate model names
"""
from __future__ import annotations

import argparse

import pandas as pd

from .config import MODELS


def validate(sub: pd.DataFrame, test_ids: list[str] | None = None) -> list[str]:
    problems: list[str] = []
    if list(sub.columns) != ["id", "model"]:
        problems.append(f"columns must be ['id', 'model'], got {list(sub.columns)}")
    if sub.isna().any().any():
        problems.append("submission contains null values")
    if sub["id"].duplicated().any():
        problems.append("submission repeats ids")
    bad = sorted(set(sub["model"].dropna()) - set(MODELS))
    if bad:
        problems.append(f"labels outside the 18 allowed names: {bad}")
    if test_ids is not None:
        missing = set(test_ids) - set(sub["id"])
        extra = set(sub["id"]) - set(test_ids)
        if missing:
            problems.append(f"{len(missing)} test ids missing")
        if extra:
            problems.append(f"{len(extra)} unknown ids present")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--test", default="data/test.csv")
    args = ap.parse_args()
    sub = pd.read_parquet(args.path)
    test_ids = pd.read_csv(args.test)["id"].tolist()
    problems = validate(sub, test_ids)
    if problems:
        print("INVALID:")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)
    print(f"OK: {args.path} has {len(sub)} rows, all ids present, all labels valid")
    print(sub["model"].value_counts().to_string())


if __name__ == "__main__":
    main()
