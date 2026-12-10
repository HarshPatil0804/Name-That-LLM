"""Prompt-grouped cross-validation harness.

Test passages come from prompts that never appear in training, so any split that
mixes prompts between folds overstates accuracy (the same prompt's wording
leaks). Every number reported by this project uses GroupKFold on ``prompt_id``.

Usage:
    python -m src.ntl.baseline_cv --configs all
    python -m src.ntl.baseline_cv --configs word_char_lr --folds 5
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import ARTIFACT_DIR, DATA_DIR, EXPERIMENT_DIR, MODELS, RANDOM_STATE
from .features import FUNCTION_WORDS, normalize, stylometric_matrix


# --------------------------------------------------------------------- loading
def load_train() -> pd.DataFrame:
    """Load train.csv from ./data, falling back to the project root copy."""
    for cand in (DATA_DIR / "train.csv", Path("train.csv"), Path("train (1).csv")):
        if cand.exists():
            df = pd.read_csv(cand)
            df["text"] = df["text"].map(normalize)
            df = df[df["text"].str.len() > 0].reset_index(drop=True)
            return df
    raise FileNotFoundError("train.csv not found in data/")


# ------------------------------------------------------------------ modelling
@dataclass
class Config:
    name: str
    kind: str  # which model family
    use_word: bool = True
    use_char: bool = True
    use_style: bool = False
    use_topic: bool = False  # SVD of word tfidf as dense features
    word_min_df: int = 2
    char_min_df: int = 3
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] = (2, 5)
    function_only: bool = False
    mask_numbers: bool = False
    C: float = 1.0
    class_weight: str | None = "balanced"


def build_vectors(cfg: Config):
    """Return a function mapping raw texts -> (train-fit) design matrix pieces."""
    steps = []
    if cfg.use_word:
        kwargs = {"vocabulary": FUNCTION_WORDS} if cfg.function_only else {
            "token_pattern": r"[A-Za-z][A-Za-z'’-]+"}
        steps.append(("word", TfidfVectorizer(
            analyzer="word", ngram_range=cfg.word_ngrams, min_df=cfg.word_min_df,
            sublinear_tf=True, strip_accents=None, lowercase=True, **kwargs,
        )))
    if cfg.use_char:
        steps.append(("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=cfg.char_ngrams, min_df=cfg.char_min_df,
            sublinear_tf=True, lowercase=True,
        )))
    return steps


def _fit_vectorizers(steps, texts):
    mats = []
    for _, vec in steps:
        mats.append(vec.fit_transform(texts))
    return mats


def _transform(steps, texts):
    return [vec.transform(texts) for _, vec in steps]


def _stack(mats, style=None, scaler=None):
    from scipy.sparse import csr_matrix, hstack

    parts = [csr_matrix(m) if not hasattr(m, "tocsr") else m.tocsr() for m in mats]
    if style is not None:
        s = style if scaler is None else scaler.transform(style)
        parts.append(csr_matrix(s))
    return hstack(parts).tocsr() if len(parts) > 1 else parts[0]


def make_model(cfg: Config):
    if cfg.kind == "lr":
        return LogisticRegression(
            C=cfg.C, max_iter=3000, class_weight=cfg.class_weight, n_jobs=-1,
        )
    if cfg.kind == "svc":
        return LinearSVC(C=cfg.C, class_weight=cfg.class_weight, max_iter=5000)
    if cfg.kind == "sgd":
        return SGDClassifier(
            loss="modified_huber", alpha=1.0 / (cfg.C * 1000), max_iter=2000,
            class_weight=cfg.class_weight, random_state=RANDOM_STATE,
        )
    raise ValueError(cfg.kind)


def _probs(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    scores = model.decision_function(X)
    scores = np.atleast_2d(scores)
    scores = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(scores)
    return e / e.sum(axis=1, keepdims=True)


def run_cv(cfg: Config, df: pd.DataFrame, folds: int = 5, split: str = "group") -> dict:
    y = df["model"].map({m: i for i, m in enumerate(MODELS)}).to_numpy()
    groups = df["prompt_id"].to_numpy()
    texts = df["text"].tolist()

    oof = np.zeros((len(df), len(MODELS)), dtype=np.float64)
    if split == "group":
        splitter = GroupKFold(n_splits=folds)
        splits = list(splitter.split(texts, y, groups))
    else:
        # deliberately leaky reference point: same prompt in train and validation
        from sklearn.model_selection import StratifiedKFold
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
        splits = list(splitter.split(texts, y))
    t0 = time.time()

    for fold, (tr, va) in enumerate(splits):
        tr_txt = [texts[i] for i in tr]
        va_txt = [texts[i] for i in va]
        if cfg.mask_numbers:
            import re
            tr_txt = [re.sub(r"\d+", "0", t) for t in tr_txt]
            va_txt = [re.sub(r"\d+", "0", t) for t in va_txt]

        steps = build_vectors(cfg)
        tr_mats = _fit_vectorizers(steps, tr_txt)
        va_mats = _transform(steps, va_txt)

        scaler = None
        tr_style = va_style = None
        if cfg.use_style:
            tr_style = stylometric_matrix(tr_txt)
            va_style = stylometric_matrix(va_txt)
            scaler = StandardScaler().fit(tr_style)

        Xtr = _stack(tr_mats, tr_style, scaler)
        Xva = _stack(va_mats, va_style, scaler)

        model = make_model(cfg)
        model.fit(Xtr, y[tr])
        p = _probs(model, Xva)
        # map probabilities onto the global class order
        classes = getattr(model, "classes_", np.arange(len(MODELS)))
        full = np.zeros((len(va), len(MODELS)))
        full[:, classes] = p
        oof[va] = full

    pred = oof.argmax(1)
    ba = balanced_accuracy_score(y, pred)
    recalls = {MODELS[c]: float((pred[y == c] == c).mean()) for c in range(len(MODELS))}
    cm = confusion_matrix(y, pred, labels=list(range(len(MODELS))))
    elapsed = time.time() - t0

    return {
        "config": cfg.__dict__,
        "balanced_accuracy": float(ba),
        "accuracy": float((pred == y).mean()),
        "per_class_recall": recalls,
        "fold_time_sec": elapsed / folds,
        "n_train": int(len(df)),
        "n_prompts": int(len(set(groups))),
        "split": split,
        "oof_probs": oof,
        "y": y,
        "confusion": cm,
    }


# ----------------------------------------------------------------- config sets
def configs() -> dict[str, Config]:
    return {
        # --- lexical surface models -------------------------------------------
        "word_lr": Config("word_lr", "lr", use_char=False, C=4.0),
        "word_char_lr": Config("word_char_lr", "lr", C=4.0),
        "word_char_lr_c1": Config("word_char_lr_c1", "lr", C=1.0),
        "word_char_svc": Config("word_char_svc", "svc", C=0.5),
        # --- add prompt-agnostic style ---------------------------------------
        "word_char_style_svc": Config("word_char_style_svc", "svc", use_style=True, C=0.5),
        "style_only_svc": Config("style_only_svc", "svc", use_word=False, use_char=False,
                                use_style=True, C=1.0),
        "style_only_lr": Config("style_only_lr", "lr", use_word=False, use_char=False,
                               use_style=True, C=1.0),
        "word_char_style_lr": Config("word_char_style_lr", "lr", use_style=True, C=4.0),
        # --- hygiene checks ---------------------------------------------------
        "word_char_lr_masked": Config("word_char_lr_masked", "lr", C=4.0, mask_numbers=True),
        "word_char_lr_noweight": Config("word_char_lr_noweight", "lr", C=4.0, class_weight=None),
        # --- extra views: longer word n-grams, longer char n-grams,
        #     function words only (pure style view, prompt-independent)
        "word13_lr": Config("word13_lr", "lr", use_char=False, word_ngrams=(1, 3), C=4.0),
        "char26_lr": Config("char26_lr", "lr", use_word=False, char_ngrams=(2, 6), C=4.0),
        "funcword_lr": Config("funcword_lr", "lr", use_char=False, function_only=True,
                              word_ngrams=(1, 2), word_min_df=1, C=4.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="all")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--split", choices=["group", "random"], default="group")
    ap.add_argument("--out", default=str(EXPERIMENT_DIR))
    args = ap.parse_args()

    df = load_train()
    registry = configs()
    names = list(registry) if args.configs == "all" else args.configs.split(",")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {}
    for name in names:
        res = run_cv(registry[name], df, folds=args.folds, split=args.split)
        d = out_root / (name if args.split == "group" else f"{name}__random_split")
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "oof_probs.npy", res.pop("oof_probs"))
        np.save(d / "y.npy", res.pop("y"))
        pd.DataFrame(res.pop("confusion")).to_csv(d / "confusion.csv", index=False)
        (d / "metrics.json").write_text(json.dumps(res, indent=2))
        summary[name] = {k: res[k] for k in ("balanced_accuracy", "accuracy", "fold_time_sec")}
        print(f"{name:24s} bal_acc={res['balanced_accuracy']:.4f} "
              f"acc={res['accuracy']:.4f} ({res['fold_time_sec']:.1f}s/fold)")

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    best = max(summary, key=lambda k: summary[k]["balanced_accuracy"])
    print(f"\nbest: {best} ({summary[best]['balanced_accuracy']:.4f})")


if __name__ == "__main__":
    main()
