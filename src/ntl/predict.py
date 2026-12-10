"""Build a local submission from the artifacts in this repo.

Mirrors what the Kaggle notebook does: fit the TF-IDF ensemble on all of train,
optionally average fine-tuned transformer fold checkpoints, blend with the OOF
weights from ``artifacts/blend.json``, write a validated parquet.

    python -m src.ntl.predict
    python -m src.ntl.predict --transformer-dir artifacts/transformer/... --no-transformer
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline_cv import load_train
from .config import ARTIFACT_DIR, DATA_DIR, MODELS, SUBMISSION_DIR
from .features import normalize, stylometric_matrix
from .tfidf_model import TfidfEnsemble, Member


def load_test() -> pd.DataFrame:
    for cand in (DATA_DIR / "test.csv", Path("test.csv")):
        if cand.exists():
            df = pd.read_csv(cand)
            df["text"] = df["text"].map(normalize)
            return df
    raise FileNotFoundError("test.csv not found")


def find_fold_checkpoints(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("ckpt*") if (p / "config.json").exists()) or sorted(
        p for p in root.rglob("seed*_fold*") if (p / "config.json").exists()
    )


def default_transformer_dir() -> str:
    """Pick the encoder run with the best recorded OOF score."""
    best = (-1.0, str(ARTIFACT_DIR / "transformer"))
    for m in ARTIFACT_DIR.glob("transformer*/**/metrics.json"):
        try:
            r = json.loads(m.read_text())
        except (OSError, ValueError):
            continue
        s = float(r.get("oof_balanced_accuracy", -1.0))
        if s > best[0] and find_fold_checkpoints(m.parent):
            best = (s, str(m.parent))
    return best[1]


def blend_weights() -> tuple[float, dict]:
    """Read the deployable encoder/TF-IDF weight chosen on OOF probabilities."""
    p = ARTIFACT_DIR / "blend.json"
    if not p.exists():
        return 0.5, {}
    report = json.loads(p.read_text())
    deploy = report.get("deploy") or {}
    if "w_transformer" in deploy:
        return float(deploy["w_transformer"]), report
    weights = report.get("weights", {})
    trans = sum(w for k, w in weights.items() if "transformer" in k)
    total = sum(weights.values()) or 1.0
    return trans / total, report


def member_for(name: str) -> object:
    """Reconstruct a linear member whose OOF matrix contributed to the blend."""
    if name.endswith("tfidf_ensemble"):
        return TfidfEnsemble()
    if "char26" in name:
        return Member(classifier="lr", C=4.0, use_word=False, char_ngrams=(2, 6))
    if "word13" in name:
        return Member(classifier="lr", C=4.0, use_char=False, word_ngrams=(1, 3))
    if "funcword" in name:
        return Member(classifier="lr", C=4.0, use_char=False, function_only=True)
    if "masked" in name:
        return Member(classifier="lr", C=4.0, mask_numbers=True)
    if "style_svc" in name:
        return Member(classifier="svc", C=0.5, use_style=True)
    if "style_lr" in name:
        return Member(classifier="lr", C=4.0, use_style=True)
    if "word_char_svc" in name:
        return Member(classifier="svc", C=0.5)
    if "word_char_lr_c1" in name:
        return Member(classifier="lr", C=1.0)
    if "word_lr" in name and "char" not in name:
        return Member(classifier="lr", C=4.0, char_ngrams=(2, 2))
    # default word+char LR (covers word_char_lr and variants)
    return Member(classifier="lr", C=4.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transformer-dir", default=None,
                    help="checkpoint directory; default: best OOF score under artifacts/")
    ap.add_argument("--no-transformer", action="store_true")
    ap.add_argument("--full-blend", action="store_true",
                    help="Reproduce the full OOF-greedy blend (all members) instead of "
                         "the deployable two-member pair.")
    ap.add_argument("--out", default=str(SUBMISSION_DIR / "submission.parquet"))
    ap.add_argument("--max-len", type=int, default=320)
    args = ap.parse_args()
    if args.transformer_dir is None:
        args.transformer_dir = default_transformer_dir()
        print(f"transformer dir (auto): {args.transformer_dir}")

    train, test = load_train(), load_test()
    y = train["model"].map({m: i for i, m in enumerate(MODELS)}).to_numpy()
    print(f"train={len(train)} test={len(test)}")

    texts_list = train["text"].tolist()
    test_texts = test["text"].tolist()

    w_trans, report = blend_weights()
    ckpts = [] if args.no_transformer else find_fold_checkpoints(Path(args.transformer_dir))

    weights = report.get("weights") if args.full_blend else None
    if args.full_blend and weights:
        print("full blend weights:", weights)
        probs = np.zeros((len(test), len(MODELS)))
        for name, w in weights.items():
            if "transformer" in name:
                if not ckpts:
                    print(f"  skip {name}: no transformer checkpoints")
                    continue
                from .infer_transformer import predict_proba
                p = predict_proba(test_texts, ckpts, max_len=args.max_len, tta=True)
            else:
                m = member_for(name)
                m.fit(texts_list, y)
                p = m.predict_proba(test_texts)
            probs += w * p
            print(f"  {name:40s} w={w:.3f} done")
        total = sum(weights.values()) or 1.0
        probs /= total
    elif ckpts and w_trans > 0:
        ens = TfidfEnsemble().fit(texts_list, y)
        probs_tfidf = ens.predict_proba(test_texts)
        from .infer_transformer import predict_proba
        probs_trans = predict_proba(test_texts, ckpts, max_len=args.max_len, tta=True)
        probs = w_trans * probs_trans + (1 - w_trans) * probs_tfidf
        print(f"blended {len(ckpts)} checkpoints, transformer weight={w_trans:.2f}")
    else:
        ens = TfidfEnsemble().fit(texts_list, y)
        probs = ens.predict_proba(test_texts)
        print("TF-IDF only (no transformer checkpoints or zero weight)")

    sub = pd.DataFrame({"id": test["id"].values,
                        "model": np.array(MODELS)[probs.argmax(1)]})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(out, index=False)
    print(f"wrote {out} ({len(sub)} rows)")
    print(sub.head())


if __name__ == "__main__":
    main()
