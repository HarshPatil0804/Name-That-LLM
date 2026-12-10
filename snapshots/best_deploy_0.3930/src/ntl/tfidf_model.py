"""TF-IDF + linear model that is cheap, CPU-only and surprisingly hard to beat
as an ensemble member. Saved with joblib so notebooks can reload it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import MODELS, RANDOM_STATE
from .features import FUNCTION_WORDS, normalize, stylometric_matrix


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class Member:
    """One (vectoriser set, classifier) pair."""

    use_style: bool = False
    use_word: bool = True
    use_char: bool = True
    classifier: str = "lr"
    C: float = 4.0
    word_min_df: int = 2
    char_min_df: int = 3
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] = (2, 5)
    weight: float = 1.0
    mask_numbers: bool = False
    function_only: bool = False
    _vecs: list = field(default_factory=list)
    _model: object = None
    _scaler: object = None

    def _clean(self, texts):
        texts = [normalize(t) for t in texts]
        if self.mask_numbers:
            texts = [re.sub(r"\d+", "0", t) for t in texts]
        return texts

    def fit(self, texts, y):
        texts = self._clean(texts)
        self._vecs = []
        if self.use_word:
            kw = {"vocabulary": FUNCTION_WORDS} if self.function_only else {
                "token_pattern": r"[A-Za-z][A-Za-z'’-]+"}
            self._vecs.append(TfidfVectorizer(
                analyzer="word", ngram_range=self.word_ngrams,
                min_df=self.word_min_df, sublinear_tf=True, **kw))
        if self.use_char:
            self._vecs.append(TfidfVectorizer(
                analyzer="char_wb", ngram_range=self.char_ngrams,
                min_df=self.char_min_df, sublinear_tf=True))
        mats = [v.fit_transform(texts) for v in self._vecs]
        style = None
        if self.use_style:
            style = stylometric_matrix(texts)
            self._scaler = StandardScaler().fit(style)
            mats.append(csr_matrix(self._scaler.transform(style)))
        X = hstack(mats).tocsr()
        if self.classifier == "lr":
            self._model = LogisticRegression(C=self.C, max_iter=3000,
                                             class_weight="balanced", n_jobs=-1)
        else:
            self._model = LinearSVC(C=self.C, class_weight="balanced", max_iter=5000)
        self._model.fit(X, y)
        return self

    def predict_proba(self, texts):
        texts = self._clean(texts)
        mats = [v.transform(texts) for v in self._vecs]
        if self.use_style:
            mats.append(csr_matrix(self._scaler.transform(stylometric_matrix(texts))))
        X = hstack(mats).tocsr()
        if hasattr(self._model, "predict_proba"):
            p = self._model.predict_proba(X)
        else:
            p = _softmax(np.atleast_2d(self._model.decision_function(X)))
        classes = self._model.classes_
        full = np.zeros((len(texts), len(MODELS)))
        full[:, classes] = p
        return full


class TfidfEnsemble:
    """Averaged probabilities from a few complementary linear members."""

    def __init__(self, members: list[Member] | None = None):
        # LinearSVC members were dropped: a style-augmented SVC needed 151 s/fold
        # (liblinear, 18 one-vs-rest fits over 1.5M features) for +0.004 CV, which
        # is not worth the runtime budget on CPU-only Kaggle hardware.
        self.members = members or [
            Member(classifier="lr", C=4.0, weight=1.0),
            Member(classifier="lr", C=1.0, use_style=True, weight=0.8),
            Member(classifier="lr", C=4.0, mask_numbers=True, weight=0.4),
        ]

    def fit(self, texts, y):
        for m in self.members:
            m.fit(texts, y)
        return self

    def predict_proba(self, texts) -> np.ndarray:
        wsum = sum(m.weight for m in self.members)
        out = np.zeros((len(texts), len(MODELS)))
        for m in self.members:
            out += m.weight * m.predict_proba(texts)
        return out / wsum
