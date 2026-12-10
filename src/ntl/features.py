"""Text normalisation and hand-crafted stylometric features.

The competition asks for model *attribution* across unseen prompts, so features
must describe *how* a passage is written rather than *what* it is about. This
module supplies the "how": punctuation habits, sentence rhythm, function-word
rates, formatting, lexical richness and a handful of characteristic discourse
constructions.

Everything here is dependency-free (standard library + numpy) so the Kaggle
notebook does not need extra wheels.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

import numpy as np

# --------------------------------------------------------------- normalisation
_WS_RE = re.compile(r"[ \t\u00a0]+")
_NUM_RE = re.compile(r"\d+")


def normalize(text: str) -> str:
    """Light, lossless-ish cleanup.

    We deliberately keep punctuation and casing (they are signal) and only
    collapse whitespace / normalise unicode forms.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def mask_numbers(text: str) -> str:
    """Optional view of the text with digits masked (topic-leak reduction)."""
    return _NUM_RE.sub("0", text)


# ------------------------------------------------------------------ tokenising
_WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
_SENT_RE = re.compile(r"[.!?]+[\s\"'”’)]*")
_PARA_RE = re.compile(r"\n\s*\n")


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text) if p.strip()]
    return parts or ([text] if text.strip() else [])


# -------------------------------------------------------------------- lexicon
FUNCTION_WORDS = [
    "the", "a", "an", "and", "or", "but", "if", "because", "so", "that", "which",
    "of", "to", "in", "on", "at", "by", "for", "with", "from", "as", "into",
    "it", "its", "this", "these", "those", "we", "you", "they", "i", "he", "she",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
    "do", "does", "did", "not", "no", "never", "more", "most", "very", "just",
    "can", "could", "may", "might", "must", "should", "would", "will", "shall",
]

HEDGES = [
    "perhaps", "maybe", "arguably", "likely", "seems", "appears", "somewhat",
    "rather", "quite", "often", "sometimes", "generally", "typically",
    "essentially", "remarkably", "surprisingly", "curiously", "indeed",
    "ultimately", "fundamentally", "precisely", "exactly", "truly", "simply",
    "merely", "clearly", "certainly", "undoubtedly", "however", "therefore",
    "moreover", "furthermore", "consequently", "nevertheless", "meanwhile",
    "instead", "yet", "still", "already", "almost", "nearly", "literally",
    "profoundly", "quietly", "deeply", "remarkable", "fascinating",
]

CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'ll", "'d", "'m", "n't", "’"]

RHETORICAL_PATTERNS = {
    # name -> regex. These are stylistic tics more than topical content.
    "not_x_but_y": r"\bnot\s+\w+[^.]{0,40}\bbut\b",
    "its_not_just": r"\bis\s+not\s+(just|merely|simply)\b",
    "more_than_sum": r"\bmore\s+than\s+the\s+sum\b",
    "imagine": r"\bimagine\b",
    "think_of": r"\bthink\s+of\b",
    "picture": r"\bpicture\b",
    "consider": r"\bconsider\b",
    "in_other_words": r"\bin\s+other\s+words\b",
    "that_is": r"\bthat\s+is,|\bi\.e\.",
    "for_example": r"\bfor\s+(example|instance)\b",
    "in_short": r"\bin\s+short\b|\bin\s+essence\b",
    "at_its_core": r"\bat\s+(its|their|the)\s+(core|heart|root)\b",
    "we_must": r"\bwe\s+(must|should|need)\b",
    "you_can": r"\byou\s+(can|could|might|will|would|may)\b",
    "let_us": r"\blet\s+us\b|\blet's\b",
    "question": r"\?",
    "exclaim": r"!",
    "em_dash": r"—",
    "en_dash": r"–",
    "semicolon": r";",
    "colon": r":",
    "parenthesis": r"\(",
    "quotes": r"[\"“”]",
    "ellipsis": r"\.\.\.|…",
    "bullet": r"(?m)^\s*[-*•]\s",
    "numbered": r"(?m)^\s*\d+[.)]\s",
    "header": r"(?m)^#{1,6}\s",
    "bold": r"\*\*",
    "italic_marker": r"(?<!\*)\*(?!\*)",
    "backtick": r"`",
    "math": r"\$|\^|\\frac|\bO\(n",
    "camel_or_hyphen_word": r"\b[a-z]+-[a-z]+-[a-z]+\b",
    "thus_hence": r"\b(thus|hence|thereby|whereby)\b",
    "not_only_but_also": r"\bnot\s+only\b[^.]{0,60}\bbut\s+also\b",
    "the_very": r"\bthe\s+very\b",
    "a_kind_of": r"\ba\s+(kind|sort)\s+of\b",
}

_PATTERN_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in RHETORICAL_PATTERNS.items()}


def _rate(count: float, total: float) -> float:
    return float(count) / total if total else 0.0


# ------------------------------------------------------------------- features
FEATURE_NAMES: list[str] = []


def _register(names: Iterable[str]) -> None:
    FEATURE_NAMES.extend(names)


def _define_names() -> None:
    if FEATURE_NAMES:
        return
    names = [
        "n_chars", "n_words", "n_sents", "n_paras",
        "words_per_sent_mean", "words_per_sent_std", "words_per_sent_max",
        "chars_per_word_mean", "chars_per_word_std",
        "sent_len_cv", "unique_word_ratio", "unique_lemma_ratio",
        "stopword_rate", "hedge_rate", "contraction_rate",
        "commas_per_sent", "punct_per_word", "digits_rate", "upper_rate",
        "newline_rate", "short_word_rate", "long_word_rate", "hapax_rate",
        "starts_upper_rate", "ends_with_period", "single_para", "has_newline",
    ]
    names += [f"fw_{w}" for w in FUNCTION_WORDS]
    names += [f"pat_{k}" for k in RHETORICAL_PATTERNS]
    names += ["bigram_repeat_rate", "trigram_repeat_rate", "word_len_skew", "burstiness"]
    names += [
        "n_upper_words", "n_title_words", "n_allcaps_words",
        "comma_rate", "period_rate", "question_rate", "exclaim_rate",
        "colon_rate", "semicolon_rate", "dash_rate", "paren_rate",
        "quote_rate", "repeated_punct_rate",
        "sent_len_min", "sent_len_max", "sent_len_skew", "sent_len_kurt",
        "n_short_sents", "n_long_sents",
        "para_len_mean", "para_len_std", "sents_per_para_mean",
        "lexical_density", "ttr_first_half", "ttr_second_half",
        "avg_syllables", "digit_groups", "number_density",
        "upper_letter_ratio", "lower_letter_ratio", "punct_ratio", "space_ratio",
        "sent_initial_conj_rate", "sent_initial_hedge_rate", "passive_marker_rate",
        "first_person_rate", "second_person_rate", "third_person_rate",
        "modal_rate", "negation_rate", "comparison_rate",
        "list_marker_count", "code_marker_count", "bold_marker_count", "header_count",
        "avg_word_len_std_by_sent", "unique_punct_types",
    ]
    _register(names)


def stylometric_features(text: str) -> np.ndarray:
    """Dense stylometric vector for one passage (length-normalised rates)."""
    _define_names()
    raw = text
    text = normalize(text)
    toks = words(text)
    low = [t.lower() for t in toks]
    n_words = len(low)
    n_chars = len(text)
    sents = sentences(text)
    sent_lens = [len(words(s)) for s in sents] or [0]
    paras = [p for p in _PARA_RE.split(text) if p.strip()]

    safe_words = max(n_words, 1)
    wl = np.array([len(t) for t in toks], dtype=np.float64) if toks else np.zeros(1)
    sl = np.array(sent_lens, dtype=np.float64)

    counts: list[float] = [
        n_chars, n_words, len(sents), len(paras),
        float(sl.mean()), float(sl.std()), float(sl.max()),
        float(wl.mean()), float(wl.std()),
        _rate(float(sl.std()), float(abs(sl.mean()) + 1e-9)),
        _rate(len(set(low)), safe_words),
        _rate(len(set(t.rstrip("s") for t in low)), safe_words),
        _rate(sum(t in FUNCTION_WORDS for t in low), safe_words),
        _rate(sum(t in HEDGES for t in low), safe_words),
        _rate(sum(t.endswith(("n't", "'s", "'re", "'ve", "'ll", "'d", "'m")) for t in low), safe_words),
        _rate(text.count(","), max(len(sents), 1)),
        _rate(sum(ch in ",.;:!?()[]\"'—–" for ch in text), safe_words),
        _rate(sum(ch.isdigit() for ch in text), max(n_chars, 1)),
        _rate(sum(ch.isupper() for ch in text), max(n_chars, 1)),
        _rate(text.count("\n"), max(n_chars, 1)),
        _rate(sum(len(t) <= 3 for t in toks), safe_words),
        _rate(sum(len(t) >= 8 for t in toks), safe_words),
        _rate(sum(c == 1 for c in _counter(low).values()) if low else 0, safe_words),
        _rate(sum(s[:1].isupper() for s in sents), max(len(sents), 1)),
        float(text.rstrip().endswith((".", "!", "?", "\"", "”"))),
        float(len(paras) <= 1),
        float("\n" in text),
    ]
    counts += [_rate(low.count(w), safe_words) for w in FUNCTION_WORDS]
    counts += [float(bool(_PATTERN_COMPILED[k].search(raw))) for k in RHETORICAL_PATTERNS]

    bi = list(zip(low, low[1:]))
    tri = list(zip(low, low[1:], low[2:]))
    bi_c = _counter(bi)
    tri_c = _counter(tri)
    counts.append(_rate(sum(v - 1 for v in bi_c.values() if v > 1), max(len(bi), 1)))
    counts.append(_rate(sum(v - 1 for v in tri_c.values() if v > 1), max(len(tri), 1)))
    counts.append(float(((wl - wl.mean()) ** 3).mean() / (wl.std() ** 3 + 1e-9)) if n_words > 2 else 0.0)
    # burstiness: coefficient of variation of sentence lengths, corrected for length
    counts.append(float(sl.std() / (sl.mean() + 1e-9)) if len(sl) > 1 else 0.0)

    # --- extended stylometric features ---------------------------------------
    upper_words = sum(t[:1].isupper() and t[1:].islower() for t in toks if t)
    title_words = sum(t.istitle() for t in toks)
    allcaps = sum(t.isupper() and len(t) > 1 for t in toks)
    counts.append(float(upper_words))
    counts.append(float(title_words))
    counts.append(float(allcaps))
    for ch in (",", ".", "?", "!", ":", ";", "(", "\""):
        counts.append(_rate(text.count(ch), max(n_chars, 1)))
    # dash rate combines hyphen and em/en dash
    counts.append(_rate(text.count("-") + text.count("–") + text.count("—"), max(n_chars, 1)))
    counts.append(_rate(sum(1 for i in range(len(text)-1) if text[i] in ",.;:!?" and text[i+1] in ",.;:!?"), max(n_chars, 1)))
    # sentence length distribution
    counts.append(float(sl.min()) if len(sl) else 0.0)
    counts.append(float(sl.max()) if len(sl) else 0.0)
    if len(sl) > 2:
        m = sl.mean(); sd = sl.std() + 1e-9
        counts.append(float(((sl - m) ** 3).mean() / (sd ** 3)))
        counts.append(float(((sl - m) ** 4).mean() / (sd ** 4) - 3.0))
    else:
        counts.append(0.0); counts.append(0.0)
    counts.append(float(sum(1 for x in sl if x <= 5)))
    counts.append(float(sum(1 for x in sl if x >= 25)))
    # paragraphs
    para_lens = np.array([len(words(p)) for p in paras], dtype=float) if paras else np.zeros(1)
    counts.append(float(para_lens.mean()))
    counts.append(float(para_lens.std()))
    counts.append(float(len(sents) / max(len(paras), 1)))
    # lexical density: non-function words / words
    counts.append(_rate(sum(t.lower() not in FUNCTION_WORDS for t in toks), safe_words))
    half = max(n_words // 2, 1)
    first = low[:half]; second = low[half:]
    counts.append(_rate(len(set(first)), len(first)))
    counts.append(_rate(len(set(second)), len(second)))
    # avg syllables via vowel groups
    def syll(w):
        return max(1, len(re.findall(r"[aeiouyAEIOUY]+", w)))
    counts.append(float(np.mean([syll(w) for w in toks])) if toks else 0.0)
    # digit groups
    counts.append(float(len(re.findall(r"\d+", text))))
    counts.append(_rate(sum(ch.isdigit() for ch in text), max(n_chars, 1)))
    # char class ratios
    counts.append(_rate(sum(ch.isupper() for ch in text), max(n_chars, 1)))
    counts.append(_rate(sum(ch.islower() for ch in text), max(n_chars, 1)))
    counts.append(_rate(sum(ch in ",.;:!?()[]{}\"'—–-" for ch in text), max(n_chars, 1)))
    counts.append(_rate(text.count(" "), max(n_chars, 1)))
    # sentence-initial markers
    sent_first = [s.split()[:1] for s in sents]
    sent_first = [w[0].lower() if w else "" for w in sent_first]
    conj = {"and", "but", "or", "so", "yet", "because", "although", "while", "if", "when"}
    counts.append(_rate(sum(w in conj for w in sent_first), max(len(sents), 1)))
    counts.append(_rate(sum(w in HEDGES for w in sent_first), max(len(sents), 1)))
    # passive markers: was/were + verb-ed (rough)
    passive = len(re.findall(r"\b(was|were|been|being)\s+\w+ed\b", text, re.I))
    counts.append(_rate(passive, safe_words))
    # person rates
    counts.append(_rate(sum(t.lower() in {"i", "me", "my", "mine", "we", "us", "our", "ours"} for t in low), safe_words))
    counts.append(_rate(sum(t.lower() in {"you", "your", "yours"} for t in low), safe_words))
    counts.append(_rate(sum(t.lower() in {"he", "she", "it", "they", "him", "her", "them", "his", "hers", "its", "their"} for t in low), safe_words))
    # modals
    modals = {"can", "could", "may", "might", "must", "should", "would", "will", "shall"}
    counts.append(_rate(sum(t.lower() in modals for t in low), safe_words))
    negs = {"not", "no", "never", "none", "neither", "nor", "nothing", "nobody"}
    counts.append(_rate(sum(t.lower() in negs for t in low), safe_words))
    comps = {"more", "most", "less", "least", "better", "best", "worse", "worst"}
    counts.append(_rate(sum(t.lower() in comps for t in low), safe_words))
    # markdown/format markers
    counts.append(float(len(re.findall(r"(?m)^\s*[-*•]\s", text))))
    counts.append(float(len(re.findall(r"`", text))))
    counts.append(float(len(re.findall(r"\*\*", text))))
    counts.append(float(len(re.findall(r"(?m)^#{1,6}\s", text))))
    # per-sentence word length std mean
    per_sent_wl_std = [np.std([len(w) for w in words(s)]) if words(s) else 0.0 for s in sents]
    counts.append(float(np.mean(per_sent_wl_std)) if per_sent_wl_std else 0.0)
    counts.append(float(len(set(ch for ch in text if ch in ",.;:!?()[]{}\"'—–-"))))

    vec = np.asarray(counts, dtype=np.float64)
    assert vec.shape[0] == len(FEATURE_NAMES), (vec.shape, len(FEATURE_NAMES))
    return vec


def _counter(seq) -> dict:
    out: dict = {}
    for x in seq:
        out[x] = out.get(x, 0) + 1
    return out


def stylometric_matrix(texts: Iterable[str]) -> np.ndarray:
    return np.vstack([stylometric_features(t) for t in texts])
