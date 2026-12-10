# %% [markdown]
# # Name That LLM — 18-way authorship attribution
#
# **Task.** Classify a short passage (40–250 words) by which of 18 frontier models wrote it.
# Metric: **balanced accuracy** (mean per-class recall), so every model counts equally.
#
# **The one thing that matters:** test passages answer prompts that never appear in
# `train.csv`. Any validation split must therefore group by `prompt_id`, otherwise the
# score is inflated by prompt/topic memorisation. Everything below uses `GroupKFold`
# on `prompt_id`.
#
# **Approach**
# 1. A small pretrained encoder (`distilroberta-base`) fine-tuned to 18 classes on
#    prompt-grouped folds → OOF probabilities.
# 2. A TF-IDF (word 1–2 + char_wb 2–5) linear ensemble as a complementary,
#    topic-sensitive view plus hand-built stylometry.
# 3. Greedy OOF blend of both, then 5-fold × TTA inference on the hidden test set.
#
# **Offline notes.** No internet is used at run time. Attach a Kaggle *model*
# (`distilroberta-base`, or any encoder such as `microsoft/deberta-v3-small`) to the
# notebook; the code auto-discovers it under `/kaggle/input`. If no encoder is
# attached the notebook still produces a valid submission from TF-IDF alone.

# %%
import json
import math
import os
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix, hstack

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]
LAB2IDX = {m: i for i, m in enumerate(LABELS)}

CFG = dict(
    backbone="distilroberta-base",
    epochs=10,          # 4 epochs is undertrained (fold-1 0.278 vs 0.374 at 10)
    folds=5,
    max_len=320,
    batch_size=8,
    grad_accum=2,
    lr=3e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    label_smoothing=0.05,
    n_seeds=1,
    tta=True,
    use_transformer=True,   # automatically disabled if no encoder is found
    tfidf_weight_floor=0.25,
)
# Test hooks only (unset on Kaggle): let a local dry run use fewer epochs/folds.
CFG["epochs"] = int(os.environ.get("NTL_EPOCHS", CFG["epochs"]))
CFG["folds"] = int(os.environ.get("NTL_FOLDS", CFG["folds"]))
print(json.dumps(CFG, indent=2))


# %% [markdown]
# ## 1. Locate inputs
# The competition mounts `test.csv` (3 example rows interactively, ~4000 when scored)
# and `train.csv` (2699 labelled passages, 150 prompts). Encoder weights, if attached,
# live in a separate read-only dataset.

# %%
# NTL_KAGGLE_INPUT exists only so the notebook can be dry-run outside Kaggle.
KAGGLE_INPUT = Path(os.environ.get("NTL_KAGGLE_INPUT", "/kaggle/input"))


def find_file(name: str, extra_roots=()) -> Path | None:
    roots = [
        KAGGLE_INPUT / "competitions/name-that-llm",
        KAGGLE_INPUT / "name-that-llm",
        *[Path(r) for r in extra_roots],
        Path.cwd(),
    ]
    for root in roots:
        p = root / name
        if p.exists():
            return p
    for p in KAGGLE_INPUT.rglob(name):
        return p
    return None


TEST_PATH = find_file("test.csv")
TRAIN_PATH = find_file("train.csv")
assert TEST_PATH is not None, "test.csv not found"
print("test:", TEST_PATH, "| train:", TRAIN_PATH)

test = pd.read_csv(TEST_PATH)
train = pd.read_csv(TRAIN_PATH)
print(train.shape, test.shape)


# %%
def find_encoder_dir(preferred: str) -> Path | None:
    """Return a local directory holding config.json + weights for the encoder."""
    if not KAGGLE_INPUT.exists():
        return None
    candidates = []
    for cfg_path in KAGGLE_INPUT.rglob("config.json"):
        d = cfg_path.parent
        if not any((d / f).exists() for f in ("model.safetensors", "pytorch_model.bin")):
            continue
        name = (d.name + str(d.parent)).lower()
        score = 0
        for token in re.split(r"[-_/]", preferred.lower()):
            if token and token in name:
                score += 2
        if "deberta" in preferred.lower() and "deberta" in name:
            score += 3
        candidates.append((score, str(d)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    print("encoder candidates:", candidates[:5])
    return Path(candidates[0][1])


ENCODER_DIR = find_encoder_dir(CFG["backbone"])
CFG["use_transformer"] = ENCODER_DIR is not None
print("using encoder:", ENCODER_DIR if ENCODER_DIR else "NONE (TF-IDF only fallback)")


# %% [markdown]
# ## 2. Text utilities and stylometry
# Features must describe *how* a passage is written, not what it is about — the test
# prompts are new, so topical n-grams generalise poorly on their own.

# %%
_WS = re.compile(r"[ \t\u00a0]+")


def normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
_SENT = re.compile(r"[.!?]+[\s\"'”’)]*")

FUNCTION_WORDS = """the a an and or but if because so that which of to in on at by for with from as
into it its this these those we you they i he she is are was were be been being has have had do does
did not no never more most very just can could may might must should would will shall""".split()

HEDGES = """perhaps maybe arguably likely seems appears somewhat rather quite often sometimes generally
typically essentially remarkably surprisingly curiously indeed ultimately fundamentally precisely
exactly truly simply merely clearly certainly undoubtedly however therefore moreover furthermore
consequently nevertheless meanwhile instead yet still already almost nearly literally profoundly
quietly deeply fascinating remarkable""".split()

PATTERNS = {
    "not_x_but_y": r"\bnot\s+\w+[^.]{0,40}\bbut\b",
    "not_just": r"\bis\s+not\s+(just|merely|simply)\b",
    "imagine": r"\bimagine\b",
    "picture": r"\bpicture\b",
    "consider": r"\bconsider\b",
    "in_other_words": r"\bin\s+other\s+words\b",
    "for_example": r"\bfor\s+(example|instance)\b",
    "at_core": r"\bat\s+(its|their|the)\s+(core|heart|root)\b",
    "we_should": r"\bwe\s+(must|should|need)\b",
    "you_can": r"\byou\s+(can|could|might|will|would|may)\b",
    "let_us": r"\blet\s+us\b|\blet's\b",
    "question": r"\?",
    "exclaim": r"!",
    "em_dash": r"—",
    "semicolon": r";",
    "colon": r":",
    "paren": r"\(",
    "quote": r"[\"“”]",
    "ellipsis": r"\.\.\.|…",
    "bullet": r"(?m)^\s*[-*•]\s",
    "header": r"(?m)^#{1,6}\s",
    "bold": r"\*\*",
    "backtick": r"`",
    "math": r"\$|\^|\bO\(n",
    "thus_hence": r"\b(thus|hence|thereby|whereby)\b",
    "not_only_but_also": r"\bnot\s+only\b[^.]{0,60}\bbut\s+also\b",
    "the_very": r"\bthe\s+very\b",
    "kind_of": r"\ba\s+(kind|sort)\s+of\b",
    "dash_number": r"\b(one|two|three|four|five|first|second)\b",
    "abstract_noun": r"\b(emergence|entropy|complexity|abstraction|resonance)\b",
}
PAT_C = {k: re.compile(v, re.I) for k, v in PATTERNS.items()}


def style_vector(text: str) -> np.ndarray:
    t = normalize(text)
    toks = _WORD.findall(t)
    low = [w.lower() for w in toks]
    n_w, n_c = len(low), max(len(t), 1)
    sents = [s for s in _SENT.split(t) if s.strip()] or [t]
    sl = np.array([len(_WORD.findall(s)) for s in sents], dtype=float)
    wl = np.array([len(w) for w in toks] or [0], dtype=float)
    nw = max(n_w, 1)
    paras = [p for p in re.split(r"\n\s*\n", t) if p.strip()]

    def rate(a, b=1.0):
        return float(a) / max(float(b), 1e-9)

    v = [
        len(t) / 1000.0, n_w / 100.0, len(sents), len(paras),
        sl.mean(), sl.std(), sl.max(), wl.mean(), wl.std(),
        rate(sl.std(), abs(sl.mean())), rate(len(set(low)), nw),
        rate(sum(w in FUNCTION_WORDS for w in low), nw),
        rate(sum(w in HEDGES for w in low), nw),
        rate(sum(w.endswith(("n't", "'s", "'re", "'ve", "'ll", "'d", "'m")) for w in low), nw),
        rate(t.count(","), len(sents)),
        rate(sum(ch in ",.;:!?()[]\"'—–" for ch in t), nw),
        rate(sum(ch.isdigit() for ch in t), n_c),
        rate(sum(ch.isupper() for ch in t), n_c),
        rate(t.count("\n"), n_c),
        rate(sum(len(w) <= 3 for w in toks), nw),
        rate(sum(len(w) >= 8 for w in toks), nw),
        rate(sum(s[:1].isupper() for s in sents), len(sents)),
        float(t.rstrip().endswith((".", "!", "?", "\"", "”"))),
        float(len(paras) <= 1),
        float("\n" in t),
    ]
    v += [rate(low.count(w), nw) for w in FUNCTION_WORDS[:40]]
    v += [float(bool(PAT_C[k].search(t))) for k in PATTERNS]
    return np.asarray(v, dtype=np.float64)


def style_matrix(texts) -> np.ndarray:
    return np.vstack([style_vector(t) for t in texts])


# %% [markdown]
# ## 3. TF-IDF ensemble
# Word n-grams capture lexical tics; `char_wb` n-grams capture punctuation and
# spacing habits and are robust to morphology. One member masks digits so numeric
# topic artefacts cannot become shortcut features.

# %%
class LinearMember:
    def __init__(self, C=4.0, use_style=False, mask_numbers=False, wmin_df=2, cmin_df=3):
        self.C, self.use_style, self.mask_numbers = C, use_style, mask_numbers
        self.wmin_df, self.cmin_df = wmin_df, cmin_df

    def _clean(self, texts):
        out = [normalize(t) for t in texts]
        if self.mask_numbers:
            out = [re.sub(r"\d+", "0", t) for t in out]
        return out

    def fit(self, texts, y):
        texts = self._clean(texts)
        self.wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=self.wmin_df,
                                  sublinear_tf=True, token_pattern=r"[A-Za-z][A-Za-z'’-]+")
        self.cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=self.cmin_df,
                                  sublinear_tf=True)
        mats = [self.wv.fit_transform(texts), self.cv.fit_transform(texts)]
        if self.use_style:
            s = style_matrix(texts)
            self.scaler = StandardScaler().fit(s)
            mats.append(csr_matrix(self.scaler.transform(s)))
        X = hstack(mats).tocsr()
        self.model = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
        self.model.fit(X, y)
        return self

    def predict_proba(self, texts):
        texts = self._clean(texts)
        mats = [self.wv.transform(texts), self.cv.transform(texts)]
        if self.use_style:
            mats.append(csr_matrix(self.scaler.transform(style_matrix(texts))))
        p = self.model.predict_proba(hstack(mats).tocsr())
        full = np.zeros((len(texts), len(LABELS)))
        full[:, self.model.classes_] = p
        return full


class TfidfEnsemble:
    def __init__(self):
        self.members = [
            (LinearMember(C=4.0), 1.0),
            (LinearMember(C=1.0, use_style=True), 0.8),
            (LinearMember(C=4.0, mask_numbers=True), 0.4),
        ]

    def fit(self, texts, y):
        for m, _ in self.members:
            m.fit(texts, y)
        return self

    def predict_proba(self, texts):
        wsum = sum(w for _, w in self.members)
        out = np.zeros((len(texts), len(LABELS)))
        for m, w in self.members:
            out += w * m.predict_proba(texts)
        return out / wsum


# %%
t0 = time.time()
y = train["model"].map(LAB2IDX).to_numpy()
texts = train["text"].map(normalize).to_numpy()
groups = train["prompt_id"].to_numpy()

tfidf_oof = np.zeros((len(train), len(LABELS)))
for fold, (tr, va) in enumerate(GroupKFold(n_splits=CFG["folds"]).split(texts, y, groups)):
    ens = TfidfEnsemble().fit(texts[tr], y[tr])
    tfidf_oof[va] = ens.predict_proba(texts[va])
    print(f"tfidf fold {fold + 1}: {balanced_accuracy_score(y[va], tfidf_oof[va].argmax(1)):.4f}")

TFIDF_CV = balanced_accuracy_score(y, tfidf_oof.argmax(1))
print(f"TF-IDF OOF balanced accuracy = {TFIDF_CV:.4f}  ({time.time() - t0:.0f}s)")


# %% [markdown]
# ## 4. Fine-tune the encoder
# Grouped 5-fold, best epoch per fold selected on validation balanced accuracy.
# Checkpoints are kept for test inference (fold ensembling).

# %%
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DS(Dataset):
    def __init__(self, enc, labels):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(int(self.labels[i]), dtype=torch.long)
        return item


TOKENIZER = None
if CFG["use_transformer"]:
    TOKENIZER = AutoTokenizer.from_pretrained(str(ENCODER_DIR))


def encode(texts_):
    return TOKENIZER(list(texts_), truncation=True, max_length=CFG["max_len"],
                     padding="max_length")


@torch.no_grad()
def infer(model, enc, batch_size=None):
    model.eval()
    n = len(enc["input_ids"])
    bs = batch_size or CFG["batch_size"] * 4
    out = np.zeros((n, len(LABELS)))
    for s in range(0, n, bs):
        batch = {k: torch.tensor(v[s:s + bs]).to(DEVICE) for k, v in enc.items()}
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            logits = model(**batch).logits.float().cpu().numpy()
        e = np.exp(logits - logits.max(1, keepdims=True))
        out[s:s + bs] = e / e.sum(1, keepdims=True)
    return out


def train_one_fold(tr_idx, va_idx, fold, seed):
    seed_all(seed)
    enc_tr = encode(texts[tr_idx])
    enc_va = encode(texts[va_idx])
    # Kaggle/Linux forks, so workers keep the GPU fed. On Windows (local dry run)
    # spawn needs an __main__ guard that a notebook script does not have.
    tr_loader = DataLoader(DS(enc_tr, y[tr_idx]), batch_size=CFG["batch_size"],
                           shuffle=True, num_workers=2 if os.name == "posix" else 0)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(ENCODER_DIR), num_labels=len(LABELS), ignore_mismatched_sizes=True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                            weight_decay=CFG["weight_decay"])
    steps = math.ceil(len(tr_loader) / CFG["grad_accum"]) * CFG["epochs"]
    sched = get_linear_schedule_with_warmup(
        opt, int(steps * CFG["warmup_ratio"]), steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])

    best = (-1.0, None)
    for epoch in range(CFG["epochs"]):
        model.train()
        opt.zero_grad(set_to_none=True)
        running = 0.0
        for i, batch in enumerate(tr_loader):
            labels = batch.pop("labels").to(DEVICE)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = loss_fn(model(**batch).logits, labels) / CFG["grad_accum"]
            scaler.scale(loss).backward()
            running += loss.item() * CFG["grad_accum"]
            if (i + 1) % CFG["grad_accum"] == 0 or i + 1 == len(tr_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
        prob = infer(model, enc_va)
        ba = balanced_accuracy_score(y[va_idx], prob.argmax(1))
        print(f"  fold {fold} seed {seed} epoch {epoch + 1}: loss={running / len(tr_loader):.4f} "
              f"val_bal_acc={ba:.4f}", flush=True)
        if ba > best[0]:
            best = (ba, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[1])
    ckpt = Path(f"/kaggle/working/ckpt_f{fold}_s{seed}")
    model.save_pretrained(ckpt)
    return best[0], ckpt


# %%
transformer_oof = np.zeros((len(train), len(LABELS)))
FOLD_CKPTS = []
if CFG["use_transformer"]:
    seed_offsets = [0, 100, 200, 300]
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=CFG["folds"]).split(texts, y, groups)):
        fold_probs = []
        for s in range(CFG["n_seeds"]):
            seed = SEED + seed_offsets[s]
            print(f"fold {fold + 1}/{CFG['folds']} seed {seed}")
            ba, ckpt = train_one_fold(tr, va, fold, seed)
            FOLD_CKPTS.append(ckpt)
            best_model = AutoModelForSequenceClassification.from_pretrained(str(ckpt)).to(DEVICE)
            fold_probs.append(infer(best_model, encode(texts[va])))
        transformer_oof[va] = np.mean(fold_probs, axis=0)
        print(f"fold {fold + 1} bal_acc={balanced_accuracy_score(y[va], transformer_oof[va].argmax(1)):.4f}")
    TRANSFORMER_CV = balanced_accuracy_score(y, transformer_oof.argmax(1))
    print(f"\nTransformer OOF balanced accuracy = {TRANSFORMER_CV:.4f}")
else:
    TRANSFORMER_CV = 0.0


# %% [markdown]
# ## 5. Blend, predict the hidden test set, write `submission.parquet`
# The blend weight is tuned on OOF balanced accuracy, never on the public LB.
# Test inference averages all fold×seed checkpoints and, optionally, a second view
# of each passage (a tail crop) to reduce truncation sensitivity.

# %%
def best_blend_weight(oof_a, oof_b, y_true, grid=np.linspace(0.0, 1.0, 21)):
    best = (-1, 0.0)
    for w in grid:
        s = balanced_accuracy_score(y_true, (w * oof_a + (1 - w) * oof_b).argmax(1))
        if s > best[0]:
            best = (s, float(w))
    return best[1], best[0]


if CFG["use_transformer"] and TRANSFORMER_CV > 0:
    w_t, blend_cv = best_blend_weight(transformer_oof, tfidf_oof, y)
    print(f"blend: transformer={w_t:.2f} tfidf={1 - w_t:.2f} OOF bal_acc={blend_cv:.4f}")
    if blend_cv < max(TRANSFORMER_CV, TFIDF_CV):
        print("blend did not help; falling back to the better single view")
        w_t = 1.0 if TRANSFORMER_CV >= TFIDF_CV else 0.0
        blend_cv = max(TRANSFORMER_CV, TFIDF_CV)
else:
    w_t, blend_cv = 0.0, TFIDF_CV
print(f"chosen OOF balanced accuracy = {blend_cv:.4f}")

test_texts = test["text"].map(normalize).tolist()
tfidf_full = TfidfEnsemble().fit(texts, y)
test_tfidf = tfidf_full.predict_proba(test_texts)

if w_t > 0:
    views = [test_texts]
    if CFG["tta"]:
        views.append([t[len(t) // 4:] for t in test_texts])
    trans = np.zeros((len(test_texts), len(LABELS)))
    for ckpt in FOLD_CKPTS:
        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt)).to(DEVICE)
        for view in views:
            trans += infer(model, encode(view))
    trans /= (len(FOLD_CKPTS) * len(views))
    probs = w_t * trans + (1 - w_t) * test_tfidf
else:
    probs = test_tfidf

pred = np.array(LABELS)[probs.argmax(1)]
submission = pd.DataFrame({"id": test["id"].values, "model": pred})

# validation ---------------------------------------------------------------
assert list(submission.columns) == ["id", "model"]
assert len(submission) == len(test)
assert submission["id"].is_unique
assert submission["model"].isin(LABELS).all()
assert submission["model"].notna().all()
submission.to_parquet("submission.parquet", index=False)
print(submission.head())
print("wrote submission.parquet", submission.shape)
print("predicted class distribution:")
print(submission["model"].value_counts().head(18))
