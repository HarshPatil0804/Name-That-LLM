# Name That LLM — technical write-up

*18-way authorship attribution for frontier language models.*

## TL;DR

A small fine-tuned encoder (`distilroberta-base`, 10 epochs on prompt-grouped folds)
plus a TF-IDF + stylometry linear ensemble, blended on out-of-fold probabilities.
Balanced accuracy on 5-fold prompt-grouped CV: **0.315 for the TF-IDF ensemble, 0.357
for the encoder, 0.393 for the two-member blend we deploy** (0.402 if all 16 OOF
members are mixed, but 0.394 once that weight search is refitted inside the folds),
well above the 0.056 random baseline.
Errors concentrate inside provider families; cross-lab attribution is the easy part.

## 1. Problem

Given one self-contained passage (40–250 words) decide which of 18 models wrote it:
five OpenAI, four Gemini, five Claude, one Qwen, two ZAI (GLM) and one Kimi.
Scored by balanced accuracy, which weights each of the 18 classes equally even
though the public and private splits have different model mixes.

The task is not "AI vs human": every candidate is machine text, and several
candidates are siblings of the same family trained on similar data. The signal is
therefore **stylistic residue** — punctuation habits, sentence rhythm, hedging,
formatting, characteristic constructions — not topical keywords.

## 2. Data

| Property | Value |
|---|---|
| Train passages | 2,699 |
| Prompts | 150 (≈18 passages each, one per model) |
| Test | 3 example rows interactively, ~4,000 hidden |
| Passage length | 36–274 words, mean 115, median 101 |
| Duplicate texts | 0 |
| Class sizes | 149–150 |

Every prompt was answered by all 18 models, so the corpus is a fully crossed design.
That matters for validation (below). Test passages come from prompts absent from
`train.csv`, announced explicitly in the competition description.

## 3. Validation design

A random split would put different answers *to the same prompt* in train and
validation. Since prompt identity carries no label information (all 18 models answer
each prompt) but dominates the feature space, such splits do not measure what the
leaderboard measures. Every number here is `GroupKFold(5)` on `prompt_id`, so each
fold validates on ~30 entirely unseen prompts.

The harness (`src/ntl/baseline_cv.py`) is shared by every experiment: identical
folds, identical metric, and OOF probability matrices are persisted so models can be
compared and blended later.

## 4. Baseline: lexical n-grams

TF-IDF + multinomial logistic regression, `class_weight="balanced"`:

| Features | Balanced accuracy |
|---|---|
| word 1–2 gram, `min_df=2`, sublinear | 0.274 |
| word + `char_wb` 2–5 gram | 0.312 |
| same, `C=1` | 0.312 |
| LinearSVC instead of LR | 0.303 |
| digits masked (anti-topic-hygiene check) | 0.312 |
| no class weights | 0.312 |

Character n-grams are worth ~4 points over words alone: they encode punctuation and
spacing, which are exactly the habits that transfer across prompts. Classic
topic-agnostic evaluation hygiene (masking digits) leaves the score unchanged, which
suggests the lexical signal is genuinely stylistic rather than numerical-topic recall.

## 5. Stylometry

`src/ntl/features.py` builds 176 hand-crafted features per passage:

* length and structure (chars, words, sentences, paragraphs, sentence-length
  mean/std/cv, words per sentence, markdown headers / bullets / bold)
* punctuation rates (commas per sentence, dash and semicolon use, parentheses,
  quotes, ellipses, colons)
* casing and digits; lexical richness (type/token ratio, hapax rate, word-length
  distribution, skew, burstiness)
* function-word rates (63 words) and hedge/adverb rates
* 36 rhetorical constructions (`not X but Y`, `imagine`, `at its core`, `let us`,
  `not only … but also`, em-dash, question marks, …)

On their own these 176 numbers reach **0.272** balanced accuracy — nearly the level
of word n-grams — which confirms that much of the achievable signal is pure style.
Appended to TF-IDF features they give the best single linear model at **0.316**.

## 6. Encoder fine-tuning

`distilroberta-base` with a fresh 18-way head, max length 320 subword tokens
(~95% of passages untruncated), AdamW lr 3e-5, weight decay 0.01, linear warmup
10%, label smoothing 0.05, grad clipping 1.0, mixed precision, effective batch 16,
best epoch chosen on validation balanced accuracy, 5 grouped folds kept for
inference, plus a tail-crop view at test time.

Epoch budget matters more than anything else at this scale:

| Run | Fold-1 balanced accuracy |
|---|---|
| 4 epochs, lr 2e-5 | 0.278 (still improving) |
| 10 epochs, lr 3e-5 | **0.3567** (5-fold OOF; 0.374 on fold 1) |

Four epochs is simply undertrained: validation loss was still falling and the
family confusions were unresolved. Ten epochs with best-epoch selection is the
sweet spot; beyond that validation balanced accuracy oscillates and the best
checkpoint is reached earlier anyway.

## 7. Blending

`src/ntl/blend.py` discovers every OOF matrix in `artifacts/` (each with the same
grouped folds), then hill-climbs an integer-weighted average of probabilities,
maximising balanced accuracy. The greedy blend of all 16 members reaches **0.4016**
(from 0.3567 for the best single model), but those weights are chosen on the same OOF
rows they are scored on. Refitting the search inside the grouped folds (`blend_eval.py`)
gives 0.3908 for greedy and 0.3941 for continuous coordinate search. The deployable
two-member pair (transformer 0.43 + TF-IDF ensemble 0.57) scores **0.3930** with a
single fitted parameter, so it is both simpler and no worse than the full blend.
The encoder contributes the largest single share; TF-IDF adds a few points because it
sees a different facet (lexical and typographic n-grams vs contextual embeddings).

Blend weights are never tuned on the leaderboard. The notebook repeats this search
inside the commit, so the weights match whatever checkpoints it produced.

## 8. Error analysis

From the linear blend OOF matrix:

| Confusion | Count |
|---|---|
| `gemini-3.8-flash` → `gemini-3.7-flash` | 50 |
| `gpt-5.6-sol` → `gpt-5.6-luna` | 41 |
| `gemini-3.7-flash` → `gemini-3.8-flash` | 40 |
| `gpt-5.6-terra` → `gpt-5.6-luna` | 36 |
| `gemini-3.6-flash` → `gemini-3.7-flash` | 35 |
| `glm-5.3-flash` → `glm-5.3` | 31 |
| `gemini-3.6-flash` → `gemini-3.1-pro-preview` | 30 |
| `glm-5.3` → `glm-5.3-flash` | 29 |

Weakest classes: `gpt-5.6-sol` (0.15 recall), `glm-5.3` (0.17), `glm-5.3-flash`
(0.17), `claude-fable-5` (0.19).

Two conclusions:

1. **Provider-level attribution is nearly solved; sibling attribution is not.** The
   Gemini Flash line is a continuum of near-identical styles, and the GPT-5.6
   variants overlap heavily. If the competition scored provider accuracy we would be
   far above 0.9.
2. **The theoretical headroom is inside families, but the obvious fix does not work.**
   We trained a small-group TF-IDF model per family and let it re-decide only the rows
   the blend put inside that family (`src/ntl/specialists.py`). In-family balanced
   accuracy was 0.33 (Gemini Flash), 0.33 (GPT-5.6), 0.50 (GLM) and 0.20 (Claude), and
the best routing weight was 0: no gain. The sibling problem is not easier than the
   flat problem; the families are genuinely overlapping styles.

## 9. Negative results and dead ends

* **More linear features do not help.** Bigger `char_wb` ranges, word 1–3 grams and
  lower `min_df` all overfit prompt vocabulary; CV moved by <0.005 or down.
* **Style features inside logistic regression hurt** (0.289) while inside LinearSVC
  they helped (0.316). The dense block needs the max-margin loss; standardise it and
  give LR enough `C` and it starts fitting prompt-specific noise.
* **Random (non-grouped) splits are not a shortcut to better estimates**: as noted in
  §3, prompt identity is uninformative for the label, so such splits do not model the
  leaderboard and should not be used for model selection.
* **Sibling specialists do not help.** See §8 — the in-family problem is as hard as
  the 18-way one, and re-routing changed the grouped score by 0.0000.
* **Stacking does not work at this data size.** A logistic regression on the 13–16 OOF
  probability matrices (234+ features) reached 0.056 at `C=0.3`: 2,699 rows across 5
grouped folds cannot fit that many correlated weights.
* **DeBERTa-v3-small is undertrained at this budget.** Its tokenizer needs `protobuf`
  and `sentencepiece` (without them transformers 5.x mis-parses `spm.model` as a
  tiktoken file), and at 10 epochs / lr 3e-5 fold 1 reached only 0.2926 versus 0.3741
  for distilroberta. The curve was still rising, so it needs a schedule we could not
  afford here.
* **Length alone is not enough.** Passages are length-randomised by design, so any
  length heuristic buys very little.

## 10. Kaggle deployment

The notebook is the deliverable. It:

* discovers the competition files and an attached encoder model under `/kaggle/input`
  (no internet at run time), and falls back to TF-IDF with a warning if no model is
  attached;
* re-runs the grouped CV, fine-tunes 5 folds, blends on OOF, then predicts the hidden
  test set with fold × TTA averaging;
* validates `submission.parquet` (columns, uniqueness, nulls, label whitelist) before
  writing it.

Measured cost on a 4 GB RTX 3050 Laptop for the complete notebook, encoder attached:
**47 min total** — 11 min TF-IDF CV, 5 × 10-epoch folds, then fold × TTA inference.
It reproduced TF-IDF 0.3315, transformer OOF 0.3552 and a blend of 0.3919 with the
weight it picks on its own OOF grid (`w_transformer = 0.35`), and wrote a valid
`submission.parquet`. Folds: 0.3648, 0.3241, 0.3611, 0.3574, 0.3688. A Kaggle T4/P100
has more memory and throughput, so a 1–2 seed run lands far inside the 9 h limit.

## 11. Future work

1. **Sibling-pair specialists** (see §8), combined hierarchically with the provider
   posterior.
2. **Bigger encoders with a proper schedule**: `deberta-v3-base` fine-tuned for 20+
   epochs at a lower LR is the most promising single lever; the notebook takes the
   backbone as a config value, but the 9 h budget must cover 5 folds.
3. **Metric learning**: contrastive or triplet losses over (prompt, model) pairs
   should sharpen exactly the sibling boundaries that dominate the errors.
4. **Calibration**: per-class temperature scaling would make the confidence numbers
   usable for a "low-confidence" flag in auditing workflows.
5. **Multiple seeds / longer schedules** — cheap accuracy, already supported
   (`n_seeds`, `epochs`).

## 12. Reproduce

```bash
pip install -r requirements.txt
python -m src.ntl.baseline_cv --configs all          # linear table
python -m src.ntl.train_transformer --epochs 10 --lr 3e-5 --save-folds
python -m src.ntl.blend                              # weights + blended OOF score
python -m src.ntl.analyze                            # per-class recall, confusions
python -m src.ntl.predict && python -m src.ntl.validate_submission submissions/submission.parquet
python tools/build_notebook.py                       # regenerate the Kaggle notebook
```
