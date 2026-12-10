# Model card — Name That LLM attribution ensemble

## Overview

| Field | Value |
|---|---|
| Task | 18-way single-label text classification (authorship attribution) |
| Input | One self-contained passage, 36–274 words (median 101) |
| Output | One of 18 model names, e.g. `claude-opus-5` |
| Metric | Balanced accuracy (mean per-class recall) |
| Final system | Weighted probability blend of a fine-tuned `distilroberta-base` and a TF-IDF + stylometry linear ensemble |
| Artifacts | `artifacts/transformer*/…/seed42_fold*/`, `artifacts/blend.json` |
| Author | Project scaffold for Kaggle "Name That LLM" (2026) |

## Architecture

**Member A — encoder classifier.** `distilroberta-base` (6 layers, 768 hidden, ~82 M
parameters) with a fresh 18-way classification head. Input truncated/padded to 320
subword tokens, which covers >95% of passages in full. Trained with AdamW
(lr 3e-5, weight decay 0.01), linear warmup 10% then decay, label smoothing 0.05,
gradient clipping 1.0, mixed precision, effective batch 16 (8 × 2 accumulation),
10 epochs with best-epoch selection on validation balanced accuracy.
Five prompt-grouped folds are kept and averaged at inference, with a second
inference view (tail crop at 25% of the passage) as cheap test-time augmentation.

**Member B — linear TF-IDF ensemble.** Three logistic-regression members over
word (1–2)-gram TF-IDF, `char_wb` (2–5)-gram TF-IDF, and optionally 176 hand-built
stylometric features (sentence-length rhythm, punctuation rates, function-word
rates, formatting/markdown, rhetorical constructions, lexical richness), with
`class_weight="balanced"`, `sublinear_tf=True`. One member masks digits so numeric
topic artefacts cannot become shortcuts.

**Blend.** Weights chosen by greedy forward selection on out-of-fold probabilities
(`src/ntl/blend.py`), maximising balanced accuracy. The deploy weight is
`w_transformer = 0.43` on the transformer and `0.57` on the TF-IDF ensemble; the
same value is written to `artifacts/blend.json` (`deploy`) so `predict.py` and the
notebook reproduce the mix. The blend never consults the leaderboard.

## Training data

`train.csv`: 2,699 passages, 150 prompts, 18 models (149–150 passages per model).
Prompts span philosophy, physics, mathematics, biology, computer science and
creative prose. Licence: CC BY-SA 4.0, provided by the competition host.

## Validation

5-fold `GroupKFold` on `prompt_id`. This mirrors the hidden test condition (new
prompts, unseen topics) and is the only validation scheme used for reported
numbers or hyper-parameter choices.

| System | Balanced accuracy |
|---|---|
| Random | 0.056 |
| TF-IDF word only | 0.274 |
| TF-IDF word + char | 0.312 |
| TF-IDF + stylometry (LinearSVC) | 0.316 |
| TF-IDF ensemble (3 members) | 0.3149 |
| Transformer, 4 epochs (fold 1) | 0.278 |
| Transformer, 10 epochs (5 folds, OOF) | 0.3567 |
| DeBERTa-v3-small, 10 epochs (fold 1 only, stopped) | 0.2926 |
| **Final transformer + TF-IDF blend (w=0.43)** | **0.3930** |
| Full OOF-greedy blend, 16 members (reference) | 0.4016 |
| Full blend, nested grouped check | 0.3941 |
| Notebook end-to-end run (10 epochs, 5 folds, its own OOF weight search) | 0.3919 |

Sibling-family specialists and a logistic stacker were implemented and measured
(`specialists.py`, `stack.py`) and did not improve the grouped score, so they are not
part of the shipped system. DeBERTa-v3-small is supported by the code but needs a
longer schedule than the runtime budget allowed.

## Intended use

* Auditing synthetic datasets: inferring which model generated a passage.
* Benchmark-contamination analysis and model-provenance research.
* Educational reproduction of a Kaggle code competition.

## Limitations

* **Prompt shift.** Trained on 150 prompts; accuracy on a genuinely new prompt
  distribution is what CV estimates, but a shift in genre/length will degrade it.
* **Family confusion.** Errors concentrate within provider families
  (`gemini-3.x-flash` variants, `gpt-5.6-*` variants). Treat fine-grained
  sibling predictions as low confidence.
* **Short passages.** Below ~50 words the signal is weak; expect large accuracy loss.
* **Non-native text.** The model attributes to the *18 candidate models only*; it
  was not trained to detect human text or unknown models, and will force a label.
* **Post-training drift.** These are 2026 frontier models; providers change decoding
  defaults, so a model's "fingerprint" is not permanent.
* **English only**, mostly US spelling and typography.

## Ethical considerations

Model attribution is not proof of authorship: paraphrase, translation, fine-tuning or
prompting style can mimic another model, and providers sometimes serve the same
base model behind several endpoints. Do not use this classifier as the sole basis
for accusations, content moderation, plagiarism findings or academic-misconduct
decisions. Report confidence and known confusions alongside any label.

## Inference cost

* Transformer inference: 5 checkpoints × 2 views × 4,000 passages at 320 tokens,
  ≈ 25 min on a T4; ≈ 6 min on an RTX 3050 Laptop.
* TF-IDF ensemble: < 1 min CPU.
* Training: ~10 min/fold (10 epochs) on a 4 GB RTX 3050; comfortable inside the
  competition's 9 h limit even with 2 seeds.
