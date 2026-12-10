# Name That LLM — 18-way authorship attribution

Identify which of **18 frontier language models** wrote a short passage (40–250 words).
Metric: **balanced accuracy** (mean per-class recall, so every model counts equally).
Competition: [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) — Kaggle code
competition, offline, ≤ 9 h run time, submissions via notebooks.

The hard part is **generalisation across prompts**: the hidden test passages answer prompts
that never appear in `train.csv`. Every validation number in this repo therefore comes from
`GroupKFold` on `prompt_id`; anything else overstates accuracy.

---

## Results (5-fold, grouped by prompt)

| Model | Balanced accuracy |
|---|---|
| Random guess (18 classes) | 0.056 |
| Word TF-IDF (1–2 gram) + logistic regression | 0.274 |
| Word + char-TF-IDF (2–5 gram) + logistic regression | 0.312 |
| + hand-built stylometry, LinearSVC | 0.316 |
| TF-IDF ensemble (3 members, used in the deploy blend) | 0.3149 |
| `distilroberta-base` fine-tune, 10 epochs (5 folds) | 0.3567 |
| **Deployable blend: transformer + TF-IDF ensemble (w=0.43)** | **0.3930** |
| Full OOF-greedy blend of 16 members (reference only) | 0.4016 |
| Same blend, nested grouped check (selection bias removed) | 0.3941 |

Notebook end-to-end run (encoder attached, 10 epochs, 5 folds, one seed): TF-IDF
0.3315, transformer 0.3552, blended 0.3919 with `w_transformer = 0.35` chosen on its
own OOF grid. It wrote a valid `submission.parquet` (3, 2) and took 47 min on an
RTX 3050 Laptop. The 0.0011 gap to 0.3930 is the coarser (21-point) weight grid in the
notebook plus GPU nondeterminism; it is not a different model.

All rows are 5-fold `GroupKFold` on `prompt_id`. The deployable row is the pair that
`predict.py` and the notebook actually use; the full blend needs 16 member models at
inference time. Fitting its weights on the same OOF rows it is scored on flatters it:
refitted inside the grouped folds it falls to 0.3908 (greedy) / 0.3941 (coordinate
search), i.e. no better than the one-parameter pair. Reproduce all numbers with the
commands below; each run writes `metrics.json`, OOF probabilities and a confusion
matrix under `artifacts/`.

Key findings from the error analysis (`python -m src.ntl.analyze`):

* Errors cluster **inside provider families** — `gemini-3.8-flash ↔ gemini-3.7-flash`,
  `gpt-5.6-sol ↔ gpt-5.6-luna/terra`. Cross-lab confusions are rare.
* The weakest classes are the "quiet" variants (`gpt-5.6-sol`, `claude-fable-5`, `glm-5.3`).
* Topical n-grams help within a fold but do not transfer to new prompts nearly as well as
  punctuation/spacing habits, sentence rhythm and function-word rates.

---

## Repository layout

```
data/                       train.csv, test.csv, sample_submission.parquet
src/ntl/
  config.py                 the 18 labels (single source of truth) + paths
  features.py               normalisation + stylometric feature extractor
  baseline_cv.py            TF-IDF / linear CV harness (GroupKFold on prompt_id)
  tfidf_model.py            TF-IDF ensemble used by the blend and notebook
  train_transformer.py      fine-tuning with grouped CV, saves fold checkpoints
  infer_transformer.py      checkpoint ensembling + TTA inference
  blend.py                  greedy OOF blending of every OOF matrix it finds
  blend_eval.py             nested grouped check of the blending procedure
  specialists.py            sibling-family re-decision models (tested, not kept)
  stack.py                  logistic stacker over OOF matrices (tested, not kept)
  predict.py                build a submission from local artifacts
  validate_submission.py    enforces the competition's submission rules
  analyze.py                dataset report + per-class / confusion analysis
notebooks/
  kaggle_solution.py        source of truth for the Kaggle notebook (percent cells)
  name-that-llm.ipynb       generated, ready to upload/submit
tools/build_notebook.py     .py -> .ipynb converter
docs/                       submission guide, model card, technical write-up
submissions/                generated submissions (validated parquet)
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) linear baselines + prompt-grouped CV (CPU, ~5 min)
python -m src.ntl.baseline_cv --configs all --folds 5

# 2) fine-tune the encoder on 5 grouped folds (~10 min/fold on an RTX 3050)
python -m src.ntl.train_transformer --model distilroberta-base \
    --epochs 10 --lr 3e-5 --folds 5 --save-folds

# 3) greedy OOF blend -> artifacts/blend.json
python -m src.ntl.blend

# 4) analyse errors, then build and validate a submission
python -m src.ntl.analyze
python -m src.ntl.predict
python -m src.ntl.validate_submission submissions/submission.parquet
```

The model must be available offline for step 2. It downloads to `HF_HOME` on first use:

```bash
export HF_HOME="$PWD/.hf_cache"
python -c "from huggingface_hub import snapshot_download; snapshot_download('distilroberta-base')"
```

## Submitting to Kaggle

1. Open `notebooks/name-that-llm.ipynb` (or regenerate it with
   `python tools/build_notebook.py` after editing the `.py`).
2. Attach the competition data **and** a Kaggle *model* for the encoder
   (`distilroberta-base`). `microsoft/deberta-v3-small` also loads, but it needs
   `protobuf` + `sentencepiece` for its tokenizer and was clearly undertrained at our
   epoch budget (fold-1 0.2926 vs 0.3741), so it is not recommended here.
   The notebook auto-discovers the encoder under `/kaggle/input`; if none is attached it
   still writes a valid TF-IDF-only submission and prints a warning.
3. Set accelerator = GPU, Internet = **off** (the code never needs it), run all.
4. `submission.parquet` is written to the working directory with `id, model` and is
   validated in-notebook (uniqueness, no nulls, labels ⊂ the 18 valid names).

Full step-by-step: [`docs/SUBMISSION_GUIDE.md`](docs/SUBMISSION_GUIDE.md).
Model documentation: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).
Technical write-up: [`docs/WRITEUP.md`](docs/WRITEUP.md).

## Notes and caveats

* `train.csv` has 2,699 passages over 150 prompts (~18 per prompt, one per model).
  `claude-fable-5` has 149 rows; class weights are used everywhere for that reason.
* The interactive `test.csv` has 3 rows; the hidden rerun has ~4,000 and a different
  model mix per split. Public/private LB use different class mixes, so optimise
  balanced accuracy, not raw accuracy.
* Everything is deterministic given `SEED = 42` except GPU non-determinism in cuDNN.
