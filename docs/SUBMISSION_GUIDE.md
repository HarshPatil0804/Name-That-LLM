# Submission guide — Name That LLM

Everything needed to turn this repository into a scored Kaggle submission.
The competition is a **Code Competition**: the leaderboard runs your notebook
offline against ~4,000 hidden passages, so the notebook must be self-contained.

Deadlines (UTC, 11:59 PM):

| Date | Event |
|---|---|
| Jan 6, 2027 | Entry deadline — accept the rules |
| Jan 6, 2027 | Team merger deadline |
| Jan 13, 2027 | Final submission deadline |

---

## 1. What the notebook must produce

* Read `/kaggle/input/competitions/name-that-llm/test.csv`
* Write `submission.parquet` in the notebook working directory
* Columns exactly `id`, `model`
* One row per test id, no duplicates, no nulls
* `model` ∈ one of the 18 valid names (see `src/ntl/config.py`)

`notebooks/name-that-llm.ipynb` does all of this and asserts the rules before writing.

## 2. Prepare the notebook

The `.ipynb` is generated from `notebooks/kaggle_solution.py`:

```bash
python tools/build_notebook.py     # -> notebooks/name-that-llm.ipynb
```

Edit the `.py` (not the JSON) when changing logic, then regenerate. Upload the
`.ipynb` to Kaggle via **File → Import Notebook** or create a notebook and
**File → Upload notebook**.

## 3. Add inputs

1. **Competition data** — *Add Input → Competitions → Name That LLM*.
   Mounts `train.csv`, `test.csv`, `sample_submission.parquet`.
2. **Encoder weights** — *Add Input → Models* and attach `distilroberta-base`.
   Kaggle mounts it read-only under `/kaggle/input/<model-slug>`.
   `microsoft/deberta-v3-small` loads too, but needs `protobuf` + `sentencepiece`
   and scored clearly worse at our epoch budget (fold-1 0.2926 vs 0.3741).
   The notebook searches `/kaggle/input` for a directory containing `config.json`
   plus weights, so any encoder model dataset works.
3. If you use a different encoder than the one attached, set `CFG["backbone"]`
   in the first cell to its slug so the discovery step prefers it.

> If you skip step 2 the notebook still runs: it prints
> `using encoder: NONE (TF-IDF only fallback)` and produces a valid, weaker
> submission. That is intentional — it keeps the notebook runnable while you
> iterate.

## 4. Notebook settings

| Setting | Value |
|---|---|
| Accelerator | GPU (T4 ×2 or P100; single GPU is enough) |
| Internet | **Off** — the code never needs it |
| Persistence | Files only (default) |

Measured local runtime of the complete notebook on an RTX 3050 Laptop (4 GB), encoder
attached: **47 min** (11 min TF-IDF CV + 5 × 10-epoch folds + inference). On a Kaggle
T4/P100 expect a similar or shorter time, far inside the 9 h limit.

Two environment variables exist only for local dry runs and are unset on Kaggle:
`NTL_EPOCHS` and `NTL_FOLDS` lower the epoch/fold count, and `NTL_KAGGLE_INPUT`
points the file discovery at a mock `/kaggle/input` directory.

## 5. Run and verify

**Run All.** The notebook prints, in order:

```
TF-IDF OOF balanced accuracy = 0.3xx
fold k seed s epoch e: loss=... val_bal_acc=...
Transformer OOF balanced accuracy = 0.3xx
blend: transformer=0.xx tfidf=0.xx OOF bal_acc=0.xxx
wrote submission.parquet (N, 2)
```

A verified local run produced: TF-IDF 0.3315, transformer 0.3552, blend 0.3919
(`transformer=0.35`). Expect roughly the same numbers on Kaggle (±0.01 from GPU
nondeterminism and the different tour of `/kaggle/input`).

Checks to make before committing:

- [ ] `test.shape` matches the expected row count (3 interactively, ~4000 when scored)
- [ ] the submitted prediction distribution is not collapsed onto one class
- [ ] no `AssertionError` from the validation block
- [ ] `submission.parquet` appears in the notebook output files

## 6. Create the scored version

1. **Save Version → Save & Run All (Commit)** — this re-runs the notebook
   end-to-end on Kaggle's machines with internet disabled.
2. Wait for *Completed*.
3. On the competition page: **Submit Predictions → Late Submission / Notebook →
   select the version → Submit**.
4. Confirm your entry appears on the leaderboard; the score is computed on the
   hidden split, not on the 3 interactive rows.

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `submission.parquet` rejected: "missing id" | test set changed; don't hard-code ids, always use `test["id"]` |
| rejected: invalid label | a label outside the 18 names — check `LABELS` in cell 1 |
| rejected: duplicate ids | never concatenate predictions from multiple passes |
| `using encoder: NONE` | model not attached, or attached model has no `config.json`; re-check *Add Input → Models* |
| CUDA OOM | lower `CFG["batch_size"]` to 4 and raise `grad_accum` to 4 |
| commit exceeds 9 h | reduce `CFG["epochs"]` to 6 or `CFG["n_seeds"]` to 1 |
| `ValueError: Error parsing line ... spm.model` | DeBERTa tokenizer without `protobuf`/`sentencepiece`; attach distilroberta or install both |
| kernel dies silently | usually OOM; also check `/kaggle/working` disk (checkpoints ≈ 330 MB each) |

Checkpoints from all folds are written to `/kaggle/working/ckpt_f*_s*`. Delete them
after inference if you hit the output-size limit:

```python
import shutil, glob
for d in glob.glob("/kaggle/working/ckpt_*"):
    shutil.rmtree(d)
```

## 8. Reproducibility

* `SEED = 42`; seeds for extra members are `SEED + 100·k`.
* Fold definitions are deterministic (`GroupKFold` on `prompt_id`).
* GPU kernels are not bit-identical, so expect ±0.005 balanced accuracy between runs.
* Never tune on the public leaderboard: the public/private class mixes differ, and a
  4000-row hidden set with 18 classes means the public score is noisy.

## 9. Submission checklist

- [ ] rules accepted on the competition page (before Jan 6, 2027)
- [ ] notebook committed with Internet off and GPU on
- [ ] validation assertions passed and a parquet was written
- [ ] labels limited to the 18 valid names
- [ ] one submission selected as final before Jan 13, 2027
