# Submissions

| File | Built by | Rows | Notes |
|---|---|---|---|
| `submission.parquet` | `python -m src.ntl.predict --transformer-dir artifacts/transformer_e10` | matches `data/test.csv` (3 interactive rows) | deployable pair, transformer weight 0.43, grouped OOF 0.3930 |
| `submission_tfidf_only.parquet` | `python -m src.ntl.predict --no-transformer` | 3 | fallback path used when no encoder checkpoint is available |

Both are validated with:

```bash
python -m src.ntl.validate_submission submissions/submission.parquet
```

which enforces the competition rules: exactly `id, model` columns, one row per
test id, no duplicates, no nulls, and labels restricted to the 18 valid names.

A verified end-to-end run of `notebooks/name-that-llm.ipynb` (encoder attached,
10 epochs, 5 folds) wrote a valid 3-row parquet after 47 min. It measured TF-IDF
0.3315, transformer OOF 0.3552 and a blend of 0.3919. That is 0.0011 below the
0.3930 deploy score because the notebook picks its weight on a coarser 21-point
grid and GPU runs are not bit-identical.

The file that actually gets scored is written by the notebook at commit time
(a parquet with ~4,000 rows). Local parquet files are not valid leaderboard
submissions because `test.csv` only holds 3 example rows.
