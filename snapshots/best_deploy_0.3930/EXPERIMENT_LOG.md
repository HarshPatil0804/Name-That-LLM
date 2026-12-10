# Experiment log — Name That LLM

All scores are 5-fold `GroupKFold` on `prompt_id` (balanced accuracy).
Shipped system: two-member blend of a fine-tuned `distilroberta-base` and a TF-IDF +
stylometry ensemble, **0.3930** (`w_transformer = 0.43`).
Best reference number: full 16-candidate greedy blend **0.4016** on OOF, but only
**0.3941** when its weights are refitted inside the folds.

| # | Date | Change | Command | Score (bal. acc.) | Runtime | Delta vs best | Kept? |
|---|------|--------|---------|-------------------|---------|---------------|-------|
| 0 | 2026-12-09 | Baseline deployable pair | `python -m src.ntl.blend` | 0.3927 (now 0.3930 with the 176-feature stylometry) | ~60 min | — | yes |
| 0b | 2026-12-09 | Full greedy blend, 12 candidates | `python -m src.ntl.blend` | 0.3986 | blend only | +0.0059 | reference |
| 1 | 2026-12-10 | 15-epoch encoder from scratch | `python -m src.ntl.train_transformer --epochs 15` | not scored (stopped at fold 3/5, no OOF) | ~90 min | incomplete | no |
| 2 | 2026-12-10 | DeBERTa tokenizer fix: `protobuf` + `sentencepiece`, fp32 before AMP | — | — (enabler) | — | — | enabler |
| 3 | 2026-12-10 | Sibling-family specialists | `python -m src.ntl.specialists` | 0.3986 (best weight 0 → no change) | ~5 min | +0.0000 | no |
| 4 | 2026-12-10 | Logistic stacker over 13 OOF matrices | `python -m src.ntl.stack --C 0.3` | 0.0556 | ~4 min | -0.3430 | no |
| 5 | 2026-12-10 | DeBERTa-v3-small, 10 epochs, lr 3e-5 | `python -m src.ntl.train_transformer --model microsoft/deberta-v3-small --epochs 10 --lr 3e-5 --save-folds` | fold 1 = 0.2926 (stopped; distilroberta fold 1 = 0.3741) | 36 min | -0.08 (fold 1) | no |
| 6 | 2026-12-10 | Extra views: word 1–3, char 2–6, function words only | `python -m src.ntl.baseline_cv --configs word13_lr,char26_lr,funcword_lr` | 0.2700 / 0.3000 / 0.1686 | ~2 min | none as singles | blend candidates |
| 7 | 2026-12-10 | Greedy blend with 16 candidates | `python -m src.ntl.blend --rounds 8` | full 0.4016; pair unchanged 0.3930 | seconds | +0.0030 (full only) | reference |
| 8 | 2026-12-10 | Nested grouped check of the blend | `python -m src.ntl.blend_eval` | greedy 0.3908, coordinate 0.3941 | ~4 min | -0.0075 = selection bias | conclusion |
| 9 | 2026-12-10 | Notebook end to end, encoder attached (10 epochs, 5 folds) | `NTL_KAGGLE_INPUT=... python -u notebooks/kaggle_solution.py` | TF-IDF 0.3315, transformer 0.3552, blend 0.3919 (`w=0.35`); parquet valid | 47 min | -0.0011 vs 0.3930 | verified, shipping |
| 10 | 2026-12-10 | Robustness fix: deploy pair uses the best encoder, not the first by name | `python -m src.ntl.blend --rounds 8` | deploy 0.3930, full 0.4016 (unchanged) | ~1 min | 0.0000 | yes |

## Rejected experiments and why

* **Sibling specialists.** In-family balanced accuracy: 0.33 (Gemini Flash), 0.33
  (GPT-5.6), 0.50 (GLM), 0.20 (Claude). Best routing weight was 0, so the score did not
  move. The sibling problem is as hard as the flat 18-way problem.
* **Stacker.** 234 correlated features cannot be fitted from 2,699 rows over 5 grouped
  folds: 0.0556 at `C=0.3`.
* **DeBERTa-v3-small.** Undertrained at 10 epochs / lr 3e-5 (fold 1 0.2926, curve still
  rising). It needs a longer schedule than the runtime budget allows.
* **15-epoch distilroberta.** Stopped before writing OOF; 10 epochs is the sweet spot
  (0.3567 OOF, best epoch reached around 9–10).

## Rule for new rows

Every row needs the exact command, the grouped CV score, the runtime and whether it
beat the current best (0.3930). Never fit a weight or a threshold on the leaderboard.
