"""Fine-tune a small pretrained encoder for 18-way authorship attribution.

Prompt-grouped CV is mandatory here: the training set holds 150 prompts answered
by all 18 models, and the hidden test set uses *different* prompts. A naive
random split lets a fold memorise prompt wording and inflates the score by
several points, so we always split on ``prompt_id``.

Example (local, RTX 3050):
    python -m src.ntl.train_transformer --model distilroberta-base --folds 5

Outputs per-fold checkpoints plus OOF probabilities under
``artifacts/transformer/<slug>/`` so the blend stage can reuse them.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from .config import MODELS, MODEL_TO_IDX, ARTIFACT_DIR
from .baseline_cv import load_train


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDataset:
    """Tokenise lazily-cached encodings into a torch Dataset."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        import torch

        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item


def evaluate(model, loader, device) -> tuple[np.ndarray, float]:
    import torch

    model.eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(**batch)
            logits_all.append(out.logits.float().cpu().numpy())
            labels_all.append(labels.numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    prob = softmax(logits)
    return prob, balanced_accuracy_score(labels, prob.argmax(1))


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_fold(
    texts_tr, y_tr, texts_va, y_va, args, seed: int, device
):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(MODELS), ignore_mismatched_sizes=True
    )
    # Some community checkpoints ship fp16 weights; AMP cannot unscale fp16 grads.
    model = model.float()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    def enc(texts):
        return tokenizer(
            list(texts), truncation=True, max_length=args.max_len,
            padding="max_length", return_tensors=None,
        )

    tr_ds = TextDataset(enc(texts_tr), y_tr)
    va_ds = TextDataset(enc(texts_va), y_va)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                           num_workers=args.workers, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=args.eval_batch_size, shuffle=False,
                           num_workers=args.workers)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(tr_ds) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup = int(total_steps * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(warmup, 1) if s < warmup
        else max(0.0, (total_steps - s) / max(total_steps - warmup, 1))
    )

    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best = (-1.0, None, None)
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        running = 0.0
        for i, batch in enumerate(tr_loader):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(**batch).logits
                loss = loss_fn(logits, labels) / args.grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * args.grad_accum
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(tr_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
        prob, ba = evaluate(model, va_loader, device)
        print(f"    epoch {epoch + 1}/{args.epochs} loss={running / max(len(tr_loader), 1):.4f} "
              f"val_bal_acc={ba:.4f}", flush=True)
        if ba > best[0]:
            best = (ba, prob, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    # keep the best epoch for this fold
    if best[2] is not None and args.save_folds:
        save_dir = Path(args.out_dir) / f"seed{seed}_fold{args._fold}"
        model.load_state_dict(best[2])
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
    return best[0], best[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--save-folds", action="store_true")
    ap.add_argument("--out-dir", default=str(ARTIFACT_DIR / "transformer"))
    args = ap.parse_args()

    import torch

    slug = args.model.replace("/", "_")
    run_dir = Path(args.out_dir) / slug / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir = str(run_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} model={args.model}", flush=True)

    df = load_train()
    y = df["model"].map(MODEL_TO_IDX).to_numpy()
    groups = df["prompt_id"].to_numpy()
    texts = df["text"].to_numpy()

    oof = np.zeros((len(df), len(MODELS)))
    gkf = GroupKFold(n_splits=args.folds)
    t0 = time.time()
    for fold, (tr, va) in enumerate(gkf.split(texts, y, groups)):
        print(f"fold {fold + 1}/{args.folds}  n_tr={len(tr)} n_va={len(va)}", flush=True)
        args._fold = fold
        ba, prob = train_fold(texts[tr], y[tr], texts[va], y[va], args, args.seed, device)
        oof[va] = prob
        print(f"  fold {fold + 1} best bal_acc={ba:.4f} ({time.time() - t0:.0f}s elapsed)", flush=True)

    overall = balanced_accuracy_score(y, oof.argmax(1))
    print(f"\nOOF balanced accuracy = {overall:.4f}")
    np.save(run_dir / "oof_probs.npy", oof)
    np.save(run_dir / "y.npy", y)
    (run_dir / "metrics.json").write_text(json.dumps({
        "model": args.model, "seed": args.seed, "oof_balanced_accuracy": float(overall),
        "epochs": args.epochs, "max_len": args.max_len, "lr": args.lr,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "folds": args.folds,
        "runtime_sec": time.time() - t0,
    }, indent=2))


if __name__ == "__main__":
    main()
