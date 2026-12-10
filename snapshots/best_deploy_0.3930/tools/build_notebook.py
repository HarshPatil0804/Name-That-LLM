"""Convert notebooks/kaggle_solution.py (percent-cell format) into a .ipynb.

Keeping the notebook as plain Python makes it diffable and lets the same code be
executed end-to-end without Jupyter.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "kaggle_solution.py"
OUT = ROOT / "notebooks" / "name-that-llm.ipynb"


def parse(source: str) -> list[dict]:
    cells: list[dict] = []
    kind = "code"
    buf: list[str] = []

    def flush():
        nonlocal buf
        text = "".join(buf).strip("\n")
        if text.strip():
            if kind == "markdown":
                cells.append({"cell_type": "markdown", "metadata": {},
                              "source": text.splitlines(keepends=True)})
            else:
                cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                              "outputs": [], "source": text.splitlines(keepends=True)})
        buf = []

    for line in source.splitlines(keepends=True):
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            continue
        buf.append(line)
    flush()
    return cells


def main() -> None:
    src = SRC.read_text(encoding="utf-8")
    nb = {
        "cells": parse(src),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {"accelerator": "gpu", "dataSources": [], "isInternetEnabled": False},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    sys.exit(main())
