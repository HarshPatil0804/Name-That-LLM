"""Shared configuration: label space, paths, and constants.

The label list is the authoritative prediction space. A submission is rejected
if any predicted label is outside of it, so everything funnels through here.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- label space
MODELS: list[str] = [
    # OpenAI
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    # Google
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    # Anthropic
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    # Qwen
    "qwen3.8-max",
    # ZAI
    "glm-5.3",
    "glm-5.3-flash",
    # Moonshot AI
    "kimi-k3",
]

MODEL_TO_IDX = {m: i for i, m in enumerate(MODELS)}
N_CLASSES = len(MODELS)

PROVIDERS = {
    "OpenAI": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "Google": [
        "gemini-3.1-pro-preview",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
    ],
    "Anthropic": [
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
    ],
    "Qwen": ["qwen3.8-max"],
    "ZAI": ["glm-5.3", "glm-5.3-flash"],
    "Moonshot AI": ["kimi-k3"],
}

# --------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
EXPERIMENT_DIR = ARTIFACT_DIR / "experiments"
SUBMISSION_DIR = ROOT / "submissions"

# Kaggle runtime locations (used by the notebook, not by local scripts).
KAGGLE_INPUT = Path("/kaggle/input/competitions/name-that-llm")

RANDOM_STATE = 42
