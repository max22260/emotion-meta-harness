"""
data_loader.py — Dataset loading, tokenization, and DataLoader construction.

Supports:
  - DAIR-AI Emotion dataset (HuggingFace Hub)
  - Fallback synthetic dataset for offline / Colab environments
"""

import os
import random
import logging
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Label map for DAIR-AI Emotion
# ─────────────────────────────────────────────
EMOTION_LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}
LABEL_TO_ID = {v: k for k, v in EMOTION_LABELS.items()}

# ─────────────────────────────────────────────
# PyTorch Dataset wrapper
# ─────────────────────────────────────────────

class EmotionDataset(Dataset):
    def __init__(self, encodings: dict, labels: list):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ─────────────────────────────────────────────
# Synthetic fallback dataset
# ─────────────────────────────────────────────

SYNTHETIC_TEMPLATES = {
    "sadness":  [
        "I feel so empty and alone today.",
        "Everything feels hopeless right now.",
        "I can't stop crying and I don't know why.",
        "I miss them so much it hurts.",
        "Life feels meaningless lately.",
    ],
    "joy": [
        "I am so happy and excited today!",
        "This is the best day of my life!",
        "I feel absolutely wonderful right now.",
        "Everything is going great, I love life.",
        "I just got amazing news and I'm thrilled.",
    ],
    "love": [
        "I love you more than words can say.",
        "My heart is full of affection for you.",
        "I feel such deep caring for the people around me.",
        "You mean everything to me.",
        "I am filled with warmth and tenderness.",
    ],
    "anger": [
        "I am absolutely furious about this situation.",
        "This is so unfair and it makes me mad.",
        "I can't believe they did that, I'm outraged.",
        "My blood is boiling right now.",
        "I feel so frustrated and angry.",
    ],
    "fear": [
        "I am terrified of what might happen.",
        "I feel so anxious and scared right now.",
        "The thought of it fills me with dread.",
        "I can't shake this feeling of panic.",
        "I am overwhelmed with fear and worry.",
    ],
    "surprise": [
        "I can't believe that just happened, wow!",
        "That was completely unexpected and shocking.",
        "I am utterly astonished by this.",
        "Nobody saw that coming, I'm stunned.",
        "What a surprise, I never expected this.",
    ],
}


def _generate_synthetic_split(n_samples: int, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    texts, labels = [], []
    labels_list = list(SYNTHETIC_TEMPLATES.keys())
    per_class = n_samples // len(labels_list)
    for emotion in labels_list:
        templates = SYNTHETIC_TEMPLATES[emotion]
        for _ in range(per_class):
            base = rng.choice(templates)
            # Simple perturbation: prepend random filler
            fillers = ["", "Honestly, ", "Today ", "Feeling like ", "Sometimes "]
            text = rng.choice(fillers) + base
            texts.append(text)
            labels.append(LABEL_TO_ID[emotion])
    df = pd.DataFrame({"text": texts, "label": labels})
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# Main loader
# ─────────────────────────────────────────────

def load_emotion_dataset(cfg: dict):
    """
    Load DAIR-AI Emotion from HuggingFace Hub.
    Falls back to synthetic data if Hub is unavailable.

    Returns:
        train_df, val_df, test_df  (pandas DataFrames with 'text' and 'label' columns)
    """
    try:
        from datasets import load_dataset
        logger.info("Loading DAIR-AI Emotion dataset from HuggingFace Hub …")
        raw = load_dataset(cfg.get("dataset_name", "dair-ai/emotion"))
        train_df = raw["train"].to_pandas()[["text", "label"]]
        val_df   = raw["validation"].to_pandas()[["text", "label"]]
        test_df  = raw["test"].to_pandas()[["text", "label"]]
        logger.info(
            f"Dataset loaded — train: {len(train_df)}, "
            f"val: {len(val_df)}, test: {len(test_df)}"
        )
        return train_df, val_df, test_df

    except Exception as e:
        logger.warning(f"Could not load from Hub ({e}). Using synthetic fallback dataset.")
        train_df = _generate_synthetic_split(1200, seed=42)
        val_df   = _generate_synthetic_split(300,  seed=99)
        test_df  = _generate_synthetic_split(300,  seed=77)
        logger.info(
            f"Synthetic dataset — train: {len(train_df)}, "
            f"val: {len(val_df)}, test: {len(test_df)}"
        )
        return train_df, val_df, test_df


# ─────────────────────────────────────────────
# Tokenisation helper
# ─────────────────────────────────────────────

def tokenize_df(df: pd.DataFrame, tokenizer, max_length: int) -> dict:
    return tokenizer(
        df["text"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors=None,   # return plain lists; Dataset wraps in tensors
    )


# ─────────────────────────────────────────────
# DataLoader builder
# ─────────────────────────────────────────────

def build_dataloaders(cfg: dict, previous_results: dict = None, exp_dir: str = None):
    """
    Full pipeline: load data → optionally run LLM data engine → tokenise → DataLoaders.

    Args:
        cfg:              Full experiment config
        previous_results: results.json from previous experiment (for LLM data engine)
        exp_dir:          Current experiment directory (for audit logs)

    Returns:
        train_loader, val_loader, test_loader, label_names
    """
    train_df, val_df, test_df = load_emotion_dataset(cfg)

    model_name  = cfg["model_name"]
    max_length  = cfg.get("max_seq_length", 128)
    batch_size  = cfg.get("batch_size", 16)
    seed        = cfg.get("seed", 42)

    logger.info(f"Loading tokenizer for {model_name} …")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # ── LLM Data Engine: targeted augmentation + label review ────────────
    if cfg.get("data_engine_enabled", False) and previous_results and exp_dir:
        try:
            from llm_data_engine import run_data_engine
            train_df = run_data_engine(
                train_df=train_df,
                previous_results=previous_results,
                exp_dir=exp_dir,
                cfg=cfg,
                label_to_id=LABEL_TO_ID,
                id_to_label=EMOTION_LABELS,
            )
        except Exception as e:
            logger.warning(f"LLM data engine failed (non-fatal): {e}")

    # ── Apply traditional augmentation (synonym-replace stub) ────────────
    aug = cfg.get("augmentation", "none")
    if aug != "none":
        logger.info(f"Augmentation requested: '{aug}' — applying simple perturbation.")
        train_df = _apply_augmentation(train_df, aug, seed)

    # ── Tokenise ──────────────────────────────────────────────────────────
    logger.info("Tokenising splits …")
    train_enc = tokenize_df(train_df, tokenizer, max_length)
    val_enc   = tokenize_df(val_df,   tokenizer, max_length)
    test_enc  = tokenize_df(test_df,  tokenizer, max_length)

    train_ds = EmotionDataset(train_enc, train_df["label"].tolist())
    val_ds   = EmotionDataset(val_enc,   val_df["label"].tolist())
    test_ds  = EmotionDataset(test_enc,  test_df["label"].tolist())

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, generator=g
    )
    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    label_names = [EMOTION_LABELS[i] for i in range(len(EMOTION_LABELS))]
    logger.info("DataLoaders ready.")
    return train_loader, val_loader, test_loader, label_names


# ─────────────────────────────────────────────
# Simple augmentation stubs
# ─────────────────────────────────────────────

def _apply_augmentation(df: pd.DataFrame, aug_type: str, seed: int) -> pd.DataFrame:
    """
    Lightweight augmentation that doesn't require external NLP libs.
    In a full research setup, replace with nlpaug / back-translation APIs.
    """
    rng = random.Random(seed)
    augmented = df.copy()

    if aug_type in ("synonym_replace", "eda"):
        # Duplicate minority classes with minor word shuffles
        label_counts = df["label"].value_counts()
        max_count = label_counts.max()
        parts = [df]
        for lbl, cnt in label_counts.items():
            if cnt < max_count * 0.7:
                subset = df[df["label"] == lbl].copy()
                # Simple perturbation: drop last word
                subset["text"] = subset["text"].apply(
                    lambda t: " ".join(t.split()[:-1]) if len(t.split()) > 3 else t
                )
                parts.append(subset)
        augmented = pd.concat(parts, ignore_index=True)
        augmented = augmented.sample(frac=1, random_state=seed).reset_index(drop=True)

    elif aug_type == "back_translation":
        # Stub: in production, call a translation API here
        logger.warning(
            "back_translation augmentation is a stub. "
            "Integrate a translation API for real back-translation."
        )

    logger.info(f"After augmentation '{aug_type}': {len(augmented)} training samples.")
    return augmented


# ─────────────────────────────────────────────
# Class-weight computation (for focal / weighted CE)
# ─────────────────────────────────────────────

def compute_class_weights(train_loader: DataLoader, num_labels: int) -> torch.Tensor:
    """
    Compute inverse-frequency class weights from the training set.
    """
    counts = torch.zeros(num_labels)
    for batch in train_loader:
        for lbl in batch["labels"]:
            counts[lbl.item()] += 1
    weights = counts.sum() / (num_labels * counts.clamp(min=1))
    logger.info(f"Class weights: {weights.tolist()}")
    return weights
