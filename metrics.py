"""
metrics.py — Evaluation metrics, confusion matrix plotting, and report generation.
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (safe for servers & Colab)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Core metric computation
# ─────────────────────────────────────────────

def compute_metrics(y_true: list, y_pred: list, label_names: list) -> dict:
    """
    Compute full evaluation metrics.

    Returns a dict with:
      - accuracy
      - macro_f1
      - per_class_f1  (dict label→score)
      - classification_report_str
    """
    acc      = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per_cls  = f1_score(y_true, y_pred, average=None, zero_division=0)

    per_class_f1 = {
        label_names[i]: float(per_cls[i])
        for i in range(len(label_names))
    }

    report = classification_report(
        y_true, y_pred,
        target_names=label_names,
        zero_division=0,
    )

    return {
        "accuracy":                  float(acc),
        "macro_f1":                  float(macro_f1),
        "per_class_f1":              per_class_f1,
        "classification_report_str": report,
    }


# ─────────────────────────────────────────────
# Confusion matrix
# ─────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: list,
    y_pred: list,
    label_names: list,
    save_path: str,
    title: str = "Confusion Matrix",
):
    """
    Plot a normalised confusion matrix and save as PNG.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Raw counts
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_names, yticklabels=label_names, ax=axes[0],
    )
    axes[0].set_title(f"{title} — Counts")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    # Normalised
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=0, vmax=1,
        xticklabels=label_names, yticklabels=label_names, ax=axes[1],
    )
    axes[1].set_title(f"{title} — Normalised")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Confusion matrix saved → {save_path}")


# ─────────────────────────────────────────────
# Misclassified samples
# ─────────────────────────────────────────────

def collect_misclassified(
    texts: list,
    y_true: list,
    y_pred: list,
    label_names: list,
) -> pd.DataFrame:
    """
    Return a DataFrame of all misclassified samples.
    """
    rows = []
    for text, true_id, pred_id in zip(texts, y_true, y_pred):
        if true_id != pred_id:
            rows.append({
                "text":           text,
                "true_label":     label_names[true_id],
                "predicted_label": label_names[pred_id],
                "true_id":        int(true_id),
                "pred_id":        int(pred_id),
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Training curve plotting
# ─────────────────────────────────────────────

def plot_training_curves(history: dict, save_path: str):
    """
    Plot train/val loss and accuracy curves across epochs.

    history = {
        "train_loss": [...],
        "val_loss":   [...],
        "val_acc":    [...],
        "val_f1":     [...],
    }
    """
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], "o-", label="Train Loss")
    if "val_loss" in history:
        axes[0].plot(epochs, history["val_loss"], "s--", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if "val_acc" in history:
        axes[1].plot(epochs, history["val_acc"], "o-", label="Val Accuracy")
    if "val_f1" in history:
        axes[1].plot(epochs, history["val_f1"], "s--", label="Val Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Metrics")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Training curves saved → {save_path}")


# ─────────────────────────────────────────────
# Summary table across experiments
# ─────────────────────────────────────────────

def build_experiment_summary(experiment_results: list) -> pd.DataFrame:
    """
    Build a multi-experiment summary DataFrame.

    experiment_results: list of dicts from results.json files.
    """
    rows = []
    for r in experiment_results:
        row = {
            "exp_id":      r.get("exp_id", "?"),
            "model":       r.get("model_name", "?"),
            "lr":          r.get("learning_rate", "?"),
            "batch_size":  r.get("batch_size", "?"),
            "epochs":      r.get("epochs", "?"),
            "loss":        r.get("loss", "?"),
            "accuracy":    r.get("test_metrics", {}).get("accuracy", None),
            "macro_f1":    r.get("test_metrics", {}).get("macro_f1", None),
            "train_time":  r.get("train_time_sec", None),
        }
        rows.append(row)
    return pd.DataFrame(rows)
