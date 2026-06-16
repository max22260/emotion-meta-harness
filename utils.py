"""
utils.py — Shared utilities: logging, seeding, JSON I/O, experiment paths.
"""

import os
import json
import random
import logging

logger = logging.getLogger(__name__)
import numpy as np
from datetime import datetime
from pathlib import Path


# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────

def setup_logger(name: str, log_file: str = None, level=logging.INFO) -> logging.Logger:
    """
    Create a logger that writes to stdout and optionally a file.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Avoid duplicate handlers when module is re-imported
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        if log_file:
            os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
            fh = logging.FileHandler(log_file)
            fh.setFormatter(fmt)
            logger.addHandler(fh)

    return logger


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────

def set_seed(seed: int):
    """Fix all relevant random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ─────────────────────────────────────────────
# JSON helpers
# ─────────────────────────────────────────────

def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict, path: str, indent: int = 2):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=_json_serializer)


def _json_serializer(obj):
    """Handle numpy types and other non-serializable objects."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# ─────────────────────────────────────────────
# Experiment directory management
# ─────────────────────────────────────────────

def get_experiment_dir(base: str = "experiments") -> str:
    """
    Find the next available exp_XXX directory and create it.
    Returns the path string.
    """
    base_path = Path(base)
    base_path.mkdir(exist_ok=True)
    existing = sorted([
        d for d in base_path.iterdir()
        if d.is_dir() and d.name.startswith("exp_")
    ])
    next_id = len(existing) + 1
    exp_dir = base_path / f"exp_{next_id:03d}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    return str(exp_dir)


def list_experiment_dirs(base: str = "experiments") -> list:
    base_path = Path(base)
    if not base_path.exists():
        return []
    return sorted([
        str(d) for d in base_path.iterdir()
        if d.is_dir() and d.name.startswith("exp_")
    ])


# ─────────────────────────────────────────────
# Config helpers
# ─────────────────────────────────────────────

def load_config(path: str = "config.json") -> dict:
    return load_json(path)


def update_config(updates: dict, path: str = "config.json"):
    """
    Merge updates into existing config and write back to disk.
    Only keys present in updates are overwritten.
    """
    cfg = load_config(path)
    cfg.update(updates)
    save_json(cfg, path)
    return cfg


def validate_llm_config(cfg: dict) -> dict:
    """
    Validate LLM-suggested config values using strict REJECT (not clamp).

    If a value is outside the allowed range, it is REJECTED and logged.
    This ensures the paper can truthfully claim:
    "All applied hyperparameters came directly from the LLM without modification."

    Allowed ranges:
        learning_rate : [1e-6, 1e-3]
        batch_size    : [4, 64]        (int)
        epochs        : [1, 10]        (int)
        dropout       : [0.0, 0.5]
        weight_decay  : [0.0, 0.1]
        warmup_ratio  : [0.0, 0.3]
        gradient_clip : [0.1, 5.0]
        max_seq_length: [64, 512]      (int)
    """
    bounds = {
        "learning_rate":                (1e-6, 1e-3),
        "batch_size":                   (4, 64),
        "epochs":                       (1, 10),
        "dropout":                      (0.0, 0.5),
        "weight_decay":                 (0.0, 0.1),
        "warmup_ratio":                 (0.0, 0.3),
        "gradient_clip":                (0.1, 5.0),
        "max_seq_length":               (64, 512),
        # New parameters
        "label_smoothing":              (0.0, 0.3),
        "classifier_dropout":           (0.0, 0.5),
        "gradient_accumulation_steps":  (1, 8),
        "layerwise_lr_decay":           (0.8, 1.0),
    }
    valid_losses        = {"cross_entropy", "focal_loss", "label_smoothing"}
    valid_augmentations = {"none", "back_translation", "synonym_replace", "eda"}
    valid_optimizers    = {"adamw", "adam", "sgd"}
    valid_schedulers    = {"linear", "cosine", "constant"}

    sanitized = {}   # accepted values — applied as-is
    rejected  = {}   # out-of-range values — NOT applied

    for k, v in cfg.items():

        # ── Numeric parameters ────────────────────────────────────────────
        if k in bounds:
            lo, hi = bounds[k]

            # Parse — float() handles scientific notation (3e-05, 2e-5, etc.)
            try:
                num = float(v)
            except (ValueError, TypeError):
                rejected[k] = {"suggested": v, "reason": "not a valid number"}
                logger.warning(
                    f"REJECTED {k}={v!r} — could not parse as a number"
                )
                continue

            # Cast to int for integer-valued params (batch_size, epochs, etc.)
            if lo == int(lo) and hi == int(hi) and num == int(num):
                num = int(num)

            # Strict reject — no silent modification
            if lo <= num <= hi:
                sanitized[k] = num
                logger.debug(f"ACCEPTED {k}={num} (range [{lo}, {hi}])")
            else:
                rejected[k] = {
                    "suggested": v,
                    "reason":    f"outside allowed range [{lo}, {hi}]",
                }
                logger.warning(
                    f"REJECTED {k}={v} — outside allowed range [{lo}, {hi}]. "
                    f"Previous value will be kept."
                )

        # ── Categorical parameters ────────────────────────────────────────
        elif k == "loss":
            if v in valid_losses:
                sanitized[k] = v
            else:
                rejected[k] = {"suggested": v, "reason": f"not in {valid_losses}"}
                logger.warning(f"REJECTED loss={v!r} — not a valid loss function.")

        elif k == "augmentation":
            if v in valid_augmentations:
                sanitized[k] = v
            else:
                rejected[k] = {"suggested": v, "reason": f"not in {valid_augmentations}"}
                logger.warning(f"REJECTED augmentation={v!r} — not supported.")

        elif k == "optimizer":
            if v in valid_optimizers:
                sanitized[k] = v
            else:
                rejected[k] = {"suggested": v, "reason": f"not in {valid_optimizers}"}
                logger.warning(f"REJECTED optimizer={v!r} — not supported.")

        elif k == "scheduler":
            if v in valid_schedulers:
                sanitized[k] = v
            else:
                rejected[k] = {"suggested": v, "reason": f"not in {valid_schedulers}"}
                logger.warning(f"REJECTED scheduler={v!r} — not supported.")

        elif k == "class_weights" and isinstance(v, bool):
            sanitized[k] = v

        elif k == "model_name" and isinstance(v, str):
            sanitized[k] = v

    # ── Summary log ───────────────────────────────────────────────────────
    if sanitized:
        logger.info(f"ACCEPTED {len(sanitized)} suggestions: "
                    + ", ".join(f"{k}={v}" for k, v in sanitized.items()))
    if rejected:
        logger.warning(f"REJECTED {len(rejected)} suggestions: "
                       + ", ".join(f"{k}={r['suggested']} ({r['reason']})"
                                   for k, r in rejected.items()))

    return sanitized, rejected   # return both for full auditability


# ─────────────────────────────────────────────
# Timing
# ─────────────────────────────────────────────

class Timer:
    def __init__(self):
        self._start = None

    def start(self):
        self._start = datetime.now()

    def elapsed(self) -> float:
        """Return elapsed seconds."""
        return (datetime.now() - self._start).total_seconds()

    def elapsed_str(self) -> str:
        secs = self.elapsed()
        m, s = divmod(int(secs), 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
