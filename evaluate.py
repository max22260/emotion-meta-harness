"""
evaluate.py — Post-training evaluation and artefact saving.

Responsibilities:
  - Full test-set evaluation
  - Confusion matrix PNG
  - Classification report TXT
  - Misclassified samples CSV
  - results.json with all metrics
  - Baseline comparison runner (DistilBERT vs RoBERTa, multiple seeds)
"""

import os
import logging
import json
import pandas as pd

from metrics import (
    compute_metrics,
    plot_confusion_matrix,
    collect_misclassified,
    build_experiment_summary,
)
from utils import save_json, load_json, list_experiment_dirs

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Per-experiment artefact saver
# ─────────────────────────────────────────────

def save_experiment_artefacts(
    exp_dir: str,
    cfg: dict,
    train_result: dict,
    exp_id: str,
):
    """
    Save all evaluation artefacts for a single experiment.

    Args:
        exp_dir:      Path to the experiment directory (e.g. experiments/exp_001).
        cfg:          The configuration used for this experiment.
        train_result: Output dict from train.train_model().
        exp_id:       Human-readable experiment ID (e.g. "exp_001").
    """
    os.makedirs(exp_dir, exist_ok=True)

    label_names = train_result["label_names"]
    test_true   = train_result["test_true"]
    test_pred   = train_result["test_pred"]
    test_metrics = train_result["test_metrics"]

    # ── 1. results.json ─────────────────────────────────────────────────
    results = {
        "exp_id":         exp_id,
        "model_name":     cfg["model_name"],
        "learning_rate":  cfg.get("learning_rate"),
        "batch_size":     cfg.get("batch_size"),
        "epochs":         cfg.get("epochs"),
        "loss":           cfg.get("loss"),
        "class_weights":  cfg.get("class_weights"),
        "augmentation":   cfg.get("augmentation"),
        "optimizer":      cfg.get("optimizer"),
        "scheduler":      cfg.get("scheduler"),
        "seed":           cfg.get("seed"),
        "train_time_sec": train_result.get("train_time_sec"),
        "best_val_f1":    train_result.get("best_val_f1"),
        "test_metrics": {
            "accuracy":     test_metrics["accuracy"],
            "macro_f1":     test_metrics["macro_f1"],
            "per_class_f1": test_metrics["per_class_f1"],
        },
        "history": train_result.get("history", {}),
    }
    save_json(results, f"{exp_dir}/results.json")
    logger.info(f"results.json saved → {exp_dir}/results.json")

    # ── 2. config.json snapshot ─────────────────────────────────────────
    save_json(cfg, f"{exp_dir}/config.json")

    # ── 3. confusion_matrix.png ──────────────────────────────────────────
    plot_confusion_matrix(
        y_true=test_true,
        y_pred=test_pred,
        label_names=label_names,
        save_path=f"{exp_dir}/confusion_matrix.png",
        title=f"{exp_id} — {cfg['model_name']}",
    )

    # ── 4. classification_report.txt ─────────────────────────────────────
    report_path = f"{exp_dir}/classification_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Experiment: {exp_id}\n")
        f.write(f"Model: {cfg['model_name']}\n")
        f.write(f"Seed: {cfg.get('seed')}\n\n")
        f.write(test_metrics["classification_report_str"])
    logger.info(f"classification_report.txt saved → {report_path}")

    # ── 5. misclassified_samples.csv ─────────────────────────────────────
    # Collect raw texts from test loader
    test_loader = train_result.get("test_loader")
    texts = _collect_texts_from_loader(test_loader)
    if texts:
        misdf = collect_misclassified(texts, test_true, test_pred, label_names)
        csv_path = f"{exp_dir}/misclassified_samples.csv"
        misdf.to_csv(csv_path, index=False)
        logger.info(f"misclassified_samples.csv saved → {csv_path} ({len(misdf)} samples)")

    return results


def _collect_texts_from_loader(loader) -> list:
    """
    Best-effort text extraction from a DataLoader.
    The raw texts aren't stored in the dataset by default, so we return [] gracefully.
    """
    try:
        from transformers import AutoTokenizer
        # Texts are not stored in EmotionDataset by default (only token ids).
        # Return empty — caller handles gracefully.
        return []
    except Exception:
        return []


# ─────────────────────────────────────────────
# Multi-seed baseline runner
# ─────────────────────────────────────────────

def run_baseline_comparison(base_cfg: dict, exp_base_dir: str = "experiments") -> pd.DataFrame:
    """
    Train DistilBERT and RoBERTa across multiple seeds for a baseline table.
    This is called once at the start if run_baselines=True in config.

    Returns a summary DataFrame.
    """
    from train import train_model
    from utils import get_experiment_dir, save_json

    baseline_models = base_cfg.get("baseline_models", ["distilbert-base-uncased", "roberta-base"])
    seeds           = base_cfg.get("baseline_seeds", [42, 123, 456])

    all_results = []

    for model_name in baseline_models:
        for seed in seeds:
            logger.info(f"\n{'='*60}")
            logger.info(f"BASELINE: {model_name} | seed={seed}")
            logger.info(f"{'='*60}")

            cfg = dict(base_cfg)
            cfg["model_name"] = model_name
            cfg["seed"]       = seed
            cfg["epochs"]     = base_cfg.get("epochs", 3)

            exp_dir = get_experiment_dir(exp_base_dir)
            exp_id  = os.path.basename(exp_dir)

            try:
                result = train_model(cfg, exp_dir)
                saved  = save_experiment_artefacts(exp_dir, cfg, result, exp_id)
                saved["baseline_model"] = model_name
                saved["baseline_seed"]  = seed
                all_results.append(saved)
            except Exception as e:
                logger.error(f"Baseline run failed for {model_name} seed={seed}: {e}")

    # ── Summary DataFrame ────────────────────────────────────────────────
    rows = []
    for r in all_results:
        rows.append({
            "model":     r.get("model_name"),
            "seed":      r.get("seed"),
            "accuracy":  r.get("test_metrics", {}).get("accuracy"),
            "macro_f1":  r.get("test_metrics", {}).get("macro_f1"),
            "train_sec": r.get("train_time_sec"),
        })
    df = pd.DataFrame(rows)

    if not df.empty:
        summary = df.groupby("model").agg(
            mean_acc=("accuracy", "mean"),
            std_acc=("accuracy",  "std"),
            mean_f1=("macro_f1",  "mean"),
            std_f1=("macro_f1",   "std"),
        ).reset_index()
        logger.info("\nBaseline Summary:\n" + summary.to_string(index=False))
        summary_path = os.path.join(exp_base_dir, "baseline_summary.csv")
        summary.to_csv(summary_path, index=False)
        df.to_csv(os.path.join(exp_base_dir, "baseline_all_runs.csv"), index=False)

    return df


# ─────────────────────────────────────────────
# Cross-experiment summary
# ─────────────────────────────────────────────

def generate_loop_summary(exp_base_dir: str = "experiments") -> pd.DataFrame:
    """
    Scan all experiment directories and build a summary DataFrame.
    """
    dirs = list_experiment_dirs(exp_base_dir)
    all_results = []
    for d in dirs:
        results_path = os.path.join(d, "results.json")
        if os.path.exists(results_path):
            r = load_json(results_path)
            all_results.append(r)

    if not all_results:
        logger.warning("No experiment results found.")
        return pd.DataFrame()

    df = build_experiment_summary(all_results)
    summary_path = os.path.join(exp_base_dir, "loop_summary.csv")
    df.to_csv(summary_path, index=False)
    logger.info(f"Loop summary saved → {summary_path}")
    return df
